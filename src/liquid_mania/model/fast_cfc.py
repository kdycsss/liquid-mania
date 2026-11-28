"""TorchScript-compiled fused CfC sequence scan matching ncps.torch.CfC(mixed_memory=True)."""

from typing import Callable, List, Optional, Tuple
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

_COMPILED_SCAN: Optional[Callable[..., Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = None


def _cfc_mixed_scan_eager(
    lstm_in: torch.Tensor,
    bb_in: torch.Tensor,
    ts_seq: torch.Tensor,
    h_state: torch.Tensor,
    c_state: torch.Tensor,
    lstm_rec_w: torch.Tensor,
    bb_rec_w: torch.Tensor,
    w4: torch.Tensor,
    b4: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    lstm_steps = lstm_in.unbind(0)
    bb_steps = bb_in.unbind(0)
    ts_steps = ts_seq.unbind(0)
    n_len = len(lstm_steps)
    outs: List[torch.Tensor] = []
    for t in range(n_len):
        z = lstm_steps[t] + F.linear(h_state, lstm_rec_w)
        i, ig, fg, og = z.chunk(4, 1)
        c_state = c_state * torch.sigmoid(fg + 1.0) + torch.tanh(i) * torch.sigmoid(ig)
        h_state = torch.tanh(c_state) * torch.sigmoid(og)

        bb = 1.7159 * torch.tanh(0.666 * (bb_steps[t] + F.linear(h_state, bb_rec_w)))
        q = F.linear(bb, w4, b4)
        ff1, ff2, t_a, t_b = q.chunk(4, 1)
        ff1 = torch.tanh(ff1)
        ff2 = torch.tanh(ff2)
        t_interp = torch.sigmoid(t_a * ts_steps[t] + t_b)
        h_state = ff1 * (1.0 - t_interp) + t_interp * ff2
        outs.append(h_state)
    return torch.stack(outs, dim=1), h_state, c_state


def _get_cfc_mixed_scan() -> Callable[..., Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Lazily TorchScript-compile _cfc_mixed_scan_eager for C++ loop execution."""
    global _COMPILED_SCAN
    if _COMPILED_SCAN is None:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)
                _COMPILED_SCAN = torch.jit.script(_cfc_mixed_scan_eager)
        except Exception:
            _COMPILED_SCAN = _cfc_mixed_scan_eager
    return _COMPILED_SCAN


def can_use_fast_cfc(cfc: nn.Module) -> bool:
    """Return True if module matches standard ncps CfC(mixed_memory=True, backbone_layers=1, lecun_tanh)."""
    if not (
        bool(getattr(cfc, "use_mixed", False))
        and bool(getattr(cfc, "return_sequences", False))
        and bool(getattr(cfc, "batch_first", False))
        and isinstance(getattr(cfc, "fc", None), nn.Identity)
        and hasattr(cfc, "lstm")
        and hasattr(cfc, "rnn_cell")
    ):
        return False

    cell = cfc.rnn_cell
    if (
        getattr(cell, "mode", None) != "default"
        or getattr(cell, "backbone_layers", 0) != 1
        or getattr(cell, "sparsity_mask", None) is not None
        or cell.backbone is None
        or len(cell.backbone) != 2
        or not isinstance(cell.backbone[0], nn.Linear)
        or type(cell.backbone[1]).__name__ != "LeCun"
    ):
        return False

    return True


def fast_cfc_forward(
    cfc: nn.Module,
    x: torch.Tensor,
    timespans: Optional[torch.Tensor] = None,
    hx: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Exact mathematically equivalent fused forward pass for ncps CfC."""
    bsz, n_len, _ = x.shape
    state_size = int(cfc.state_size)
    if hx is None:
        h0 = torch.zeros((bsz, state_size), device=x.device, dtype=x.dtype)
        c0 = torch.zeros((bsz, state_size), device=x.device, dtype=x.dtype)
    else:
        h0, c0 = hx

    if n_len == 0:
        return x.new_zeros((bsz, 0, state_size)), (h0, c0)

    lstm_in = F.linear(x, cfc.lstm.input_map.weight, cfc.lstm.input_map.bias).transpose(0, 1).contiguous()
    cell = cfc.rnn_cell
    bb_lin = cell.backbone[0]
    in_dim = int(cell.input_size)
    bb_in = F.linear(x, bb_lin.weight[:, :in_dim], bb_lin.bias).transpose(0, 1).contiguous()
    bb_rec_w = bb_lin.weight[:, in_dim:]

    w4 = torch.cat([cell.ff1.weight, cell.ff2.weight, cell.time_a.weight, cell.time_b.weight], dim=0)
    b4 = torch.cat([cell.ff1.bias, cell.ff2.bias, cell.time_a.bias, cell.time_b.bias], dim=0)

    if timespans is None:
        ts_seq = torch.ones((n_len, bsz, 1), device=x.device, dtype=x.dtype)
    elif timespans.ndim == 3:
        ts_seq = timespans[:, :, :1].transpose(0, 1).contiguous()
    else:
        ts_seq = timespans.unsqueeze(-1).transpose(0, 1).contiguous()

    scan_fn = _get_cfc_mixed_scan()
    out, hn, cn = scan_fn(
        lstm_in,
        bb_in,
        ts_seq,
        h0,
        c0,
        cfc.lstm.recurrent_map.weight,
        bb_rec_w,
        w4,
        b4,
    )
    return out, (hn, cn)
