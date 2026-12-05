"""Portable fp32 parallel-associative Continuous-Time Liquid Recurrence.

Implements:
- ``_ParallelLinearScanFn`` / ``parallel_linear_scan``: work-efficient O(L) / O(log L)-depth
  Blelloch-style parallel associative scan solving ``h_k = a_k * h_{k-1} + u_k`` strictly in
  ``fp32`` (or ``fp64`` for ``gradcheck``), with a custom reverse-scan backward that avoids
  15-level autograd tree VRAM explosion.
- ``ContinuousLiquidScan``: unified dual-clock continuous-time liquid recurrence shared by
  Stage-2 Encoder (bidirectional ``384 -> 192``) and Stage-4 Decoder (causal ``384 -> 384``
  with optional Layer-3 ``d_z=64`` novelty reset rate injection), including exact single-step
  ``step(..., state_prev, is_first_step, extra_rate_t)`` autoregressive inference.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from liquid_mania.v4.model._triton_scan import (
    _should_use_triton_scan,
    _triton_linear_scan_forward,
)

TAU_PHYS_MIN_SEC: float = 1e-3
TAU_PHYS_MAX_SEC: float = 1e2
TAU_BEAT_MIN: float = 1e-2
TAU_BEAT_MAX: float = 512.0

_LOG_TAU_PHYS_MIN: float = math.log(TAU_PHYS_MIN_SEC)
_LOG_TAU_PHYS_MAX: float = math.log(TAU_PHYS_MAX_SEC)
_LOG_TAU_BEAT_MIN: float = math.log(TAU_BEAT_MIN)
_LOG_TAU_BEAT_MAX: float = math.log(TAU_BEAT_MAX)


def _pow2_bucket_levels(seq_len: int) -> tuple[int, int]:
    """Map ``seq_len >= 2`` to a bounded power-of-2 depth using range comparisons.

    Under ``torch.compile(..., dynamic=True)``, range comparisons on a SymInt emit
    coarse range guards (``1024 < s0 <= 2048``, ..., ``32768 < s0 <= 65536``) instead
    of specializing to every unique integer length ``L``.
    """
    if seq_len <= 16:
        return 4, 16
    if seq_len <= 64:
        return 6, 64
    if seq_len <= 256:
        return 8, 256
    if seq_len <= 1024:
        return 10, 1024
    if seq_len <= 2048:
        return 11, 2048
    if seq_len <= 4096:
        return 12, 4096
    if seq_len <= 8192:
        return 13, 8192
    if seq_len <= 16384:
        return 14, 16384
    if seq_len <= 32768:
        return 15, 32768
    if seq_len <= 65536:
        return 16, 65536
    n_levels = (int(seq_len) - 1).bit_length()
    return n_levels, 1 << n_levels


def _blelloch_scan_forward(
    a: Tensor,
    u: Tensor,
    h_init: Tensor | None = None,
) -> Tensor:
    """Power-of-2 padded Blelloch parallel prefix scan for h_k = a_k * h_{k-1} + u_k.

    Pads ``(a, u)`` on the right with neutral identity ``(a=1.0, u=0.0)`` to a bounded
    power-of-2 bucket so arbitrary sequence lengths collapse into <= 6 discrete scan
    depths (``2^11..2^16``) during training without odd/even slice-guard thrashing.
    """
    bsz, seq_len, d_state = u.shape
    if seq_len == 0:
        return u.clone()

    if h_init is not None:
        u0 = a[:, :1] * h_init.unsqueeze(1) + u[:, :1]
        if seq_len == 1:
            return u0.contiguous()
        u_eff = torch.cat([u0, u[:, 1:]], dim=1)
    else:
        if seq_len == 1:
            return u.contiguous().clone()
        u_eff = u

    n_levels, pad_len = _pow2_bucket_levels(seq_len)
    pad = pad_len - seq_len
    a_cur = F.pad(a, (0, 0, 0, pad), value=1.0)
    u_cur = F.pad(u_eff, (0, 0, 0, pad), value=0.0)

    # Up-sweep: exact power-of-2 halving (2^k -> 2^(k-1) -> ... -> 1), strictly even at every level.
    levels: list[tuple[Tensor, Tensor]] = []
    for _ in range(n_levels):
        levels.append((a_cur, u_cur))
        even_a = a_cur[:, 0::2]
        odd_a = a_cur[:, 1::2]
        even_u = u_cur[:, 0::2]
        odd_u = u_cur[:, 1::2]
        a_cur = odd_a * even_a
        u_cur = odd_a * even_u + odd_u

    # Down-sweep: pure functional expansion (zero strided slice mutation, zero odd-tail guards).
    res_u = u_cur
    for idx in range(n_levels - 1, -1, -1):
        a_lvl, u_lvl = levels[idx]
        lvl_len = a_lvl.shape[1]
        if idx == n_levels - 1:
            even_out = u_lvl[:, :1]
        else:
            even_tail = a_lvl[:, 2::2] * res_u[:, :-1] + u_lvl[:, 2::2]
            even_out = torch.cat([u_lvl[:, :1], even_tail], dim=1)
        res_u = torch.stack([even_out, res_u], dim=2).reshape(bsz, lvl_len, d_state)

    return res_u[:, :seq_len, :].contiguous()


def _linear_scan_forward_dispatch(
    a: Tensor,
    u: Tensor,
    h_init: Tensor | None = None,
) -> Tensor:
    """Dispatch fp32 CUDA scans (L >= 2) to fused Triton when enabled, else portable Blelloch."""
    if _should_use_triton_scan(a, u):
        return _triton_linear_scan_forward(a, u, h_init)
    return _blelloch_scan_forward(a, u, h_init)


class _ParallelLinearScanFn(torch.autograd.Function):
    """Custom autograd parallel linear scan with O(L) reverse-scan backward in fp32/fp64."""

    @staticmethod
    def forward(
        ctx: Any,
        a: Tensor,
        u: Tensor,
        h_init: Tensor | None = None,
    ) -> Tensor:
        if a.ndim != 3 or u.ndim != 3:
            raise ValueError(
                f"Expected 3D (B, L, D) tensors for parallel_linear_scan, got a={tuple(a.shape)}, u={tuple(u.shape)}"
            )
        if a.shape != u.shape:
            raise ValueError(f"Shape mismatch: a={tuple(a.shape)} vs u={tuple(u.shape)}")

        work_dtype = torch.float64 if a.dtype == torch.float64 else torch.float32
        a_w = a.to(dtype=work_dtype)
        u_w = u.to(dtype=work_dtype)
        h0_w = None if h_init is None else h_init.to(dtype=work_dtype)
        if h0_w is not None and h0_w.shape != (a.shape[0], a.shape[2]):
            raise ValueError(
                f"h_init shape {tuple(h0_w.shape)} != expected {(a.shape[0], a.shape[2])}"
            )

        h_w = _linear_scan_forward_dispatch(a_w, u_w, h0_w)

        ctx.a_dtype = a.dtype
        ctx.u_dtype = u.dtype
        ctx.h0_dtype = None if h_init is None else h_init.dtype
        ctx.has_init = h0_w is not None
        if h0_w is not None:
            ctx.save_for_backward(a_w, h_w, h0_w)
        else:
            ctx.save_for_backward(a_w, h_w)
        return h_w

    @staticmethod
    def backward(ctx: Any, grad_h: Tensor) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
        if ctx.has_init:
            a_w, h_w, h0_w = ctx.saved_tensors
        else:
            a_w, h_w = ctx.saved_tensors
            h0_w = None

        work_dtype = a_w.dtype
        g_w = grad_h.to(dtype=work_dtype)
        seq_len = a_w.shape[1]

        if seq_len == 0:
            grad_a = torch.empty_like(a_w, dtype=ctx.a_dtype) if ctx.needs_input_grad[0] else None
            grad_u = torch.empty_like(g_w, dtype=ctx.u_dtype) if ctx.needs_input_grad[1] else None
            grad_h0 = (
                torch.zeros_like(h0_w, dtype=ctx.h0_dtype)
                if (h0_w is not None and ctx.needs_input_grad[2])
                else None
            )
            return grad_a, grad_u, grad_h0

        if seq_len == 1:
            delta = g_w
        else:
            # Reverse recurrence: delta_k = g_k + a_{k+1} * delta_{k+1}
            zeros_last = torch.zeros_like(a_w[:, :1])
            a_next = torch.cat([a_w[:, 1:], zeros_last], dim=1)
            a_rev = torch.flip(a_next, dims=[1])
            g_rev = torch.flip(g_w, dims=[1])
            delta_rev = _linear_scan_forward_dispatch(a_rev, g_rev, h_init=None)
            delta = torch.flip(delta_rev, dims=[1])

        grad_a: Tensor | None = None
        grad_u: Tensor | None = None
        grad_h0: Tensor | None = None

        if ctx.needs_input_grad[0]:
            h_prev0 = torch.zeros_like(h_w[:, :1]) if h0_w is None else h0_w.unsqueeze(1)
            h_prev = h_prev0 if seq_len == 1 else torch.cat([h_prev0, h_w[:, :-1]], dim=1)
            grad_a = (delta * h_prev).to(dtype=ctx.a_dtype)

        if ctx.needs_input_grad[1]:
            grad_u = delta.to(dtype=ctx.u_dtype)

        if h0_w is not None and ctx.needs_input_grad[2]:
            grad_h0 = (delta[:, 0] * a_w[:, 0]).to(dtype=ctx.h0_dtype)

        return grad_a, grad_u, grad_h0


_parallel_linear_scan_fn = _ParallelLinearScanFn.apply

_USE_CUSTOM_OP_SCAN: bool = hasattr(torch, "library") and hasattr(torch.library, "custom_op")

if _USE_CUSTOM_OP_SCAN:

    @torch.library.custom_op(
        "liquid_mania::parallel_linear_scan",
        mutates_args=(),
        schema="(Tensor a, Tensor u, Tensor? h_init=None) -> Tensor",
    )
    def _parallel_linear_scan_op(
        a: Tensor,
        u: Tensor,
        h_init: Tensor | None = None,
    ) -> Tensor:
        if a.ndim != 3 or u.ndim != 3:
            raise ValueError(
                f"Expected 3D (B, L, D) tensors for parallel_linear_scan, got a={tuple(a.shape)}, u={tuple(u.shape)}"
            )
        if a.shape != u.shape:
            raise ValueError(f"Shape mismatch: a={tuple(a.shape)} vs u={tuple(u.shape)}")
        work_dtype = torch.float64 if a.dtype == torch.float64 else torch.float32
        a_w = a.to(dtype=work_dtype)
        u_w = u.to(dtype=work_dtype)
        h0_w = None if h_init is None else h_init.to(dtype=work_dtype)
        if h0_w is not None and h0_w.shape != (a.shape[0], a.shape[2]):
            raise ValueError(
                f"h_init shape {tuple(h0_w.shape)} != expected {(a.shape[0], a.shape[2])}"
            )
        return _linear_scan_forward_dispatch(a_w, u_w, h0_w)

    @_parallel_linear_scan_op.register_fake
    def _parallel_linear_scan_fake(
        a: Tensor,
        u: Tensor,
        h_init: Tensor | None = None,
    ) -> Tensor:
        work_dtype = torch.float64 if a.dtype == torch.float64 else torch.float32
        return torch.empty(u.shape, dtype=work_dtype, device=u.device)

    def _parallel_linear_scan_setup_context(ctx: Any, inputs: tuple[Any, ...], output: Tensor) -> None:
        a, u, h_init = inputs
        ctx.a_dtype = a.dtype
        ctx.u_dtype = u.dtype
        ctx.h0_dtype = None if h_init is None else h_init.dtype
        ctx.has_init = h_init is not None
        if h_init is not None:
            ctx.save_for_backward(a, output, h_init)
        else:
            ctx.save_for_backward(a, output)

    def _parallel_linear_scan_backward(
        ctx: Any, grad_h: Tensor
    ) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
        if ctx.has_init:
            a_raw, h_w, h0_raw = ctx.saved_tensors
        else:
            a_raw, h_w = ctx.saved_tensors
            h0_raw = None
        work_dtype = h_w.dtype
        a_w = a_raw.to(dtype=work_dtype)
        h0_w = None if h0_raw is None else h0_raw.to(dtype=work_dtype)
        g_w = grad_h.to(dtype=work_dtype)
        seq_len = a_w.shape[1]
        if seq_len == 0:
            grad_a = torch.empty(a_w.shape, dtype=ctx.a_dtype, device=a_w.device) if ctx.needs_input_grad[0] else None
            grad_u = torch.empty(g_w.shape, dtype=ctx.u_dtype, device=g_w.device) if ctx.needs_input_grad[1] else None
            grad_h0 = (
                torch.zeros_like(h0_w, dtype=ctx.h0_dtype)
                if (h0_w is not None and ctx.needs_input_grad[2])
                else None
            )
            return grad_a, grad_u, grad_h0
        if seq_len == 1:
            delta = g_w
        else:
            zeros_last = torch.zeros_like(a_w[:, :1])
            a_next = torch.cat([a_w[:, 1:], zeros_last], dim=1)
            a_rev = torch.flip(a_next, dims=[1])
            g_rev = torch.flip(g_w, dims=[1])
            delta_rev = _parallel_linear_scan_op(a_rev, g_rev, None)
            delta = torch.flip(delta_rev, dims=[1])
        grad_a: Tensor | None = None
        grad_u: Tensor | None = None
        grad_h0: Tensor | None = None
        if ctx.needs_input_grad[0]:
            h_prev0 = torch.zeros_like(h_w[:, :1]) if h0_w is None else h0_w.unsqueeze(1)
            h_prev = h_prev0 if seq_len == 1 else torch.cat([h_prev0, h_w[:, :-1]], dim=1)
            grad_a = (delta * h_prev).to(dtype=ctx.a_dtype)
        if ctx.needs_input_grad[1]:
            grad_u = delta.to(dtype=ctx.u_dtype)
        if h0_w is not None and ctx.needs_input_grad[2]:
            grad_h0 = (delta[:, 0] * a_w[:, 0]).to(dtype=ctx.h0_dtype)
        return grad_a, grad_u, grad_h0

    _parallel_linear_scan_op.register_autograd(
        _parallel_linear_scan_backward,
        setup_context=_parallel_linear_scan_setup_context,
    )


def parallel_linear_scan(
    a: Tensor,
    u: Tensor,
    h_init: Tensor | None = None,
) -> Tensor:
    """Solve ``h_k = a_k * h_{k-1} + u_k`` via portable fp32 Blelloch scan + reverse-scan bwd."""
    if _USE_CUSTOM_OP_SCAN:
        return _parallel_linear_scan_op(a, u, h_init)
    return _parallel_linear_scan_fn(a, u, h_init)


def _log_uniform_tensor(lo: float, hi: float, n: int) -> Tensor:
    if lo <= 0.0 or hi <= 0.0 or lo > hi:
        raise ValueError(f"Timescale range must satisfy 0 < lo <= hi, got ({lo}, {hi})")
    if n == 1:
        return torch.tensor([0.5 * (math.log(lo) + math.log(hi))], dtype=torch.float32)
    return torch.linspace(math.log(lo), math.log(hi), n, dtype=torch.float32)


def _as_seq_delta(dt: Tensor, bsz: int, seq_len: int, dtype: torch.dtype) -> Tensor:
    if dt.ndim == 2 and dt.shape == (bsz, seq_len):
        return dt.to(dtype=dtype).clamp_min(0.0).unsqueeze(-1)
    if dt.ndim == 3 and dt.shape == (bsz, seq_len, 1):
        return dt.to(dtype=dtype).clamp_min(0.0)
    raise ValueError(
        f"Expected delta tensor shape {(bsz, seq_len)} or {(bsz, seq_len, 1)}, got {tuple(dt.shape)}"
    )


def _as_step_delta(dt: Tensor, bsz: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    t = dt.to(device=device, dtype=dtype).clamp_min(0.0)
    if t.ndim == 0:
        return t.view(1, 1).expand(bsz, 1)
    if t.ndim == 1 and t.shape[0] == bsz:
        return t.unsqueeze(-1)
    if t.ndim == 2 and t.shape == (bsz, 1):
        return t
    raise ValueError(
        f"Expected step delta shape (), ({bsz},), or ({bsz}, 1), got {tuple(dt.shape)}"
    )


try:
    torch.is_autocast_enabled("cpu")
    _HAS_AUTOCAST_DEVICE_ARG: bool = True
except TypeError:  # pragma: no cover
    _HAS_AUTOCAST_DEVICE_ARG = False


def _autocast_active(device_type: str) -> bool:
    if _HAS_AUTOCAST_DEVICE_ARG:
        return bool(torch.is_autocast_enabled(device_type))
    if device_type == "cpu":
        return bool(torch.is_autocast_cpu_enabled())
    return bool(torch.is_autocast_enabled())


class ContinuousLiquidScan(nn.Module):
    """Unified dual-clock continuous-time liquid recurrence (SPEC-liquid-v4-model.md §3.2 & §3.4).

    Computes strictly in ``fp32`` (even under ``bf16``/``fp16`` AMP):
    ``r_k = dt_sec_k / tau_phys(x_k) + dt_beat_k / tau_beat(x_k) (+ extra_rate_k on :d_z)``
    ``a_k = exp(-r_k)``, ``u_k = (-expm1(-r_k)) * silu(W_h x_k)``
    ``h_k = a_k * h_{k-1} + u_k``

    Unified boundary & padding guarantees:
    - First valid step (``k = 0`` forward, ``k = L - 1`` reverse) when ``h_init is None``:
      ``a_first = 0.0``, ``u_first = h_tilde(x_first)``.
    - Padded positions (``k >= L``): ``a_k = 1.0``, ``u_k = 0.0`` in both directions.
    """

    def __init__(
        self,
        d_in: int,
        d_state: int,
        tau_phys_range: tuple[float, float],
        tau_beat_range: tuple[float, float],
        *,
        d_z: int = 0,
        tau_beat_z_range: tuple[float, float] | None = None,
    ) -> None:
        super().__init__()
        if d_in <= 0 or d_state <= 0:
            raise ValueError(f"d_in and d_state must be positive, got ({d_in}, {d_state})")
        if d_z < 0 or d_z > d_state:
            raise ValueError(f"d_z must satisfy 0 <= d_z <= d_state ({d_state}), got {d_z}")
        if tau_beat_z_range is not None and d_z == 0:
            raise ValueError("tau_beat_z_range requires d_z > 0")

        self.d_in = int(d_in)
        self.d_state = int(d_state)
        self.d_z = int(d_z)
        self.tau_phys_range = (float(tau_phys_range[0]), float(tau_phys_range[1]))
        self.tau_beat_range = (float(tau_beat_range[0]), float(tau_beat_range[1]))
        self.tau_beat_z_range = (
            None
            if tau_beat_z_range is None
            else (float(tau_beat_z_range[0]), float(tau_beat_z_range[1]))
        )

        # Fused linear projection for (W_h, W_tau_phys, W_tau_beat) — exact 3*d_in*d_state params
        self.in_proj = nn.Linear(self.d_in, 3 * self.d_state, bias=False)
        self.h_bias = nn.Parameter(torch.zeros(self.d_state))

        log_tau0_phys = _log_uniform_tensor(
            self.tau_phys_range[0], self.tau_phys_range[1], self.d_state
        )
        if self.d_z > 0 and self.tau_beat_z_range is not None:
            z_init = _log_uniform_tensor(
                self.tau_beat_z_range[0], self.tau_beat_z_range[1], self.d_z
            )
            rem = self.d_state - self.d_z
            if rem > 0:
                rest_init = _log_uniform_tensor(
                    self.tau_beat_range[0], self.tau_beat_range[1], rem
                )
                log_tau0_beat = torch.cat([z_init, rest_init], dim=0)
            else:
                log_tau0_beat = z_init
        else:
            log_tau0_beat = _log_uniform_tensor(
                self.tau_beat_range[0], self.tau_beat_range[1], self.d_state
            )

        self.log_tau0_phys = nn.Parameter(log_tau0_phys)
        self.log_tau0_beat = nn.Parameter(log_tau0_beat)

    def _project_params(
        self, x: Tensor, work_dtype: torch.dtype
    ) -> tuple[Tensor, Tensor, Tensor]:
        x_in = x
        if not _autocast_active(x.device.type) and x_in.dtype != self.in_proj.weight.dtype:
            x_in = x_in.to(dtype=self.in_proj.weight.dtype)
        proj = self.in_proj(x_in).to(dtype=work_dtype)
        h_raw, tau_phys_raw, tau_beat_raw = proj.chunk(3, dim=-1)

        h_tilde = F.silu(h_raw + self.h_bias.to(dtype=work_dtype))
        log_tau_phys = torch.clamp(
            self.log_tau0_phys.to(dtype=work_dtype) + tau_phys_raw,
            min=_LOG_TAU_PHYS_MIN,
            max=_LOG_TAU_PHYS_MAX,
        )
        log_tau_beat = torch.clamp(
            self.log_tau0_beat.to(dtype=work_dtype) + tau_beat_raw,
            min=_LOG_TAU_BEAT_MIN,
            max=_LOG_TAU_BEAT_MAX,
        )
        tau_phys = torch.exp(log_tau_phys)
        tau_beat = torch.exp(log_tau_beat)
        return h_tilde, tau_phys, tau_beat

    def _add_extra_rate(self, r: Tensor, extra_rate: Tensor, work_dtype: torch.dtype) -> Tensor:
        if self.d_z <= 0:
            raise ValueError("extra_rate passed to ContinuousLiquidScan with d_z == 0")
        if extra_rate.shape[:-1] != r.shape[:-1] or extra_rate.shape[-1] != self.d_z:
            raise ValueError(
                f"extra_rate shape {tuple(extra_rate.shape)} incompatible with "
                f"prefix {tuple(r.shape[:-1])} and d_z={self.d_z}"
            )
        extra_w = extra_rate.to(dtype=work_dtype)
        if self.d_z == self.d_state:
            return r + extra_w
        return r + F.pad(extra_w, (0, self.d_state - self.d_z))

    def forward(
        self,
        x: Tensor,
        dt_sec: Tensor,
        dt_beat: Tensor,
        lengths: Tensor | None = None,
        *,
        reverse: bool = False,
        extra_rate: Tensor | None = None,
        h_init: Tensor | None = None,
    ) -> Tensor:
        """Run parallel associative liquid scan over ``x`` of shape ``(B, L, d_in)``."""
        if x.ndim != 3 or x.shape[-1] != self.d_in:
            raise ValueError(f"Expected x shape (B, L, {self.d_in}), got {tuple(x.shape)}")
        bsz, seq_len, _ = x.shape
        work_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        if seq_len == 0:
            return x.new_empty((bsz, 0, self.d_state), dtype=work_dtype)

        h_tilde, tau_phys, tau_beat = self._project_params(x, work_dtype)
        dt_s = _as_seq_delta(dt_sec, bsz, seq_len, work_dtype)
        dt_b = _as_seq_delta(dt_beat, bsz, seq_len, work_dtype)

        r = dt_s / tau_phys + dt_b / tau_beat
        if extra_rate is not None:
            r = self._add_extra_rate(r, extra_rate, work_dtype)

        a = torch.exp(-r)
        u = (-torch.expm1(-r)) * h_tilde

        positions = torch.arange(seq_len, device=x.device).unsqueeze(0)
        if lengths is not None:
            if lengths.ndim != 1 or lengths.shape[0] != bsz:
                raise ValueError(f"Expected lengths shape ({bsz},), got {tuple(lengths.shape)}")
            len_col = lengths.to(device=x.device, dtype=torch.long).unsqueeze(1)
            valid_mask = positions < len_col
        else:
            len_col = None
            valid_mask = None

        # 1) Unified first-valid-step rule (when starting from zero state): a_first=0, u_first=h_tilde
        if h_init is None:
            if len_col is None:
                first_mask = positions == (seq_len - 1 if reverse else 0)
            elif reverse:
                last_valid = (len_col - 1).clamp_min(0)
                first_mask = (positions == last_valid) & (len_col > 0)
            else:
                first_mask = (positions == 0) & (len_col > 0)
            first_3d = first_mask.unsqueeze(-1)
            a = torch.where(first_3d, torch.zeros_like(a), a)
            u = torch.where(first_3d, h_tilde, u)

        # 2) Unified padding rule (k >= L): a_k = 1.0, u_k = 0.0 in BOTH directions
        if valid_mask is not None:
            valid_3d = valid_mask.unsqueeze(-1)
            a = torch.where(valid_3d, a, torch.ones_like(a))
            u = torch.where(valid_3d, u, torch.zeros_like(u))

        h0_w = None if h_init is None else h_init.to(dtype=work_dtype)
        if reverse:
            a_rev = torch.flip(a, dims=[1])
            u_rev = torch.flip(u, dims=[1])
            h_rev = parallel_linear_scan(a_rev, u_rev, h_init=h0_w)
            return torch.flip(h_rev, dims=[1])
        return parallel_linear_scan(a, u, h_init=h0_w)

    def step(
        self,
        x_t: Tensor,
        dt_sec_t: Tensor,
        dt_beat_t: Tensor,
        state_prev: Tensor | None,
        *,
        is_first_step: bool = False,
        extra_rate_t: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Single-step continuous-time autoregressive update returning ``(h_t, next_state)`` in fp32."""
        if x_t.ndim != 2 or x_t.shape[-1] != self.d_in:
            raise ValueError(f"Expected x_t shape (B, {self.d_in}), got {tuple(x_t.shape)}")
        bsz = x_t.shape[0]
        work_dtype = torch.float64 if x_t.dtype == torch.float64 else torch.float32

        h_tilde, tau_phys, tau_beat = self._project_params(x_t, work_dtype)
        if is_first_step:
            h_t = h_tilde
            return h_t, h_t

        if state_prev is None:
            raise ValueError("state_prev must be provided when is_first_step=False")
        if state_prev.shape != (bsz, self.d_state):
            raise ValueError(
                f"Expected state_prev shape {(bsz, self.d_state)}, got {tuple(state_prev.shape)}"
            )

        dt_s = _as_step_delta(dt_sec_t, bsz, x_t.device, work_dtype)
        dt_b = _as_step_delta(dt_beat_t, bsz, x_t.device, work_dtype)
        r = dt_s / tau_phys + dt_b / tau_beat
        if extra_rate_t is not None:
            r = self._add_extra_rate(r, extra_rate_t, work_dtype)

        a = torch.exp(-r)
        u = (-torch.expm1(-r)) * h_tilde
        h_t = a * state_prev.to(dtype=work_dtype) + u
        return h_t, h_t

    def extra_repr(self) -> str:
        return (
            f"d_in={self.d_in}, d_state={self.d_state}, d_z={self.d_z}, "
            f"tau_phys_range={self.tau_phys_range}, tau_beat_range={self.tau_beat_range}"
        )
