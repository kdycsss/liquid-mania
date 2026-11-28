"""High-speed exact CfC sequence scan via custom Autograd + Triton fused gates + batched GEMM backward."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False

_TRITON_RUNTIME_FAILED = False


def triton_cfc_available() -> bool:
    """Return True when Triton kernels are importable and have not failed at runtime."""
    return bool(HAS_TRITON and not _TRITON_RUNTIME_FAILED)


if HAS_TRITON:

    @triton.jit
    def _lstm_gate_fwd_kernel(
        z_ptr,
        c_prev_ptr,
        h_out_ptr,
        c_out_ptr,
        D: tl.constexpr,
        total,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < total
        row = offs // D
        col = offs % D
        base = row * (4 * D) + col

        z0 = tl.load(z_ptr + base, mask=mask, other=0.0).to(tl.float32)
        z1 = tl.load(z_ptr + base + D, mask=mask, other=0.0).to(tl.float32)
        z2 = tl.load(z_ptr + base + 2 * D, mask=mask, other=0.0).to(tl.float32)
        z3 = tl.load(z_ptr + base + 3 * D, mask=mask, other=0.0).to(tl.float32)
        c_prev = tl.load(c_prev_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        a = 2.0 * tl.sigmoid(2.0 * z0) - 1.0
        ig = tl.sigmoid(z1)
        fg = tl.sigmoid(z2 + 1.0)
        og = tl.sigmoid(z3)

        c_new = c_prev * fg + a * ig
        h_new = (2.0 * tl.sigmoid(2.0 * c_new) - 1.0) * og

        tl.store(c_out_ptr + offs, c_new, mask=mask)
        tl.store(h_out_ptr + offs, h_new, mask=mask)

    @triton.jit
    def _lecun_fwd_kernel(
        p_ptr,
        bb_out_ptr,
        total,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < total
        p = tl.load(p_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        bb = 1.7159 * (2.0 * tl.sigmoid(1.332 * p) - 1.0)
        tl.store(bb_out_ptr + offs, bb, mask=mask)

    @triton.jit
    def _cfc_gate_fwd_kernel(
        q_ptr,
        ts_ptr,
        h_out_ptr,
        D: tl.constexpr,
        total,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < total
        row = offs // D
        col = offs % D
        base = row * (4 * D) + col

        q0 = tl.load(q_ptr + base, mask=mask, other=0.0).to(tl.float32)
        q1 = tl.load(q_ptr + base + D, mask=mask, other=0.0).to(tl.float32)
        q2 = tl.load(q_ptr + base + 2 * D, mask=mask, other=0.0).to(tl.float32)
        q3 = tl.load(q_ptr + base + 3 * D, mask=mask, other=0.0).to(tl.float32)
        dt = tl.load(ts_ptr + row, mask=mask, other=0.0).to(tl.float32)

        g1 = 2.0 * tl.sigmoid(2.0 * q0) - 1.0
        g2 = 2.0 * tl.sigmoid(2.0 * q1) - 1.0
        ti = tl.sigmoid(q2 * dt + q3)
        h_new = g1 * (1.0 - ti) + ti * g2
        tl.store(h_out_ptr + offs, h_new, mask=mask)

    @triton.jit
    def _cfc_gate_bwd_kernel(
        dh_ptr,
        gout_ptr,
        q_ptr,
        ts_ptr,
        dq_ptr,
        D: tl.constexpr,
        total,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < total
        row = offs // D
        col = offs % D
        base = row * (4 * D) + col

        dh = tl.load(dh_ptr + offs, mask=mask, other=0.0).to(tl.float32) + tl.load(
            gout_ptr + offs, mask=mask, other=0.0
        ).to(tl.float32)
        q0 = tl.load(q_ptr + base, mask=mask, other=0.0).to(tl.float32)
        q1 = tl.load(q_ptr + base + D, mask=mask, other=0.0).to(tl.float32)
        q2 = tl.load(q_ptr + base + 2 * D, mask=mask, other=0.0).to(tl.float32)
        q3 = tl.load(q_ptr + base + 3 * D, mask=mask, other=0.0).to(tl.float32)
        dt = tl.load(ts_ptr + row, mask=mask, other=0.0).to(tl.float32)

        g1 = 2.0 * tl.sigmoid(2.0 * q0) - 1.0
        g2 = 2.0 * tl.sigmoid(2.0 * q1) - 1.0
        ti = tl.sigmoid(q2 * dt + q3)

        dq0 = dh * (1.0 - ti) * (1.0 - g1 * g1)
        dq1 = dh * ti * (1.0 - g2 * g2)
        dti = dh * (g2 - g1) * ti * (1.0 - ti)
        dq2 = dti * dt
        dq3 = dti

        tl.store(dq_ptr + base, dq0, mask=mask)
        tl.store(dq_ptr + base + D, dq1, mask=mask)
        tl.store(dq_ptr + base + 2 * D, dq2, mask=mask)
        tl.store(dq_ptr + base + 3 * D, dq3, mask=mask)

    @triton.jit
    def _lecun_bwd_kernel(
        db_ptr,
        bb_ptr,
        dp_ptr,
        total,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < total
        db = tl.load(db_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        bb = tl.load(bb_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        t_val = bb * (1.0 / 1.7159)
        dp = db * (1.7159 * 0.666) * (1.0 - t_val * t_val)
        tl.store(dp_ptr + offs, dp, mask=mask)

    @triton.jit
    def _lstm_gate_bwd_kernel(
        dh_t_ptr,
        dc_ptr,
        z_ptr,
        c_prev_ptr,
        c_cur_ptr,
        dz_ptr,
        dc_prev_ptr,
        D: tl.constexpr,
        total,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < total
        row = offs // D
        col = offs % D
        base = row * (4 * D) + col

        dh_t = tl.load(dh_t_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dc_in = tl.load(dc_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        z0 = tl.load(z_ptr + base, mask=mask, other=0.0).to(tl.float32)
        z1 = tl.load(z_ptr + base + D, mask=mask, other=0.0).to(tl.float32)
        z2 = tl.load(z_ptr + base + 2 * D, mask=mask, other=0.0).to(tl.float32)
        z3 = tl.load(z_ptr + base + 3 * D, mask=mask, other=0.0).to(tl.float32)
        c_prev = tl.load(c_prev_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        c_cur = tl.load(c_cur_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        a = 2.0 * tl.sigmoid(2.0 * z0) - 1.0
        ig = tl.sigmoid(z1)
        fg = tl.sigmoid(z2 + 1.0)
        og = tl.sigmoid(z3)
        u = 2.0 * tl.sigmoid(2.0 * c_cur) - 1.0

        dc_tot = dc_in + dh_t * og * (1.0 - u * u)
        dz0 = dc_tot * ig * (1.0 - a * a)
        dz1 = dc_tot * a * ig * (1.0 - ig)
        dz2 = dc_tot * c_prev * fg * (1.0 - fg)
        dz3 = dh_t * u * og * (1.0 - og)
        dc_prev = dc_tot * fg

        tl.store(dz_ptr + base, dz0, mask=mask)
        tl.store(dz_ptr + base + D, dz1, mask=mask)
        tl.store(dz_ptr + base + 2 * D, dz2, mask=mask)
        tl.store(dz_ptr + base + 3 * D, dz3, mask=mask)
        tl.store(dc_prev_ptr + offs, dc_prev, mask=mask)


def _lstm_gate_fwd_torch(
    z: torch.Tensor, c_prev: torch.Tensor, h_out: torch.Tensor, c_out: torch.Tensor
) -> None:
    z0, z1, z2, z3 = z.chunk(4, 1)
    a = torch.tanh(z0)
    ig = torch.sigmoid(z1)
    fg = torch.sigmoid(z2 + 1.0)
    og = torch.sigmoid(z3)
    c_new = c_prev * fg + a * ig
    c_out.copy_(c_new)
    h_out.copy_(torch.tanh(c_new) * og)


def _lecun_fwd_torch(p: torch.Tensor, bb_out: torch.Tensor) -> None:
    bb_out.copy_(1.7159 * torch.tanh(0.666 * p))


def _cfc_gate_fwd_torch(q: torch.Tensor, ts: torch.Tensor, h_out: torch.Tensor) -> None:
    q0, q1, q2, q3 = q.chunk(4, 1)
    g1 = torch.tanh(q0)
    g2 = torch.tanh(q1)
    ti = torch.sigmoid(q2 * ts + q3)
    h_out.copy_(g1 * (1.0 - ti) + ti * g2)


def _cfc_gate_bwd_torch(
    dh: torch.Tensor, gout: torch.Tensor, q: torch.Tensor, ts: torch.Tensor, dq: torch.Tensor
) -> None:
    dh_tot = dh + gout
    q0, q1, q2, q3 = q.chunk(4, 1)
    g1 = torch.tanh(q0)
    g2 = torch.tanh(q1)
    ti = torch.sigmoid(q2 * ts + q3)
    dti = dh_tot * (g2 - g1) * ti * (1.0 - ti)
    dim = q0.shape[1]
    dq[:, :dim].copy_(dh_tot * (1.0 - ti) * (1.0 - g1 * g1))
    dq[:, dim : 2 * dim].copy_(dh_tot * ti * (1.0 - g2 * g2))
    dq[:, 2 * dim : 3 * dim].copy_(dti * ts)
    dq[:, 3 * dim :].copy_(dti)


def _lecun_bwd_torch(db: torch.Tensor, bb: torch.Tensor, dp: torch.Tensor) -> None:
    t_val = bb * (1.0 / 1.7159)
    dp.copy_(db * (1.7159 * 0.666) * (1.0 - t_val * t_val))


def _lstm_gate_bwd_torch(
    dh_t: torch.Tensor,
    dc: torch.Tensor,
    z: torch.Tensor,
    c_prev: torch.Tensor,
    c_cur: torch.Tensor,
    dz: torch.Tensor,
    dc_prev: torch.Tensor,
) -> None:
    z0, z1, z2, z3 = z.chunk(4, 1)
    a = torch.tanh(z0)
    ig = torch.sigmoid(z1)
    fg = torch.sigmoid(z2 + 1.0)
    og = torch.sigmoid(z3)
    u = torch.tanh(c_cur)
    dc_tot = dc + dh_t * og * (1.0 - u * u)
    dim = z0.shape[1]
    dz[:, :dim].copy_(dc_tot * ig * (1.0 - a * a))
    dz[:, dim : 2 * dim].copy_(dc_tot * a * ig * (1.0 - ig))
    dz[:, 2 * dim : 3 * dim].copy_(dc_tot * c_prev * fg * (1.0 - fg))
    dz[:, 3 * dim :].copy_(dh_t * u * og * (1.0 - og))
    dc_prev.copy_(dc_tot * fg)


def _launch_triton_or_fallback(fn: Any, args: tuple[Any, ...], fallback_fn: Any, fb_args: tuple[Any, ...]) -> None:
    global _TRITON_RUNTIME_FAILED
    if triton_cfc_available():
        try:
            fn(*args)
            return
        except Exception:
            _TRITON_RUNTIME_FAILED = True
    fallback_fn(*fb_args)


class _FastCfCMixedFn(torch.autograd.Function):
    """Exact analytical BPTT for ncps.torch.CfC(mixed_memory=True) with batched post-loop weight GEMMs."""

    @staticmethod
    def forward(
        ctx: Any,
        lstm_in: torch.Tensor,
        bb_in: torch.Tensor,
        ts_seq: torch.Tensor,
        h0: torch.Tensor,
        c0: torch.Tensor,
        lstm_rec_w: torch.Tensor,
        bb_rec_w: torch.Tensor,
        w4: torch.Tensor,
        b4: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        lstm_in = lstm_in.contiguous()
        bb_in = bb_in.contiguous()
        ts_seq = ts_seq.contiguous()
        h0 = h0.contiguous()
        c0 = c0.contiguous()
        lstm_rec_w = lstm_rec_w.contiguous()
        bb_rec_w = bb_rec_w.contiguous()
        w4 = w4.contiguous()
        b4 = b4.contiguous()

        n_len, bsz, _ = lstm_in.shape
        dim = h0.shape[1]
        h_bb = bb_in.shape[2]
        device = lstm_in.device
        dtype = lstm_in.dtype

        use_triton = bool(triton_cfc_available() and lstm_in.is_cuda and dtype == torch.float32)

        h_all = torch.empty((n_len + 1, bsz, dim), device=device, dtype=dtype)
        c_all = torch.empty((n_len + 1, bsz, dim), device=device, dtype=dtype)
        z_all = torch.empty((n_len, bsz, 4 * dim), device=device, dtype=dtype)
        h_tilde_all = torch.empty((n_len, bsz, dim), device=device, dtype=dtype)
        p_tmp = torch.empty((bsz, h_bb), device=device, dtype=dtype)
        bb_all = torch.empty((n_len, bsz, h_bb), device=device, dtype=dtype)
        q_all = torch.empty((n_len, bsz, 4 * dim), device=device, dtype=dtype)

        h_all[0].copy_(h0)
        c_all[0].copy_(c0)

        lstm_rec_w_t = lstm_rec_w.t()
        bb_rec_w_t = bb_rec_w.t()
        w4_t = w4.t()

        block = 256
        total_d = bsz * dim
        total_h = bsz * h_bb
        grid_d = ((total_d + block - 1) // block,)
        grid_h = ((total_h + block - 1) // block,)

        for t in range(n_len):
            torch.addmm(lstm_in[t], h_all[t], lstm_rec_w_t, out=z_all[t])
            if use_triton and not _TRITON_RUNTIME_FAILED:
                _launch_triton_or_fallback(
                    lambda: _lstm_gate_fwd_kernel[grid_d](
                        z_all[t], c_all[t], h_tilde_all[t], c_all[t + 1], dim, total_d, BLOCK_SIZE=block
                    ),
                    (),
                    _lstm_gate_fwd_torch,
                    (z_all[t], c_all[t], h_tilde_all[t], c_all[t + 1]),
                )
            else:
                _lstm_gate_fwd_torch(z_all[t], c_all[t], h_tilde_all[t], c_all[t + 1])

            torch.addmm(bb_in[t], h_tilde_all[t], bb_rec_w_t, out=p_tmp)
            if use_triton and not _TRITON_RUNTIME_FAILED:
                _launch_triton_or_fallback(
                    lambda: _lecun_fwd_kernel[grid_h](p_tmp, bb_all[t], total_h, BLOCK_SIZE=block),
                    (),
                    _lecun_fwd_torch,
                    (p_tmp, bb_all[t]),
                )
            else:
                _lecun_fwd_torch(p_tmp, bb_all[t])

            torch.addmm(b4, bb_all[t], w4_t, out=q_all[t])
            if use_triton and not _TRITON_RUNTIME_FAILED:
                _launch_triton_or_fallback(
                    lambda: _cfc_gate_fwd_kernel[grid_d](
                        q_all[t], ts_seq[t], h_all[t + 1], dim, total_d, BLOCK_SIZE=block
                    ),
                    (),
                    _cfc_gate_fwd_torch,
                    (q_all[t], ts_seq[t], h_all[t + 1]),
                )
            else:
                _cfc_gate_fwd_torch(q_all[t], ts_seq[t], h_all[t + 1])

        ctx.save_for_backward(h_all, c_all, z_all, h_tilde_all, bb_all, q_all, ts_seq, lstm_rec_w, bb_rec_w, w4)
        ctx.use_triton = use_triton
        return h_all[1:].transpose(0, 1).contiguous(), h_all[n_len], c_all[n_len]

    @staticmethod
    def backward(
        ctx: Any,
        grad_out: torch.Tensor | None,
        grad_hn: torch.Tensor | None,
        grad_cn: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, ...]:
        h_all, c_all, z_all, h_tilde_all, bb_all, q_all, ts_seq, lstm_rec_w, bb_rec_w, w4 = ctx.saved_tensors
        n_len, bsz, dim = h_tilde_all.shape
        h_bb = bb_all.shape[2]
        device = h_all.device
        dtype = h_all.dtype
        use_triton = bool(ctx.use_triton and triton_cfc_available() and dtype == torch.float32)

        if grad_out is None:
            grad_out_t = torch.zeros((n_len, bsz, dim), device=device, dtype=dtype)
        else:
            grad_out_t = grad_out.transpose(0, 1).contiguous()

        dh = grad_hn.contiguous().clone() if grad_hn is not None else torch.zeros((bsz, dim), device=device, dtype=dtype)
        dc = grad_cn.contiguous().clone() if grad_cn is not None else torch.zeros((bsz, dim), device=device, dtype=dtype)
        dc_prev = torch.empty_like(dc)

        grad_z_all = torch.empty((n_len, bsz, 4 * dim), device=device, dtype=dtype)
        grad_p_all = torch.empty((n_len, bsz, h_bb), device=device, dtype=dtype)
        grad_q_all = torch.empty((n_len, bsz, 4 * dim), device=device, dtype=dtype)
        db_tmp = torch.empty((bsz, h_bb), device=device, dtype=dtype)
        dh_tilde_tmp = torch.empty((bsz, dim), device=device, dtype=dtype)

        block = 256
        total_d = bsz * dim
        total_h = bsz * h_bb
        grid_d = ((total_d + block - 1) // block,)
        grid_h = ((total_h + block - 1) // block,)

        for t in range(n_len - 1, -1, -1):
            if use_triton and not _TRITON_RUNTIME_FAILED:
                _launch_triton_or_fallback(
                    lambda: _cfc_gate_bwd_kernel[grid_d](
                        dh, grad_out_t[t], q_all[t], ts_seq[t], grad_q_all[t], dim, total_d, BLOCK_SIZE=block
                    ),
                    (),
                    _cfc_gate_bwd_torch,
                    (dh, grad_out_t[t], q_all[t], ts_seq[t], grad_q_all[t]),
                )
            else:
                _cfc_gate_bwd_torch(dh, grad_out_t[t], q_all[t], ts_seq[t], grad_q_all[t])

            torch.mm(grad_q_all[t], w4, out=db_tmp)
            if use_triton and not _TRITON_RUNTIME_FAILED:
                _launch_triton_or_fallback(
                    lambda: _lecun_bwd_kernel[grid_h](db_tmp, bb_all[t], grad_p_all[t], total_h, BLOCK_SIZE=block),
                    (),
                    _lecun_bwd_torch,
                    (db_tmp, bb_all[t], grad_p_all[t]),
                )
            else:
                _lecun_bwd_torch(db_tmp, bb_all[t], grad_p_all[t])

            torch.mm(grad_p_all[t], bb_rec_w, out=dh_tilde_tmp)
            if use_triton and not _TRITON_RUNTIME_FAILED:
                _launch_triton_or_fallback(
                    lambda: _lstm_gate_bwd_kernel[grid_d](
                        dh_tilde_tmp, dc, z_all[t], c_all[t], c_all[t + 1], grad_z_all[t], dc_prev, dim, total_d, BLOCK_SIZE=block
                    ),
                    (),
                    _lstm_gate_bwd_torch,
                    (dh_tilde_tmp, dc, z_all[t], c_all[t], c_all[t + 1], grad_z_all[t], dc_prev),
                )
            else:
                _lstm_gate_bwd_torch(dh_tilde_tmp, dc, z_all[t], c_all[t], c_all[t + 1], grad_z_all[t], dc_prev)

            dc, dc_prev = dc_prev, dc
            torch.mm(grad_z_all[t], lstm_rec_w, out=dh)
            dc.clamp_(-1e4, 1e4)
            dh.clamp_(-1e4, 1e4)

        grad_lstm_in = grad_z_all if ctx.needs_input_grad[0] else None
        grad_bb_in = grad_p_all if ctx.needs_input_grad[1] else None
        grad_ts_seq = (
            (grad_q_all[:, :, 3 * dim : 4 * dim] * q_all[:, :, 2 * dim : 3 * dim]).sum(dim=-1, keepdim=True)
            if ctx.needs_input_grad[2]
            else None
        )
        grad_h0 = dh if ctx.needs_input_grad[3] else None
        grad_c0 = dc if ctx.needs_input_grad[4] else None

        grad_lstm_rec_w = (
            torch.mm(grad_z_all.reshape(-1, 4 * dim).t(), h_all[:n_len].reshape(-1, dim))
            if ctx.needs_input_grad[5]
            else None
        )
        grad_bb_rec_w = (
            torch.mm(grad_p_all.reshape(-1, h_bb).t(), h_tilde_all.reshape(-1, dim))
            if ctx.needs_input_grad[6]
            else None
        )
        grad_w4 = (
            torch.mm(grad_q_all.reshape(-1, 4 * dim).t(), bb_all.reshape(-1, h_bb))
            if ctx.needs_input_grad[7]
            else None
        )
        grad_b4 = grad_q_all.sum(dim=(0, 1)) if ctx.needs_input_grad[8] else None

        return (
            grad_lstm_in,
            grad_bb_in,
            grad_ts_seq,
            grad_h0,
            grad_c0,
            grad_lstm_rec_w,
            grad_bb_rec_w,
            grad_w4,
            grad_b4,
        )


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
    timespans: torch.Tensor | None = None,
    hx: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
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

    out, hn, cn = _FastCfCMixedFn.apply(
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
