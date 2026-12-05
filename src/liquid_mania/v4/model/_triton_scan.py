"""Fused fp32 Triton Chunked Parallel Associative Scan for Continuous-Time Liquid Recurrence.

Implements a zero-(B,L,D)-intermediate-allocation recursive 2-read / 1-write hierarchical
parallel scan solving ``h_k = a_k * h_{k-1} + u_k`` strictly in ``fp32`` on CUDA:
- Single-block fast path (``L <= BLOCK_L``): 1 read of ``(a, u)``, 1 write of ``h``.
- Multi-chunk path (``L > BLOCK_L``, arbitrary ``L`` up to ``1,000,000+`` via recursion):
  - Pass 1: scans each ``BLOCK_L`` chunk in SRAM via ``tl.associative_scan`` with monoid
    ``(a1, u1) ⊕ (a2, u2) = (a2 * a1, a2 * u1 + u2)`` and identity padding ``(1.0, 0.0)``,
    writing only tiny ``(B, n_chunks, D)`` end-summaries ``(A_chunk, U_chunk)``.
  - Pass 2: recursively scans ``(A_chunk, U_chunk)`` across chunks (1 single block for all
    ``L <= BLOCK_L * BLOCK_L = 65,536``) to obtain exact global chunk end-states ``H_chunk_end``.
  - Pass 3: folds carry-in ``H_chunk_end[c - 1]`` (or ``h_init`` for ``c == 0``) into the first
    element of each chunk, rescans in SRAM, and writes final ``h`` once.

Lazy-guarded ``triton`` import ensures zero import errors on Windows / CPU-only hosts.
Zero ``ncps``, ``beat_this``, ``torchaudio``, ``v4.eval``, ``flex_attention``, or legacy imports.
"""

import os

import torch
from torch import Tensor
import torch.nn.functional as F

TRITON_SCAN_BLOCK_L: int = 256
TRITON_SCAN_BLOCK_D: int = 32
_TRITON_NUM_WARPS: int = 8

try:
    import triton
    import triton.language as tl

    _HAS_TRITON: bool = True
except Exception:  # pragma: no cover - Triton unavailable on Windows/CPU hosts
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


def _should_use_triton_scan(a: Tensor, u: Tensor) -> bool:
    """Return True iff the fused fp32 Triton parallel scan should execute for ``(a, u)``."""
    if not _HAS_TRITON:
        return False
    if os.environ.get("LIQUID_DISABLE_TRITON_SCAN", "0") == "1":
        return False
    if not (a.is_cuda and u.is_cuda):
        return False
    if a.dtype != torch.float32 or u.dtype != torch.float32:
        return False
    if len(a.shape) != 3 or a.shape[1] < 2 or a.numel() == 0:
        return False
    return True


if _HAS_TRITON:  # pragma: no cover - executed on Linux/CUDA hosts with Triton installed

    @triton.jit
    def _linear_scan_combine(a_left, u_left, a_right, u_right):
        # Monoid for h_k = a_k * h_{k-1} + u_k: (a1, u1) ⊕ (a2, u2) = (a2 * a1, a2 * u1 + u2)
        return a_right * a_left, a_right * u_left + u_right

    @triton.jit
    def _scan_single_block_kernel(
        a_ptr,
        u_ptr,
        h_init_ptr,
        out_ptr,
        L,
        D,
        stride_ab,
        stride_al,
        stride_ad,
        stride_ub,
        stride_ul,
        stride_ud,
        stride_hb,
        stride_hd,
        stride_ob,
        stride_ol,
        stride_od,
        HAS_H_INIT: tl.constexpr,
        BLOCK_L: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        d_blk = tl.program_id(0).to(tl.int64)
        b = tl.program_id(1).to(tl.int64)

        offs_l = tl.arange(0, BLOCK_L).to(tl.int64)
        offs_d = d_blk * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)

        mask_t = offs_l < L
        mask_d = offs_d < D
        mask = mask_t[:, None] & mask_d[None, :]

        a_ptrs = a_ptr + b * stride_ab + offs_l[:, None] * stride_al + offs_d[None, :] * stride_ad
        u_ptrs = u_ptr + b * stride_ub + offs_l[:, None] * stride_ul + offs_d[None, :] * stride_ud
        a_val = tl.load(a_ptrs, mask=mask, other=1.0).to(tl.float32)
        u_val = tl.load(u_ptrs, mask=mask, other=0.0).to(tl.float32)

        if HAS_H_INIT:
            h0_ptrs = h_init_ptr + b * stride_hb + offs_d * stride_hd
            h0 = tl.load(h0_ptrs, mask=mask_d, other=0.0).to(tl.float32)
            u_val = tl.where(offs_l[:, None] == 0, a_val * h0[None, :] + u_val, u_val)

        _, h_scan = tl.associative_scan((a_val, u_val), 0, _linear_scan_combine)

        out_ptrs = out_ptr + b * stride_ob + offs_l[:, None] * stride_ol + offs_d[None, :] * stride_od
        tl.store(out_ptrs, h_scan, mask=mask)

    @triton.jit
    def _scan_chunk_reduce_kernel(
        a_ptr,
        u_ptr,
        h_init_ptr,
        a_chunk_ptr,
        u_chunk_ptr,
        L,
        D,
        stride_ab,
        stride_al,
        stride_ad,
        stride_ub,
        stride_ul,
        stride_ud,
        stride_hb,
        stride_hd,
        stride_cb,
        stride_cc,
        stride_cd,
        HAS_H_INIT: tl.constexpr,
        BLOCK_L: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        c = tl.program_id(0).to(tl.int64)
        d_blk = tl.program_id(1).to(tl.int64)
        b = tl.program_id(2).to(tl.int64)

        offs_l = tl.arange(0, BLOCK_L).to(tl.int64)
        t = c * BLOCK_L + offs_l
        offs_d = d_blk * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)

        mask_t = t < L
        mask_d = offs_d < D
        mask = mask_t[:, None] & mask_d[None, :]

        a_ptrs = a_ptr + b * stride_ab + t[:, None] * stride_al + offs_d[None, :] * stride_ad
        u_ptrs = u_ptr + b * stride_ub + t[:, None] * stride_ul + offs_d[None, :] * stride_ud
        a_val = tl.load(a_ptrs, mask=mask, other=1.0).to(tl.float32)
        u_val = tl.load(u_ptrs, mask=mask, other=0.0).to(tl.float32)

        if HAS_H_INIT:
            if c == 0:
                h0_ptrs = h_init_ptr + b * stride_hb + offs_d * stride_hd
                h0 = tl.load(h0_ptrs, mask=mask_d, other=0.0).to(tl.float32)
                u_val = tl.where(offs_l[:, None] == 0, a_val * h0[None, :] + u_val, u_val)

        a_scan, u_scan = tl.associative_scan((a_val, u_val), 0, _linear_scan_combine)

        # Out-of-bounds t >= L was padded with monoid identity (1.0, 0.0), so index BLOCK_L - 1
        # always holds the exact chunk end-summary (A_chunk[c], U_chunk[c]) even on partial tail chunks.
        last_mask = offs_l[:, None] == (BLOCK_L - 1)
        zeros_tile = tl.zeros((BLOCK_L, BLOCK_D), dtype=tl.float32)
        a_end = tl.sum(tl.where(last_mask, a_scan, zeros_tile), axis=0)
        u_end = tl.sum(tl.where(last_mask, u_scan, zeros_tile), axis=0)

        ac_ptrs = a_chunk_ptr + b * stride_cb + c * stride_cc + offs_d * stride_cd
        uc_ptrs = u_chunk_ptr + b * stride_cb + c * stride_cc + offs_d * stride_cd
        tl.store(ac_ptrs, a_end, mask=mask_d)
        tl.store(uc_ptrs, u_end, mask=mask_d)

    @triton.jit
    def _scan_chunk_apply_kernel(
        a_ptr,
        u_ptr,
        h_init_ptr,
        h_chunk_end_ptr,
        out_ptr,
        L,
        D,
        stride_ab,
        stride_al,
        stride_ad,
        stride_ub,
        stride_ul,
        stride_ud,
        stride_hb,
        stride_hd,
        stride_cb,
        stride_cc,
        stride_cd,
        stride_ob,
        stride_ol,
        stride_od,
        HAS_H_INIT: tl.constexpr,
        BLOCK_L: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        c = tl.program_id(0).to(tl.int64)
        d_blk = tl.program_id(1).to(tl.int64)
        b = tl.program_id(2).to(tl.int64)

        offs_l = tl.arange(0, BLOCK_L).to(tl.int64)
        t = c * BLOCK_L + offs_l
        offs_d = d_blk * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)

        mask_t = t < L
        mask_d = offs_d < D
        mask = mask_t[:, None] & mask_d[None, :]

        a_ptrs = a_ptr + b * stride_ab + t[:, None] * stride_al + offs_d[None, :] * stride_ad
        u_ptrs = u_ptr + b * stride_ub + t[:, None] * stride_ul + offs_d[None, :] * stride_ud
        a_val = tl.load(a_ptrs, mask=mask, other=1.0).to(tl.float32)
        u_val = tl.load(u_ptrs, mask=mask, other=0.0).to(tl.float32)

        if HAS_H_INIT:
            h_carry = tl.zeros((BLOCK_D,), dtype=tl.float32)
            if c > 0:
                prev_ptrs = h_chunk_end_ptr + b * stride_cb + (c - 1) * stride_cc + offs_d * stride_cd
                h_carry = tl.load(prev_ptrs, mask=mask_d, other=0.0).to(tl.float32)
            else:
                h0_ptrs = h_init_ptr + b * stride_hb + offs_d * stride_hd
                h_carry = tl.load(h0_ptrs, mask=mask_d, other=0.0).to(tl.float32)
            u_val = tl.where(offs_l[:, None] == 0, a_val * h_carry[None, :] + u_val, u_val)
        else:
            if c > 0:
                prev_ptrs = h_chunk_end_ptr + b * stride_cb + (c - 1) * stride_cc + offs_d * stride_cd
                h_carry = tl.load(prev_ptrs, mask=mask_d, other=0.0).to(tl.float32)
                u_val = tl.where(offs_l[:, None] == 0, a_val * h_carry[None, :] + u_val, u_val)

        _, h_scan = tl.associative_scan((a_val, u_val), 0, _linear_scan_combine)

        out_ptrs = out_ptr + b * stride_ob + t[:, None] * stride_ol + offs_d[None, :] * stride_od
        tl.store(out_ptrs, h_scan, mask=mask)


def _triton_linear_scan_forward(
    a: Tensor,
    u: Tensor,
    h_init: Tensor | None = None,
) -> Tensor:  # pragma: no cover - requires CUDA + Triton runtime
    """Launch fused fp32 chunked Triton associative scan on CUDA tensors ``(B, L, D)``."""
    if not _HAS_TRITON:
        raise RuntimeError("Triton is not available in this environment")

    a_c = a.contiguous()
    u_c = u.contiguous()
    bsz, seq_len, d_state = a_c.shape
    if seq_len == 0 or bsz == 0 or d_state == 0:
        return u_c.clone()

    has_h_init = h_init is not None
    if h_init is not None:
        h0_c = h_init.to(device=a_c.device, dtype=torch.float32).contiguous()
        stride_hb, stride_hd = h0_c.stride(0), h0_c.stride(1)
    else:
        # Pass a valid fp32 pointer when HAS_H_INIT=False (branch dead-code-eliminated at JIT time)
        h0_c = u_c
        stride_hb, stride_hd = 0, 0

    out = torch.empty((bsz, seq_len, d_state), dtype=torch.float32, device=a_c.device)
    d_blocks = (d_state + TRITON_SCAN_BLOCK_D - 1) // TRITON_SCAN_BLOCK_D

    if seq_len <= TRITON_SCAN_BLOCK_L:
        _scan_single_block_kernel[(d_blocks, bsz)](
            a_c,
            u_c,
            h0_c,
            out,
            seq_len,
            d_state,
            a_c.stride(0),
            a_c.stride(1),
            a_c.stride(2),
            u_c.stride(0),
            u_c.stride(1),
            u_c.stride(2),
            stride_hb,
            stride_hd,
            out.stride(0),
            out.stride(1),
            out.stride(2),
            HAS_H_INIT=has_h_init,
            BLOCK_L=TRITON_SCAN_BLOCK_L,
            BLOCK_D=TRITON_SCAN_BLOCK_D,
            num_warps=_TRITON_NUM_WARPS,
        )
        return out

    n_chunks = (seq_len + TRITON_SCAN_BLOCK_L - 1) // TRITON_SCAN_BLOCK_L
    a_chunk = torch.empty((bsz, n_chunks, d_state), dtype=torch.float32, device=a_c.device)
    u_chunk = torch.empty((bsz, n_chunks, d_state), dtype=torch.float32, device=a_c.device)

    # Pass 1: chunk-local SRAM scan -> tiny (B, n_chunks, D) summaries
    _scan_chunk_reduce_kernel[(n_chunks, d_blocks, bsz)](
        a_c,
        u_c,
        h0_c,
        a_chunk,
        u_chunk,
        seq_len,
        d_state,
        a_c.stride(0),
        a_c.stride(1),
        a_c.stride(2),
        u_c.stride(0),
        u_c.stride(1),
        u_c.stride(2),
        stride_hb,
        stride_hd,
        a_chunk.stride(0),
        a_chunk.stride(1),
        a_chunk.stride(2),
        HAS_H_INIT=has_h_init,
        BLOCK_L=TRITON_SCAN_BLOCK_L,
        BLOCK_D=TRITON_SCAN_BLOCK_D,
        num_warps=_TRITON_NUM_WARPS,
    )

    # Pass 2: recursive scan over chunk summaries (1 single block for all L <= 65,536!)
    h_chunk_end = _triton_linear_scan_forward(a_chunk, u_chunk, h_init=None)

    # Pass 3: fold carry-in into chunk pos 0, rescan in SRAM, write final h ONCE
    _scan_chunk_apply_kernel[(n_chunks, d_blocks, bsz)](
        a_c,
        u_c,
        h0_c,
        h_chunk_end,
        out,
        seq_len,
        d_state,
        a_c.stride(0),
        a_c.stride(1),
        a_c.stride(2),
        u_c.stride(0),
        u_c.stride(1),
        u_c.stride(2),
        stride_hb,
        stride_hd,
        h_chunk_end.stride(0),
        h_chunk_end.stride(1),
        h_chunk_end.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        HAS_H_INIT=has_h_init,
        BLOCK_L=TRITON_SCAN_BLOCK_L,
        BLOCK_D=TRITON_SCAN_BLOCK_D,
        num_warps=_TRITON_NUM_WARPS,
    )
    return out


def _block_associative_scan_ref(a_blk: Tensor, u_blk: Tensor) -> tuple[Tensor, Tensor]:
    """Hillis-Steele power-of-2 associative scan on ``(..., BLOCK_L, D)`` matching Triton monoid."""
    block_l = a_blk.shape[-2]
    a_cur = a_blk.clone()
    u_cur = u_blk.clone()
    stride = 1
    while stride < block_l:
        a_left = a_cur[..., :-stride, :]
        u_left = u_cur[..., :-stride, :]
        a_right = a_cur[..., stride:, :]
        u_right = u_cur[..., stride:, :]
        a_comb = a_right * a_left
        u_comb = a_right * u_left + u_right
        a_cur = torch.cat([a_cur[..., :stride, :], a_comb], dim=-2)
        u_cur = torch.cat([u_cur[..., :stride, :], u_comb], dim=-2)
        stride *= 2
    return a_cur, u_cur


def _chunked_scan_reference(
    a: Tensor,
    u: Tensor,
    h_init: Tensor | None = None,
    *,
    block_l: int = TRITON_SCAN_BLOCK_L,
) -> Tensor:
    """Pure-PyTorch exact mathematical mirror of the 3-pass recursive Triton chunked scan.

    Used on CPU/Windows hosts without Triton to verify the exact monoid algebra, identity padding,
    carry-in folding, and multi-level recursion across arbitrary sequence lengths ``L``.
    """
    if block_l < 2 or (block_l & (block_l - 1)) != 0:
        raise ValueError(f"block_l must be a power of 2 >= 2, got {block_l}")
    bsz, seq_len, d_state = a.shape
    if seq_len == 0:
        return u.clone()

    a_w = a.to(dtype=torch.float32)
    u_w = u.to(dtype=torch.float32)
    h0_w = None if h_init is None else h_init.to(device=a.device, dtype=torch.float32)

    if seq_len <= block_l:
        pad = block_l - seq_len
        a_pad = F.pad(a_w, (0, 0, 0, pad), value=1.0)
        u_pad = F.pad(u_w, (0, 0, 0, pad), value=0.0)
        if h0_w is not None:
            u_pad = u_pad.clone()
            u_pad[:, 0, :] = a_pad[:, 0, :] * h0_w + u_pad[:, 0, :]
        _, u_scan = _block_associative_scan_ref(a_pad, u_pad)
        return u_scan[:, :seq_len, :].contiguous()

    n_chunks = (seq_len + block_l - 1) // block_l
    pad = n_chunks * block_l - seq_len
    a_pad = F.pad(a_w, (0, 0, 0, pad), value=1.0).view(bsz, n_chunks, block_l, d_state)
    u_pad = F.pad(u_w, (0, 0, 0, pad), value=0.0).view(bsz, n_chunks, block_l, d_state)

    # Pass 1: chunk summaries (with h_init folded into chunk 0, pos 0)
    u_p1 = u_pad.clone()
    if h0_w is not None:
        u_p1[:, 0, 0, :] = a_pad[:, 0, 0, :] * h0_w + u_p1[:, 0, 0, :]
    a_s1, u_s1 = _block_associative_scan_ref(a_pad, u_p1)
    a_chunk = a_s1[:, :, -1, :]
    u_chunk = u_s1[:, :, -1, :]

    # Pass 2: recursive scan across chunks
    h_chunk_end = _chunked_scan_reference(a_chunk, u_chunk, h_init=None, block_l=block_l)

    # Pass 3: fold carry-in into pos 0 of each chunk and rescan
    u_p3 = u_pad.clone()
    if h0_w is not None:
        u_p3[:, 0, 0, :] = a_pad[:, 0, 0, :] * h0_w + u_p3[:, 0, 0, :]
    u_p3[:, 1:, 0, :] = a_pad[:, 1:, 0, :] * h_chunk_end[:, :-1, :] + u_p3[:, 1:, 0, :]
    _, u_s3 = _block_associative_scan_ref(a_pad, u_p3)
    return u_s3.reshape(bsz, n_chunks * block_l, d_state)[:, :seq_len, :].contiguous()


__all__ = [
    "TRITON_SCAN_BLOCK_D",
    "TRITON_SCAN_BLOCK_L",
    "_HAS_TRITON",
    "_chunked_scan_reference",
    "_should_use_triton_scan",
    "_triton_linear_scan_forward",
]
