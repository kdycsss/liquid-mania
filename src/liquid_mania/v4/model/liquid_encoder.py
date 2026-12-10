"""Stage-2 Unconditional Multi-Timescale Bidirectional Continuous-Time Liquid Encoder.

Implements ``SPEC-liquid-v4-model.md §3.2``:
- Strictly UNCONDITIONAL (zero style, difficulty, polarity, or RC-mode inputs) so CFG runs
  the Encoder exactly 1x and pretrained Encoder weights transfer cleanly to v4.1 ``v4-HB``.
- Dynamically appends 8-dim ``beat_phase_sin_cos`` inside ``forward()`` (never cached in Stage 1).
- Keeps ``times_ms`` strictly in ``float64`` until subtraction to prevent ``fp32`` ULP collapse
  on 300-409 s songs, replicating ``(t_{L-1}, b_{L-1})`` onto padded slots prior to differencing.
- 6-layer 3-timescale bidirectional ``ContinuousLiquidScan`` (192 fwd + 192 rev -> Linear 384)
  + ``SwiGLU(384, 1024, bias=False)`` (~10.7M params) with ``use_reentrant=False`` checkpointing.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
import torch.nn.functional as F
import torch.utils.checkpoint

from liquid_mania.v4.model.layers import RMSNorm, SwiGLU
from liquid_mania.v4.model.liquid_scan import ContinuousLiquidScan

BEAT_PHASE_PERIODS: tuple[float, ...] = (0.25, 0.5, 1.0, 4.0)

_TIER_SCHEDULE: tuple[tuple[tuple[float, float], tuple[float, float]], ...] = (
    # Tier 0 — Fast (Layers 1-2)
    ((2e-3, 50e-3), (0.01, 0.25)),
    # Tier 1 — Mid (Layers 3-4)
    ((0.1, 1.5), (0.5, 4.0)),
    # Tier 2 — Slow (Layers 5-6)
    ((2.0, 30.0), (8.0, 256.0)),
)

ENCODER_TIMESCALE_TIERS: tuple[tuple[tuple[float, float], tuple[float, float]], ...] = (
    _TIER_SCHEDULE[0],
    _TIER_SCHEDULE[0],
    _TIER_SCHEDULE[1],
    _TIER_SCHEDULE[1],
    _TIER_SCHEDULE[2],
    _TIER_SCHEDULE[2],
)

# Locked v4.4 M2 Asymmetric 8-Layer Schedule: 3 Fast (2-50 ms) + 3 Mid (0.1-1.5 s) + 2 Slow (2-30 s)
ENCODER_TIMESCALE_TIERS_M2: tuple[tuple[tuple[float, float], tuple[float, float]], ...] = (
    _TIER_SCHEDULE[0],
    _TIER_SCHEDULE[0],
    _TIER_SCHEDULE[0],
    _TIER_SCHEDULE[1],
    _TIER_SCHEDULE[1],
    _TIER_SCHEDULE[1],
    _TIER_SCHEDULE[2],
    _TIER_SCHEDULE[2],
)


def _resolve_layer_timescales(
    n_layers: int,
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    if n_layers <= 0:
        raise ValueError(f"n_layers must be positive, got {n_layers}")
    if n_layers == 6:
        return list(ENCODER_TIMESCALE_TIERS)
    if n_layers == 8:
        return list(ENCODER_TIMESCALE_TIERS_M2)
    return [_TIER_SCHEDULE[min(2, (idx * 3) // n_layers)] for idx in range(n_layers)]


def compute_beat_phase_features(beats: Tensor) -> Tensor:
    """Compute 8-dim ``(sin(2*pi*b/P), cos(2*pi*b/P))`` for ``P in (0.25, 0.5, 1.0, 4.0)``."""
    b_f64 = beats.to(dtype=torch.float64)
    parts: list[Tensor] = []
    for period in BEAT_PHASE_PERIODS:
        # Modular reduction in float64 preserves phase precision at large beat indices while
        # retaining exact unit derivative d(wrapped)/db = 1.0 via detached floor.
        wrapped = b_f64 - torch.floor(b_f64 / period).detach() * period
        angle = (2.0 * math.pi / period) * wrapped
        parts.append(torch.sin(angle))
        parts.append(torch.cos(angle))
    out = torch.stack(parts, dim=-1)
    target_dtype = (
        beats.dtype
        if beats.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
        else torch.float32
    )
    return out.to(dtype=target_dtype)


def compute_time_and_beat_deltas(
    times_ms: Tensor,
    beats: Tensor,
    lengths: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor | None]:
    """Replicate ``(t_{L-1}, b_{L-1})`` onto padded slots and compute fwd/rev ``(dt_sec, db)``.

    Keeps ``times_ms`` strictly in ``float64`` until after subtraction before casting to ``float32``.

    Returns:
        ``(t_rep_f64, b_rep_f64, dt_fwd_sec, db_fwd, dt_rev_sec, db_rev, valid_mask)``
    """
    if times_ms.ndim != 2 or beats.ndim != 2:
        raise ValueError(
            f"Expected 2D (B, L) times_ms & beats, got {tuple(times_ms.shape)} and {tuple(beats.shape)}"
        )
    if times_ms.shape != beats.shape:
        raise ValueError(
            f"Shape mismatch: times_ms={tuple(times_ms.shape)} vs beats={tuple(beats.shape)}"
        )

    bsz, seq_len = times_ms.shape
    t_f64 = times_ms.to(dtype=torch.float64)
    b_f64 = beats.to(dtype=torch.float64)

    if seq_len == 0:
        empty_f32 = times_ms.new_empty((bsz, 0), dtype=torch.float32)
        valid_mask = None if lengths is None else times_ms.new_empty((bsz, 0), dtype=torch.bool)
        return t_f64, b_f64, empty_f32, empty_f32, empty_f32, empty_f32, valid_mask

    if lengths is not None:
        if lengths.ndim != 1 or lengths.shape[0] != bsz:
            raise ValueError(f"Expected lengths shape ({bsz},), got {tuple(lengths.shape)}")
        len_long = lengths.to(device=times_ms.device, dtype=torch.long)
        positions = torch.arange(seq_len, device=times_ms.device).unsqueeze(0)
        valid_mask = positions < len_long.unsqueeze(1)
        last_idx = (len_long - 1).clamp(min=0, max=seq_len - 1).unsqueeze(1)
        clamped_pos = torch.minimum(positions, last_idx)
        t_rep = torch.gather(t_f64, dim=1, index=clamped_pos)
        b_rep = torch.gather(b_f64, dim=1, index=clamped_pos)
    else:
        valid_mask = None
        t_rep = t_f64
        b_rep = b_f64

    if seq_len == 1:
        zeros = times_ms.new_zeros((bsz, 1), dtype=torch.float32)
        return t_rep, b_rep, zeros, zeros, zeros, zeros, valid_mask

    dt_diff = ((t_rep[:, 1:] - t_rep[:, :-1]) / 1000.0).clamp_min(0.0).to(dtype=torch.float32)
    db_diff = (b_rep[:, 1:] - b_rep[:, :-1]).clamp_min(0.0).to(dtype=torch.float32)

    dt_fwd_sec = F.pad(dt_diff, (1, 0), value=0.0)
    db_fwd = F.pad(db_diff, (1, 0), value=0.0)
    dt_rev_sec = F.pad(dt_diff, (0, 1), value=0.0)
    db_rev = F.pad(db_diff, (0, 1), value=0.0)

    return t_rep, b_rep, dt_fwd_sec, db_fwd, dt_rev_sec, db_rev, valid_mask


class LiquidEncoderBlock(nn.Module):
    """Pre-RMSNorm Bi-ContinuousLiquidScan (d/2 + d/2 -> d) + Pre-RMSNorm SwiGLU residual block."""

    def __init__(
        self,
        d_model: int = 384,
        d_ff: int = 1024,
        tau_phys_range: tuple[float, float] = (2e-3, 50e-3),
        tau_beat_range: tuple[float, float] = (0.01, 0.25),
        *,
        residual_dropout: float = 0.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if d_model <= 0 or d_model % 2 != 0:
            raise ValueError(f"d_model must be a positive even integer, got {d_model}")
        self.d_model = int(d_model)
        self.d_half = self.d_model // 2
        self.d_ff = int(d_ff)
        self.residual_dropout = float(residual_dropout)

        self.norm1 = RMSNorm(self.d_model, eps=eps)
        self.fwd_scan = ContinuousLiquidScan(
            self.d_model, self.d_half, tau_phys_range, tau_beat_range
        )
        self.rev_scan = ContinuousLiquidScan(
            self.d_model, self.d_half, tau_phys_range, tau_beat_range
        )
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.drop = nn.Dropout(self.residual_dropout)

        self.norm2 = RMSNorm(self.d_model, eps=eps)
        self.ffn = SwiGLU(d_model=self.d_model, d_ff=self.d_ff, bias=False)

    def forward(
        self,
        x: Tensor,
        dt_fwd_sec: Tensor,
        db_fwd: Tensor,
        dt_rev_sec: Tensor,
        db_rev: Tensor,
        lengths: Tensor | None = None,
    ) -> Tensor:
        h_in = self.norm1(x)
        h_fwd = self.fwd_scan(h_in, dt_fwd_sec, db_fwd, lengths=lengths, reverse=False)
        h_rev = self.rev_scan(h_in, dt_rev_sec, db_rev, lengths=lengths, reverse=True)
        h_cat = torch.cat([h_fwd, h_rev], dim=-1)
        if h_cat.dtype != self.out_proj.weight.dtype:
            h_cat = h_cat.to(dtype=self.out_proj.weight.dtype)
        x = x + self.drop(self.out_proj(h_cat))
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x


class LiquidEncoder(nn.Module):
    """Unconditional 6-layer 3-timescale Bidirectional Continuous-Time Liquid Encoder (~10.7M params)."""

    def __init__(
        self,
        acoustic_dim: int = 216,
        d_model: int = 384,
        n_layers: int = 6,
        d_ff: int = 1024,
        grad_checkpoint: bool = False,
        *,
        residual_dropout: float = 0.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if acoustic_dim <= 0:
            raise ValueError(f"acoustic_dim must be positive, got {acoustic_dim}")
        self.acoustic_dim = int(acoustic_dim)
        self.beat_phase_dim = 2 * len(BEAT_PHASE_PERIODS)
        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.d_ff = int(d_ff)
        self.grad_checkpoint = bool(grad_checkpoint)
        self.residual_dropout = float(residual_dropout)

        self.in_proj = nn.Linear(self.acoustic_dim + self.beat_phase_dim, self.d_model, bias=True)
        self.in_norm = RMSNorm(self.d_model, eps=eps)

        layer_specs = _resolve_layer_timescales(self.n_layers)
        self.layers = nn.ModuleList(
            [
                LiquidEncoderBlock(
                    d_model=self.d_model,
                    d_ff=self.d_ff,
                    tau_phys_range=tau_phys_range,
                    tau_beat_range=tau_beat_range,
                    residual_dropout=self.residual_dropout,
                    eps=eps,
                )
                for tau_phys_range, tau_beat_range in layer_specs
            ]
        )
        self.final_norm = RMSNorm(self.d_model, eps=eps)
        self._compiled_blocks: list[Any] | None = None

    def forward(
        self,
        acoustic_u: Tensor,
        times_ms: Tensor,
        beats: Tensor,
        lengths: Tensor | None = None,
    ) -> Tensor:
        """Encode full-song acoustic events + dynamic beat phase into ``(B, L, d_model)``."""
        if acoustic_u.ndim != 3 or acoustic_u.shape[-1] != self.acoustic_dim:
            raise ValueError(
                f"Expected acoustic_u shape (B, L, {self.acoustic_dim}), got {tuple(acoustic_u.shape)}"
            )
        bsz, seq_len, _ = acoustic_u.shape
        if seq_len == 0:
            return acoustic_u.new_empty((bsz, 0, self.d_model))

        _, b_rep, dt_fwd_sec, db_fwd, dt_rev_sec, db_rev, valid_mask = (
            compute_time_and_beat_deltas(times_ms, beats, lengths)
        )

        beat_phase = compute_beat_phase_features(b_rep).to(dtype=acoustic_u.dtype)
        u_full = torch.cat([acoustic_u, beat_phase], dim=-1)
        if valid_mask is not None:
            u_full = torch.where(valid_mask.unsqueeze(-1), u_full, torch.zeros_like(u_full))

        x = self.in_norm(self.in_proj(u_full))
        use_ckpt = self.grad_checkpoint and self.training and torch.is_grad_enabled()
        compiled_blocks = self._compiled_blocks if self.training else None
        for idx, block in enumerate(self.layers):
            fn = compiled_blocks[idx] if compiled_blocks is not None else block
            if use_ckpt:
                x = torch.utils.checkpoint.checkpoint(
                    fn,
                    x,
                    dt_fwd_sec,
                    db_fwd,
                    dt_rev_sec,
                    db_rev,
                    lengths,
                    use_reentrant=False,
                )
            else:
                x = fn(x, dt_fwd_sec, db_fwd, dt_rev_sec, db_rev, lengths)

        x = self.final_norm(x)
        if valid_mask is not None:
            x = torch.where(valid_mask.unsqueeze(-1), x, torch.zeros_like(x))
        return x
