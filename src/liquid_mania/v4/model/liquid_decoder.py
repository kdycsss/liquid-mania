"""Stage-4 Strictly Causal Two-Phase Audio-Grounded Continuous-Time Liquid Decoder.

Implements ``SPEC-liquid-v4-model.md §3.4`` (~8.5M params at default ``d_model=384``):
- **Phase A**: ``torch.float64`` window predicate ``W_i``, per-item query-chunked
  (``q_chunk_size=128``) span pointer with 64-bin 1D piecewise-linear additive relative
  biases (``bias_t``, ``bias_b``), empty-``W_i`` ``<SKIP_BREAK>`` masking leaving ONLY
  ``<EOS>``, and bijective ``MLP_alpha (1153 -> 256 -> 1)`` sub-interval interpolation.
- **Phase B**: 1-step right-shifted ``remaining_ln_hold_b (4)`` via ``cummax``,
  hitsound-decoupled ``emit_emb (144)``, 3 causal ``ContinuousLiquidScan(384, 384)`` layers
  (Layer 3 novelty-gated ``z_layer`` ``d_z=64`` injected before BOTH ``a_i`` and ``u_i^{in}``),
  cached Prefix Cross-Attention, ``SwiGLU(384, 1024, bias=False)``, ``K=1`` sub-chunked
  (``<= 64`` notes/chunk) bar-grouped ``AudioSSMResult`` recall, locked LSB-first 15-class
  chord head, stub-LN-impossible ``DECO_LN`` head, masked hitsound/volume head, and
  non-mutating Readout Fold ``h_i = RMSNorm(h_pre + W_emit(emit_emb_i))``.

Zero ``ncps``, ``beat_this``, ``torchaudio``, ``v4.eval``, ``flex_attention``, or legacy imports.
"""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any, Literal

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from liquid_mania.v4.dataset.schema import (
    STYLE_MAJORS,
    STYLE_SUBTYPES,
    validate_style_condition,
)
from liquid_mania.v4.model.layers import RMSNorm, SwiGLU
from liquid_mania.v4.model.liquid_scan import ContinuousLiquidScan, _autocast_active
from liquid_mania.v4.model.prefix_cond import (
    PrefixVocab,
    apply_legality_mask,
    dtype_mask_value,
)
from liquid_mania.v4.timing.interface import BeatGrid

# ---------------------------------------------------------------------------
# Locked Stage-4 Decoder Constants (SPEC-liquid-v4-model.md §3.4)
# ---------------------------------------------------------------------------

STEP_PAD: int = 0
STEP_NOTE: int = 1
STEP_SKIP: int = 2
STEP_EOS: int = 3

EPS_MIN_MS: float = 1.0
N_LANES: int = 4
N_CHORD_CLASSES: int = 15
CHORD_BOS_ID: int = 15
CHORD_SKIP_ID: int = 16
CHORD_VOCAB_SIZE: int = 17
CHORD_EMB_DIM: int = 96
SUSTAIN_PROJ_DIM: int = 48
EMIT_EMB_DIM: int = CHORD_EMB_DIM + SUSTAIN_PROJ_DIM  # 144

LN_DUR_MIN_BEATS: float = 1.0
LN_DUR_MAX_BEATS: float = 16.0
INFERENCE_RELEASE_BUF_BEATS: float = 0.25
SAME_LANE_REFRACTORY_MS: float = 25.0  # 600 BPM 1/4 jack physical floor; blocks impossible <25ms same-lane glitches

SSM_MAX_NOTES_PER_CHUNK: int = 64
SSM_DROPOUT_P: float = 0.30
SSM_DROPOUT_P_V44: float = 0.15
SSM_KV_ENC_DIM: int = 64
SSM_KV_DIM_V44: int = EMIT_EMB_DIM + SSM_KV_ENC_DIM  # 208
SSM_BEAT_GATE_LOW: float = 0.92
SSM_BEAT_GATE_HIGH: float = 0.98
DEFAULT_EMIT_DROP_PROB_V44: float = 0.12

PTR_BIAS_BINS: int = 64
PTR_BIAS_T_MAX: float = math.log1p(3000.0)
PTR_BIAS_B_MAX: float = 16.0

# Stage-4 v4.3 Decoder Per-Section Target Style / <SEC_REST> Channel (14 entries, < 6K params!)
# 0=<SEC_AUTO> (padding_idx=0 -> exact zero), 1=<SEC_REST>, 2..4=majors, 5..12=subtypes, 13=tech
SECTION_STYLE_VOCAB_SIZE: int = 14
SEC_AUTO_ID: int = 0
SEC_REST_ID: int = 1
SEC_MAJOR_TO_ID: dict[str, int] = {m: 2 + i for i, m in enumerate(STYLE_MAJORS)}
SEC_SUBTYPE_TO_ID: dict[str, int] = {s: 5 + i for i, s in enumerate(STYLE_SUBTYPES)}
SEC_TECH_ID: int = 13


def encode_section_style_triplet(
    mode: str = "auto",
    major: str | None = None,
    subtype: str | None = None,
    tech: bool = False,
) -> tuple[int, int, int]:
    """Encode a section target style ('auto' | 'rest' | 'style') into a 3-slot ID triplet."""
    m_norm = str(mode or "auto").strip().lower()
    if m_norm == "auto":
        return (SEC_AUTO_ID, SEC_AUTO_ID, SEC_AUTO_ID)
    if m_norm == "rest":
        return (SEC_REST_ID, SEC_AUTO_ID, SEC_AUTO_ID)
    if m_norm != "style":
        raise ValueError(f"Unknown section mode {mode!r}; expected 'auto', 'rest', or 'style'")
    cond = validate_style_condition(major, subtype, tech)
    if cond.is_auto:
        return (SEC_AUTO_ID, SEC_AUTO_ID, SEC_AUTO_ID)
    s0 = SEC_MAJOR_TO_ID[cond.major] if cond.major is not None else SEC_AUTO_ID
    s1 = SEC_SUBTYPE_TO_ID[cond.subtype] if cond.subtype is not None else SEC_AUTO_ID
    s2 = SEC_TECH_ID if cond.tech else SEC_AUTO_ID
    return (s0, s1, s2)


def resolve_step_section_ids(
    step_times_ms: np.ndarray,
    sections: Sequence[dict[str, Any]] | None,
) -> np.ndarray:
    """Map step timestamps (N,) ms -> (N, 3) int64 Decoder section style ID triplets."""
    t_ms = np.asarray(step_times_ms, dtype=np.float64).reshape(-1)
    out = np.zeros((t_ms.size, 3), dtype=np.int64)
    if t_ms.size == 0 or not sections:
        return out
    t_sec = t_ms / 1000.0
    parsed: list[tuple[float, float, tuple[int, int, int]]] = []
    for sec in sections:
        s0 = float(sec.get("start_sec", 0.0))
        s1 = float(sec.get("end_sec", 0.0))
        if not (math.isfinite(s0) and math.isfinite(s1) and s1 > s0):
            continue
        trip = encode_section_style_triplet(
            mode=str(sec.get("mode", "auto")),
            major=sec.get("major"),
            subtype=sec.get("subtype"),
            tech=bool(sec.get("tech", False)),
        )
        parsed.append((s0, s1, trip))
    n_parsed = len(parsed)
    for idx_s, (s0, s1, trip) in enumerate(parsed):
        mask = (t_sec >= s0) & (t_sec <= s1 if idx_s == n_parsed - 1 else t_sec < s1)
        if np.any(mask):
            out[mask, 0] = trip[0]
            out[mask, 1] = trip[1]
            out[mask, 2] = trip[2]
    return out

VOLUME_BUCKET_VALUES: tuple[int, ...] = (15, 35, 55, 75, 95)

DECODER_TIMESCALE_TIERS: tuple[tuple[tuple[float, float], tuple[float, float]], ...] = (
    # Layer 1 — Fast
    ((0.010, 0.200), (0.05, 1.0)),
    # Layer 2 — Mid
    ((0.200, 3.000), (0.50, 8.0)),
    # Layer 3 — Slow (+ d_z=64 tau_beat_z_range=(8.0, 64.0))
    ((1.000, 20.000), (2.00, 32.0)),
)
Z_LAYER_TAU_BEAT_RANGE: tuple[float, float] = (8.0, 64.0)

# Precomputed LSB-first (15, 4) lane mask table: class_id = mask - 1, mask = sum(1 << lane) in 1..15
_CHORD_CLASS_TO_LANES_NP: np.ndarray = np.array(
    [[bool(((cid + 1) >> lane) & 1) for lane in range(N_LANES)] for cid in range(N_CHORD_CLASSES)],
    dtype=bool,
)
_CHORD_CLASS_TO_LANES_NP.setflags(write=False)
_CHORD_CLASS_TO_LANES_T: Tensor = torch.tensor(_CHORD_CLASS_TO_LANES_NP.tolist(), dtype=torch.bool)

# Precomputed 4K horizontal mirror table (lanes 0123 <-> 3210; BOS=15, SKIP=16 preserved)
_MIRROR_CHORD_TABLE_TUPLE: tuple[int, ...] = tuple(
    [
        ((((cid + 1) & 1) << 3) | (((cid + 1) & 2) << 1) | (((cid + 1) & 4) >> 1) | (((cid + 1) & 8) >> 3)) - 1
        for cid in range(N_CHORD_CLASSES)
    ]
    + [CHORD_BOS_ID, CHORD_SKIP_ID]
)
_MIRROR_CHORD_TABLE_T: Tensor = torch.tensor(_MIRROR_CHORD_TABLE_TUPLE, dtype=torch.long)


def mirror_chord_class(chord_id: int | Tensor) -> int | Tensor:
    """Mirror 4K LSB-first chord class/token horizontally (0123 <-> 3210; BOS/SKIP preserved)."""
    if isinstance(chord_id, Tensor):
        tbl = _MIRROR_CHORD_TABLE_T.to(device=chord_id.device)
        idx = chord_id.to(dtype=torch.long).clamp(0, CHORD_VOCAB_SIZE - 1)
        return tbl[idx]
    cid = int(chord_id)
    if 0 <= cid < CHORD_VOCAB_SIZE:
        return _MIRROR_CHORD_TABLE_TUPLE[cid]
    raise ValueError(f"chord_id out of range [0, {CHORD_VOCAB_SIZE - 1}], got {chord_id}")


def interpolate_encoder_anchor(
    enc_seq: Tensor,       # (..., L, d_model)
    times_ms: Tensor,      # (..., L) float64
    k_star: Tensor,        # (..., N) long in [0, L-1]
    t_cur_ms: Tensor,      # (..., N) float64
    lengths: Tensor | None = None,  # (...,) valid sequence lengths L_b
) -> Tensor:
    """Linearly interpolate bidirectional encoder features at exact sub-frame note timestamp (Spec §6.1)."""
    max_idx = max(0, times_ms.shape[-1] - 1)
    k_raw = k_star.to(dtype=torch.long)
    if lengths is not None:
        per_max = (lengths.to(device=k_raw.device, dtype=torch.long) - 1).clamp(0, max_idx)
        while per_max.ndim < k_raw.ndim:
            per_max = per_max.unsqueeze(-1)
        k0 = torch.minimum(k_raw.clamp_min(0), per_max)
        k_next = torch.minimum(k0 + 1, per_max)
    else:
        k0 = k_raw.clamp(0, max_idx)
        k_next = (k0 + 1).clamp_max(max_idx)
    t_ms_f64 = times_ms.to(dtype=torch.float64)
    t_cur_f64 = t_cur_ms.to(device=t_ms_f64.device, dtype=torch.float64)
    t0 = t_ms_f64.gather(-1, k0)
    t1 = t_ms_f64.gather(-1, k_next)
    alpha = ((t_cur_f64 - t0) / (t1 - t0).clamp_min(1e-3)).clamp(0.0, 1.0)
    idx0 = k0.unsqueeze(-1).expand(*k0.shape, enc_seq.shape[-1])
    idx1 = k_next.unsqueeze(-1).expand(*k_next.shape, enc_seq.shape[-1])
    e0 = enc_seq.gather(-2, idx0)
    e1 = enc_seq.gather(-2, idx1)
    a = alpha.unsqueeze(-1).to(dtype=e0.dtype)
    return e0 + a * (e1 - e0)


if hasattr(torch, "compiler") and hasattr(torch.compiler, "disable"):
    _compiler_disable = torch.compiler.disable
elif hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "disable"):
    _compiler_disable = torch._dynamo.disable
else:  # pragma: no cover
    def _compiler_disable(fn: Any) -> Any:
        return fn


def _match_linear_dtype(x: Tensor, linear: nn.Linear) -> Tensor:
    if not _autocast_active(x.device.type) and x.dtype != linear.weight.dtype:
        return x.to(dtype=linear.weight.dtype)
    return x


# ---------------------------------------------------------------------------
# Pure Encoding, Sanitization, Causal Hold & State-Machine Helpers (Phase 3 & 4)
# ---------------------------------------------------------------------------


def lanes_to_chord_class(lanes: Sequence[int] | np.ndarray) -> int:
    """Encode active lanes (indices in ``0..3`` or 4-element bool mask) to LSB-first class ``0..14``."""
    arr = np.asarray(lanes)
    if arr.dtype == np.bool_ and arr.shape == (N_LANES,):
        mask = 0
        for lane in range(N_LANES):
            if bool(arr[lane]):
                mask |= 1 << lane
    else:
        mask = 0
        for lane_raw in arr.reshape(-1):
            lane = int(lane_raw)
            if lane < 0 or lane >= N_LANES:
                raise ValueError(f"Lane index must be in 0..3, got {lane}")
            mask |= 1 << lane
    if mask <= 0 or mask > 15:
        raise ValueError(f"Chord must contain at least one lane in 0..3, got mask={mask}")
    return mask - 1


def chord_class_to_lane_mask(class_ids: Tensor) -> Tensor:
    """Map chord class IDs ``0..14`` to ``(..., 4)`` bool lane masks (LSB-first)."""
    ids = class_ids.to(dtype=torch.long).clamp(0, N_CHORD_CLASSES - 1)
    masks = ids + 1
    shifts = torch.arange(N_LANES, device=ids.device, dtype=torch.long)
    return ((masks.unsqueeze(-1) >> shifts) & 1).to(dtype=torch.bool)


def encode_hitsound_class(hitsound: int | np.ndarray) -> int | np.ndarray:
    """Encode osu! hitsound bitmask (normal/whistle/finish/clap) to 3-bit class ``0..7``."""
    if np.ndim(hitsound) == 0:
        return (int(hitsound) >> 1) & 0x7
    arr = np.asarray(hitsound, dtype=np.int64)
    return ((arr >> 1) & 0x7).astype(np.int64, copy=False)


def decode_hitsound_class(cls: int | np.ndarray) -> int | np.ndarray:
    """Decode 3-bit hitsound class ``0..7`` via ``hitsound = cls << 1``."""
    if np.ndim(cls) == 0:
        c = int(cls)
        if c < 0 or c > 7:
            raise ValueError(f"Hitsound class must be in 0..7, got {c}")
        return c << 1
    arr = np.asarray(cls, dtype=np.int64)
    return (np.clip(arr, 0, 7) << 1).astype(np.uint8, copy=False)


def encode_volume_bucket(max_vol: int | np.ndarray) -> int | np.ndarray:
    """Encode osu! volume ``0..100`` to 5-bin bucket: ``0 if v == 0 else min(4, (v - 1) // 20)``."""
    if np.ndim(max_vol) == 0:
        v = int(max_vol)
        return 0 if v <= 0 else min(4, (v - 1) // 20)
    arr = np.asarray(max_vol, dtype=np.int64)
    return np.where(arr <= 0, 0, np.minimum(4, (arr - 1) // 20)).astype(np.int64, copy=False)


def decode_volume_bucket(bucket: int | np.ndarray) -> int | np.ndarray:
    """Decode 5-bin volume bucket ``0..4`` to ``[15, 35, 55, 75, 95]``."""
    table = np.asarray(VOLUME_BUCKET_VALUES, dtype=np.uint8)
    if np.ndim(bucket) == 0:
        b = int(bucket)
        if b < 0 or b >= len(VOLUME_BUCKET_VALUES):
            raise ValueError(f"Volume bucket must be in 0..4, got {b}")
        return int(VOLUME_BUCKET_VALUES[b])
    arr = np.clip(np.asarray(bucket, dtype=np.int64), 0, len(VOLUME_BUCKET_VALUES) - 1)
    return table[arr]


def sanitize_deco_ln_targets(
    row_times_ms: np.ndarray,
    active_lanes: np.ndarray,
    sustain_gate: np.ndarray,
    end_times_ms: np.ndarray,
    beat_grid: BeatGrid,
    *,
    min_dur_beats: float = LN_DUR_MIN_BEATS,
    max_dur_beats: float = LN_DUR_MAX_BEATS,
    overlap_gap_ms: float = EPS_MIN_MS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Overlap-first DECO_LN sanitization (run BOTH pre-jitter and post-jitter in SFT).

    1. Clamp overlapping GT LN ``end_time_ms`` to ``t_next_same_lane_row - 1 ms`` FIRST.
    2. Convert any LN with ``dur_beats < min_dur_beats`` (``1.0``) to Rice (``gate = False``).

    Returns:
        ``(clean_sustain_gate: bool[R, 4], clean_end_times_ms: float64[R, 4], clean_dur_beats: float32[R, 4])``
    """
    row_ts = np.asarray(row_times_ms, dtype=np.float64)
    active = np.asarray(active_lanes, dtype=bool)
    gate = np.asarray(sustain_gate, dtype=bool) & active
    end_ms = np.asarray(end_times_ms, dtype=np.float64).copy()

    n_rows = row_ts.size
    if active.shape != (n_rows, N_LANES) or gate.shape != (n_rows, N_LANES) or end_ms.shape != (n_rows, N_LANES):
        raise ValueError(
            f"Expected (R, 4) arrays matching R={n_rows}, got active={active.shape}, "
            f"gate={gate.shape}, end_ms={end_ms.shape}"
        )
    if n_rows == 0:
        return (
            np.zeros((0, N_LANES), dtype=bool),
            np.zeros((0, N_LANES), dtype=np.float64),
            np.zeros((0, N_LANES), dtype=np.float32),
        )

    # Reset non-LN entries cleanly to row_ts
    end_ms = np.where(gate, np.maximum(end_ms, row_ts[:, None]), row_ts[:, None])

    # Step 1: Overlap-first clamp to t_next_same_lane_row - overlap_gap_ms
    gap = float(overlap_gap_ms)
    for lane in range(N_LANES):
        lane_rows = np.flatnonzero(active[:, lane])
        if lane_rows.size < 2:
            continue
        for pos in range(lane_rows.size - 1):
            r_cur = int(lane_rows[pos])
            if not gate[r_cur, lane]:
                continue
            r_next = int(lane_rows[pos + 1])
            cap_ms = float(row_ts[r_next]) - gap
            if end_ms[r_cur, lane] > cap_ms:
                end_ms[r_cur, lane] = max(float(row_ts[r_cur]), cap_ms)

    # Step 2: Convert any LN with dur_beats < min_dur_beats (1.0) to Rice
    dur_beats = np.zeros((n_rows, N_LANES), dtype=np.float32)
    ln_rows, ln_lanes = np.nonzero(gate)
    if ln_rows.size > 0:
        start_b = beat_grid.ms_to_beat(row_ts)
        end_b = beat_grid.ms_to_beat(end_ms[ln_rows, ln_lanes])
        raw_dur = end_b - start_b[ln_rows]
        keep = raw_dur >= float(min_dur_beats)
        drop_rows = ln_rows[~keep]
        drop_lanes = ln_lanes[~keep]
        if drop_rows.size > 0:
            gate[drop_rows, drop_lanes] = False
            end_ms[drop_rows, drop_lanes] = row_ts[drop_rows]
        keep_rows = ln_rows[keep]
        keep_lanes = ln_lanes[keep]
        if keep_rows.size > 0:
            dur_beats[keep_rows, keep_lanes] = np.clip(
                raw_dur[keep], float(min_dur_beats), float(max_dur_beats)
            ).astype(np.float32)

    return gate, end_ms, dur_beats


def compute_causal_lane_hold_end_b(
    step_beats: Tensor,
    is_note_step: Tensor,
    active_lanes: Tensor,
    sustain_gate: Tensor,
    dur_beats: Tensor,
    *,
    step_ln_end_beats: Tensor | None = None,
) -> Tensor:
    """Compute 1-step right-shifted ``lane_hold_end_b_prev`` of shape ``(B, N, 4)`` in ``float64``.

    - Step ``0`` is initialized to ``-inf`` (all 4 lanes unblocked).
    - Step ``i`` observes ``cummax(0..i-1)`` strictly; ``<SKIP_BREAK>`` and Rice notes
      contribute ``-inf``, guaranteeing zero step-``i`` ``dur_beats`` leakage.
    """
    if step_beats.ndim != 2:
        raise ValueError(f"Expected 2D (B, N) step_beats, got {tuple(step_beats.shape)}")
    bsz, n_steps = step_beats.shape
    device = step_beats.device
    if n_steps == 0:
        return torch.empty((bsz, 0, N_LANES), dtype=torch.float64, device=device)

    is_ln = (
        is_note_step.to(device=device, dtype=torch.bool).unsqueeze(-1)
        & active_lanes.to(device=device, dtype=torch.bool)
        & sustain_gate.to(device=device, dtype=torch.bool)
    )
    if step_ln_end_beats is not None:
        cand_end = step_ln_end_beats.to(device=device, dtype=torch.float64)
    else:
        cand_end = step_beats.to(dtype=torch.float64).unsqueeze(-1) + dur_beats.to(
            device=device, dtype=torch.float64
        )
    neg_inf = torch.full((bsz, n_steps, N_LANES), float("-inf"), dtype=torch.float64, device=device)
    emitted_end = torch.where(is_ln, cand_end, neg_inf)

    if n_steps == 1:
        return neg_inf
    cum_end = torch.cummax(emitted_end, dim=1).values
    neg_inf_0 = torch.full((bsz, 1, N_LANES), float("-inf"), dtype=torch.float64, device=device)
    return torch.cat([neg_inf_0, cum_end[:, :-1, :]], dim=1)


def compute_remaining_ln_hold_b(
    lane_hold_end_b_prev: Tensor,
    cur_beats: Tensor,
) -> Tensor:
    """Compute normalized inline hold state ``clamp(max(0, end_b - b_cur), 0, 8) / 8`` in ``fp32``."""
    b_cur = cur_beats.to(device=lane_hold_end_b_prev.device, dtype=torch.float64).unsqueeze(-1)
    finite = torch.isfinite(lane_hold_end_b_prev)
    diff = torch.where(finite, lane_hold_end_b_prev - b_cur, torch.zeros_like(lane_hold_end_b_prev))
    return (diff.clamp(0.0, 8.0) / 8.0).to(dtype=torch.float32)


def compute_causal_lane_last_tap_ms(
    t_after_ms: Tensor,
    is_note_step: Tensor,
    active_lanes: Tensor,
) -> Tensor:
    """Compute 1-step right-shifted ``lane_last_tap_ms_prev`` of shape ``(B, N, 4)`` in ``float64``.

    Step ``0`` is initialized to ``-inf``; step ``i`` observes the latest prior note timestamp
    emitted on each lane across steps ``0..i-1`` (``<SKIP_BREAK>`` and inactive lanes contribute ``-inf``).
    """
    if t_after_ms.ndim != 2:
        raise ValueError(f"Expected 2D (B, N) t_after_ms, got {tuple(t_after_ms.shape)}")
    bsz, n_steps = t_after_ms.shape
    device = t_after_ms.device
    if n_steps == 0:
        return torch.empty((bsz, 0, N_LANES), dtype=torch.float64, device=device)

    hit = is_note_step.to(device=device, dtype=torch.bool).unsqueeze(-1) & active_lanes.to(
        device=device, dtype=torch.bool
    )
    neg_inf = torch.full((bsz, n_steps, N_LANES), float("-inf"), dtype=torch.float64, device=device)
    emitted_t = torch.where(hit, t_after_ms.to(device=device, dtype=torch.float64).unsqueeze(-1), neg_inf)
    if n_steps == 1:
        return neg_inf
    cum_t = torch.cummax(emitted_t, dim=1).values
    neg_inf_0 = torch.full((bsz, 1, N_LANES), float("-inf"), dtype=torch.float64, device=device)
    return torch.cat([neg_inf_0, cum_t[:, :-1, :]], dim=1)


def compute_chord_legality_mask(
    lane_hold_end_b_prev: Tensor,
    cur_beats: Tensor,
    *,
    release_buf_b: float = 0.0,
    lane_last_tap_ms_prev: Tensor | None = None,
    cur_t_ms: Tensor | None = None,
    min_same_lane_ms: float = 0.0,
) -> tuple[Tensor, Tensor]:
    """Compute legal 15-class chord mask ``(..., 15)`` and blocked lane mask ``(..., 4)``.

    Lane ``l`` is LN-blocked iff ``b_cur < lane_hold_end_b_prev[l] + release_buf_b`` and
    tap-refractory-blocked iff ``min_same_lane_ms > 0`` and ``cur_t_ms - lane_last_tap_ms_prev[l] < min_same_lane_ms``.
    Fallback cascade preserves hard LN holds first (relaxing ``release_buf_b -> 0.0``), then unblocks
    the oldest non-LN-blocked lane if all non-LN-blocked lanes are inside the refractory window.
    """
    end_b = lane_hold_end_b_prev.to(dtype=torch.float64)
    b_cur = cur_beats.to(device=end_b.device, dtype=torch.float64).unsqueeze(-1)
    ln_hard = b_cur < end_b
    ln_blocked = b_cur < (end_b + float(release_buf_b)) if release_buf_b > 0.0 else ln_hard

    if float(min_same_lane_ms) > 0.0 and lane_last_tap_ms_prev is not None and cur_t_ms is not None:
        last_tap = lane_last_tap_ms_prev.to(device=end_b.device, dtype=torch.float64)
        t_cur = cur_t_ms.to(device=end_b.device, dtype=torch.float64).unsqueeze(-1)
        tap_blocked = (t_cur - last_tap) < float(min_same_lane_ms)
        blocked = ln_blocked | tap_blocked
        all_blocked = blocked.all(dim=-1, keepdim=True)
        if release_buf_b > 0.0:
            blocked = torch.where(all_blocked, ln_hard | tap_blocked, blocked)
            all_blocked = blocked.all(dim=-1, keepdim=True)
        # If still all 4 blocked, preserve hard LN holds first and unblock the oldest non-LN-blocked lane
        all_ln_hard = ln_hard.all(dim=-1, keepdim=True)
        earliest_ln = end_b.argmin(dim=-1, keepdim=True)
        ln_safe = torch.where(all_ln_hard, torch.ones_like(ln_hard).scatter(-1, earliest_ln, False), ln_hard)
        pos_inf = torch.full_like(last_tap, float("inf"))
        tap_rank = torch.where(ln_safe, pos_inf, last_tap)
        oldest_free = tap_rank.argmin(dim=-1, keepdim=True)
        unblock_oldest = torch.ones_like(blocked).scatter(-1, oldest_free, False)
        blocked = torch.where(all_blocked, unblock_oldest, blocked)
    else:
        blocked = ln_blocked
        all_blocked = blocked.all(dim=-1, keepdim=True)
        if release_buf_b > 0.0:
            blocked = torch.where(all_blocked, ln_hard, blocked)
            all_blocked = blocked.all(dim=-1, keepdim=True)
        # Branchless last-resort guard against empty chord support (zero GPU->CPU syncs / graph breaks)
        earliest = end_b.argmin(dim=-1, keepdim=True)
        unblock_one = torch.ones_like(blocked).scatter(-1, earliest, False)
        blocked = torch.where(all_blocked, unblock_one, blocked)

    masks_15 = torch.arange(1, N_CHORD_CLASSES + 1, device=end_b.device, dtype=torch.long).unsqueeze(-1)
    shifts_4 = torch.arange(N_LANES, device=end_b.device, dtype=torch.long).unsqueeze(0)
    class_lanes = ((masks_15 >> shifts_4) & 1).to(dtype=torch.bool)
    # class_lanes: (15, 4); blocked: (..., 4) -> (..., 15, 4) -> legal: (..., 15)
    conflict = (blocked.unsqueeze(-2) & class_lanes).any(dim=-1)
    legal_chord = ~conflict
    return legal_chord, blocked


def enforce_deco_ln_inference_constraints(
    *,
    rc_ln_mode: Literal["pure_rice", "deco_ln_only"],
    active_lanes: np.ndarray,
    currently_blocked: np.ndarray,
    sampled_sustain: np.ndarray,
    debiased_logits: np.ndarray,
    dur_beats_pred: np.ndarray,
    t_cur_ms: float,
    b_cur: float,
    t_song_ms: float,
    beat_grid: BeatGrid,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply inference DECO_LN invariants: ``pure_rice`` 0-LN, ``<= 3`` blocked cap, and ``T_song`` clamp.

    Returns:
        ``(final_sustain: bool[4], final_end_ms: float64[4], final_dur_beats: float32[4])``
    """
    end_ms = np.full(N_LANES, float(t_cur_ms), dtype=np.float64)
    dur_out = np.zeros(N_LANES, dtype=np.float32)

    if rc_ln_mode == "pure_rice":
        return np.zeros(N_LANES, dtype=bool), end_ms, dur_out

    active = np.asarray(active_lanes, dtype=bool)
    blocked = np.asarray(currently_blocked, dtype=bool)
    sustain = np.asarray(sampled_sustain, dtype=bool) & active
    logits = np.asarray(debiased_logits, dtype=np.float32)
    durs = np.asarray(dur_beats_pred, dtype=np.float32)

    # 1) Enforce (currently_blocked | newly_emitted_sustains).sum() <= 3 strictly!
    n_blocked = int(np.sum(blocked))
    if n_blocked >= 3:
        sustain[:] = False
    else:
        # Newly blocked lanes that aren't already counted in blocked
        new_lanes = np.flatnonzero(sustain & (~blocked))
        max_new = max(0, 3 - n_blocked)
        if new_lanes.size > max_new:
            order = np.argsort(-logits[new_lanes], kind="mergesort")
            drop = new_lanes[order[max_new:]]
            sustain[drop] = False

    # 2) Clamp end_ms to T_song and convert any < 1.0 beat hold cleanly to Rice
    t_song = float(t_song_ms)
    for lane in np.flatnonzero(sustain):
        pred_dur = float(np.clip(durs[lane], LN_DUR_MIN_BEATS, LN_DUR_MAX_BEATS))
        raw_end = float(beat_grid.beat_to_ms(float(b_cur) + pred_dur))
        clamped_end = min(t_song, raw_end)
        eff_dur = float(beat_grid.ms_to_beat(clamped_end)) - float(b_cur)
        if eff_dur < LN_DUR_MIN_BEATS - 1e-9 or clamped_end <= float(t_cur_ms):
            sustain[lane] = False
            end_ms[lane] = float(t_cur_ms)
            dur_out[lane] = 0.0
        else:
            end_ms[lane] = clamped_end
            dur_out[lane] = np.float32(min(LN_DUR_MAX_BEATS, max(LN_DUR_MIN_BEATS, eff_dur)))

    return sustain, end_ms, dur_out


def build_decoder_step_targets(
    row_times_ms: np.ndarray,
    chord_classes: np.ndarray,
    sustain_gate: np.ndarray,
    dur_beats: np.ndarray,
    times_ms: np.ndarray,
    beat_grid: BeatGrid,
    *,
    raw_beat_grid: BeatGrid | None = None,
    rate: float = 1.0,
    shift_ms: float = 0.0,
    w_look_ms: float = 3000.0,
    w_stride_ms: float = 2500.0,
    eps_min_ms: float = EPS_MIN_MS,
) -> dict[str, np.ndarray]:
    """Build deterministic ``<SKIP_BREAK>`` & ``<EOS>`` aligned decoder step targets for SFT.

    Reusable directly by Phase-4 ``dataset.py`` and Phase-3 tests.
    """
    ts_enc = np.asarray(times_ms, dtype=np.float64)
    n_enc = ts_enc.size
    if n_enc < 2:
        raise ValueError(f"Encoder times_ms requires >= 2 timestamps, got {n_enc}")

    row_ts = np.asarray(row_times_ms, dtype=np.float64)
    chords = np.asarray(chord_classes, dtype=np.int64)
    sg = np.asarray(sustain_gate, dtype=bool)
    db = np.asarray(dur_beats, dtype=np.float32)
    n_rows = row_ts.size
    if chords.shape != (n_rows,) or sg.shape != (n_rows, N_LANES) or db.shape != (n_rows, N_LANES):
        raise ValueError("Row target array shapes do not match row_times_ms length")

    step_type_l: list[int] = []
    target_k_l: list[int] = []
    k_anchor_l: list[int] = []
    t_before_l: list[float] = []
    t_after_l: list[float] = []
    chord_l: list[int] = []
    sg_l: list[np.ndarray] = []
    db_l: list[np.ndarray] = []

    zero_sg = np.zeros(N_LANES, dtype=bool)
    zero_db = np.zeros(N_LANES, dtype=np.float32)

    t_cur = -float(eps_min_ms)
    last_valid_t_after = 0.0
    last_valid_k_anchor = 0

    for r in range(n_rows):
        t_next = float(row_ts[r])
        while t_next > t_cur + float(w_look_ms):
            t_after_skip = t_cur + float(w_stride_ms)
            k_anc = int(np.searchsorted(ts_enc, t_after_skip, side="right")) - 1
            k_anc = max(0, min(n_enc - 1, k_anc))
            step_type_l.append(STEP_SKIP)
            target_k_l.append(0)
            k_anchor_l.append(k_anc)
            t_before_l.append(t_cur)
            t_after_l.append(t_after_skip)
            chord_l.append(0)
            sg_l.append(zero_sg)
            db_l.append(zero_db)
            t_cur = t_after_skip
            last_valid_t_after = t_after_skip
            last_valid_k_anchor = k_anc

        k_star = int(np.searchsorted(ts_enc, t_next, side="right")) - 1
        k_star = max(0, min(n_enc - 2, k_star))
        step_type_l.append(STEP_NOTE)
        target_k_l.append(k_star)
        k_anchor_l.append(k_star)
        t_before_l.append(t_cur)
        t_after_l.append(t_next)
        chord_l.append(int(chords[r]))
        sg_l.append(sg[r])
        db_l.append(db[r])
        t_cur = t_next
        last_valid_t_after = t_next
        last_valid_k_anchor = k_star

    # Append final <EOS> step, replicating previous valid (t_after, k_anchor) so E[k_anchor] never indexes -1
    step_type_l.append(STEP_EOS)
    target_k_l.append(0)
    k_anchor_l.append(last_valid_k_anchor)
    t_before_l.append(t_cur)
    t_after_l.append(last_valid_t_after)
    chord_l.append(0)
    sg_l.append(zero_sg)
    db_l.append(zero_db)

    t_before_arr = np.asarray(t_before_l, dtype=np.float64)
    t_after_arr = np.asarray(t_after_l, dtype=np.float64)
    b_before_arr = beat_grid.ms_to_beat(t_before_arr).astype(np.float64)
    b_after_arr = beat_grid.ms_to_beat(t_after_arr).astype(np.float64)

    ssm_grid = raw_beat_grid if raw_beat_grid is not None else beat_grid
    t_ssm = t_after_arr * float(rate) - float(shift_ms)
    step_bars_arr = ssm_grid.bar_index(t_ssm).astype(np.int64)
    step_bib_arr = ssm_grid.beat_in_bar(t_ssm).astype(np.float32)
    step_meter_arr = ssm_grid.meter_at(t_ssm).astype(np.float32)

    return {
        "step_type": np.asarray(step_type_l, dtype=np.int64),
        "target_k": np.asarray(target_k_l, dtype=np.int64),
        "k_anchor": np.asarray(k_anchor_l, dtype=np.int64),
        "t_before_ms": t_before_arr,
        "b_before": b_before_arr,
        "t_after_ms": t_after_arr,
        "b_after": b_after_arr,
        "chord_class": np.asarray(chord_l, dtype=np.int64),
        "sustain_gate": np.stack(sg_l, axis=0).astype(bool),
        "dur_beats": np.stack(db_l, axis=0).astype(np.float32),
        "step_bars": step_bars_arr,
        "step_beat_in_bar": step_bib_arr,
        "step_meter": step_meter_arr,
    }


@_compiler_disable
def compute_crossed_bar_novelty(
    step_bars: Tensor,
    ssm_novelty: Tensor,
    ssm_n_bars: Tensor,
    *,
    ssm_disabled: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Compute bounds-guarded ``(bar_boundary, v_nov_crossed)`` each ``(B, N)`` float32.

    - ``bar_boundary_i = 1.0`` iff ``i > 0 and bar_i > bar_{i-1}`` and valid slice
      ``(bar_{i-1}, bar_i] ∩ [0, len(v_nov))`` is non-empty (and ``not ssm_disabled``).
    - ``v_nov_crossed_i`` is the maximum of ``ssm_novelty`` over that intersection, or
      ``0.0`` when the slice is empty or ``ssm_disabled`` (``0.5x/2x`` octave relabel).
    """
    if step_bars.ndim != 2:
        raise ValueError(f"Expected 2D (B, N) step_bars, got {tuple(step_bars.shape)}")
    bsz, n_steps = step_bars.shape
    device = step_bars.device
    if n_steps == 0:
        empty = torch.empty((bsz, 0), dtype=torch.float32, device=device)
        return empty, empty

    bars = step_bars.to(dtype=torch.long)
    nov = ssm_novelty.to(device=device, dtype=torch.float32)
    n_bars = ssm_n_bars.to(device=device, dtype=torch.long)
    m_bars = nov.shape[1]

    bar_boundary = torch.zeros((bsz, n_steps), dtype=torch.float32, device=device)
    v_crossed = torch.zeros((bsz, n_steps), dtype=torch.float32, device=device)
    if n_steps == 1 or m_bars == 0:
        return bar_boundary, v_crossed

    prev_bars = bars[:, :-1]
    cur_bars = bars[:, 1:]
    crossed = cur_bars > prev_bars
    if ssm_disabled is not None:
        dis = ssm_disabled.to(device=device, dtype=torch.bool).unsqueeze(1)
        crossed = crossed & (~dis)

    lo = (prev_bars + 1).clamp_min(0)
    hi = torch.minimum(cur_bars, (n_bars - 1).unsqueeze(1))
    valid_slice = crossed & (lo <= hi) & (n_bars.unsqueeze(1) > 0)

    # Fast vectorized path for the 99% single-bar crossing case (lo == hi)
    single_bar = valid_slice & (lo == hi)
    if bool(single_bar.any()):
        safe_idx = lo.clamp(0, m_bars - 1)
        gathered = torch.gather(nov, dim=1, index=safe_idx)
        bar_boundary[:, 1:] = torch.where(single_bar, torch.ones_like(gathered), bar_boundary[:, 1:])
        v_crossed[:, 1:] = torch.where(single_bar, gathered, v_crossed[:, 1:])

    # Sparse exact range-max path for multi-bar jumps (e.g. across <SKIP_BREAK>)
    multi_bar = valid_slice & (hi > lo)
    if bool(multi_bar.any()):
        coords = torch.nonzero(multi_bar, as_tuple=False)
        for row_idx in range(coords.shape[0]):
            b = int(coords[row_idx, 0].item())
            t = int(coords[row_idx, 1].item())  # corresponds to step t + 1
            lo_i = int(lo[b, t].item())
            hi_i = int(hi[b, t].item())
            bar_boundary[b, t + 1] = 1.0
            v_crossed[b, t + 1] = nov[b, lo_i : hi_i + 1].max()

    return bar_boundary, v_crossed


@_compiler_disable
def precompute_pointer_chunk_spans(
    times_ms: Tensor,
    enc_lengths: Tensor,
    t_before_ms: Tensor,
    is_valid_step: Tensor,
    *,
    q_chunk_size: int = 128,
    eps_min_ms: float = EPS_MIN_MS,
    w_look_ms: float = 3000.0,
) -> tuple[Tensor, tuple[int, ...]]:
    """Precompute per-chunk ``(k_min[chunk, b], s_max[chunk])`` on CPU (zero GPU->CPU syncs!).

    Intended to be called inside ``collate_fn`` on CPU tensors (also works on GPU inputs as a fallback).
    """
    ts_np = times_ms.detach().cpu().numpy().astype(np.float64, copy=False)
    lens_np = enc_lengths.detach().cpu().numpy().astype(np.int64, copy=False)
    t_bef_np = t_before_ms.detach().cpu().numpy().astype(np.float64, copy=False)
    valid_np = is_valid_step.detach().cpu().numpy().astype(bool, copy=False)

    bsz, max_l = ts_np.shape
    max_n = t_bef_np.shape[1]
    q_sz = max(1, int(q_chunk_size))
    n_chunks = (max_n + q_sz - 1) // q_sz

    k_mins = np.zeros((n_chunks, bsz), dtype=np.int64)
    s_max_list: list[int] = []
    max_valid_k = max(0, max_l - 2)

    for c_idx in range(n_chunks):
        q0 = c_idx * q_sz
        q1 = min(max_n, q0 + q_sz)
        chunk_s_max = 1
        for b in range(bsz):
            l_b = int(lens_np[b])
            n_int = l_b - 1
            v_slice = valid_np[b, q0:q1]
            if n_int <= 0 or not np.any(v_slice):
                k_mins[c_idx, b] = 0
                continue
            t_valid = t_bef_np[b, q0:q1][v_slice]
            t_first = float(np.min(t_valid))
            t_last = float(np.max(t_valid))
            ts_b = ts_np[b, :l_b]
            # Smallest k in [0, n_int-1] with ts_b[k+1] > t_first + eps_min_ms
            k_lo = int(np.searchsorted(ts_b[1:], t_first + float(eps_min_ms), side="right"))
            # Largest k in [0, n_int-1] with ts_b[k] <= t_last + w_look_ms
            k_hi = int(np.searchsorted(ts_b[:-1], t_last + float(w_look_ms), side="right")) - 1
            if k_lo > k_hi or k_lo >= n_int or k_hi < 0:
                k_mins[c_idx, b] = 0
            else:
                k_mins[c_idx, b] = min(k_lo, max_valid_k)
                span = k_hi - k_lo + 1
                if span > chunk_s_max:
                    chunk_s_max = span
        s_max_list.append(chunk_s_max)

    return torch.from_numpy(k_mins), tuple(s_max_list)


@_compiler_disable
def precompute_ssm_recall_plan(
    is_note_step: Tensor,
    step_bars: Tensor,
    ssm_matched_prior_bar: Tensor,
    ssm_matched_prior_sim: Tensor,
    ssm_n_bars: Tensor,
    *,
    ssm_disabled: Tensor | None = None,
    max_notes_per_chunk: int = SSM_MAX_NOTES_PER_CHUNK,
) -> dict[str, Tensor]:
    """Precompute bar-grouped SSM recall chunk indices on CPU (zero GPU->CPU syncs in forward!).

    Assigns every eligible ``(batch_item, query_bar)`` pair a unique group ID so GPU-side
    per-query-bar SFT dropout drops/keeps all sub-chunks of the same bar atomically with
    zero ``.item()`` calls or Dynamo graph breaks.
    """
    bsz, n_steps = is_note_step.shape
    if n_steps == 0 or ssm_matched_prior_bar.shape[1] == 0:
        return {
            "ssm_q_idx": torch.zeros((0, 1), dtype=torch.long),
            "ssm_k_idx": torch.zeros((0, 1), dtype=torch.long),
            "ssm_q_mask": torch.zeros((0, 1), dtype=torch.bool),
            "ssm_k_mask": torch.zeros((0, 1), dtype=torch.bool),
            "ssm_group_sim": torch.zeros((0,), dtype=torch.float32),
            "ssm_chunk_group_id": torch.zeros((0,), dtype=torch.long),
        }

    is_note_np = is_note_step.detach().cpu().numpy().astype(bool, copy=False)
    bars_np = step_bars.detach().cpu().numpy().astype(np.int64, copy=False)
    prior_np = ssm_matched_prior_bar.detach().cpu().numpy().astype(np.int64, copy=False)
    sim_np = ssm_matched_prior_sim.detach().cpu().numpy().astype(np.float32, copy=False)
    n_bars_np = ssm_n_bars.detach().cpu().numpy().astype(np.int64, copy=False)
    dis_np = (
        ssm_disabled.detach().cpu().numpy().astype(bool, copy=False)
        if ssm_disabled is not None
        else np.zeros(bsz, dtype=bool)
    )

    max_c = max(1, int(max_notes_per_chunk))
    chunks_q: list[np.ndarray] = []
    chunks_k: list[np.ndarray] = []
    group_sims: list[float] = []
    chunk_group_ids: list[int] = []

    for b in range(bsz):
        n_b = int(n_bars_np[b])
        if dis_np[b] or n_b <= 0:
            continue
        note_pos = np.flatnonzero(is_note_np[b])
        if note_pos.size == 0:
            continue
        note_bars = bars_np[b, note_pos]
        base_off = b * n_steps

        bar_to_notes: dict[int, list[int]] = {}
        for pos_i, bar_i in zip(note_pos.tolist(), note_bars.tolist()):
            bar_to_notes.setdefault(bar_i, []).append(base_off + pos_i)

        for q_bar, q_indices in bar_to_notes.items():
            if q_bar < 0 or q_bar >= n_b or q_bar >= prior_np.shape[1]:
                continue
            p_bar = int(prior_np[b, q_bar])
            sim_val = float(sim_np[b, q_bar])
            if p_bar < 0 or p_bar >= q_bar or sim_val <= 0.0:
                continue
            prior_notes = bar_to_notes.get(p_bar)
            if not prior_notes:
                continue

            g_id = len(group_sims)
            group_sims.append(sim_val)
            k_arr = np.asarray(prior_notes[:max_c], dtype=np.int64)
            for start in range(0, len(q_indices), max_c):
                chunks_q.append(np.asarray(q_indices[start : start + max_c], dtype=np.int64))
                chunks_k.append(k_arr)
                chunk_group_ids.append(g_id)

    if not chunks_q:
        return {
            "ssm_q_idx": torch.zeros((0, 1), dtype=torch.long),
            "ssm_k_idx": torch.zeros((0, 1), dtype=torch.long),
            "ssm_q_mask": torch.zeros((0, 1), dtype=torch.bool),
            "ssm_k_mask": torch.zeros((0, 1), dtype=torch.bool),
            "ssm_group_sim": torch.zeros((0,), dtype=torch.float32),
            "ssm_chunk_group_id": torch.zeros((0,), dtype=torch.long),
        }

    n_chunks = len(chunks_q)
    q_max = max(arr.size for arr in chunks_q)
    k_max = max(arr.size for arr in chunks_k)

    q_idx_np = np.zeros((n_chunks, q_max), dtype=np.int64)
    k_idx_np = np.zeros((n_chunks, k_max), dtype=np.int64)
    q_mask_np = np.zeros((n_chunks, q_max), dtype=bool)
    k_mask_np = np.zeros((n_chunks, k_max), dtype=bool)
    for c_i in range(n_chunks):
        qa = chunks_q[c_i]
        ka = chunks_k[c_i]
        q_idx_np[c_i, : qa.size] = qa
        q_mask_np[c_i, : qa.size] = True
        k_idx_np[c_i, : ka.size] = ka
        k_mask_np[c_i, : ka.size] = True

    return {
        "ssm_q_idx": torch.from_numpy(q_idx_np),
        "ssm_k_idx": torch.from_numpy(k_idx_np),
        "ssm_q_mask": torch.from_numpy(q_mask_np),
        "ssm_k_mask": torch.from_numpy(k_mask_np),
        "ssm_group_sim": torch.tensor(group_sims, dtype=torch.float32),
        "ssm_chunk_group_id": torch.tensor(chunk_group_ids, dtype=torch.long),
    }


def _interp_1d_table(table: Tensor, x: Tensor, x_max: float) -> Tensor:
    """Piecewise-linear 1D lookup on ``table (N_bins,)`` over ``[0, x_max]``."""
    n_segs = table.shape[0] - 1
    pos = (x.to(dtype=torch.float32).clamp(0.0, float(x_max)) / float(x_max)) * float(n_segs)
    i0 = pos.floor().to(dtype=torch.long).clamp(0, n_segs - 1)
    frac = (pos - i0.to(dtype=torch.float32)).to(dtype=table.dtype)
    v0 = table[i0]
    v1 = table[i0 + 1]
    return v0 + frac * (v1 - v0)


# ---------------------------------------------------------------------------
# Multi-Head Cross-Attention & Bar-Grouped K=1 Audio-SSM Recall
# ---------------------------------------------------------------------------


class MultiHeadCrossAttention(nn.Module):
    """Multi-head cross-attention with optional precomputed K/V cache (PyTorch >= 2.2 SDPA)."""

    def __init__(
        self,
        d_model: int = 384,
        n_heads: int = 6,
        d_kv_in: int | None = None,
        *,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if d_model <= 0 or n_heads <= 0 or d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = self.d_model // self.n_heads
        self.d_kv_in = self.d_model if d_kv_in is None else int(d_kv_in)

        self.w_q = nn.Linear(self.d_model, self.d_model, bias=bias)
        self.w_k = nn.Linear(self.d_kv_in, self.d_model, bias=bias)
        self.w_v = nn.Linear(self.d_kv_in, self.d_model, bias=bias)
        self.w_o = nn.Linear(self.d_model, self.d_model, bias=bias)

    def project_kv(self, kv_in: Tensor) -> tuple[Tensor, Tensor]:
        """Project ``(B, S_kv, d_kv_in)`` into ``(K, V)`` each ``(B, n_heads, S_kv, d_head)``."""
        bsz, s_kv, _ = kv_in.shape
        x_kv = _match_linear_dtype(kv_in, self.w_k)
        k = self.w_k(x_kv).view(bsz, s_kv, self.n_heads, self.d_head).transpose(1, 2).contiguous()
        v = self.w_v(x_kv).view(bsz, s_kv, self.n_heads, self.d_head).transpose(1, 2).contiguous()
        return k, v

    def forward(
        self,
        q_in: Tensor,
        kv_in: Tensor | None = None,
        *,
        kv_valid_mask: Tensor | None = None,
        cached_kv: tuple[Tensor, Tensor] | None = None,
    ) -> Tensor:
        bsz, s_q, _ = q_in.shape
        x_q = _match_linear_dtype(q_in, self.w_q)
        q = self.w_q(x_q).view(bsz, s_q, self.n_heads, self.d_head).transpose(1, 2)

        if cached_kv is not None:
            k, v = cached_kv
            if k.shape[0] == 1 and bsz > 1:
                k = k.expand(bsz, -1, -1, -1)
                v = v.expand(bsz, -1, -1, -1)
        else:
            if kv_in is None:
                raise ValueError("Either kv_in or cached_kv must be provided")
            k, v = self.project_kv(kv_in)

        if q.dtype != k.dtype:
            k = k.to(dtype=q.dtype)
            v = v.to(dtype=q.dtype)

        attn_mask: Tensor | None = None
        if kv_valid_mask is not None:
            # SDPA boolean mask: True means attend, False means mask out
            attn_mask = kv_valid_mask.to(device=q.device, dtype=torch.bool)[:, None, None, :]

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(bsz, s_q, self.d_model)
        return self.w_o(_match_linear_dtype(out, self.w_o))


class BarGroupedSSMRecall(nn.Module):
    """K=1 sub-chunked (<= 64 notes/chunk) bar-grouped Audio-SSM memory recall (§3.4 & v4.4 §3.3).

    - ``ssm_version in ("v4.2", "v4.3")``: Legacy 144D KV source scaled by flat bar ``sim_bar``.
    - ``ssm_version == "v4.4"``: 208D KV source (144D emit_emb + 64D ``e_anc_prior`` projection +
      bar phase) with dual direct/mirrored (0123<->3210) KV channels + per-head learned mirror
      toggle, ``[g_beat, sim_bar]`` query injection, and sharp per-beat gate ``g_beat`` residual
      scaling (strictly ``0.0`` perturbation whenever ``g_beat == 0.0``).
    """

    def __init__(
        self,
        d_model: int = 384,
        n_heads: int = 6,
        emit_dim: int = EMIT_EMB_DIM,
        *,
        max_notes_per_chunk: int = SSM_MAX_NOTES_PER_CHUNK,
        dropout_p: float = SSM_DROPOUT_P,
        ssm_version: Literal["v4.2", "v4.3", "v4.4"] = "v4.3",
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.emit_dim = int(emit_dim)
        self.max_notes_per_chunk = int(max_notes_per_chunk)
        self.dropout_p = float(dropout_p)
        self.ssm_version = str(ssm_version)
        self.is_v44 = self.ssm_version == "v4.4"
        self.kv_dim = (self.emit_dim + SSM_KV_ENC_DIM) if self.is_v44 else self.emit_dim

        self.q_norm = RMSNorm(self.d_model, eps=eps)
        self.phase_enc = nn.Linear(8, self.kv_dim, bias=True)
        self.attn = MultiHeadCrossAttention(
            d_model=self.d_model,
            n_heads=self.n_heads,
            d_kv_in=self.kv_dim,
            bias=False,
        )
        if self.is_v44:
            self.enc_kv_proj: nn.Linear | None = nn.Linear(self.d_model, SSM_KV_ENC_DIM, bias=True)
            self.q_sim_proj: nn.Linear | None = nn.Linear(2, self.d_model, bias=True)
            self.mirror_toggle: nn.Linear | None = nn.Linear(self.d_model, self.n_heads, bias=True)
            nn.init.normal_(self.q_sim_proj.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.q_sim_proj.bias)
            nn.init.normal_(self.mirror_toggle.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.mirror_toggle.bias)
        else:
            self.enc_kv_proj = None
            self.q_sim_proj = None
            self.mirror_toggle = None

    @staticmethod
    def compute_bar_phase_features(beat_in_bar: Tensor, meter: Tensor) -> Tensor:
        """Compute 8-dim bar-relative ``(sin, cos)`` for ``P in {0.5, 1.0, 2.0, meter}``."""
        phi = beat_in_bar.to(dtype=torch.float32)
        m = meter.to(device=phi.device, dtype=torch.float32).clamp_min(1.0)
        two_pi = 2.0 * math.pi
        a0 = (two_pi / 0.5) * phi
        a1 = (two_pi / 1.0) * phi
        a2 = (two_pi / 2.0) * phi
        a3 = (two_pi * phi) / m
        return torch.stack(
            [
                torch.sin(a0),
                torch.cos(a0),
                torch.sin(a1),
                torch.cos(a1),
                torch.sin(a2),
                torch.cos(a2),
                torch.sin(a3),
                torch.cos(a3),
            ],
            dim=-1,
        )

    def build_kv_source(
        self,
        emit_emb: Tensor,
        beat_in_bar: Tensor,
        meter: Tensor,
        *,
        e_anc_prior: Tensor | None = None,
        emit_emb_mirror: Tensor | None = None,
    ) -> Tensor:
        """Build K/V source (144D for <=v4.3; 208D or (..., 2, 208) direct+mirror for v4.4)."""
        phase_feat = self.compute_bar_phase_features(beat_in_bar, meter)
        phase_proj = self.phase_enc(_match_linear_dtype(phase_feat, self.phase_enc))
        if not self.is_v44:
            return emit_emb.to(dtype=phase_proj.dtype) + phase_proj

        assert self.enc_kv_proj is not None
        if e_anc_prior is not None:
            enc_64 = self.enc_kv_proj(_match_linear_dtype(e_anc_prior, self.enc_kv_proj)).to(
                dtype=phase_proj.dtype
            )
        else:
            enc_64 = torch.zeros(
                (*emit_emb.shape[:-1], SSM_KV_ENC_DIM),
                device=emit_emb.device,
                dtype=phase_proj.dtype,
            )
        kv_dir = torch.cat([emit_emb.to(dtype=phase_proj.dtype), enc_64], dim=-1) + phase_proj
        if emit_emb_mirror is None:
            return kv_dir
        kv_mir = torch.cat([emit_emb_mirror.to(dtype=phase_proj.dtype), enc_64], dim=-1) + phase_proj
        return torch.stack([kv_dir, kv_mir], dim=-2)

    def project_kv(self, kv_src: Tensor) -> tuple[Tensor, ...]:
        """Project KV source into cached tensors: ``(K, V)`` for <=v4.3 or ``(K_d, V_d, K_m, V_m)`` for v4.4."""
        if not self.is_v44:
            return self.attn.project_kv(kv_src)
        if kv_src.ndim == 4 and kv_src.shape[-2] == 2:
            k_dir, v_dir = self.attn.project_kv(kv_src[..., 0, :])
            k_mir, v_mir = self.attn.project_kv(kv_src[..., 1, :])
            return (k_dir, v_dir, k_mir, v_mir)
        k_dir, v_dir = self.attn.project_kv(kv_src)
        return (k_dir, v_dir, k_dir, v_dir)

    def _attend_v44(
        self,
        q_in: Tensor,
        k_dir: Tensor,
        v_dir: Tensor,
        k_mir: Tensor,
        v_mir: Tensor,
        *,
        kv_valid_mask: Tensor | None = None,
    ) -> Tensor:
        assert self.mirror_toggle is not None
        bsz, s_q, _ = q_in.shape
        x_q = _match_linear_dtype(q_in, self.attn.w_q)
        q = self.attn.w_q(x_q).view(bsz, s_q, self.n_heads, self.attn.d_head).transpose(1, 2)

        if k_dir.shape[0] == 1 and bsz > 1:
            k_dir = k_dir.expand(bsz, -1, -1, -1)
            v_dir = v_dir.expand(bsz, -1, -1, -1)
            k_mir = k_mir.expand(bsz, -1, -1, -1)
            v_mir = v_mir.expand(bsz, -1, -1, -1)
        if q.dtype != k_dir.dtype:
            k_dir = k_dir.to(dtype=q.dtype)
            v_dir = v_dir.to(dtype=q.dtype)
            k_mir = k_mir.to(dtype=q.dtype)
            v_mir = v_mir.to(dtype=q.dtype)

        attn_mask: Tensor | None = None
        if kv_valid_mask is not None:
            attn_mask = kv_valid_mask.to(device=q.device, dtype=torch.bool)[:, None, None, :]

        o_dir = F.scaled_dot_product_attention(q, k_dir, v_dir, attn_mask=attn_mask, is_causal=False)
        o_mir = F.scaled_dot_product_attention(q, k_mir, v_mir, attn_mask=attn_mask, is_causal=False)
        m_gate = torch.sigmoid(
            self.mirror_toggle(_match_linear_dtype(q_in, self.mirror_toggle)).float()
        ).to(dtype=o_dir.dtype)
        m_gate = m_gate.transpose(1, 2).unsqueeze(-1)  # (B, n_heads, S_q, 1)
        out = o_dir + m_gate * (o_mir - o_dir)
        out = out.transpose(1, 2).contiguous().view(bsz, s_q, self.d_model)
        return self.attn.w_o(_match_linear_dtype(out, self.attn.w_o))

    def recall_step(
        self,
        h_pre_step: Tensor,
        cached_kv: tuple[Tensor, ...] | None,
        sim_weight: float,
        *,
        g_beat: float | None = None,
    ) -> Tensor:
        """Single-step inference recall: ``h_pre + w * ssm_attn(...)`` (exact 0.0 when gated off)."""
        if cached_kv is None or float(sim_weight) <= 0.0:
            return h_pre_step
        if not self.is_v44:
            q_norm = self.q_norm(h_pre_step).unsqueeze(1)  # (B, 1, d_model)
            attn_out = self.attn(q_norm, cached_kv=(cached_kv[0], cached_kv[1])).squeeze(1)
            return h_pre_step + float(sim_weight) * attn_out.to(dtype=h_pre_step.dtype)

        g_val = float(sim_weight) if g_beat is None else float(g_beat)
        if g_val <= 0.0:
            return h_pre_step
        assert self.q_sim_proj is not None
        bsz = h_pre_step.shape[0]
        q_base = self.q_norm(h_pre_step).unsqueeze(1)  # (B, 1, d_model)
        sim_pair = (
            h_pre_step.new_tensor([g_val, float(sim_weight)], dtype=torch.float32)
            .view(1, 1, 2)
            .expand(bsz, 1, 2)
        )
        q_in = q_base + self.q_sim_proj(_match_linear_dtype(sim_pair, self.q_sim_proj)).to(
            dtype=q_base.dtype
        )
        if len(cached_kv) == 4:
            k_dir, v_dir, k_mir, v_mir = cached_kv
        else:
            k_dir, v_dir = cached_kv[0], cached_kv[1]
            k_mir, v_mir = k_dir, v_dir
        attn_out = self._attend_v44(q_in, k_dir, v_dir, k_mir, v_mir).squeeze(1)
        return h_pre_step + g_val * attn_out.to(dtype=h_pre_step.dtype)

    def forward(
        self,
        h_pre: Tensor,
        emit_emb: Tensor,
        is_note_step: Tensor,
        step_bars: Tensor,
        step_beat_in_bar: Tensor,
        step_meter: Tensor,
        ssm_matched_prior_bar: Tensor,
        ssm_matched_prior_sim: Tensor,
        ssm_n_bars: Tensor,
        *,
        ssm_disabled: Tensor | None = None,
        ssm_q_idx: Tensor | None = None,
        ssm_k_idx: Tensor | None = None,
        ssm_q_mask: Tensor | None = None,
        ssm_k_mask: Tensor | None = None,
        ssm_group_sim: Tensor | None = None,
        ssm_chunk_group_id: Tensor | None = None,
        e_anchor: Tensor | None = None,
        emit_emb_mirror: Tensor | None = None,
        ssm_matched_prior_beat_sim: Tensor | None = None,
    ) -> Tensor:
        """Sub-chunked (<= 64 notes/chunk) parallel SFT bar-grouped SSM recall (zero GPU->CPU syncs)."""
        bsz, n_steps, _ = h_pre.shape
        if n_steps == 0 or ssm_matched_prior_bar.shape[1] == 0:
            return h_pre

        device = h_pre.device
        if (
            ssm_q_idx is not None
            and ssm_k_idx is not None
            and ssm_q_mask is not None
            and ssm_k_mask is not None
            and ssm_group_sim is not None
            and ssm_chunk_group_id is not None
        ):
            q_idx = ssm_q_idx.to(device=device, dtype=torch.long)
            k_idx = ssm_k_idx.to(device=device, dtype=torch.long)
            q_mask = ssm_q_mask.to(device=device, dtype=torch.bool)
            k_mask = ssm_k_mask.to(device=device, dtype=torch.bool)
            group_sim = ssm_group_sim.to(device=device, dtype=torch.float32)
            chunk_group_id = ssm_chunk_group_id.to(device=device, dtype=torch.long)
        else:
            plan = precompute_ssm_recall_plan(
                is_note_step,
                step_bars,
                ssm_matched_prior_bar,
                ssm_matched_prior_sim,
                ssm_n_bars,
                ssm_disabled=ssm_disabled,
                max_notes_per_chunk=self.max_notes_per_chunk,
            )
            q_idx = plan["ssm_q_idx"].to(device=device, dtype=torch.long)
            k_idx = plan["ssm_k_idx"].to(device=device, dtype=torch.long)
            q_mask = plan["ssm_q_mask"].to(device=device, dtype=torch.bool)
            k_mask = plan["ssm_k_mask"].to(device=device, dtype=torch.bool)
            group_sim = plan["ssm_group_sim"].to(device=device, dtype=torch.float32)
            chunk_group_id = plan["ssm_chunk_group_id"].to(device=device, dtype=torch.long)

        if q_idx.shape[0] == 0:
            return h_pre

        # Per-query-bar SFT dropout purely on device (zero .item() / zero Dynamo graph breaks!)
        if self.training and self.dropout_p > 0.0:
            keep_group = torch.rand(group_sim.shape, device=device, dtype=torch.float32) >= self.dropout_p
            eff_group_sim = torch.where(keep_group, group_sim, torch.zeros_like(group_sim))
        else:
            keep_group = torch.ones(group_sim.shape, device=device, dtype=torch.bool)
            eff_group_sim = group_sim

        q_norm_flat = self.q_norm(h_pre).reshape(bsz * n_steps, self.d_model)
        if not self.is_v44:
            sim_w = eff_group_sim[chunk_group_id].to(dtype=h_pre.dtype).view(-1, 1, 1)
            kv_src_flat = self.build_kv_source(emit_emb, step_beat_in_bar, step_meter).reshape(
                bsz * n_steps, self.kv_dim
            )
            q_packed = q_norm_flat[q_idx]  # (C, q_max, d_model)
            kv_packed = kv_src_flat[k_idx]  # (C, k_max, 144)
            attn_out = self.attn(q_packed, kv_packed, kv_valid_mask=k_mask)
            attn_out = (attn_out * sim_w).to(dtype=h_pre.dtype)
        else:
            assert self.q_sim_proj is not None
            sim_bar_q = eff_group_sim[chunk_group_id].unsqueeze(1).expand_as(q_idx)  # (C, q_max) float32
            if ssm_matched_prior_beat_sim is not None and ssm_matched_prior_beat_sim.shape[1] > 0 and ssm_matched_prior_beat_sim.shape[2] > 0:
                beat_sim_t = ssm_matched_prior_beat_sim.to(device=device, dtype=torch.float32)
                max_b_idx = beat_sim_t.shape[1] - 1
                max_m_idx = beat_sim_t.shape[2] - 1
                b_safe = step_bars.clamp(0, max_b_idx)
                beat_raw = step_beat_in_bar.floor().to(dtype=torch.long)
                beat_safe = beat_raw.clamp(0, max_m_idx)
                valid_b = (
                    (step_bars >= 0)
                    & (step_bars < ssm_n_bars.unsqueeze(1))
                    & (step_bars <= max_b_idx)
                    & (beat_raw >= 0)
                    & (beat_raw <= max_m_idx)
                )
                b_ar = torch.arange(bsz, device=device, dtype=torch.long).unsqueeze(1)
                raw_bsim = torch.where(valid_b, beat_sim_t[b_ar, b_safe, beat_safe], torch.zeros_like(step_beat_in_bar))
                g_step = ((raw_bsim - SSM_BEAT_GATE_LOW) / max(SSM_BEAT_GATE_HIGH - SSM_BEAT_GATE_LOW, 1e-4)).clamp(0.0, 1.0)
                g_beat_q = g_step.reshape(bsz * n_steps)[q_idx]
                keep_q = keep_group[chunk_group_id].unsqueeze(1).expand_as(q_idx)
                g_beat_q = torch.where(keep_q, g_beat_q, torch.zeros_like(g_beat_q))
            else:
                g_beat_q = sim_bar_q

            q_base_packed = q_norm_flat[q_idx]  # (C, q_max, d_model)
            sim_pair = torch.stack([g_beat_q, sim_bar_q], dim=-1)  # (C, q_max, 2)
            q_packed = q_base_packed + self.q_sim_proj(_match_linear_dtype(sim_pair, self.q_sim_proj)).to(
                dtype=q_base_packed.dtype
            )

            kv_dual = self.build_kv_source(
                emit_emb,
                step_beat_in_bar,
                step_meter,
                e_anc_prior=e_anchor,
                emit_emb_mirror=emit_emb_mirror if emit_emb_mirror is not None else emit_emb,
            )  # (B, N, 2, 208)
            kv_flat = kv_dual.reshape(bsz * n_steps, 2, self.kv_dim)
            kv_packed = kv_flat[k_idx]  # (C, k_max, 2, 208)
            k_dir, v_dir = self.attn.project_kv(kv_packed[:, :, 0, :])
            k_mir, v_mir = self.attn.project_kv(kv_packed[:, :, 1, :])
            attn_out = self._attend_v44(q_packed, k_dir, v_dir, k_mir, v_mir, kv_valid_mask=k_mask)
            attn_out = (attn_out * g_beat_q.unsqueeze(-1).to(dtype=attn_out.dtype)).to(dtype=h_pre.dtype)

        # Static-shape branchless scatter (eliminates q_idx[q_mask] boolean-index nonzero sync!)
        masked_out = torch.where(q_mask.unsqueeze(-1), attn_out, torch.zeros_like(attn_out))
        delta_flat = torch.zeros(bsz * n_steps, self.d_model, dtype=h_pre.dtype, device=device)
        delta_flat = delta_flat.index_add(0, q_idx.reshape(-1), masked_out.reshape(-1, self.d_model))
        return h_pre + delta_flat.view(bsz, n_steps, self.d_model)


# ---------------------------------------------------------------------------
# Causal Liquid Decoder Layer & Full Two-Phase LiquidDecoder
# ---------------------------------------------------------------------------


class LiquidDecoderBlock(nn.Module):
    """Causal ContinuousLiquidScan + Prefix Cross-Attn + SwiGLU block (with optional Layer-3 z_layer)."""

    def __init__(
        self,
        d_model: int = 384,
        d_ff: int = 1024,
        n_heads: int = 6,
        tau_phys_range: tuple[float, float] = (0.010, 0.200),
        tau_beat_range: tuple[float, float] = (0.05, 1.0),
        *,
        d_z: int = 0,
        tau_beat_z_range: tuple[float, float] | None = None,
        residual_dropout: float = 0.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_z = int(d_z)
        self.residual_dropout = float(residual_dropout)

        self.norm1 = RMSNorm(self.d_model, eps=eps)
        self.scan = ContinuousLiquidScan(
            d_in=self.d_model,
            d_state=self.d_model,
            tau_phys_range=tau_phys_range,
            tau_beat_range=tau_beat_range,
            d_z=self.d_z,
            tau_beat_z_range=tau_beat_z_range,
        )
        self.scan_out_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.drop = nn.Dropout(self.residual_dropout)

        if self.d_z > 0:
            self.w_nov = nn.Parameter(torch.ones(self.d_z, dtype=torch.float32))
            self.b_nov = nn.Parameter(torch.full((self.d_z,), -2.0, dtype=torch.float32))
        else:
            self.register_parameter("w_nov", None)
            self.register_parameter("b_nov", None)

        self.norm2 = RMSNorm(self.d_model, eps=eps)
        self.prefix_attn = MultiHeadCrossAttention(
            d_model=self.d_model,
            n_heads=n_heads,
            d_kv_in=self.d_model,
            bias=False,
        )

        self.norm3 = RMSNorm(self.d_model, eps=eps)
        self.ffn = SwiGLU(d_model=self.d_model, d_ff=d_ff, bias=False)

    def compute_r_nov(
        self,
        step_bars: Tensor,
        ssm_novelty: Tensor,
        ssm_n_bars: Tensor,
        *,
        ssm_disabled: Tensor | None = None,
        bar_boundary: Tensor | None = None,
        v_nov_crossed: Tensor | None = None,
    ) -> Tensor:
        """Compute Layer-3 novelty reset rate ``bar_boundary * softplus(w_nov * v_nov_crossed + b_nov)``."""
        if self.d_z <= 0 or self.w_nov is None or self.b_nov is None:
            raise ValueError("compute_r_nov requires a Layer-3 block with d_z > 0")
        if bar_boundary is not None and v_nov_crossed is not None:
            bb = bar_boundary.to(device=self.w_nov.device, dtype=torch.float32)
            v_crossed = v_nov_crossed.to(device=self.w_nov.device, dtype=torch.float32)
        else:
            bb, v_crossed = compute_crossed_bar_novelty(
                step_bars, ssm_novelty, ssm_n_bars, ssm_disabled=ssm_disabled
            )
        rate_raw = F.softplus(
            v_crossed.unsqueeze(-1) * self.w_nov.to(dtype=torch.float32)
            + self.b_nov.to(dtype=torch.float32)
        )
        return bb.unsqueeze(-1) * rate_raw

    def compute_r_nov_step(self, bar_boundary: float, v_nov_crossed: float, bsz: int, device: torch.device) -> Tensor:
        """Compute single-step ``(B, d_z)`` fp32 novelty rate for inference."""
        if self.d_z <= 0 or self.w_nov is None or self.b_nov is None:
            raise ValueError("compute_r_nov_step requires a Layer-3 block with d_z > 0")
        if bar_boundary <= 0.0:
            return torch.zeros((bsz, self.d_z), dtype=torch.float32, device=device)
        rate_1d = float(bar_boundary) * F.softplus(
            float(v_nov_crossed) * self.w_nov.to(device=device, dtype=torch.float32)
            + self.b_nov.to(device=device, dtype=torch.float32)
        )
        return rate_1d.unsqueeze(0).expand(bsz, -1)

    def forward(
        self,
        x: Tensor,
        dt_sec: Tensor,
        dt_beat: Tensor,
        prefix_emb: Tensor,
        prefix_mask: Tensor,
        dec_lengths: Tensor | None = None,
        *,
        extra_rate: Tensor | None = None,
    ) -> Tensor:
        h_scan = self.scan(
            self.norm1(x),
            dt_sec,
            dt_beat,
            lengths=dec_lengths,
            reverse=False,
            extra_rate=extra_rate,
        )
        x = x + self.drop(self.scan_out_proj(_match_linear_dtype(h_scan, self.scan_out_proj)))
        x = x + self.prefix_attn(self.norm2(x), prefix_emb, kv_valid_mask=prefix_mask)
        x = x + self.drop(self.ffn(self.norm3(x)))
        return x

    def step(
        self,
        x_t: Tensor,
        dt_sec_t: Tensor,
        dt_beat_t: Tensor,
        state_prev: Tensor | None,
        cached_prefix_kv: tuple[Tensor, Tensor],
        prefix_mask: Tensor,
        *,
        is_first_step: bool = False,
        extra_rate_t: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Single-step autoregressive block forward returning ``(x_out, next_scan_state_fp32)``."""
        h_scan, next_state = self.scan.step(
            self.norm1(x_t),
            dt_sec_t,
            dt_beat_t,
            state_prev,
            is_first_step=is_first_step,
            extra_rate_t=extra_rate_t,
        )
        x_t = x_t + self.scan_out_proj(_match_linear_dtype(h_scan, self.scan_out_proj))
        attn_out = self.prefix_attn(
            self.norm2(x_t).unsqueeze(1),
            cached_kv=cached_prefix_kv,
            kv_valid_mask=prefix_mask,
        ).squeeze(1)
        x_t = x_t + attn_out
        x_t = x_t + self.ffn(self.norm3(x_t))
        return x_t, next_state


def _resolve_decoder_timescales(
    n_layers: int,
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    if n_layers <= 0:
        raise ValueError(f"dec_layers must be positive, got {n_layers}")
    if n_layers == 3:
        return list(DECODER_TIMESCALE_TIERS)
    return [DECODER_TIMESCALE_TIERS[min(2, (idx * 3) // n_layers)] for idx in range(n_layers)]


class LiquidDecoder(nn.Module):
    """Strictly causal two-phase audio-grounded Continuous-Time Liquid Decoder (§3.4)."""

    def __init__(
        self,
        prefix_vocab_size: int,
        d_model: int = 384,
        n_layers: int = 3,
        d_ff: int = 1024,
        n_heads: int = 6,
        d_ptr: int = 128,
        q_chunk_size: int = 128,
        w_look_sec: float = 3.0,
        d_z: int = 64,
        *,
        ssm_dropout_p: float = SSM_DROPOUT_P,
        ssm_version: Literal["v4.2", "v4.3", "v4.4"] = "v4.3",
        use_subframe_anchor_lerp: bool = False,
        use_aux_future_size_head: bool = False,
        emit_drop_prob: float = 0.0,
        has_chord_drop_emb: bool | None = None,
        residual_dropout: float = 0.0,
        use_section_channel: bool = False,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if d_model <= 0 or d_ptr <= 0 or n_layers <= 0:
            raise ValueError("d_model, d_ptr, and n_layers must be positive")
        if d_z < 0 or d_z > d_model:
            raise ValueError(f"d_z must satisfy 0 <= d_z <= d_model ({d_model}), got {d_z}")
        if not (0.0 <= float(emit_drop_prob) < 1.0):
            raise ValueError(f"emit_drop_prob must be in [0, 1), got {emit_drop_prob}")

        self.prefix_vocab_size = int(prefix_vocab_size)
        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.d_ff = int(d_ff)
        self.n_heads = int(n_heads)
        self.d_ptr = int(d_ptr)
        self.q_chunk_size = int(q_chunk_size)
        self.w_look_ms = float(w_look_sec) * 1000.0
        self.eps_min_ms = EPS_MIN_MS
        self.d_z = int(d_z)
        self.residual_dropout = float(residual_dropout)
        self.use_section_channel = bool(use_section_channel)
        self.ssm_version = str(ssm_version)
        self.use_subframe_anchor_lerp = bool(use_subframe_anchor_lerp)
        self.use_aux_future_size_head = bool(use_aux_future_size_head)
        self.emit_drop_prob = float(emit_drop_prob)
        self._ptr_scale = 1.0 / math.sqrt(float(self.d_ptr))

        # Stage-3 Prefix Embedding & Step-0 Readout Initialization
        self.prefix_emb = nn.Embedding(self.prefix_vocab_size, self.d_model, padding_idx=0)
        self.init_h0_proj = nn.Linear(self.d_model, self.d_model, bias=True)
        self.init_h0_norm = RMSNorm(self.d_model, eps=eps)

        # Phase A: Pointer Projections, Special Action Keys, 64-bin 1D Additive Biases, MLP_alpha
        self.ptr_q = nn.Linear(self.d_model, self.d_ptr, bias=False)
        self.ptr_k = nn.Linear(self.d_model, self.d_ptr, bias=False)
        self.ptr_k_skip = nn.Parameter(torch.empty(self.d_ptr))
        self.ptr_k_eos = nn.Parameter(torch.empty(self.d_ptr))
        nn.init.normal_(self.ptr_k_skip, mean=0.0, std=0.02)
        nn.init.normal_(self.ptr_k_eos, mean=0.0, std=0.02)
        self.bias_t_table = nn.Parameter(torch.zeros(PTR_BIAS_BINS, dtype=torch.float32))
        self.bias_b_table = nn.Parameter(torch.zeros(PTR_BIAS_BINS, dtype=torch.float32))

        self.mlp_alpha = nn.Sequential(
            nn.Linear(3 * self.d_model + 1, 256, bias=True),
            nn.SiLU(),
            nn.Linear(256, 1, bias=True),
        )

        # Phase B: Domain-Leak-Free emit_emb (144 = 96 + 48) & Input Projection (d_model + 144 + 4)
        self.chord_emb = nn.Embedding(CHORD_VOCAB_SIZE, CHORD_EMB_DIM)
        self.sustain_proj = nn.Linear(2 * N_LANES, SUSTAIN_PROJ_DIM, bias=True)
        self.in_proj = nn.Linear(self.d_model + EMIT_EMB_DIM + N_LANES, self.d_model, bias=True)
        use_drop_param = (
            bool(has_chord_drop_emb) if has_chord_drop_emb is not None else (self.emit_drop_prob > 0.0)
        )
        if use_drop_param:
            self.chord_drop_emb: nn.Parameter | None = nn.Parameter(torch.empty(EMIT_EMB_DIM))
            nn.init.normal_(self.chord_drop_emb, mean=0.0, std=0.02)
        else:
            self.chord_drop_emb = None
        if self.use_section_channel:
            # 14-entry per-section style/rest channel (padding_idx=0 -> exact zero for <SEC_AUTO>!)
            self.section_style_emb: nn.Embedding | None = nn.Embedding(
                SECTION_STYLE_VOCAB_SIZE, self.d_model, padding_idx=SEC_AUTO_ID
            )
            nn.init.normal_(self.section_style_emb.weight, mean=0.0, std=0.02)
            with torch.no_grad():
                self.section_style_emb.weight[SEC_AUTO_ID].zero_()
        else:
            self.section_style_emb = None

        # 3-Layer Causal ContinuousLiquidScan + Prefix Cross-Attn + SwiGLU
        tier_specs = _resolve_decoder_timescales(self.n_layers)
        layers_list: list[LiquidDecoderBlock] = []
        for idx, (tp_rng, tb_rng) in enumerate(tier_specs):
            is_last = idx == self.n_layers - 1
            layers_list.append(
                LiquidDecoderBlock(
                    d_model=self.d_model,
                    d_ff=self.d_ff,
                    n_heads=self.n_heads,
                    tau_phys_range=tp_rng,
                    tau_beat_range=tb_rng,
                    d_z=self.d_z if is_last else 0,
                    tau_beat_z_range=Z_LAYER_TAU_BEAT_RANGE if (is_last and self.d_z > 0) else None,
                    residual_dropout=self.residual_dropout,
                    eps=eps,
                )
            )
        self.layers = nn.ModuleList(layers_list)

        # K=1 Sub-Chunked Bar-Grouped Audio-SSM Cross-Section Memory Recall
        self.ssm_recall = BarGroupedSSMRecall(
            d_model=self.d_model,
            n_heads=self.n_heads,
            emit_dim=EMIT_EMB_DIM,
            dropout_p=ssm_dropout_p,
            ssm_version=ssm_version,
            eps=eps,
        )

        # Output Heads (Chord 15-class, DECO_LN Sustain + Duration, Hitsound/Volume) & Readout Fold
        self.head_norm = RMSNorm(self.d_model, eps=eps)
        self.chord_head = nn.Linear(self.d_model, N_CHORD_CLASSES, bias=True)
        if self.use_aux_future_size_head:
            # v4.4 2-step lookahead auxiliary head predicting chord_size(t+1) & chord_size(t+2) in {1..4}
            # Executed ONLY during SFT forward() -> zero inference overhead!
            self.aux_future_size_head: nn.Linear | None = nn.Linear(self.d_model, 8, bias=True)
        else:
            self.aux_future_size_head = None

        cond_dim = 2 * self.d_model + CHORD_EMB_DIM
        self.sustain_head = nn.Sequential(
            nn.Linear(cond_dim, 128, bias=True),
            nn.SiLU(),
            nn.Linear(128, 2 * N_LANES, bias=True),
        )
        self.hitsound_head = nn.Sequential(
            nn.Linear(cond_dim, 128, bias=True),
            nn.SiLU(),
            nn.Linear(128, 8 + 5, bias=True),
        )

        self.w_emit = nn.Linear(EMIT_EMB_DIM, self.d_model, bias=True)
        self.readout_norm = RMSNorm(self.d_model, eps=eps)

        # Optional targeted torch.compile callables (never alter state_dict keys or inference path!)
        self._compiled_pre_pointer_fn: Any = None
        self._compiled_score_pointer_chunk_fn: Any = None

    # -----------------------------------------------------------------------
    # Shared Prefix / Projection / Embedding Helpers
    # -----------------------------------------------------------------------

    def embed_prefix(self, prefix_ids: Tensor) -> Tensor:
        return self.prefix_emb(prefix_ids.to(dtype=torch.long))

    def embed_section_style(self, section_ids: Tensor) -> Tensor:
        """Sum 3-slot section ID triplets ``(..., 3)`` into ``(..., d_model)`` (0 / out-of-range = exact zero)."""
        if self.section_style_emb is None:
            raise RuntimeError("embed_section_style called on decoder with use_section_channel=False")
        raw_ids = section_ids.to(dtype=torch.long)
        valid = (raw_ids >= 0) & (raw_ids < SECTION_STYLE_VOCAB_SIZE)
        ids = torch.where(valid, raw_ids, torch.zeros_like(raw_ids))
        return self.section_style_emb(ids).sum(dim=-2)

    def init_hidden(
        self,
        prefix_ids: Tensor,
        prefix_mask: Tensor,
        *,
        prefix_emb: Tensor | None = None,
    ) -> Tensor:
        """Compute initial Step-0 Phase-A pointer readout ``h_{-1}`` from non-pad prefix mean."""
        p_emb = self.embed_prefix(prefix_ids) if prefix_emb is None else prefix_emb
        m = prefix_mask.to(device=p_emb.device, dtype=p_emb.dtype).unsqueeze(-1)
        pooled = (p_emb * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
        return self.init_h0_norm(self.init_h0_proj(_match_linear_dtype(pooled, self.init_h0_proj)))

    def precompute_prefix_kv(self, prefix_emb: Tensor) -> list[tuple[Tensor, Tensor]]:
        """Cache Prefix Cross-Attention ``(K, V)`` across all Decoder layers once per song."""
        return [blk.prefix_attn.project_kv(prefix_emb) for blk in self.layers]

    def project_encoder_keys(self, encoder_out: Tensor) -> Tensor:
        """Project Encoder outputs ``E[:, :-1]`` into pointer keys ``(B, L - 1, d_ptr)``."""
        if encoder_out.shape[1] <= 1:
            return encoder_out.new_empty((encoder_out.shape[0], 0, self.d_ptr))
        e_left = encoder_out[:, :-1, :]
        return self.ptr_k(_match_linear_dtype(e_left, self.ptr_k))

    def project_pointer_query(self, h_prev: Tensor) -> Tensor:
        """Project readout state ``h_{i-1}`` ``(..., d_model)`` to pointer query ``(..., d_ptr)``."""
        return self.ptr_q(_match_linear_dtype(h_prev, self.ptr_q))

    def build_emit_embedding(
        self,
        chord_token_id: Tensor,
        sustain_gate: Tensor,
        dur_beats: Tensor,
    ) -> Tensor:
        """Build 144-dim domain-leak-free ``emit_emb`` (strictly decoupled from hitsound/volume)."""
        c_emb = self.chord_emb(chord_token_id.to(dtype=torch.long))
        g = sustain_gate.to(device=c_emb.device, dtype=torch.float32)
        d = dur_beats.to(device=c_emb.device, dtype=torch.float32).clamp_min(0.0)
        s_feat = torch.cat([g, torch.log1p(d * g)], dim=-1)
        s_emb = self.sustain_proj(_match_linear_dtype(s_feat, self.sustain_proj))
        return torch.cat([c_emb.to(dtype=s_emb.dtype), s_emb], dim=-1)

    def build_special_emit_embedding(self, token_id: int, bsz: int, device: torch.device) -> Tensor:
        """Build ``(B, 144)`` ``<BOS>`` (15) or ``<SKIP>`` (16) emission embedding."""
        cid = torch.full((bsz,), int(token_id), dtype=torch.long, device=device)
        zeros = torch.zeros((bsz, N_LANES), dtype=torch.float32, device=device)
        return self.build_emit_embedding(cid, zeros, zeros)

    def fold_readout(self, h_pre: Tensor, emit_emb: Tensor) -> Tensor:
        """Non-mutating Readout Fold: ``h_i = RMSNorm(h_pre + W_emit(emit_emb_i))``."""
        em = self.w_emit(_match_linear_dtype(emit_emb, self.w_emit))
        return self.readout_norm(h_pre + em.to(dtype=h_pre.dtype))

    # -----------------------------------------------------------------------
    # Phase A: Pointer Scoring & Bijective Sub-Interval Interpolation
    # -----------------------------------------------------------------------

    def predict_sub_interval_time(
        self,
        h_prev: Tensor,
        e_k: Tensor,
        e_k_next: Tensor,
        *,
        t_k: Tensor,
        t_k_next: Tensor,
        t_cur: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Bijective ``MLP_alpha`` interpolation in ``float64`` returning ``(t_hat_ms, t_lo_ms, alpha)``."""
        t_k_64 = t_k.to(dtype=torch.float64)
        t_kn_64 = t_k_next.to(dtype=torch.float64)
        t_cur_64 = t_cur.to(dtype=torch.float64)

        t_lo = torch.maximum(t_k_64, t_cur_64 + self.eps_min_ms)
        span = (t_kn_64 - t_lo).clamp_min(0.0)
        dw_f32 = span.to(dtype=torch.float32).clamp_min(1e-3)
        log_dw = torch.log1p(dw_f32).to(dtype=h_prev.dtype).unsqueeze(-1)

        mlp_in = torch.cat(
            [h_prev, e_k.to(dtype=h_prev.dtype), e_k_next.to(dtype=h_prev.dtype), log_dw],
            dim=-1,
        )
        first_lin = self.mlp_alpha[0]
        assert isinstance(first_lin, nn.Linear)
        raw_alpha = self.mlp_alpha(_match_linear_dtype(mlp_in, first_lin)).squeeze(-1)
        alpha = torch.sigmoid(raw_alpha.float())
        t_hat = t_lo + alpha.to(dtype=torch.float64) * span
        return t_hat, t_lo, alpha

    def score_pointer_step(
        self,
        q_step: Tensor,
        enc_k: Tensor,
        times_ms: Tensor,
        beats: Tensor,
        t_cur: Tensor,
        b_cur: Tensor,
        lengths: Tensor | None = None,
    ) -> Tensor:
        """Score full ``(B, L + 1)`` pointer logits for a single step (cols ``0..L-2``, ``SKIP``, ``EOS``)."""
        if q_step.ndim != 2 or q_step.shape[-1] != self.d_ptr:
            raise ValueError(f"Expected q_step shape (B, {self.d_ptr}), got {tuple(q_step.shape)}")
        bsz = q_step.shape[0]
        seq_l = times_ms.shape[1]
        n_int = max(0, seq_l - 1)
        if enc_k.shape != (bsz, n_int, self.d_ptr):
            raise ValueError(
                f"Expected enc_k shape {(bsz, n_int, self.d_ptr)}, got {tuple(enc_k.shape)}"
            )

        out_dtype = q_step.dtype
        device = q_step.device
        mask_val = dtype_mask_value(out_dtype)

        k_skip = self.ptr_k_skip.to(device=device, dtype=out_dtype)
        k_eos = self.ptr_k_eos.to(device=device, dtype=out_dtype)
        s_skip = (q_step * k_skip).sum(dim=-1, keepdim=True) * self._ptr_scale
        s_eos = (q_step * k_eos).sum(dim=-1, keepdim=True) * self._ptr_scale

        if n_int == 0:
            # No intervals exist -> W_i is empty -> mask <SKIP_BREAK>, leave ONLY <EOS> legal
            s_skip_masked = torch.full_like(s_skip, mask_val)
            return torch.cat([s_skip_masked, s_eos], dim=-1)

        enc_k_d = enc_k.to(dtype=out_dtype)
        dot = torch.bmm(enc_k_d, q_step.unsqueeze(-1)).squeeze(-1) * self._ptr_scale  # (B, L - 1)

        t_64 = times_ms.to(device=device, dtype=torch.float64)
        t_left = t_64[:, :-1]
        t_right = t_64[:, 1:]
        t_c64 = t_cur.to(device=device, dtype=torch.float64).unsqueeze(-1)

        b_64 = beats.to(device=device, dtype=torch.float64)[:, :-1]
        b_c64 = b_cur.to(device=device, dtype=torch.float64).unsqueeze(-1)

        dt_ms = (t_left - t_c64).clamp_min(0.0).to(dtype=torch.float32)
        db = (b_64 - b_c64).clamp_min(0.0).to(dtype=torch.float32)

        bias_t = _interp_1d_table(self.bias_t_table, torch.log1p(dt_ms), PTR_BIAS_T_MAX).to(dtype=out_dtype)
        bias_b = _interp_1d_table(self.bias_b_table, db, PTR_BIAS_B_MAX).to(dtype=out_dtype)
        scores = dot + bias_t + bias_b

        k_idx = torch.arange(n_int, device=device, dtype=torch.long).unsqueeze(0)
        if lengths is not None:
            len_col = lengths.to(device=device, dtype=torch.long).unsqueeze(-1)
            valid_k = (k_idx < (len_col - 1)) & (t_right > t_left)
        else:
            valid_k = t_right > t_left

        in_window = valid_k & (t_right > (t_c64 + self.eps_min_ms)) & (t_left <= (t_c64 + self.w_look_ms))
        scores = scores.masked_fill(~in_window, mask_val)

        has_any = in_window.any(dim=-1, keepdim=True)
        s_skip = torch.where(has_any, s_skip, torch.full_like(s_skip, mask_val))
        return torch.cat([scores, s_skip, s_eos], dim=-1)

    def score_pointer_local_window(
        self,
        q_step: Tensor,
        enc_k_slice: Tensor,
        t_left_slice: Tensor,
        t_right_slice: Tensor,
        b_left_slice: Tensor,
        t_cur_val: float,
        b_cur_val: float,
    ) -> Tensor:
        """Fast O(|W_i|) local-window pointer scorer for autoregressive ``generate()``.

        Returns ``(B, S_win + 2)`` logits for intervals ``[k_lo, k_hi)`` plus ``<SKIP_BREAK>`` & ``<EOS>``.
        Mathematically identical over ``W_i ∪ {SKIP, EOS}`` to ``score_pointer_step()``.
        """
        out_dtype = q_step.dtype
        device = q_step.device
        mask_val = dtype_mask_value(out_dtype)

        k_skip = self.ptr_k_skip.to(device=device, dtype=out_dtype)
        k_eos = self.ptr_k_eos.to(device=device, dtype=out_dtype)
        s_skip = (q_step * k_skip).sum(dim=-1, keepdim=True) * self._ptr_scale
        s_eos = (q_step * k_eos).sum(dim=-1, keepdim=True) * self._ptr_scale

        s_win = enc_k_slice.shape[1]
        if s_win == 0:
            return torch.cat([torch.full_like(s_skip, mask_val), s_eos], dim=-1)

        dot = torch.bmm(enc_k_slice.to(dtype=out_dtype), q_step.unsqueeze(-1)).squeeze(-1) * self._ptr_scale
        dt_ms = (t_left_slice - float(t_cur_val)).clamp_min(0.0).to(dtype=torch.float32)
        db = (b_left_slice - float(b_cur_val)).clamp_min(0.0).to(dtype=torch.float32)
        bias_t = _interp_1d_table(self.bias_t_table, torch.log1p(dt_ms), PTR_BIAS_T_MAX).to(dtype=out_dtype)
        bias_b = _interp_1d_table(self.bias_b_table, db, PTR_BIAS_B_MAX).to(dtype=out_dtype)
        scores = dot + bias_t + bias_b

        in_window = (
            (t_right_slice > t_left_slice)
            & (t_right_slice > (float(t_cur_val) + self.eps_min_ms))
            & (t_left_slice <= (float(t_cur_val) + self.w_look_ms))
        )
        scores = scores.masked_fill(~in_window, mask_val)
        has_any = in_window.any(dim=-1, keepdim=True)
        s_skip = torch.where(has_any, s_skip, torch.full_like(s_skip, mask_val))
        return torch.cat([scores, s_skip, s_eos], dim=-1)

    def _score_pointer_chunk(
        self,
        q_chunk: Tensor,
        enc_k_d: Tensor,
        t_64: Tensor,
        b_64: Tensor,
        len_col: Tensor,
        batch_idx: Tensor,
        k_skip: Tensor,
        k_eos: Tensor,
        t_cur_c: Tensor,
        b_cur_c: Tensor,
        st_c: Tensor,
        tk_c: Tensor,
        valid_c: Tensor,
        k_min_b: Tensor,
        offsets: Tensor,
        mask_val: float,
    ) -> Tensor:
        """Pure-tensor per-chunk pointer NLL kernel (dynamic-shape compilable with 0 graph breaks)."""
        out_dtype = q_chunk.dtype
        s_skip = (q_chunk * k_skip).sum(dim=-1, keepdim=True) * self._ptr_scale  # (B, Q, 1)
        s_eos = (q_chunk * k_eos).sum(dim=-1, keepdim=True) * self._ptr_scale  # (B, Q, 1)

        n_int = t_64.shape[1] - 1
        s_max = offsets.shape[0]

        k_unclamped = k_min_b.unsqueeze(1) + offsets.unsqueeze(0)  # (B, S_max)
        k_clamped = k_unclamped.clamp(0, n_int - 1)

        # Gather per-item Encoder keys & timestamps: (B, S_max, d_ptr) & (B, 1, S_max)
        k_span = enc_k_d[batch_idx, k_clamped]  # (B, S_max, d_ptr)
        t_left = t_64[batch_idx, k_clamped].unsqueeze(1)  # (B, 1, S_max)
        t_right = t_64[batch_idx, k_clamped + 1].unsqueeze(1)  # (B, 1, S_max)
        b_left = b_64[batch_idx, k_clamped].unsqueeze(1)  # (B, 1, S_max)

        dot = torch.bmm(q_chunk, k_span.transpose(1, 2)) * self._ptr_scale  # (B, Q, S_max)
        dt_ms = (t_left - t_cur_c).clamp_min(0.0).to(dtype=torch.float32)
        db = (b_left - b_cur_c).clamp_min(0.0).to(dtype=torch.float32)
        bias_t = _interp_1d_table(self.bias_t_table, torch.log1p(dt_ms), PTR_BIAS_T_MAX).to(dtype=out_dtype)
        bias_b = _interp_1d_table(self.bias_b_table, db, PTR_BIAS_B_MAX).to(dtype=out_dtype)
        scores = dot + bias_t + bias_b

        valid_k = (k_unclamped < (len_col.unsqueeze(1) - 1)).unsqueeze(1) & (t_right > t_left)
        in_window = (
            valid_k
            & (t_right > (t_cur_c + self.eps_min_ms))
            & (t_left <= (t_cur_c + self.w_look_ms))
        )
        scores = scores.masked_fill(~in_window, mask_val)

        has_any = in_window.any(dim=-1, keepdim=True)
        s_skip_m = torch.where(has_any, s_skip, torch.full_like(s_skip, mask_val))
        logits_c = torch.cat([scores, s_skip_m, s_eos], dim=-1)  # (B, Q, S_max + 2)

        note_local = (tk_c - k_min_b.unsqueeze(1)).clamp(0, s_max - 1)
        local_tgt = torch.where(
            st_c == STEP_NOTE,
            note_local,
            torch.where(st_c == STEP_SKIP, s_max, s_max + 1),
        ).to(dtype=torch.long)

        log_p = F.log_softmax(logits_c.float(), dim=-1)
        nll_c = -log_p.gather(-1, local_tgt.unsqueeze(-1)).squeeze(-1)
        return torch.where(valid_c, nll_c, torch.zeros_like(nll_c))

    def _compute_chunked_pointer_nll(
        self,
        h_prev: Tensor,
        enc_k: Tensor,
        times_ms: Tensor,
        beats: Tensor,
        enc_lengths: Tensor,
        t_before_ms: Tensor,
        b_before: Tensor,
        step_type: Tensor,
        target_k: Tensor,
        *,
        ptr_chunk_k_min: Tensor | None = None,
        ptr_chunk_s_max: Sequence[int] | None = None,
    ) -> Tensor:
        """Compute exact chunk-local ``pointer_nll (B, N)`` without materializing ``(B, N, L + 1)``."""
        bsz, n_steps, _ = h_prev.shape
        device = h_prev.device
        if n_steps == 0:
            return torch.empty((bsz, 0), dtype=torch.float32, device=device)

        is_valid = step_type != STEP_PAD
        if ptr_chunk_k_min is None or ptr_chunk_s_max is None:
            chunk_k_min_cpu, chunk_s_max_seq = precompute_pointer_chunk_spans(
                times_ms,
                enc_lengths,
                t_before_ms,
                is_valid,
                q_chunk_size=self.q_chunk_size,
                eps_min_ms=self.eps_min_ms,
                w_look_ms=self.w_look_ms,
            )
        else:
            chunk_k_min_cpu = ptr_chunk_k_min
            chunk_s_max_seq = ptr_chunk_s_max

        q_all = self.project_pointer_query(h_prev)  # (B, N, d_ptr)
        out_dtype = q_all.dtype
        mask_val = dtype_mask_value(out_dtype)

        seq_l = times_ms.shape[1]
        n_int = max(0, seq_l - 1)
        enc_k_d = enc_k.to(dtype=out_dtype)
        t_64 = times_ms.to(device=device, dtype=torch.float64)
        b_64 = beats.to(device=device, dtype=torch.float64)
        len_col = enc_lengths.to(device=device, dtype=torch.long)

        k_skip = self.ptr_k_skip.to(device=device, dtype=out_dtype)
        k_eos = self.ptr_k_eos.to(device=device, dtype=out_dtype)

        batch_idx = torch.arange(bsz, device=device, dtype=torch.long).unsqueeze(1)  # (B, 1)
        chunk_k_min_dev = chunk_k_min_cpu.to(
            device=device, dtype=torch.long, non_blocking=(device.type == "cuda")
        )
        max_s_chunk = max(1, max(int(s) for s in chunk_s_max_seq)) if chunk_s_max_seq else 1
        use_compiled_chunk = self.training and self._compiled_score_pointer_chunk_fn is not None
        offsets_full = (
            None
            if use_compiled_chunk
            else torch.arange(max_s_chunk, device=device, dtype=torch.long)
        )
        score_chunk_fn = (
            self._compiled_score_pointer_chunk_fn if use_compiled_chunk else self._score_pointer_chunk
        )

        q_sz = max(1, self.q_chunk_size)
        nll_chunks: list[Tensor] = []

        for c_idx, q0 in enumerate(range(0, n_steps, q_sz)):
            q1 = min(n_steps, q0 + q_sz)
            q_chunk = q_all[:, q0:q1, :]  # (B, Q, d_ptr)
            t_cur_c = t_before_ms[:, q0:q1].to(device=device, dtype=torch.float64).unsqueeze(-1)  # (B, Q, 1)
            b_cur_c = b_before[:, q0:q1].to(device=device, dtype=torch.float64).unsqueeze(-1)  # (B, Q, 1)
            st_c = step_type[:, q0:q1]  # (B, Q)
            tk_c = target_k[:, q0:q1]  # (B, Q)
            valid_c = is_valid[:, q0:q1]  # (B, Q)

            if n_int == 0:
                s_skip = (q_chunk * k_skip).sum(dim=-1, keepdim=True) * self._ptr_scale
                s_eos = (q_chunk * k_eos).sum(dim=-1, keepdim=True) * self._ptr_scale
                s_skip_m = torch.full_like(s_skip, mask_val)
                logits_c = torch.cat([s_skip_m, s_eos], dim=-1)  # (B, Q, 2)
                local_tgt = torch.where(st_c == STEP_SKIP, 0, 1).to(dtype=torch.long)
                log_p = F.log_softmax(logits_c.float(), dim=-1)
                nll_c = -log_p.gather(-1, local_tgt.unsqueeze(-1)).squeeze(-1)
                nll_c = torch.where(valid_c, nll_c, torch.zeros_like(nll_c))
            else:
                s_max = int(chunk_s_max_seq[c_idx])
                k_min_b = chunk_k_min_dev[c_idx]
                if use_compiled_chunk:
                    # Fresh 1D arange (no _base view!) + contiguous chunk tensors (storage_offset==0)
                    offsets = torch.arange(s_max, device=device, dtype=torch.long)
                    q_chunk = q_chunk.contiguous()
                    t_cur_c = t_cur_c.contiguous()
                    b_cur_c = b_cur_c.contiguous()
                    st_c = st_c.contiguous()
                    tk_c = tk_c.contiguous()
                    valid_c = valid_c.contiguous()
                    k_min_b = k_min_b.clone()
                else:
                    assert offsets_full is not None
                    offsets = offsets_full[:s_max]
                nll_c = score_chunk_fn(
                    q_chunk,
                    enc_k_d,
                    t_64,
                    b_64,
                    len_col,
                    batch_idx,
                    k_skip,
                    k_eos,
                    t_cur_c,
                    b_cur_c,
                    st_c,
                    tk_c,
                    valid_c,
                    k_min_b,
                    offsets,
                    mask_val,
                )
            nll_chunks.append(nll_c)

        return torch.cat(nll_chunks, dim=1)

    # -----------------------------------------------------------------------
    # Parallel Phase-B + Phase-A Forward (100% Parallel Associative Scan in SFT)
    # -----------------------------------------------------------------------

    def _run_phase_b_parallel(
        self,
        encoder_out: Tensor,
        batch: dict[str, Tensor],
    ) -> dict[str, Tensor]:
        device = encoder_out.device
        bsz, seq_l, _ = encoder_out.shape

        prefix_ids = batch["prefix_ids"].to(device=device, dtype=torch.long)
        prefix_mask = batch["prefix_mask"].to(device=device, dtype=torch.bool)
        step_type = batch["step_type"].to(device=device, dtype=torch.long)
        n_steps = step_type.shape[1]

        is_valid_step = step_type != STEP_PAD
        is_note_step = step_type == STEP_NOTE
        if "dec_lengths" in batch:
            dec_lengths = batch["dec_lengths"].to(device=device, dtype=torch.long)
        else:
            dec_lengths = is_valid_step.sum(dim=1, dtype=torch.long)

        t_before_ms = batch["t_before_ms"].to(device=device, dtype=torch.float64)
        t_after_ms = batch["t_after_ms"].to(device=device, dtype=torch.float64)
        b_before = batch["b_before"].to(device=device, dtype=torch.float64)
        b_after = batch["b_after"].to(device=device, dtype=torch.float64)

        chord_class = batch["chord_class"].to(device=device, dtype=torch.long)
        sustain_gate = batch["sustain_gate"].to(device=device, dtype=torch.bool)
        dur_beats = batch["dur_beats"].to(device=device, dtype=torch.float32)

        target_k = batch["target_k"].to(device=device, dtype=torch.long)
        if "k_anchor" in batch:
            k_anchor = batch["k_anchor"].to(device=device, dtype=torch.long)
        else:
            k_anchor = target_k
        k_anchor_safe = k_anchor.clamp(0, max(0, seq_l - 1))

        prefix_emb = self.embed_prefix(prefix_ids)
        h_init_a = self.init_hidden(prefix_ids, prefix_mask, prefix_emb=prefix_emb)

        # Build step-i emission embedding (strictly decoupled from hitsound/volume)
        active_lanes = chord_class_to_lane_mask(chord_class) & is_note_step.unsqueeze(-1)
        note_sustain_eff = sustain_gate & active_lanes
        chord_tok_cur = torch.where(
            is_note_step,
            chord_class.clamp(0, N_CHORD_CLASSES - 1),
            torch.full_like(chord_class, CHORD_SKIP_ID),
        )
        emit_emb_cur = self.build_emit_embedding(
            chord_tok_cur,
            note_sustain_eff,
            torch.where(note_sustain_eff, dur_beats, torch.zeros_like(dur_beats)),
        )

        # Right-shift emit_emb by 1 step, prepending <BOS> at step 0
        bos_emb = self.build_special_emit_embedding(CHORD_BOS_ID, bsz, device).unsqueeze(1)
        if n_steps == 0:
            emit_emb_prev = emit_emb_cur
        elif n_steps == 1:
            emit_emb_prev = bos_emb
        else:
            emit_emb_prev = torch.cat([bos_emb, emit_emb_cur[:, :-1, :]], dim=1)

        # v4.4 SFT train-only emit_emb_prev dropout (strictly disabled in eval() / inference!)
        if (
            self.training
            and self.emit_drop_prob > 0.0
            and self.chord_drop_emb is not None
            and n_steps > 1
        ):
            drop_mask = torch.rand((bsz, n_steps), device=device, dtype=torch.float32) < self.emit_drop_prob
            drop_mask[:, 0] = False
            drop_vec = self.chord_drop_emb.to(dtype=emit_emb_prev.dtype).view(1, 1, EMIT_EMB_DIM)
            emit_emb_prev = torch.where(drop_mask.unsqueeze(-1), drop_vec, emit_emb_prev)

        # 1-step right-shifted causal lane hold state & remaining_ln_hold_b (zero step-i leakage!)
        ln_end_beats = batch.get("ln_end_beats")
        lane_hold_end_b_prev = compute_causal_lane_hold_end_b(
            b_after,
            is_note_step,
            active_lanes,
            note_sustain_eff,
            dur_beats,
            step_ln_end_beats=ln_end_beats,
        )
        remaining_ln_hold_b = compute_remaining_ln_hold_b(lane_hold_end_b_prev, b_after)

        # Gather or linearly interpolate E_anchor_i (v4.4 continuous sub-frame anchor lerp, Spec §6.1)
        if self.use_subframe_anchor_lerp and "times_ms" in batch and seq_l > 0:
            e_anchor = interpolate_encoder_anchor(
                encoder_out,
                batch["times_ms"].to(device=device, dtype=torch.float64),
                k_anchor_safe,
                t_after_ms,
                lengths=batch.get("enc_lengths"),
            )
        else:
            batch_idx = torch.arange(bsz, device=device, dtype=torch.long).unsqueeze(1)
            e_anchor = encoder_out[batch_idx, k_anchor_safe]

        dec_in = torch.cat(
            [
                e_anchor,
                emit_emb_prev.to(dtype=e_anchor.dtype),
                remaining_ln_hold_b.to(dtype=e_anchor.dtype),
            ],
            dim=-1,
        )
        x = self.in_proj(_match_linear_dtype(dec_in, self.in_proj))
        if self.section_style_emb is not None and "step_section_ids" in batch:
            sec_ids = batch["step_section_ids"].to(device=device, dtype=torch.long)
            x = x + self.embed_section_style(sec_ids).to(dtype=x.dtype)

        dt_sec = ((t_after_ms - t_before_ms) / 1000.0).clamp_min(0.0).to(dtype=torch.float32)
        dt_beat = (b_after - b_before).clamp_min(0.0).to(dtype=torch.float32)

        step_bars = batch["step_bars"].to(device=device, dtype=torch.long)
        ssm_novelty = batch["ssm_novelty"].to(device=device, dtype=torch.float32)
        ssm_n_bars = batch["ssm_n_bars"].to(device=device, dtype=torch.long)
        ssm_disabled = batch.get("ssm_disabled")
        if ssm_disabled is not None:
            ssm_disabled = ssm_disabled.to(device=device, dtype=torch.bool)
        bar_boundary_pre = batch.get("bar_boundary")
        v_nov_crossed_pre = batch.get("v_nov_crossed")

        for layer_idx, blk in enumerate(self.layers):
            extra_rate = (
                blk.compute_r_nov(
                    step_bars,
                    ssm_novelty,
                    ssm_n_bars,
                    ssm_disabled=ssm_disabled,
                    bar_boundary=bar_boundary_pre,
                    v_nov_crossed=v_nov_crossed_pre,
                )
                if (layer_idx == self.n_layers - 1 and blk.d_z > 0)
                else None
            )
            x = blk(
                x,
                dt_sec,
                dt_beat,
                prefix_emb,
                prefix_mask,
                dec_lengths=dec_lengths,
                extra_rate=extra_rate,
            )

        # Fold K=1 sub-chunked bar-grouped SSM recall into h_pre BEFORE heads & readout fold!
        step_beat_in_bar = batch["step_beat_in_bar"].to(device=device, dtype=torch.float32)
        if "step_meter" in batch:
            step_meter = batch["step_meter"].to(device=device, dtype=torch.float32)
        else:
            step_meter = torch.full((bsz, n_steps), 4.0, dtype=torch.float32, device=device)
        ssm_matched_prior_bar = batch["ssm_matched_prior_bar"].to(device=device, dtype=torch.long)
        ssm_matched_prior_sim = batch["ssm_matched_prior_sim"].to(device=device, dtype=torch.float32)

        emit_emb_cur_mirror: Tensor | None = None
        ssm_beat_sim: Tensor | None = None
        if self.ssm_recall.is_v44:
            mir_tok_cur = mirror_chord_class(chord_tok_cur)
            assert isinstance(mir_tok_cur, Tensor)
            note_sustain_mir = torch.flip(note_sustain_eff, dims=[-1])
            dur_mir = torch.flip(
                torch.where(note_sustain_eff, dur_beats, torch.zeros_like(dur_beats)), dims=[-1]
            )
            emit_emb_cur_mirror = self.build_emit_embedding(mir_tok_cur, note_sustain_mir, dur_mir)
            raw_bsim = batch.get("ssm_matched_prior_beat_sim")
            if raw_bsim is None:
                raw_bsim = batch.get("matched_prior_beat_sim")
            if raw_bsim is not None:
                ssm_beat_sim = raw_bsim.to(device=device, dtype=torch.float32)

        h_pre = self.ssm_recall(
            x,
            emit_emb_cur,
            is_note_step,
            step_bars,
            step_beat_in_bar,
            step_meter,
            ssm_matched_prior_bar,
            ssm_matched_prior_sim,
            ssm_n_bars,
            ssm_disabled=ssm_disabled,
            ssm_q_idx=batch.get("ssm_q_idx"),
            ssm_k_idx=batch.get("ssm_k_idx"),
            ssm_q_mask=batch.get("ssm_q_mask"),
            ssm_k_mask=batch.get("ssm_k_mask"),
            ssm_group_sim=batch.get("ssm_group_sim"),
            ssm_chunk_group_id=batch.get("ssm_chunk_group_id"),
            e_anchor=e_anchor if self.ssm_recall.is_v44 else None,
            emit_emb_mirror=emit_emb_cur_mirror,
            ssm_matched_prior_beat_sim=ssm_beat_sim,
        )

        h_post = self.fold_readout(h_pre, emit_emb_cur)
        if n_steps == 0:
            h_prev = h_post
        elif n_steps == 1:
            h_prev = h_init_a.unsqueeze(1)
        else:
            h_prev = torch.cat([h_init_a.unsqueeze(1), h_post[:, :-1, :]], dim=1)

        return {
            "h_pre": h_pre,
            "h_prev": h_prev,
            "e_anchor": e_anchor,
            "is_valid_step": is_valid_step,
            "is_note_step": is_note_step,
            "lane_hold_end_b_prev": lane_hold_end_b_prev,
            "remaining_ln_hold_b": remaining_ln_hold_b,
            "b_after": b_after,
            "chord_class": chord_class,
        }

    def compute_phase_a_queries(self, encoder_out: Tensor, batch: dict[str, Tensor]) -> Tensor:
        """Return strictly causal Phase-A readout sequence ``h_{i-1}`` of shape ``(B, N, d_model)``."""
        return self._run_phase_b_parallel(encoder_out, batch)["h_prev"]

    def compute_step_heads(
        self,
        h_pre: Tensor,
        e_anchor: Tensor,
        chord_class: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Evaluate raw unmasked chord/sustain/dur/hitsound/volume heads from ``h_pre``."""
        logits_chord_raw = self.chord_head(self.head_norm(h_pre))
        c_emb = self.chord_emb(chord_class.to(dtype=torch.long).clamp(0, N_CHORD_CLASSES - 1))
        cond = torch.cat([h_pre, e_anchor.to(dtype=h_pre.dtype), c_emb.to(dtype=h_pre.dtype)], dim=-1)

        s_first = self.sustain_head[0]
        assert isinstance(s_first, nn.Linear)
        s_out = self.sustain_head(_match_linear_dtype(cond, s_first))
        logits_sustain_gate = s_out[..., :N_LANES]
        dur_beats_pred = torch.clamp(
            LN_DUR_MIN_BEATS + F.softplus(s_out[..., N_LANES:].float()),
            min=LN_DUR_MIN_BEATS,
            max=LN_DUR_MAX_BEATS,
        )

        h_first = self.hitsound_head[0]
        assert isinstance(h_first, nn.Linear)
        hs_out = self.hitsound_head(_match_linear_dtype(cond, h_first))
        logits_hitsound = hs_out[..., :8]
        logits_volume = hs_out[..., 8:]
        return logits_chord_raw, logits_sustain_gate, dur_beats_pred, logits_hitsound, logits_volume

    def _forward_pre_pointer(
        self,
        encoder_out: Tensor,
        batch: dict[str, Tensor],
    ) -> dict[str, Tensor]:
        """Pure-tensor Phase-B + heads + legality + key-proj + MLP_alpha core (0 graph breaks)."""
        device = encoder_out.device
        bsz, seq_l, _ = encoder_out.shape

        pb = self._run_phase_b_parallel(encoder_out, batch)
        h_pre = pb["h_pre"]
        h_prev = pb["h_prev"]
        e_anchor = pb["e_anchor"]
        is_valid_step = pb["is_valid_step"]
        is_note_step = pb["is_note_step"]
        lane_hold_end_b_prev = pb["lane_hold_end_b_prev"]
        remaining_ln_hold_b = pb["remaining_ln_hold_b"]
        b_after = pb["b_after"]
        chord_class = pb["chord_class"]

        # Phase-B output heads (SFT legality mask uses release_buf_b=0.0!)
        logits_chord_raw, logits_sustain_gate, dur_beats_pred, logits_hitsound, logits_volume = (
            self.compute_step_heads(h_pre, e_anchor, chord_class)
        )
        legal_chord_mask, _ = compute_chord_legality_mask(
            lane_hold_end_b_prev, b_after, release_buf_b=0.0
        )
        logits_chord = apply_legality_mask(logits_chord_raw, legal_chord_mask)

        times_ms = batch["times_ms"].to(device=device, dtype=torch.float64)
        t_before_ms = batch["t_before_ms"].to(device=device, dtype=torch.float64)
        target_k = batch["target_k"].to(device=device, dtype=torch.long)

        enc_k = self.project_encoder_keys(encoder_out)

        # Bijective MLP_alpha across all steps (masked to is_note_step in L_time!)
        max_k0 = max(0, seq_l - 2)
        k0 = target_k.clamp(0, max_k0)
        k1 = (k0 + 1).clamp(0, max(0, seq_l - 1))
        batch_idx = torch.arange(bsz, device=device, dtype=torch.long).unsqueeze(1)
        t_hat_ms, t_lo_ms, alpha_pred = self.predict_sub_interval_time(
            h_prev,
            encoder_out[batch_idx, k0],
            encoder_out[batch_idx, k1],
            t_k=times_ms[batch_idx, k0],
            t_k_next=times_ms[batch_idx, k1],
            t_cur=t_before_ms,
        )

        out_core: dict[str, Tensor] = {
            "h_prev": h_prev,
            "enc_k": enc_k,
            "alpha_pred": alpha_pred,
            "t_hat_ms": t_hat_ms,
            "t_lo_ms": t_lo_ms,
            "logits_chord": logits_chord,
            "logits_sustain_gate": logits_sustain_gate,
            "dur_beats_pred": dur_beats_pred,
            "logits_hitsound": logits_hitsound,
            "logits_volume": logits_volume,
            "is_valid_step": is_valid_step,
            "is_note_step": is_note_step,
            "remaining_ln_hold_b": remaining_ln_hold_b,
            "lane_hold_end_b_prev": lane_hold_end_b_prev,
            "legal_chord_mask": legal_chord_mask,
        }
        if self.aux_future_size_head is not None:
            h_normed = self.head_norm(h_pre)
            aux_logits = self.aux_future_size_head(
                _match_linear_dtype(h_normed, self.aux_future_size_head)
            ).view(bsz, h_pre.shape[1], 2, 4)
            out_core["aux_future_size_logits"] = aux_logits
        return out_core

    def forward(self, encoder_out: Tensor, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        """Run full parallel SFT forward pass returning chunked ``pointer_nll`` + all head outputs."""
        device = encoder_out.device
        bsz, seq_l, _ = encoder_out.shape

        pre_fn = (
            self._compiled_pre_pointer_fn
            if (self.training and self._compiled_pre_pointer_fn is not None)
            else self._forward_pre_pointer
        )
        core = pre_fn(encoder_out, batch)

        # Phase A: Chunked 1D-additive-bias pointer NLL (dynamic chunk loop outside Dynamo!)
        times_ms = batch["times_ms"].to(device=device, dtype=torch.float64)
        beats = batch["beats"].to(device=device)
        enc_lengths = (
            batch["enc_lengths"].to(device=device, dtype=torch.long)
            if "enc_lengths" in batch
            else torch.full((bsz,), seq_l, dtype=torch.long, device=device)
        )
        t_before_ms = batch["t_before_ms"].to(device=device, dtype=torch.float64)
        b_before = batch["b_before"].to(device=device, dtype=torch.float64)
        step_type = batch["step_type"].to(device=device, dtype=torch.long)
        target_k = batch["target_k"].to(device=device, dtype=torch.long)

        pointer_nll = self._compute_chunked_pointer_nll(
            core["h_prev"],
            core["enc_k"],
            times_ms,
            beats,
            enc_lengths,
            t_before_ms,
            b_before,
            step_type,
            target_k,
            ptr_chunk_k_min=batch.get("ptr_chunk_k_min"),
            ptr_chunk_s_max=batch.get("ptr_chunk_s_max"),  # type: ignore[arg-type]
        )

        out: dict[str, Tensor] = {
            "pointer_nll": pointer_nll,
            "alpha_pred": core["alpha_pred"],
            "t_hat_ms": core["t_hat_ms"],
            "t_lo_ms": core["t_lo_ms"],
            "logits_chord": core["logits_chord"],
            "logits_sustain_gate": core["logits_sustain_gate"],
            "dur_beats_pred": core["dur_beats_pred"],
            "logits_hitsound": core["logits_hitsound"],
            "logits_volume": core["logits_volume"],
            "is_valid_step": core["is_valid_step"],
            "is_note_step": core["is_note_step"],
            "remaining_ln_hold_b": core["remaining_ln_hold_b"],
            "lane_hold_end_b_prev": core["lane_hold_end_b_prev"],
            "legal_chord_mask": core["legal_chord_mask"],
        }
        if "aux_future_size_logits" in core:
            out["aux_future_size_logits"] = core["aux_future_size_logits"]
        return out


def __getattr__(name: str) -> Any:  # pragma: no cover
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CHORD_BOS_ID",
    "CHORD_EMB_DIM",
    "CHORD_SKIP_ID",
    "CHORD_VOCAB_SIZE",
    "DECODER_TIMESCALE_TIERS",
    "EMIT_EMB_DIM",
    "EPS_MIN_MS",
    "INFERENCE_RELEASE_BUF_BEATS",
    "LN_DUR_MAX_BEATS",
    "LN_DUR_MIN_BEATS",
    "N_CHORD_CLASSES",
    "N_LANES",
    "PTR_BIAS_BINS",
    "PTR_BIAS_B_MAX",
    "PTR_BIAS_T_MAX",
    "SAME_LANE_REFRACTORY_MS",
    "SEC_AUTO_ID",
    "SEC_MAJOR_TO_ID",
    "SEC_REST_ID",
    "SEC_SUBTYPE_TO_ID",
    "SEC_TECH_ID",
    "SECTION_STYLE_VOCAB_SIZE",
    "DEFAULT_EMIT_DROP_PROB_V44",
    "SSM_BEAT_GATE_HIGH",
    "SSM_BEAT_GATE_LOW",
    "SSM_DROPOUT_P",
    "SSM_DROPOUT_P_V44",
    "SSM_KV_DIM_V44",
    "SSM_KV_ENC_DIM",
    "SSM_MAX_NOTES_PER_CHUNK",
    "STEP_EOS",
    "STEP_NOTE",
    "STEP_PAD",
    "STEP_SKIP",
    "SUSTAIN_PROJ_DIM",
    "VOLUME_BUCKET_VALUES",
    "Z_LAYER_TAU_BEAT_RANGE",
    "BarGroupedSSMRecall",
    "LiquidDecoder",
    "LiquidDecoderBlock",
    "MultiHeadCrossAttention",
    "build_decoder_step_targets",
    "chord_class_to_lane_mask",
    "compute_causal_lane_hold_end_b",
    "compute_causal_lane_last_tap_ms",
    "compute_chord_legality_mask",
    "compute_crossed_bar_novelty",
    "compute_remaining_ln_hold_b",
    "decode_hitsound_class",
    "decode_volume_bucket",
    "encode_hitsound_class",
    "encode_section_style_triplet",
    "encode_volume_bucket",
    "enforce_deco_ln_inference_constraints",
    "interpolate_encoder_anchor",
    "lanes_to_chord_class",
    "mirror_chord_class",
    "precompute_pointer_chunk_spans",
    "precompute_ssm_recall_plan",
    "resolve_step_section_ids",
    "sanitize_deco_ln_targets",
]
