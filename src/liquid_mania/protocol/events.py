"""Conversions between ManiaBeatmap, sparse EventSequence, DenseTargets, and Protocol v1.1 ConditionVector."""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np
import torch

from ..config import ProtocolConfig
from .schema import (
    COND_DIM_V11,
    COND_DIM_V3,
    COND_GROUPS,
    COND_GROUPS_V3,
    CORE_PATTERN_NAMES,
    METRICAL_BREAK_CLASS,
    METRICAL_EOS_CLASS,
    METRICAL_SLOT_TICKS,
    METRICAL_TICKS_PER_BEAT,
    MODE_TAG_NAMES,
    MODE_TAG_V3_NAMES,
    SKILL_10D_NAMES,
    STATE_EMPTY,
    STATE_LN_HEAD,
    STATE_LN_TAIL,
    STATE_TAP,
    STEM_FOCUS_NAMES,
    SUBTYPE_20D_NAMES,
    SUBTYPE_PATTERN_NAMES,
    SV_MODE_NAMES,
    ConditionVector,
    DenseTargets,
    EventSequence,
    ManiaBeatmap,
    ManiaNote,
    TimingPoint,
    physiological_feat_dim,
)


def compute_dominant_bpm(timing_points: list[TimingPoint], duration_ms: float | None = None) -> float:
    """Return duration-weighted dominant BPM across uninherited redlines."""
    redlines = sorted(
        (tp for tp in timing_points if tp.uninherited and tp.beat_length > 0),
        key=lambda tp: tp.time_ms,
    )
    if not redlines:
        return 120.0
    if len(redlines) == 1:
        return float(60000.0 / redlines[0].beat_length)

    end_ms = float(duration_ms) if (duration_ms is not None and duration_ms > 0) else (redlines[-1].time_ms + 30_000.0)
    end_ms = max(end_ms, redlines[-1].time_ms + 1.0)
    bpm_weights: dict[float, float] = {}
    for i, tp in enumerate(redlines):
        seg_start = max(0.0, float(tp.time_ms))
        seg_end = float(redlines[i + 1].time_ms) if i + 1 < len(redlines) else end_ms
        dur = max(0.0, seg_end - seg_start)
        if dur <= 0.0:
            continue
        bpm = round(60000.0 / float(tp.beat_length), 2)
        bpm_weights[bpm] = bpm_weights.get(bpm, 0.0) + dur
    if not bpm_weights:
        return float(60000.0 / redlines[0].beat_length)
    return float(max(bpm_weights.items(), key=lambda kv: kv[1])[0])


def detect_multi_bpm(
    timing_points: list[TimingPoint],
    duration_ms: float | None = None,
    rel_threshold: float = 0.015,
    min_segment_ms: float = 1500.0,
) -> bool:
    """Return True when the song has genuine multi-BPM sections differing by >1.5%."""
    redlines = sorted(
        (tp for tp in timing_points if tp.uninherited and tp.beat_length > 0),
        key=lambda tp: tp.time_ms,
    )
    if len(redlines) < 2:
        return False
    end_ms = float(duration_ms) if (duration_ms is not None and duration_ms > 0) else (redlines[-1].time_ms + 10_000.0)
    sig_bpms: list[float] = []
    for i, tp in enumerate(redlines):
        seg_start = max(0.0, float(tp.time_ms))
        seg_end = float(redlines[i + 1].time_ms) if i + 1 < len(redlines) else end_ms
        if (seg_end - seg_start) >= min_segment_ms:
            sig_bpms.append(60000.0 / float(tp.beat_length))
    if len(sig_bpms) < 2:
        return False
    b_min = min(sig_bpms)
    b_max = max(sig_bpms)
    return (b_max - b_min) / max(b_min, 1e-6) > rel_threshold


def _compute_bpm_at_times(timing_points: list[TimingPoint], timestamps_ms: np.ndarray) -> np.ndarray:
    """Return local BPM at each timestamp using uninherited redlines."""
    redlines = [tp for tp in timing_points if tp.uninherited and tp.beat_length > 0]
    if not redlines:
        return np.full(len(timestamps_ms), 120.0, dtype=np.float32)

    red_times = np.array([tp.time_ms for tp in redlines], dtype=np.float64)
    red_bpms = np.array([60000.0 / tp.beat_length for tp in redlines], dtype=np.float32)
    idx = np.searchsorted(red_times, timestamps_ms.astype(np.float64), side="right") - 1
    idx = np.clip(idx, 0, len(red_bpms) - 1)
    return red_bpms[idx]


def _compute_sv_curve(timing_points: list[TimingPoint], num_frames: int, fps: float) -> torch.Tensor:
    """Compute effective visual scroll velocity log-ratio curve at 100Hz (BUG-B fix).

    In osu!mania, visual scroll speed is proportional to `BPM(t) * sv_mult(t)`.
    A multi-BPM song with BPM-compensating greenlines (`sv_mult = BPM_base / BPM(t)`)
    maintains constant visual scroll speed and therefore produces `sv_log == 0.0`
    everywhere rather than false SV spikes.
    """
    if num_frames <= 0:
        return torch.zeros(0, dtype=torch.float32)

    sorted_tps = sorted(timing_points, key=lambda tp: (tp.time_ms, 0 if tp.uninherited else 1))
    redlines = [tp for tp in sorted_tps if tp.uninherited and tp.beat_length > 0]
    init_bpm = float(60000.0 / redlines[0].beat_length) if redlines else 120.0

    bpm_curve = np.full(num_frames, init_bpm, dtype=np.float64)
    sv_mult_curve = np.ones(num_frames, dtype=np.float64)
    for tp in sorted_tps:
        frame = int(np.clip(round(tp.time_ms * fps / 1000.0), 0, num_frames - 1))
        if tp.uninherited and tp.beat_length > 0:
            bpm_curve[frame:] = 60000.0 / float(tp.beat_length)
            sv_mult_curve[frame:] = 1.0
        elif not tp.uninherited and tp.beat_length < 0:
            sv_mult = max(0.1, min(10.0, -100.0 / float(tp.beat_length)))
            sv_mult_curve[frame:] = sv_mult

    eff_speed = np.maximum(1e-3, bpm_curve * sv_mult_curve)
    # Normalize against median effective visual scroll speed so constant-scroll
    # multi-BPM compensation maps cleanly to 0.0 everywhere.
    baseline = float(np.median(eff_speed))
    sv_log = np.log(np.clip(eff_speed / max(baseline, 1e-3), 0.1, 10.0)).astype(np.float32)
    # Suppress tiny floating-point rounding residuals (<0.5% speed diff from integer ms rounding)
    sv_log[np.abs(sv_log) < 0.005] = 0.0
    return torch.from_numpy(sv_log)


def _splat_gaussian_peaks(frame_positions: list[int], num_frames: int, sigma_frames: float) -> np.ndarray:
    """Render soft Gaussian peaks at discrete frame positions."""
    arr = np.zeros(num_frames, dtype=np.float32)
    if num_frames <= 0 or not frame_positions:
        return arr
    radius = int(math.ceil(3.0 * sigma_frames))
    offsets = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (offsets / sigma_frames) ** 2).astype(np.float32)
    for f_c in frame_positions:
        lo = max(0, f_c - radius)
        hi = min(num_frames, f_c + radius + 1)
        k_lo = lo - (f_c - radius)
        k_hi = k_lo + (hi - lo)
        if hi > lo:
            arr[lo:hi] = np.maximum(arr[lo:hi], kernel[k_lo:k_hi])
    return arr


def _compute_beat_targets(
    timing_points: list[TimingPoint],
    num_frames: int,
    fps: float,
    sigma_frames: float = 2.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute 100Hz soft Gaussian beat and downbeat (bar-start) targets from uninherited redlines."""
    if num_frames <= 0:
        z = torch.zeros(0, dtype=torch.float32)
        return z, z.clone()

    redlines = sorted(
        (tp for tp in timing_points if tp.uninherited and tp.beat_length > 0),
        key=lambda tp: tp.time_ms,
    )
    if not redlines:
        redlines = [TimingPoint(time_ms=0.0, beat_length=500.0, meter=4, uninherited=True)]

    max_ms = num_frames * 1000.0 / fps
    beat_frames: list[int] = []
    downbeat_frames: list[int] = []

    for idx, tp in enumerate(redlines):
        beat_len = max(10.0, float(tp.beat_length))
        meter = max(1, int(tp.meter))
        seg_start = float(tp.time_ms)
        seg_end = min(max_ms + beat_len * 0.5, float(redlines[idx + 1].time_ms) - 1e-3) if idx + 1 < len(redlines) else max_ms
        if seg_end < 0.0:
            continue

        start_k = max(0, math.ceil((0.0 - seg_start) / beat_len)) if seg_start < 0.0 else 0
        k_max = start_k + 50_000
        k = start_k
        while k < k_max:
            t_ms = seg_start + k * beat_len
            if t_ms > seg_end:
                break
            if 0.0 <= t_ms <= max_ms:
                f_idx = int(round(t_ms * fps / 1000.0))
                if 0 <= f_idx < num_frames:
                    beat_frames.append(f_idx)
                    if k % meter == 0:
                        downbeat_frames.append(f_idx)
            k += 1

    beat_np = _splat_gaussian_peaks(beat_frames, num_frames, sigma_frames)
    downbeat_np = _splat_gaussian_peaks(downbeat_frames, num_frames, sigma_frames)
    return torch.from_numpy(beat_np), torch.from_numpy(downbeat_np)


def _interpolate_local_diff(
    mma_metrics: Mapping[str, Any] | None,
    density_np: np.ndarray,
    star_rating: float,
    num_frames: int,
    fps: float,
) -> torch.Tensor:
    """Interpolate MMA 1Hz difficulty curve to 100Hz normalized Dan units (diff / 20.0)."""
    if num_frames <= 0:
        return torch.zeros(0, dtype=torch.float32)

    raw_curve = mma_metrics.get("diff_curve_1hz") if (mma_metrics and mma_metrics.get("ok", True)) else None
    if isinstance(raw_curve, (list, tuple)) and len(raw_curve) > 0:
        curve_np = np.asarray([max(0.0, float(v)) for v in raw_curve], dtype=np.float32)
        t_sec = np.arange(num_frames, dtype=np.float32) / float(fps)
        x_sec = np.arange(len(curve_np), dtype=np.float32)
        interp = np.interp(t_sec, x_sec, curve_np).astype(np.float32)
        return torch.from_numpy(np.clip(interp / 20.0, 0.0, 1.5))

    # Fallback when MMA curve is absent: 1s moving-averaged density scaled toward MMA Dan range
    win = min(len(density_np), max(1, int(round(fps))))
    kernel = np.ones(win, dtype=np.float32) / float(win)
    smoothed = np.convolve(density_np.astype(np.float32), kernel, mode="same")
    peak = max(1e-4, float(smoothed.max())) if len(smoothed) > 0 else 1.0
    dan_scale = max(1.0, float(star_rating) * 1.5)
    est = (smoothed / peak) * dan_scale
    return torch.from_numpy(np.clip(est / 20.0, 0.0, 1.5).astype(np.float32))


def _infer_sv_mode(timing_points: list[TimingPoint], sv_target: torch.Tensor, sv_amount: float | None = None) -> str:
    n_green = sum(1 for tp in timing_points if not tp.uninherited and tp.beat_length < 0)
    sv_std = float(sv_target.std().item()) if sv_target.numel() > 1 else 0.0
    if sv_amount is not None and sv_amount >= 2000.0:
        return "dynamic"
    if n_green == 0 or sv_std < 0.03:
        return "none"
    if sv_std >= 0.25 or n_green >= 80:
        return "dynamic"
    return "subtle"


def _infer_mode_tag(beatmap: ManiaBeatmap, ln_ratio: float) -> str:
    if ln_ratio <= 0.15:
        return "RC"
    if ln_ratio >= 0.90:
        return "LN"
    # Check HB rows (simultaneous LN start and normal tap)
    by_time: dict[int, list[bool]] = {}
    for n in beatmap.notes:
        by_time.setdefault(n.start_time_ms, []).append(n.is_ln)
    if by_time:
        hb_rows = sum(1 for flags in by_time.values() if any(flags) and not all(flags))
        if (hb_rows / len(by_time)) >= 0.10:
            return "HB"
    return "Mix"


def _fallback_core_6d(lane_states: torch.Tensor, dt_sec: torch.Tensor) -> dict[str, float]:
    """Lightweight fallback core_6d when osumania_map_analyser metrics are absent."""
    if lane_states.shape[0] == 0:
        return {name: 0.0 for name in CORE_PATTERN_NAMES}
    hit_mask = (lane_states == STATE_TAP) | (lane_states == STATE_LN_HEAD)
    hits_per_ev = hit_mask.sum(dim=-1).float()
    n_ev = max(1, int((hits_per_ev > 0).sum().item()))
    singles = float((hits_per_ev == 1).sum().item()) / n_ev
    chords = float((hits_per_ev >= 2).sum().item()) / n_ev
    same_next = (hit_mask[1:] & hit_mask[:-1]).any(dim=-1).float().mean().item() if len(hit_mask) > 1 else 0.0
    ln_frac = float((lane_states == STATE_LN_HEAD).sum().item()) / max(1.0, float(hits_per_ev.sum().item()))

    vals = {
        "Stream": singles * max(0.1, 1.0 - same_next),
        "Chordstream": chords * max(0.1, 1.0 - same_next * 0.5),
        "Jacks": same_next,
        "Coordination": ln_frac * 0.5,
        "Density": ln_frac * 0.5,
        "Wildcard": min(1.0, float(dt_sec.std().item()) * 2.0) if len(dt_sec) > 1 else 0.0,
    }
    total = sum(vals.values())
    if total > 1e-6:
        return {k: v / total for k, v in vals.items()}
    return {k: (1.0 if k == "Stream" else 0.0) for k in CORE_PATTERN_NAMES}


def build_condition_vector(
    keycount: int,
    star_rating: float | None = None,
    dan_numeric: float | None = None,
    dan_is_ln: bool | None = None,
    ln_ratio: float | None = None,
    mode_tag: str | None = None,
    core_patterns: Mapping[str, float] | None = None,
    subtype_patterns: Mapping[str, float] | None = None,
    sv_mode: str | None = None,
    nps: float | None = None,
    chord_density: float | None = None,
    traits: Mapping[str, bool] | None = None,
) -> ConditionVector:
    """Pack optional Protocol v1.1 controls into a 57-dim vector with per-group presence flags."""
    vec = torch.zeros(COND_DIM_V11, dtype=torch.float32)

    # 1. sr [0:2]
    if star_rating is not None:
        vec[0] = max(0.0, min(15.0, float(star_rating))) / 10.0
        vec[1] = 1.0

    # 2. dan [2:5]
    if dan_numeric is not None:
        vec[2] = max(0.0, min(30.0, float(dan_numeric))) / 20.0
        vec[3] = 1.0 if dan_is_ln else 0.0
        vec[4] = 1.0

    # 3. ln & mode [5:11]
    if ln_ratio is not None or mode_tag is not None:
        lr = 0.0 if ln_ratio is None else max(0.0, min(1.0, float(ln_ratio)))
        vec[5] = lr
        if mode_tag is not None:
            m_upper = mode_tag.strip().lower()
            for idx, name in enumerate(MODE_TAG_NAMES):
                if name.lower() == m_upper:
                    vec[6 + idx] = 1.0
        else:
            # Infer mode from ln_ratio
            if lr <= 0.15:
                vec[6] = 1.0  # RC
            elif lr >= 0.90:
                vec[9] = 1.0  # LN
            else:
                vec[8] = 1.0  # Mix
        vec[10] = 1.0

    # 4. patterns [11:46] (6 core + 28 subtype + 1 flag)
    if core_patterns is not None or subtype_patterns is not None:
        if core_patterns:
            for i, name in enumerate(CORE_PATTERN_NAMES):
                vec[11 + i] = max(0.0, min(1.0, float(core_patterns.get(name, 0.0))))
        if subtype_patterns:
            for i, name in enumerate(SUBTYPE_PATTERN_NAMES):
                vec[17 + i] = max(0.0, min(1.0, float(subtype_patterns.get(name, 0.0))))
        vec[45] = 1.0

    # 5. sv [46:50]
    if sv_mode is not None:
        s_low = sv_mode.strip().lower()
        for i, name in enumerate(SV_MODE_NAMES):
            if name == s_low:
                vec[46 + i] = 1.0
        vec[49] = 1.0

    # 6. density [50:53]
    if nps is not None or chord_density is not None:
        vec[50] = max(0.0, min(60.0, float(nps or 0.0))) / 30.0
        vec[51] = max(0.0, min(1.0, float(chord_density or 0.0)))
        vec[52] = 1.0

    # 7. traits [53:57]
    if traits is not None:
        vec[53] = 1.0 if traits.get("tournament", False) else 0.0
        vec[54] = 1.0 if traits.get("ln_practice", False) else 0.0
        vec[55] = 1.0 if traits.get("vibro_or_sv", False) else 0.0
        vec[56] = 1.0

    return ConditionVector(
        keycount=keycount,
        vector=vec,
        star_rating=star_rating,
        dan_numeric=dan_numeric,
        dan_is_ln=dan_is_ln,
        ln_ratio=ln_ratio,
        mode_tag=mode_tag,
        sv_mode=sv_mode,
        nps=nps,
        chord_density=chord_density,
    )


def apply_condition_dropout(
    cond_vec: torch.Tensor,
    group_drop_prob: float = 0.2,
    full_drop_prob: float = 0.1,
) -> torch.Tensor:
    """Randomly mask optional condition groups (including presence flags) for auto-mode robustness."""
    out = cond_vec.clone()
    if full_drop_prob > 0.0 and torch.rand(1).item() < full_drop_prob:
        out.zero_()
        return out

    if group_drop_prob > 0.0:
        for lo, hi in COND_GROUPS.values():
            if torch.rand(1).item() < group_drop_prob:
                out[..., lo:hi] = 0.0
    return out


def beatmap_to_events(
    beatmap: ManiaBeatmap,
    num_frames: int,
    cfg: ProtocolConfig | None = None,
    mma_metrics: Mapping[str, Any] | None = None,
    traits: Mapping[str, bool] | None = None,
) -> tuple[EventSequence, DenseTargets, ConditionVector]:
    """Convert ManiaBeatmap into sparse EventSequence, Stage-A DenseTargets, and v1.1 ConditionVector."""
    cfg = cfg or ProtocolConfig()
    k = beatmap.keycount
    fps = cfg.fps

    if not beatmap.notes:
        raise ValueError("Cannot convert beatmap with zero notes.")

    event_times_set: set[int] = set()
    for n in beatmap.notes:
        event_times_set.add(int(n.start_time_ms))
        if n.is_ln and n.end_time_ms > n.start_time_ms:
            event_times_set.add(int(n.end_time_ms))

    timestamps_np = np.array(sorted(event_times_set), dtype=np.int32)
    n_events = len(timestamps_np)
    time_to_idx = {int(t): idx for idx, t in enumerate(timestamps_np)}

    lane_states_np = np.zeros((n_events, k), dtype=np.int64)
    for n in beatmap.notes:
        s_idx = time_to_idx[int(n.start_time_ms)]
        if n.is_ln and n.end_time_ms > n.start_time_ms:
            e_idx = time_to_idx[int(n.end_time_ms)]
            lane_states_np[s_idx, n.lane] = STATE_LN_HEAD
            lane_states_np[e_idx, n.lane] = STATE_LN_TAIL
        else:
            lane_states_np[s_idx, n.lane] = STATE_TAP

    dt_sec_np = np.empty(n_events, dtype=np.float32)
    dt_sec_np[0] = float(np.clip(timestamps_np[0] / 1000.0, cfg.min_dt_sec, 2.0))
    if n_events > 1:
        diffs = (timestamps_np[1:] - timestamps_np[:-1]).astype(np.float32) / 1000.0
        dt_sec_np[1:] = np.clip(diffs, cfg.min_dt_sec, cfg.max_dt_sec)

    local_bpms = _compute_bpm_at_times(beatmap.timing_points, timestamps_np)
    dt_beats_np = dt_sec_np * (local_bpms / 60.0)

    active_ln_np = np.zeros((n_events, k), dtype=np.float32)
    ln_held_np = np.zeros((n_events, k), dtype=np.float32)
    holding = np.zeros(k, dtype=bool)
    held_start_ms = np.zeros(k, dtype=np.int32)

    for i in range(n_events):
        t_cur = int(timestamps_np[i])
        active_ln_np[i] = holding.astype(np.float32)
        for lane in range(k):
            if holding[lane]:
                ln_held_np[i, lane] = min(cfg.max_dt_sec, max(0.0, (t_cur - int(held_start_ms[lane])) / 1000.0))

        for lane in range(k):
            act = int(lane_states_np[i, lane])
            if act == STATE_LN_HEAD:
                holding[lane] = True
                held_start_ms[lane] = t_cur
            elif act == STATE_LN_TAIL:
                holding[lane] = False
                held_start_ms[lane] = 0

    frame_idx_np = np.clip(
        np.round(timestamps_np.astype(np.float32) * fps / 1000.0).astype(np.int32),
        0,
        max(0, num_frames - 1),
    )

    seq = EventSequence(
        keycount=k,
        timestamps_ms=torch.from_numpy(timestamps_np),
        frame_idx=torch.from_numpy(frame_idx_np),
        dt_sec=torch.from_numpy(dt_sec_np),
        dt_beats=torch.from_numpy(dt_beats_np),
        lane_states=torch.from_numpy(lane_states_np),
        active_ln_mask=torch.from_numpy(active_ln_np),
        ln_held_sec=torch.from_numpy(ln_held_np),
    )

    # Stage A DenseTargets (100Hz)
    onset_np = np.zeros(num_frames, dtype=np.float32)
    density_np = np.zeros(num_frames, dtype=np.float32)
    sigma = cfg.onset_sigma_frames
    radius = int(math.ceil(3.0 * sigma))
    offsets = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2).astype(np.float32)

    active_counts = (lane_states_np != STATE_EMPTY).sum(axis=1).astype(np.float32) / float(k)
    for f_c, dens in zip(frame_idx_np, active_counts):
        lo = max(0, int(f_c) - radius)
        hi = min(num_frames, int(f_c) + radius + 1)
        k_lo = lo - (int(f_c) - radius)
        k_hi = k_lo + (hi - lo)
        if hi > lo:
            onset_np[lo:hi] = np.maximum(onset_np[lo:hi], kernel[k_lo:k_hi])
            density_np[lo:hi] = np.maximum(density_np[lo:hi], kernel[k_lo:k_hi] * float(dens))

    sv_target = _compute_sv_curve(beatmap.timing_points, num_frames, fps)
    beat_target, downbeat_target = _compute_beat_targets(beatmap.timing_points, num_frames, fps)

    # Condition stats & MMA alignment
    total_notes = len(beatmap.notes)
    num_ln = sum(1 for n in beatmap.notes if n.is_ln)
    span_sec = max(1.0, float(timestamps_np[-1] - timestamps_np[0]) / 1000.0)
    nps = float(total_notes) / span_sec
    raw_ln_ratio = float(num_ln) / float(max(1, total_notes))
    hit_per_event = ((lane_states_np == STATE_TAP) | (lane_states_np == STATE_LN_HEAD)).sum(axis=1)
    hit_events = hit_per_event[hit_per_event > 0]
    chord_density = float(np.mean(hit_events - 1) / max(1, k - 1)) if len(hit_events) > 0 else 0.0

    sr = float(beatmap.star_rating) if beatmap.star_rating is not None else min(12.0, 0.45 * nps + 0.5)
    local_diff_target = _interpolate_local_diff(mma_metrics, density_np, sr, num_frames, fps)

    dense = DenseTargets(
        onset_target=torch.from_numpy(onset_np),
        density_target=torch.from_numpy(density_np),
        sv_target=sv_target,
        beat_target=beat_target,
        downbeat_target=downbeat_target,
        local_diff_target=local_diff_target,
    )

    if mma_metrics and mma_metrics.get("ok", True):
        dan_num = mma_metrics.get("dan_numeric")
        dan_numeric = float(dan_num) if dan_num is not None else None
        dan_is_ln = bool(mma_metrics.get("dan_is_ln", raw_ln_ratio > 0.15))
        ln_ratio = float(mma_metrics.get("ln_ratio", raw_ln_ratio))
        mode_tag = str(mma_metrics.get("mode_tag", _infer_mode_tag(beatmap, ln_ratio)))
        core_patterns = mma_metrics.get("core_6d") or _fallback_core_6d(seq.lane_states, seq.dt_sec)
        subtype_patterns = mma_metrics.get("subtype_28d")
        sv_amount = float(mma_metrics.get("sv_amount", 0.0))
        is_vibro = bool(mma_metrics.get("is_vibro", False))
    else:
        dan_numeric = None
        dan_is_ln = None
        ln_ratio = raw_ln_ratio
        mode_tag = _infer_mode_tag(beatmap, ln_ratio)
        core_patterns = _fallback_core_6d(seq.lane_states, seq.dt_sec)
        subtype_patterns = None
        sv_amount = None
        is_vibro = False

    sv_mode = _infer_sv_mode(beatmap.timing_points, sv_target, sv_amount=sv_amount)
    merged_traits = {
        "tournament": bool(traits.get("tournament", False)) if traits else False,
        "ln_practice": bool(traits.get("ln_practice", False)) if traits else False,
        "vibro_or_sv": bool(
            (traits.get("vibro_or_sv", False) if traits else False)
            or is_vibro
            or (sv_mode == "dynamic")
        ),
    }

    cond = build_condition_vector(
        keycount=k,
        star_rating=sr,
        dan_numeric=dan_numeric,
        dan_is_ln=dan_is_ln,
        ln_ratio=ln_ratio,
        mode_tag=mode_tag,
        core_patterns=core_patterns,
        subtype_patterns=subtype_patterns,
        sv_mode=sv_mode,
        nps=nps,
        chord_density=chord_density,
        traits=merged_traits,
    )
    return seq, dense, cond


def events_to_beatmap(
    timestamps_ms: torch.Tensor | np.ndarray,
    lane_states: torch.Tensor | np.ndarray,
    keycount: int,
    timing_points: list[TimingPoint] | None = None,
    sv_pred: torch.Tensor | np.ndarray | None = None,
    fps: float = 100.0,
    audio_filename: str = "audio.mp3",
    title: str = "Generated",
    artist: str = "Unknown",
    creator: str = "Liquid-Mania",
    version: str | None = None,
    close_open_lns: bool = True,
) -> ManiaBeatmap:
    """Reconstruct a valid ManiaBeatmap from sparse event timestamps and lane states."""
    ts = timestamps_ms.detach().cpu().numpy() if isinstance(timestamps_ms, torch.Tensor) else np.asarray(timestamps_ms)
    ls = lane_states.detach().cpu().numpy() if isinstance(lane_states, torch.Tensor) else np.asarray(lane_states)

    notes: list[ManiaNote] = []
    open_ln_start: dict[int, int] = {}

    for i in range(len(ts)):
        t_ms = int(ts[i])
        for lane in range(keycount):
            act = int(ls[i, lane])
            if act == STATE_TAP:
                if lane not in open_ln_start:
                    notes.append(ManiaNote(lane=lane, start_time_ms=t_ms, end_time_ms=t_ms, is_ln=False))
            elif act == STATE_LN_HEAD:
                if lane not in open_ln_start:
                    open_ln_start[lane] = t_ms
            elif act == STATE_LN_TAIL:
                if lane in open_ln_start:
                    start_ms = open_ln_start.pop(lane)
                    if t_ms > start_ms:
                        notes.append(ManiaNote(lane=lane, start_time_ms=start_ms, end_time_ms=t_ms, is_ln=True))
                    else:
                        notes.append(ManiaNote(lane=lane, start_time_ms=start_ms, end_time_ms=start_ms, is_ln=False))

    if close_open_lns and open_ln_start:
        fallback_end = int(ts[-1]) + 100 if len(ts) > 0 else 100
        for lane, start_ms in open_ln_start.items():
            end_ms = max(start_ms + 50, fallback_end)
            notes.append(ManiaNote(lane=lane, start_time_ms=start_ms, end_time_ms=end_ms, is_ln=True))

    notes.sort(key=lambda n: (n.start_time_ms, n.lane))

    tps = list(timing_points) if timing_points else [TimingPoint(time_ms=0.0, beat_length=500.0, uninherited=True)]
    if sv_pred is not None:
        sv_arr = sv_pred.detach().cpu().numpy() if isinstance(sv_pred, torch.Tensor) else np.asarray(sv_pred)
        sv_mults = np.exp(np.clip(sv_arr, math.log(0.1), math.log(10.0)))
        last_sv = 1.0
        for f_idx in range(0, len(sv_mults), 5):
            cur_sv = float(sv_mults[f_idx])
            if abs(cur_sv - last_sv) >= 0.08:
                tps.append(
                    TimingPoint(
                        time_ms=float(f_idx * 1000.0 / fps),
                        beat_length=-100.0 / cur_sv,
                        uninherited=False,
                    )
                )
                last_sv = cur_sv
        tps.sort(key=lambda tp: (tp.time_ms, 0 if tp.uninherited else 1))

    return ManiaBeatmap(
        keycount=keycount,
        notes=notes,
        timing_points=tps,
        audio_filename=audio_filename,
        title=title,
        artist=artist,
        creator=creator,
        version=version or f"{keycount}K Liquid-Mania",
        mode=3,
    )


def mirror_event_sequence(seq: EventSequence) -> EventSequence:
    """Flip lane order horizontally (k -> K - 1 - k) for mirror data augmentation."""
    return EventSequence(
        keycount=seq.keycount,
        timestamps_ms=seq.timestamps_ms,
        frame_idx=seq.frame_idx,
        dt_sec=seq.dt_sec,
        dt_beats=seq.dt_beats,
        lane_states=torch.flip(seq.lane_states, dims=[-1]),
        active_ln_mask=torch.flip(seq.active_ln_mask, dims=[-1]),
        ln_held_sec=torch.flip(seq.ln_held_sec, dims=[-1]),
    )


# ---------------------------------------------------------------------------
# Protocol v3: 74-dim Dual-Dan Conditions, 12-ch Metrical Phase, 48-tick Lattice,
# and Sunny + Interlude Causal Four-Finger Physiological State Tracker
# ---------------------------------------------------------------------------

_METRICAL_SLOTS_NP = np.array(METRICAL_SLOT_TICKS, dtype=np.float32)


def build_condition_vector_v3(
    keycount: int = 4,
    *,
    osu_sr: float | None = None,
    sunny_sr: float | None = None,
    rc_dan: float | None = None,
    ln_dan: float | None = None,
    local_diff_delta: float = 0.0,
    ln_ratio: float | None = None,
    hb_row_ratio: float | None = None,
    mode_tag: str | None = None,
    skill_10d: Mapping[str, float] | np.ndarray | Sequence[float] | None = None,
    sub_20d: Mapping[str, float] | np.ndarray | Sequence[float] | None = None,
    sunny_phys_7d: np.ndarray | Sequence[float] | None = None,
    nps: float | None = None,
    chord_density: float | None = None,
    sv_mode: str | None = None,
    tournament: bool = False,
    ln_practice: bool = False,
    is_multi_bpm: bool = False,
    has_trait: bool = True,
    quality_score: float | None = None,
    is_core: bool = False,
    hand_bal_target: float = 0.0,
    pr_polarity: float = 1.0,
    stem_focus: Mapping[str, float] | np.ndarray | Sequence[float] | None = None,
) -> torch.Tensor:
    """Pack Protocol v3 controls into a 74-dim float32 vector with per-group presence flags.

    Layout matches `schema.COND_GROUPS_V3`:
      [0:8]   difficulty  [osu_sr/10, sunny_sr/10, has_sr, rc_dan/20, has_rc_dan, ln_dan/18, has_ln_dan, local_diff_delta]
      [8:14]  mode_ln     [ln_ratio, hb_row_ratio, RC, HB, LN, has_mode]
      [14:25] skill_10d   [10D skill, has_skill]
      [25:46] sub_20d     [20D subtype, has_sub]
      [46:54] sunny_phys  [log1p(J), log1p(X), log1p(P), A, log1p(R), T, D/10, has_sunny]
      [54:57] density     [nps/30, chord_density, has_density]
      [57:61] sv          [sv_none, sv_subtle, sv_dynamic, has_sv]
      [61:65] trait       [tournament, ln_practice, is_multi_bpm, has_trait]
      [65:70] quality_pr  [quality_score, is_core, hand_bal_target, pr_polarity (+1/-1), has_quality]
      [70:74] stem_focus  [drums, bass, vocals, other] simplex sum=1 when specified; all-0 = auto
    """
    vec = torch.zeros(COND_DIM_V3, dtype=torch.float32)

    # 1. difficulty [0:8]
    if osu_sr is not None or sunny_sr is not None:
        o_v = float(osu_sr) if osu_sr is not None else float(sunny_sr)
        s_v = float(sunny_sr) if sunny_sr is not None else float(osu_sr)
        vec[0] = max(0.0, min(15.0, o_v)) / 10.0
        vec[1] = max(0.0, min(15.0, s_v)) / 10.0
        vec[2] = 1.0
    if rc_dan is not None and math.isfinite(float(rc_dan)):
        vec[3] = max(-3.0, min(25.0, float(rc_dan))) / 20.0
        vec[4] = 1.0
    if ln_dan is not None and math.isfinite(float(ln_dan)):
        vec[5] = max(0.0, min(22.0, float(ln_dan))) / 18.0
        vec[6] = 1.0
    vec[7] = float(max(-3.0, min(3.0, local_diff_delta))) / 3.0

    # 2. mode_ln [8:14]: [ln_ratio, hb_row_ratio, RC, HB, LN, has_mode]
    if ln_ratio is not None or mode_tag is not None:
        mt = (mode_tag or "").strip().upper()
        if mt == "MIX":
            mt = "HB"
        # Prevent zero-pollution when user picks Mode=HB/LN and leaves ln_ratio/hb_row_ratio blank
        if mt not in MODE_TAG_V3_NAMES:
            lr_tmp = 0.0 if ln_ratio is None else max(0.0, min(1.0, float(ln_ratio)))
            mt = "RC" if lr_tmp <= 0.15 else ("LN" if lr_tmp >= 0.90 else "HB")
        if ln_ratio is None:
            lr = 0.008 if mt == "RC" else (0.962 if mt == "LN" else 0.391)
        else:
            lr = max(0.0, min(1.0, float(ln_ratio)))
        if hb_row_ratio is None:
            if mt == "RC":
                hb_r = 0.002
            elif mt == "LN":
                hb_r = 0.011
            else:
                # Realistic HB simultaneous tap+LN row density derived from 9,231-chart v3 corpus
                hb_r = max(0.06, min(0.30, 0.35 * min(lr, 1.0 - lr) + 0.04))
        else:
            hb_r = max(0.0, min(1.0, float(hb_row_ratio)))
        vec[8] = lr
        vec[9] = hb_r
        vec[10 + MODE_TAG_V3_NAMES.index(mt)] = 1.0
        vec[13] = 1.0

    # 3. skill_10d [14:25]
    if skill_10d is not None:
        if isinstance(skill_10d, Mapping):
            for i, name in enumerate(SKILL_10D_NAMES):
                vec[14 + i] = max(0.0, min(1.0, float(skill_10d.get(name, 0.0) or 0.0)))
        else:
            arr = np.asarray(skill_10d, dtype=np.float32).ravel()
            n_c = min(len(SKILL_10D_NAMES), arr.size)
            vec[14 : 14 + n_c] = torch.from_numpy(np.clip(arr[:n_c], 0.0, 1.0))
        vec[24] = 1.0

    # 4. sub_20d [25:46]
    if sub_20d is not None:
        if isinstance(sub_20d, Mapping):
            for i, name in enumerate(SUBTYPE_20D_NAMES):
                vec[25 + i] = max(0.0, min(1.0, float(sub_20d.get(name, 0.0) or 0.0)))
        else:
            arr = np.asarray(sub_20d, dtype=np.float32).ravel()
            n_c = min(len(SUBTYPE_20D_NAMES), arr.size)
            vec[25 : 25 + n_c] = torch.from_numpy(np.clip(arr[:n_c], 0.0, 1.0))
        vec[45] = 1.0

    # 5. sunny_phys [46:54]: [log1p(J), log1p(X), log1p(P), A, log1p(R), T, D/10, has_sunny]
    if sunny_phys_7d is not None:
        arr = np.asarray(sunny_phys_7d, dtype=np.float32).ravel()
        n_c = min(7, arr.size)
        vec[46 : 46 + n_c] = torch.from_numpy(np.clip(arr[:n_c], -2.0, 10.0))
        vec[53] = 1.0

    # 6a. density [54:57]
    if nps is not None or chord_density is not None:
        eff_nps = float(nps) if nps is not None else max(3.0, 2.7 * float(sunny_sr or osu_sr or 5.5) - 0.8)
        eff_cd = float(chord_density) if chord_density is not None else 0.20
        vec[54] = max(0.0, min(60.0, eff_nps)) / 30.0
        vec[55] = max(0.0, min(1.0, eff_cd))
        vec[56] = 1.0
    # 6b. sv [57:61]
    if sv_mode is not None:
        s_low = sv_mode.strip().lower()
        for i, name in enumerate(SV_MODE_NAMES):
            if name == s_low:
                vec[57 + i] = 1.0
        vec[60] = 1.0
    # 6c. trait [61:65]
    if has_trait:
        vec[61] = 1.0 if tournament else 0.0
        vec[62] = 1.0 if ln_practice else 0.0
        vec[63] = 1.0 if is_multi_bpm else 0.0
        vec[64] = 1.0

    # 7. quality_pr [65:70]: [quality_score, is_core, hand_bal_target, pr_polarity (+1/-1), has_quality]
    if quality_score is not None:
        vec[65] = max(0.0, min(1.0, float(quality_score)))
        vec[66] = 1.0 if is_core else 0.0
        vec[67] = max(0.0, min(1.0, float(hand_bal_target)))
        vec[68] = 1.0 if float(pr_polarity) >= 0.0 else -1.0
        vec[69] = 1.0
    else:
        vec[68] = 1.0 if float(pr_polarity) >= 0.0 else -1.0

    # 8. stem_focus [70:74]: [drums, bass, vocals, other] simplex sum=1 when specified; all-0 = auto
    if stem_focus is not None:
        if isinstance(stem_focus, Mapping):
            sf_vals = np.array(
                [max(0.0, float(stem_focus.get(name, 0.0) or 0.0)) for name in STEM_FOCUS_NAMES],
                dtype=np.float32,
            )
        else:
            arr = np.asarray(stem_focus, dtype=np.float32).ravel()
            sf_vals = np.zeros(4, dtype=np.float32)
            n_sf = min(4, arr.size)
            sf_vals[:n_sf] = np.maximum(0.0, arr[:n_sf])
        sf_sum = float(sf_vals.sum())
        if sf_sum > 1e-6:
            vec[70:74] = torch.from_numpy(sf_vals / sf_sum)

    return vec


def apply_condition_dropout_v3(
    cond_vec: torch.Tensor,
    group_drop_prob: float = 0.2,
    full_drop_prob: float = 0.1,
    preserve_pr_polarity: bool = True,
) -> torch.Tensor:
    """Condition group dropout for 74-dim v3 (supports 1D or 2D/3D time-varying tensors).

    Features:
      - Preserves `pr_polarity` (index 68) during partial group dropout so mirror augmentation
        always remains consistent with audio pitch-to-lane direction unless fully unconditional.
      - Independently drops atomic groups (`density`, `sv`, `trait`, `stem_focus`, etc.).
      - Uses ~50% dropout on `stem_focus` so both auto-focus (`[0,0,0,0]`) and explicit
        4-stem layering (`[drums, bass, vocals, other]`) are well-calibrated in-distribution.
      - Applies light sub-dropout inside `difficulty` (SR-only vs Dan-only) so single-scale
        user inputs remain 100% in-distribution.
    """
    out = cond_vec.clone()
    if full_drop_prob > 0.0 and torch.rand(1).item() < full_drop_prob:
        out.zero_()
        return out

    pr_pol = out[..., 68].clone() if preserve_pr_polarity and out.shape[-1] >= COND_DIM_V3 else None
    if group_drop_prob > 0.0:
        for name, (lo, hi) in COND_GROUPS_V3.items():
            if name == "quality_pr":
                # Drop quality_pr slightly less often to keep Core vs Low contrast sharp for Autoguidance
                if torch.rand(1).item() < (group_drop_prob * 0.5):
                    out[..., lo:hi] = 0.0
            elif name == "stem_focus":
                # Drop stem_focus ~50% so auto-stem (all-0) and guided-stem (simplex) both stay sharp
                sf_drop = min(0.65, max(0.45, group_drop_prob * 2.5))
                if torch.rand(1).item() < sf_drop:
                    out[..., lo:hi] = 0.0
            elif name == "difficulty":
                if torch.rand(1).item() < group_drop_prob:
                    out[..., lo:hi] = 0.0
                else:
                    # Sub-dropout: occasionally keep Dan-only or SR-only so single-scale queries stay in-distribution
                    r_sub = torch.rand(1).item()
                    has_any_dan = bool((out[..., 4] > 0.5).any().item() or (out[..., 6] > 0.5).any().item())
                    if r_sub < 0.15 and has_any_dan:
                        out[..., 0:3] = 0.0  # drop SR, keep Dan
                    elif r_sub < 0.30:
                        out[..., 3:7] = 0.0  # drop Dan, keep SR
            elif torch.rand(1).item() < group_drop_prob:
                out[..., lo:hi] = 0.0
    if pr_pol is not None:
        out[..., 68] = pr_pol
    return out


def compute_metrical_phase_features(
    timing_points: list[TimingPoint],
    num_frames: int,
    fps: float = 100.0,
) -> torch.Tensor:
    """Compute 12-channel multi-harmonic metrical phase features at 100Hz: (T, 12).

    Channels:
      [0:2]  sin/cos(2*pi * beat_phase)       (1/1 beat)
      [2:4]  sin/cos(4*pi * beat_phase)       (1/2 beat)
      [4:6]  sin/cos(6*pi * beat_phase)       (1/3 triplet)
      [6:8]  sin/cos(8*pi * beat_phase)       (1/4 sixteenth)
      [8:10] sin/cos(2*pi * bar_phase)        (measure / bar cycle)
      [10]   log(bpm / 120.0)                 (local tempo)
      [11]   exp(-(dist_to_downbeat / 0.05)^2)(downbeat proximity)
    """
    if num_frames <= 0:
        return torch.zeros((0, 12), dtype=torch.float32)

    redlines = sorted(
        (tp for tp in timing_points if tp.uninherited and tp.beat_length > 0),
        key=lambda tp: tp.time_ms,
    )
    if not redlines:
        redlines = [TimingPoint(time_ms=0.0, beat_length=500.0, meter=4, uninherited=True)]

    t_ms = np.arange(num_frames, dtype=np.float64) * (1000.0 / float(fps))
    red_t = np.array([tp.time_ms for tp in redlines], dtype=np.float64)
    red_bl = np.array([max(10.0, float(tp.beat_length)) for tp in redlines], dtype=np.float64)
    red_meter = np.array([max(1, int(tp.meter)) for tp in redlines], dtype=np.float64)

    idx = np.clip(np.searchsorted(red_t, t_ms, side="right") - 1, 0, len(redlines) - 1)
    beat_pos = (t_ms - red_t[idx]) / red_bl[idx]
    beat_phase = np.mod(beat_pos, 1.0)
    bar_phase = np.mod(beat_pos / red_meter[idx], 1.0)
    bpm = 60000.0 / red_bl[idx]

    # Distance to nearest downbeat in seconds
    bar_dist_beats = np.minimum(bar_phase, 1.0 - bar_phase) * red_meter[idx]
    bar_dist_sec = bar_dist_beats * (red_bl[idx] / 1000.0)
    downbeat_prox = np.exp(-((bar_dist_sec / 0.05) ** 2))

    two_pi = 2.0 * math.pi
    feats = np.empty((num_frames, 12), dtype=np.float32)
    feats[:, 0] = np.sin(two_pi * beat_phase)
    feats[:, 1] = np.cos(two_pi * beat_phase)
    feats[:, 2] = np.sin(2.0 * two_pi * beat_phase)
    feats[:, 3] = np.cos(2.0 * two_pi * beat_phase)
    feats[:, 4] = np.sin(3.0 * two_pi * beat_phase)
    feats[:, 5] = np.cos(3.0 * two_pi * beat_phase)
    feats[:, 6] = np.sin(4.0 * two_pi * beat_phase)
    feats[:, 7] = np.cos(4.0 * two_pi * beat_phase)
    feats[:, 8] = np.sin(two_pi * bar_phase)
    feats[:, 9] = np.cos(two_pi * bar_phase)
    feats[:, 10] = np.clip(np.log(bpm / 120.0), -2.0, 2.0)
    feats[:, 11] = downbeat_prox
    return torch.from_numpy(feats)


def quantize_dt_beats_to_metrical_slot(
    dt_beats: torch.Tensor | np.ndarray,
    max_ticks: float = 192.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize inter-event beat deltas into 58-class 48-tick metrical slots + residual beats.

    Returns:
        slot_idx: int64 tensor in [0..56] (0..55 = 48-tick slots, 56 = BREAK_JUMP > 4 beats)
        residual_beats: float32 residual `(dt_beats - slot_ticks / 48.0)` (0 for BREAK_JUMP)
    """
    is_tensor = isinstance(dt_beats, torch.Tensor)
    arr = dt_beats.detach().cpu().numpy().astype(np.float32) if is_tensor else np.asarray(dt_beats, dtype=np.float32)
    ticks = arr * float(METRICAL_TICKS_PER_BEAT)

    is_break = ticks > (max_ticks + 6.0)
    # Find nearest candidate slot in METRICAL_SLOT_TICKS
    diffs = np.abs(ticks[..., None] - _METRICAL_SLOTS_NP)
    nearest = np.argmin(diffs, axis=-1).astype(np.int64)
    slot_idx = np.where(is_break, METRICAL_BREAK_CLASS, nearest).astype(np.int64)

    matched_beats = _METRICAL_SLOTS_NP[np.minimum(nearest, len(METRICAL_SLOT_TICKS) - 1)] / float(METRICAL_TICKS_PER_BEAT)
    residual = np.where(is_break, 0.0, arr - matched_beats).astype(np.float32)

    out_idx = torch.from_numpy(slot_idx)
    out_res = torch.from_numpy(residual)
    if is_tensor:
        out_idx = out_idx.to(dt_beats.device)
        out_res = out_res.to(dt_beats.device)
    return out_idx, out_res


class PhysiologicalStateTracker:
    """Strictly causal four-finger Sunny + Interlude physiological state tracker.

    Identical step-by-step state evolution is shared between batched training feature
    extraction (`compute_physiological_features`) and autoregressive decoding so
    train/inference drift is identically zero.
    """

    def __init__(self, keycount: int = 4) -> None:
        self.keycount = int(keycount)
        self.hand_split = self.keycount // 2
        self.last_hit_ms = np.full(self.keycount, -10_000.0, dtype=np.float64)
        self.last_tail_ms = np.full(self.keycount, -10_000.0, dtype=np.float64)
        self.left_burst = 0.0
        self.left_stamina = 0.0
        self.right_burst = 0.0
        self.right_stamina = 0.0
        self.last_left_ms = -10_000.0
        self.last_right_ms = -10_000.0
        self._decay_burst = math.log(0.5) / 1575.0
        self._decay_stam = math.log(0.5) / 60000.0

    def observe(
        self,
        t_ms: float,
        active_ln_mask: np.ndarray,
        ln_held_sec: np.ndarray,
    ) -> np.ndarray:
        """Observe causal physiological state BEFORE deciding actions at `t_ms`."""
        K = self.keycount
        dt_hit_sec = np.maximum(0.0, (t_ms - self.last_hit_ms) / 1000.0)
        dt_tail_sec = np.maximum(0.0, (t_ms - self.last_tail_ms) / 1000.0)

        # 1. Per-lane 3 Sunny timescales: 80ms Jack Nerfer, 150ms Active Column, 500ms smooth
        cool_80 = np.exp(-dt_hit_sec / 0.08)
        cool_150 = np.exp(-dt_hit_sec / 0.15)
        cool_500 = np.exp(-dt_hit_sec / 0.50)

        # 2. Per-lane 3-zone LN hold state (Sunny: 0..120ms -> 1.3x, >120ms -> 1.0x)
        held_ms = ln_held_sec * 1000.0
        ln_zone = np.where(
            active_ln_mask > 0.5,
            np.where(held_ms <= 120.0, 1.3, 1.0),
            0.0,
        )

        # 3. Per-lane release recency (150ms tail cooldown)
        rel_cool = np.exp(-dt_tail_sec / 0.15)

        # 4. Adjacent cross-column pressure (4K Sunny weights: 0.25 same-hand vs 0.05 cross-hand)
        cross = np.zeros(max(1, K - 1), dtype=np.float64)
        for k in range(K - 1):
            w = 0.05 if (k + 1 == self.hand_split) else 0.25
            cross[k] = w * (cool_150[k] + cool_150[k + 1])

        # 5. Decayed Interlude dual half-life hand fatigue at current timestamp t_ms
        dt_l = max(0.0, t_ms - self.last_left_ms)
        dt_r = max(0.0, t_ms - self.last_right_ms)
        lb_now = self.left_burst * math.exp(self._decay_burst * dt_l)
        ls_now = self.left_stamina * math.exp(self._decay_stam * dt_l)
        rb_now = self.right_burst * math.exp(self._decay_burst * dt_r)
        rs_now = self.right_stamina * math.exp(self._decay_stam * dt_r)

        hand_feats = np.array(
            [
                math.tanh(lb_now / 6.0),
                math.tanh(rb_now / 6.0),
                math.tanh((ls_now - rs_now) / 4.0),
            ],
            dtype=np.float64,
        )
        return np.concatenate([cool_80, cool_150, cool_500, ln_zone, rel_cool, cross, hand_feats]).astype(np.float32)

    def update(self, t_ms: float, lane_row: np.ndarray) -> None:
        """Advance physiological state AFTER applying `lane_row` at `t_ms`."""
        K = self.keycount
        left_inp = 0.0
        right_inp = 0.0
        for k in range(K):
            act = int(lane_row[k])
            if act == STATE_TAP or act == STATE_LN_HEAD:
                dt_col = max(25.0, t_ms - self.last_hit_ms[k])
                # Instantaneous finger load proportional to jack speed (capped at 15Hz)
                load = min(15.0, 1000.0 / dt_col)
                if k < self.hand_split:
                    left_inp += load
                else:
                    right_inp += load
                self.last_hit_ms[k] = t_ms
            elif act == STATE_LN_TAIL:
                self.last_tail_ms[k] = t_ms

        if left_inp > 0.0:
            dt_l = max(0.0, t_ms - self.last_left_ms)
            cl = min(200.0, dt_l)
            b_dec = math.exp(self._decay_burst * cl)
            s_dec = math.exp(self._decay_stam * cl)
            b_cap = math.exp(self._decay_burst * (dt_l - 200.0)) if dt_l > 200.0 else 1.0
            s_cap = math.exp(self._decay_stam * (dt_l - 200.0)) if dt_l > 200.0 else 1.0
            b_target = left_inp * left_inp * 0.04
            self.left_burst = b_target - (b_target - self.left_burst * b_cap) * b_dec
            self.left_stamina = b_target - (b_target - self.left_stamina * s_cap) * s_dec
            self.last_left_ms = t_ms

        if right_inp > 0.0:
            dt_r = max(0.0, t_ms - self.last_right_ms)
            cr = min(200.0, dt_r)
            b_dec = math.exp(self._decay_burst * cr)
            s_dec = math.exp(self._decay_stam * cr)
            b_cap = math.exp(self._decay_burst * (dt_r - 200.0)) if dt_r > 200.0 else 1.0
            s_cap = math.exp(self._decay_stam * (dt_r - 200.0)) if dt_r > 200.0 else 1.0
            b_target = right_inp * right_inp * 0.04
            self.right_burst = b_target - (b_target - self.right_burst * b_cap) * b_dec
            self.right_stamina = b_target - (b_target - self.right_stamina * s_cap) * s_dec
            self.last_right_ms = t_ms


def compute_physiological_features(
    timestamps_ms: torch.Tensor | np.ndarray,
    lane_states: torch.Tensor | np.ndarray,
    active_ln_mask: torch.Tensor | np.ndarray,
    ln_held_sec: torch.Tensor | np.ndarray,
    keycount: int = 4,
) -> torch.Tensor:
    """Compute strictly causal Sunny + Interlude physiological state tensor `(N, D_phys)`."""
    ts = timestamps_ms.detach().cpu().numpy() if isinstance(timestamps_ms, torch.Tensor) else np.asarray(timestamps_ms)
    ls = lane_states.detach().cpu().numpy() if isinstance(lane_states, torch.Tensor) else np.asarray(lane_states)
    alm = active_ln_mask.detach().cpu().numpy() if isinstance(active_ln_mask, torch.Tensor) else np.asarray(active_ln_mask)
    lhs = ln_held_sec.detach().cpu().numpy() if isinstance(ln_held_sec, torch.Tensor) else np.asarray(ln_held_sec)

    n = int(ts.shape[0])
    d_phys = physiological_feat_dim(keycount)
    if n == 0:
        return torch.zeros((0, d_phys), dtype=torch.float32)

    tracker = PhysiologicalStateTracker(keycount=keycount)
    out = np.empty((n, d_phys), dtype=np.float32)
    for i in range(n):
        t_cur = float(ts[i])
        out[i] = tracker.observe(t_cur, alm[i], lhs[i])
        tracker.update(t_cur, ls[i])
    return torch.from_numpy(out)
