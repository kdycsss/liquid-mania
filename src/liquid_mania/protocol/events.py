"""Conversions between ManiaBeatmap, sparse EventSequence, DenseTargets, and Protocol v1.1 ConditionVector."""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np
import torch

from ..config import ProtocolConfig
from .schema import (
    COND_DIM_V11,
    COND_GROUPS,
    CORE_PATTERN_NAMES,
    MODE_TAG_NAMES,
    STATE_EMPTY,
    STATE_LN_HEAD,
    STATE_LN_TAIL,
    STATE_TAP,
    SUBTYPE_PATTERN_NAMES,
    SV_MODE_NAMES,
    ConditionVector,
    DenseTargets,
    EventSequence,
    ManiaBeatmap,
    ManiaNote,
    TimingPoint,
)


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
    """Compute piecewise-constant log(sv_multiplier) curve at 100Hz."""
    sv_log = np.zeros(num_frames, dtype=np.float32)
    sorted_tps = sorted(timing_points, key=lambda tp: (tp.time_ms, 0 if tp.uninherited else 1))
    for tp in sorted_tps:
        frame = int(np.clip(round(tp.time_ms * fps / 1000.0), 0, max(0, num_frames - 1)))
        if tp.uninherited:
            sv_log[frame:] = 0.0
        elif tp.beat_length < 0:
            sv_mult = max(0.1, min(10.0, -100.0 / tp.beat_length))
            sv_log[frame:] = math.log(sv_mult)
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
