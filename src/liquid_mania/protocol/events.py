"""Conversions between ManiaBeatmap, sparse EventSequence, DenseTargets, and ConditionVector."""

from __future__ import annotations

import math

import numpy as np
import torch

from ..config import ProtocolConfig
from .schema import (
    STATE_EMPTY,
    STATE_LN_HEAD,
    STATE_LN_TAIL,
    STATE_TAP,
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


def _estimate_main_bpm(timing_points: list[TimingPoint], duration_ms: int) -> float:
    redlines = sorted(
        [tp for tp in timing_points if tp.uninherited and tp.beat_length > 0],
        key=lambda tp: tp.time_ms,
    )
    if not redlines:
        return 120.0
    if len(redlines) == 1:
        return float(60000.0 / redlines[0].beat_length)

    durations: dict[float, float] = {}
    for i, tp in enumerate(redlines):
        next_t = redlines[i + 1].time_ms if i + 1 < len(redlines) else float(duration_ms)
        span = max(0.0, next_t - max(0.0, tp.time_ms))
        bpm = round(60000.0 / tp.beat_length, 2)
        durations[bpm] = durations.get(bpm, 0.0) + span
    return float(max(durations.items(), key=lambda kv: kv[1])[0])


def _compute_sv_curve(timing_points: list[TimingPoint], num_frames: int, fps: float) -> torch.Tensor:
    """Compute piecewise-constant log(sv_multiplier) curve at 100Hz."""
    sv_log = np.zeros(num_frames, dtype=np.float32)
    sorted_tps = sorted(timing_points, key=lambda tp: (tp.time_ms, 0 if tp.uninherited else 1))
    for tp in sorted_tps:
        frame = int(np.clip(round(tp.time_ms * fps / 1000.0), 0, max(0, num_frames - 1)))
        if tp.uninherited:
            # Redline resets SV multiplier to 1.0 unless followed by a greenline at same timestamp.
            sv_log[frame:] = 0.0
        elif tp.beat_length < 0:
            sv_mult = max(0.1, min(10.0, -100.0 / tp.beat_length))
            sv_log[frame:] = math.log(sv_mult)
    return torch.from_numpy(sv_log)


def _compute_heuristic_style_6d(
    lane_states: torch.Tensor,
    dt_sec: torch.Tensor,
    keycount: int,
) -> tuple[float, float, float, float, float, float]:
    """Compute heuristic 6D style distribution [stream, jumpstream, handstream, chordjack, technical, stamina]."""
    if lane_states.shape[0] == 0:
        return (1.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    active_hits = ((lane_states == STATE_TAP) | (lane_states == STATE_LN_HEAD)).sum(dim=-1).float()
    n_events = max(1, int((active_hits > 0).sum().item()))
    singles = float((active_hits == 1).sum().item()) / n_events
    jumps = float((active_hits == 2).sum().item()) / n_events
    hands = float((active_hits >= 3).sum().item()) / n_events

    # Consecutive same-lane hits indicate jacks/chordjacks.
    hit_mask = (lane_states == STATE_TAP) | (lane_states == STATE_LN_HEAD)
    same_lane_next = (hit_mask[1:] & hit_mask[:-1]).any(dim=-1).float().mean().item() if len(hit_mask) > 1 else 0.0
    dt_std = float(dt_sec.std().item()) if len(dt_sec) > 1 else 0.0
    total_sec = float(dt_sec.sum().item())

    stream = singles * max(0.1, 1.0 - same_lane_next)
    jumpstream = jumps * (1.0 - same_lane_next * 0.5)
    handstream = hands * (1.0 - same_lane_next * 0.5)
    chordjack = same_lane_next * (0.4 + 0.6 * min(1.0, (jumps + hands) * 1.5))
    technical = min(1.0, dt_std * 2.5) * 0.6 + float((lane_states == STATE_LN_HEAD).sum().item()) / max(1.0, active_hits.sum().item()) * 0.4
    stamina = min(1.0, total_sec / 180.0) * min(1.0, (n_events / max(1.0, total_sec)) / 10.0)

    raw = np.array([stream, jumpstream, handstream, chordjack, technical, stamina], dtype=np.float32)
    raw = np.clip(raw, 0.0, 1.0)
    s = float(raw.sum())
    if s > 1e-6:
        raw = raw / s
    else:
        raw = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    return tuple(float(x) for x in raw)  # type: ignore[return-value]


def build_condition_vector(
    keycount: int,
    star_rating: float,
    nps: float,
    ln_ratio: float,
    chord_density: float,
    main_bpm: float,
    style_6d: tuple[float, float, float, float, float, float],
) -> ConditionVector:
    """Pack global chart controls into normalized 12-dim ConditionVector."""
    bpm_clamped = max(30.0, min(480.0, float(main_bpm)))
    vec = torch.tensor(
        [
            float(keycount) / 10.0,
            max(0.0, min(15.0, float(star_rating))) / 10.0,
            max(0.0, min(60.0, float(nps))) / 30.0,
            max(0.0, min(1.0, float(ln_ratio))),
            max(0.0, min(1.0, float(chord_density))),
            math.log2(bpm_clamped / 120.0),
            *[max(0.0, min(1.0, float(x))) for x in style_6d],
        ],
        dtype=torch.float32,
    )
    return ConditionVector(
        keycount=keycount,
        vector=vec,
        star_rating=float(star_rating),
        nps=float(nps),
        ln_ratio=float(ln_ratio),
        chord_density=float(chord_density),
        main_bpm=float(main_bpm),
        style_6d=style_6d,
    )


def beatmap_to_events(
    beatmap: ManiaBeatmap,
    num_frames: int,
    cfg: ProtocolConfig | None = None,
) -> tuple[EventSequence, DenseTargets, ConditionVector]:
    """Convert a ManiaBeatmap into sparse EventSequence, Stage-A DenseTargets, and ConditionVector."""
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

    # Compute dt_sec and dt_beats
    dt_sec_np = np.empty(n_events, dtype=np.float32)
    dt_sec_np[0] = float(np.clip(timestamps_np[0] / 1000.0, cfg.min_dt_sec, 2.0))
    if n_events > 1:
        diffs = (timestamps_np[1:] - timestamps_np[:-1]).astype(np.float32) / 1000.0
        dt_sec_np[1:] = np.clip(diffs, cfg.min_dt_sec, cfg.max_dt_sec)

    local_bpms = _compute_bpm_at_times(beatmap.timing_points, timestamps_np)
    dt_beats_np = dt_sec_np * (local_bpms / 60.0)

    # Track entering active_ln_mask and ln_held_sec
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

    frame_idx_np = np.clip(np.round(timestamps_np.astype(np.float32) * fps / 1000.0).astype(np.int32), 0, max(0, num_frames - 1))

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

    # Build Stage A DenseTargets (100Hz)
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
    dense = DenseTargets(
        onset_target=torch.from_numpy(onset_np),
        density_target=torch.from_numpy(density_np),
        sv_target=sv_target,
    )

    # Build ConditionVector
    total_notes = len(beatmap.notes)
    num_ln = sum(1 for n in beatmap.notes if n.is_ln)
    span_sec = max(1.0, float(timestamps_np[-1] - timestamps_np[0]) / 1000.0)
    nps = float(total_notes) / span_sec
    ln_ratio = float(num_ln) / float(max(1, total_notes))
    hit_per_event = ((lane_states_np == STATE_TAP) | (lane_states_np == STATE_LN_HEAD)).sum(axis=1)
    hit_events = hit_per_event[hit_per_event > 0]
    chord_density = float(np.mean(hit_events - 1) / max(1, k - 1)) if len(hit_events) > 0 else 0.0
    main_bpm = _estimate_main_bpm(beatmap.timing_points, int(num_frames * 1000.0 / fps))
    sr = float(beatmap.star_rating) if beatmap.star_rating is not None else min(12.0, 0.45 * nps + 0.5)
    style_6d = _compute_heuristic_style_6d(seq.lane_states, seq.dt_sec, k)
    cond = build_condition_vector(k, sr, nps, ln_ratio, chord_density, main_bpm, style_6d)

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
