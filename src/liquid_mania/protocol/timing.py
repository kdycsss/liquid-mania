"""Core timing conversion, BPM segmentation, and multi-redline grid snapping utilities."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

from .schema import TimingPoint


def _extract_1d_peaks(
    probs: np.ndarray,
    threshold: float,
    min_gap_frames: int,
) -> list[int]:
    """Greedy NMS local maxima extraction on a 1D probability curve."""
    t_len = len(probs)
    if t_len == 0:
        return []
    candidates: list[tuple[float, int]] = []
    for f in range(t_len):
        p = float(probs[f])
        if p < threshold:
            continue
        left = float(probs[f - 1]) if f > 0 else -1.0
        right = float(probs[f + 1]) if f + 1 < t_len else -1.0
        if p >= left and p >= right:
            candidates.append((p, f))
    candidates.sort(key=lambda x: x[0], reverse=True)
    selected: list[int] = []
    for _, f in candidates:
        if all(abs(f - prev) >= min_gap_frames for prev in selected):
            selected.append(f)
    selected.sort()
    return selected


def _estimate_meter(
    beat_times_ms: np.ndarray,
    downbeat_times_ms: np.ndarray | None,
) -> int:
    if downbeat_times_ms is None or len(downbeat_times_ms) < 2 or len(beat_times_ms) < 2:
        return 4
    db_indices = np.searchsorted(beat_times_ms, downbeat_times_ms, side="left")
    diffs = np.diff(db_indices)
    valid = diffs[(diffs >= 2) & (diffs <= 7)]
    if len(valid) == 0:
        return 4
    return int(np.clip(round(float(np.median(valid))), 2, 7))


def beats_to_timing_points(
    beat_times_sec: Sequence[float] | np.ndarray,
    downbeat_times_sec: Sequence[float] | np.ndarray | None = None,
    default_bpm: float = 120.0,
    bpm_change_threshold: float = 1.5,
    min_bpm: float = 40.0,
    max_bpm: float = 360.0,
    constant_bpm: bool = False,
) -> list[TimingPoint]:
    """Convert raw beat & downbeat timestamps (sec) into osu! uninherited redlines."""
    beats_ms = np.unique(np.round(np.asarray(beat_times_sec, dtype=np.float64) * 1000.0, 2))
    beats_ms = beats_ms[beats_ms >= 0.0]

    if len(beats_ms) < 2:
        offset_ms = float(beats_ms[0]) if len(beats_ms) == 1 else 0.0
        return [TimingPoint(time_ms=round(offset_ms, 2), beat_length=60000.0 / max(1.0, default_bpm), meter=4, uninherited=True)]

    db_ms = (
        np.unique(np.round(np.asarray(downbeat_times_sec, dtype=np.float64) * 1000.0, 2))
        if downbeat_times_sec is not None and len(downbeat_times_sec) > 0
        else None
    )
    meter = _estimate_meter(beats_ms, db_ms)

    ibis = np.diff(beats_ms)
    valid_mask = (ibis >= 60000.0 / max_bpm) & (ibis <= 60000.0 / min_bpm)
    if not np.any(valid_mask):
        return [TimingPoint(time_ms=round(float(beats_ms[0]), 2), beat_length=60000.0 / max(1.0, default_bpm), meter=meter, uninherited=True)]

    if constant_bpm:
        valid_ibis = ibis[valid_mask]
        med_period = float(np.median(valid_ibis))
        # Fit global beat line (t_k = origin + k * period) on consistent inlier beats
        rel = np.round((beats_ms - beats_ms[0]) / max(1.0, med_period))
        pred0 = beats_ms[0] + rel * med_period
        inliers = np.abs(beats_ms - pred0) <= 0.15 * med_period
        if int(np.sum(inliers)) >= 4 and len(np.unique(rel[inliers])) >= 4:
            k_in = rel[inliers]
            t_in = beats_ms[inliers]
            slope, intercept = np.polyfit(k_in, t_in, 1)
            if (60000.0 / max_bpm) <= slope <= (60000.0 / min_bpm):
                med_period = float(slope)
                base_offset = float(intercept)
            else:
                base_offset = float(beats_ms[0])
        else:
            base_offset = float(beats_ms[0])

        est_bpm = 60000.0 / max(1.0, med_period)
        # Snap near exact integer / half-integer BPMs to match clean studio tracks
        nearest_half = round(est_bpm * 2.0) / 2.0
        if abs(est_bpm - nearest_half) <= 0.06:
            est_bpm = float(nearest_half)
        beat_len = 60000.0 / max(min_bpm, min(max_bpm, est_bpm))

        # Shift forward cleanly to >= 0ms and align to first detected downbeat if close
        while base_offset < 0.0:
            base_offset += beat_len
        while base_offset >= beat_len:
            base_offset -= beat_len
        if db_ms is not None and len(db_ms) > 0:
            # Find integer beat index matching earliest downbeat within 25ms, preserving bar phase
            k_db = round((float(db_ms[0]) - base_offset) / beat_len)
            cand_db = base_offset + k_db * beat_len
            if cand_db >= 0.0 and abs(cand_db - float(db_ms[0])) <= 25.0:
                bar_len = float(meter) * beat_len
                k_bars = max(0, int(np.floor(cand_db / bar_len)))
                base_offset = max(0.0, cand_db - k_bars * bar_len)

        return [
            TimingPoint(
                time_ms=round(max(0.0, base_offset), 2),
                beat_length=round(beat_len, 6),
                meter=meter,
                uninherited=True,
            )
        ]

    bpms = np.where(valid_mask, 60000.0 / np.maximum(ibis, 1.0), np.nan)
    redlines: list[TimingPoint] = []
    n_ibi = len(bpms)

    def _window_median(start: int, count: int = 8) -> float | None:
        sub = bpms[start : min(n_ibi, start + count)]
        sub = sub[np.isfinite(sub)]
        return float(np.median(sub)) if len(sub) > 0 else None

    seg_start_idx = 0
    cur_bpm = _window_median(0, 8)
    if cur_bpm is None:
        finite = bpms[np.isfinite(bpms)]
        cur_bpm = float(np.median(finite)) if len(finite) > 0 else default_bpm

    init_offset = float(beats_ms[0])
    if db_ms is not None and len(db_ms) > 0:
        init_bl = 60000.0 / max(1.0, cur_bpm)
        bar_len = float(meter) * init_bl
        db0 = float(db_ms[0])
        k_db = round((db0 - init_offset) / init_bl)
        cand_db = init_offset + k_db * init_bl
        if abs(cand_db - db0) <= 25.0:
            k_bars = max(0, int(np.floor(db0 / bar_len)))
            init_offset = max(0.0, db0 - k_bars * bar_len)
        else:
            nearest_db = float(db_ms[np.argmin(np.abs(db_ms - init_offset))])
            if abs(nearest_db - init_offset) <= 25.0:
                init_offset = max(0.0, nearest_db)

    i = 1
    while i < n_ibi:
        local_med = _window_median(i, 4)
        if local_med is not None and abs(local_med - cur_bpm) >= bpm_change_threshold:
            ahead = bpms[i : min(n_ibi, i + 4)]
            ahead = ahead[np.isfinite(ahead)]
            if len(ahead) >= 3 and np.all(np.abs(ahead - cur_bpm) >= bpm_change_threshold * 0.8):
                new_bpm = float(np.median(ahead))
                if abs(new_bpm - cur_bpm) >= bpm_change_threshold:
                    start_t = init_offset if len(redlines) == 0 and seg_start_idx == 0 else float(beats_ms[seg_start_idx])
                    redlines.append(
                        TimingPoint(
                            time_ms=round(start_t, 2),
                            beat_length=round(60000.0 / cur_bpm, 6),
                            meter=meter,
                            uninherited=True,
                        )
                    )
                    seg_start_idx = i
                    cur_bpm = new_bpm
                    i += 3
                    continue
        i += 1

    last_t = init_offset if len(redlines) == 0 and seg_start_idx == 0 else float(beats_ms[seg_start_idx])
    redlines.append(
        TimingPoint(
            time_ms=round(last_t, 2),
            beat_length=round(60000.0 / cur_bpm, 6),
            meter=meter,
            uninherited=True,
        )
    )
    return redlines


def snap_timestamps_to_timing_points(
    timestamps_ms: np.ndarray | Sequence[int],
    timing_points: Sequence[TimingPoint] | None,
    snap_divisor: int = 4,
) -> np.ndarray:
    """Snap timestamps to active uninherited redline beat grids (supporting dynamic BPM changes)."""
    ts_in = np.unique(np.asarray(timestamps_ms, dtype=np.int32))
    if len(ts_in) == 0 or snap_divisor <= 0 or not timing_points:
        return ts_in

    redlines = sorted(
        (tp for tp in timing_points if tp.uninherited and tp.beat_length > 0),
        key=lambda tp: tp.time_ms,
    )
    if not redlines:
        return ts_in

    red_times = np.array([tp.time_ms for tp in redlines], dtype=np.float64)
    snapped: list[int] = []
    for t_val in ts_in:
        t_f = float(t_val)
        idx = max(0, int(np.searchsorted(red_times, t_f, side="right")) - 1)
        tp = redlines[idx]
        grid_ms = float(tp.beat_length) / float(snap_divisor)
        if grid_ms <= 0.0:
            t_snap = int(t_val)
        else:
            n_grid = round((t_f - tp.time_ms) / grid_ms)
            t_snap = max(0, int(round(tp.time_ms + n_grid * grid_ms)))
            if idx + 1 < len(redlines) and t_snap >= redlines[idx + 1].time_ms:
                next_tp = redlines[idx + 1]
                next_grid = float(next_tp.beat_length) / float(snap_divisor)
                n_next = max(0, round((t_f - next_tp.time_ms) / next_grid))
                t_snap = max(0, int(round(next_tp.time_ms + n_next * next_grid)))

        if not snapped or t_snap > snapped[-1]:
            snapped.append(t_snap)

    return np.unique(np.array(snapped, dtype=np.int32))


def compute_dt_beats(
    timestamps_ms: np.ndarray,
    timing_points: Sequence[TimingPoint] | None,
    fallback_bpm: float = 120.0,
    min_dt_sec: float = 0.005,
    max_dt_sec: float = 4.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-event dt_sec and multi-redline dt_beats from timestamps and timing points."""
    n = len(timestamps_ms)
    if n == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

    dt_sec = np.empty(n, dtype=np.float32)
    dt_sec[0] = float(np.clip(timestamps_ms[0] / 1000.0, min_dt_sec, 2.0))
    if n > 1:
        dt_sec[1:] = np.clip((timestamps_ms[1:] - timestamps_ms[:-1]).astype(np.float32) / 1000.0, min_dt_sec, max_dt_sec)

    redlines = sorted(
        (tp for tp in (timing_points or []) if tp.uninherited and tp.beat_length > 0),
        key=lambda tp: tp.time_ms,
    )
    if not redlines:
        local_bpms = np.full(n, max(1.0, float(fallback_bpm)), dtype=np.float32)
    else:
        red_times = np.array([tp.time_ms for tp in redlines], dtype=np.float64)
        red_bpms = np.array([60000.0 / tp.beat_length for tp in redlines], dtype=np.float32)
        idx = np.clip(np.searchsorted(red_times, timestamps_ms.astype(np.float64), side="right") - 1, 0, len(red_bpms) - 1)
        local_bpms = red_bpms[idx]

    dt_beats = dt_sec * (local_bpms / 60.0)
    return dt_sec, dt_beats


def _refine_peak_subframe(probs: np.ndarray, idx: int) -> float:
    """3-point parabolic sub-frame interpolation around a discrete local maximum."""
    if idx <= 0 or idx + 1 >= len(probs):
        return float(idx)
    p0 = float(probs[idx - 1])
    p1 = float(probs[idx])
    p2 = float(probs[idx + 1])
    denom = p0 - 2.0 * p1 + p2
    if abs(denom) <= 1e-8:
        return float(idx)
    delta = float(np.clip(0.5 * (p0 - p2) / denom, -0.5, 0.5))
    return float(idx) + delta


def apply_constant_scroll_compensation(
    timing_points: Sequence[TimingPoint],
    duration_ms: float | None = None,
) -> list[TimingPoint]:
    """Maintain 100% constant visual scroll speed across genuine multi-BPM redlines.

    - Single-BPM charts (or redlines within 0.5 BPM of dominant BPM): emits redline(s) with 0 greenlines.
    - Multi-BPM charts: computes duration-weighted dominant BPM (`BPM_dom`) and attaches a compensating
      inherited greenline (`SV_i = BPM_dom / BPM_i`) immediately at each redline where `|SV_i - 1| > 1e-3`.
    """
    redlines = sorted(
        (tp for tp in timing_points if tp.uninherited and tp.beat_length > 0),
        key=lambda tp: tp.time_ms,
    )
    if not redlines:
        return list(timing_points)

    # Deduplicate/collapse nearly identical consecutive redlines (< 0.5 BPM diff)
    bpms = [60000.0 / float(tp.beat_length) for tp in redlines]
    if len(redlines) == 1 or (max(bpms) - min(bpms)) <= 0.5:
        return list(redlines)

    # Duration-weighted dominant BPM
    end_ms = float(duration_ms) if (duration_ms is not None and duration_ms > redlines[-1].time_ms) else (redlines[-1].time_ms + 30_000.0)
    bpm_dur: dict[float, float] = {}
    for i, tp in enumerate(redlines):
        nxt = redlines[i + 1].time_ms if i + 1 < len(redlines) else end_ms
        seg_ms = max(0.0, float(nxt) - float(tp.time_ms))
        b_key = round(60000.0 / float(tp.beat_length), 2)
        bpm_dur[b_key] = bpm_dur.get(b_key, 0.0) + seg_ms
    dom_bpm = max(bpm_dur.items(), key=lambda kv: kv[1])[0] if bpm_dur else bpms[0]

    out: list[TimingPoint] = []
    for tp in redlines:
        out.append(tp)
        local_bpm = 60000.0 / float(tp.beat_length)
        sv_mult = max(0.1, min(10.0, float(dom_bpm) / max(1.0, local_bpm)))
        if abs(sv_mult - 1.0) > 1e-3:
            out.append(
                TimingPoint(
                    time_ms=round(float(tp.time_ms), 2),
                    beat_length=round(-100.0 / sv_mult, 6),
                    meter=int(tp.meter),
                    uninherited=False,
                )
            )
    return out


def strip_model_sv_points(
    timing_points: Sequence[TimingPoint],
    duration_ms: float | None = None,
    preserve_bpm_compensation: bool = True,
) -> list[TimingPoint]:
    """Strip all model-generated visual SV greenlines while optionally preserving multi-BPM constant scroll."""
    redlines = sorted(
        (tp for tp in timing_points if tp.uninherited and tp.beat_length > 0),
        key=lambda tp: tp.time_ms,
    )
    if not redlines:
        return []
    if preserve_bpm_compensation:
        return apply_constant_scroll_compensation(redlines, duration_ms=duration_ms)
    return redlines


def beats_to_smart_multi_timing_points(
    beat_times_sec: Sequence[float] | np.ndarray,
    downbeat_times_sec: Sequence[float] | np.ndarray | None = None,
    default_bpm: float = 120.0,
    bpm_change_threshold: float = 5.0,
    min_bpm: float = 40.0,
    max_bpm: float = 360.0,
    min_secondary_share: float = 0.10,
    duration_ms: float | None = None,
) -> tuple[list[TimingPoint], bool]:
    """v3 `smart_multi` timing resolver: constant-BPM single redline when steady, compensated multi-BPM when genuine.

    Returns `(timing_points, is_multi_bpm)`.
    """
    dyn = beats_to_timing_points(
        beat_times_sec=beat_times_sec,
        downbeat_times_sec=downbeat_times_sec,
        default_bpm=default_bpm,
        bpm_change_threshold=bpm_change_threshold,
        min_bpm=min_bpm,
        max_bpm=max_bpm,
        constant_bpm=False,
    )
    redlines = [tp for tp in dyn if tp.uninherited and tp.beat_length > 0]
    if len(redlines) <= 1:
        const_tps = beats_to_timing_points(
            beat_times_sec=beat_times_sec,
            downbeat_times_sec=downbeat_times_sec,
            default_bpm=default_bpm,
            min_bpm=min_bpm,
            max_bpm=max_bpm,
            constant_bpm=True,
        )
        return const_tps, False

    # Check if secondary BPM segments cover >= min_secondary_share and differ by >= 4%
    beats_arr = np.asarray(beat_times_sec, dtype=np.float64)
    end_ms = float(duration_ms) if duration_ms is not None else (
        (float(np.max(beats_arr)) * 1000.0 + 2000.0) if beats_arr.size > 0 else (redlines[-1].time_ms + 30_000.0)
    )
    total_dur = max(1.0, end_ms - float(redlines[0].time_ms))
    bpm_dur: dict[int, float] = {}
    for i, tp in enumerate(redlines):
        nxt = redlines[i + 1].time_ms if i + 1 < len(redlines) else end_ms
        b_round = int(round(60000.0 / float(tp.beat_length)))
        bpm_dur[b_round] = bpm_dur.get(b_round, 0.0) + max(0.0, float(nxt) - float(tp.time_ms))
    dom_b, dom_d = max(bpm_dur.items(), key=lambda kv: kv[1])
    sec_d = sum(d for b, d in bpm_dur.items() if abs(b - dom_b) / max(1.0, float(dom_b)) >= 0.035)

    if (sec_d / total_dur) < float(min_secondary_share):
        const_tps = beats_to_timing_points(
            beat_times_sec=beat_times_sec,
            downbeat_times_sec=downbeat_times_sec,
            default_bpm=default_bpm,
            min_bpm=min_bpm,
            max_bpm=max_bpm,
            constant_bpm=True,
        )
        return const_tps, False

    compensated = apply_constant_scroll_compensation(redlines, duration_ms=end_ms)
    return compensated, True


def estimate_timing_from_logits(
    beat_logits: torch.Tensor | np.ndarray,
    downbeat_logits: torch.Tensor | None = None,
    fps: float = 100.0,
    beat_threshold: float = 0.35,
    downbeat_threshold: float = 0.35,
    min_bpm: float = 40.0,
    max_bpm: float = 360.0,
    constant_bpm: bool = False,
    bpm_change_threshold: float = 4.0,
) -> list[TimingPoint]:
    """Estimate TimingPoints directly from Stage A beat_logits and downbeat_logits with sub-frame parabolic refinement."""
    b_probs = (
        torch.sigmoid(beat_logits.float()).detach().cpu().numpy()
        if isinstance(beat_logits, torch.Tensor)
        else 1.0 / (1.0 + np.exp(-np.asarray(beat_logits, dtype=np.float32)))
    )
    min_gap = max(1, int(round(fps * 60.0 / max_bpm * 0.85)))
    beat_frames = _extract_1d_peaks(b_probs, threshold=beat_threshold, min_gap_frames=min_gap)
    beat_sec = np.array([_refine_peak_subframe(b_probs, f) for f in beat_frames], dtype=np.float64) / float(fps)

    downbeat_sec: np.ndarray | None = None
    if downbeat_logits is not None:
        db_probs = (
            torch.sigmoid(downbeat_logits.float()).detach().cpu().numpy()
            if isinstance(downbeat_logits, torch.Tensor)
            else 1.0 / (1.0 + np.exp(-np.asarray(downbeat_logits, dtype=np.float32)))
        )
        db_gap = max(1, int(round(fps * 0.6)))
        db_frames = _extract_1d_peaks(db_probs, threshold=downbeat_threshold, min_gap_frames=db_gap)
        downbeat_sec = np.array([_refine_peak_subframe(db_probs, f) for f in db_frames], dtype=np.float64) / float(fps)

    return beats_to_timing_points(
        beat_times_sec=beat_sec,
        downbeat_times_sec=downbeat_sec,
        min_bpm=min_bpm,
        max_bpm=max_bpm,
        bpm_change_threshold=bpm_change_threshold,
        constant_bpm=constant_bpm,
    )


def _compute_onset_flux_100hz(wav: np.ndarray, sr: int) -> tuple[np.ndarray, float]:
    """Compute positive z-scored ~100 Hz spectral flux onset envelope from mono waveform."""
    w = np.asarray(wav, dtype=np.float32).reshape(-1)
    hop = max(1, int(round(float(sr) / 100.0)))
    fps = float(sr) / float(hop)
    n_fft = 1024 if sr >= 16000 else 512
    if w.size < n_fft + hop * 16:
        return np.zeros(0, dtype=np.float32), fps
    n_frames = (w.size - n_fft) // hop
    frames = np.lib.stride_tricks.as_strided(
        w,
        shape=(n_frames, n_fft),
        strides=(w.strides[0] * hop, w.strides[0]),
    )
    win = np.hanning(n_fft).astype(np.float32)
    mag = np.abs(np.fft.rfft(frames * win[None, :], axis=-1))
    log_mag = np.log1p(mag)
    flux = np.maximum(0.0, np.diff(log_mag, axis=0)).mean(axis=-1)
    flux = np.concatenate([np.zeros(1, dtype=np.float32), flux.astype(np.float32)])
    std = float(flux.std())
    if std < 1e-6:
        return np.zeros_like(flux), fps
    flux_pos = np.maximum(0.0, (flux - float(flux.mean())) / std).astype(np.float32)
    return flux_pos, fps


def _eval_bpm_comb_curve(
    flux_pos: np.ndarray,
    t_ms: np.ndarray,
    bpm: float,
    half_win_ms: int = 5,
) -> tuple[float, float, np.ndarray]:
    """Vectorized 1ms-resolution phase-binned comb alignment curve for candidate `bpm`."""
    bl = 60000.0 / float(bpm)
    n_bins = max(16, int(round(bl)))
    ph = np.mod(t_ms, bl)
    b_idx = np.clip(np.floor(ph * (float(n_bins) / bl)).astype(np.int64), 0, n_bins - 1)
    sum_f = np.bincount(b_idx, weights=flux_pos, minlength=n_bins).astype(np.float64)
    cnt_f = np.bincount(b_idx, minlength=n_bins).astype(np.float64)

    hw = max(1, int(half_win_ms))
    # Circular window sum over [-hw, +hw] ms via prefix sums (O(n_bins))
    k_len = 2 * hw + 1
    pad_s = np.concatenate([sum_f[-hw:], sum_f, sum_f[:hw]])
    pad_c = np.concatenate([cnt_f[-hw:], cnt_f, cnt_f[:hw]])
    cs_s = np.concatenate([[0.0], np.cumsum(pad_s)])
    cs_c = np.concatenate([[0.0], np.cumsum(pad_c)])
    win_s = cs_s[k_len:] - cs_s[:-k_len]
    win_c = cs_c[k_len:] - cs_c[:-k_len]
    curve = win_s / np.maximum(win_c, 1.0)
    best_i = int(np.argmax(curve))
    best_off = float(best_i) * (bl / float(n_bins))
    return float(curve[best_i]), best_off, curve


def _eval_timing_points_comb(
    flux_pos: np.ndarray,
    fps: float,
    timing_points: Sequence[TimingPoint],
    dur_ms: float,
) -> float:
    """Measure average onset flux alignment along an existing redline sequence."""
    redlines = sorted(
        (tp for tp in timing_points if tp.uninherited and tp.beat_length > 0),
        key=lambda tp: tp.time_ms,
    )
    if not redlines or flux_pos.size == 0:
        return 0.0
    beat_times_ms: list[float] = []
    for i, tp in enumerate(redlines):
        t0 = max(0.0, float(tp.time_ms))
        t1 = float(redlines[i + 1].time_ms) if i + 1 < len(redlines) else dur_ms
        bl = float(tp.beat_length)
        if t1 <= t0 or bl <= 50.0:
            continue
        k_n = int((t1 - t0) / bl) + 1
        if k_n > 0:
            beat_times_ms.extend((t0 + np.arange(k_n, dtype=np.float64) * bl).tolist())
    if not beat_times_ms:
        return 0.0
    bt = np.asarray(beat_times_ms, dtype=np.float64)
    bt = bt[(bt >= 0.0) & (bt <= dur_ms)]
    if bt.size == 0:
        return 0.0
    idx = np.clip(np.round(bt * (fps / 1000.0)).astype(np.int64), 0, flux_pos.size - 1)
    return float(flux_pos[idx].mean())


def _circ_phase_dist_ms(a: float, b: float, period: float) -> float:
    d = abs(a - b) % period
    return min(d, period - d)


def verify_timing_with_acoustic_comb(
    wav: np.ndarray,
    sr: int,
    timing_points: Sequence[TimingPoint],
    is_multi: bool,
    *,
    min_bpm: float = 65.0,
    max_bpm: float = 280.0,
) -> tuple[list[TimingPoint], bool, dict[str, float | bool | str]]:
    """Verify Beat-This! redlines against global audio onset flux to eliminate high-BPM harmonic aliasing.

    High-BPM rhythm-game tracks (e.g. 200-260 BPM) often cause Beat-This! to jump between 1/2x,
    2/3x, and 2x harmonics (e.g. 105 / 140 / 150 / 420 BPM on a constant 210 BPM track), triggering
    false multi-BPM splits. This fast (<150ms) acoustic onset-comb verifier checks whether a single
    phase-locked BPM explains all active song quarters cleanly while leaving genuine multi-BPM songs
    and true half-time ballads completely intact.
    """
    tps_list = list(timing_points)
    meta: dict[str, float | bool | str] = {"corrected": False, "reason": "kept_original"}
    if not tps_list:
        return tps_list, is_multi, meta

    flux_pos, fps = _compute_onset_flux_100hz(wav, sr)
    dur_ms = (float(flux_pos.size) / max(1.0, fps)) * 1000.0
    if flux_pos.size < 800 or float(flux_pos.max()) <= 0.0:
        return tps_list, is_multi, meta

    t_ms = np.arange(flux_pos.size, dtype=np.float64) * (1000.0 / fps)

    # 1. Gather candidate BPMs from: (a) Beat-This redline harmonic family, (b) FFT onset autocorrelation
    cand_set: set[float] = set()
    bt_redlines = [tp for tp in tps_list if tp.uninherited and tp.beat_length > 0]
    bt_bpms = [60000.0 / float(tp.beat_length) for tp in bt_redlines]
    for b in bt_bpms:
        for mult in (0.5, 2.0 / 3.0, 0.75, 1.0, 4.0 / 3.0, 1.5, 2.0):
            bm = b * mult
            if min_bpm <= bm <= max_bpm:
                cand_set.add(round(bm, 2))
                if abs(bm - round(bm)) <= 1.2:
                    cand_set.add(float(round(bm)))

    # FFT autocorrelation peaks (phase-invariant across full song, catches any fractional BPM!)
    n_ac = 1 << int(np.ceil(np.log2(max(2, flux_pos.size * 2))))
    spec = np.fft.rfft(flux_pos.astype(np.float64), n=n_ac)
    ac = np.fft.irfft(spec * np.conj(spec), n=n_ac)[: flux_pos.size]
    lag_min = max(2, int(np.floor(fps * 60.0 / max_bpm)))
    lag_max = min(flux_pos.size // 2, int(np.ceil(fps * 60.0 / min_bpm)))
    if lag_max > lag_min + 2:
        ac_seg = ac[lag_min : lag_max + 1]
        # Local maxima of autocorrelation
        loc_max = [
            i for i in range(1, ac_seg.size - 1)
            if ac_seg[i] >= ac_seg[i - 1] and ac_seg[i] >= ac_seg[i + 1]
        ]
        loc_max.sort(key=lambda i: float(ac_seg[i]), reverse=True)
        for idx_l in loc_max[:8]:
            # Parabolic sub-frame lag interpolation
            y0, y1, y2 = float(ac_seg[idx_l - 1]), float(ac_seg[idx_l]), float(ac_seg[idx_l + 1])
            denom = y0 - 2.0 * y1 + y2
            delta = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5)) if abs(denom) > 1e-9 else 0.0
            lag_f = float(lag_min + idx_l) + delta
            if lag_f > 1.0:
                b_ac = 60.0 * fps / lag_f
                for mult in (0.5, 1.0, 2.0):
                    bm = b_ac * mult
                    if min_bpm <= bm <= max_bpm:
                        cand_set.add(round(bm, 2))
                        cand_set.add(float(round(bm)))

    if not cand_set:
        return tps_list, is_multi, meta

    # 2. Score coarse candidates and refine around top-5 peaks (0.04 BPM step -> catches fractional BPMs!)
    scored_coarse: list[tuple[float, float, float]] = []
    for b in sorted(cand_set):
        sc, off, _ = _eval_bpm_comb_curve(flux_pos, t_ms, b, half_win_ms=6)
        scored_coarse.append((sc, b, off))
    scored_coarse.sort(key=lambda x: x[0], reverse=True)

    refined_pool: dict[float, tuple[float, float, np.ndarray]] = {}
    top_centers: list[float] = []
    for _, b0, _ in scored_coarse:
        if all(abs(b0 - c) >= 1.5 for c in top_centers):
            top_centers.append(b0)
        if len(top_centers) >= 5:
            break

    for b0 in top_centers:
        # Fine local sweep +-0.40 BPM (step 0.04) + exact integer neighbor
        grid = list(np.round(np.arange(max(min_bpm, b0 - 0.40), min(max_bpm, b0 + 0.401), 0.04), 3))
        b_int = float(round(b0))
        if min_bpm <= b_int <= max_bpm:
            grid.append(b_int)
        for b in set(grid):
            if b not in refined_pool:
                refined_pool[b] = _eval_bpm_comb_curve(flux_pos, t_ms, b, half_win_ms=5)

    best_bpm, (best_sc, best_off, best_curve) = max(refined_pool.items(), key=lambda kv: kv[1][0])

    # 3. Octave / half-time disambiguation:
    # If best_bpm < 130 and 2*best_bpm <= max_bpm has strong odd-beat punch (odd/even >= 0.72),
    # promote half-time (e.g. 105) to the true double-time rhythm-game beat (e.g. 210)!
    if best_bpm < 130.0 and (best_bpm * 2.0) <= max_bpm:
        n_b = best_curve.size
        bl_cur = 60000.0 / best_bpm
        even_i = int(round(best_off * (float(n_b) / bl_cur))) % n_b
        odd_i = (even_i + n_b // 2) % n_b
        odd_ratio = float(best_curve[odd_i]) / max(1e-4, float(best_curve[even_i]))
        if odd_ratio >= 0.72:
            b2_center = best_bpm * 2.0
            b2_cands = [round(b2_center + d, 3) for d in np.arange(-0.12, 0.121, 0.02)]
            if min_bpm <= round(b2_center) <= max_bpm:
                b2_cands.append(float(round(b2_center)))
            b2_best_sc, b2_best_b, b2_best_off, b2_best_curve = -1e9, b2_center, best_off, best_curve
            for b2 in set(b2_cands):
                if min_bpm <= b2 <= max_bpm:
                    s2, o2, c2 = _eval_bpm_comb_curve(flux_pos, t_ms, b2, half_win_ms=5)
                    if s2 > b2_best_sc:
                        b2_best_sc, b2_best_b, b2_best_off, b2_best_curve = s2, b2, o2, c2
            if b2_best_sc >= best_sc * 0.85:
                best_bpm, best_sc, best_off, best_curve = b2_best_b, b2_best_sc, b2_best_off, b2_best_curve
                meta["octave_promoted"] = True
                meta["odd_beat_ratio"] = round(odd_ratio, 3)

    # 4. Clean integer BPM snap when exact integer holds >= 95% of full-song comb alignment
    if abs(best_bpm - round(best_bpm)) <= 0.12:
        b_int = float(round(best_bpm))
        if min_bpm <= b_int <= max_bpm:
            s_int, o_int, c_int = _eval_bpm_comb_curve(flux_pos, t_ms, b_int, half_win_ms=5)
            if s_int >= best_sc * 0.95:
                best_bpm, best_sc, best_off, best_curve = b_int, s_int, o_int, c_int

    # 5. Prominence check against non-harmonic neighbor BPMs (+-1.5, +-2.5 BPM)
    nbr_scores = [
        _eval_bpm_comb_curve(flux_pos, t_ms, b_n, half_win_ms=5)[0]
        for b_n in (best_bpm - 2.5, best_bpm - 1.5, best_bpm + 1.5, best_bpm + 2.5)
        if min_bpm <= b_n <= max_bpm
    ]
    nbr_med = float(np.median(nbr_scores)) if nbr_scores else 0.5
    prominence = best_sc / max(1e-4, nbr_med)

    # 6. 4-quarter cross-song phase-lock check (protects genuine multi-BPM songs!)
    n_q = 4
    q_len = flux_pos.size // n_q
    global_mean = float(flux_pos.mean())
    bl_best = 60000.0 / best_bpm
    active_q = 0
    locked_q = 0
    for qi in range(n_q):
        s_i = qi * q_len
        e_i = flux_pos.size if qi == n_q - 1 else (qi + 1) * q_len
        qf = flux_pos[s_i:e_i]
        qt = t_ms[s_i:e_i]
        if qf.size < 100 or float(qf.mean()) < 0.35 * global_mean:
            continue
        active_q += 1
        q_sc, q_off, q_curve = _eval_bpm_comb_curve(qf, qt, best_bpm, half_win_ms=5)
        q_idx_glob = int(round(best_off * (float(q_curve.size) / bl_best))) % q_curve.size
        q_sc_glob = float(q_curve[q_idx_glob])
        if q_sc_glob >= 0.85 and _circ_phase_dist_ms(q_off, best_off, bl_best) <= 18.0:
            locked_q += 1
    locked_ratio = float(locked_q) / float(max(1, active_q))

    bt_score = _eval_timing_points_comb(flux_pos, fps, tps_list, dur_ms)
    meta.update(
        {
            "comb_bpm": round(best_bpm, 2),
            "comb_offset_ms": round(best_off, 1),
            "comb_score": round(best_sc, 3),
            "bt_score": round(bt_score, 3),
            "prominence": round(prominence, 2),
            "locked_quarters": f"{locked_q}/{active_q}",
        }
    )

    strong_global_const = (
        best_sc >= 1.25
        and prominence >= 2.0
        and active_q >= 2
        and locked_ratio >= 0.75
    )
    if not strong_global_const:
        return tps_list, is_multi, meta

    should_override = False
    reason = "kept_original"
    if is_multi and best_sc >= bt_score * 0.92:
        should_override = True
        reason = "collapsed_false_multi_bpm_harmonics"
    elif not is_multi and bt_bpms:
        b_bt = bt_bpms[0]
        # Octave correction (e.g. beat_this locked onto 105 instead of 210)
        if b_bt < 130.0 and abs(best_bpm - 2.0 * b_bt) <= 2.0 and meta.get("octave_promoted"):
            should_override = True
            reason = "promoted_halftime_to_doubletime"
        # Beat-This missed the beat grid completely while global comb is razor-sharp
        elif abs(best_bpm - b_bt) >= 2.5 and best_sc >= max(1.35, bt_score * 1.40) and prominence >= 2.5:
            should_override = True
            reason = "corrected_wrong_single_bpm"

    if not should_override:
        return tps_list, is_multi, meta

    refined_tp = [
        TimingPoint(
            time_ms=round(float(best_off), 2),
            beat_length=round(60000.0 / float(best_bpm), 6),
            meter=4,
            uninherited=True,
        )
    ]
    meta["corrected"] = True
    meta["reason"] = reason
    return refined_tp, False, meta
