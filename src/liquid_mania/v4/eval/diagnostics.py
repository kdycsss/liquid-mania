"""Layer-A decoupled offline diagnostics for Liquid-Mania v4 (14 Core + 5 Advisory metrics).

Zero training gradients, zero Node.js / MMA runtime dependency, zero v4.model / ncps / beat_this.
Official osu!mania SR is computed strictly when osu_text is not None and optional rosu-pp-py>=3.0
is installed (probed via is_rosu_pp_available()).
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import math
from typing import Sequence

import numpy as np
from scipy.stats import spearmanr

from liquid_mania.protocol.sunny_rebirth import analyze_sunny_rebirth
from liquid_mania.v4.audio_ssm import (
    AudioSSMResult,
    SharedSpectralFeatures,
    compute_audio_ssm,
    extract_shared_100hz_features,
)
from liquid_mania.v4.eval.audio_salience import compute_audio_salience
from liquid_mania.v4.eval.schema import AudioSalience, EvalChart, OfflineDiagnostics
from liquid_mania.v4.timing.interface import BeatGrid


def is_rosu_pp_available() -> bool:
    """Probe whether optional rosu-pp-py (>=3.0.0) package is installed."""
    return importlib.util.find_spec("rosu_pp_py") is not None


def _compute_optional_rosu_sr(osu_text: str | None) -> float | None:
    if osu_text is None or not is_rosu_pp_available():
        return None
    import rosu_pp_py  # type: ignore[import-not-found]

    bm = rosu_pp_py.Beatmap(content=osu_text)
    attrs = rosu_pp_py.Difficulty().calculate(bm)
    val = float(attrs.stars)
    return val if math.isfinite(val) else 0.0


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or y.size < 2 or x.size != y.size:
        return 0.0
    if float(np.ptp(x)) <= 1e-12 or float(np.ptp(y)) <= 1e-12:
        return 0.0
    res = spearmanr(x, y)
    rho = float(res.statistic)
    if not math.isfinite(rho):
        return 0.0
    return float(np.clip(rho, -1.0, 1.0))


@dataclass(frozen=True)
class _GroupedRows:
    times_ms: np.ndarray            # (R,) float64
    lane_masks: np.ndarray          # (R,) uint8 bitmask of active lanes (bit 0..3)
    lanes_per_row: tuple[tuple[int, ...], ...]
    chord_sizes: np.ndarray         # (R,) int32
    lane_centroids: np.ndarray      # (R,) float64
    has_accent_hs: np.ndarray       # (R,) bool


def _extract_valid_notes(
    chart: EvalChart,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Drop start_ms < 0.0 notes and sort deterministically by (start_ms, lane, end_ms)."""
    s = np.asarray(chart.start_ms, dtype=np.float64)
    e = np.asarray(chart.end_ms, dtype=np.float64)
    l = np.asarray(chart.lane, dtype=np.uint8)
    is_ln = np.asarray(chart.is_ln, dtype=bool)
    hs = np.asarray(chart.hitsound, dtype=np.uint8)
    vol = np.asarray(chart.volume, dtype=np.uint8)

    if s.size == 0:
        return s, e, l, is_ln, hs, vol

    keep = np.isfinite(s) & (s >= 0.0)
    if not np.any(keep):
        return (
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.uint8),
            np.zeros(0, dtype=bool),
            np.zeros(0, dtype=np.uint8),
            np.zeros(0, dtype=np.uint8),
        )

    s = s[keep]
    e_k = e[keep]
    e = np.where(np.isfinite(e_k), np.maximum(e_k, s), s)
    l = l[keep]
    is_ln = is_ln[keep]
    hs = hs[keep]
    vol = vol[keep]

    order = np.lexsort((e, l, s))
    return s[order], e[order], l[order], is_ln[order], hs[order], vol[order]


def _group_rows_2ms(
    start_ms: np.ndarray,
    lane: np.ndarray,
    hitsound: np.ndarray,
) -> _GroupedRows:
    """Anchor-group sorted notes within <= 2.0 ms into deduplicated 4K chord rows."""
    m = start_ms.size
    if m == 0:
        return _GroupedRows(
            times_ms=np.zeros(0, dtype=np.float64),
            lane_masks=np.zeros(0, dtype=np.uint8),
            lanes_per_row=(),
            chord_sizes=np.zeros(0, dtype=np.int32),
            lane_centroids=np.zeros(0, dtype=np.float64),
            has_accent_hs=np.zeros(0, dtype=bool),
        )

    r_times: list[float] = []
    r_masks: list[int] = []
    r_lanes: list[tuple[int, ...]] = []
    r_chords: list[int] = []
    r_centroids: list[float] = []
    r_accent: list[bool] = []

    anchor = float(start_ms[0])
    cur_lanes = {int(lane[0]) & 0x3}
    cur_hs = int(hitsound[0])

    def _flush() -> None:
        sorted_l = tuple(sorted(cur_lanes))
        mask = 0
        for ln_i in sorted_l:
            mask |= 1 << ln_i
        r_times.append(anchor)
        r_masks.append(mask)
        r_lanes.append(sorted_l)
        r_chords.append(len(sorted_l))
        r_centroids.append(float(sum(sorted_l)) / float(len(sorted_l)))
        r_accent.append((cur_hs & 0x0E) != 0)

    for idx in range(1, m):
        t = float(start_ms[idx])
        if (t - anchor) <= 2.0:
            cur_lanes.add(int(lane[idx]) & 0x3)
            cur_hs |= int(hitsound[idx])
        else:
            _flush()
            anchor = t
            cur_lanes = {int(lane[idx]) & 0x3}
            cur_hs = int(hitsound[idx])
    _flush()

    return _GroupedRows(
        times_ms=np.array(r_times, dtype=np.float64),
        lane_masks=np.array(r_masks, dtype=np.uint8),
        lanes_per_row=tuple(r_lanes),
        chord_sizes=np.array(r_chords, dtype=np.int32),
        lane_centroids=np.array(r_centroids, dtype=np.float64),
        has_accent_hs=np.array(r_accent, dtype=bool),
    )


def _compute_pr_corr_from_rows(rows: _GroupedRows, salience: AudioSalience) -> float:
    """Compute Pitch Relevance Spearman correlation (bit-identical between cold and cached AudioSalience)."""
    r_count = rows.times_ms.size
    if r_count < 10 or salience.times_ms.size == 0:
        return 0.0

    t_frames = salience.times_ms
    pitch_hz = salience.melody_pitch_hz
    active = salience.active_mask
    hi_flux = salience.band_flux[:, 2].astype(np.float64) + salience.band_flux[:, 3].astype(np.float64)
    sal_vals = salience.salience.astype(np.float64)

    left_idx = np.searchsorted(t_frames, rows.times_ms - 18.0, side="left")
    right_idx = np.searchsorted(t_frames, rows.times_ms + 18.0, side="right")

    qual_centroids: list[float] = []
    qual_log2_pitch: list[float] = []

    for i in range(r_count):
        i0 = int(left_idx[i])
        i1 = int(right_idx[i])
        if i1 <= i0:
            continue
        best_j = -1
        best_hi = -1.0
        best_sal = -1.0
        for j in range(i0, i1):
            if active[j] and float(pitch_hz[j]) > 65.5:
                hf = float(hi_flux[j])
                sv = float(sal_vals[j])
                if best_j < 0 or hf > best_hi or (hf == best_hi and sv > best_sal):
                    best_j = j
                    best_hi = hf
                    best_sal = sv
        if best_j >= 0:
            qual_centroids.append(float(rows.lane_centroids[i]))
            qual_log2_pitch.append(math.log2(float(pitch_hz[best_j])))

    if len(qual_centroids) < 10:
        return 0.0

    d_lane = np.diff(np.array(qual_centroids, dtype=np.float64))
    d_pitch = np.diff(np.array(qual_log2_pitch, dtype=np.float64))
    return _safe_spearman(d_lane, d_pitch)


def compute_pr_corr_from_chart_and_salience(chart: EvalChart, salience: AudioSalience) -> float:
    """Public helper used by build_audio_sidecar.py & diagnostics.py (zero sunny_rebirth)."""
    start_ms, _, lane, _, hitsound, _ = _extract_valid_notes(chart)
    rows = _group_rows_2ms(start_ms, lane, hitsound)
    return _compute_pr_corr_from_rows(rows, salience)


def _active_segments_ms(times_ms: np.ndarray, active_mask: np.ndarray) -> list[tuple[float, float]]:
    """Extract contiguous active_mask == True intervals [(t_start_ms, t_end_ms), ...]."""
    n = active_mask.size
    if n == 0 or not np.any(active_mask):
        return []
    dt_ms = float(times_ms[1] - times_ms[0]) if n > 1 else 10.0
    padded = np.concatenate(([False], active_mask, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1) - 1
    segs: list[tuple[float, float]] = []
    for s_i, e_i in zip(starts, ends):
        t0 = float(times_ms[int(s_i)])
        t1 = float(times_ms[int(e_i)]) + dt_ms
        if t1 > t0:
            segs.append((t0, t1))
    return segs


def _compute_active_gaps(
    rows: _GroupedRows,
    salience: AudioSalience,
    beat_grid: BeatGrid,
) -> tuple[float, float]:
    """Return (max_active_gap_beats [interior], boundary_uncovered_beats [intro/outro])."""
    segs = _active_segments_ms(salience.times_ms, salience.active_mask)
    if not segs:
        return 0.0, 0.0

    r_times = rows.times_ms
    if r_times.size == 0:
        longest = max(
            max(0.0, float(beat_grid.ms_to_beat(t1) - beat_grid.ms_to_beat(t0)))
            for t0, t1 in segs
        )
        return 0.0, float(longest)

    first_ms = float(r_times[0])
    last_ms = float(r_times[-1])

    # Boundary uncovered beats strictly outside [first_ms, last_ms]
    max_boundary = 0.0
    for t0, t1 in segs:
        # Intro portion: [t0, min(t1, first_ms)]
        if t0 < first_ms:
            b_end = min(t1, first_ms)
            if b_end > t0:
                gap_b = max(0.0, float(beat_grid.ms_to_beat(b_end) - beat_grid.ms_to_beat(t0)))
                if gap_b > max_boundary:
                    max_boundary = gap_b
        # Outro portion: [max(t0, last_ms), t1]
        if t1 > last_ms:
            b_start = max(t0, last_ms)
            if t1 > b_start:
                gap_b = max(0.0, float(beat_grid.ms_to_beat(t1) - beat_grid.ms_to_beat(b_start)))
                if gap_b > max_boundary:
                    max_boundary = gap_b

    # Interior active gap strictly inside [first_ms, last_ms]
    if r_times.size < 2:
        return 0.0, float(max_boundary)

    max_interior = 0.0
    for t0, t1 in segs:
        a = max(t0, first_ms)
        b = min(t1, last_ms)
        if b <= a:
            continue
        i0 = int(np.searchsorted(r_times, a, side="left"))
        i1 = int(np.searchsorted(r_times, b, side="right"))
        if i1 <= i0:
            gap_b = max(0.0, float(beat_grid.ms_to_beat(b) - beat_grid.ms_to_beat(a)))
            if gap_b > max_interior:
                max_interior = gap_b
        else:
            prev_t = a
            for r_i in range(i0, i1):
                cur_t = float(r_times[r_i])
                if cur_t > prev_t:
                    gap_b = max(0.0, float(beat_grid.ms_to_beat(cur_t) - beat_grid.ms_to_beat(prev_t)))
                    if gap_b > max_interior:
                        max_interior = gap_b
                prev_t = cur_t
            if b > prev_t:
                gap_b = max(0.0, float(beat_grid.ms_to_beat(b) - beat_grid.ms_to_beat(prev_t)))
                if gap_b > max_interior:
                    max_interior = gap_b

    return float(max_interior), float(max_boundary)


def _local_beat_ms_array(beat_grid: BeatGrid, times_ms: np.ndarray) -> np.ndarray:
    """Look up active RedLine.beat_length_ms at each timestamp."""
    if times_ms.size == 0:
        return np.zeros(0, dtype=np.float64)
    rl_t = np.array([rl.time_ms for rl in beat_grid.red_lines], dtype=np.float64)
    rl_bl = np.array([rl.beat_length_ms for rl in beat_grid.red_lines], dtype=np.float64)
    idx = np.searchsorted(rl_t, times_ms, side="right") - 1
    np.maximum(idx, 0, out=idx)
    return rl_bl[idx]


def _compute_anchor_excess_ratio(rows: _GroupedRows) -> float:
    """Fraction of unique rows participating in excess same-lane jack or alternating-anchor runs."""
    r_count = rows.times_ms.size
    if r_count == 0:
        return 0.0

    # Collect (row_idx, time_ms) per lane
    lane_hits: list[list[tuple[int, float]]] = [[], [], [], []]
    for i, lanes in enumerate(rows.lanes_per_row):
        t = float(rows.times_ms[i])
        for ln in lanes:
            lane_hits[ln].append((i, t))

    chords = rows.chord_sizes.astype(np.float64)
    flagged: set[int] = set()

    for ln in range(4):
        hits = lane_hits[ln]
        if len(hits) < 3:
            continue

        # 1) Consecutive-row jacks (row_gap == 1 and dt <= 250 ms)
        run: list[int] = [hits[0][0]]
        for k in range(1, len(hits)):
            prev_i, prev_t = hits[k - 1]
            cur_i, cur_t = hits[k]
            if (cur_i - prev_i) == 1 and (cur_t - prev_t) <= 250.0:
                run.append(cur_i)
            else:
                if len(run) >= 3:
                    mid = run[len(run) // 2]
                    dens = float(np.mean(chords[max(0, mid - 4) : min(r_count, mid + 4)]))
                    thresh = 4 if dens >= 1.5 else 2
                    if len(run) > thresh:
                        flagged.update(run)
                run = [cur_i]
        if len(run) >= 3:
            mid = run[len(run) // 2]
            dens = float(np.mean(chords[max(0, mid - 4) : min(r_count, mid + 4)]))
            thresh = 4 if dens >= 1.5 else 2
            if len(run) > thresh:
                flagged.update(run)

        # 2) Alternating anchors (row_gap == 2 and dt <= 250 ms), excluding symmetric 2-lane trills
        alt_run: list[int] = [hits[0][0]]

        def _check_alt(arun: list[int]) -> None:
            if len(arun) <= 5:
                return
            # Check intervening rows (r + 1 for r in arun[:-1]) for fixed 2-lane trill exclusion
            intervening_masks = {int(rows.lane_masks[idx + 1]) for idx in arun[:-1]}
            if len(intervening_masks) == 1:
                only_mask = next(iter(intervening_masks))
                # Symmetric 2-lane trill (single fixed non-anchor lane on every odd step) -> excluded!
                if only_mask != 0 and (only_mask & (1 << ln)) == 0 and (only_mask & (only_mask - 1)) == 0:
                    return
            flagged.update(arun)

        for k in range(1, len(hits)):
            prev_i, prev_t = hits[k - 1]
            cur_i, cur_t = hits[k]
            if (cur_i - prev_i) == 2 and (cur_t - prev_t) <= 250.0:
                alt_run.append(cur_i)
            else:
                _check_alt(alt_run)
                alt_run = [cur_i]
        _check_alt(alt_run)

    return float(len(flagged)) / float(r_count)


def _compute_illegal_snap_flip_rate(rows: _GroupedRows, beat_grid: BeatGrid) -> float:
    """Contiguous 0.5-beat window flip rate between strictly disjoint 1/6 and 1/8 grids."""
    r_count = rows.times_ms.size
    if r_count == 0:
        return 0.0

    local_bls = _local_beat_ms_array(beat_grid, rows.times_ms)
    beats = beat_grid.ms_to_beat(rows.times_ms)

    win_flags: dict[int, int] = {}  # bit 1 = has 1/6, bit 2 = has 1/8
    for i in range(r_count):
        bl = float(local_bls[i])
        tol_ms = min(6.0, 0.018 * bl)
        half_beat_ms = 0.5 * bl
        b2 = float(beats[i]) * 2.0
        w = int(math.floor(b2 + 1e-9))
        frac = b2 - float(w)
        if frac < 0.0:
            frac = 0.0

        # Exclude shared 0.0 & 0.5-beat positions
        dist_shared = min(frac, 1.0 - frac) * half_beat_ms
        if dist_shared <= tol_ms:
            continue

        dist_6 = min(abs(frac - (1.0 / 3.0)), abs(frac - (2.0 / 3.0))) * half_beat_ms
        dist_8 = min(abs(frac - 0.25), abs(frac - 0.50), abs(frac - 0.75)) * half_beat_ms
        if dist_6 <= tol_ms and dist_6 < dist_8:
            win_flags[w] = win_flags.get(w, 0) | 1
        elif dist_8 <= tol_ms and dist_8 < dist_6:
            win_flags[w] = win_flags.get(w, 0) | 2

    classified: dict[int, int] = {w: f for w, f in win_flags.items() if f in (1, 2)}
    if len(classified) < 2:
        return 0.0

    contiguous_pairs = 0
    flips = 0
    for w, cls_w in classified.items():
        cls_next = classified.get(w + 1)
        if cls_next is not None:
            contiguous_pairs += 1
            if cls_next != cls_w:
                flips += 1
    if contiguous_pairs == 0:
        return 0.0
    return float(flips) / float(contiguous_pairs)


def _compute_minijack_spacing_ok(rows: _GroupedRows, beat_grid: BeatGrid) -> float:
    """Fraction of rapid same-lane 2-hit minijacks (dt <= 140 ms) with ergonomic recovery spacing."""
    if rows.times_ms.size == 0:
        return 1.0

    lane_times: list[list[float]] = [[], [], [], []]
    for i, lanes in enumerate(rows.lanes_per_row):
        t = float(rows.times_ms[i])
        for ln in lanes:
            lane_times[ln].append(t)

    total = 0
    ok = 0
    for ln in range(4):
        ts = lane_times[ln]
        k = len(ts)
        if k < 2:
            continue
        ts_arr = np.array(ts, dtype=np.float64)
        bls = _local_beat_ms_array(beat_grid, ts_arr)
        for m in range(k - 1):
            dt_jack = ts[m + 1] - ts[m]
            if dt_jack <= 140.0:
                total += 1
                if m + 2 >= k:
                    ok += 1
                else:
                    rec_ms = ts[m + 2] - ts[m + 1]
                    req_ms = max(0.375 * float(bls[m + 1]), 1.5 * dt_jack)
                    if rec_ms >= req_ms:
                        ok += 1
    if total == 0:
        return 1.0
    return float(ok) / float(total)


def _compute_wrist_degen_ratio(rows: _GroupedRows) -> float:
    """Fraction of rows in >4 consecutive exact 2-key same-hand chord bursts (dt <= 120 ms)."""
    r_count = rows.times_ms.size
    if r_count == 0:
        return 0.0

    # Bitmasks: {0, 1} == 0b0011 (3), {2, 3} == 0b1100 (12)
    same_hand_2k = (3, 12)
    flagged: set[int] = set()
    run: list[int] = []
    run_mask = 0

    for i in range(r_count):
        m = int(rows.lane_masks[i])
        if m in same_hand_2k:
            if run and m == run_mask and (float(rows.times_ms[i]) - float(rows.times_ms[run[-1]])) <= 120.0:
                run.append(i)
            else:
                if len(run) > 4:
                    flagged.update(run)
                run = [i]
                run_mask = m
        else:
            if len(run) > 4:
                flagged.update(run)
            run = []
            run_mask = 0
    if len(run) > 4:
        flagged.update(run)

    return float(len(flagged)) / float(r_count)


def _compute_mechanical_loop_bars(
    rows: _GroupedRows,
    beat_grid: BeatGrid,
    audio_ssm: AudioSSMResult,
) -> int:
    """Max consecutive identical 1-bar pattern run over non-identical audio (adjacent_bar_sim < 0.80)."""
    n_bars = int(audio_ssm.adjacent_bar_sim.size)
    if n_bars == 0 or rows.times_ms.size == 0:
        return 0

    shifted_beats = beat_grid.ms_to_beat(rows.times_ms) + (1.0 / 32.0)
    t_shifted = beat_grid.beat_to_ms(shifted_beats)
    bar_ids = beat_grid.bar_index(t_shifted)
    meters = beat_grid.meter_at(t_shifted)
    bibs = beat_grid.beat_in_bar(t_shifted)

    bar_sets: list[set[tuple[int, int]]] = [set() for _ in range(n_bars)]
    for i in range(rows.times_ms.size):
        b_idx = int(bar_ids[i])
        if 0 <= b_idx < n_bars:
            meter = max(1, int(meters[i]))
            q = int(math.floor(float(bibs[i]) * 16.0)) % (meter * 16)
            bar_sets[b_idx].add((q, int(rows.lane_masks[i])))

    bar_sigs = [frozenset(s) for s in bar_sets]
    max_run = 0
    cur_run = 0
    for b in range(n_bars):
        if not bar_sigs[b]:
            cur_run = 0
        elif b > 0 and bar_sigs[b] == bar_sigs[b - 1] and float(audio_ssm.adjacent_bar_sim[b]) < 0.80:
            cur_run += 1
        else:
            cur_run = 1
        if cur_run > max_run:
            max_run = cur_run
    return int(max_run)


def compute_offline_diagnostics(
    chart: EvalChart,
    waveform: np.ndarray | None = None,
    sample_rate: int = 48000,
    *,
    audio_ssm: AudioSSMResult | None = None,
    salience: AudioSalience | None = None,
    spectral: SharedSpectralFeatures | None = None,
    osu_text: str | None = None,
) -> OfflineDiagnostics:
    """Compute all 14 Core + 5 Advisory Layer-A diagnostics (zero training gradients)."""
    sal = salience
    ssm = audio_ssm
    spec = spectral

    if sal is None or ssm is None:
        if spec is None:
            if waveform is None:
                raise ValueError(
                    "compute_offline_diagnostics requires waveform or spectral when salience/audio_ssm is None"
                )
            spec = extract_shared_100hz_features(waveform, sample_rate=sample_rate)
        if sal is None:
            sal = compute_audio_salience(None, sample_rate=sample_rate, spectral=spec)
        if ssm is None:
            ssm = compute_audio_ssm(waveform, chart.beat_grid, sample_rate=sample_rate, spectral=spec)

    beat_grid = chart.beat_grid
    start_ms, end_ms, lane, is_ln, hitsound, _ = _extract_valid_notes(chart)
    m_notes = int(start_ms.size)
    ln_count = int(np.sum(is_ln)) if m_notes > 0 else 0
    if ln_count > 0:
        ln_dur_beats = beat_grid.ms_to_beat(end_ms[is_ln]) - beat_grid.ms_to_beat(start_ms[is_ln])
        stub_ln_count = int(np.sum(ln_dur_beats < 0.95))
    else:
        stub_ln_count = 0

    rows = _group_rows_2ms(start_ms, lane, hitsound)
    osu_sr = _compute_optional_rosu_sr(osu_text)

    if m_notes == 0:
        _, boundary_gap = _compute_active_gaps(rows, sal, beat_grid)
        rec_skel = 1.0 if sal.skeleton_times_ms.size == 0 else 0.0
        return OfflineDiagnostics(
            prec_no_air=0.0,
            recall_skeleton=rec_skel,
            max_active_gap_beats=0.0,
            boundary_uncovered_beats=boundary_gap,
            accent_corr=0.0,
            layer_consistency=0.0,
            section_consistency=0.5,
            section_contrast=0.0,
            sunny_sr=0.0,
            osu_mania_sr=osu_sr,
            note_count=0,
            ln_count=0,
            stub_ln_count=0,
            mechanical_loop_bars=0,
            anchor_excess_ratio=0.0,
            illegal_snap_flip_rate=0.0,
            pr_corr=0.0,
            minijack_spacing_ok=1.0,
            wrist_degen_ratio=0.0,
        )

    r_times = rows.times_ms
    r_count = int(r_times.size)

    # 1) prec_no_air (±18 ms to any peak_times_ms)
    peaks = sal.peak_times_ms
    if peaks.size == 0:
        prec_no_air = 0.0
    else:
        p_idx = np.searchsorted(peaks, r_times)
        d_left = np.where(p_idx > 0, np.abs(r_times - peaks[np.maximum(p_idx - 1, 0)]), np.inf)
        d_right = np.where(p_idx < peaks.size, np.abs(peaks[np.minimum(p_idx, peaks.size - 1)] - r_times), np.inf)
        prec_no_air = float(np.mean(np.minimum(d_left, d_right) <= 18.0))

    # 2) recall_skeleton (±25 ms of skeleton_times_ms covered by any row)
    skel = sal.skeleton_times_ms
    if skel.size == 0:
        recall_skeleton = 1.0
    else:
        r_idx = np.searchsorted(r_times, skel)
        d_left = np.where(r_idx > 0, np.abs(skel - r_times[np.maximum(r_idx - 1, 0)]), np.inf)
        d_right = np.where(r_idx < r_count, np.abs(r_times[np.minimum(r_idx, r_count - 1)] - skel), np.inf)
        recall_skeleton = float(np.mean(np.minimum(d_left, d_right) <= 25.0))

    # 3) Interior & boundary active gaps
    max_active_gap_beats, boundary_uncovered_beats = _compute_active_gaps(rows, sal, beat_grid)

    # 4) accent_corr & 5) layer_consistency (shared ±18 ms frame window lookup)
    t_frames = sal.times_ms
    row_sal_max = np.zeros(r_count, dtype=np.float64)
    phrase_band_counts: dict[int, list[int]] = {}
    if t_frames.size > 0:
        f_left = np.searchsorted(t_frames, r_times - 18.0, side="left")
        f_right = np.searchsorted(t_frames, r_times + 18.0, side="right")
        row_bars = beat_grid.bar_index(r_times)
        for i in range(r_count):
            i0 = int(f_left[i])
            i1 = int(f_right[i])
            if i1 <= i0:
                continue
            row_sal_max[i] = float(np.max(sal.salience[i0:i1]))
            bf_max = np.max(sal.band_flux[i0:i1], axis=0)
            if float(np.max(bf_max)) >= 0.05:
                dom_band = int(np.argmax(bf_max))
                p_idx_4 = int(row_bars[i]) // 4
                cnts = phrase_band_counts.get(p_idx_4)
                if cnts is None:
                    cnts = [0, 0, 0, 0]
                    phrase_band_counts[p_idx_4] = cnts
                cnts[dom_band] += 1

    accent_w = rows.chord_sizes.astype(np.float64)
    if chart.has_nontrivial_hitsounds:
        accent_w = accent_w + 0.5 * rows.has_accent_hs.astype(np.float64)
    accent_corr = _safe_spearman(accent_w, row_sal_max)

    log4 = math.log(4.0)
    entropies: list[float] = []
    for cnts in phrase_band_counts.values():
        tot = sum(cnts)
        if tot >= 8:
            h_p = 0.0
            for c in cnts:
                if c > 0:
                    prob = float(c) / float(tot)
                    h_p -= prob * math.log(prob)
            entropies.append(h_p / log4)
    if entropies:
        layer_consistency = float(np.clip(1.0 - float(np.mean(entropies)), 0.0, 1.0))
    else:
        layer_consistency = 0.5

    # 6) section_consistency & 7) section_contrast
    n_bars = int(ssm.matched_prior_bar.size)
    if n_bars == 0:
        section_consistency = 0.5
        section_contrast = 0.0
    else:
        bar_hist = np.zeros((n_bars, 16), dtype=np.float64)
        notes_in_bar = np.zeros(n_bars, dtype=np.float64)
        note_bars = beat_grid.bar_index(start_ms)
        note_bibs = beat_grid.beat_in_bar(start_ms)
        note_meters = beat_grid.meter_at(start_ms)
        for i in range(m_notes):
            b_i = int(note_bars[i])
            if 0 <= b_i < n_bars:
                m_i = max(1, int(note_meters[i]))
                bin_i = min(15, max(0, int(math.floor(float(note_bibs[i]) / float(m_i) * 16.0))))
                bar_hist[b_i, bin_i] += 1.0
                notes_in_bar[b_i] += 1.0

        # section_consistency
        sims: list[float] = []
        for b_i in range(n_bars):
            bp = int(ssm.matched_prior_bar[b_i])
            if 0 <= bp < n_bars:
                na = float(np.linalg.norm(bar_hist[b_i]))
                nb = float(np.linalg.norm(bar_hist[bp]))
                if na == 0.0 and nb == 0.0:
                    sims.append(1.0)
                elif na == 0.0 or nb == 0.0:
                    sims.append(0.0)
                else:
                    sims.append(float(np.clip(float(np.dot(bar_hist[b_i], bar_hist[bp])) / (na * nb), 0.0, 1.0)))
        section_consistency = float(np.mean(sims)) if sims else 0.5

        # section_contrast (linear-energy bar RMS -> zero -120 dBFS drag!)
        if n_bars < 2 or t_frames.size == 0:
            section_contrast = 0.0
        else:
            dur_ms = float(t_frames[-1]) + (float(t_frames[1] - t_frames[0]) if t_frames.size > 1 else 10.0)
            lin_pow = np.power(10.0, sal.frame_rms_db.astype(np.float64) / 10.0)
            bar_rms = np.zeros(n_bars, dtype=np.float64)
            bar_dens = np.zeros(n_bars, dtype=np.float64)
            for b_i in range(n_bars):
                t0, t1 = beat_grid.bar_bounds_ms(b_i)
                t0_c = max(0.0, min(float(t0), dur_ms))
                t1_c = max(t0_c, min(float(t1), dur_ms))
                dur_sec = max((t1_c - t0_c) / 1000.0, 1e-3)
                bar_dens[b_i] = notes_in_bar[b_i] / dur_sec
                f0 = int(np.searchsorted(t_frames, t0_c, side="left"))
                f1 = int(np.searchsorted(t_frames, t1_c, side="left"))
                if f1 > f0:
                    bar_rms[b_i] = math.sqrt(float(np.mean(lin_pow[f0:f1])))
                else:
                    nearest = min(t_frames.size - 1, max(0, f0))
                    bar_rms[b_i] = math.sqrt(float(lin_pow[nearest]))

            rho = _safe_spearman(bar_dens, bar_rms)
            p90 = float(np.percentile(bar_dens, 90))
            p10 = float(np.percentile(bar_dens, 10))
            if float(np.ptp(bar_dens)) <= 1e-12 or float(np.ptp(bar_rms)) <= 1e-12:
                section_contrast = 0.0
            else:
                span = min(1.0, max(0.0, (p90 - p10) / max(p90, 1e-6)))
                section_contrast = float(np.clip(0.5 * (1.0 + rho) * span, 0.0, 1.0))

    # 8) Sunny SR (pinned od=8.0, 100% parity with sidecar_v4.parquet)
    sunny_notes = chart.to_sunny_notes()
    if sunny_notes:
        sunny_res = analyze_sunny_rebirth(
            sunny_notes,
            keycount=4,
            od=8.0,
            speed_rate=1.0,
            with_interlude=False,
        )
        sunny_sr = float(sunny_res.star_rating) if math.isfinite(sunny_res.star_rating) else 0.0
    else:
        sunny_sr = 0.0

    # 9) Mechanical loops & 5 Advisory 4K craft metrics
    mechanical_loop_bars = _compute_mechanical_loop_bars(rows, beat_grid, ssm)
    anchor_excess_ratio = _compute_anchor_excess_ratio(rows)
    illegal_snap_flip_rate = _compute_illegal_snap_flip_rate(rows, beat_grid)
    pr_corr = _compute_pr_corr_from_rows(rows, sal)
    minijack_spacing_ok = _compute_minijack_spacing_ok(rows, beat_grid)
    wrist_degen_ratio = _compute_wrist_degen_ratio(rows)

    # 10) v4.2 Anti-Collapse, Energy Alignment & Pattern Ratios
    fast_vibro_75, fast_jack_95 = _compute_fast_single_lane_streaks(start_ms, lane)
    consec_jack_ratio, chord_1k_ratio, chord_2k_ratio = _compute_chord_and_jack_ratios(rows)
    windowed_sr_p10 = _compute_windowed_sr_p10(sunny_notes, sal, sunny_sr_fallback=sunny_sr)
    drum_density_corr = _compute_drum_density_corr(rows, sal)
    drumless_4k_ratio = _compute_drumless_4k_ratio(rows, sal)

    return OfflineDiagnostics(
        prec_no_air=float(prec_no_air),
        recall_skeleton=float(recall_skeleton),
        max_active_gap_beats=float(max_active_gap_beats),
        boundary_uncovered_beats=float(boundary_uncovered_beats),
        accent_corr=float(accent_corr),
        layer_consistency=float(layer_consistency),
        section_consistency=float(section_consistency),
        section_contrast=float(section_contrast),
        sunny_sr=float(sunny_sr),
        osu_mania_sr=osu_sr,
        note_count=m_notes,
        ln_count=ln_count,
        stub_ln_count=stub_ln_count,
        mechanical_loop_bars=int(mechanical_loop_bars),
        anchor_excess_ratio=float(anchor_excess_ratio),
        illegal_snap_flip_rate=float(illegal_snap_flip_rate),
        pr_corr=float(pr_corr),
        minijack_spacing_ok=float(minijack_spacing_ok),
        wrist_degen_ratio=float(wrist_degen_ratio),
        fast_vibro_max_streak=int(fast_vibro_75),
        fast_jack_95_max_streak=int(fast_jack_95),
        windowed_sr_p10=float(windowed_sr_p10),
        drum_density_corr=float(drum_density_corr),
        drumless_4k_ratio=float(drumless_4k_ratio),
        consec_jack_ratio=float(consec_jack_ratio),
        chord_1k_ratio=float(chord_1k_ratio),
        chord_2k_ratio=float(chord_2k_ratio),
    )


def _compute_fast_single_lane_streaks(start_ms: np.ndarray, lane: np.ndarray) -> tuple[int, int]:
    """Return ``(max_streak_le_75ms, max_streak_le_95ms)`` consecutive single-lane hits."""
    if start_ms.size == 0:
        return 0, 0
    worst_75 = 0
    worst_95 = 0
    for ln in range(4):
        ts = start_ms[lane == ln]
        if ts.size == 0:
            continue
        cur_75 = 1
        cur_95 = 1
        worst_75 = max(worst_75, 1)
        worst_95 = max(worst_95, 1)
        prev = float(ts[0])
        for i in range(1, int(ts.size)):
            tv = float(ts[i])
            dt = tv - prev
            cur_75 = cur_75 + 1 if (0.0 < dt <= 75.0) else 1
            cur_95 = cur_95 + 1 if (0.0 < dt <= 95.0) else 1
            if cur_75 > worst_75:
                worst_75 = cur_75
            if cur_95 > worst_95:
                worst_95 = cur_95
            prev = tv
    return int(worst_75), int(worst_95)


def _compute_chord_and_jack_ratios(rows: _GroupedRows) -> tuple[float, float, float]:
    """Return ``(consec_jack_ratio, chord_1k_ratio, chord_2k_ratio)`` in [0, 1]."""
    n_r = int(rows.times_ms.size)
    if n_r == 0:
        return 0.0, 0.0, 0.0
    c1 = float(np.mean(rows.chord_sizes == 1))
    c2 = float(np.mean(rows.chord_sizes == 2))
    if n_r < 2:
        return 0.0, c1, c2
    dt = np.diff(rows.times_ms)
    overlap = (rows.lane_masks[:-1] & rows.lane_masks[1:]) != 0
    jacks = float(np.mean(overlap & (dt <= 220.0)))
    return jacks, c1, c2


def _compute_windowed_sr_p10(
    sunny_notes: list[Any],
    sal: AudioSalience,
    *,
    sunny_sr_fallback: float,
) -> float:
    """10th-percentile Sunny SR over 20 s (15 s stride) drum-active loud windows (0 NPS inputs)."""
    t_frames = sal.times_ms
    if not sunny_notes or t_frames.size < 2000:
        return float(sunny_sr_fallback)
    dur_ms = float(t_frames[-1])
    if dur_ms < 20000.0:
        return float(sunny_sr_fallback)

    note_starts = np.array([float(n.start_time_ms) for n in sunny_notes], dtype=np.float64)
    drums_10 = sal.drums_rms_db_10hz
    n_dr = int(drums_10.size) if drums_10 is not None else 0

    win_srs: list[float] = []
    w0 = 0.0
    while w0 + 20000.0 <= dur_ms + 1.0:
        w1 = w0 + 20000.0
        f0 = int(np.searchsorted(t_frames, w0, side="left"))
        f1 = int(np.searchsorted(t_frames, w1, side="left"))
        if f1 - f0 >= 1000 and float(np.median(sal.frame_rms_db[f0:f1])) > -14.0:
            has_drums = True
            if drums_10 is not None and n_dr > 0:
                d0 = max(0, int(math.floor(w0 / 100.0)))
                d1 = min(n_dr, int(math.ceil(w1 / 100.0)))
                if d1 - d0 >= 100 and float(np.median(drums_10[d0:d1])) <= -16.0:
                    has_drums = False
            if has_drums:
                lo = int(np.searchsorted(note_starts, w0, side="left"))
                hi = int(np.searchsorted(note_starts, w1, side="left"))
                sub_notes = sunny_notes[lo:hi]
                if len(sub_notes) < 20:
                    win_srs.append(0.0)
                else:
                    sr_res = analyze_sunny_rebirth(
                        sub_notes, keycount=4, od=8.0, speed_rate=1.0, with_interlude=False
                    )
                    win_srs.append(float(sr_res.star_rating) if math.isfinite(sr_res.star_rating) else 0.0)
        w0 += 15000.0

    if not win_srs:
        return float(sunny_sr_fallback)
    return float(np.percentile(win_srs, 10))


def _compute_drum_density_corr(rows: _GroupedRows, sal: AudioSalience) -> float:
    """Spearman correlation in [-1, 1] between 2 s drum energy (or low+mid flux) and chart chord activity."""
    t_frames = sal.times_ms
    if t_frames.size < 400 or rows.times_ms.size == 0:
        return 0.0
    dur_ms = float(t_frames[-1])
    n_bins = int(dur_ms // 2000.0)
    if n_bins < 4:
        return 0.0

    drums_10 = sal.drums_rms_db_10hz
    audio_e = np.zeros(n_bins, dtype=np.float64)
    chart_e = np.zeros(n_bins, dtype=np.float64)
    active_bin = np.zeros(n_bins, dtype=bool)

    for b in range(n_bins):
        w0 = b * 2000.0
        w1 = w0 + 2000.0
        f0 = int(np.searchsorted(t_frames, w0, side="left"))
        f1 = int(np.searchsorted(t_frames, w1, side="left"))
        if f1 > f0:
            active_bin[b] = float(np.mean(sal.active_mask[f0:f1])) >= 0.5
            if drums_10 is not None and drums_10.size > 0:
                d0 = max(0, int(b * 20))
                d1 = min(int(drums_10.size), d0 + 20)
                if d1 > d0:
                    audio_e[b] = float(np.median(drums_10[d0:d1]))
            else:
                audio_e[b] = float(np.mean(sal.band_flux[f0:f1, :2]))
        r0 = int(np.searchsorted(rows.times_ms, w0, side="left"))
        r1 = int(np.searchsorted(rows.times_ms, w1, side="left"))
        if r1 > r0:
            chart_e[b] = float(np.sum(rows.chord_sizes[r0:r1]))

    sel = active_bin
    if int(np.sum(sel)) < 4:
        sel = np.ones(n_bins, dtype=bool)
    return float(_safe_spearman(audio_e[sel], chart_e[sel]))


def _compute_drumless_4k_ratio(rows: _GroupedRows, sal: AudioSalience) -> float:
    """Max 4K row ratio inside verified 10 s drumless/bassless active vocal/synth interludes."""
    drums_10 = sal.drums_rms_db_10hz
    bass_10 = sal.bass_rms_db_10hz
    t_frames = sal.times_ms
    if (
        drums_10 is None
        or bass_10 is None
        or drums_10.size < 100
        or bass_10.size < 100
        or t_frames.size < 1000
        or rows.times_ms.size == 0
    ):
        return 0.0
    n_st = min(int(drums_10.size), int(bass_10.size))
    dur_ms = min(float(t_frames[-1]), float(n_st * 100.0))
    worst_4k = 0.0
    w0 = 0.0
    while w0 + 10000.0 <= dur_ms + 1.0:
        w1 = w0 + 10000.0
        f0 = int(np.searchsorted(t_frames, w0, side="left"))
        f1 = int(np.searchsorted(t_frames, w1, side="left"))
        d0 = max(0, int(math.floor(w0 / 100.0)))
        d1 = min(n_st, int(math.ceil(w1 / 100.0)))
        if f1 - f0 >= 500 and d1 - d0 >= 50:
            mix_p50 = float(np.median(sal.frame_rms_db[f0:f1]))
            dr_p50 = float(np.median(drums_10[d0:d1]))
            ba_p50 = float(np.median(bass_10[d0:d1]))
            if mix_p50 > -16.0 and dr_p50 < -18.0 and ba_p50 < -22.0 and (dr_p50 - mix_p50) < -12.0:
                r0 = int(np.searchsorted(rows.times_ms, w0, side="left"))
                r1 = int(np.searchsorted(rows.times_ms, w1, side="left"))
                if r1 - r0 >= 15:
                    ratio_4k = float(np.mean(rows.lane_masks[r0:r1] == 0b1111))
                    if ratio_4k > worst_4k:
                        worst_4k = ratio_4k
        w0 += 5000.0
    return float(worst_4k)
