"""Layer-A decoupled offline diagnostics for Liquid-Mania v4 (14 Core + 5 Advisory metrics).

Zero training gradients, zero Node.js / MMA runtime dependency, zero v4.model / ncps / beat_this.
Official osu!mania SR is computed strictly when osu_text is not None and optional rosu-pp-py>=3.0
is installed (probed via is_rosu_pp_available()).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import importlib.util
import inspect
import math
from typing import Sequence

import numpy as np
from scipy.fft import irfft as scipy_irfft, rfft as scipy_rfft
from scipy.signal import find_peaks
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
from liquid_mania.v4.structure import StructureFeatures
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


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or y.size < 2 or x.size != y.size:
        return 0.0
    if float(np.ptp(x)) <= 1e-12 or float(np.ptp(y)) <= 1e-12:
        return 0.0
    dx = x.astype(np.float64) - float(np.mean(x))
    dy = y.astype(np.float64) - float(np.mean(y))
    den = math.sqrt(float(np.dot(dx, dx) * np.dot(dy, dy)))
    if den <= 1e-12:
        return 0.0
    rho = float(np.dot(dx, dy) / den)
    if not math.isfinite(rho):
        return 0.0
    return float(np.clip(rho, -1.0, 1.0))


def _call_compute_audio_ssm(
    waveform: np.ndarray | None,
    beat_grid: BeatGrid,
    *,
    sample_rate: int = 48000,
    spectral: SharedSpectralFeatures | None = None,
    structure: StructureFeatures | None = None,
    drums_waveform: np.ndarray | None = None,
) -> AudioSSMResult:
    """Invoke compute_audio_ssm while gracefully supporting both v4.3 and v4.4 signatures."""
    if drums_waveform is not None and "drums_waveform" in inspect.signature(compute_audio_ssm).parameters:
        return compute_audio_ssm(
            waveform,
            beat_grid,
            sample_rate=sample_rate,
            spectral=spectral,
            structure=structure,
            drums_waveform=drums_waveform,
        )
    return compute_audio_ssm(
        waveform,
        beat_grid,
        sample_rate=sample_rate,
        spectral=spectral,
        structure=structure,
    )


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
    *,
    section_overrides: tuple[dict[str, Any], ...] | list[dict[str, Any]] = (),
) -> tuple[float, float]:
    """Return (max_active_gap_beats [interior], boundary_uncovered_beats [intro/outro]).

    Explicit ``mode == "rest"`` spans in ``section_overrides`` are excluded from ``active_mask``
    so obeying user/GRPO ``<SEC_REST>`` instructions never triggers a contradictory active-hole veto.
    """
    eff_active = np.asarray(salience.active_mask, dtype=bool)
    if section_overrides and eff_active.size > 0 and salience.times_ms.size == eff_active.size:
        rest_spans = [
            (float(ov["start_sec"]) * 1000.0, float(ov["end_sec"]) * 1000.0)
            for ov in section_overrides
            if str(ov.get("mode", "")).strip().lower() == "rest"
            and float(ov.get("end_sec", 0.0)) > float(ov.get("start_sec", 0.0))
        ]
        if rest_spans:
            eff_active = eff_active.copy()
            t_arr = salience.times_ms
            for s0_ms, s1_ms in rest_spans:
                eff_active[(t_arr >= s0_ms) & (t_arr <= s1_ms)] = False
    segs = _active_segments_ms(salience.times_ms, eff_active)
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
    structure: StructureFeatures | None = None,
    osu_text: str | None = None,
    drums_3band_100hz: np.ndarray | None = None,
    matched_prior_beat_sim: np.ndarray | None = None,
) -> OfflineDiagnostics:
    """Compute all Layer-A diagnostics (v4.0/v4.2/v4.3/v4.4; zero training gradients)."""
    sal = salience
    ssm = audio_ssm
    spec = spectral

    drums_wav_auto: np.ndarray | None = None
    mix_wav = waveform
    if waveform is not None:
        raw_w = np.asarray(waveform, dtype=np.float32)
        if raw_w.ndim == 2 and raw_w.shape[0] >= 2:
            mix_wav = raw_w[0]
            drums_wav_auto = raw_w[1]

    if sal is None or ssm is None:
        if spec is None:
            if mix_wav is None:
                raise ValueError(
                    "compute_offline_diagnostics requires waveform or spectral when salience/audio_ssm is None"
                )
            spec = extract_shared_100hz_features(mix_wav, sample_rate=sample_rate)
        if sal is None:
            sal = compute_audio_salience(waveform if drums_wav_auto is not None else None, sample_rate=sample_rate, spectral=spec)
        if ssm is None:
            ssm = _call_compute_audio_ssm(
                mix_wav,
                chart.beat_grid,
                sample_rate=sample_rate,
                spectral=spec,
                structure=structure,
                drums_waveform=drums_wav_auto,
            )

    eff_drums_3band = drums_3band_100hz
    if eff_drums_3band is None and sal.drums_3band_100hz is not None:
        eff_drums_3band = sal.drums_3band_100hz
    elif eff_drums_3band is None and drums_wav_auto is not None and sal.times_ms.size > 0:
        eff_drums_3band = compute_drums_3band_100hz(
            drums_wav_auto, sample_rate=sample_rate, n_frames=int(sal.times_ms.size)
        )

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

    # 3) Interior & boundary active gaps (masking explicit <SEC_REST> spans)
    max_active_gap_beats, boundary_uncovered_beats = _compute_active_gaps(
        rows, sal, beat_grid, section_overrides=chart.section_overrides
    )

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
    consec_jack_ratio, chord_1k_ratio, chord_2k_ratio, chord_3k_plus_ratio = _compute_chord_and_jack_ratios(rows)
    windowed_sr_p10 = _compute_windowed_sr_p10(sunny_notes, sal, sunny_sr_fallback=sunny_sr)
    drum_density_corr = _compute_drum_density_corr(rows, sal)
    drumless_4k_ratio = _compute_drumless_4k_ratio(rows, sal)

    # 11) v4.3 Structure-Aware, Per-Section REST & Acoustic-Corroborated Style Metrics
    fast_minijack_ratio = _compute_fast_minijack_ratio(rows, beat_grid)
    longjack_run_ratio = _compute_longjack_run_ratio(start_ms, lane)
    structure_boundary_alignment = _compute_structure_boundary_alignment(rows, beat_grid, sal, ssm, structure)
    rest_section_compliance = _compute_rest_section_compliance(rows, sal, chart.section_overrides)
    (
        active_consec_jack_ratio,
        active_chord_1k_ratio,
        active_chord_2k_ratio,
        active_chord_3k_plus_ratio,
        active_fast_minijack_ratio,
        active_longjack_run_ratio,
        tech_complexity_score,
    ) = _compute_active_style_metrics(
        rows,
        start_ms,
        lane,
        beat_grid,
        sal,
        drums_3band_100hz=eff_drums_3band,
    )
    oht_excess_ratio, ohjump_ratio, jump_row_count, fast_gap1_anchor_max_run = (
        _compute_gentle_local_ergonomics(rows)
    )

    # 12) v4.4 Sub-Beat Accent Fidelity & Beat-Gated Motif Consistency
    subbeat_accent_fidelity = _compute_subbeat_accent_fidelity_from_rows(
        rows,
        beat_grid,
        sal,
        drums_3band_100hz=eff_drums_3band,
    )
    beat_gated_motif_consistency = _compute_beat_gated_motif_consistency_from_rows(
        rows,
        beat_grid,
        ssm,
        matched_prior_beat_sim=matched_prior_beat_sim,
    )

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
        chord_3k_plus_ratio=float(chord_3k_plus_ratio),
        fast_minijack_ratio=float(fast_minijack_ratio),
        longjack_run_ratio=float(longjack_run_ratio),
        structure_boundary_alignment=float(structure_boundary_alignment),
        rest_section_compliance=float(rest_section_compliance),
        active_consec_jack_ratio=float(active_consec_jack_ratio),
        active_chord_1k_ratio=float(active_chord_1k_ratio),
        active_chord_2k_ratio=float(active_chord_2k_ratio),
        active_chord_3k_plus_ratio=float(active_chord_3k_plus_ratio),
        active_fast_minijack_ratio=float(active_fast_minijack_ratio),
        active_longjack_run_ratio=float(active_longjack_run_ratio),
        tech_complexity_score=float(tech_complexity_score),
        oht_excess_ratio=float(oht_excess_ratio),
        ohjump_ratio=float(ohjump_ratio),
        jump_row_count=int(jump_row_count),
        fast_gap1_anchor_max_run=int(fast_gap1_anchor_max_run),
        subbeat_accent_fidelity=float(subbeat_accent_fidelity),
        beat_gated_motif_consistency=float(beat_gated_motif_consistency),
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


def _compute_chord_and_jack_ratios(rows: _GroupedRows) -> tuple[float, float, float, float]:
    """Return ``(consec_jack_ratio, chord_1k_ratio, chord_2k_ratio, chord_3k_plus_ratio)`` in [0, 1]."""
    n_r = int(rows.times_ms.size)
    if n_r == 0:
        return 0.0, 0.0, 0.0, 0.0
    c1 = float(np.mean(rows.chord_sizes == 1))
    c2 = float(np.mean(rows.chord_sizes == 2))
    c3p = float(np.mean(rows.chord_sizes >= 3))
    if n_r < 2:
        return 0.0, c1, c2, c3p
    dt = np.diff(rows.times_ms)
    overlap = (rows.lane_masks[:-1] & rows.lane_masks[1:]) != 0
    jacks = float(np.mean(overlap & (dt <= 220.0)))
    return jacks, c1, c2, c3p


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


def _compute_fast_minijack_ratio(rows: _GroupedRows, beat_grid: BeatGrid) -> float:
    """Fraction of consecutive row transitions sharing a lane with dt <= min(115, max(75, 0.38*primary_bl_ms))."""
    n_r = int(rows.times_ms.size)
    if n_r < 2:
        return 0.0
    bl_arr = _local_beat_ms_array(beat_grid, rows.times_ms)
    primary_bl_ms = float(np.median(bl_arr)) if bl_arr.size > 0 else 400.0
    thr_ms = min(115.0, max(75.0, 0.38 * primary_bl_ms))
    dt = np.diff(rows.times_ms)
    overlap = (rows.lane_masks[:-1] & rows.lane_masks[1:]) != 0
    return float(np.mean(overlap & (dt > 0.0) & (dt <= thr_ms)))


def _compute_longjack_run_ratio(start_ms: np.ndarray, lane: np.ndarray) -> float:
    """Fraction of notes participating in musical 3-6 hit single-lane runs with 95 ms < dt <= 185 ms."""
    n_tot = int(start_ms.size)
    if n_tot < 3:
        return 0.0
    participating = 0
    for ln in range(4):
        ts = start_ms[lane == ln]
        m = int(ts.size)
        if m < 3:
            continue
        run_len = 1
        for i in range(1, m):
            dt = float(ts[i] - ts[i - 1])
            if 95.0 < dt <= 185.0:
                run_len += 1
            else:
                if 3 <= run_len <= 6:
                    participating += run_len
                run_len = 1
        if 3 <= run_len <= 6:
            participating += run_len
    return float(np.clip(float(participating) / float(n_tot), 0.0, 1.0))


def _compute_structure_boundary_alignment(
    rows: _GroupedRows,
    beat_grid: BeatGrid,
    sal: AudioSalience,
    ssm: AudioSSMResult,
    structure: StructureFeatures | None,
) -> float:
    """Normalized density step contrast across acoustic-corroborated barline-snapped SongFormer boundaries.

    Returns 0.5 when ``structure is None`` or fewer than 4 bars exist.
    """
    n_bars = int(ssm.novelty.size)
    if structure is None or n_bars < 4 or rows.times_ms.size == 0 or structure.section_probs.shape[0] == 0:
        return 0.5

    bar_notes = np.zeros(n_bars, dtype=np.float64)
    bar_starts = np.empty(n_bars, dtype=np.float64)
    bar_durs = np.empty(n_bars, dtype=np.float64)
    for b in range(n_bars):
        t0, t1 = beat_grid.bar_bounds_ms(b)
        bar_starts[b] = float(t0)
        bar_durs[b] = max(0.25, float(t1 - t0) / 1000.0)
    r_bars = beat_grid.bar_index(rows.times_ms)
    for b_i, cs in zip(r_bars, rows.chord_sizes):
        bi = int(b_i)
        if 0 <= bi < n_bars:
            bar_notes[bi] += float(cs)
    bar_dens = bar_notes / bar_durs
    p90_d = float(np.percentile(bar_dens, 90))
    if p90_d <= 1e-6:
        return 0.5

    # Per-bar pure acoustic RMS dB (+ optional drums RMS dB) & pre-fusion spectral dissimilarity (EDM drop-safe!)
    t_f = sal.times_ms
    lin_p = np.power(10.0, np.clip(sal.frame_rms_db.astype(np.float64), -120.0, 6.0) / 10.0)
    bar_db = np.full(n_bars, -120.0, dtype=np.float64)
    if t_f.size > 0:
        for b in range(n_bars):
            t0, t1 = beat_grid.bar_bounds_ms(b)
            f0 = int(np.searchsorted(t_f, t0, side="left"))
            f1 = int(np.searchsorted(t_f, t1, side="left"))
            if f1 > f0:
                bar_db[b] = 10.0 * math.log10(max(float(np.mean(lin_p[f0:f1])), 1e-12))

    drums_10 = sal.drums_rms_db_10hz
    has_drums = drums_10 is not None and drums_10.size > 0
    bar_drums_db = np.full(n_bars, -120.0, dtype=np.float64)
    if has_drums and drums_10 is not None:
        dr_lin = np.power(10.0, np.clip(drums_10.astype(np.float64), -120.0, 6.0) / 10.0)
        n_dr = int(dr_lin.size)
        for b in range(n_bars):
            t0, t1 = beat_grid.bar_bounds_ms(b)
            d0 = max(0, min(n_dr, int(math.floor(t0 / 100.0))))
            d1 = max(d0, min(n_dr, int(math.ceil(t1 / 100.0))))
            if d1 > d0:
                bar_drums_db[b] = 10.0 * math.log10(max(float(np.mean(dr_lin[d0:d1])), 1e-12))

    # Pure acoustic bar-to-bar signals (untouched by SongFormer OR-fusion in ssm.novelty!)
    rms_jump_arr = np.zeros(n_bars, dtype=np.float64)
    drums_jump_arr = np.zeros(n_bars, dtype=np.float64)
    ac_dissim_arr = np.zeros(n_bars, dtype=np.float64)
    if n_bars > 1:
        rms_jump_arr[1:] = np.abs(bar_db[1:] - bar_db[:-1])
        if has_drums:
            drums_jump_arr[1:] = np.abs(bar_drums_db[1:] - bar_drums_db[:-1])
        if ssm.adjacent_bar_sim.size >= n_bars:
            adj_s = np.asarray(ssm.adjacent_bar_sim[:n_bars], dtype=np.float64)
            ac_dissim_arr[1:] = np.clip(1.0 - adj_s[1:], 0.0, 2.0)

    # Snap SongFormer boundaries within ±1 bar / ±1.5 s onto pure acoustic transitions & require corroboration
    sf_t_ms = structure.frame_times_sec * 1000.0
    sf_bnd = np.asarray(structure.boundary_prob, dtype=np.float64)
    cand_bnds_ms = [float(seg.start_sec) * 1000.0 for seg in structure.segments[1:]]
    if sf_bnd.size >= 3:
        for fi in range(1, sf_bnd.size - 1):
            if sf_bnd[fi] >= 0.45 and sf_bnd[fi] >= sf_bnd[fi - 1] and sf_bnd[fi] >= sf_bnd[fi + 1]:
                cand_bnds_ms.append(float(sf_t_ms[fi]))

    med_bar_ms = float(np.median(bar_durs)) * 1000.0
    snap_win_ms = min(1500.0, max(800.0, 1.05 * med_bar_ms))
    bnd_bars: set[int] = set()
    for bnd_ms in cand_bnds_ms:
        dists = np.abs(bar_starts - bnd_ms)
        cands = np.flatnonzero(dists <= snap_win_ms)
        if cands.size == 0:
            continue
        ac_sal = ac_dissim_arr[cands] + 0.15 * np.maximum(rms_jump_arr[cands], drums_jump_arr[cands])
        best_b = int(cands[int(np.argmax(ac_sal - 0.5 * dists[cands] / snap_win_ms))])
        if best_b <= 0 or best_b >= n_bars:
            continue
        # Strict acoustic corroboration (never accept SF-only hallucinations on flat audio!)
        if (
            float(rms_jump_arr[best_b]) >= 1.8
            or (has_drums and float(drums_jump_arr[best_b]) >= 2.5)
            or float(ac_dissim_arr[best_b]) >= 0.25
        ):
            bnd_bars.add(best_b)

    if not bnd_bars:
        return 0.5

    # Compare 2-bar local mean density transition across corroborated boundaries vs non-boundary barlines
    bnd_steps: list[float] = []
    other_steps: list[float] = []
    for b in range(1, n_bars):
        pre = float(np.mean(bar_dens[max(0, b - 2) : b]))
        post = float(np.mean(bar_dens[b : min(n_bars, b + 2)]))
        step = abs(post - pre) / p90_d
        if b in bnd_bars:
            bnd_steps.append(step)
        elif (b - 1) not in bnd_bars and (b + 1) not in bnd_bars:
            other_steps.append(step)

    if not bnd_steps or not other_steps:
        return 0.5
    m_bnd = float(np.mean(bnd_steps))
    m_oth = float(np.mean(other_steps))
    if m_bnd + m_oth <= 1e-6:
        return 0.5
    return float(np.clip(m_bnd / (m_bnd + m_oth), 0.0, 1.0))


def _compute_rest_section_compliance(
    rows: _GroupedRows,
    sal: AudioSalience,
    section_overrides: tuple[dict[str, Any], ...] | list[dict[str, Any]],
) -> float:
    """Check explicit sec_mode=='rest' sections stay <= 35% of active climax density (1.0 if none)."""
    rest_spans: list[tuple[float, float]] = []
    for sec in section_overrides or ():
        if str(sec.get("mode", "auto")).strip().lower() == "rest":
            s0 = float(sec.get("start_sec", 0.0))
            s1 = float(sec.get("end_sec", 0.0))
            if math.isfinite(s0) and math.isfinite(s1) and (s1 - s0) >= 1.0:
                rest_spans.append((s0, s1))
    if not rest_spans:
        return 1.0
    if rows.times_ms.size == 0:
        return 1.0

    # Estimate active climax reference NPS from 2 s active bins outside REST spans
    t_sec = rows.times_ms / 1000.0
    dur_s = max(float(t_sec[-1]) + 1.0, float(sal.times_ms[-1] / 1000.0) if sal.times_ms.size > 0 else 1.0)
    non_rest_nps: list[float] = []
    w0 = 0.0
    while w0 + 2.0 <= dur_s:
        w1 = w0 + 2.0
        mid = 0.5 * (w0 + w1)
        if not any(s0 <= mid < s1 for s0, s1 in rest_spans):
            r0 = int(np.searchsorted(t_sec, w0, side="left"))
            r1 = int(np.searchsorted(t_sec, w1, side="left"))
            if r1 > r0:
                non_rest_nps.append(float(np.sum(rows.chord_sizes[r0:r1])) / 2.0)
        w0 += 2.0
    ref_nps = float(np.percentile(non_rest_nps, 75)) if non_rest_nps else max(float(np.sum(rows.chord_sizes)) / max(dur_s, 1.0), 1.0)
    ref_nps = max(ref_nps, 1.0)

    scores: list[float] = []
    for s0, s1 in rest_spans:
        r0 = int(np.searchsorted(t_sec, s0, side="left"))
        r1 = int(np.searchsorted(t_sec, s1, side="left"))
        n_rest = float(np.sum(rows.chord_sizes[r0:r1])) if r1 > r0 else 0.0
        rest_nps = n_rest / max(s1 - s0, 1.0)
        ratio = rest_nps / ref_nps
        if ratio <= 0.35:
            scores.append(1.0)
        else:
            scores.append(float(np.clip(1.0 - (ratio - 0.35) / 0.65, 0.0, 1.0)))
    return float(np.mean(scores)) if scores else 1.0


def _detect_acoustic_onset_peaks_ms(
    sal: AudioSalience,
    drums_3band_100hz: np.ndarray | None = None,
) -> tuple[np.ndarray, bool]:
    """Detect 100 Hz active acoustic onset peaks (ms) from salience + optional 3-band drums."""
    t_f = np.asarray(sal.times_ms, dtype=np.float64)
    n_f = int(t_f.size)
    if n_f < 3:
        return np.zeros(0, dtype=np.float64), False

    sal_v = np.maximum(0.0, np.asarray(sal.salience, dtype=np.float64))
    if sal_v.size != n_f:
        return np.zeros(0, dtype=np.float64), False

    act = (
        np.asarray(sal.active_mask, dtype=bool)
        if sal.active_mask.size == n_f and bool(np.any(sal.active_mask))
        else np.ones(n_f, dtype=bool)
    )

    # Normalize salience curve by active positive P95
    sal_pos = sal_v[act & (sal_v > 1e-6)]
    if sal_pos.size > 0:
        sal_p95 = max(float(np.percentile(sal_pos, 95)), 1e-6)
        onset_env = sal_v / sal_p95
    else:
        onset_env = np.zeros(n_f, dtype=np.float64)

    # Fuse with 3-band drum onset impulses when available (catches masked snare/hat/tom tech fills)
    src_d3 = drums_3band_100hz if drums_3band_100hz is not None else sal.drums_3band_100hz
    if src_d3 is not None:
        d3 = _align_3band_length(src_d3, n_f)
        d3_max = np.max(np.maximum(0.0, d3.astype(np.float64)), axis=1)
        d3_pos = d3_max[act & (d3_max > 1e-6)]
        if d3_pos.size > 0:
            d3_p95 = max(float(np.percentile(d3_pos, 95)), 1e-6)
            onset_env = np.maximum(onset_env, d3_max / d3_p95)

    if float(np.ptp(onset_env)) <= 1e-6:
        return np.zeros(0, dtype=np.float64), False

    act_pos = onset_env[act & (onset_env > 1e-6)]
    if act_pos.size == 0:
        return np.zeros(0, dtype=np.float64), False
    p90 = float(np.percentile(act_pos, 90))
    p50 = float(np.percentile(act_pos, 50))
    thr = max(0.18 * p90, 0.45 * p50, 0.08)

    is_peak = np.zeros(n_f, dtype=bool)
    mid = onset_env[1:-1]
    left = onset_env[:-2]
    right = onset_env[2:]
    is_peak[1:-1] = (mid >= thr) & (mid >= left) & (mid >= right) & ((mid > left) | (mid > right))
    is_peak[0] = (onset_env[0] >= thr) and (onset_env[0] > onset_env[1])
    is_peak[-1] = (onset_env[-1] >= thr) and (onset_env[-1] >= onset_env[-2])
    peaks_ms = t_f[is_peak]
    return peaks_ms, bool(peaks_ms.size > 0)


def _compute_active_style_metrics(
    rows: _GroupedRows,
    start_ms: np.ndarray,
    lane: np.ndarray,
    beat_grid: BeatGrid,
    sal: AudioSalience,
    *,
    drums_3band_100hz: np.ndarray | None = None,
) -> tuple[float, float, float, float, float, float, float]:
    """Compute acoustic-corroborated active-window style metrics + upgraded v4.4 4K Tech complexity score.

    Active windows are gated by ``mix_rms > -14 dBFS`` AND (when Demucs stems exist)
    ``drums_rms > -16 dBFS`` (falling back to ``active_mask`` / all rows if < 16 active rows).
    """
    n_r = int(rows.times_ms.size)
    if n_r == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    t_f = sal.times_ms
    keep_r = np.ones(n_r, dtype=bool)
    if t_f.size > 0:
        f_idx = np.clip(np.searchsorted(t_f, rows.times_ms, side="left"), 0, t_f.size - 1)
        mix_ok = sal.frame_rms_db[f_idx] > -14.0
        drums_10 = sal.drums_rms_db_10hz
        if drums_10 is not None and drums_10.size > 0:
            d_idx = np.clip((rows.times_ms / 100.0).astype(np.int64), 0, drums_10.size - 1)
            dr_ok = drums_10[d_idx] > -16.0
            cand = mix_ok & dr_ok
        else:
            cand = mix_ok & sal.active_mask[f_idx]
        if int(np.sum(cand)) >= 16:
            keep_r = cand
        elif int(np.sum(sal.active_mask[f_idx])) >= 16:
            keep_r = sal.active_mask[f_idx]

    sub_rows = _GroupedRows(
        times_ms=rows.times_ms[keep_r],
        lane_masks=rows.lane_masks[keep_r],
        lanes_per_row=tuple(r for r, k in zip(rows.lanes_per_row, keep_r) if k),
        chord_sizes=rows.chord_sizes[keep_r],
        lane_centroids=rows.lane_centroids[keep_r],
        has_accent_hs=rows.has_accent_hs[keep_r],
    )
    a_jack, a_c1, a_c2, a_c3p = _compute_chord_and_jack_ratios(sub_rows)
    a_mj = _compute_fast_minijack_ratio(sub_rows, beat_grid)

    # Filter notes to matching active mask for active longjack run ratio
    if start_ms.size > 0 and t_f.size > 0:
        nf_idx = np.clip(np.searchsorted(t_f, start_ms, side="left"), 0, t_f.size - 1)
        n_mix_ok = sal.frame_rms_db[nf_idx] > -14.0
        drums_10 = sal.drums_rms_db_10hz
        if drums_10 is not None and drums_10.size > 0:
            nd_idx = np.clip((start_ms / 100.0).astype(np.int64), 0, drums_10.size - 1)
            n_keep = n_mix_ok & (drums_10[nd_idx] > -16.0)
        else:
            n_keep = n_mix_ok & sal.active_mask[nf_idx]
        if int(np.sum(n_keep)) >= 16:
            a_lj = _compute_longjack_run_ratio(start_ms[n_keep], lane[n_keep])
        else:
            a_lj = _compute_longjack_run_ratio(start_ms, lane)
    else:
        a_lj = _compute_longjack_run_ratio(start_ms, lane)

    # Upgraded v4.4 True 4K Tech Complexity Score in [0, 1] (SPEC-v4_4 Rev 5):
    #   (a) 0.38 Audio-corroborated rhythm complexity (onset-aligned non-1/4th within +/-20ms)
    #   (b) 0.38 Asymmetric hand-flow & pattern-shift complexity (trans_ent + L/R alternation + controlled shifts)
    #   (c) 0.24 Dynamic chord-size modulation (global 1K..4K entropy + local transition modulation)
    m_sub = int(sub_rows.times_ms.size)
    if m_sub < 8:
        return a_jack, a_c1, a_c2, a_c3p, a_mj, a_lj, 0.0

    # Acoustic onset peak corroboration (+/-20 ms tolerance prevents offbeat spam hacking)
    peaks_ms, has_peaks = _detect_acoustic_onset_peaks_ms(sal, drums_3band_100hz=drums_3band_100hz)
    if has_peaks:
        pos_p = np.searchsorted(peaks_ms, sub_rows.times_ms, side="left")
        right_idx = np.clip(pos_p, 0, peaks_ms.size - 1)
        left_idx = np.clip(pos_p - 1, 0, peaks_ms.size - 1)
        dist_p = np.minimum(
            np.abs(sub_rows.times_ms - peaks_ms[left_idx]),
            np.abs(peaks_ms[right_idx] - sub_rows.times_ms),
        )
        row_onset_aligned = dist_p <= 20.0
    else:
        row_onset_aligned = np.zeros(m_sub, dtype=bool)

    # (a) Audio-corroborated rhythm complexity (0.38)
    b_sub = beat_grid.ms_to_beat(sub_rows.times_ms)
    db = np.diff(b_sub)
    valid_db = (db > 0.02) & (db <= 2.0)
    unaligned_offbeat_frac = 0.0
    if int(np.sum(valid_db)) >= 6:
        db_pos = db[valid_db]
        dst_aligned = row_onset_aligned[1:][valid_db]
        snap_centers = np.array([0.125, 0.1667, 0.25, 0.3333, 0.375, 0.5, 0.75, 1.0], dtype=np.float64)
        diffs_q = np.abs(db_pos[:, None] - snap_centers[None, :])
        q_idx = np.argmin(diffs_q, axis=1)
        snap_err = diffs_q[np.arange(db_pos.size), q_idx]
        snapped_ok = snap_err <= 0.045
        is_non_std = (q_idx == 0) | (q_idx == 1) | (q_idx == 3) | (q_idx == 4) | (q_idx == 6)

        # Non-1/4th transitions only count when destination row lands within +/-20ms of an onset peak
        aligned_non_std_mask = is_non_std & snapped_ok & dst_aligned
        corroborated_mask = ((~is_non_std) & snapped_ok) | aligned_non_std_mask
        unaligned_offbeat_frac = float(np.mean((is_non_std | (~snapped_ok)) & (~dst_aligned)))

        if int(np.sum(corroborated_mask)) >= 6:
            counts = np.bincount(q_idx[corroborated_mask], minlength=snap_centers.size).astype(np.float64)
            probs = counts[counts > 0] / float(np.sum(counts))
            rhythm_ent = float(-np.sum(probs * np.log(probs)) / math.log(float(snap_centers.size)))
        else:
            rhythm_ent = 0.0
        aligned_non_std_ratio = float(np.mean(aligned_non_std_mask))
        raw_rhythm = 0.60 * rhythm_ent + 0.40 * min(1.0, aligned_non_std_ratio / 0.28)
        rhythm_score = float(np.clip(raw_rhythm * (1.0 - 0.85 * unaligned_offbeat_frac), 0.0, 1.0))
    else:
        rhythm_score = 0.0

    # (b) Asymmetric hand-flow & pattern-shift complexity (0.38)
    dt_sub = np.diff(sub_rows.times_ms)
    close_tr = (dt_sub > 0.0) & (dt_sub <= 350.0)
    n_close = int(np.sum(close_tr))
    masks_i32 = sub_rows.lane_masks.astype(np.int32, copy=False)

    # b1) Consecutive transition entropy
    if n_close >= 6:
        pair_ids = (masks_i32[:-1][close_tr].astype(np.int64) << 4) | masks_i32[1:][close_tr].astype(np.int64)
        _, p_cnts = np.unique(pair_ids, return_counts=True)
        p_probs = p_cnts.astype(np.float64) / float(np.sum(p_cnts))
        trans_ent = float(np.clip(-np.sum(p_probs * np.log(p_probs)) / math.log(32.0), 0.0, 1.0))
    else:
        trans_ent = 0.0

    # b2) Short-window left/right hand-load alternation (4-row windows, stride 2)
    l_cnt = (masks_i32 & 1) + ((masks_i32 >> 1) & 1)
    r_cnt = ((masks_i32 >> 2) & 1) + ((masks_i32 >> 3) & 1)
    win_imb: list[float] = []
    for wi in range(0, m_sub - 3, 2):
        lw = float(np.sum(l_cnt[wi : wi + 4]))
        rw = float(np.sum(r_cnt[wi : wi + 4]))
        tot_w = lw + rw
        if tot_w > 0.0:
            win_imb.append((lw - rw) / tot_w)
    if len(win_imb) >= 3:
        imb_arr = np.asarray(win_imb, dtype=np.float64)
        imb_swing = float(np.mean(np.abs(np.diff(imb_arr))))
        both_sides = min(float(np.mean(imb_arr > 0.12)), float(np.mean(imb_arr < -0.12)))
        hand_alt_score = float(
            np.clip(0.65 * min(1.0, imb_swing / 0.50) + 0.35 * min(1.0, both_sides / 0.25), 0.0, 1.0)
        )
    else:
        hand_alt_score = 0.0

    # b3) Controlled grace / shield / minijack-shift transitions (excluding >=4 fast vibro streaks)
    if n_close >= 6:
        lane_streak = np.zeros(4, dtype=np.int32)
        for ln in range(4):
            if (int(masks_i32[0]) >> ln) & 1:
                lane_streak[ln] = 1
        ctrl_shifts = 0
        for i in range(m_sub - 1):
            dt_i = float(dt_sub[i])
            m0 = int(masks_i32[i])
            m1 = int(masks_i32[i + 1])
            # Update fast same-lane streak counters (<= 90ms)
            max_str = 0
            for ln in range(4):
                if (m1 >> ln) & 1:
                    if ((m0 >> ln) & 1) and 0.0 < dt_i <= 90.0:
                        lane_streak[ln] += 1
                    else:
                        lane_streak[ln] = 1
                    if int(lane_streak[ln]) > max_str:
                        max_str = int(lane_streak[ln])
                else:
                    lane_streak[ln] = 0
            if not (25.0 <= dt_i <= 260.0) or max_str >= 4:
                continue
            l0, l1 = m0 & 0b0011, m1 & 0b0011
            r0, r1 = (m0 >> 2) & 0b0011, (m1 >> 2) & 0b0011
            # One hand anchors/minijacks while the opposite hand shifts lanes
            asym_mj_shift = (
                ((l0 & l1) != 0 and r1 != 0 and r1 != r0)
                or ((r0 & r1) != 0 and l1 != 0 and l1 != l0)
            )
            # Controlled grace/flam/shield shift (short 25..90ms non-identical transition)
            grace_shield = (dt_i <= 90.0) and (m1 != m0) and (
                asym_mj_shift or (((l0 & l1) == 0) and ((r0 & r1) == 0))
            )
            if asym_mj_shift or grace_shield:
                ctrl_shifts += 1
        shift_score = float(np.clip((float(ctrl_shifts) / float(n_close)) / 0.22, 0.0, 1.0))
    else:
        shift_score = 0.0

    flow_score = float(np.clip(0.45 * trans_ent + 0.25 * hand_alt_score + 0.30 * shift_score, 0.0, 1.0))

    # (c) Dynamic chord-size modulation (0.24): global 1K..4K entropy + local transition modulation
    cs_cnts = np.bincount(np.clip(sub_rows.chord_sizes, 1, 4) - 1, minlength=4).astype(np.float64)
    cs_probs = cs_cnts[cs_cnts > 0] / float(np.sum(cs_cnts))
    cs_ent = float(np.clip(-np.sum(cs_probs * np.log(cs_probs)) / math.log(4.0), 0.0, 1.0))
    cs_change = (
        float(np.mean(sub_rows.chord_sizes[:-1][close_tr] != sub_rows.chord_sizes[1:][close_tr]))
        if n_close > 0
        else 0.0
    )
    chord_mod = float(np.clip(0.55 * cs_ent + 0.45 * min(1.0, cs_change / 0.50), 0.0, 1.0))

    raw_tech = 0.38 * rhythm_score + 0.38 * flow_score + 0.24 * chord_mod
    spam_guard = float(np.clip(1.0 - 0.90 * unaligned_offbeat_frac, 0.20, 1.0)) if has_peaks else 1.0
    tech_score = float(np.clip(raw_tech * spam_guard, 0.0, 1.0))
    return a_jack, a_c1, a_c2, a_c3p, a_mj, a_lj, tech_score


def _compute_gentle_local_ergonomics(rows: _GroupedRows) -> tuple[float, float, int, int]:
    """Pure-NumPy local 4K finger-flow diagnostics for extreme outlier guardrails (v4.3.1).

    Returns ``(oht_excess_ratio, ohjump_ratio, jump_row_count, fast_gap1_anchor_max_run)``:
      - ``oht_excess_ratio``: fraction of rows in fast (``dt <= 180 ms``) one-hand trill runs
        of length ``>= 10`` OR split-trill runs (``0101<->1010`` / ``1001<->0110``) of length ``>= 8``.
      - ``ohjump_ratio``: fraction of 2K rows that are same-hand jumps (``[0,1]`` or ``[2,3]``).
      - ``jump_row_count``: total number of 2K rows.
      - ``fast_gap1_anchor_max_run``: longest maximal alternating-row (``row_diff == 2``,
        ``0 < dt <= 240 ms``) single-column anchor run excluding legitimate JumpTrill (``01<->23``) runs.
    """
    n_rows = int(rows.times_ms.size)
    if n_rows == 0:
        return 0.0, 0.0, 0, 0

    times = rows.times_ms
    masks = rows.lane_masks.astype(np.int32, copy=False)
    bc = rows.chord_sizes.astype(np.int32, copy=False)
    ml = masks & 0b0011
    mr = (masks >> 2) & 0b0011
    t_l = times.tolist()
    m_l = masks.tolist()

    # 1) Extreme fast one-hand trill (>= 10 rows) or split-trill (>= 8 rows), dt <= 140 ms (>= 107 BPM 16ths)
    excess_rows = np.zeros(n_rows, dtype=bool)
    if n_rows >= 8:
        ml_l = ml.tolist()
        mr_l = mr.tolist()
        for mh_l in (ml_l, mr_l):
            i = 0
            while i < n_rows:
                mh = mh_l[i]
                if mh != 1 and mh != 2:
                    i += 1
                    continue
                j = i + 1
                prev = mh
                while j < n_rows:
                    cur = mh_l[j]
                    if (cur == 1 or cur == 2) and cur != prev and 0.0 < (t_l[j] - t_l[j - 1]) <= 140.0:
                        prev = cur
                        j += 1
                    else:
                        break
                if (j - i) >= 10:
                    excess_rows[i:j] = True
                i = j

        for pair_set in ((0b0101, 0b1010), (0b1001, 0b0110)):
            i = 0
            while i < n_rows:
                if m_l[i] not in pair_set:
                    i += 1
                    continue
                j = i + 1
                while (
                    j < n_rows
                    and m_l[j] in pair_set
                    and m_l[j] != m_l[j - 1]
                    and 0.0 < (t_l[j] - t_l[j - 1]) <= 140.0
                ):
                    j += 1
                if (j - i) >= 8:
                    excess_rows[i:j] = True
                i = j
    oht_excess_ratio = float(np.mean(excess_rows))

    # 2) Same-hand 2K jump ratio
    jump_idx = np.flatnonzero(bc == 2)
    jump_row_count = int(jump_idx.size)
    if jump_row_count > 0:
        jm = masks[jump_idx]
        ohjump_ratio = float(np.count_nonzero((jm == 0b0011) | (jm == 0b1100))) / float(jump_row_count)
    else:
        ohjump_ratio = 0.0

    # 3) Fast gap-1 (alternating-row) single-column anchor run excluding JumpTrills (01<->23) & cross-hand trills
    exempt_trill_mask = np.zeros(n_rows, dtype=bool)
    if n_rows >= 4:
        exempt_pairs = (
            (0b0011, 0b1100),  # JumpTrill (01 <-> 23)
            (0b0001, 0b0100),  # cross-hand trill 0 <-> 2
            (0b0001, 0b1000),  # cross-hand trill 0 <-> 3
            (0b0010, 0b0100),  # cross-hand trill 1 <-> 2
            (0b0010, 0b1000),  # cross-hand trill 1 <-> 3
        )
        for pair_set in exempt_pairs:
            i = 0
            while i < n_rows:
                if m_l[i] not in pair_set:
                    i += 1
                    continue
                j = i + 1
                while (
                    j < n_rows
                    and m_l[j] in pair_set
                    and m_l[j] != m_l[j - 1]
                    and 0.0 < (t_l[j] - t_l[j - 1]) <= 600.0
                ):
                    j += 1
                if (j - i) >= 4:
                    exempt_trill_mask[i:j] = True
                i = j

    max_anc_run = 0
    for col in range(4):
        pos = np.flatnonzero(((masks >> col) & 1) != 0)
        if pos.size < 2:
            continue
        pos = pos[~exempt_trill_mask[pos]]
        if pos.size < 2:
            continue
        dt_c = times[pos[1:]] - times[pos[:-1]]
        ok = (np.diff(pos) == 2) & (dt_c > 0.0) & (dt_c <= 240.0)
        if not bool(np.any(ok)):
            continue
        cur_run = 1
        for flag in ok.tolist():
            if flag:
                cur_run += 1
                if cur_run > max_anc_run:
                    max_anc_run = cur_run
            else:
                cur_run = 1

    return oht_excess_ratio, ohjump_ratio, jump_row_count, int(max_anc_run)


# ---------------------------------------------------------------------------
# v4.4 Pure-DSP 3-Band Drum Curves, Sub-Beat Accent Fidelity,
# Beat-Gated Motif Consistency & Live Timing Self-Audit
# ---------------------------------------------------------------------------

_DRUM_3BAND_HZ: tuple[tuple[float, float], ...] = (
    (20.0, 160.0),     # Kick
    (340.0, 2800.0),   # Snare / Clap / Tom
    (2800.0, 16000.0), # Hi-Hat / Cymbal
)


def _align_3band_length(arr: np.ndarray, n_frames: int) -> np.ndarray:
    """Coerce (T, 3) or (T, 6) cochlear drums_3band slice to exact (n_frames, 3) float32."""
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 2 and a.shape[1] == 6:
        # Cochlear v4.4 drums_3band layout: [kick_env, kick_slope, snare_env, snare_slope, hat_env, hat_slope]
        a = a[:, [1, 3, 5]]
    if a.ndim != 2 or a.shape[1] != 3:
        raise ValueError(f"Expected drums_3band_100hz shape (T, 3) or (T, 6), got {tuple(a.shape)}")
    t_cur = int(a.shape[0])
    if t_cur == int(n_frames):
        return a.astype(np.float32, copy=False)
    out = np.zeros((int(n_frames), 3), dtype=np.float32)
    n_copy = min(t_cur, int(n_frames))
    if n_copy > 0:
        out[:n_copy] = a[:n_copy]
    return out


def compute_drums_3band_100hz(
    drums_waveform: np.ndarray,
    sample_rate: int = 48000,
    *,
    n_frames: int | None = None,
) -> np.ndarray:
    """Compute pure-DSP 100 Hz 3-band drum onset impulses ``[kick, snare, hat]`` of shape ``(T, 3)``.

    Uses zero-phase overlap-save FFT LR8-style bandpass filters matching the locked v4.4 crossovers
    (20-160 Hz kick, 340-2800 Hz snare/clap/tom, 2800-16000 Hz hi-hat/cymbal), 500 Hz (2 ms)
    log-energy onset slopes, centered 10 ms bin-max-pooling, and active-P95 normalization.
    Zero Wave-3 or external DSP dependencies.
    """
    wav = np.asarray(drums_waveform, dtype=np.float32)
    if wav.ndim > 1:
        wav = np.mean(wav, axis=0, dtype=np.float32)
    sr = max(1, int(sample_rate))
    n_samp = int(wav.size)
    hop_100 = max(1, int(round(float(sr) / 100.0)))
    target_t = int(n_frames) if n_frames is not None else int(math.ceil(float(n_samp) / float(hop_100)))
    if target_t <= 0:
        return np.zeros((0, 3), dtype=np.float32)
    if n_samp == 0:
        return np.zeros((target_t, 3), dtype=np.float32)

    global_rms = float(np.sqrt(np.mean(wav.astype(np.float64) ** 2)))
    if not math.isfinite(global_rms) or global_rms < 1e-4:
        return np.zeros((target_t, 3), dtype=np.float32)

    # Zero-phase overlap-save 8th-order Linkwitz-Riley frequency-domain bandpass per band
    n_fft = 16384
    pad = 2048
    hop_blk = n_fft - 2 * pad
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
    nyq = 0.5 * float(sr)
    f_safe = np.maximum(freqs, 1e-3)
    masks = np.empty((3, freqs.size), dtype=np.float32)
    for bi, (f_lo, f_hi) in enumerate(_DRUM_3BAND_HZ):
        hi_c = min(float(f_hi), nyq * 0.98)
        lo_c = min(float(f_lo), hi_c * 0.5)
        hp = 1.0 / (1.0 + np.power(lo_c / f_safe, 8.0))
        lp = 1.0 / (1.0 + np.power(f_safe / hi_c, 8.0))
        m = (hp * lp).astype(np.float32)
        m[0] = 0.0
        masks[bi] = m

    # 500 Hz (2 ms) sub-frame envelopes accumulated directly per block (bounded RAM)
    hop_500 = max(1, int(round(float(sr) / 500.0)))
    n_500 = max(1, int(math.ceil(float(n_samp) / float(hop_500))))
    env_500 = np.zeros((n_500, 3), dtype=np.float32)

    pos = 0
    while pos < n_samp:
        blk_end = min(n_samp, pos + hop_blk)
        src_lo = pos - pad
        src_hi = pos + hop_blk + pad
        buf = np.zeros(n_fft, dtype=np.float32)
        c_lo = max(0, src_lo)
        c_hi = min(n_samp, src_hi)
        if c_hi > c_lo:
            buf[c_lo - src_lo : c_hi - src_lo] = wav[c_lo:c_hi]
        spec_blk = scipy_rfft(buf)
        valid_len = blk_end - pos
        f0_500 = pos // hop_500
        f1_500 = min(n_500, int(math.ceil(float(blk_end) / float(hop_500))))
        for bi in range(3):
            band_sig = scipy_irfft(spec_blk * masks[bi], n=n_fft)[pad : pad + valid_len]
            # Vectorized 2 ms RMS frames within this block
            rel_start = f0_500 * hop_500 - pos
            n_loc = f1_500 - f0_500
            if n_loc <= 0:
                continue
            full_end = rel_start + n_loc * hop_500
            if rel_start == 0 and full_end <= valid_len:
                blk2d = band_sig[:full_end].reshape(n_loc, hop_500)
                rms_v = np.sqrt(np.mean(blk2d * blk2d, axis=1, dtype=np.float64) + 1e-12)
                env_500[f0_500:f1_500, bi] = rms_v.astype(np.float32)
            else:
                for k_i in range(n_loc):
                    s0 = max(0, rel_start + k_i * hop_500)
                    s1 = min(valid_len, rel_start + (k_i + 1) * hop_500)
                    if s1 > s0:
                        seg = band_sig[s0:s1]
                        env_500[f0_500 + k_i, bi] = float(
                            math.sqrt(float(np.mean(seg.astype(np.float64) ** 2)) + 1e-12)
                        )
        pos = blk_end

    # Log-compress normalized to track RMS so dynamics scale cleanly across -30..0 dBFS masters
    norm_env = env_500.astype(np.float64) / max(global_rms, 1e-4)
    log_e = np.log1p(12.0 * norm_env)

    # Multi-scale half-wave-rectified positive onset slope at 500 Hz (2 ms & 6 ms lookback)
    slope_500 = np.zeros_like(log_e)
    if n_500 > 1:
        slope_500[1:] += np.maximum(0.0, log_e[1:] - log_e[:-1])
    if n_500 > 3:
        slope_500[3:] += 0.65 * np.maximum(0.0, log_e[3:] - log_e[:-3])

    # Centered 10 ms bin-max-pooling over [t_k - 5 ms, t_k + 5 ms] (5 sub-frames @ 500 Hz)
    out = np.zeros((target_t, 3), dtype=np.float32)
    for k in range(target_t):
        c500 = k * 5
        lo5 = max(0, c500 - 2)
        hi5 = min(n_500, c500 + 3)
        if hi5 > lo5:
            out[k] = np.max(slope_500[lo5:hi5], axis=0).astype(np.float32)

    # Dead-band-safe active-P95 normalization per band
    p95 = np.zeros(3, dtype=np.float64)
    for bi in range(3):
        col = out[:, bi]
        pos_v = col[col > 1e-4]
        if pos_v.size > 0:
            p95[bi] = float(np.percentile(pos_v, 95))
    max_p95 = float(np.max(p95))
    if max_p95 > 1e-6:
        scale = np.maximum(np.maximum(p95, 0.12 * max_p95), 0.03)
        out = np.clip(out.astype(np.float64) / scale[None, :], 0.0, 4.0).astype(np.float32)
    return out


def attach_drums_3band_to_salience(
    sal: AudioSalience,
    drums_3band_100hz: np.ndarray | None = None,
    *,
    drums_waveform: np.ndarray | None = None,
    sample_rate: int = 48000,
) -> AudioSalience:
    """Attach 100 Hz 3-band drum onset impulses ``(T, 3)`` to an ``AudioSalience``."""
    t_len = int(sal.times_ms.size)
    if drums_3band_100hz is not None:
        arr = _align_3band_length(drums_3band_100hz, t_len)
    elif drums_waveform is not None:
        arr = compute_drums_3band_100hz(drums_waveform, sample_rate=sample_rate, n_frames=t_len)
    else:
        return sal
    return replace(sal, drums_3band_100hz=arr)


def _resolve_drum_3band_curves(
    salience: AudioSalience,
    drums_3band_100hz: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Resolve 100 Hz ``(kick_imp, snare_imp, hat_imp, has_stems)`` aligned to ``salience.times_ms``."""
    t_len = int(salience.times_ms.size)
    src = drums_3band_100hz if drums_3band_100hz is not None else salience.drums_3band_100hz
    if src is not None:
        arr = _align_3band_length(src, t_len)
        kick = np.maximum(0.0, arr[:, 0].astype(np.float64))
        snare = np.maximum(0.0, arr[:, 1].astype(np.float64))
        hat = np.maximum(0.0, arr[:, 2].astype(np.float64))
        if float(np.max(kick)) > 1e-6 or float(np.max(snare)) > 1e-6 or float(np.max(hat)) > 1e-6:
            return kick, snare, hat, True
    # Fallback to mix 4-band flux when stems are unavailable (SPEC-v4_4 §3.4 #1)
    bf = np.asarray(salience.band_flux, dtype=np.float64)
    if bf.ndim == 2 and bf.shape[0] == t_len and bf.shape[1] >= 4:
        kick = np.maximum(0.0, bf[:, 0])
        snare = np.maximum(0.0, 0.35 * bf[:, 1] + 0.65 * bf[:, 2])
        hat = np.maximum(0.0, bf[:, 3])
        return kick, snare, hat, False
    z = np.zeros(t_len, dtype=np.float64)
    return z, z, z, False


def _compute_subbeat_accent_fidelity_from_rows(
    rows: _GroupedRows,
    beat_grid: BeatGrid,
    salience: AudioSalience,
    *,
    drums_3band_100hz: np.ndarray | None = None,
    window_ms: float = 15.0,
) -> float:
    """Sub-beat accent fidelity in [0, 1] on active 1/4th-beat runs (SPEC-v4_4 §3.4 #1)."""
    r_times = rows.times_ms
    n_r = int(r_times.size)
    t_frames = np.asarray(salience.times_ms, dtype=np.float64)
    if n_r < 4 or t_frames.size == 0:
        return 0.5

    kick, snare, _, _ = _resolve_drum_3band_curves(salience, drums_3band_100hz=drums_3band_100hz)
    bl_arr = _local_beat_ms_array(beat_grid, r_times)
    q_arr = np.maximum(bl_arr * 0.25, 10.0)
    dt = np.diff(r_times)
    q_mid = 0.5 * (q_arr[:-1] + q_arr[1:])
    is_q_step = (dt >= 0.80 * q_mid) & (dt <= 1.25 * q_mid)

    # Mark rows belonging to contiguous 1/4th-beat runs of >= 4 rows (>= 3 quarter-beat steps)
    in_q_run = np.zeros(n_r, dtype=bool)
    i = 0
    while i < n_r - 1:
        if not bool(is_q_step[i]):
            i += 1
            continue
        j = i
        while j < n_r - 1 and bool(is_q_step[j]):
            j += 1
        if (j - i) >= 3:
            in_q_run[i : j + 1] = True
        i = j + 1

    if not bool(np.any(in_q_run)):
        return 0.5

    # Gate to active audio mask when available (graceful fallback if mask is all-False in tiny synthetic fixtures)
    act_mask = np.asarray(salience.active_mask, dtype=bool)
    if act_mask.size == t_frames.size and bool(np.any(act_mask)):
        near_f = np.clip(np.searchsorted(t_frames, r_times), 0, t_frames.size - 1)
        in_active_q = in_q_run & act_mask[near_f]
        if int(np.count_nonzero(in_active_q)) >= 4:
            in_q_run = in_active_q

    q_idx = np.flatnonzero(in_q_run)
    if q_idx.size < 4:
        return 0.5

    # Extract local drum onset impulse 0.55 * kick_imp + 0.45 * snare_imp within +/-15 ms
    win_ms = max(1.0, float(window_ms))
    qt = r_times[q_idx]
    f_lo = np.searchsorted(t_frames, qt - win_ms, side="left")
    f_hi = np.searchsorted(t_frames, qt + win_ms, side="right")
    q_imp = np.zeros(q_idx.size, dtype=np.float64)
    for k_i in range(q_idx.size):
        i0 = int(f_lo[k_i])
        i1 = int(f_hi[k_i])
        if i1 > i0:
            k_max = float(np.max(kick[i0:i1]))
            s_max = float(np.max(snare[i0:i1]))
            q_imp[k_i] = 0.55 * k_max + 0.45 * s_max

    q_chords = rows.chord_sizes[q_idx].astype(np.float64)
    q_beats = beat_grid.ms_to_beat(qt)
    win_ids = np.floor(q_beats / 4.0 + 1e-6).astype(np.int64)

    win_scores: list[float] = []
    for wid in np.unique(win_ids):
        sel = np.flatnonzero(win_ids == wid)
        if sel.size < 4:
            continue
        a_w = q_imp[sel]
        if float(np.ptp(a_w)) <= 1e-9:
            continue
        c_w = q_chords[sel]
        rho_s = _safe_spearman(c_w, a_w)
        rho_p = _safe_pearson(c_w, a_w)
        corr = 0.5 * (rho_s + rho_p)
        win_scores.append(float(np.clip(0.5 * (1.0 + corr), 0.0, 1.0)))

    if not win_scores:
        return 0.5
    return float(np.clip(float(np.mean(win_scores)), 0.0, 1.0))


def compute_subbeat_accent_fidelity(
    chart: EvalChart,
    salience: AudioSalience,
    *,
    drums_3band_100hz: np.ndarray | None = None,
    window_ms: float = 15.0,
) -> float:
    """Compute v4.4 ``subbeat_accent_fidelity`` in ``[0, 1]`` on active 1/4th-beat runs.

    Aligns row chord sizes (1..4) against ``0.55 * kick_imp + 0.45 * snare_imp`` within
    ``+/-window_ms`` (default 15 ms), falling back to mix spectral flux when stems are absent.
    Strictly ranks ``42334 > 42244`` on double-snare beats.
    """
    start_ms, _, lane, _, hitsound, _ = _extract_valid_notes(chart)
    if start_ms.size < 4:
        return 0.5
    rows = _group_rows_2ms(start_ms, lane, hitsound)
    return _compute_subbeat_accent_fidelity_from_rows(
        rows,
        chart.beat_grid,
        salience,
        drums_3band_100hz=drums_3band_100hz,
        window_ms=window_ms,
    )


def _compute_beat_gated_motif_consistency_from_rows(
    rows: _GroupedRows,
    beat_grid: BeatGrid,
    audio_ssm: AudioSSMResult,
    *,
    matched_prior_beat_sim: np.ndarray | None = None,
    sim_threshold: float = 0.96,
    ssm_beat_grid: BeatGrid | None = None,
    ssm_crop_offset_ms: float = 0.0,
) -> float:
    """Mirror-invariant 4-subdivision chord-size contour cosine strictly on matched beats >= sim_threshold."""
    beat_sim = (
        matched_prior_beat_sim
        if matched_prior_beat_sim is not None
        else getattr(audio_ssm, "matched_prior_beat_sim", None)
    )
    if beat_sim is None:
        return 0.5
    beat_sim_arr = np.asarray(beat_sim, dtype=np.float32)
    mp_bar = np.asarray(audio_ssm.matched_prior_bar, dtype=np.int32)
    if beat_sim_arr.ndim != 2 or beat_sim_arr.shape[0] == 0 or beat_sim_arr.shape[1] == 0 or mp_bar.size == 0:
        return 0.5

    n_bars = min(int(mp_bar.size), int(beat_sim_arr.shape[0]))
    max_meter = int(beat_sim_arr.shape[1])
    grid_eff = ssm_beat_grid if ssm_beat_grid is not None else beat_grid

    # Build lane-invariant (mirror-invariant!) 4-subdivision chord-size contour [n_0, n_1, n_2, n_3] per (bar, beat)
    contour = np.zeros((n_bars, max_meter, 4), dtype=np.float64)
    r_times = rows.times_ms + float(ssm_crop_offset_ms)
    r_sizes = rows.chord_sizes
    if r_times.size > 0:
        t0_bar0 = float(grid_eff.bar_bounds_ms(0)[0])
        r_bars = grid_eff.bar_index(r_times)
        r_bibs = grid_eff.beat_in_bar(r_times)
        r_meters = grid_eff.meter_at(r_times)
        for i in range(int(r_times.size)):
            b_i = -1 if float(r_times[i]) < t0_bar0 else int(r_bars[i])
            m_i = max(1, int(r_meters[i]))
            q_slot = int(math.floor(float(r_bibs[i]) * 4.0 + 0.5))
            if q_slot >= m_i * 4:
                b_i += 1
                q_slot = 0
            elif q_slot < 0:
                q_slot = 0
            beat_i = q_slot // 4
            sub_j = q_slot % 4
            if 0 <= b_i < n_bars and 0 <= beat_i < max_meter:
                contour[b_i, beat_i, sub_j] += float(r_sizes[i])

    thr_f32 = np.float32(sim_threshold)
    sims: list[float] = []
    for b_i in range(n_bars):
        bp = int(mp_bar[b_i])
        if bp < 0 or bp >= n_bars:
            continue
        t0_b, t1_b = grid_eff.bar_bounds_ms(b_i)
        m_b = min(max_meter, max(1, int(grid_eff.meter_at(0.5 * float(t0_b + t1_b)))))
        for beat_i in range(m_b):
            if not (beat_sim_arr[b_i, beat_i] >= thr_f32):
                continue
            va = contour[b_i, beat_i]
            vb = contour[bp, beat_i]
            na = float(np.linalg.norm(va))
            nb = float(np.linalg.norm(vb))
            if na <= 1e-12 and nb <= 1e-12:
                sims.append(1.0)
            elif na <= 1e-12 or nb <= 1e-12:
                sims.append(0.0)
            else:
                sims.append(float(np.clip(float(np.dot(va, vb)) / (na * nb), 0.0, 1.0)))

    if not sims:
        return 0.5
    return float(np.clip(float(np.mean(sims)), 0.0, 1.0))


def compute_beat_gated_motif_consistency(
    chart: EvalChart,
    audio_ssm: AudioSSMResult,
    *,
    matched_prior_beat_sim: np.ndarray | None = None,
    sim_threshold: float = 0.96,
    ssm_beat_grid: BeatGrid | None = None,
    ssm_crop_offset_ms: float = 0.0,
) -> float:
    """Compute v4.4 ``beat_gated_motif_consistency`` in ``[0, 1]`` (SPEC-v4_4 §3.4 #1).

    Strictly filters to matched beat pairs where ``matched_prior_beat_sim >= 0.96`` (ignoring
    variation beats ``< 0.96``) and computes cosine similarity of the 4-subdivision chord-size
    contour ``[n_0, n_1, n_2, n_3]`` — strictly invariant to horizontal lane mirroring (0123 <-> 3210).
    """
    start_ms, _, lane, _, hitsound, _ = _extract_valid_notes(chart)
    rows = _group_rows_2ms(start_ms, lane, hitsound)
    return _compute_beat_gated_motif_consistency_from_rows(
        rows,
        chart.beat_grid,
        audio_ssm,
        matched_prior_beat_sim=matched_prior_beat_sim,
        sim_threshold=sim_threshold,
        ssm_beat_grid=ssm_beat_grid,
        ssm_crop_offset_ms=ssm_crop_offset_ms,
    )


def compute_note_attack_lag_ms(
    chart: EvalChart,
    salience: AudioSalience,
    *,
    drums_3band_100hz: np.ndarray | None = None,
    max_match_ms: float = 35.0,
) -> dict[str, float | int]:
    """Live timing self-audit helper for training eval and Studio inference.

    Sign convention: ``lag = t_note - t_ref`` (negative = note early before grid/attack,
    positive = note late after grid/attack).
    """
    start_ms, _, lane, _, hitsound, _ = _extract_valid_notes(chart)
    if start_ms.size == 0:
        return {
            "note_vs_grid_median_ms": 0.0,
            "note_vs_grid_abs_median_ms": 0.0,
            "note_vs_drum_attack_median_ms": 0.0,
            "note_vs_drum_attack_abs_median_ms": 0.0,
            "n_matched_drum_rows": 0,
        }

    rows = _group_rows_2ms(start_ms, lane, hitsound)
    r_times = rows.times_ms
    beat_grid = chart.beat_grid

    # 1) Note vs nearest rhythmic grid (1/4th or 1/6th beat, whichever is closer)
    beats = beat_grid.ms_to_beat(r_times)
    b4 = np.rint(beats * 4.0) / 4.0
    b6 = np.rint(beats * 6.0) / 6.0
    b_near = np.where(np.abs(beats - b4) <= np.abs(beats - b6), b4, b6)
    grid_ms = beat_grid.beat_to_ms(b_near)
    err_grid = r_times - grid_ms
    note_vs_grid_median_ms = float(np.median(err_grid))
    note_vs_grid_abs_median_ms = float(np.median(np.abs(err_grid)))

    # 2) Note vs nearest drum attack peak (3-band Kick+Snare peaks when available, else salience.peak_times_ms)
    t_frames = np.asarray(salience.times_ms, dtype=np.float64)
    kick, snare, _, has_3band = _resolve_drum_3band_curves(salience, drums_3band_100hz=drums_3band_100hz)
    attack_times_ms: np.ndarray
    if has_3band and t_frames.size >= 3:
        imp = 0.55 * kick + 0.45 * snare
        dt_ms = float(t_frames[1] - t_frames[0]) if t_frames.size > 1 else 10.0
        dist = max(1, int(round(30.0 / max(dt_ms, 1e-6))))
        pos_imp = imp[imp > 1e-4]
        p95 = float(np.percentile(pos_imp, 95)) if pos_imp.size > 0 else 0.0
        med = float(np.median(imp))
        mad = float(np.median(np.abs(imp - med)))
        h_thr = max(med + 2.0 * 1.4826 * mad, 0.15 * p95, 1e-4)
        pks, _ = find_peaks(imp, height=h_thr, distance=dist)
        if pks.size > 0:
            refined = np.empty(pks.size, dtype=np.float64)
            for idx_p, k in enumerate(pks):
                ki = int(k)
                delta = 0.0
                if 0 < ki < t_frames.size - 1:
                    y_l = float(imp[ki - 1])
                    y_c = float(imp[ki])
                    y_r = float(imp[ki + 1])
                    denom = y_l - 2.0 * y_c + y_r
                    if denom < -1e-12:
                        delta = float(np.clip(0.5 * (y_l - y_r) / denom, -0.5, 0.5))
                refined[idx_p] = float(t_frames[ki]) + delta * dt_ms
            attack_times_ms = refined
        else:
            attack_times_ms = np.asarray(salience.peak_times_ms, dtype=np.float64)
    else:
        attack_times_ms = np.asarray(salience.peak_times_ms, dtype=np.float64)

    if attack_times_ms.size == 0:
        return {
            "note_vs_grid_median_ms": note_vs_grid_median_ms,
            "note_vs_grid_abs_median_ms": note_vs_grid_abs_median_ms,
            "note_vs_drum_attack_median_ms": 0.0,
            "note_vs_drum_attack_abs_median_ms": 0.0,
            "n_matched_drum_rows": 0,
        }

    # Match each row to nearest attack peak within +/-max_match_ms
    idx = np.searchsorted(attack_times_ms, r_times)
    matched_signed: list[float] = []
    max_m = max(1.0, float(max_match_ms))
    for i in range(int(r_times.size)):
        pi = int(idx[i])
        best_abs = float("inf")
        best_signed = 0.0
        if pi > 0:
            s_l = float(r_times[i] - attack_times_ms[pi - 1])
            if abs(s_l) < best_abs:
                best_abs = abs(s_l)
                best_signed = s_l
        if pi < attack_times_ms.size:
            s_r = float(r_times[i] - attack_times_ms[pi])
            if abs(s_r) < best_abs:
                best_abs = abs(s_r)
                best_signed = s_r
        if best_abs <= max_m:
            matched_signed.append(best_signed)

    if not matched_signed:
        return {
            "note_vs_grid_median_ms": note_vs_grid_median_ms,
            "note_vs_grid_abs_median_ms": note_vs_grid_abs_median_ms,
            "note_vs_drum_attack_median_ms": 0.0,
            "note_vs_drum_attack_abs_median_ms": 0.0,
            "n_matched_drum_rows": 0,
        }

    m_arr = np.asarray(matched_signed, dtype=np.float64)
    return {
        "note_vs_grid_median_ms": note_vs_grid_median_ms,
        "note_vs_grid_abs_median_ms": note_vs_grid_abs_median_ms,
        "note_vs_drum_attack_median_ms": float(np.median(m_arr)),
        "note_vs_drum_attack_abs_median_ms": float(np.median(np.abs(m_arr))),
        "n_matched_drum_rows": int(m_arr.size),
    }
