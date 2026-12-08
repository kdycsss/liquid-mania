"""Pure-CPU ArrowVortex-grade constant-BPM, downbeat, and offset tracker.

Zero PyTorch, torchaudio, beat_this, ncps, v4.dataset, protocol, or inference imports.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.signal import find_peaks

from liquid_mania.v4.timing.flux import (
    TimingFeatures,
    _next_pow2,
    compute_global_rms,
    extract_timing_features,
)
from liquid_mania.v4.timing.interface import RedLine, TimingCandidate, TimingResult

_HARMONIC_RATIOS: tuple[float, ...] = (
    0.5,
    2.0 / 3.0,
    0.75,
    1.0,
    4.0 / 3.0,
    1.5,
    2.0,
)
_HALFBEAT_CREDIT: float = 0.50
_QUARTERBEAT_CREDIT: float = 0.45
_FBETA: float = 1.8
_SIGMA_LO: float = 0.45
_SIGMA_HI: float = 0.85


def _circ_phase_dist_ms(a: float, b: float, period: float) -> float:
    d = abs(a - b) % period
    return min(d, period - d)


def _wrap_phase(phi: float, period: float) -> float:
    w = phi % period
    return 0.0 if w >= period else float(w)


def _plateau_prior(bpm: float, bpm_min: float, bpm_max: float) -> float:
    lo = max(115.0, bpm_min)
    hi = min(240.0, bpm_max)
    if lo >= hi:
        return 1.0
    if bpm < lo:
        z = math.log2(bpm / lo) / _SIGMA_LO
        return math.exp(-0.5 * z * z)
    if bpm > hi:
        z = math.log2(bpm / hi) / _SIGMA_HI
        return math.exp(-0.5 * z * z)
    return 1.0


def _fast_phase(
    peak_t: np.ndarray,
    peak_w: np.ndarray,
    bl_ms: float,
    *,
    sigma_ms: float,
    n_bins: int = 200,
) -> float:
    """O(N_p + M) circular Gaussian phase peak via bincount + FFT smoothing."""
    if peak_t.size == 0:
        return 0.0
    ph = np.mod(peak_t, bl_ms)
    scale = float(n_bins) / bl_ms
    b_idx = np.clip(np.floor(ph * scale).astype(np.int64), 0, n_bins - 1)
    hist = np.bincount(b_idx, weights=peak_w, minlength=n_bins).astype(np.float64)

    sigma_bins = max(0.5, sigma_ms * scale)
    # Build circular Gaussian kernel centered at bin 0
    bins = np.arange(n_bins, dtype=np.float64)
    dist = np.minimum(bins, float(n_bins) - bins)
    kernel = np.exp(-0.5 * (dist / sigma_bins) ** 2)
    smooth = np.fft.irfft(np.fft.rfft(hist) * np.fft.rfft(kernel), n=n_bins)

    best_b = int(np.argmax(smooth))
    y0 = float(smooth[(best_b - 1) % n_bins])
    y1 = float(smooth[best_b])
    y2 = float(smooth[(best_b + 1) % n_bins])
    denom = y0 - 2.0 * y1 + y2
    delta = (
        float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
        if abs(denom) > 1e-12
        else 0.0
    )
    return _wrap_phase((float(best_b) + 0.5 + delta) * (bl_ms / float(n_bins)), bl_ms)


def _refine_phase_mean_shift(
    peak_t: np.ndarray,
    peak_w: np.ndarray,
    phi_init: float,
    bl_ms: float,
    *,
    n_iters: int = 5,
    sigma_ms: float = 5.0,
) -> float:
    """Fast O(N_p) Gaussian-weighted circular mean-shift phase polish (< 0.05 ms)."""
    if peak_t.size == 0:
        return _wrap_phase(phi_init, bl_ms)
    phi = _wrap_phase(phi_init, bl_ms)
    w = peak_w.astype(np.float64, copy=False)
    inv_2s2 = 0.5 / (sigma_ms * sigma_ms)
    half_bl = 0.5 * bl_ms

    for _ in range(n_iters):
        d_p = np.mod(peak_t - phi + half_bl, bl_ms) - half_bl
        wk = w * np.exp(-d_p * d_p * inv_2s2)
        denom = float(np.sum(wk))
        if denom <= 1e-12:
            break
        step = float(np.sum(wk * d_p)) / denom
        phi = _wrap_phase(phi + step, bl_ms)
        if abs(step) < 1e-4:
            break
    return phi


def _eval_f1_grid(
    bpm: float,
    phi: float,
    peak_t: np.ndarray,
    peak_w: np.ndarray,
    ref_w: float,
    macro_rms_db: np.ndarray,
    t0_ms: float,
    dt_frame_ms: float,
    t_win_start: float,
    t_win_end: float,
    *,
    tol_override: float | None = None,
) -> tuple[float, float, float]:
    """Compute monotonic partial-credit (F1_grid, P_subdiv, R_occ) in O(N_p + N_beats)."""
    if peak_t.size == 0:
        return 0.0, 0.0, 0.0
    bl = 60000.0 / bpm
    tol = min(20.0, 0.08 * bl) if tol_override is None else tol_override
    half_bl = 0.5 * bl
    quarter_bl = 0.25 * bl

    d_beat = np.abs(np.mod(peak_t - phi + half_bl, bl) - half_bl)
    d_half = np.abs(np.mod(peak_t - (phi + half_bl) + half_bl, bl) - half_bl)
    d_quarter = np.abs(np.mod(peak_t - (phi + quarter_bl) + quarter_bl, half_bl) - quarter_bl)
    on_beat = d_beat <= tol
    half_only = (~on_beat) & (d_half <= tol)
    quarter_only = (~on_beat) & (~half_only) & (d_quarter <= tol)

    w_sum = float(np.sum(peak_w))
    p_subdiv = (
        float(np.sum(peak_w[on_beat]))
        + _HALFBEAT_CREDIT * float(np.sum(peak_w[half_only]))
        + _QUARTERBEAT_CREDIT * float(np.sum(peak_w[quarter_only]))
    ) / max(w_sum, 1e-6)

    k_start = math.ceil((t_win_start - phi) / bl)
    k_end = math.floor((t_win_end - phi) / bl)
    if k_end < k_start:
        return 0.0, p_subdiv, 0.0

    beat_t = phi + np.arange(k_start, k_end + 1, dtype=np.float64) * bl
    f_idx = np.clip(
        np.round((beat_t - t0_ms) / dt_frame_ms).astype(np.int64),
        0,
        macro_rms_db.size - 1,
    )
    active_beats = beat_t[macro_rms_db[f_idx] > -30.0]
    if active_beats.size == 0:
        return 0.0, p_subdiv, 0.0

    lo = np.searchsorted(peak_t, active_beats - tol, side="left")
    hi = np.searchsorted(peak_t, active_beats + tol, side="right")
    cnt = hi - lo

    w_near = np.zeros(active_beats.size, dtype=np.float64)
    has_one = cnt == 1
    if np.any(has_one):
        w_near[has_one] = peak_w[lo[has_one]]
    has_two = cnt == 2
    if np.any(has_two):
        l2 = lo[has_two]
        w_near[has_two] = np.maximum(peak_w[l2], peak_w[l2 + 1])
    has_more = cnt > 2
    if np.any(has_more):
        for i in np.flatnonzero(has_more):
            w_near[i] = float(np.max(peak_w[lo[i] : hi[i]]))

    r_occ = float(np.mean(np.minimum(1.0, w_near / ref_w)))
    b2 = _FBETA * _FBETA
    f_beta = ((1.0 + b2) * p_subdiv * r_occ) / max(b2 * p_subdiv + r_occ, 1e-6)
    return float(f_beta), float(p_subdiv), float(r_occ)


def _wls_refine(
    bpm_init: float,
    peak_t: np.ndarray,
    peak_w: np.ndarray,
    bpm_min: float,
    bpm_max: float,
    *,
    n_iters: int = 3,
) -> tuple[float, float]:
    """Closed-form O(N_p) full-track WLS beat-line fit with finite & range guards."""
    bpm = bpm_init
    bl = 60000.0 / bpm
    phi = _fast_phase(peak_t, peak_w, bl, sigma_ms=5.0)
    w_all = peak_w.astype(np.float64, copy=False)

    for it in range(n_iters):
        tol = min(25.0, 0.12 * bl) if it == 0 else 15.0
        n_p = np.round((peak_t - phi) / bl)
        err = np.abs(peak_t - (phi + n_p * bl))
        mask = err <= tol
        if int(np.sum(mask)) < 2:
            break
        ns = n_p[mask]
        if np.unique(ns).size < 2:
            break
        ts = peak_t[mask]
        ws = w_all[mask]
        w_sum = float(np.sum(ws))
        if w_sum <= 1e-12:
            break
        n_bar = float(np.sum(ws * ns)) / w_sum
        t_bar = float(np.sum(ws * ts)) / w_sum
        dn = ns - n_bar
        denom = float(np.sum(ws * dn * dn))
        if denom <= 1e-12:
            break
        bl_fit = float(np.sum(ws * dn * (ts - t_bar))) / denom
        if not (math.isfinite(bl_fit) and bl_fit > 0.0):
            break
        bpm_fit = 60000.0 / bl_fit
        if not (math.isfinite(bpm_fit) and bpm_min <= bpm_fit <= bpm_max):
            break
        phi_fit = _wrap_phase(t_bar - bl_fit * n_bar, bl_fit)
        bpm, bl, phi = bpm_fit, bl_fit, phi_fit

    return bpm, phi


def _nms_bpms(
    scored: list[tuple[float, float, float]],
    *,
    min_sep_bpm: float = 1.5,
    max_k: int = 5,
) -> list[tuple[float, float, float]]:
    """Non-maximum suppression on (score, bpm, phi) sorted descending by score."""
    ordered = sorted(scored, key=lambda item: (item[0], -abs(item[1] - 150.0)), reverse=True)
    kept: list[tuple[float, float, float]] = []
    for item in ordered:
        if all(abs(item[1] - prev[1]) >= min_sep_bpm for prev in kept):
            kept.append(item)
            if len(kept) >= max_k:
                break
    return kept


def _highest_salience_window(
    onset_env: np.ndarray,
    fps: float,
    win_sec: float,
) -> tuple[int, int]:
    n = onset_env.size
    w_len = min(n, max(1, int(round(win_sec * fps))))
    if w_len >= n:
        return 0, n
    cs = np.concatenate([[0.0], np.cumsum(onset_env.astype(np.float64))])
    sums = cs[w_len:] - cs[:-w_len]
    s = int(np.argmax(sums))
    return s, s + w_len


def _distributed_salience_windows(
    onset_env: np.ndarray,
    fps: float,
    win_sec: float,
    n_segments: int = 3,
) -> list[tuple[int, int]]:
    """Return up to n_segments highest-salience windows across non-overlapping track thirds.

    Prevents a busy non-beat intro/breakdown from hijacking AC seed screening while
    keeping every screening window <= win_sec (zero 60 s coarse phase smear).
    """
    n = onset_env.size
    w_len = min(n, max(1, int(round(win_sec * fps))))
    if w_len >= n or n < w_len * 2:
        return [_highest_salience_window(onset_env, fps, win_sec)]

    cs = np.concatenate([[0.0], np.cumsum(onset_env.astype(np.float64))])
    windows: list[tuple[int, int]] = []
    seg_len = n // n_segments
    if seg_len < w_len:
        # Track is between 2x and 3x win_sec: take best window in first and second half
        n_segments = 2
        seg_len = n // 2

    for seg_idx in range(n_segments):
        seg_s = seg_idx * seg_len
        seg_e = n if seg_idx == n_segments - 1 else (seg_idx + 1) * seg_len
        if seg_e - seg_s < w_len:
            continue
        sub_sums = cs[seg_s + w_len : seg_e + 1] - cs[seg_s : seg_e - w_len + 1]
        best_rel = int(np.argmax(sub_sums))
        s = seg_s + best_rel
        windows.append((s, s + w_len))
    return windows or [_highest_salience_window(onset_env, fps, win_sec)]


def _ac_seeds(
    onset_env: np.ndarray,
    fps: float,
    bpm_min: float,
    bpm_max: float,
) -> list[float]:
    """Bounded FFT onset autocorrelation seeder with narrow-range uniform fallback."""
    n = onset_env.size
    n_ac = _next_pow2(max(2, 2 * n))
    spec = np.fft.rfft(onset_env.astype(np.float64), n=n_ac)
    ac = np.fft.irfft(spec.real * spec.real + spec.imag * spec.imag, n=n_ac)[:n]

    lag_min = max(2, math.floor(fps * 60.0 / bpm_max))
    lag_max = min(n // 2, math.ceil(fps * 60.0 / bpm_min))
    raw_seeds: list[float] = []

    if lag_max > lag_min + 2:
        seg = ac[lag_min : lag_max + 1]
        pks, _ = find_peaks(seg, distance=2)
        if pks.size > 0:
            top_order = pks[np.argsort(seg[pks])[::-1][:12]]
            for idx_l in top_order:
                y0 = float(seg[idx_l - 1])
                y1 = float(seg[idx_l])
                y2 = float(seg[idx_l + 1])
                denom = y0 - 2.0 * y1 + y2
                delta = (
                    float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
                    if abs(denom) > 1e-12
                    else 0.0
                )
                lag_f = float(lag_min + int(idx_l)) + delta
                if lag_f > 1.0:
                    b_ac = 60.0 * fps / lag_f
                    for mult in (0.5, 1.0, 2.0):
                        bm = b_ac * mult
                        if bpm_min <= bm <= bpm_max:
                            raw_seeds.append(float(bm))

    if not raw_seeds:
        if bpm_max - bpm_min < 2.0:
            return [0.5 * (bpm_min + bpm_max)]
        count = max(2, int(math.ceil((bpm_max - bpm_min) / 2.0)) + 1)
        return [float(b) for b in np.linspace(bpm_min, bpm_max, count)]

    # Deduplicate seeds within 0.5 BPM deterministically
    raw_seeds.sort()
    deduped: list[float] = [raw_seeds[0]]
    for b in raw_seeds[1:]:
        if b - deduped[-1] >= 0.5:
            deduped.append(b)
    return deduped


def _resolve_half_beat_phase(bpm: float, phi: float, feats: TimingFeatures) -> float:
    """Resolve 1/2-beat (red vs blue) phase ambiguity when crisp off-beats beat a split kick/reverse-bass."""
    bl = 60000.0 / bpm
    phi0 = _wrap_phase(phi, bl)
    times_ms = feats.times_ms
    if times_ms.size < 8:
        return phi0

    t0_ms = float(times_ms[0])
    dur_ms = float(times_ms[-1])
    dt_ms = 1000.0 / feats.fps
    n_f = int(times_ms.size)
    o_low = feats.onset_low
    oe = feats.onset_env
    mac = feats.macro_rms_db

    w_pre = max(1, int(round(15.0 / dt_ms)))
    w_fwd = max(2, int(round(min(65.0, 0.25 * bl) / dt_ms)))
    w_near = max(1, int(round(20.0 / dt_ms)))

    def _eval_phase(ph: float) -> tuple[float, float]:
        beats = np.arange(ph, dur_ms - 0.5 * bl, bl, dtype=np.float64)
        if beats.size < 4:
            return 0.0, 0.0
        cf = np.clip(np.round((beats - t0_ms) / dt_ms).astype(np.int64), 0, n_f - 1)
        cf = cf[mac[cf] > -30.0]
        if cf.size < 4:
            return 0.0, 0.0
        low_fwd = float(
            np.mean(
                [float(np.max(o_low[max(0, int(c) - w_pre) : min(n_f, int(c) + w_fwd + 1)])) for c in cf]
            )
        )
        oe_pk = float(
            np.mean(
                [float(np.max(oe[max(0, int(c) - w_near) : min(n_f, int(c) + w_near + 1)])) for c in cf]
            )
        )
        return low_fwd, oe_pk

    phi_half = _wrap_phase(phi0 + 0.5 * bl, bl)
    low0, oe0 = _eval_phase(phi0)
    low5, oe5 = _eval_phase(phi_half)

    if low5 >= 0.10 and low5 > 1.20 * low0 and oe5 >= 0.40 * oe0:
        # Polish onto the true beat's crisp transient peak (bounded <= 12 ms so delayed bass tail cannot pull)
        polished = _refine_phase_mean_shift(feats.peak_times_ms, feats.peak_weights, phi_half, bl, sigma_ms=4.0)
        if _circ_phase_dist_ms(polished, phi_half, bl) <= 12.0:
            return polished
        return phi_half
    return phi0


def _lock_downbeat(bpm: float, phi: float, feats: TimingFeatures) -> float:
    """Phase-sensitive 4/4 downbeat lock combining low-band kick onset + inter-beat spectral delta."""
    bl = 60000.0 / bpm
    times_ms = feats.times_ms
    t0_ms = float(times_ms[0])
    dur_ms = float(times_ms[-1])
    dt_frame_ms = 1000.0 / feats.fps

    n_beats = int(math.floor((dur_ms - phi) / bl)) + 1
    if n_beats < 6:
        return _wrap_phase(phi, bl)

    n_int = ((n_beats - 2) // 4) * 4
    if n_int < 4:
        return _wrap_phase(phi, bl)

    beat_indices = np.arange(1, 1 + n_int, dtype=np.int64)
    beat_t = phi + beat_indices.astype(np.float64) * bl

    # 1. Low-band kick onset O_low(t_n): max within +-25 ms
    o_low = feats.onset_low
    half_win = max(1, int(round(25.0 / dt_frame_ms)))
    center_f = np.clip(np.round((beat_t - t0_ms) / dt_frame_ms).astype(np.int64), 0, o_low.size - 1)
    low_vals = np.empty(n_int, dtype=np.float64)
    for idx, cf in enumerate(center_f):
        s_i = max(0, int(cf) - half_win)
        e_i = min(o_low.size, int(cf) + half_win + 1)
        low_vals[idx] = float(np.max(o_low[s_i:e_i]))

    # 2. Coarse inter-beat timbral change Delta_spec(t_n): L1 distance of mean band_log_energy
    #    over [t_n, t_n + bl) vs [t_n - bl, t_n) via O(1) prefix sums!
    ble = feats.band_log_energy.astype(np.float64)
    cs = np.vstack([np.zeros((1, 4), dtype=np.float64), np.cumsum(ble, axis=0)])
    n_f = ble.shape[0]
    f_prev = np.clip(np.round((beat_t - bl - t0_ms) / dt_frame_ms).astype(np.int64), 0, n_f)
    f_curr = np.clip(np.round((beat_t - t0_ms) / dt_frame_ms).astype(np.int64), 0, n_f)
    f_next = np.clip(np.round((beat_t + bl - t0_ms) / dt_frame_ms).astype(np.int64), 0, n_f)

    cnt_prev = np.maximum(f_curr - f_prev, 1)[:, None]
    cnt_next = np.maximum(f_next - f_curr, 1)[:, None]
    mean_prev = (cs[f_curr] - cs[f_prev]) / cnt_prev
    mean_next = (cs[f_next] - cs[f_curr]) / cnt_next
    spec_vals = np.sum(np.abs(mean_next - mean_prev), axis=1)

    low_norm = low_vals / max(float(np.percentile(low_vals, 95)), 1e-6)
    spec_norm = spec_vals / max(float(np.percentile(spec_vals, 95)), 1e-6)
    combined = 0.6 * low_norm + 0.4 * spec_norm

    scores_d = np.array(
        [float(np.mean(combined[(beat_indices % 4) == d])) for d in range(4)],
        dtype=np.float64,
    )
    d_star = int(np.argmax(scores_d))
    return _wrap_phase(_wrap_phase(phi, bl) + float(d_star) * bl, 4.0 * bl)


def _check_variable_bpm(
    pred_bpm: float,
    auto_phi: float,
    feats: TimingFeatures,
    dur_sec: float,
) -> bool:
    """O(1)-per-window non-circular triple drift gate (verse/chorus & breakdown safe)."""
    win_sec = 15.0
    hop_sec = 7.5
    if dur_sec < win_sec + hop_sec:
        return False

    times_ms = feats.times_ms
    t0_ms = float(times_ms[0])
    dt_frame_ms = 1000.0 / feats.fps
    fps = feats.fps
    n_f = times_ms.size

    win_bounds: list[tuple[int, int, float, float]] = []
    start_sec = 0.0
    while start_sec + win_sec <= dur_sec + 1e-9:
        s_i = max(0, int(round(start_sec * fps)))
        e_i = min(n_f, int(round((start_sec + win_sec) * fps)))
        if e_i > s_i:
            win_bounds.append((s_i, e_i, start_sec * 1000.0, (start_sec + win_sec) * 1000.0))
        start_sec += hop_sec

    if len(win_bounds) < 2:
        return False

    rms_sq = feats.norm_frame_rms.astype(np.float64) ** 2
    o_env = feats.onset_env.astype(np.float64)
    win_rms_db = np.array(
        [10.0 * math.log10(max(float(np.mean(rms_sq[s:e])), 1e-12)) for s, e, _, _ in win_bounds],
        dtype=np.float64,
    )
    win_sal = np.array(
        [float(np.mean(o_env[s:e])) for s, e, _, _ in win_bounds],
        dtype=np.float64,
    )
    sal_thr = 0.45 * float(np.percentile(win_sal, 75))
    active = (win_sal >= sal_thr) & (win_rms_db > -25.0)
    if int(np.sum(active)) < 2:
        return False

    bl = 60000.0 / pred_bpm
    tol_w = min(20.0, 0.12 * bl)
    peak_t = feats.peak_times_ms
    peak_w = feats.peak_weights

    n_w = len(win_bounds)
    dphi = np.zeros(n_w, dtype=np.float64)
    p_subdiv = np.zeros(n_w, dtype=np.float64)
    r_occ = np.zeros(n_w, dtype=np.float64)
    r_occ_local = np.zeros(n_w, dtype=np.float64)

    for w_idx, (_, _, t_s, t_e) in enumerate(win_bounds):
        if not active[w_idx]:
            continue
        p_lo = int(np.searchsorted(peak_t, t_s, side="left"))
        p_hi = int(np.searchsorted(peak_t, t_e, side="right"))
        wt = peak_t[p_lo:p_hi]
        ww = peak_w[p_lo:p_hi]
        if wt.size < 4:
            active[w_idx] = False
            continue
        phi_w = _fast_phase(wt, ww, bl, sigma_ms=5.0)
        dphi[w_idx] = _circ_phase_dist_ms(phi_w, auto_phi, bl)
        ref_w_w = max(float(np.percentile(ww, 90)), 1e-6)
        _, ps_w, ro_w = _eval_f1_grid(
            pred_bpm,
            auto_phi,
            wt,
            ww,
            ref_w_w,
            feats.macro_rms_db,
            t0_ms,
            dt_frame_ms,
            t_s,
            t_e,
            tol_override=tol_w,
        )
        _, _, ro_loc = _eval_f1_grid(
            pred_bpm,
            phi_w,
            wt,
            ww,
            ref_w_w,
            feats.macro_rms_db,
            t0_ms,
            dt_frame_ms,
            t_s,
            t_e,
            tol_override=tol_w,
        )
        p_subdiv[w_idx] = ps_w
        r_occ[w_idx] = ro_w
        r_occ_local[w_idx] = ro_loc

    if int(np.sum(active)) < 2:
        return False

    ref_subdiv = max(float(np.percentile(p_subdiv[active], 90)), 0.30)
    ref_occ = max(float(np.percentile(r_occ[active], 90)), 0.30)
    phase_shifted = (
        (dphi > 20.0)
        & (r_occ_local >= 0.45)
        & (r_occ < 0.72 * np.maximum(r_occ_local, 1e-6))
    )
    flagged = active & (
        phase_shifted
        | (p_subdiv < 0.50 * ref_subdiv)
        | (r_occ < 0.55 * ref_occ)
    )
    return bool(np.any(flagged[:-1] & flagged[1:]))


class ArrowVortexTimingEngine:
    """Deterministic, pure-CPU constant-BPM, downbeat, and offset tracker."""

    def analyze(
        self,
        waveform: np.ndarray,
        sample_rate: int,
        *,
        bpm_range: tuple[float, float] = (70.0, 320.0),
        user_bpm: float | None = None,
        user_offset_ms: float | None = None,
        max_duration_sec: float = 360.0,
    ) -> TimingResult:
        """Analyze mono audio waveform and return constant-BPM TimingResult."""
        # Validate O(1) scalar arguments and DoS duration/shape bounds BEFORE full-array copy/scan!
        if (
            isinstance(sample_rate, bool)
            or not isinstance(sample_rate, (int, np.integer))
            or not (8000 <= int(sample_rate) <= 192000)
        ):
            raise ValueError(f"sample_rate must be an int in [8000, 192000], got {sample_rate!r}")
        sr = int(sample_rate)

        max_dur = float(max_duration_sec)
        if not (math.isfinite(max_dur) and max_dur > 0.0):
            raise ValueError(f"max_duration_sec must be finite and > 0, got {max_duration_sec}")

        if len(bpm_range) != 2:
            raise ValueError(f"bpm_range must have length 2, got {bpm_range!r}")
        bpm_min, bpm_max = float(bpm_range[0]), float(bpm_range[1])
        if not (
            math.isfinite(bpm_min)
            and math.isfinite(bpm_max)
            and 20.0 <= bpm_min < bpm_max <= 600.0
        ):
            raise ValueError(
                f"Invalid bpm_range={bpm_range!r}; require 20.0 <= min < max <= 600.0"
            )

        u_bpm: float | None = None
        if user_bpm is not None:
            u_bpm = float(user_bpm)
            if not (math.isfinite(u_bpm) and 20.0 <= u_bpm <= 600.0):
                raise ValueError(f"user_bpm must be finite in [20.0, 600.0], got {user_bpm}")

        u_off: float | None = None
        if user_offset_ms is not None:
            u_off = float(user_offset_ms)
            if not (math.isfinite(u_off) and abs(u_off) <= max_dur * 1000.0):
                raise ValueError(
                    f"user_offset_ms must be finite with |offset| <= {max_dur * 1000.0}, got {user_offset_ms}"
                )

        raw_wav = np.asarray(waveform)
        if raw_wav.ndim != 1:
            raise ValueError(f"Expected 1D mono waveform, got shape={raw_wav.shape}")
        dur_sec = float(raw_wav.size) / float(sr)
        if dur_sec > max_dur + 1e-9:
            raise ValueError(
                f"Waveform duration {dur_sec:.2f}s exceeds max_duration_sec={max_dur:.2f}s"
            )

        wav = np.asarray(raw_wav, dtype=np.float32)
        if not np.all(np.isfinite(wav)):
            raise ValueError("Waveform contains NaN or Inf values")

        # Full override short-circuit (even on short/silent fixtures)
        if u_bpm is not None and u_off is not None:
            return TimingResult(
                red_lines=(RedLine(time_ms=u_off, bpm=u_bpm, meter=4),),
                primary_bpm=u_bpm,
                primary_offset_ms=u_off,
                confidence=1.0,
                is_variable_bpm=False,
                backend="user_override",
                candidates=(TimingCandidate(bpm=u_bpm, offset_ms=u_off, score=1.0),),
            )

        def _degenerate_result() -> TimingResult:
            if u_bpm is not None:
                return TimingResult(
                    red_lines=(RedLine(time_ms=0.0, bpm=u_bpm, meter=4),),
                    primary_bpm=u_bpm,
                    primary_offset_ms=0.0,
                    confidence=0.0,
                    is_variable_bpm=False,
                    backend="user_override",
                    candidates=(),
                )
            if u_off is not None:
                return TimingResult(
                    red_lines=(RedLine(time_ms=u_off, bpm=120.0, meter=4),),
                    primary_bpm=120.0,
                    primary_offset_ms=u_off,
                    confidence=0.0,
                    is_variable_bpm=False,
                    backend="user_override",
                    candidates=(),
                )
            return TimingResult(
                red_lines=(RedLine(time_ms=0.0, bpm=120.0, meter=4),),
                primary_bpm=120.0,
                primary_offset_ms=0.0,
                confidence=0.0,
                is_variable_bpm=False,
                backend="degenerate_fallback",
                candidates=(),
            )

        win = _next_pow2(int(round(0.020 * sr)))
        if dur_sec < 5.0 or wav.size < win:
            return _degenerate_result()
        global_rms = compute_global_rms(wav)
        if global_rms < 1e-5:
            return _degenerate_result()

        feats = extract_timing_features(wav, sr, global_rms=global_rms)
        peak_t = feats.peak_times_ms
        peak_w = feats.peak_weights
        if peak_t.size < 4 or feats.times_ms.size == 0:
            return _degenerate_result()

        t0_ms = float(feats.times_ms[0])
        t_end_ms = float(feats.times_ms[-1])
        dt_frame_ms = 1000.0 / feats.fps
        ref_w_full = max(float(np.percentile(peak_w, 90)), 1e-6)

        # Partial user_bpm-only override: bypass bpm_range, find phase + downbeat + drift
        if u_bpm is not None:
            bl_u = 60000.0 / u_bpm
            phi_coarse = _fast_phase(peak_t, peak_w, bl_u, sigma_ms=5.0)
            phi_ref = _refine_phase_mean_shift(peak_t, peak_w, phi_coarse, bl_u)
            phi_beat = _resolve_half_beat_phase(u_bpm, phi_ref, feats)
            f1_u, _, _ = _eval_f1_grid(
                u_bpm,
                phi_ref,
                peak_t,
                peak_w,
                ref_w_full,
                feats.macro_rms_db,
                t0_ms,
                dt_frame_ms,
                t0_ms,
                t_end_ms,
            )
            off_db = _lock_downbeat(u_bpm, phi_beat, feats)
            is_var = _check_variable_bpm(u_bpm, phi_ref, feats, dur_sec)
            conf = float(np.clip(f1_u, 0.0, 1.0))
            return TimingResult(
                red_lines=(RedLine(time_ms=off_db, bpm=u_bpm, meter=4),),
                primary_bpm=u_bpm,
                primary_offset_ms=off_db,
                confidence=conf,
                is_variable_bpm=is_var,
                backend="user_override",
                candidates=(TimingCandidate(bpm=u_bpm, offset_ms=off_db, score=conf),),
            )

        # Step 3.1: Screen AC seeds across up to 3 distributed 15 s windows (prevents intro hijack
        # while staying <= 15 s for zero 60 s coarse smear!), then coarse-sweep top-6 on each seed's
        # strongest 15 s window.
        win15_slices: list[tuple[np.ndarray, np.ndarray, float, float, float]] = []
        for s15, e15 in _distributed_salience_windows(feats.onset_env, feats.fps, 15.0, n_segments=3):
            t15_s, t15_e = float(feats.times_ms[s15]), float(feats.times_ms[e15 - 1])
            p15_lo = int(np.searchsorted(peak_t, t15_s, side="left"))
            p15_hi = int(np.searchsorted(peak_t, t15_e, side="right"))
            pt15, pw15 = peak_t[p15_lo:p15_hi], peak_w[p15_lo:p15_hi]
            if pt15.size >= 4:
                win15_slices.append((pt15, pw15, max(float(np.percentile(pw15, 90)), 1e-6), t15_s, t15_e))
        if not win15_slices:
            win15_slices.append((peak_t, peak_w, ref_w_full, t0_ms, t_end_ms))

        ac_list = _ac_seeds(feats.onset_env, feats.fps, bpm_min, bpm_max)
        screened_ac: list[tuple[float, float, float]] = []
        seed_best_win: dict[float, int] = {}
        for b in ac_list:
            bl_b = 60000.0 / b
            w_scores: list[float] = []
            best_w_idx = 0
            best_w_sc = -1.0
            best_w_phi = 0.0
            for w_idx, (pt_w, pw_w, rw_w, ts_w, te_w) in enumerate(win15_slices):
                phi_w = _fast_phase(pt_w, pw_w, bl_b, sigma_ms=9.0)
                f1_w, _, _ = _eval_f1_grid(
                    b, phi_w, pt_w, pw_w, rw_w, feats.macro_rms_db, t0_ms, dt_frame_ms, ts_w, te_w
                )
                w_scores.append(f1_w)
                if f1_w > best_w_sc:
                    best_w_sc = f1_w
                    best_w_idx = w_idx
                    best_w_phi = phi_w
            mean_sc = float(np.mean(w_scores))
            screened_ac.append((mean_sc, b, best_w_phi))
            seed_best_win[b] = best_w_idx

        top_ac_centers = _nms_bpms(screened_ac, min_sep_bpm=1.5, max_k=6)

        coarse_evals: dict[float, tuple[float, float]] = {}
        seen_coarse: set[tuple[int, float]] = set()
        for _, b_center, _ in top_ac_centers:
            w_idx = seed_best_win[b_center]
            pt15, pw15, ref_w15, t15_s, t15_e = win15_slices[w_idx]
            span = max(2.0, 0.025 * b_center)
            lo_b = max(bpm_min, b_center - span)
            hi_b = min(bpm_max, b_center + span)
            n_pts = max(1, int(round((hi_b - lo_b) / 0.20)) + 1)
            for b_raw in np.linspace(lo_b, hi_b, n_pts):
                b = min(bpm_max, max(bpm_min, round(float(b_raw), 2)))
                if (w_idx, b) in seen_coarse:
                    continue
                seen_coarse.add((w_idx, b))
                phi = _fast_phase(pt15, pw15, 60000.0 / b, sigma_ms=9.0)
                f1, _, _ = _eval_f1_grid(
                    b, phi, pt15, pw15, ref_w15, feats.macro_rms_db, t0_ms, dt_frame_ms, t15_s, t15_e
                )
                if b not in coarse_evals or f1 > coarse_evals[b][0]:
                    coarse_evals[b] = (f1, phi)

        top6_15s = _nms_bpms(
            [(sc, b, phi) for b, (sc, phi) in coarse_evals.items()],
            min_sep_bpm=1.5,
            max_k=6,
        )

        # Step 3.2: Wide-lobe 45 s polish (+-0.60 BPM @ 0.05 BPM) preserving top global AC
        # centers + nearest half-integer WLS seeds so narrow full-track main lobes are never skipped.
        s45, e45 = _highest_salience_window(feats.onset_env, feats.fps, 45.0)
        t45_s, t45_e = float(feats.times_ms[s45]), float(feats.times_ms[e45 - 1])
        p45_lo = int(np.searchsorted(peak_t, t45_s, side="left"))
        p45_hi = int(np.searchsorted(peak_t, t45_e, side="right"))
        pt45, pw45 = peak_t[p45_lo:p45_hi], peak_w[p45_lo:p45_hi]
        if pt45.size < 4:
            pt45, pw45, t45_s, t45_e = peak_t, peak_w, t0_ms, t_end_ms
        ref_w45 = max(float(np.percentile(pw45, 90)), 1e-6)

        polish_centers: list[float] = [b0 for _, b0, _ in top6_15s]
        for _, bc, _ in top_ac_centers:
            if len(polish_centers) >= 8:
                break
            if all(abs(bc - existing) >= 1.0 for existing in polish_centers):
                polish_centers.append(bc)

        raw_wls_seeds: list[float] = []
        seen_45: dict[float, float] = {}
        for b0 in polish_centers:
            lo_b = max(bpm_min, b0 - 0.60)
            hi_b = min(bpm_max, b0 + 0.60)
            n_pts = max(1, int(round((hi_b - lo_b) / 0.05)) + 1)
            best_b_local, best_sc_local = b0, -1.0
            for b_raw in np.linspace(lo_b, hi_b, n_pts):
                b = min(bpm_max, max(bpm_min, round(float(b_raw), 3)))
                if b not in seen_45:
                    phi = _fast_phase(pt45, pw45, 60000.0 / b, sigma_ms=6.0)
                    f1, _, _ = _eval_f1_grid(
                        b, phi, pt45, pw45, ref_w45, feats.macro_rms_db, t0_ms, dt_frame_ms, t45_s, t45_e
                    )
                    seen_45[b] = f1
                if seen_45[b] > best_sc_local:
                    best_sc_local = seen_45[b]
                    best_b_local = b
            raw_wls_seeds.append(best_b_local)
            b_half = round(best_b_local * 2.0) / 2.0
            if bpm_min <= b_half <= bpm_max and abs(b_half - best_b_local) > 0.02:
                raw_wls_seeds.append(b_half)

        raw_wls_seeds.sort()
        polished_seeds: list[float] = []
        for bs in raw_wls_seeds:
            if not polished_seeds or (bs - polished_seeds[-1]) >= 0.05:
                polished_seeds.append(bs)

        # Step 3.3: 3-iteration full-track WLS beat-line fit -> top-4
        wls_primary: list[tuple[float, float, float]] = []
        for b_seed in polished_seeds:
            b_fit, phi_fit = _wls_refine(b_seed, peak_t, peak_w, bpm_min, bpm_max, n_iters=3)
            f1_full, _, _ = _eval_f1_grid(
                b_fit,
                phi_fit,
                peak_t,
                peak_w,
                ref_w_full,
                feats.macro_rms_db,
                t0_ms,
                dt_frame_ms,
                t0_ms,
                t_end_ms,
            )
            sc = float(np.clip(f1_full * _plateau_prior(b_fit, bpm_min, bpm_max), 0.0, 1.0))
            wls_primary.append((sc, b_fit, phi_fit))

        top4_wls = _nms_bpms(wls_primary, min_sep_bpm=0.5, max_k=4)

        # Step 3.4: Expand WLS-refined top-4 across harmonic ratios R + 2 WLS iters each
        harm_seeds: list[float] = []
        for _, b_ref, _ in top4_wls:
            for r in _HARMONIC_RATIOS:
                bh = b_ref * r
                if bpm_min <= bh <= bpm_max:
                    harm_seeds.append(bh)

        harm_seeds.sort()
        dedup_harm: list[float] = []
        for bh in harm_seeds:
            if not dedup_harm or (bh - dedup_harm[-1]) >= 0.05:
                dedup_harm.append(bh)

        full_pool: list[tuple[float, float, float]] = list(wls_primary)
        for bh in dedup_harm:
            if any(abs(bh - existing[1]) < 0.05 for existing in wls_primary):
                continue
            b_fit, phi_fit = _wls_refine(bh, peak_t, peak_w, bpm_min, bpm_max, n_iters=2)
            f1_full, _, _ = _eval_f1_grid(
                b_fit,
                phi_fit,
                peak_t,
                peak_w,
                ref_w_full,
                feats.macro_rms_db,
                t0_ms,
                dt_frame_ms,
                t0_ms,
                t_end_ms,
            )
            sc = float(np.clip(f1_full * _plateau_prior(b_fit, bpm_min, bpm_max), 0.0, 1.0))
            full_pool.append((sc, b_fit, phi_fit))

        # Step 4: Final NMS top-K <= 5 & calibrated non-harmonic margin confidence
        top_k = _nms_bpms(full_pool, min_sep_bpm=1.5, max_k=5)
        score_top1, bpm_top1, phi_top1 = top_k[0]

        non_harm_scores = [
            sc
            for sc, b, _ in full_pool
            if min(abs(b / (r * bpm_top1) - 1.0) for r in _HARMONIC_RATIOS) > 0.03
        ]
        score_top2_nh = max(non_harm_scores) if non_harm_scores else 0.0
        margin_factor = float(np.clip(0.5 + 2.0 * (score_top1 - score_top2_nh), 0.0, 1.0))
        confidence = float(np.clip(score_top1 * margin_factor, 0.0, 1.0))

        # Step 5: Half-beat kick disambiguation + downbeat lock across ALL top-K candidates
        locked_candidates: list[TimingCandidate] = []
        auto_phi = phi_top1
        for k_idx, (sc_k, bpm_k, phi_k) in enumerate(top_k):
            bl_k = 60000.0 / bpm_k
            phi_polished = _refine_phase_mean_shift(peak_t, peak_w, phi_k, bl_k)
            if k_idx == 0:
                auto_phi = phi_polished
            phi_beat = _resolve_half_beat_phase(bpm_k, phi_polished, feats)
            off_k = _lock_downbeat(bpm_k, phi_beat, feats)
            locked_candidates.append(
                TimingCandidate(bpm=bpm_k, offset_ms=off_k, score=sc_k)
            )

        # Step 6: Drift check strictly against auto-detected (bpm_top1, auto_phi)
        is_variable = _check_variable_bpm(bpm_top1, auto_phi, feats, dur_sec)

        if u_off is not None:
            return TimingResult(
                red_lines=(RedLine(time_ms=u_off, bpm=bpm_top1, meter=4),),
                primary_bpm=bpm_top1,
                primary_offset_ms=u_off,
                confidence=confidence,
                is_variable_bpm=is_variable,
                backend="user_override",
                candidates=tuple(locked_candidates),
            )

        primary_offset_ms = locked_candidates[0].offset_ms
        return TimingResult(
            red_lines=(RedLine(time_ms=primary_offset_ms, bpm=bpm_top1, meter=4),),
            primary_bpm=bpm_top1,
            primary_offset_ms=primary_offset_ms,
            confidence=confidence,
            is_variable_bpm=is_variable,
            backend="arrowvortex",
            candidates=tuple(locked_candidates),
        )
