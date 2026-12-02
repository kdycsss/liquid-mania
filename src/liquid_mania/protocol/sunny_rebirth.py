"""First-principles Sunny Star Rating Rebirth (Feb 2025) & Interlude physics engine.

Implements Sunny's O(N(K + log N)) corner-accelerated VSRG difficulty physics
(J_bar, X_bar, P_bar, A_bar, R_bar, S(s), T(s), D(s), D93/D83/mu, Sunny SR)
plus Interlude's dual half-life hand fatigue (1.575s Burst / 60s Stamina)
and ±750ms Variety metrics in pure vectorized NumPy (<15ms/chart).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from .schema import ManiaBeatmap, ManiaNote

# Exact Sunny Rebirth cross-column weighting table indexed by keycount K (1..10).
# For 4K: [0.175, 0.25, 0.05, 0.25, 0.175] -> same-hand adjacent columns (0<->1, 2<->3)
# carry 5x the cross-column pressure of cross-hand adjacent columns (1<->2).
SUNNY_CROSS_MATRIX: dict[int, tuple[float, ...]] = {
    1: (0.075, 0.075),
    2: (0.125, 0.05, 0.125),
    3: (0.125, 0.125, 0.125, 0.125),
    4: (0.175, 0.25, 0.05, 0.25, 0.175),
    5: (0.175, 0.25, 0.175, 0.175, 0.25, 0.175),
    6: (0.225, 0.35, 0.25, 0.05, 0.25, 0.35, 0.225),
    7: (0.225, 0.35, 0.25, 0.225, 0.225, 0.25, 0.35, 0.225),
    8: (0.275, 0.45, 0.35, 0.25, 0.05, 0.25, 0.35, 0.45, 0.275),
    9: (0.275, 0.45, 0.35, 0.25, 0.275, 0.275, 0.25, 0.35, 0.45, 0.275),
    10: (0.325, 0.55, 0.45, 0.35, 0.25, 0.05, 0.25, 0.35, 0.45, 0.55, 0.325),
}

TARGET_PERCENTILES = np.array(
    [0.945, 0.935, 0.925, 0.915, 0.845, 0.835, 0.825, 0.815],
    dtype=np.float64,
)

# Interlude constants (matching ManiaMapAnalyser js/interlude/*)
INTERLUDE_STRAIN_SCALE = 0.01626
INTERLUDE_STRAIN_TIME_CAP_MS = 200.0
INTERLUDE_BURST_HALFLIFE_MS = 1575.0
INTERLUDE_STAMINA_HALFLIFE_MS = 60000.0
INTERLUDE_VARIETY_WINDOW_MS = 750.0


@dataclass
class InterludeMetrics:
    """Interlude dual half-life hand fatigue and ±750ms strain-bucket variety."""

    row_times_ms: np.ndarray        # (R,) float64
    left_burst: np.ndarray          # (R,) float32
    left_stamina: np.ndarray        # (R,) float32
    right_burst: np.ndarray         # (R,) float32
    right_stamina: np.ndarray       # (R,) float32
    variety_per_row: np.ndarray     # (R,) float32
    mean_variety: float
    p90_variety: float
    peak_burst: float
    peak_stamina: float
    mean_hand_strain_imbalance: float


@dataclass
class SunnyRebirthResult:
    """Full first-principles Sunny Rebirth analysis for one beatmap."""

    star_rating: float
    d93: float
    d83: float
    weighted_mean: float
    ln_ratio: float
    keycount: int
    total_notes: int
    duration_ms: float
    # Global weighted summaries of the 5 orthogonal axes + S, T, D
    mean_j: float
    mean_x: float
    mean_p: float
    mean_a: float
    mean_r: float
    mean_s: float
    mean_t: float
    mean_d: float
    p90_j: float
    p90_x: float
    p90_p: float
    p90_a: float
    p90_r: float
    p90_t: float
    p90_d: float
    mean_ln_spacing_index: float
    # Exact corner curves (sorted timestamps in ms, length M_all)
    corners_ms: np.ndarray
    j_bar: np.ndarray
    x_bar: np.ndarray
    p_bar: np.ndarray
    a_bar: np.ndarray
    r_bar: np.ndarray
    s_curve: np.ndarray
    t_curve: np.ndarray
    d_curve: np.ndarray
    # Interlude metrics (computed on demand or attached)
    interlude: InterludeMetrics | None = None

    def global_axes_7d(self) -> np.ndarray:
        """Normalized 7D summary matching COND_DIM_V3 sunny_phys[0:7]:
        [log1p(J), log1p(X), log1p(P), A, log1p(R), T, D/10]."""
        return np.array(
            [
                math.log1p(max(0.0, self.p90_j)),
                math.log1p(max(0.0, self.p90_x)),
                math.log1p(max(0.0, self.p90_p)),
                float(np.clip(self.mean_a, 0.0, 2.0)),
                math.log1p(max(0.0, self.p90_r)),
                float(np.clip(self.p90_t, 0.0, 2.0)),
                float(np.clip(self.star_rating / 10.0, 0.0, 2.0)),
            ],
            dtype=np.float32,
        )

    def resample_grid(
        self,
        num_steps: int,
        step_ms: float,
        normalized: bool = True,
    ) -> np.ndarray:
        """Resample 7-channel curves [J, X, P, A, R, T, D] onto uniform time centers.

        Args:
            num_steps: number of output bins (e.g. T frames at 10ms, or S bins at 2000ms)
            step_ms: bin width in milliseconds (10.0 for 100Hz, 2000.0 for 2s windows)
            normalized: if True, applies [log1p(J), log1p(X), log1p(P), A, log1p(R), T, D/10]

        Returns:
            float32 array of shape (num_steps, 7).
        """
        if num_steps <= 0:
            return np.zeros((0, 7), dtype=np.float32)
        if self.corners_ms.size == 0:
            return np.zeros((num_steps, 7), dtype=np.float32)

        centers = (np.arange(num_steps, dtype=np.float64) + 0.5) * float(step_ms)
        if step_ms >= 200.0:
            # Average across each [k*step, (k+1)*step] bin via exact piecewise cumsum
            edges = np.arange(num_steps + 1, dtype=np.float64) * float(step_ms)
            raw = np.empty((num_steps, 7), dtype=np.float64)
            curves = (
                self.j_bar,
                self.x_bar,
                self.p_bar,
                self.a_bar,
                self.r_bar,
                self.t_curve,
                self.d_curve,
            )
            for idx, arr in enumerate(curves):
                raw[:, idx] = _bin_average_piecewise(self.corners_ms, arr, edges)
        else:
            raw = np.stack(
                [
                    np.interp(centers, self.corners_ms, self.j_bar, left=0.0, right=0.0),
                    np.interp(centers, self.corners_ms, self.x_bar, left=0.0, right=0.0),
                    np.interp(centers, self.corners_ms, self.p_bar, left=0.0, right=0.0),
                    np.interp(centers, self.corners_ms, self.a_bar, left=1.0, right=1.0),
                    np.interp(centers, self.corners_ms, self.r_bar, left=0.0, right=0.0),
                    np.interp(centers, self.corners_ms, self.t_curve, left=0.0, right=0.0),
                    np.interp(centers, self.corners_ms, self.d_curve, left=0.0, right=0.0),
                ],
                axis=-1,
            )

        if not normalized:
            return raw.astype(np.float32)

        out = np.empty_like(raw, dtype=np.float32)
        out[:, 0] = np.log1p(np.maximum(0.0, raw[:, 0]))
        out[:, 1] = np.log1p(np.maximum(0.0, raw[:, 1]))
        out[:, 2] = np.log1p(np.maximum(0.0, raw[:, 2]))
        out[:, 3] = np.clip(raw[:, 3], 0.0, 2.0)
        out[:, 4] = np.log1p(np.maximum(0.0, raw[:, 4]))
        out[:, 5] = np.clip(raw[:, 5], 0.0, 2.0)
        out[:, 6] = np.clip(raw[:, 6] / 10.0, 0.0, 2.5)
        return out

    def to_100hz_target(self, num_frames: int) -> np.ndarray:
        """6-channel 100Hz supervision target [log1p(J), log1p(X), log1p(P), A, log1p(R), D/10]."""
        grid7 = self.resample_grid(num_frames, step_ms=10.0, normalized=True)
        # Drop T (index 5) -> [J, X, P, A, R, D]
        return grid7[:, [0, 1, 2, 3, 4, 6]].astype(np.float32)

    def to_2s_curve(
        self,
        num_windows: int | None = None,
        window_sec: float = 2.0,
        normalized: bool = True,
    ) -> np.ndarray:
        """7-channel dynamic curve [J, X, P, A, R, T, D] (normalized [log1p..., D/10] by default)."""
        step_ms = max(100.0, float(window_sec) * 1000.0)
        if num_windows is None:
            num_windows = max(1, int(math.ceil(max(self.duration_ms, step_ms) / step_ms)))
        return self.resample_grid(num_windows, step_ms=step_ms, normalized=normalized)


def _bin_average_piecewise(x: np.ndarray, y: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Exact trapezoidal average of piecewise-linear curve (x, y) over bin [edges[i], edges[i+1]]."""
    if x.size < 2:
        val = float(y[0]) if y.size else 0.0
        return np.full(edges.size - 1, val, dtype=np.float64)
    # Piecewise linear cumulative integral on x
    dx = np.diff(x)
    trap = 0.5 * (y[:-1] + y[1:]) * dx
    cum = np.empty(x.size, dtype=np.float64)
    cum[0] = 0.0
    cum[1:] = np.cumsum(trap)

    def _query_integral(q: np.ndarray) -> np.ndarray:
        qc = np.clip(q, x[0], x[-1])
        idx = np.clip(np.searchsorted(x, qc, side="right") - 1, 0, x.size - 2)
        x0 = x[idx]
        x1 = x[idx + 1]
        y0 = y[idx]
        y1 = y[idx + 1]
        span = np.maximum(x1 - x0, 1e-12)
        t = (qc - x0) / span
        yq = y0 + t * (y1 - y0)
        return cum[idx] + 0.5 * (y0 + yq) * (qc - x0)

    vals = _query_integral(edges)
    widths = np.maximum(np.diff(edges), 1e-9)
    return np.diff(vals) / widths


def _smooth_on_corners(
    x: np.ndarray,
    f: np.ndarray,
    window: float,
    scale: float = 1.0,
    mode: str = "sum",
) -> np.ndarray:
    """Exact vectorized port of Sunny's smoothOnCorners (piecewise-constant integral)."""
    n = x.size
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if n == 1:
        return np.zeros(1, dtype=np.float64)

    F = np.empty(n, dtype=np.float64)
    F[0] = 0.0
    F[1:] = np.cumsum(f[:-1] * np.diff(x))

    x0 = x[0]
    x_end = x[-1]
    a = np.maximum(x - window, x0)
    b = np.minimum(x + window, x_end)

    def _q(q: np.ndarray) -> np.ndarray:
        idx = np.clip(np.searchsorted(x, q, side="right") - 1, 0, n - 1)
        res = F[idx] + f[idx] * (q - x[idx])
        res = np.where(q <= x0, 0.0, res)
        res = np.where(q >= x_end, F[-1], res)
        return res

    val = _q(b) - _q(a)
    if mode == "avg":
        span = b - a
        return np.where(span > 0.0, val / np.maximum(span, 1e-12), 0.0)
    return scale * val


def _step_interp_sunny(new_x: np.ndarray, old_x: np.ndarray, old_vals: np.ndarray) -> np.ndarray:
    """Exact Sunny D1 step interpolation (while old_x[idx+1] < x: idx += 1)."""
    if old_x.size == 0 or new_x.size == 0:
        return np.zeros(new_x.size, dtype=np.float64)
    idx = np.searchsorted(old_x, new_x, side="left") - 1
    idx = np.clip(idx, 0, old_vals.size - 1)
    return old_vals[idx]


def _paint_disjoint_intervals(
    corners: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    values: np.ndarray,
    default: float = 0.0,
) -> np.ndarray:
    """Paint piecewise-constant values onto sorted corners for sorted disjoint [start, end)."""
    out = np.full(corners.size, default, dtype=np.float64)
    if starts.size == 0 or corners.size == 0:
        return out
    # Filter to strictly positive-width intervals in corner index space
    l_idx = np.searchsorted(corners, starts, side="left")
    r_idx = np.searchsorted(corners, ends, side="left")
    valid = l_idx < r_idx
    if not np.any(valid):
        return out
    l_v = l_idx[valid]
    r_v = r_idx[valid]
    val_v = values[valid]

    # Map each corner index m to the last valid interval starting <= m
    m_idx = np.arange(corners.size)
    seg = np.searchsorted(l_v, m_idx, side="right") - 1
    in_seg = (seg >= 0) & (m_idx < r_v[np.maximum(seg, 0)])
    out[in_seg] = val_v[seg[in_seg]]
    return out


def _get_corners(T: int, heads: np.ndarray, tails: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute baseCorners, ACorners, allCorners exactly matching sunnyCore.getCorners."""
    valid_tails = tails[tails >= 0]
    pts = np.unique(np.concatenate([heads, valid_tails])) if valid_tails.size else np.unique(heads)
    base_raw = np.concatenate([pts, pts + 501, pts - 499, pts + 1, np.array([0, T], dtype=np.int64)])
    base_corners = np.unique(base_raw[(base_raw >= 0) & (base_raw <= T)]).astype(np.float64)

    a_raw = np.concatenate([pts, pts + 1000, pts - 1000, np.array([0, T], dtype=np.int64)])
    a_corners = np.unique(a_raw[(a_raw >= 0) & (a_raw <= T)]).astype(np.float64)

    all_corners = np.union1d(base_corners, a_corners)
    return all_corners, base_corners, a_corners


def _get_key_usage(
    K: int,
    T: int,
    cols: np.ndarray,
    heads: np.ndarray,
    tails: np.ndarray,
    base_corners: np.ndarray,
) -> np.ndarray:
    """Boolean array (K, M_base) indicating active columns within ±150ms of notes/LNs."""
    M = base_corners.size
    diff = np.zeros((K, M + 1), dtype=np.int32)
    starts = np.maximum(heads - 150, 0)
    ends = np.where(tails < 0, heads + 150, np.minimum(tails + 150, T - 1))
    l_idx = np.searchsorted(base_corners, starts, side="left")
    r_idx = np.searchsorted(base_corners, ends, side="left")
    valid = (cols >= 0) & (cols < K) & (l_idx < r_idx)
    if np.any(valid):
        c_v = cols[valid]
        np.add.at(diff, (c_v, l_idx[valid]), 1)
        np.add.at(diff, (c_v, r_idx[valid]), -1)
    return np.cumsum(diff[:, :M], axis=1) > 0


def _get_key_usage_400(
    K: int,
    T: int,
    cols: np.ndarray,
    heads: np.ndarray,
    tails: np.ndarray,
    base_corners: np.ndarray,
) -> np.ndarray:
    """Exact O(N log N + K*M) quadratic difference-array computation of keyUsage400."""
    M = base_corners.size
    # Shift s by s_mid to maximize float64 numerical stability in s^2 terms
    s_mid = 0.5 * (base_corners[0] + base_corners[-1]) if M > 0 else 0.0
    s = base_corners - s_mid
    corner_coeff = 3.75 / (400.0 ** 2)

    d0 = np.zeros((K, M + 1), dtype=np.float64)
    d1 = np.zeros((K, M + 1), dtype=np.float64)
    d2 = np.zeros((K, M + 1), dtype=np.float64)

    valid_k = (cols >= 0) & (cols < K)
    if np.any(valid_k):
        c = cols[valid_k]
        st = np.maximum(heads[valid_k], 0).astype(np.float64)
        en = np.where(tails[valid_k] < 0, heads[valid_k], np.minimum(tails[valid_k], T - 1)).astype(np.float64)

        l400 = np.searchsorted(base_corners, st - 400.0, side="left")
        l0 = np.searchsorted(base_corners, st, side="left")
        r0 = np.searchsorted(base_corners, en, side="left")
        r400 = np.searchsorted(base_corners, en + 400.0, side="left")

        # 1. Body plateau [l0, r0): constant rampValue
        ramp_val = 3.75 + np.minimum(en - st, 1500.0) / 150.0
        m_body = l0 < r0
        if np.any(m_body):
            np.add.at(d0, (c[m_body], l0[m_body]), ramp_val[m_body])
            np.add.at(d0, (c[m_body], r0[m_body]), -ramp_val[m_body])

        # 2. Left quadratic ramp [l400, l0): 3.75 - corner_coeff * (s - st_shift)^2
        m_left = l400 < l0
        if np.any(m_left):
            cl = c[m_left]
            u = st[m_left] - s_mid
            a0 = 3.75 - corner_coeff * (u * u)
            a1 = 2.0 * corner_coeff * u
            a2 = -corner_coeff
            np.add.at(d0, (cl, l400[m_left]), a0)
            np.add.at(d0, (cl, l0[m_left]), -a0)
            np.add.at(d1, (cl, l400[m_left]), a1)
            np.add.at(d1, (cl, l0[m_left]), -a1)
            np.add.at(d2, (cl, l400[m_left]), a2)
            np.add.at(d2, (cl, l0[m_left]), -a2)

        # 3. Right quadratic ramp [r0, r400): 3.75 - corner_coeff * (s - en_shift)^2
        m_right = r0 < r400
        if np.any(m_right):
            cr = c[m_right]
            v = en[m_right] - s_mid
            b0 = 3.75 - corner_coeff * (v * v)
            b1 = 2.0 * corner_coeff * v
            b2 = -corner_coeff
            np.add.at(d0, (cr, r0[m_right]), b0)
            np.add.at(d0, (cr, r400[m_right]), -b0)
            np.add.at(d1, (cr, r0[m_right]), b1)
            np.add.at(d1, (cr, r400[m_right]), -b1)
            np.add.at(d2, (cr, r0[m_right]), b2)
            np.add.at(d2, (cr, r400[m_right]), -b2)

    c0 = np.cumsum(d0[:, :M], axis=1)
    c1 = np.cumsum(d1[:, :M], axis=1)
    c2 = np.cumsum(d2[:, :M], axis=1)
    return c0 + c1 * s[None, :] + c2 * (s * s)[None, :]


def _compute_anchor(key_usage_400: np.ndarray) -> np.ndarray:
    """Exact vectorized port of sunnyCore.computeAnchor."""
    # key_usage_400: (K, M)
    counts = np.sort(key_usage_400, axis=0)[::-1]  # descending along K
    K, M = counts.shape
    walk = np.zeros(M, dtype=np.float64)
    max_walk = np.zeros(M, dtype=np.float64)

    for i in range(K - 1):
        ci = counts[i]
        cn = counts[i + 1]
        active = (ci > 0.0) & (cn > 0.0)
        if np.any(active):
            ratio = np.where(active, cn / np.maximum(ci, 1e-12), 0.0)
            term = ci * (1.0 - 4.0 * ((0.5 - ratio) ** 2))
            walk = np.where(active, walk + term, walk)
            max_walk = np.where(active, max_walk + ci, max_walk)

    anchor = np.where(max_walk > 0.0, walk / np.maximum(max_walk, 1e-12), 0.0)
    return 1.0 + np.minimum(anchor - 0.18, 5.0 * ((anchor - 0.22) ** 3))


def _jack_nerfer(delta: np.ndarray) -> np.ndarray:
    return 1.0 - 7e-5 * ((0.15 + np.abs(delta - 0.08)) ** -4.0)


def _compute_jbar(
    K: int,
    x: float,
    heads_by_col: list[np.ndarray],
    base_corners: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute deltaKs (K, M) and Jbar (M,) matching sunnyAlgorithm.computeJbar."""
    M = base_corners.size
    delta_ks = np.full((K, M), 1e9, dtype=np.float64)
    jbar_ks = np.zeros((K, M), dtype=np.float64)
    x_term = 0.11 * (x ** 0.25)

    for k in range(K):
        hs = heads_by_col[k]
        if hs.size >= 2:
            starts = hs[:-1]
            ends = hs[1:]
            delta = 0.001 * (ends - starts)
            # Avoid divide-by-zero on degenerate zero-delta duplicates
            safe_d = np.maximum(delta, 1e-6)
            j_val = (safe_d ** -1.0) * ((safe_d + x_term) ** -1.0) * _jack_nerfer(safe_d)
            jk = _paint_disjoint_intervals(base_corners, starts, ends, j_val, default=0.0)
            dk = _paint_disjoint_intervals(base_corners, starts, ends, safe_d, default=1e9)
            delta_ks[k] = dk
            jbar_ks[k] = _smooth_on_corners(base_corners, jk, 500.0, 0.001, "sum")

    w = 1.0 / np.maximum(delta_ks, 1e-9)
    num = np.sum((np.maximum(jbar_ks, 0.0) ** 5.0) * w, axis=0)
    den = np.maximum(np.sum(w, axis=0), 1e-9)
    jbar = (num / den) ** 0.2
    return delta_ks, jbar


def _compute_xbar(
    K: int,
    x: float,
    heads_by_col: list[np.ndarray],
    key_usage: np.ndarray,
    base_corners: np.ndarray,
) -> np.ndarray:
    """Compute cross-column pressure Xbar (M,) matching sunnyCore.computeXbar."""
    M = base_corners.size
    if K not in SUNNY_CROSS_MATRIX or M == 0:
        return np.zeros(M, dtype=np.float64)

    cross_coeff = SUNNY_CROSS_MATRIX[K]
    xks = np.zeros((K + 1, M), dtype=np.float64)
    fast_cross = np.zeros((K + 1, M), dtype=np.float64)
    floor_fast = max(0.06, 0.75 * x)

    for k in range(K + 1):
        if k == 0:
            pair_heads = heads_by_col[0]
        elif k == K:
            pair_heads = heads_by_col[K - 1]
        else:
            pair_heads = np.sort(np.concatenate([heads_by_col[k - 1], heads_by_col[k]]))

        if pair_heads.size < 2:
            continue

        starts = pair_heads[:-1]
        ends = pair_heads[1:]
        l_idx = np.searchsorted(base_corners, starts, side="left")
        r_idx = np.searchsorted(base_corners, ends, side="left")
        valid = l_idx < r_idx
        if not np.any(valid):
            continue

        s_v = starts[valid]
        e_v = ends[valid]
        lv = np.minimum(l_idx[valid], M - 1)
        rv = np.minimum(r_idx[valid], M - 1)

        delta = 0.001 * (e_v - s_v)
        val = 0.16 * (np.maximum(x, delta) ** -2.0)

        if k == 0 or k == K:
            val = val * (1.0 - cross_coeff[k])
        else:
            miss_left = (~key_usage[k - 1, lv]) & (~key_usage[k - 1, rv])
            miss_right = (~key_usage[k, lv]) & (~key_usage[k, rv])
            val = np.where(miss_left | miss_right, val * (1.0 - cross_coeff[k]), val)

        fast = np.maximum(0.0, 0.4 * (np.maximum(delta, floor_fast) ** -2.0) - 80.0)
        xks[k] = _paint_disjoint_intervals(base_corners, s_v, e_v, val, default=0.0)
        fast_cross[k] = _paint_disjoint_intervals(base_corners, s_v, e_v, fast, default=0.0)

    coeff_arr = np.array(cross_coeff, dtype=np.float64)
    sum1 = np.sum(xks * coeff_arr[:, None], axis=0)
    sum2 = np.zeros(M, dtype=np.float64)
    for k in range(K):
        sum2 += np.sqrt(
            np.maximum(
                0.0,
                fast_cross[k] * coeff_arr[k] * fast_cross[k + 1] * coeff_arr[k + 1],
            )
        )
    return _smooth_on_corners(base_corners, sum1 + sum2, 500.0, 0.001, "sum")


def _build_ln_sparse_rep(
    ln_heads: np.ndarray,
    ln_tails: np.ndarray,
    T: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build exact 3-zone LN body sparse representation (60ms: 1.3x, 120ms: 1.0x)."""
    if ln_heads.size == 0:
        pts = np.array([0.0, float(T)], dtype=np.float64)
        vals = np.array([0.0], dtype=np.float64)
        cumsum = np.array([0.0, 0.0], dtype=np.float64)
        return pts, vals, cumsum

    t0 = np.minimum(ln_heads + 60, ln_tails)
    t1 = np.minimum(ln_heads + 120, ln_tails)

    ev_t = np.concatenate([t0, t1, ln_tails, np.array([0, T], dtype=np.int64)])
    ev_d = np.concatenate(
        [
            np.full(ln_heads.size, 1.3, dtype=np.float64),
            np.full(ln_heads.size, -0.3, dtype=np.float64),
            np.full(ln_heads.size, -1.0, dtype=np.float64),
            np.array([0.0, 0.0], dtype=np.float64),
        ]
    )
    order = np.argsort(ev_t, kind="mergesort")
    ev_t = ev_t[order]
    ev_d = ev_d[order]

    # Sum diffs at identical timestamps
    uniq_t, first_idx = np.unique(ev_t, return_index=True)
    agg_d = np.add.reduceat(ev_d, first_idx)
    curr = np.cumsum(agg_d)[:-1]
    vals = np.minimum(curr, 2.5 + 0.5 * curr)
    pts = uniq_t.astype(np.float64)
    seg_len = np.diff(pts)
    cumsum = np.empty(pts.size, dtype=np.float64)
    cumsum[0] = 0.0
    cumsum[1:] = np.cumsum(seg_len * vals)
    return pts, vals, cumsum


def _ln_sum_vectorized(
    t_starts: np.ndarray,
    t_ends: np.ndarray,
    pts: np.ndarray,
    vals: np.ndarray,
    cumsum: np.ndarray,
) -> np.ndarray:
    """Vectorized query of LN body integral over [t_starts, t_ends]."""
    out = np.zeros(t_starts.size, dtype=np.float64)
    if vals.size == 0 or t_starts.size == 0:
        return out
    p0 = pts[0]
    p_end = pts[-1]
    s = np.maximum(t_starts, p0)
    e = np.minimum(t_ends, p_end)
    valid = e > s
    if not np.any(valid):
        return out
    sv = s[valid]
    ev = e[valid]
    i = np.clip(np.searchsorted(pts, sv, side="right") - 1, 0, vals.size - 1)
    j = np.clip(np.searchsorted(pts, ev, side="right") - 1, 0, vals.size - 1)

    same = i == j
    tot = np.where(
        same,
        (ev - sv) * vals[i],
        (pts[i + 1] - sv) * vals[i] + (cumsum[j] - cumsum[np.minimum(i + 1, cumsum.size - 1)]) + (ev - pts[j]) * vals[j],
    )
    out[valid] = tot
    return out


def _compute_pbar(
    x: float,
    heads: np.ndarray,
    ln_rep: tuple[np.ndarray, np.ndarray, np.ndarray],
    anchor: np.ndarray,
    base_corners: np.ndarray,
) -> np.ndarray:
    """Compute overall density/stream pressure Pbar (M,) matching sunnyAlgorithm.computePbar."""
    M = base_corners.size
    p_step = np.zeros(M, dtype=np.float64)
    if heads.size < 2 or M == 0:
        return p_step

    hL = heads[:-1].astype(np.float64)
    hR = heads[1:].astype(np.float64)
    dt = hR - hL

    # 1. Chord spikes (deltaTime < 1e-9)
    chord_mask = dt < 1e-9
    if np.any(chord_mask):
        spike = 1000.0 * ((max(0.0, 0.02 * (4.0 / x - 24.0))) ** 0.25)
        chord_h = hL[chord_mask]
        idx = np.searchsorted(base_corners, chord_h, side="left")
        valid_c = (idx < M) & (base_corners[np.minimum(idx, M - 1)] == chord_h)
        if np.any(valid_c):
            np.add.at(p_step, idx[valid_c], spike)

    # 2. Positive-width intervals (strictly disjoint since heads is sorted)
    pos = ~chord_mask
    if np.any(pos):
        s_v = hL[pos]
        e_v = hR[pos]
        delta = 0.001 * (e_v - s_v)
        pts, vals, cumsum = ln_rep
        v = 1.0 + 6.0 * 0.001 * _ln_sum_vectorized(s_v, e_v, pts, vals, cumsum)

        expr = 7.5 / delta
        b_val = np.where(
            (expr > 160.0) & (expr < 360.0),
            1.0 + 1.7e-7 * (expr - 160.0) * ((expr - 360.0) ** 2),
            1.0,
        )
        boost = np.maximum(b_val, v)
        quad_term = np.where(delta < (2.0 * x) / 3.0, (delta - 0.5 * x) ** 2, (x / 6.0) ** 2)
        inner = np.maximum(0.0, 0.08 * (x ** -1.0) * (1.0 - 24.0 * (x ** -1.0) * quad_term))
        inc = (delta ** -1.0) * (inner ** 0.25) * boost
        inc_max = np.maximum(inc, inc * 2.0 - 10.0)

        l_idx = np.searchsorted(base_corners, s_v, side="left")
        r_idx = np.searchsorted(base_corners, e_v, side="left")
        valid = l_idx < r_idx
        if np.any(valid):
            lv = l_idx[valid]
            rv = r_idx[valid]
            inc_v = inc[valid]
            inc_max_v = inc_max[valid]
            m_idx = np.arange(M)
            seg = np.searchsorted(lv, m_idx, side="right") - 1
            in_seg = (seg >= 0) & (m_idx < rv[np.maximum(seg, 0)])
            s_hit = seg[in_seg]
            p_step[in_seg] += np.minimum(inc_v[s_hit] * anchor[in_seg], inc_max_v[s_hit])

    return _smooth_on_corners(base_corners, p_step, 500.0, 0.001, "sum")


def _compute_abar(
    K: int,
    key_usage: np.ndarray,
    delta_ks: np.ndarray,
    a_corners: np.ndarray,
    base_corners: np.ndarray,
) -> np.ndarray:
    """Compute inter-column rhythm irregularity Abar matching sunnyCore.computeAbar."""
    M_a = a_corners.size
    if M_a == 0 or base_corners.size == 0:
        return np.ones(M_a, dtype=np.float64)

    a_step = np.ones(M_a, dtype=np.float64)
    idx_map = np.minimum(np.searchsorted(base_corners, a_corners, side="left"), base_corners.size - 1)
    usage_a = key_usage[:, idx_map]     # (K, M_a)
    dks_a = delta_ks[:, idx_map]        # (K, M_a)

    # Iterate over all column pairs (k0 < k1) that are consecutive active columns
    for k0 in range(K - 1):
        for k1 in range(k0 + 1, K):
            mask = usage_a[k0] & usage_a[k1]
            for km in range(k0 + 1, k1):
                mask = mask & (~usage_a[km])
            if not np.any(mask):
                continue
            d0 = dks_a[k0, mask]
            d1 = dks_a[k1, mask]
            dmax = np.maximum(d0, d1)
            d_val = np.abs(d0 - d1) + 0.4 * np.maximum(0.0, dmax - 0.11)
            fac = np.ones_like(d_val)
            m1 = d_val < 0.02
            m2 = (~m1) & (d_val < 0.07)
            fac = np.where(m1, np.minimum(0.75 + 0.5 * dmax, 1.0), fac)
            fac = np.where(m2, np.minimum(0.65 + 5.0 * d_val + 0.5 * dmax, 1.0), fac)
            a_step[mask] *= fac

    return _smooth_on_corners(a_corners, a_step, 250.0, 1.0, "avg")


def _compute_rbar(
    K: int,
    x: float,
    heads_by_col: list[np.ndarray],
    tail_cols: np.ndarray,
    tail_heads: np.ndarray,
    tail_ends: np.ndarray,
    base_corners: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Compute LN release difficulty Rbar and mean spacing index I_i."""
    M = base_corners.size
    if tail_ends.size == 0 or M == 0:
        return np.zeros(M, dtype=np.float64), 0.0

    # Find next note head hJ in the same column for each LN tail
    next_heads = np.full(tail_ends.size, 1e9, dtype=np.float64)
    for k in range(K):
        m = tail_cols == k
        if not np.any(m):
            continue
        hs = heads_by_col[k]
        if hs.size == 0:
            continue
        idx = np.searchsorted(hs, tail_heads[m], side="left")
        has_next = (idx + 1) < hs.size
        nh = np.full(idx.size, 1e9, dtype=np.float64)
        nh[has_next] = hs[idx[has_next] + 1]
        next_heads[m] = nh

    I_h = 0.001 * np.abs(tail_ends - tail_heads - 80.0) / x
    I_t = 0.001 * np.abs(next_heads - tail_ends - 80.0) / x
    e_h = np.exp(np.clip(-5.0 * (I_h - 0.75), -60.0, 60.0))
    e_t = np.exp(np.clip(-5.0 * (I_t - 0.75), -60.0, 60.0))
    I_list = 2.0 / (2.0 + e_h + e_t)
    mean_i = float(np.mean(I_list)) if I_list.size else 0.0

    if tail_ends.size < 2:
        return np.zeros(M, dtype=np.float64), mean_i

    t_starts = tail_ends[:-1].astype(np.float64)
    t_ends = tail_ends[1:].astype(np.float64)
    l_idx = np.searchsorted(base_corners, t_starts, side="left")
    r_idx = np.searchsorted(base_corners, t_ends, side="left")
    valid = l_idx < r_idx
    if not np.any(valid):
        return np.zeros(M, dtype=np.float64), mean_i

    s_v = t_starts[valid]
    e_v = t_ends[valid]
    delta_r = np.maximum(0.001 * (e_v - s_v), 1e-6)
    i_pair = I_list[:-1][valid] + I_list[1:][valid]
    r_val = 0.08 * (delta_r ** -0.5) * (x ** -1.0) * (1.0 + 0.8 * i_pair)

    r_step = _paint_disjoint_intervals(base_corners, s_v, e_v, r_val, default=0.0)
    return _smooth_on_corners(base_corners, r_step, 500.0, 0.001, "sum"), mean_i


def _rescale_high(sr: float) -> float:
    return sr if sr <= 9.0 else 9.0 + (sr - 9.0) / 1.2


def compute_interlude_metrics(
    notes: Sequence[ManiaNote],
    keycount: int = 4,
    rate: float = 1.0,
) -> InterludeMetrics:
    """Compute Interlude dual half-life hand fatigue (1.575s Burst / 60s Stamina) & ±750ms Variety."""
    if not notes or keycount <= 0:
        z = np.zeros(0, dtype=np.float32)
        return InterludeMetrics(
            row_times_ms=np.zeros(0, dtype=np.float64),
            left_burst=z,
            left_stamina=z,
            right_burst=z,
            right_stamina=z,
            variety_per_row=z,
            mean_variety=0.0,
            p90_variety=0.0,
            peak_burst=0.0,
            peak_stamina=0.0,
            mean_hand_strain_imbalance=0.0,
        )

    rate_v = float(rate) if rate > 0 else 1.0
    hand_split = keycount // 2
    sorted_notes = sorted(notes, key=lambda n: (n.start_time_ms, n.lane))

    # Group into rows sharing exact start_time_ms (matching Interlude row representation)
    row_times: list[float] = []
    row_lanes: list[list[int]] = []
    for n in sorted_notes:
        if not (0 <= n.lane < keycount):
            continue
        t = float(n.start_time_ms)
        if row_times and abs(t - row_times[-1]) < 1e-6:
            if n.lane not in row_lanes[-1]:
                row_lanes[-1].append(n.lane)
        else:
            row_times.append(t)
            row_lanes.append([n.lane])

    R = len(row_times)
    if R == 0:
        return compute_interlude_metrics([], keycount=keycount, rate=rate)

    # 1. Per-note Interlude difficulty (Jack + Left/Right Trill with Jack compensation)
    first_t = row_times[0]
    last_col_t = [first_t - 1_000_000.0] * keycount
    note_diff: list[list[tuple[int, float]]] = []
    for i in range(R):
        t = row_times[i]
        lanes = row_lanes[i]
        row_d: list[tuple[int, float]] = []
        for k in lanes:
            jack_dt = max(1e-3, (t - last_col_t[k]) / rate_v)
            j_bpm = min(15000.0 / jack_dt, 230.0)

            h_lo = 0 if k < hand_split else hand_split
            h_hi = hand_split if k < hand_split else keycount
            sl = 0.0
            sr_v = 0.0
            for hk in range(h_lo, h_hi):
                if hk == k:
                    continue
                trill_dt = max(1e-3, (t - last_col_t[hk]) / rate_v)
                x_s = 0.02 * trill_dt
                if x_s > 0.0:
                    s_raw = (300.0 / x_s) - (300.0 / (x_s ** 10.0) / 10.0) if x_s > 0.5 else 0.0
                    s_bpm = max(0.0, s_raw)
                else:
                    s_bpm = 0.0
                ratio = jack_dt / trill_dt
                comp = min(1.0, math.sqrt(max(0.0, math.log2(ratio)))) if ratio > 0 else 0.0
                tv = s_bpm * comp
                if hk < k:
                    sl = max(sl, tv)
                else:
                    sr_v = max(sr_v, tv)
            tot = (
                (6.0 * math.sqrt(sl)) ** 3.0
                + (6.0 * math.sqrt(sr_v)) ** 3.0
                + (j_bpm ** 3.0)
            ) ** (1.0 / 3.0)
            row_d.append((k, tot))
        for k in lanes:
            last_col_t[k] = t
        note_diff.append(row_d)

    # 2. Hand Burst (1575ms) & Stamina (60000ms) dual half-life ODE
    decay_burst = math.log(0.5) / INTERLUDE_BURST_HALFLIFE_MS
    decay_stam = math.log(0.5) / INTERLUDE_STAMINA_HALFLIFE_MS

    def _step_strain(val: float, inp: float, dt: float, decay_rate: float) -> float:
        cd = min(INTERLUDE_STRAIN_TIME_CAP_MS, max(0.0, dt))
        dec = math.exp(decay_rate * cd)
        cap_dec = math.exp(decay_rate * (dt - INTERLUDE_STRAIN_TIME_CAP_MS)) if dt > INTERLUDE_STRAIN_TIME_CAP_MS else 1.0
        a = val * cap_dec
        b = inp * inp * INTERLUDE_STRAIN_SCALE
        return b - (b - a) * dec

    last_state = [(0.0, 0.0, 0.0) for _ in range(keycount)]
    lb = np.zeros(R, dtype=np.float32)
    ls = np.zeros(R, dtype=np.float32)
    rb = np.zeros(R, dtype=np.float32)
    rs = np.zeros(R, dtype=np.float32)

    for i in range(R):
        t = row_times[i]
        cur_lb = 0.0
        cur_ls = 0.0
        cur_rb = 0.0
        cur_rs = 0.0
        for k, d in note_diff[i]:
            if k < hand_split:
                for hk in range(0, hand_split):
                    pb, ps, pt = last_state[hk]
                    dt = (t - pt) / rate_v
                    cur_lb = max(cur_lb, _step_strain(pb, d, dt, decay_burst))
                    cur_ls = max(cur_ls, _step_strain(ps, d, dt, decay_stam))
            else:
                for hk in range(hand_split, keycount):
                    pb, ps, pt = last_state[hk]
                    dt = (t - pt) / rate_v
                    cur_rb = max(cur_rb, _step_strain(pb, d, dt, decay_burst))
                    cur_rs = max(cur_rs, _step_strain(ps, d, dt, decay_stam))
        for k, _ in note_diff[i]:
            if k < hand_split:
                last_state[k] = (cur_lb, cur_ls, t)
            else:
                last_state[k] = (cur_rb, cur_rs, t)
        lb[i] = cur_lb
        ls[i] = cur_ls
        rb[i] = cur_rb
        rs[i] = cur_rs

    # 3. ±750ms Variety (unique round(Total / 5.0) strain buckets in sliding window)
    win = INTERLUDE_VARIETY_WINDOW_MS * rate_v
    buckets: dict[int, int] = {}
    front = 0
    back = 0
    variety = np.zeros(R, dtype=np.float32)
    for i in range(R):
        now = row_times[i]
        while front < R and row_times[front] < now + win:
            for _, d in note_diff[front]:
                b = int(round(d / 5.0))
                buckets[b] = buckets.get(b, 0) + 1
            front += 1
        while back < i and row_times[back] < now - win:
            for _, d in note_diff[back]:
                b = int(round(d / 5.0))
                nxt = buckets.get(b, 0) - 1
                if nxt <= 0:
                    buckets.pop(b, None)
                else:
                    buckets[b] = nxt
            back += 1
        variety[i] = float(len(buckets))

    # Hand strain imbalance (mean normalized difference on active rows)
    l_comb = lb * 0.875 + ls * 0.125
    r_comb = rb * 0.875 + rs * 0.125
    denom = np.maximum(l_comb + r_comb, 1e-6)
    active_rows = (l_comb + r_comb) > 1e-4
    imb = float(np.mean(np.abs(l_comb[active_rows] - r_comb[active_rows]) / denom[active_rows])) if np.any(active_rows) else 0.0

    return InterludeMetrics(
        row_times_ms=np.array(row_times, dtype=np.float64),
        left_burst=lb,
        left_stamina=ls,
        right_burst=rb,
        right_stamina=rs,
        variety_per_row=variety,
        mean_variety=float(np.mean(variety)),
        p90_variety=float(np.percentile(variety, 90)),
        peak_burst=float(max(np.max(lb), np.max(rb))),
        peak_stamina=float(max(np.max(ls), np.max(rs))),
        mean_hand_strain_imbalance=imb,
    )


def analyze_sunny_rebirth(
    notes: Sequence[ManiaNote],
    keycount: int = 4,
    od: float = 8.0,
    speed_rate: float = 1.0,
    classic_mod: bool = False,
    with_interlude: bool = True,
) -> SunnyRebirthResult:
    """Compute exact Sunny Star Rating Rebirth physics + optional Interlude metrics.

    Accepts a sequence of ManiaNote (or call `analyze_beatmap_sunny(beatmap)`).
    Matches Star_Rating_Rebirth.pdf (Feb 2025) and MMA sunnyAlgorithm.js within
    <0.01* MAE in ~5-15ms per chart in pure Python/NumPy.
    """
    K = int(keycount)
    raw_total = len(notes)
    if raw_total < 2 or K <= 0:
        z = np.zeros(0, dtype=np.float64)
        return SunnyRebirthResult(
            star_rating=0.0,
            d93=0.0,
            d83=0.0,
            weighted_mean=0.0,
            ln_ratio=0.0,
            keycount=K,
            total_notes=raw_total,
            duration_ms=0.0,
            mean_j=0.0,
            mean_x=0.0,
            mean_p=0.0,
            mean_a=1.0,
            mean_r=0.0,
            mean_s=0.0,
            mean_t=0.0,
            mean_d=0.0,
            p90_j=0.0,
            p90_x=0.0,
            p90_p=0.0,
            p90_a=1.0,
            p90_r=0.0,
            p90_t=0.0,
            p90_d=0.0,
            mean_ln_spacing_index=0.0,
            corners_ms=z,
            j_bar=z,
            x_bar=z,
            p_bar=z,
            a_bar=z,
            r_bar=z,
            s_curve=z,
            t_curve=z,
            d_curve=z,
            interlude=compute_interlude_metrics(notes, K, speed_rate) if with_interlude else None,
        )

    time_scale = (1.0 / float(speed_rate)) if speed_rate > 0 else 1.0
    x_inner = max(1e-6, (64.5 - math.ceil(float(od) * 3.0)) / 500.0)
    x = 0.3 * math.sqrt(x_inner)
    x = min(x, 0.6 * (x - 0.09) + 0.09)

    # Extract [k, h, t] sorted by (h, k), then drop earliest note (Sunny D3 convention)
    raw_seq = []
    ln_cnt = 0
    for n in notes:
        h = int(math.floor(n.start_time_ms * time_scale))
        if n.is_ln and n.end_time_ms > n.start_time_ms:
            t = int(math.floor(n.end_time_ms * time_scale))
            ln_cnt += 1
        else:
            t = -1
        raw_seq.append((int(n.lane), h, t))
    ln_ratio = ln_cnt / float(raw_total)
    raw_seq.sort(key=lambda item: (item[1], item[0]))
    note_seq = raw_seq[1:]  # Sunny D3: drop earliest note

    cols = np.array([item[0] for item in note_seq], dtype=np.int32)
    heads = np.array([item[1] for item in note_seq], dtype=np.int64)
    tails = np.array([item[2] for item in note_seq], dtype=np.int64)

    max_head = int(np.max(heads))
    max_tail = int(np.max(tails))
    T = max(max_head, max_tail) + 1

    all_corners, base_corners, a_corners = _get_corners(T, heads, tails)
    key_usage = _get_key_usage(K, T, cols, heads, tails, base_corners)
    key_usage_400 = _get_key_usage_400(K, T, cols, heads, tails, base_corners)
    anchor = _compute_anchor(key_usage_400)

    heads_by_col = [heads[cols == k] for k in range(K)]

    delta_ks, jbar_base = _compute_jbar(K, x, heads_by_col, base_corners)
    j_bar = np.interp(all_corners, base_corners, jbar_base)

    xbar_base = _compute_xbar(K, x, heads_by_col, key_usage, base_corners)
    x_bar = np.interp(all_corners, base_corners, xbar_base)

    ln_mask = tails >= 0
    ln_cols = cols[ln_mask]
    ln_heads = heads[ln_mask]
    ln_tails = tails[ln_mask]
    ln_rep = _build_ln_sparse_rep(ln_heads, ln_tails, T)

    pbar_base = _compute_pbar(x, heads, ln_rep, anchor, base_corners)
    p_bar = np.interp(all_corners, base_corners, pbar_base)

    abar_base = _compute_abar(K, key_usage, delta_ks, a_corners, base_corners)
    a_bar = np.interp(all_corners, a_corners, abar_base)

    if ln_tails.size > 0:
        t_ord = np.argsort(ln_tails, kind="mergesort")
        rbar_base, mean_ln_i = _compute_rbar(
            K,
            x,
            heads_by_col,
            ln_cols[t_ord],
            ln_heads[t_ord],
            ln_tails[t_ord],
            base_corners,
        )
    else:
        rbar_base = np.zeros(base_corners.size, dtype=np.float64)
        mean_ln_i = 0.0
    r_bar = np.interp(all_corners, base_corners, rbar_base)

    # CStep, CStepV2, KsStep
    note_hit_v1 = heads  # already sorted
    note_hit_v2 = np.sort(np.concatenate([heads, ln_tails])) if ln_tails.size else heads
    c_step = (
        np.searchsorted(note_hit_v1, base_corners + 500.0, side="left")
        - np.searchsorted(note_hit_v1, base_corners - 500.0, side="left")
    ).astype(np.float64)
    c_step_v2 = (
        np.searchsorted(note_hit_v2, base_corners + 500.0, side="left")
        - np.searchsorted(note_hit_v2, base_corners - 500.0, side="left")
    ).astype(np.float64)
    ks_step = np.maximum(np.sum(key_usage, axis=0).astype(np.float64), 1.0)

    c_arr = _step_interp_sunny(all_corners, base_corners, c_step)
    c_arr_v2 = _step_interp_sunny(all_corners, base_corners, c_step_v2)
    ks_arr = _step_interp_sunny(all_corners, base_corners, ks_step)

    # Strain S(s), Twist T(s), Difficulty D(s)
    a_pow = np.power(np.maximum(a_bar, 0.0), 3.0 / ks_arr)
    left_part = 0.4 * np.power(a_pow * np.minimum(j_bar, 8.0 + 0.85 * j_bar), 1.5)
    right_part = 0.6 * np.power(
        np.power(np.maximum(a_bar, 0.0), 2.0 / 3.0)
        * (0.8 * p_bar + r_bar * 35.0 / (c_arr + 8.0)),
        1.5,
    )
    s_curve = np.power(np.maximum(left_part + right_part, 0.0), 2.0 / 3.0)
    t_curve = (a_pow * x_bar) / (x_bar + s_curve + 1.0)
    d_curve = 2.7 * np.sqrt(s_curve) * np.power(np.maximum(t_curve, 0.0), 1.5) + 0.27 * s_curve

    # Integration gaps & percentile aggregation
    gaps = np.empty(all_corners.size, dtype=np.float64)
    if all_corners.size >= 2:
        gaps[0] = 0.5 * (all_corners[1] - all_corners[0])
        gaps[-1] = 0.5 * (all_corners[-1] - all_corners[-2])
        if all_corners.size > 2:
            gaps[1:-1] = 0.5 * (all_corners[2:] - all_corners[:-2])
    else:
        gaps[:] = 1.0

    eff_w = (c_arr if classic_mod else c_arr_v2) * gaps
    total_w = float(np.sum(eff_w))
    if total_w <= 0.0:
        sr = d93 = d83 = weighted_mean = 0.0
    else:
        order = np.argsort(d_curve, kind="mergesort")
        d_sorted = d_curve[order]
        w_sorted = eff_w[order]
        norm_cum = np.cumsum(w_sorted) / total_w
        p_idx = np.minimum(np.searchsorted(norm_cum, TARGET_PERCENTILES, side="left"), d_sorted.size - 1)
        d93 = float(np.mean(d_sorted[p_idx[:4]]))
        d83 = float(np.mean(d_sorted[p_idx[4:]]))
        weighted_mean = float((np.sum((d_sorted ** 5.0) * w_sorted) / total_w) ** 0.2)
        sr = (0.88 * d93) * 0.25 + (0.94 * d83) * 0.20 + weighted_mean * 0.55

        ln_len_term = float(np.sum(np.minimum(ln_tails - ln_heads, 1000) / 200.0)) if ln_tails.size else 0.0
        eff_notes = float(len(note_seq)) + 0.5 * ln_len_term
        sr *= eff_notes / (eff_notes + 60.0)
        sr = _rescale_high(sr) * 0.975

    # Active-note weighted summaries of the 5 axes (ignoring silent breaks)
    w_norm = eff_w / max(total_w, 1e-9) if total_w > 0 else np.full_like(eff_w, 1.0 / max(1, eff_w.size))

    def _wmean(arr: np.ndarray) -> float:
        return float(np.sum(arr * w_norm))

    def _wpct(arr: np.ndarray, q: float) -> float:
        if arr.size == 0 or total_w <= 0:
            return 0.0
        ord_i = np.argsort(arr)
        cw = np.cumsum(w_norm[ord_i])
        idx = min(int(np.searchsorted(cw, q, side="left")), arr.size - 1)
        return float(arr[ord_i[idx]])

    interlude = compute_interlude_metrics(notes, K, speed_rate) if with_interlude else None

    return SunnyRebirthResult(
        star_rating=float(sr),
        d93=float(d93),
        d83=float(d83),
        weighted_mean=float(weighted_mean),
        ln_ratio=float(ln_ratio),
        keycount=K,
        total_notes=raw_total,
        duration_ms=float(T),
        mean_j=_wmean(j_bar),
        mean_x=_wmean(x_bar),
        mean_p=_wmean(p_bar),
        mean_a=_wmean(a_bar),
        mean_r=_wmean(r_bar),
        mean_s=_wmean(s_curve),
        mean_t=_wmean(t_curve),
        mean_d=_wmean(d_curve),
        p90_j=_wpct(j_bar, 0.90),
        p90_x=_wpct(x_bar, 0.90),
        p90_p=_wpct(p_bar, 0.90),
        p90_a=_wpct(a_bar, 0.90),
        p90_r=_wpct(r_bar, 0.90),
        p90_t=_wpct(t_curve, 0.90),
        p90_d=_wpct(d_curve, 0.90),
        mean_ln_spacing_index=mean_ln_i,
        corners_ms=all_corners,
        j_bar=j_bar,
        x_bar=x_bar,
        p_bar=p_bar,
        a_bar=a_bar,
        r_bar=r_bar,
        s_curve=s_curve,
        t_curve=t_curve,
        d_curve=d_curve,
        interlude=interlude,
    )


def analyze_beatmap_sunny(
    beatmap: ManiaBeatmap,
    speed_rate: float = 1.0,
    with_interlude: bool = True,
) -> SunnyRebirthResult:
    """Convenience wrapper taking a parsed ManiaBeatmap."""
    return analyze_sunny_rebirth(
        notes=beatmap.notes,
        keycount=beatmap.keycount,
        od=beatmap.overall_difficulty,
        speed_rate=speed_rate,
        with_interlude=with_interlude,
    )


def compute_sunny_from_events(
    timestamps_ms: Iterable[float],
    lane_states: np.ndarray,
    keycount: int = 4,
    od: float = 8.0,
    with_interlude: bool = False,
) -> SunnyRebirthResult:
    """Reconstruct ManiaNotes from protocol event sequence (T_ev, K) and score via Sunny Rebirth.

    Lane states follow Protocol v1.1/v3: 0=NONE, 1=TAP, 2=LN_HEAD, 3=LN_TAIL.
    Used directly by inference Best-of-N reranking and Stage 3 GRPO reward.
    """
    ts = np.asarray(list(timestamps_ms), dtype=np.float64)
    ls = np.asarray(lane_states, dtype=np.int64)
    if ts.size == 0 or ls.size == 0:
        return analyze_sunny_rebirth([], keycount=keycount, od=od, with_interlude=with_interlude)

    open_ln: list[int | None] = [None] * keycount
    notes: list[ManiaNote] = []
    for i in range(ts.size):
        t = int(round(float(ts[i])))
        row = ls[i]
        for k in range(keycount):
            st = int(row[k])
            if st == 1:
                if open_ln[k] is not None:
                    # Force-close stale LN cleanly
                    start = open_ln[k]
                    if t > start:
                        notes.append(ManiaNote(lane=k, start_time_ms=start, end_time_ms=t, is_ln=True))
                    open_ln[k] = None
                notes.append(ManiaNote(lane=k, start_time_ms=t, end_time_ms=t, is_ln=False))
            elif st == 2:
                if open_ln[k] is not None:
                    start = open_ln[k]
                    if t > start:
                        notes.append(ManiaNote(lane=k, start_time_ms=start, end_time_ms=t, is_ln=True))
                open_ln[k] = t
            elif st == 3:
                if open_ln[k] is not None:
                    start = open_ln[k]
                    if t > start:
                        notes.append(ManiaNote(lane=k, start_time_ms=start, end_time_ms=t, is_ln=True))
                    else:
                        notes.append(ManiaNote(lane=k, start_time_ms=start, end_time_ms=start, is_ln=False))
                    open_ln[k] = None
    # Close any lingering open LN at the last timestamp + 50ms
    last_t = int(round(float(ts[-1]))) + 50
    for k in range(keycount):
        if open_ln[k] is not None:
            start = open_ln[k]
            notes.append(ManiaNote(lane=k, start_time_ms=start, end_time_ms=max(last_t, start + 50), is_ln=True))

    return analyze_sunny_rebirth(notes, keycount=keycount, od=od, with_interlude=with_interlude)
