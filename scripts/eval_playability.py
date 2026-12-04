"""ChartGenEval Non-Collapsed Multi-Dimensional Playability Evaluator & ACS Auditor.

Implements the exact Gate 2 / Gate 3 non-collapsed evaluation architecture:
  A. Unilateral Feasibility Hard Redlines (NEVER collapsed into one scalar!):
     1. Whole-chart 3-level grid phase offset delta_hat (ChartGenEval Eq. 3: bar=0.2, beat=0.3, 1/8=0.5, tau=12ms)
     2. Local 48-tick grid snap rate (<=6ms) & timing_p99 tail error
     3. Non-jack <85ms bullet rate & micro-LN <40ms rate
     4. Local density-spike limit & Loop-Collapse (L=16, R=4) detection (ICMR 2026)
  B. Bilateral Middle-80% Human Typicality Bands & Musicality (ChartGenEval Eq. 1):
     1. 4-gram entropy & repetition band score s(x)
     2. Interlude +-750ms Variety & hand strain imbalance
     3. Reciprocity (non-adjacent 2-bar motif return)
     4. Run-Head Onset Support & Pitch Relevance (PR) correlation
     5. First-principles Sunny Rebirth SR / 5-axis alignment & L/R hand balance
     6. Audio Contribution Score ACS = (S_true - S_shuf) / (S_forced - S_shuf) (ICMR 2026)
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from liquid_mania.protocol.events import compute_dominant_bpm
from liquid_mania.protocol.osu_parser import parse_osu_file
from liquid_mania.protocol.schema import ManiaBeatmap, ManiaNote, TimingPoint
from liquid_mania.protocol.sunny_rebirth import analyze_beatmap_sunny
from liquid_mania.training.grpo_v3 import typicality_band_score


def compute_3level_grid_phase_offset(
    note_times_ms: np.ndarray,
    timing_points: Sequence[TimingPoint],
    tau_ms: float = 12.0,
    search_range_ms: float = 60.0,
    step_ms: float = 1.0,
) -> tuple[float, float, float]:
    """ChartGenEval Eq. (3) whole-chart 3-level grid phase offset delta_hat (ms).

    Finds global shift `delta_hat` in [-search_range_ms, +search_range_ms] maximizing
    weighted Gaussian alignment to 3 musical grid levels (bar=0.2, beat=0.3, 1/8=0.5, tau=12ms).
    Catches 15-60ms global phase drift missed by nearest-grid snap error!

    Returns:
        (delta_hat_ms, snap_rate_6ms, timing_p99_ms)
    """
    ts = np.asarray(note_times_ms, dtype=np.float64)
    if ts.size == 0:
        return 0.0, 1.0, 0.0

    redlines = sorted(
        (tp for tp in timing_points if tp.uninherited and tp.beat_length > 0),
        key=lambda tp: tp.time_ms,
    )
    if not redlines:
        redlines = [TimingPoint(time_ms=0.0, beat_length=500.0, meter=4, uninherited=True)]

    red_t = np.array([tp.time_ms for tp in redlines], dtype=np.float64)
    red_bl = np.array([max(10.0, float(tp.beat_length)) for tp in redlines], dtype=np.float64)
    red_m = np.array([max(1, int(tp.meter)) for tp in redlines], dtype=np.float64)

    idx = np.clip(np.searchsorted(red_t, ts, side="right") - 1, 0, len(redlines) - 1)
    rel_ms = ts - red_t[idx]
    bl = red_bl[idx]
    bar_len = bl * red_m[idx]
    eighth_len = bl / 2.0  # 1/2 beat = 8th note (or 1/4 beat = 16th in 4K)
    sixteenth_len = bl / 4.0

    def _dist_to_grid(r_ms: np.ndarray, period: np.ndarray) -> np.ndarray:
        rem = np.mod(r_ms, period)
        return np.minimum(rem, period - rem)

    # Search delta in [-search_range_ms, +search_range_ms]
    deltas = np.arange(-search_range_ms, search_range_ms + 0.5 * step_ms, step_ms, dtype=np.float64)
    inv_2tau2 = 0.5 / (float(tau_ms) ** 2)
    best_delta = 0.0
    best_score = -1.0
    for d in deltas:
        shifted = rel_ms - d
        d_bar = _dist_to_grid(shifted, bar_len)
        d_beat = _dist_to_grid(shifted, bl)
        d_sub = _dist_to_grid(shifted, sixteenth_len)
        sc = float(
            np.mean(
                0.2 * np.exp(-(d_bar ** 2) * inv_2tau2)
                + 0.3 * np.exp(-(d_beat ** 2) * inv_2tau2)
                + 0.5 * np.exp(-(d_sub ** 2) * inv_2tau2)
            )
        )
        if sc > best_score:
            best_score = sc
            best_delta = float(d)

    # Local 48-tick/beat grid error (unshifted) for snap rate <=6ms & timing_p99
    tick48 = bl / 48.0
    # Distance to nearest musical snap among 1/4, 1/3, 1/6, 1/8, 1/12, 1/16
    err_4 = _dist_to_grid(rel_ms, bl / 4.0)
    err_3 = _dist_to_grid(rel_ms, bl / 3.0)
    err_8 = _dist_to_grid(rel_ms, bl / 8.0)
    err_6 = _dist_to_grid(rel_ms, bl / 6.0)
    err_12 = _dist_to_grid(rel_ms, bl / 12.0)
    err_min = np.minimum(np.minimum(err_4, err_3), np.minimum(err_8, np.minimum(err_6, err_12)))
    snap_6ms = float(np.mean(err_min <= 6.0))
    p99_ms = float(np.percentile(err_min, 99))
    return round(best_delta, 2), round(snap_6ms, 5), round(p99_ms, 2)


def detect_loop_collapse(row_masks: Sequence[int], min_len: int = 16, min_repeats: int = 4) -> tuple[bool, float]:
    """ICMR 2026 loop-collapse detector: contiguous exact repeat of length >= L for >= R times."""
    n = len(row_masks)
    if n < min_len * min_repeats:
        return False, 0.0
    collapsed_rows = 0
    i = 0
    while i <= n - min_len * min_repeats:
        pat = row_masks[i : i + min_len]
        reps = 1
        while i + (reps + 1) * min_len <= n and row_masks[i + reps * min_len : i + (reps + 1) * min_len] == pat:
            reps += 1
        if reps >= min_repeats:
            collapsed_rows += reps * min_len
            i += reps * min_len
        else:
            i += 1
    ratio = collapsed_rows / float(max(1, n))
    return collapsed_rows > 0, round(ratio, 5)


def evaluate_beatmap_playability(
    beatmap: ManiaBeatmap,
    *,
    audio_centroid_100hz: np.ndarray | None = None,
    audio_flux_100hz: np.ndarray | None = None,
    target_sunny_sr: float | None = None,
    target_is_jack: bool = False,
    human_band: Mapping[str, Mapping[str, float]] | None = None,
) -> dict[str, Any]:
    """Evaluate a 4K beatmap into non-collapsed Feasibility Redlines + Typicality & Musicality."""
    K = beatmap.keycount
    notes = sorted(beatmap.notes, key=lambda n: (n.start_time_ms, n.lane))
    total_notes = len(notes)
    if total_notes < 8:
        return {
            "feasibility": {"pass_all": False, "too_few_notes": True},
            "typicality": {},
            "summary": {"total_notes": total_notes},
        }

    # Build row sequence (3ms tolerance)
    rows_t: list[float] = []
    rows_mask: list[int] = []
    rows_mean_lane: list[float] = []
    for n in notes:
        t = float(n.start_time_ms)
        bit = 1 << int(n.lane)
        if rows_t and (t - rows_t[-1]) <= 3.0:
            rows_mask[-1] |= bit
            rows_mean_lane[-1] = 0.5 * (rows_mean_lane[-1] + float(n.lane))
        else:
            rows_t.append(t)
            rows_mask.append(bit)
            rows_mean_lane.append(float(n.lane))

    rows_t_np = np.array(rows_t, dtype=np.float64)
    note_t_np = np.array([n.start_time_ms for n in notes], dtype=np.float64)

    # --- A. FEASIBILITY REDLINE METRICS ---
    delta_hat_ms, snap_6ms, timing_p99_ms = compute_3level_grid_phase_offset(
        rows_t_np, beatmap.timing_points
    )

    t_min, t_max = float(note_t_np[0]), float(note_t_np[-1])
    dom_bpm = compute_dominant_bpm(beatmap.timing_points, duration_ms=max(t_max, 2000.0))
    quarter_ms = 60000.0 / max(40.0, dom_bpm) / 4.0
    # BPM-aware bullet floor: <=158 BPM keeps exact 85ms; high BPM (>=180) allows clean 1/4 minijacks
    # (e.g. 71.4ms at 210 BPM >= 64.3ms) while still strictly blocking 1/6 & 1/8 vibro bullets!
    eff_bullet_ms = min(85.0, max(58.0, 0.90 * quarter_ms))

    last_t = [-1e9] * K
    bullets_85 = 0
    bullets_eff = 0
    for n in notes:
        dt = n.start_time_ms - last_t[n.lane]
        if 1.0 <= dt < 85.0:
            bullets_85 += 1
        if 1.0 <= dt < eff_bullet_ms:
            bullets_eff += 1
        last_t[n.lane] = n.start_time_ms
    bullet_85_rate = bullets_85 / float(max(1, total_notes))
    bullet_eff_rate = bullets_eff / float(max(1, total_notes))

    lns = [n for n in notes if n.is_ln]
    micro_ln_rate = sum(1 for n in lns if n.duration_ms < 40) / float(max(1, len(lns))) if lns else 0.0

    # Local 1-second peak density spike vs song median active NPS
    n_sec = max(1, int(math.ceil((t_max - t_min + 1.0) / 1000.0)))
    sec_bins = np.histogram(note_t_np, bins=n_sec, range=(t_min, t_min + n_sec * 1000.0))[0]
    active_sec = sec_bins[sec_bins > 0]
    med_nps = float(np.median(active_sec)) if active_sec.size > 0 else 1.0
    peak_nps = float(np.max(sec_bins)) if sec_bins.size > 0 else 0.0
    density_spike_ratio = peak_nps / max(1.0, med_nps)

    has_loop, loop_ratio = detect_loop_collapse(rows_mask, min_len=16, min_repeats=4)

    feasibility = {
        "grid_phase_offset_ms": delta_hat_ms,
        "abs_grid_phase_offset_ms": abs(delta_hat_ms),
        "snap_rate_6ms": snap_6ms,
        "timing_p99_ms": timing_p99_ms,
        "bullet_85_rate": round(bullet_85_rate, 5),
        "bullet_eff_ms": round(eff_bullet_ms, 1),
        "bullet_eff_rate": round(bullet_eff_rate, 5),
        "micro_ln_rate": round(micro_ln_rate, 5),
        "peak_nps": round(peak_nps, 2),
        "density_spike_ratio": round(density_spike_ratio, 3),
        "loop_collapse_detected": has_loop,
        "loop_collapse_ratio": loop_ratio,
        # Individual redline pass flags (kept separate — NEVER collapsed!)
        "pass_phase_offset": abs(delta_hat_ms) <= 8.0,
        "pass_timing_p99": timing_p99_ms <= 15.0,
        "pass_bullet": bullet_eff_rate <= (0.12 if target_is_jack else 0.015),
        "pass_micro_ln": micro_ln_rate <= 0.02,
        "pass_density_spike": peak_nps <= 45.0 and density_spike_ratio <= 4.5,
        "pass_no_loop_collapse": not has_loop,
    }
    feasibility["pass_all"] = all(
        feasibility[k]
        for k in (
            "pass_phase_offset",
            "pass_timing_p99",
            "pass_bullet",
            "pass_micro_ln",
            "pass_density_spike",
            "pass_no_loop_collapse",
        )
    )

    # --- B. TYPICALITY & MUSICALITY METRICS ---
    sunny = analyze_beatmap_sunny(beatmap, with_interlude=True)
    band = human_band or {}

    # 4-gram entropy & repetition
    R = len(rows_mask)
    if R >= 8:
        grams = [tuple(rows_mask[i : i + 4]) for i in range(R - 3)]
        cnt = Counter(grams)
        probs = np.array([c / float(len(grams)) for c in cnt.values()], dtype=np.float64)
        gram4_entropy = float(-np.sum(probs * np.log2(np.maximum(probs, 1e-12))))
        gram4_rep_ratio = 1.0 - float(len(cnt) / float(len(grams)))
    else:
        gram4_entropy = 0.0
        gram4_rep_ratio = 0.0

    # Reciprocity (non-adjacent 2-bar phrase return)
    dom_bpm = compute_dominant_bpm(beatmap.timing_points, duration_ms=max(t_max, 2000.0))
    bar2_ms = 8.0 * (60000.0 / max(40.0, dom_bpm))
    reciprocity = 0.0
    if R >= 32 and bar2_ms > 500.0:
        t0 = rows_t[0]
        phrases: dict[int, set[tuple[int, ...]]] = defaultdict(set)
        for i in range(R - 3):
            phrases[int((rows_t[i] - t0) // bar2_ms)].add(tuple(rows_mask[i : i + 4]))
        p_keys = sorted(k for k, s in phrases.items() if len(s) >= 4)
        bests = []
        for ka in p_keys:
            sa = phrases[ka]
            best = 0.0
            for kb in p_keys:
                if abs(ka - kb) < 2:
                    continue
                sb = phrases[kb]
                inter = len(sa & sb)
                if inter > 0:
                    j = inter / float(len(sa | sb))
                    if j > best:
                        best = j
            bests.append(best)
        reciprocity = float(np.mean(bests)) if bests else 0.0

    # Hand balance
    l_hits = sum(1 for n in notes if n.lane < K // 2)
    hand_imb = abs(l_hits - (total_notes - l_hits)) / float(max(1, total_notes))
    inter_var = sunny.interlude.mean_variety if sunny.interlude is not None else 0.0
    strain_imb = sunny.interlude.mean_hand_strain_imbalance if sunny.interlude is not None else 0.0

    # Pitch Relevance (PR) correlation between lane step direction & spectral centroid delta
    pr_corr: float | None = None
    if audio_centroid_100hz is not None and len(audio_centroid_100hz) > 10 and R >= 8:
        cent = np.asarray(audio_centroid_100hz, dtype=np.float64)
        dlane = []
        dcent = []
        for i in range(1, R):
            if (rows_t[i] - rows_t[i - 1]) > 500.0:
                continue
            f0 = min(len(cent) - 1, max(0, int(round(rows_t[i - 1] / 10.0))))
            f1 = min(len(cent) - 1, max(0, int(round(rows_t[i] / 10.0))))
            dl = rows_mean_lane[i] - rows_mean_lane[i - 1]
            dc = cent[f1] - cent[f0]
            if abs(dl) > 1e-4 and abs(dc) > 1e-5:
                dlane.append(dl)
                dcent.append(dc)
        if len(dlane) >= 10:
            c_mat = np.corrcoef(dlane, dcent)
            if np.isfinite(c_mat[0, 1]):
                pr_corr = round(float(c_mat[0, 1]), 4)

    # Run-Head Onset Support
    run_head_z: float | None = None
    if audio_flux_100hz is not None and len(audio_flux_100hz) > 10 and R >= 4:
        fl = np.asarray(audio_flux_100hz, dtype=np.float64)
        fm, fs = float(np.mean(fl)), max(1e-4, float(np.std(fl)))
        zs = []
        for i, rt in enumerate(rows_t):
            if i == 0 or (rt - rows_t[i - 1]) >= 180.0:
                fi = min(len(fl) - 1, max(0, int(round(rt / 10.0))))
                peak = float(np.max(fl[max(0, fi - 2) : min(len(fl), fi + 3)]))
                zs.append((peak - fm) / fs)
        if zs:
            run_head_z = round(float(np.mean(zs)), 4)

    b_ent = band.get("gram4_entropy", {"p10": 4.2, "p90": 7.8})
    b_rep = band.get("gram4_rep_ratio", {"p10": 0.15, "p90": 0.70})
    b_rec = band.get("reciprocity", {"p10": 0.05, "p90": 0.45})
    b_var = band.get("interlude_variety", {"p10": 2.5, "p90": 9.0})

    typicality = {
        "sunny_sr": round(sunny.star_rating, 4),
        "sunny_sr_abs_err": round(abs(sunny.star_rating - target_sunny_sr), 4) if target_sunny_sr is not None else None,
        "ln_ratio": round(sunny.ln_ratio, 4),
        "hand_imbalance": round(hand_imb, 5),
        "hand_strain_imbalance": round(strain_imb, 5),
        "gram4_entropy": round(gram4_entropy, 4),
        "gram4_entropy_band_score": round(typicality_band_score(gram4_entropy, b_ent["p10"], b_ent["p90"]), 4),
        "gram4_rep_ratio": round(gram4_rep_ratio, 4),
        "gram4_rep_band_score": round(typicality_band_score(gram4_rep_ratio, b_rep["p10"], b_rep["p90"]), 4),
        "reciprocity": round(reciprocity, 4),
        "reciprocity_band_score": round(typicality_band_score(reciprocity, b_rec["p10"], b_rec["p90"]), 4),
        "interlude_variety": round(inter_var, 4),
        "variety_band_score": round(typicality_band_score(inter_var, b_var["p10"], b_var["p90"]), 4),
        "pr_correlation": pr_corr,
        "run_head_onset_z": run_head_z,
        "sunny_axes": {
            "J": round(sunny.p90_j, 4),
            "X": round(sunny.p90_x, 4),
            "P": round(sunny.p90_p, 4),
            "A": round(sunny.mean_a, 4),
            "R": round(sunny.p90_r, 4),
            "T": round(sunny.p90_t, 4),
            "D": round(sunny.p90_d, 4),
        },
    }

    return {
        "feasibility": feasibility,
        "typicality": typicality,
        "summary": {
            "total_notes": total_notes,
            "num_rows": R,
            "dominant_bpm": round(dom_bpm, 2),
        },
    }


def compute_audio_contribution_score(
    score_true_audio: float,
    score_shuffled_audio: float,
    score_upper_ref: float = 1.0,
) -> float:
    """ICMR 2026 Audio Contribution Score: ACS = (S_true - S_shuf) / (S_ref - S_shuf).

    Verifies the generator truly attends to the audio rather than relying on metadata/AR priors.
    """
    denom = float(score_upper_ref) - float(score_shuffled_audio)
    if abs(denom) < 1e-6:
        return 0.0
    return round(float((score_true_audio - score_shuffled_audio) / denom), 4)


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate one or more .osu charts with ChartGenEval non-collapsed metrics.")
    ap.add_argument("osu_paths", nargs="+", type=Path)
    ap.add_argument(
        "--bands",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs" / "human_baseline_bands_v3.json",
    )
    ap.add_argument("--target-sr", type=float, default=None)
    args = ap.parse_args()

    bands_map: dict[str, Any] = {}
    if args.bands.exists():
        bands_map = json.loads(args.bands.read_text(encoding="utf-8")).get("bands", {})

    for p in args.osu_paths:
        bm = parse_osu_file(p, require_mania=True)
        lr = sum(1 for n in bm.notes if n.is_ln) / float(max(1, len(bm.notes)))
        mode = "RC" if lr <= 0.15 else ("LN" if lr >= 0.90 else "HB")
        res = evaluate_beatmap_playability(
            bm,
            target_sunny_sr=args.target_sr,
            human_band=bands_map.get(mode),
        )
        print(f"=== {p.name} ({mode}) ===")
        print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
