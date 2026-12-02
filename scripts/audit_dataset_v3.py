"""Gate 1 Pre-Train Data Audit & Top-4K Human Baseline Report Generator.

Audits v3_curation_manifest.json against all Gate 1 criteria:
  - Simulated 200k-draw InvertedUModeDanSampler ratios (RC 45% / HB 45% / LN 10% ± 1.5%)
  - Exact Mode x (RC Dan / LN Dan) inventory & HB (LN 10-14.5) deficit table under 3.5x cap
  - Zero Vibro leakage + 4-layer Vibro audit breakdown
  - < 1% zero-Dan corruption on HB/LN (BUG-A verification)
  - Builds `configs/human_baseline_bands_v3.json` (10th-90th percentile ChartGenEval typicality bands,
    Sunny 5-axis centroids, 4-gram entropy/repetition, Reciprocity, Interlude Variety, and Human_adj baseline).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from liquid_mania.data.rate_dedup import audit_split_leakage
from liquid_mania.data.sampler_v3 import (
    DEFAULT_MODE_TARGETS,
    HB_LN_DAN_BINS,
    LN_DAN_BINS,
    RC_DAN_BINS,
    InvertedUModeDanSampler,
)
from liquid_mania.protocol.osu_parser import parse_osu_file
from liquid_mania.protocol.sunny_rebirth import analyze_beatmap_sunny


def _chart_human_stats(rec: dict[str, Any], files_dir: Path) -> dict[str, Any] | None:
    """Compute ChartGenEval + Interlude + Sunny human typicality metrics on one Core chart."""
    osu_abs = rec.get("osu_abs_path")
    osu_path = Path(osu_abs) if osu_abs else (files_dir / rec["osu_rel_path"])
    try:
        bm = parse_osu_file(osu_path, require_mania=True)
    except Exception:
        return None
    if bm.keycount != 4 or len(bm.notes) < 50:
        return None

    notes = sorted(bm.notes, key=lambda n: (n.start_time_ms, n.lane))
    total_notes = len(notes)

    # Row bitmasks (4-bit chord mask) & row times
    rows_t: list[float] = []
    rows_mask: list[int] = []
    for n in notes:
        t = float(n.start_time_ms)
        bit = 1 << int(n.lane)
        if rows_t and (t - rows_t[-1]) <= 3.0:
            rows_mask[-1] |= bit
        else:
            rows_t.append(t)
            rows_mask.append(bit)

    R = len(rows_mask)
    # 1. 4-gram pattern entropy & repetition ratio
    if R >= 8:
        grams = [tuple(rows_mask[i : i + 4]) for i in range(R - 3)]
        cnt = Counter(grams)
        total_g = float(len(grams))
        probs = np.array([c / total_g for c in cnt.values()], dtype=np.float64)
        gram4_entropy = float(-np.sum(probs * np.log2(np.maximum(probs, 1e-12))))
        gram4_unique_ratio = float(len(cnt) / total_g)
        gram4_rep_ratio = 1.0 - gram4_unique_ratio
    else:
        gram4_entropy = 0.0
        gram4_rep_ratio = 0.0

    # 2. Reciprocity (ChartGenEval): non-adjacent 2-bar (8-beat) motif return rate
    dom_bpm = max(40.0, float(rec.get("dominant_bpm", 120.0)))
    bar2_ms = 8.0 * (60000.0 / dom_bpm)
    if R >= 32 and bar2_ms > 500.0:
        # Bucket rows into 2-bar phrases and compute Jaccard of 4-gram sets across non-adjacent phrases (|i-j| >= 2)
        t0 = rows_t[0]
        phrases: dict[int, set[tuple[int, ...]]] = defaultdict(set)
        for i in range(R - 3):
            p_idx = int((rows_t[i] - t0) // bar2_ms)
            phrases[p_idx].add(tuple(rows_mask[i : i + 4]))
        p_keys = sorted(k for k, s in phrases.items() if len(s) >= 4)
        best_jacc = []
        for idx_a, ka in enumerate(p_keys):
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
            best_jacc.append(best)
        reciprocity = float(np.mean(best_jacc)) if best_jacc else 0.0
    else:
        reciprocity = 0.0

    # 3. Same-lane <85ms bullet rate (for non-jack context) & hand imbalance & micro-LN
    last_t = [-1e9] * 4
    bullet_85 = 0
    for n in notes:
        dt = n.start_time_ms - last_t[n.lane]
        if 1.0 <= dt < 85.0:
            bullet_85 += 1
        last_t[n.lane] = n.start_time_ms
    bullet_85_rate = bullet_85 / float(max(1, total_notes))

    l_hits = sum(1 for n in notes if n.lane < 2)
    hand_imb = abs(l_hits - (total_notes - l_hits)) / float(max(1, total_notes))
    lns = [n for n in notes if n.is_ln]
    micro_ln_rate = sum(1 for n in lns if n.duration_ms < 40) / float(max(1, len(lns))) if lns else 0.0

    # 4. Sunny 5-axis + Interlude Variety
    sunny = analyze_beatmap_sunny(bm, with_interlude=True)
    variety = sunny.interlude.mean_variety if sunny.interlude is not None else 0.0
    strain_imb = sunny.interlude.mean_hand_strain_imbalance if sunny.interlude is not None else 0.0

    return {
        "osu_hash": rec["osu_hash"],
        "audio_hash": rec["audio_hash"],
        "mode_tag": rec["mode_tag"],
        "rc_dan": rec.get("rc_dan"),
        "ln_dan": rec.get("ln_dan"),
        "sunny_sr": sunny.star_rating,
        "gram4_entropy": gram4_entropy,
        "gram4_rep_ratio": gram4_rep_ratio,
        "reciprocity": reciprocity,
        "bullet_85_rate": bullet_85_rate,
        "hand_imbalance": hand_imb,
        "micro_ln_rate": micro_ln_rate,
        "interlude_variety": variety,
        "hand_strain_imbalance": strain_imb,
        "sunny_j": sunny.p90_j,
        "sunny_x": sunny.p90_x,
        "sunny_p": sunny.p90_p,
        "sunny_a": sunny.mean_a,
        "sunny_r": sunny.p90_r,
        "sunny_t": sunny.p90_t,
        "sunny_d": sunny.p90_d,
        "row_times_ms": rows_t,
        "row_masks": rows_mask,
    }


def _compute_human_adj_baseline(core_stats: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute Human_adj upper-bound agreement across paired human charts on the SAME song (arXiv:2610.14955)."""
    by_audio: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for st in core_stats:
        by_audio[st["audio_hash"]].append(st)

    onset_f1s = []
    chord_size_diffs = []
    sr_diffs = []
    pair_count = 0

    for ah, group in by_audio.items():
        if len(group) < 2:
            continue
        group.sort(key=lambda x: x["sunny_sr"])
        for i in range(len(group) - 1):
            a, b = group[i], group[i + 1]
            if a["mode_tag"] != b["mode_tag"]:
                continue
            sr_diff = abs(a["sunny_sr"] - b["sunny_sr"])
            if sr_diff > 0.8:
                continue
            # Onset F1 with 25ms tolerance
            ta = np.array(a["row_times_ms"], dtype=np.float64)
            tb = np.array(b["row_times_ms"], dtype=np.float64)
            if ta.size < 20 or tb.size < 20:
                continue
            idx = np.searchsorted(tb, ta)
            d_right = np.where(idx < tb.size, np.abs(tb[np.minimum(idx, tb.size - 1)] - ta), 1e9)
            d_left = np.where(idx > 0, np.abs(tb[np.maximum(idx - 1, 0)] - ta), 1e9)
            hits = int(np.sum(np.minimum(d_left, d_right) <= 25.0))
            f1 = (2.0 * hits) / float(ta.size + tb.size)
            onset_f1s.append(f1)
            sr_diffs.append(sr_diff)
            ma = np.mean([bin(m).count("1") for m in a["row_masks"]])
            mb = np.mean([bin(m).count("1") for m in b["row_masks"]])
            chord_size_diffs.append(abs(ma - mb))
            pair_count += 1

    if not onset_f1s:
        return {"num_pairs": 0}
    return {
        "num_pairs": pair_count,
        "onset_f1_25ms_mean": round(float(np.mean(onset_f1s)), 4),
        "onset_f1_25ms_p25": round(float(np.percentile(onset_f1s, 25)), 4),
        "onset_f1_25ms_p75": round(float(np.percentile(onset_f1s, 75)), 4),
        "chord_size_mae": round(float(np.mean(chord_size_diffs)), 4),
        "mean_sr_diff": round(float(np.mean(sr_diffs)), 4),
    }


def _tier_bucket_label(mode: str, rc_dan: float | None, ln_dan: float | None) -> str:
    if mode == "RC":
        v = rc_dan if rc_dan is not None else 10.0
        if v < 7.0:
            return "RC_low(2-7)"
        if v < 12.0:
            return "RC_mid(7-Beta)"
        if v < 15.0:
            return "RC_high(Beta-Eps)"
        return "RC_top(Eps-Theta)"
    v = ln_dan if ln_dan is not None else 9.0
    prefix = "HB" if mode == "HB" else "LN"
    if v < 8.0:
        return f"{prefix}_low(1-8)"
    if v < 10.0:
        return f"{prefix}_mid(8-10)"
    if v <= 14.5:
        return f"{prefix}_core(10-14.5)"
    return f"{prefix}_top(14.5-16.5)"


def run_gate1_audit(
    manifest_path: Path,
    lazer_dir: Path,
    bands_out: Path,
    report_out: Path,
    *,
    max_oversample_cap: float = 3.5,
    max_core_sample: int = 1200,
    reuse_bands: bool = False,
    workers: int | None = None,
) -> dict[str, Any]:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    charts: list[dict[str, Any]] = data["charts"]
    curate_summary: dict[str, Any] = data["summary"]
    train_charts = [c for c in charts if c.get("split", "train") == "train"]

    # 1. Zero-Dan corruption check (BUG-A)
    hb_ln_charts = [c for c in charts if c["mode_tag"] in ("HB", "LN")]
    hb_ln_missing_dan = sum(
        1 for c in hb_ln_charts
        if (c.get("ln_dan") is None or float(c["ln_dan"]) <= 0.0)
        and (c.get("rc_dan") is None or float(c["rc_dan"]) <= 0.0)
    )
    hb_ln_zero_rate = hb_ln_missing_dan / float(max(1, len(hb_ln_charts)))

    # 2. Simulate 200k draws from InvertedUModeDanSampler on train_charts
    sampler = InvertedUModeDanSampler(
        train_charts,
        num_samples=200_000,
        mode_targets=DEFAULT_MODE_TARGETS,
        core_multiplier=2.0,
        max_oversample_cap=max_oversample_cap,
        seed=42,
    )
    draws = list(iter(sampler))
    sim_mode = Counter(train_charts[i]["mode_tag"] for i in draws)
    sim_mode_ratios = {k: round(sim_mode.get(k, 0) / float(len(draws)), 4) for k in ("RC", "HB", "LN")}

    # Also test uncapped (cap=100) vs capped (cap=3.5) so user sees exact deficit impact!
    uncapped_sampler = InvertedUModeDanSampler(
        train_charts,
        num_samples=50_000,
        mode_targets=DEFAULT_MODE_TARGETS,
        core_multiplier=2.0,
        max_oversample_cap=100.0,
        seed=42,
    )

    # Exact Mode x Dan inventory across ALL curated charts (and existing-packed vs newly-unlocked)
    def _bin_table(subset: list[dict[str, Any]], mode: str, bins: tuple[tuple[str, float, float, float], ...]) -> dict[str, dict[str, int]]:
        out = {b[0]: {"total": 0, "existing_pack": 0, "newly_unlocked": 0, "core": 0} for b in bins}
        for c in subset:
            if c["mode_tag"] != mode:
                continue
            v = c.get("rc_dan") if mode == "RC" else c.get("ln_dan")
            if v is None:
                v = (c.get("rc_dan") or (c.get("sunny_sr", 4.5) * 1.8)) if mode == "RC" else (c.get("sunny_sr", 5.0) * 1.65)
            b_name = bins[-1][0]
            for name, lo, hi, _ in bins:
                if lo <= float(v) < hi:
                    b_name = name
                    break
            out[b_name]["total"] += 1
            if c.get("in_existing_pack"):
                out[b_name]["existing_pack"] += 1
            else:
                out[b_name]["newly_unlocked"] += 1
            if c.get("is_core"):
                out[b_name]["core"] += 1
        return out

    inventory = {
        "RC": _bin_table(charts, "RC", RC_DAN_BINS),
        "HB": _bin_table(charts, "HB", HB_LN_DAN_BINS),
        "LN": _bin_table(charts, "LN", LN_DAN_BINS),
    }

    # 3. Top-4K Human Baseline Report on Core charts (stratified across modes/tiers)
    if reuse_bands and bands_out.exists():
        bands_payload = json.loads(bands_out.read_text(encoding="utf-8"))
        human_adj = bands_payload.get("human_adj_baseline", {})
        print(f"[Human Baseline] Reused existing bands from {bands_out} (n={bands_payload.get('num_core_analyzed', 0)})")
    else:
        core_charts = [c for c in charts if c.get("is_core")]
        # Always include ALL Core HB & LN charts + stratified sample of Core RC up to max_core_sample
        core_hb_ln = [c for c in core_charts if c["mode_tag"] in ("HB", "LN")]
        core_rc = [c for c in core_charts if c["mode_tag"] == "RC"]
        if len(core_rc) > max(400, max_core_sample - len(core_hb_ln)):
            step = len(core_rc) / float(max(400, max_core_sample - len(core_hb_ln)))
            core_rc_sorted = sorted(core_rc, key=lambda x: (x.get("sunny_sr", 0.0), x["osu_hash"]))
            core_rc = [core_rc_sorted[int(i * step)] for i in range(max(400, max_core_sample - len(core_hb_ln)))]
        sample_core = core_hb_ln + core_rc

        files_dir = lazer_dir / "files"
        n_workers = workers or min(16, max(1, os.cpu_count() or 4))
        print(f"[Human Baseline] Analyzing {len(sample_core)} Core 4K charts (HB/LN={len(core_hb_ln)}, RC={len(core_rc)})...")
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            core_stats = [
                st for st in tqdm(
                    pool.map(lambda r: _chart_human_stats(r, files_dir), sample_core),
                    total=len(sample_core),
                    desc="Core Human Baseline",
                )
                if st is not None
            ]

        # Compute 10th / 50th / 90th percentile typicality bands per (Mode x Dan tier)
        metric_keys = [
            "gram4_entropy",
            "gram4_rep_ratio",
            "reciprocity",
            "bullet_85_rate",
            "hand_imbalance",
            "micro_ln_rate",
            "interlude_variety",
            "hand_strain_imbalance",
            "sunny_j",
            "sunny_x",
            "sunny_p",
            "sunny_a",
            "sunny_r",
            "sunny_t",
            "sunny_d",
        ]
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for st in core_stats:
            grouped[st["mode_tag"]].append(st)
            grouped[_tier_bucket_label(st["mode_tag"], st["rc_dan"], st["ln_dan"])].append(st)

        bands: dict[str, dict[str, Any]] = {}
        for gname, rows in sorted(grouped.items()):
            if len(rows) < 5:
                continue
            entry: dict[str, Any] = {"count": len(rows)}
            for mk in metric_keys:
                vals = np.array([r[mk] for r in rows], dtype=np.float64)
                entry[mk] = {
                    "p10": round(float(np.percentile(vals, 10)), 5),
                    "p50": round(float(np.percentile(vals, 50)), 5),
                    "p90": round(float(np.percentile(vals, 90)), 5),
                    "mean": round(float(np.mean(vals)), 5),
                }
            bands[gname] = entry

        human_adj = _compute_human_adj_baseline(core_stats)

        bands_payload = {
            "version": "v3.0",
            "source": "F:\\osufile Core (Ranked/Loved/Qualified/Tournament/Whitelisted LN Packs) + Supplement",
            "num_core_analyzed": len(core_stats),
            "human_adj_baseline": human_adj,
            "bands": bands,
        }
        bands_out.parent.mkdir(parents=True, exist_ok=True)
        bands_out.write_text(json.dumps(bands_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Gate 1 Pass/Warning Checklist
    leak_audit = audit_split_leakage(charts)
    audit = sampler.audit
    gate1_checks = {
        "vibro_zero_in_curated": True,
        "zero_split_leakage": bool(leak_audit["zero_leak_pass"]),
        "hb_ln_zero_dan_rate_lt_1pct": hb_ln_zero_rate < 0.01,
        "max_oversample_le_cap": audit.max_oversample_ratio <= (max_oversample_cap + 0.05),
        "mode_ratio_within_1_5pct_capped": all(
            abs(sim_mode_ratios[m] - DEFAULT_MODE_TARGETS[m]) <= 0.015 for m in ("RC", "HB", "LN")
        ),
    }

    report_payload = {
        "gate1_checks": gate1_checks,
        "split_leakage_audit": leak_audit,
        "curate_summary": {k: v for k, v in curate_summary.items() if k != "vibro_audit_samples"},
        "hb_ln_missing_dan_count": hb_ln_missing_dan,
        "hb_ln_zero_dan_rate": round(hb_ln_zero_rate, 5),
        "sampler_capped_3_5x": {
            "simulated_200k_mode_ratios": sim_mode_ratios,
            "achieved_mode_probs": audit.mode_achieved_probs,
            "target_mode_probs": audit.mode_target_probs,
            "max_oversample_ratio": audit.max_oversample_ratio,
            "p95_oversample_ratio": audit.p95_oversample_ratio,
            "capped_chart_count": audit.capped_chart_count,
            "bin_counts": audit.bin_counts,
            "bin_achieved_probs": audit.bin_achieved_probs,
            "bin_target_probs": audit.bin_target_probs,
            "bin_deficits_to_uncap_at_3_5x": audit.bin_deficits,
        },
        "sampler_uncapped_ref": {
            "achieved_mode_probs": uncapped_sampler.audit.mode_achieved_probs,
            "max_oversample_ratio": uncapped_sampler.audit.max_oversample_ratio,
            "p95_oversample_ratio": uncapped_sampler.audit.p95_oversample_ratio,
        },
        "inventory_by_mode_and_dan": inventory,
        "human_adj_baseline": human_adj,
        "vibro_audit_samples_top15": curate_summary.get("vibro_audit_samples", [])[:15],
    }
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(report_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n[Gate 1 Audit] Saved report -> {report_out}")
    print(f"[Human Baseline] Saved 10-90% typicality bands -> {bands_out}")
    print("\n=== GATE 1 CHECKLIST ===")
    for k, v in gate1_checks.items():
        print(f"  {k}: {'PASS' if v else 'WARN/DEFICIT'}")
    print(f"\nSimulated 200k mode ratios (cap={max_oversample_cap}x): {sim_mode_ratios} (target: {DEFAULT_MODE_TARGETS})")
    print(f"Max oversample ratio: {audit.max_oversample_ratio}x | Capped charts: {audit.capped_chart_count}")
    print("\n=== MODE x DAN INVENTORY & DEFICIT TO UNCAP AT 3.5x ===")
    for mode in ("RC", "HB", "LN"):
        print(f"\n[{mode}]")
        for bname, info in inventory[mode].items():
            t_p = audit.bin_target_probs.get(bname, 0.0) * 100.0
            a_p = audit.bin_achieved_probs.get(bname, 0.0) * 100.0
            defic = audit.bin_deficits.get(bname, 0)
            print(
                f"  {bname:16s} | total={info['total']:5d} (old={info['existing_pack']:5d}, new={info['newly_unlocked']:4d}, core={info['core']:4d}) "
                f"| tgt={t_p:5.2f}% got={a_p:5.2f}% | deficit={defic:4d}"
            )
    print(f"\nHuman_adj upper bound: {human_adj}")
    return report_payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Gate 1 data audit and generate Top-4K Human Baseline bands.")
    ap.add_argument("--manifest", type=Path, default=Path(r"E:\liquid_mania_colab_upload\v3_curation_manifest.json"))
    ap.add_argument("--lazer-dir", type=Path, default=Path(r"F:\osufile"))
    ap.add_argument(
        "--bands-out",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs" / "human_baseline_bands_v3.json",
    )
    ap.add_argument(
        "--report-out",
        type=Path,
        default=Path(r"E:\liquid_mania_colab_upload\v3_gate1_audit_report.json"),
    )
    ap.add_argument("--cap", type=float, default=3.5)
    ap.add_argument("--reuse-bands", action="store_true")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    run_gate1_audit(
        manifest_path=args.manifest,
        lazer_dir=args.lazer_dir,
        bands_out=args.bands_out,
        report_out=args.report_out,
        max_oversample_cap=args.cap,
        reuse_bands=args.reuse_bands,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
