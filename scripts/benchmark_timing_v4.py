"""Offline constant-BPM val benchmark harness for Liquid-Mania v4 ArrowVortexTimingEngine.

Strictly rejects --split benchmark_holdout with ValueError. Uses AudioLoader(mode='local_ref'
or 'webdataset'), filters constant-BPM charts (max_bpm - min_bpm <= 0.01 AND circular redline
phase delta <= 5.0 ms), deduplicates by audio_sha256 (lexicographic chart_id tie-break),
evaluates active beats where macro_rms_db > -30.0 dB, and writes a structured JSON report.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Literal

import numpy as np
import pyarrow.parquet as pq

from liquid_mania.v4.dataset.audio_loader import AudioLoader
from liquid_mania.v4.timing.arrowvortex import ArrowVortexTimingEngine
from liquid_mania.v4.timing.flux import extract_timing_features


def _circ_dist_ms(a: float, b: float, period: float) -> float:
    d = abs(a - b) % period
    return min(d, period - d)


def _extract_constant_bpm_gt(
    raw_tps: list[tuple[int, float, float, bool]],
) -> tuple[float, float] | None:
    """Return `(gt_bpm, gt_offset_ms)` iff valid redlines are constant-BPM & phase-aligned.

    Input tuples are `(tp_order, time_ms, beat_length_ms, uninherited)`.
    Valid uninherited redlines satisfy `isfinite(time_ms) and isfinite(bl) and bl >= 30.0`,
    stably sorted by `(time_ms, tp_order)` with last-wins on duplicate `time_ms`.
    """
    valid = [
        (t, order, bl)
        for order, t, bl, uninh in raw_tps
        if uninh and math.isfinite(t) and math.isfinite(bl) and bl >= 30.0
    ]
    if not valid:
        return None
    valid.sort(key=lambda x: (x[0], x[1]))

    # Last-wins deduplication on duplicate time_ms (matching BeatGrid.from_timing_points)
    dedup: list[tuple[float, float]] = []
    for t, _order, bl in valid:
        if dedup and dedup[-1][0] == t:
            dedup[-1] = (t, bl)
        else:
            dedup.append((t, bl))

    bpms = [60000.0 / bl for _, bl in dedup]
    if (max(bpms) - min(bpms)) > 0.01:
        return None

    t0, bl0 = dedup[0]
    for t_i, _ in dedup[1:]:
        if _circ_dist_ms(t_i, t0, bl0) > 5.0:
            return None

    return 60000.0 / bl0, t0


def _evaluate_active_beat_phase(
    pred_bpm: float,
    pred_offset_ms: float,
    gt_bpm: float,
    gt_offset_ms: float,
    wav: np.ndarray,
    sample_rate: int,
) -> tuple[float, float]:
    """Compute per-song `(median_abs_phase_err_ms, median_signed_bias_ms)` over active beats."""
    feats = extract_timing_features(wav, sample_rate)
    dur_ms = float(wav.size) / float(sample_rate) * 1000.0
    bl_pred = 60000.0 / pred_bpm
    bl_gt = 60000.0 / gt_bpm

    k_lo = math.ceil((0.0 - pred_offset_ms) / bl_pred)
    k_hi = math.floor((dur_ms - pred_offset_ms) / bl_pred)
    if k_hi < k_lo:
        pred_beats = np.array([pred_offset_ms], dtype=np.float64)
    else:
        pred_beats = pred_offset_ms + np.arange(k_lo, k_hi + 1, dtype=np.float64) * bl_pred

    if feats.times_ms.size > 0 and feats.macro_rms_db.size == feats.times_ms.size:
        t0_ms = float(feats.times_ms[0])
        dt_ms = 1000.0 / feats.fps
        f_idx = np.clip(
            np.round((pred_beats - t0_ms) / dt_ms).astype(np.int64),
            0,
            feats.macro_rms_db.size - 1,
        )
        active = pred_beats[feats.macro_rms_db[f_idx] > -30.0]
        eval_beats = active if active.size > 0 else pred_beats
    else:
        eval_beats = pred_beats

    half_gt = 0.5 * bl_gt
    signed_d = np.mod(eval_beats - gt_offset_ms + half_gt, bl_gt) - half_gt
    return float(np.median(np.abs(signed_d))), float(np.median(signed_d))


def run_timing_benchmark(
    *,
    canonical_dir: Path,
    lazer_dir: Path | None,
    split: str = "val",
    limit: int = 50,
    seed: int = 42,
    out_report: Path,
    mode: Literal["local_ref", "webdataset"] = "local_ref",
    webdataset_dir: Path | None = None,
) -> dict[str, Any]:
    """Run constant-BPM timing benchmark on `split` and atomically write JSON report."""
    if split == "benchmark_holdout":
        raise ValueError("Refusing to run offline timing benchmark on sealed split='benchmark_holdout'")
    if split not in ("train", "val"):
        raise ValueError(f"Unsupported split={split!r} (expected 'val' or 'train')")

    canonical_dir = Path(canonical_dir)
    out_report = Path(out_report)

    charts_tbl = pq.read_table(
        canonical_dir / "charts.parquet",
        columns=["chart_id", "audio_sha256", "split"],
    )
    split_charts: dict[str, str] = {}
    for cid, sha, sp in zip(
        charts_tbl["chart_id"].to_pylist(),
        charts_tbl["audio_sha256"].to_pylist(),
        charts_tbl["split"].to_pylist(),
    ):
        if str(sp) == split:
            split_charts[str(cid)] = str(sha).lower()

    tps_tbl = pq.read_table(
        canonical_dir / "timing_points.parquet",
        columns=["chart_id", "tp_order", "time_ms", "beat_length_ms", "uninherited"],
    )
    tps_by_chart: dict[str, list[tuple[int, float, float, bool]]] = defaultdict(list)
    for cid, order, t_ms, bl_ms, uninh in zip(
        tps_tbl["chart_id"].to_pylist(),
        tps_tbl["tp_order"].to_pylist(),
        tps_tbl["time_ms"].to_pylist(),
        tps_tbl["beat_length_ms"].to_pylist(),
        tps_tbl["uninherited"].to_pylist(),
    ):
        cid_s = str(cid)
        if cid_s in split_charts:
            tps_by_chart[cid_s].append((int(order), float(t_ms), float(bl_ms), bool(uninh)))

    # Filter constant-BPM charts & deduplicate by audio_sha256 (lexicographic chart_id tie-break)
    best_by_audio: dict[str, tuple[str, float, float]] = {}
    for cid in sorted(split_charts.keys()):
        gt = _extract_constant_bpm_gt(tps_by_chart.get(cid, []))
        if gt is None:
            continue
        sha = split_charts[cid]
        if sha not in best_by_audio:
            best_by_audio[sha] = (cid, gt[0], gt[1])

    candidates = [
        (sha, cid, gt_bpm, gt_off)
        for sha, (cid, gt_bpm, gt_off) in sorted(best_by_audio.items(), key=lambda kv: kv[1][0])
    ]
    rng = random.Random(seed)
    rng.shuffle(candidates)
    selected = candidates[: max(0, int(limit))]

    engine = ArrowVortexTimingEngine()
    per_song: list[dict[str, Any]] = []
    exact_errs: list[float] = []
    exact_signed: list[float] = []
    all_errs: list[float] = []
    latencies: list[float] = []
    exact_hits = 0
    octave_hits = 0
    false_var_hits = 0

    with AudioLoader(
        mode=mode,
        canonical_dir=canonical_dir if mode == "local_ref" else None,
        lazer_dir=lazer_dir,
        webdataset_dir=webdataset_dir,
    ) as loader:
        for sha, cid, gt_bpm, gt_off in selected:
            wav = loader.load_mono_48k(sha)
            t0 = time.perf_counter()
            res = engine.analyze(wav, sample_rate=48000)
            lat = time.perf_counter() - t0
            latencies.append(lat)

            phase_err, signed_bias = _evaluate_active_beat_phase(
                res.primary_bpm,
                res.primary_offset_ms,
                gt_bpm,
                gt_off,
                wav,
                48000,
            )
            all_errs.append(phase_err)

            is_exact = abs(res.primary_bpm - gt_bpm) <= 0.15
            is_octave = min(abs(res.primary_bpm / m - gt_bpm) for m in (0.5, 1.0, 2.0)) <= 0.15
            if is_exact:
                exact_hits += 1
                exact_errs.append(phase_err)
                exact_signed.append(signed_bias)
            if is_octave:
                octave_hits += 1
            if res.is_variable_bpm:
                false_var_hits += 1

            per_song.append(
                {
                    "chart_id": cid,
                    "audio_sha256": sha,
                    "gt_bpm": round(gt_bpm, 5),
                    "pred_bpm": round(res.primary_bpm, 5),
                    "gt_offset_ms": round(gt_off, 3),
                    "pred_offset_ms": round(res.primary_offset_ms, 3),
                    "phase_err_ms": round(phase_err, 4),
                    "signed_bias_ms": round(signed_bias, 4),
                    "latency_sec": round(lat, 4),
                    "is_variable_bpm": bool(res.is_variable_bpm),
                }
            )

    n = len(per_song)
    med_signed = float(np.median(exact_signed)) if exact_signed else None
    centered_errs = [abs(x - med_signed) for x in exact_signed] if med_signed is not None else []
    report: dict[str, Any] = {
        "split": split,
        "seed": int(seed),
        "n_songs": n,
        "exact_bpm_acc": (exact_hits / float(n)) if n > 0 else 0.0,
        "octave_bpm_acc": (octave_hits / float(n)) if n > 0 else 0.0,
        "exact_bpm_median_phase_err_ms": float(np.median(exact_errs)) if exact_errs else None,
        "exact_bpm_p90_phase_err_ms": float(np.percentile(exact_errs, 90)) if exact_errs else None,
        "exact_bpm_centered_median_phase_err_ms": float(np.median(centered_errs)) if centered_errs else None,
        "exact_bpm_centered_p90_phase_err_ms": float(np.percentile(centered_errs, 90)) if centered_errs else None,
        "all_median_phase_err_ms": float(np.median(all_errs)) if all_errs else None,
        "all_p90_phase_err_ms": float(np.percentile(all_errs, 90)) if all_errs else None,
        "signed_median_offset_bias_ms": med_signed,
        "false_variable_bpm_rate": (false_var_hits / float(n)) if n > 0 else 0.0,
        "p95_latency_sec": float(np.percentile(latencies, 95)) if latencies else 0.0,
        "per_song": per_song,
    }

    out_report.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_report.with_suffix(out_report.suffix + ".tmp")
    tmp_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_out, out_report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark Liquid-Mania v4 ArrowVortexTimingEngine on val split.")
    parser.add_argument("--canonical-dir", type=Path, required=True)
    parser.add_argument("--lazer-dir", type=Path, default=None)
    parser.add_argument("--webdataset-dir", type=Path, default=None)
    parser.add_argument("--mode", choices=("local_ref", "webdataset"), default="local_ref")
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-report", type=Path, required=True)
    args = parser.parse_args(argv)

    rep = run_timing_benchmark(
        canonical_dir=args.canonical_dir,
        lazer_dir=args.lazer_dir,
        split=args.split,
        limit=args.limit,
        seed=args.seed,
        out_report=args.out_report,
        mode=args.mode,
        webdataset_dir=args.webdataset_dir,
    )
    summary = {k: v for k, v in rep.items() if k != "per_song"}
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
