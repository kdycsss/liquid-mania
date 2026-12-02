"""Build compact dynamic v3_sidecar.pt (~80-120MB) from v3_curation_manifest.json (zero re-Demucs!).

Usage:
    .venv\\Scripts\\python.exe scripts/build_v3_sidecar.py \
        --lazer-dir F:\\osufile \
        --upload-dir E:\\liquid_mania_colab_upload
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

from liquid_mania.protocol.events import _compute_sv_curve, _infer_sv_mode
from liquid_mania.protocol.osu_parser import parse_osu_file
from liquid_mania.protocol.pattern_taxonomy_v3 import annotate_chart_2s_v3
from liquid_mania.protocol.sunny_rebirth import analyze_beatmap_sunny


def _build_one_entry(
    rec: dict[str, Any],
    files_dir: Path,
    mma_map: dict[str, dict[str, Any]],
) -> tuple[str, str, dict[str, Any]] | None:
    osu_abs = rec.get("osu_abs_path")
    osu_path = Path(osu_abs) if osu_abs else (files_dir / rec["osu_rel_path"])
    try:
        bm = parse_osu_file(osu_path, require_mania=True)
    except Exception:
        return None
    if bm.keycount != 4 or len(bm.notes) < 50:
        return None

    oh = str(rec["osu_hash"])
    bid = str(rec.get("beatmap_id", ""))
    mma = mma_map.get(oh)

    sunny = analyze_beatmap_sunny(bm, with_interlude=True)
    dur_ms = float(max(rec.get("length_ms", 0), sunny.duration_ms, 2000.0))
    ann = annotate_chart_2s_v3(bm, sunny=sunny, mma_metrics=mma, window_sec=2.0, duration_ms=dur_ms)

    # Effective visual scroll velocity (BUG-B fixed)
    num_frames_est = max(1, int(round(dur_ms / 10.0)))
    sv_curve = _compute_sv_curve(bm.timing_points, num_frames=num_frames_est, fps=100.0)
    sv_mode_eff = _infer_sv_mode(bm.timing_points, sv_curve, sv_amount=None)
    sv_has_true_effect = bool(sv_mode_eff != "none")

    # Compact redlines list: (time_ms, beat_length, meter) for 12ch metrical phase on existing shards
    redlines = [
        (round(float(tp.time_ms), 2), round(float(tp.beat_length), 4), int(tp.meter))
        for tp in bm.timing_points
        if tp.uninherited and tp.beat_length > 0
    ]

    inter = sunny.interlude
    entry = {
        "osu_hash": oh,
        "beatmap_id": bid,
        "audio_hash": str(rec.get("audio_hash", "")),
        "split": str(rec.get("split", "train")),
        "mode_tag": ann.mode_tag,
        "ln_ratio": float(ann.ln_ratio),
        "hb_row_ratio": float(ann.hb_row_ratio),
        "osu_sr": float(rec.get("star_rating", 0.0)),
        "sunny_sr": float(ann.sunny_sr),
        "rc_dan": rec.get("rc_dan"),
        "ln_dan": rec.get("ln_dan"),
        "is_core": bool(rec.get("is_core", False)),
        "is_tournament": bool(rec.get("is_tournament", False)),
        "is_ln_pack": bool(rec.get("is_ln_pack", False)),
        "is_multi_bpm": bool(rec.get("is_multi_bpm", False)),
        "dominant_bpm": float(rec.get("dominant_bpm", 120.0)),
        "sv_mode_eff": sv_mode_eff,
        "sv_has_true_effect": sv_has_true_effect,
        "quality_score": float(rec.get("quality_score", 0.6)),
        "hand_imbalance": float(rec.get("hand_imbalance", 0.0)),
        "micro_ln_ratio": float(rec.get("micro_ln_ratio", 0.0)),
        "mean_variety": float(inter.mean_variety) if inter is not None else 0.0,
        "peak_burst": float(inter.peak_burst) if inter is not None else 0.0,
        "peak_stamina": float(inter.peak_stamina) if inter is not None else 0.0,
        "etterna_8d": rec.get("etterna_8d"),
        # Compact fp16 dynamic 2-second tensors (zero Demucs re-extraction needed!)
        "skill_10d": torch.from_numpy(ann.skill_10d).to(torch.float16),
        "sub_20d": torch.from_numpy(ann.sub_20d).to(torch.float16),
        "sunny_global_7d": torch.from_numpy(ann.sunny_global_7d).to(torch.float16),
        "mode_2s": torch.from_numpy(ann.mode_2s).to(torch.float16),
        "ln_ratio_2s": torch.from_numpy(ann.ln_ratio_2s).to(torch.float16),
        "hb_row_ratio_2s": torch.from_numpy(ann.hb_row_ratio_2s).to(torch.float16),
        "skill_10d_2s": torch.from_numpy(ann.skill_10d_2s).to(torch.float16),
        "sub_20d_2s": torch.from_numpy(ann.sub_20d_2s).to(torch.float16),
        "sunny_2s": torch.from_numpy(ann.sunny_2s).to(torch.float16),
        "nps_2s": torch.from_numpy(ann.nps_2s).to(torch.float16),
        "chord_density_2s": torch.from_numpy(ann.chord_density_2s).to(torch.float16),
        "local_diff_delta_2s": torch.from_numpy(ann.local_diff_delta_2s).to(torch.float16),
        "redlines": redlines,
        "window_sec": 2.0,
    }
    return oh, bid, entry


def build_sidecar(
    lazer_dir: Path,
    upload_dir: Path,
    out_path: Path | None = None,
    workers: int | None = None,
) -> Path:
    manifest_path = upload_dir / "v3_curation_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Run curate_v3_dataset.py first; missing {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    charts: list[dict[str, Any]] = manifest["charts"]

    mma_map: dict[str, dict[str, Any]] = {}
    mma_cache = upload_dir / "_tmp" / "mma_v3_output.jsonl"
    if mma_cache.exists():
        with mma_cache.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                oh = str(rec.get("osu_hash", ""))
                if oh:
                    mma_map[oh] = rec

    files_dir = lazer_dir / "files"
    n_workers = workers or min(16, max(1, os.cpu_count() or 4))

    by_hash: dict[str, dict[str, Any]] = {}
    bid_to_hash: dict[str, str] = {}

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        it = pool.map(lambda r: _build_one_entry(r, files_dir, mma_map), charts)
        for res in tqdm(it, total=len(charts), desc="Building v3_sidecar.pt"):
            if res is None:
                continue
            oh, bid, entry = res
            by_hash[oh] = entry
            if bid and bid != "0":
                bid_to_hash[bid] = oh

    payload = {
        "version": "v3.0",
        "num_charts": len(by_hash),
        "by_osu_hash": by_hash,
        "bid_to_osu_hash": bid_to_hash,
    }
    target = out_path or (upload_dir / "v3_sidecar.pt")
    tmp = target.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, target)
    size_mb = target.stat().st_size / (1024.0 ** 2)
    print(f"[Sidecar v3] Saved {len(by_hash)} charts -> {target} ({size_mb:.1f} MB)")
    return target


def main() -> None:
    ap = argparse.ArgumentParser(description="Build dynamic v3_sidecar.pt without re-running Demucs.")
    ap.add_argument("--lazer-dir", type=Path, default=Path(r"F:\osufile"))
    ap.add_argument("--upload-dir", type=Path, default=Path(r"E:\liquid_mania_colab_upload"))
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    build_sidecar(args.lazer_dir, args.upload_dir, out_path=args.out, workers=args.workers)


if __name__ == "__main__":
    main()
