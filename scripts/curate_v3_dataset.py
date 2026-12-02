"""Phase 1 v3 Dataset Curator: rescan F:\\osufile, fix BUG-A/B/C, clear 100% Vibro, report deficits.

Usage:
    .venv\\Scripts\\python.exe scripts/curate_v3_dataset.py \
        --lazer-dir F:\\osufile \
        --upload-dir E:\\liquid_mania_colab_upload \
        --mma-dir E:\\liquid_mania_4k_shards\\_deps\\osumania_map_analyser
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import random
import re
import tarfile
from typing import Any

from tqdm import tqdm

from liquid_mania.data.colab_packer import _write_tar_pack
from liquid_mania.data.lazer_cleaner import (
    _status_allowed,
    detect_tournament_trait,
    is_excluded_dan_or_practice,
    is_whitelisted_ln_pack,
    run_lazer_indexer,
    run_mma_batch,
)
from liquid_mania.data.rate_dedup import (
    assign_zero_leak_splits,
    audit_split_leakage,
    compute_rate_invariant_pattern_fps,
    deduplicate_rate_clones,
)
from liquid_mania.protocol.events import compute_dominant_bpm, detect_multi_bpm
from liquid_mania.protocol.osu_parser import parse_osu_file
from liquid_mania.protocol.pattern_taxonomy_v3 import (
    compute_hb_row_ratio,
    detect_vibro_4layer,
    detect_vibro_metadata,
    normalize_mode_v3,
    parse_dual_dan_label,
)
from liquid_mania.protocol.sunny_rebirth import analyze_beatmap_sunny

PACK_NAME_RE = re.compile(r"^pack_(\d+)\.tar$")
ALLOWED_STATUSES = ("ranked", "approved", "qualified", "loved", "graveyard", "unsubmitted")


def _resolve_osu_path(rec: dict[str, Any], files_dir: Path) -> Path:
    abs_p = rec.get("osu_abs_path")
    if abs_p:
        return Path(abs_p)
    return files_dir / rec["osu_rel_path"]


def _resolve_audio_path(rec: dict[str, Any], files_dir: Path) -> Path:
    abs_p = rec.get("audio_abs_path")
    if abs_p:
        return Path(abs_p)
    return files_dir / rec["audio_rel_path"]


def _scan_existing_pack_hashes(upload_dir: Path) -> tuple[set[str], dict[str, str], int]:
    """Identify osu_hashes & audio_hash splits already packed in pack_*.tar (zero re-Demucs!)."""
    packed_osu: set[str] = set()
    audio_split: dict[str, str] = {}
    max_idx = -1
    for p in sorted(upload_dir.glob("pack_*.tar")):
        m = PACK_NAME_RE.match(p.name)
        if not m:
            continue
        max_idx = max(max_idx, int(m.group(1)))
        try:
            with tarfile.open(p, "r") as tf:
                mf = tf.extractfile("pack_manifest.json")
                if mf is None:
                    continue
                data = json.loads(mf.read().decode("utf-8"))
                for song in data.get("songs", []):
                    ah = str(song.get("song_id", ""))
                    sp = str(song.get("split", "train"))
                    if ah and ah not in audio_split:
                        audio_split[ah] = sp
                    for ch in song.get("charts", []):
                        oh = str(ch.get("osu_hash", ""))
                        if oh:
                            packed_osu.add(oh)
        except Exception as exc:
            print(f"[WARN] Could not read {p.name}: {exc}")
    return packed_osu, audio_split, max_idx + 1


def _load_or_run_mma_v3(
    candidates: list[dict[str, Any]],
    files_dir: Path,
    mma_dir: Path,
    work_dir: Path,
    force_rerun: bool = False,
    workers: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Run upgraded analyze_batch.mjs (BUG-A fixed + Etterna 0.72.3 WASM) with disk caching."""
    cache_path = work_dir / "mma_v3_output.jsonl"
    cached: dict[str, dict[str, Any]] = {}
    if cache_path.exists() and not force_rerun:
        with cache_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                # Ensure cached record comes from v3 bridge (has etterna_8d key or is_vibro_etterna)
                if "is_vibro_etterna" not in rec and rec.get("ok"):
                    continue
                oh = str(rec.get("osu_hash", ""))
                if oh:
                    cached[oh] = rec

    missing = [e for e in candidates if str(e.get("osu_hash", "")) not in cached]
    if missing:
        print(f"[MMA v3 + Etterna 0.72.3] Running on {len(missing)} charts (cached={len(cached)})...")
        in_jsonl = work_dir / "mma_v3_input.jsonl"
        tmp_out = work_dir / "mma_v3_delta.jsonl"
        work_dir.mkdir(parents=True, exist_ok=True)
        with in_jsonl.open("w", encoding="utf-8") as f:
            for e in missing:
                f.write(
                    json.dumps(
                        {
                            "beatmap_id": str(e.get("beatmap_id", "")),
                            "osu_hash": str(e.get("osu_hash", "")),
                            "osu_path": str(_resolve_osu_path(e, files_dir)),
                            "title": str(e.get("title", "")),
                            "version": str(e.get("version", "")),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        import subprocess
        from liquid_mania.data.lazer_cleaner import DEFAULT_MMA_BRIDGE

        cmd = [
            "node",
            str(DEFAULT_MMA_BRIDGE),
            "--mma-dir",
            str(mma_dir),
            "--input-jsonl",
            str(in_jsonl),
            "--output-jsonl",
            str(tmp_out),
        ]
        if workers is not None and workers >= 1:
            cmd.extend(["--workers", str(workers)])
        subprocess.run(cmd, check=True)

        with tmp_out.open("r", encoding="utf-8") as f_in, cache_path.open("a", encoding="utf-8") as f_out:
            for line in f_in:
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                oh = str(rec.get("osu_hash", ""))
                if oh:
                    cached[oh] = rec
                f_out.write(s + "\n")
    else:
        print(f"[MMA v3 + Etterna 0.72.3] Loaded all {len(cached)} records from cache.")
    return cached


def curate_v3(
    lazer_dir: Path,
    upload_dir: Path,
    mma_dir: Path,
    *,
    supplement_manifest: Path | None = None,
    reindex: bool = False,
    force_mma: bool = False,
    pack_new: bool = False,
    pack_prefix: str = "pack_v3_supplement",
    max_pack_gb: float = 2.0,
    min_duration_sec: float = 30.0,
    max_duration_sec: float = 360.0,
    max_events: int = 7500,
    rc_dan_min: float = 1.5,
    rc_dan_max: float = 17.8,
    ln_dan_min: float = 1.0,
    ln_dan_max: float = 16.8,
    dedup_rate_clones: bool = True,
    mma_workers: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    files_dir = lazer_dir / "files"
    work_dir = upload_dir / "_tmp"
    work_dir.mkdir(parents=True, exist_ok=True)
    catalog_path = upload_dir / "catalog_4k.json"

    if reindex or not catalog_path.exists():
        print("[Catalog] Indexing F:\\osufile via LazerIndex...")
        catalog = run_lazer_indexer(lazer_dir, catalog_path, keycount=4)
    else:
        catalog = json.loads(catalog_path.read_text(encoding="utf-8"))

    raw_charts = catalog.get("charts", [])
    packed_osu, existing_audio_split, next_pack_idx = _scan_existing_pack_hashes(upload_dir)
    print(f"[Scan] Raw 4K catalog={len(raw_charts)}, existing packed osu_hashes={len(packed_osu)}")

    skip_reasons: Counter[str] = Counter()
    vibro_layer_counts: Counter[str] = Counter()
    vibro_samples: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []

    for e in raw_charts:
        if not e.get("files_exist", False):
            skip_reasons["missing_files"] += 1
            continue
        if int(e.get("keycount", 0)) != 4:
            skip_reasons["wrong_keycount"] += 1
            continue

        title = str(e.get("title", ""))
        version = str(e.get("version", ""))
        creator = str(e.get("creator", ""))
        dur_sec = float(e.get("length_ms", 0.0)) / 1000.0

        if dur_sec < min_duration_sec or dur_sec > max_duration_sec:
            skip_reasons["filtered_duration"] += 1
            continue

        status_str = str(e.get("status", "")).lower()
        if int(e.get("status_int", 0)) == -3 and status_str == "locally_modified":
            status_str = "unsubmitted"
        if not _status_allowed(status_str, ALLOWED_STATUSES):
            skip_reasons["filtered_status"] += 1
            continue

        if is_excluded_dan_or_practice(title, version, creator, duration_sec=dur_sec):
            skip_reasons["excluded_dan_or_marathon"] += 1
            continue

        sr = float(e.get("star_rating", 0.0))
        if sr < 1.8 or sr > 12.5:
            skip_reasons["filtered_star_rating"] += 1
            continue

        if not e.get("audio_hash") or not e.get("osu_hash"):
            skip_reasons["missing_hash"] += 1
            continue

        enriched = dict(e)
        enriched["_status_norm"] = status_str
        enriched["_is_ln_pack"] = is_whitelisted_ln_pack(title, version, creator, duration_sec=dur_sec)
        enriched["_is_tournament"] = detect_tournament_trait(title, version, creator)
        enriched["_in_existing_pack"] = str(e.get("osu_hash", "")) in packed_osu
        candidates.append(enriched)

    # Optionally append externally crawled HB/LN supplement charts before MMA + inspection
    seen_candidate_hashes = {str(e.get("osu_hash", "")) for e in candidates}
    supplement_added_candidates = 0
    if supplement_manifest is not None and supplement_manifest.exists():
        sup_data = json.loads(supplement_manifest.read_text(encoding="utf-8"))
        sup_charts = sup_data.get("charts", sup_data if isinstance(sup_data, list) else [])
        for s in sup_charts:
            oh = str(s.get("osu_hash", ""))
            if not oh or oh in seen_candidate_hashes:
                continue
            osu_p = s.get("osu_abs_path")
            aud_p = s.get("audio_abs_path")
            if not osu_p or not aud_p or not Path(osu_p).exists() or not Path(aud_p).exists():
                skip_reasons["supplement_missing_files"] += 1
                continue
            status_str = str(s.get("status", "graveyard")).lower()
            dur_sec = float(s.get("length_ms", 0.0)) / 1000.0
            enriched_s = dict(s)
            enriched_s["_status_norm"] = status_str
            enriched_s["_is_ln_pack"] = bool(s.get("is_ln_pack", False)) or is_whitelisted_ln_pack(
                str(s.get("title", "")), str(s.get("version", "")), str(s.get("creator", "")), duration_sec=dur_sec
            )
            enriched_s["_is_tournament"] = bool(s.get("is_tournament", False)) or detect_tournament_trait(
                str(s.get("title", "")), str(s.get("version", "")), str(s.get("creator", ""))
            )
            enriched_s["_in_existing_pack"] = oh in packed_osu
            enriched_s["_source"] = "external_supplement"
            candidates.append(enriched_s)
            seen_candidate_hashes.add(oh)
            supplement_added_candidates += 1
        print(f"[Supplement] Added {supplement_added_candidates} external candidate charts from {supplement_manifest}")

    print(f"[Pre-filter] {len(candidates)} candidate 4K charts ready for MMA v3 + Etterna + Sunny check.")
    mma_map = _load_or_run_mma_v3(
        candidates, files_dir, mma_dir, work_dir, force_rerun=force_mma, workers=mma_workers
    )

    def _inspect_chart(e: dict[str, Any]) -> tuple[str | None, dict[str, Any] | None]:
        osu_path = _resolve_osu_path(e, files_dir)
        try:
            bm = parse_osu_file(osu_path, require_mania=True)
        except Exception:
            return "osu_parse_error", None
        if bm.keycount != 4:
            return "osu_wrong_keycount", None
        if len(bm.notes) < 50:
            return "too_few_notes", None

        ev_times: set[int] = set()
        for n in bm.notes:
            ev_times.add(int(n.start_time_ms))
            if n.is_ln and n.end_time_ms > n.start_time_ms:
                ev_times.add(int(n.end_time_ms))
        if len(ev_times) > max_events:
            return "too_many_events", None

        oh = str(e.get("osu_hash", ""))
        mma = mma_map.get(oh)

        # 4-Layer Joint Vibro Clearing (100% exclusion)
        is_vibro, v_reasons = detect_vibro_4layer(
            title=str(e.get("title", "")),
            version=str(e.get("version", "")),
            creator=str(e.get("creator", "")),
            mma_metrics=mma,
            notes=bm.notes,
            keycount=4,
        )
        if is_vibro:
            return f"vibro::{','.join(v_reasons)}", {
                "title": str(e.get("title", "")),
                "version": str(e.get("version", "")),
                "status": e["_status_norm"],
                "star_rating": float(e.get("star_rating", 0.0)),
                "reasons": v_reasons,
                "etterna_js_ratio": mma.get("etterna_js_ratio") if mma else None,
                "in_existing_pack": e["_in_existing_pack"],
            }

        # Dual-Dan parsing (BUG-A fixed)
        total_notes = len(bm.notes)
        ln_ratio = sum(1 for n in bm.notes if n.is_ln) / float(max(1, total_notes))
        hb_ratio = compute_hb_row_ratio(bm.notes)
        mode_v3 = normalize_mode_v3(ln_ratio, mma.get("mode_tag_v3") if mma else None)

        rc_dan = mma.get("rc_dan_numeric") if (mma and mma.get("ok")) else None
        ln_dan = mma.get("ln_dan_numeric") if (mma and mma.get("ok")) else None
        if rc_dan is None and ln_dan is None and mma and mma.get("ok"):
            rc_dan, ln_dan = parse_dual_dan_label(mma.get("dan_label"), mma.get("dan_numeric"), ln_ratio)

        # Use exact cached Sunny SR from MMA v3 bridge when present (~5x faster), else compute in Python
        cached_sunny = mma.get("sunny_star") if (mma and mma.get("ok")) else None
        if cached_sunny is not None and float(cached_sunny) > 0.0:
            sunny_sr = float(cached_sunny)
        else:
            sunny_sr = float(analyze_beatmap_sunny(bm, with_interlude=False).star_rating)

        # Difficulty range filters per user spec:
        # - RC: 2-4 Dan to Theta- ([1.5, 17.8])
        # - HB & LN: LN 1..18 ([1.0, 18.4])
        if mode_v3 == "RC":
            if rc_dan is not None:
                if rc_dan < rc_dan_min or rc_dan > rc_dan_max:
                    return "rc_dan_out_of_range", None
            elif sunny_sr < 2.2 or sunny_sr > 9.5:
                return "rc_sr_out_of_range", None
        elif mode_v3 == "HB":
            if ln_dan is not None:
                if ln_dan < ln_dan_min or ln_dan > ln_dan_max:
                    return "hb_ln_dan_out_of_range", None
            elif rc_dan is not None and (rc_dan < rc_dan_min or rc_dan > rc_dan_max + 0.6):
                return "hb_rc_dan_out_of_range", None
        else:  # LN
            if ln_dan is not None:
                if ln_dan < ln_dan_min or ln_dan > ln_dan_max:
                    return "ln_dan_out_of_range", None
            elif sunny_sr < 2.0 or sunny_sr > 11.5:
                return "ln_sr_out_of_range", None

        is_core = (
            e["_status_norm"] in {"ranked", "approved", "qualified", "loved"}
            or bool(e["_is_tournament"])
            or bool(e["_is_ln_pack"])
        )
        # Heuristic intrinsic chart quality score in [0, 1]
        # (penalizes micro-LN <40ms and hand imbalance)
        l_hits = sum(1 for n in bm.notes if n.lane < 2)
        r_hits = total_notes - l_hits
        hand_imb = abs(l_hits - r_hits) / float(max(1, total_notes))
        micro_ln = sum(1 for n in bm.notes if n.is_ln and n.duration_ms < 40) / float(max(1, sum(1 for n in bm.notes if n.is_ln)))
        q_score = (0.85 if is_core else 0.60) - min(0.25, hand_imb * 2.5) - min(0.20, micro_ln * 1.5)
        q_score = float(max(0.15, min(1.0, q_score)))

        dur_ms = float(e.get("length_ms", 0.0))
        dom_bpm = compute_dominant_bpm(bm.timing_points, duration_ms=dur_ms)
        multi_bpm = detect_multi_bpm(bm.timing_points, duration_ms=dur_ms)
        pat_fps = compute_rate_invariant_pattern_fps(bm.notes, keycount=4)

        record = {
            "beatmap_id": str(e.get("beatmap_id", "")),
            "beatmapset_id": str(e.get("beatmapset_id", "")),
            "osu_hash": oh,
            "audio_hash": str(e.get("audio_hash", "")),
            "osu_rel_path": str(e.get("osu_rel_path", "")),
            "audio_rel_path": str(e.get("audio_rel_path", "")),
            "osu_abs_path": str(e["osu_abs_path"]) if e.get("osu_abs_path") else None,
            "audio_abs_path": str(e["audio_abs_path"]) if e.get("audio_abs_path") else None,
            "source": str(e.get("_source", "lazer")),
            "artist": str(e.get("artist", "")),
            "title": str(e.get("title", "")),
            "version": str(e.get("version", "")),
            "creator": str(e.get("creator", "")),
            "pattern_fp": pat_fps["pattern_fp"],
            "pattern_mid80_fp": pat_fps["pattern_mid80_fp"],
            "pattern_anchors": pat_fps["pattern_anchors"],
            "status": e["_status_norm"],
            "tier": "core" if is_core else "extended",
            "is_core": is_core,
            "is_tournament": bool(e["_is_tournament"]),
            "is_ln_pack": bool(e["_is_ln_pack"]),
            "in_existing_pack": bool(e["_in_existing_pack"]),
            "star_rating": round(float(e.get("star_rating", 0.0)), 4),
            "sunny_sr": round(float(sunny_sr), 4),
            "length_ms": int(round(dur_ms)),
            "num_notes": total_notes,
            "num_events": len(ev_times),
            "mode_tag": mode_v3,
            "ln_ratio": round(ln_ratio, 6),
            "hb_row_ratio": round(hb_ratio, 6),
            "rc_dan": rc_dan,
            "ln_dan": ln_dan,
            "dan_label": str(mma.get("dan_label", "")) if mma else "",
            "dominant_bpm": round(dom_bpm, 2),
            "is_multi_bpm": bool(multi_bpm),
            "hand_imbalance": round(hand_imb, 5),
            "micro_ln_ratio": round(micro_ln, 5),
            "quality_score": round(q_score, 4),
            "etterna_js_ratio": mma.get("etterna_js_ratio") if mma else None,
            "etterna_8d": mma.get("etterna_8d") if mma else None,
            "sv_amount": mma.get("sv_amount", 0.0) if mma else 0.0,
        }
        return None, record

    curated: list[dict[str, Any]] = []
    n_workers = min(16, max(1, os.cpu_count() or 4))
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        for err, rec in tqdm(pool.map(_inspect_chart, candidates), total=len(candidates), desc="Curating v3 4K"):
            if err is not None:
                if err.startswith("vibro::"):
                    skip_reasons["filtered_vibro_total"] += 1
                    reasons = err.split("::", 1)[1].split(",")
                    for r in reasons:
                        vibro_layer_counts[r] += 1
                    if rec is not None and len(vibro_samples) < 50:
                        vibro_samples.append(rec)
                else:
                    skip_reasons[err] += 1
            elif rec is not None:
                curated.append(rec)

    # Deduplicate multi-rate exact clone clusters (keeps solo rate charts; keeps canonical ~1.0x per cluster)
    rate_dedup_stats: dict[str, Any] = {"dropped_rate_clones": 0, "multi_rate_clusters": 0}
    if dedup_rate_clones:
        curated, dropped_clones, rate_dedup_stats = deduplicate_rate_clones(curated)
        skip_reasons["filtered_rate_clone_duplicate"] += len(dropped_clones)
        print(
            f"[Rate Dedup] Kept {len(curated)} unique charts, removed {len(dropped_clones)} redundant rate clones "
            f"across {rate_dedup_stats['multi_rate_clusters']} clusters "
            f"(solo rate charts kept: {rate_dedup_stats['solo_rate_charts_kept']})."
        )

    # Assign train/val split at song-group level (0.0% audio/song/rate-clone leakage!)
    split_stats = assign_zero_leak_splits(curated, existing_audio_split, val_ratio=0.05, seed=seed)
    leak_audit = audit_split_leakage(curated)
    print(f"[Zero-Leak Split] {split_stats} | leakage_audit={leak_audit}")

    # Summaries
    mode_counts = Counter(r["mode_tag"] for r in curated)
    new_unlocked = [r for r in curated if not r["in_existing_pack"]]
    new_mode_counts = Counter(r["mode_tag"] for r in new_unlocked)
    ext_curated = [r for r in curated if r.get("source") == "external_supplement"]
    hb_ln_10_145 = [r for r in curated if r["mode_tag"] == "HB" and r["ln_dan"] is not None and 10.0 <= r["ln_dan"] <= 14.5]
    hb_ln_145_165 = [r for r in curated if r["mode_tag"] == "HB" and r["ln_dan"] is not None and 14.5 < r["ln_dan"] <= 16.8]
    ln_10_145 = [r for r in curated if r["mode_tag"] == "LN" and r["ln_dan"] is not None and 10.0 <= r["ln_dan"] <= 14.5]
    ln_145_165 = [r for r in curated if r["mode_tag"] == "LN" and r["ln_dan"] is not None and 14.5 < r["ln_dan"] <= 16.8]

    summary = {
        "total_curated": len(curated),
        "already_in_existing_packs": len(curated) - len(new_unlocked),
        "newly_unlocked_from_osufile": len(new_unlocked) - len(ext_curated),
        "external_supplement_curated": len(ext_curated),
        "mode_counts": dict(mode_counts),
        "newly_unlocked_mode_counts": dict(new_mode_counts),
        "hb_ln_10_145_count": len(hb_ln_10_145),
        "hb_ln_145_165_count": len(hb_ln_145_165),
        "ln_10_145_count": len(ln_10_145),
        "ln_145_165_count": len(ln_145_165),
        "core_count": sum(1 for r in curated if r["is_core"]),
        "multi_bpm_count": sum(1 for r in curated if r["is_multi_bpm"]),
        "rate_dedup_stats": {k: v for k, v in rate_dedup_stats.items() if k != "sample_clusters"},
        "rate_dedup_samples": rate_dedup_stats.get("sample_clusters", []),
        "split_stats": split_stats,
        "split_leakage_audit": leak_audit,
        "skip_reasons": dict(skip_reasons),
        "vibro_layer_counts": dict(vibro_layer_counts),
        "vibro_audit_samples": vibro_samples,
    }

    manifest_path = upload_dir / "v3_curation_manifest.json"
    manifest_path.write_text(
        json.dumps({"summary": summary, "charts": curated}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n[Curate v3] Saved manifest -> {manifest_path}")
    print(
        json.dumps(
            {k: v for k, v in summary.items() if k not in ("vibro_audit_samples", "rate_dedup_samples")},
            indent=2,
            ensure_ascii=False,
        )
    )

    # Optional: pack newly unlocked + external supplement songs into incremental pack_v3_supplement_XXX.tar
    if pack_new and new_unlocked:
        by_audio: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in new_unlocked:
            by_audio[r["audio_hash"]].append(r)

        max_bytes = int(max_pack_gb * (1024 ** 3))
        chunk: list[dict[str, Any]] = []
        chunk_bytes = 0
        pack_idx = 0 if pack_prefix != "pack" else next_pack_idx
        written_packs: list[str] = []

        for ah, rows in sorted(by_audio.items()):
            audio_src = _resolve_audio_path(rows[0], files_dir)
            if not audio_src.exists():
                continue
            s_bytes = audio_src.stat().st_size
            charts_meta = []
            for r in rows:
                osu_src = _resolve_osu_path(r, files_dir)
                if not osu_src.exists():
                    continue
                s_bytes += osu_src.stat().st_size
                charts_meta.append(
                    {
                        "beatmap_id": r["beatmap_id"],
                        "osu_hash": r["osu_hash"],
                        "osu_rel_path": r["osu_rel_path"],
                        "osu_abs_path": str(osu_src) if r.get("osu_abs_path") else None,
                        "osu_arcname": f"osu/{r['osu_hash']}.osu",
                        "star_rating": r["star_rating"],
                        "status": r["status"],
                        "tier": r["tier"],
                        "is_tournament": r["is_tournament"],
                        "is_beajek_ln": r["is_ln_pack"],
                        "mma_metrics": mma_map.get(r["osu_hash"]),
                    }
                )
            if not charts_meta:
                continue
            song_rec = {
                "song_id": ah,
                "beatmapset_id": rows[0]["beatmapset_id"],
                "split": rows[0]["split"],
                "audio_rel_path": rows[0]["audio_rel_path"],
                "audio_abs_path": str(audio_src) if rows[0].get("audio_abs_path") else None,
                "audio_arcname": f"audio/{ah}",
                "charts": charts_meta,
            }
            if chunk and (chunk_bytes + s_bytes) > max_bytes:
                p_path = upload_dir / f"{pack_prefix}_{pack_idx:03d}.tar"
                _write_tar_pack(chunk, p_path, files_dir)
                written_packs.append(p_path.name)
                pack_idx += 1
                chunk = []
                chunk_bytes = 0
            chunk.append(song_rec)
            chunk_bytes += s_bytes

        if chunk:
            p_path = upload_dir / f"{pack_prefix}_{pack_idx:03d}.tar"
            _write_tar_pack(chunk, p_path, files_dir)
            written_packs.append(p_path.name)
        print(f"[Pack New] Wrote {len(written_packs)} incremental packs: {written_packs}")

    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Curate Liquid-Mania v3 4K dataset from osu!lazer (+ optional supplement).")
    ap.add_argument("--lazer-dir", type=Path, default=Path(r"F:\osufile"))
    ap.add_argument("--upload-dir", type=Path, default=Path(r"E:\liquid_mania_colab_upload"))
    ap.add_argument("--mma-dir", type=Path, default=Path(r"E:\liquid_mania_4k_shards\_deps\osumania_map_analyser"))
    ap.add_argument("--supplement-manifest", type=Path, default=None)
    ap.add_argument("--reindex", action="store_true")
    ap.add_argument("--force-mma", action="store_true")
    ap.add_argument("--pack-new", action="store_true")
    ap.add_argument("--pack-prefix", type=str, default="pack_v3_supplement")
    ap.add_argument("--max-events", type=int, default=7500)
    ap.add_argument("--ln-dan-max", type=float, default=16.8)
    ap.add_argument("--no-rate-dedup", action="store_true")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    curate_v3(
        lazer_dir=args.lazer_dir,
        upload_dir=args.upload_dir,
        mma_dir=args.mma_dir,
        supplement_manifest=args.supplement_manifest,
        reindex=args.reindex,
        force_mma=args.force_mma,
        pack_new=args.pack_new,
        pack_prefix=args.pack_prefix,
        max_events=args.max_events,
        ln_dan_max=args.ln_dan_max,
        dedup_rate_clones=not args.no_rate_dedup,
        mma_workers=args.workers,
    )


if __name__ == "__main__":
    main()
