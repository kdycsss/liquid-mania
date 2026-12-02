"""Local packager: filter osu!lazer 4K maps, precompute MMA labels, and bundle raw audio+.osu tars for Colab."""

from __future__ import annotations

import io
import json
import os
import random
import tarfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from tqdm import tqdm

from ..protocol.osu_parser import parse_osu_file
from .lazer_cleaner import (
    _status_allowed,
    detect_tournament_trait,
    is_beajek_ln_pack,
    is_excluded_dan_or_practice,
    run_lazer_indexer,
    run_mma_batch,
)


@dataclass
class PackConfig:
    lazer_dir: Path = Path(r"F:\osufile")
    out_dir: Path = Path(r"E:\liquid_mania_colab_upload")
    keycount: int = 4
    max_pack_gb: float = 2.0
    allowed_statuses: tuple[str, ...] = (
        "ranked",
        "approved",
        "qualified",
        "loved",
        "graveyard",
        "unsubmitted",
    )
    min_star_rating: float = 2.5
    max_star_rating: float = 9.5
    max_star_rating_high_ln: float = 11.0
    high_ln_threshold: float = 0.5
    min_duration_sec: float = 30.0
    max_duration_sec: float = 360.0
    min_notes: int = 50
    val_ratio: float = 0.05
    seed: int = 42
    limit_songs: int | None = None
    use_mma: bool = True
    mma_dir: Path = Path(r"E:\liquid_mania_4k_shards\_deps\osumania_map_analyser")


def _write_tar_pack(
    songs_chunk: list[dict[str, Any]],
    pack_path: Path,
    files_dir: Path,
) -> int:
    """Write one uncompressed .tar pack atomically (via .part rename) for safe streaming upload."""
    manifest_bytes = json.dumps({"songs": songs_chunk}, ensure_ascii=False).encode("utf-8")
    added_osu: set[str] = set()
    tmp_path = pack_path.with_name(f"{pack_path.name}.part")

    with tarfile.open(tmp_path, "w") as tar:
        info = tarfile.TarInfo(name="pack_manifest.json")
        info.size = len(manifest_bytes)
        tar.addfile(info, io.BytesIO(manifest_bytes))

        for song in songs_chunk:
            audio_abs = song.get("audio_abs_path")
            audio_src = Path(audio_abs) if audio_abs else (files_dir / song["audio_rel_path"])
            tar.add(audio_src, arcname=song["audio_arcname"])
            for chart in song["charts"]:
                arc = chart["osu_arcname"]
                if arc not in added_osu:
                    osu_abs = chart.get("osu_abs_path")
                    osu_src = Path(osu_abs) if osu_abs else (files_dir / chart["osu_rel_path"])
                    tar.add(osu_src, arcname=arc)
                    added_osu.add(arc)

    os.replace(tmp_path, pack_path)
    return pack_path.stat().st_size


def pack_lazer_for_colab(
    cfg: PackConfig,
    catalog_data: dict[str, Any] | None = None,
    mma_metrics_map: dict[str, dict[str, Any]] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Filter F:\\osufile locally, precompute MMA tags, and pack core-first .tar bundles for Drive upload."""
    cfg.lazer_dir = Path(cfg.lazer_dir)
    cfg.out_dir = Path(cfg.out_dir)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    files_dir = cfg.lazer_dir / "files"

    if catalog_data is None:
        catalog_path = cfg.out_dir / f"catalog_{cfg.keycount}k.json"
        catalog_data = run_lazer_indexer(cfg.lazer_dir, catalog_path, keycount=cfg.keycount)

    raw_charts = catalog_data.get("charts", [])
    skip_reasons: dict[str, int] = defaultdict(int)
    grouped_songs: dict[str, list[dict[str, Any]]] = defaultdict(list)

    candidates: list[dict[str, Any]] = []
    for entry in raw_charts:
        if not entry.get("files_exist", False):
            skip_reasons["missing_files"] += 1
            continue
        if int(entry.get("keycount", 0)) != cfg.keycount:
            skip_reasons["wrong_keycount"] += 1
            continue

        title = str(entry.get("title", ""))
        version = str(entry.get("version", ""))
        creator = str(entry.get("creator", ""))
        if is_excluded_dan_or_practice(title, version, creator):
            skip_reasons["excluded_dan_or_practice"] += 1
            continue

        status_str = str(entry.get("status", ""))
        if int(entry.get("status_int", 0)) == -3 and status_str == "locally_modified":
            status_str = "unsubmitted"
        if not _status_allowed(status_str, cfg.allowed_statuses):
            skip_reasons["filtered_status"] += 1
            continue

        sr = float(entry.get("star_rating", 0.0))
        if sr < cfg.min_star_rating or sr >= cfg.max_star_rating_high_ln:
            skip_reasons["filtered_star_rating"] += 1
            continue

        dur_sec = float(entry.get("length_ms", 0.0)) / 1000.0
        if dur_sec < cfg.min_duration_sec or dur_sec > cfg.max_duration_sec:
            skip_reasons["filtered_duration"] += 1
            continue

        audio_hash = str(entry.get("audio_hash", ""))
        if not audio_hash:
            skip_reasons["empty_audio_hash"] += 1
            continue

        enriched = dict(entry)
        enriched["_status_norm"] = status_str
        enriched["_is_beajek_ln"] = is_beajek_ln_pack(title, version, creator)
        enriched["_is_tournament"] = detect_tournament_trait(title, version, creator)
        candidates.append(enriched)

    def _validate_candidate(entry: dict[str, Any]) -> tuple[str | None, dict[str, Any] | None]:
        osu_path = files_dir / entry["osu_rel_path"]
        try:
            bmap = parse_osu_file(osu_path, require_mania=True)
        except Exception:
            return "osu_parse_error", None
        if bmap.keycount != cfg.keycount:
            return "osu_wrong_keycount", None
        if len(bmap.notes) < cfg.min_notes:
            return "too_few_notes", None

        sr_val = float(entry.get("star_rating", 0.0))
        actual_ln_ratio = sum(1 for n in bmap.notes if n.is_ln) / float(max(1, len(bmap.notes)))
        if sr_val > cfg.max_star_rating and actual_ln_ratio <= cfg.high_ln_threshold:
            return "filtered_high_sr_non_ln", None
        return None, entry

    if candidates:
        n_val_workers = min(16, max(1, os.cpu_count() or 4))
        with ThreadPoolExecutor(max_workers=n_val_workers) as pool:
            val_results = list(pool.map(_validate_candidate, candidates))
        for err_key, ok_entry in val_results:
            if err_key is not None or ok_entry is None:
                skip_reasons[err_key or "osu_parse_error"] += 1
            else:
                grouped_songs[str(ok_entry["audio_hash"])].append(ok_entry)

    song_hashes = sorted(grouped_songs.keys())
    if cfg.limit_songs is not None and cfg.limit_songs > 0:
        song_hashes = song_hashes[: cfg.limit_songs]

    rng = random.Random(cfg.seed)
    shuffled = list(song_hashes)
    rng.shuffle(shuffled)
    n_val = int(round(len(shuffled) * cfg.val_ratio)) if len(shuffled) > 1 and cfg.val_ratio > 0 else 0
    val_set = set(shuffled[:n_val])

    # Build song records and sort core songs FIRST
    song_records: list[dict[str, Any]] = []
    filtered_entries: list[dict[str, Any]] = []
    for ah in song_hashes:
        entries = grouped_songs[ah]
        audio_rel = entries[0]["audio_rel_path"]
        audio_src = files_dir / audio_rel
        song_bytes = audio_src.stat().st_size if audio_src.exists() else 0

        song_is_core = False
        charts_meta: list[dict[str, Any]] = []
        for e in entries:
            filtered_entries.append(e)
            osu_src = files_dir / e["osu_rel_path"]
            song_bytes += osu_src.stat().st_size if osu_src.exists() else 0
            st = e["_status_norm"]
            traits = {
                "tournament": bool(e["_is_tournament"]),
                "ln_practice": bool(e["_is_beajek_ln"]),
                "vibro_or_sv": False,
            }
            is_core = (
                st in {"ranked", "approved", "qualified", "loved"}
                or traits["tournament"]
                or traits["ln_practice"]
            )
            if is_core:
                song_is_core = True
            charts_meta.append(
                {
                    "beatmap_id": str(e.get("beatmap_id", "")),
                    "status": st,
                    "tier": "core" if is_core else "extended",
                    "star_rating": float(e.get("star_rating", 0.0)),
                    "traits": traits,
                    "osu_hash": str(e.get("osu_hash", "")),
                    "osu_rel_path": e["osu_rel_path"],
                    "osu_arcname": f"osu/{e.get('osu_hash', e.get('beatmap_id'))}.osu",
                }
            )

        song_records.append(
            {
                "song_id": ah,
                "beatmapset_id": str(entries[0].get("beatmapset_id", "")),
                "split": "val" if ah in val_set else "train",
                "tier": "core" if song_is_core else "extended",
                "audio_rel_path": audio_rel,
                "audio_arcname": f"audio/{ah}",
                "est_bytes": song_bytes,
                "charts": charts_meta,
            }
        )

    # Sort core songs first, then extended, deterministic by song_id
    song_records.sort(key=lambda s: (0 if s["tier"] == "core" else 1, s["song_id"]))

    max_pack_bytes = max(1, int(cfg.max_pack_gb * (1024 ** 3)))
    total_bytes = sum(s["est_bytes"] for s in song_records)
    core_songs = sum(1 for s in song_records if s["tier"] == "core")

    if dry_run:
        est_packs = max(1, (total_bytes + max_pack_bytes - 1) // max_pack_bytes) if song_records else 0
        summary = {
            "dry_run": True,
            "filtered_songs": len(song_records),
            "core_songs": core_songs,
            "extended_songs": len(song_records) - core_songs,
            "filtered_charts": len(filtered_entries),
            "total_pack_gb": round(total_bytes / (1024 ** 3), 3),
            "est_num_packs": est_packs,
            "skip_reasons": dict(skip_reasons),
        }
        (cfg.out_dir / "pack_dry_run.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    if mma_metrics_map is None and cfg.use_mma:
        mma_metrics_map = run_mma_batch(
            entries=filtered_entries,
            files_dir=files_dir,
            mma_dir=Path(cfg.mma_dir),
            work_dir=cfg.out_dir / "_tmp",
        )
    mma_metrics_map = mma_metrics_map or {}

    for s in song_records:
        for ch in s["charts"]:
            osu_h = ch.get("osu_hash", "")
            bid = ch["beatmap_id"]
            mma = (mma_metrics_map.get(osu_h) if osu_h else None) or mma_metrics_map.get(bid)
            if mma is not None:
                ch["mma_metrics"] = mma

    chunks: list[tuple[int, list[dict[str, Any]]]] = []
    cur_chunk: list[dict[str, Any]] = []
    cur_bytes = 0
    pack_idx = 0

    for song in song_records:
        s_bytes = song["est_bytes"]
        if cur_chunk and (cur_bytes + s_bytes) > max_pack_bytes:
            chunks.append((pack_idx, cur_chunk))
            pack_idx += 1
            cur_chunk = []
            cur_bytes = 0
        cur_chunk.append(song)
        cur_bytes += s_bytes

    if cur_chunk:
        chunks.append((pack_idx, cur_chunk))

    def _pack_chunk(item: tuple[int, list[dict[str, Any]]]) -> dict[str, Any]:
        idx, chunk = item
        pack_name = f"pack_{idx:03d}.tar"
        written_bytes = _write_tar_pack(chunk, cfg.out_dir / pack_name, files_dir)
        return {
            "pack": pack_name,
            "songs": len(chunk),
            "charts": sum(len(x["charts"]) for x in chunk),
            "core_songs": sum(1 for x in chunk if x["tier"] == "core"),
            "size_mb": round(written_bytes / (1024 ** 2), 2),
        }

    packs_meta: list[dict[str, Any]] = []
    if chunks:
        with ThreadPoolExecutor(max_workers=4) as pool:
            for meta in tqdm(pool.map(_pack_chunk, chunks), total=len(chunks), desc="Packing .tar bundles"):
                packs_meta.append(meta)

    summary = {
        "dry_run": False,
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(cfg).items()},
        "packed_songs": len(song_records),
        "core_songs": core_songs,
        "extended_songs": len(song_records) - core_songs,
        "packed_charts": sum(len(s["charts"]) for s in song_records),
        "num_packs": len(packs_meta),
        "total_size_gb": round(sum(p["size_mb"] for p in packs_meta) / 1024.0, 3),
        "packs": packs_meta,
        "skip_reasons": dict(skip_reasons),
    }
    (cfg.out_dir / "upload_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
