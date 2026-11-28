"""Curate, pack, and summarize balanced high-difficulty non-Jack & LN/HB supplemental .tar packs."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import re
import shutil
import tarfile
from typing import Any

from tqdm import tqdm

from liquid_mania.data.colab_packer import _write_tar_pack
from liquid_mania.data.lazer_cleaner import (
    detect_tournament_trait,
    is_beajek_ln_pack,
    run_mma_batch,
)
from liquid_mania.protocol.osu_parser import parse_osu_file

PACK_NAME_RE = re.compile(r"^pack_(\d+)\.tar$")
MARATHON_RE = re.compile(r"\bmarathon\b|medley|course|full\s*dan|4\s*songs", re.I)
RATE_TAG_RE = re.compile(
    r"(?:[\(\[\s\-_]*\b(?:(?:0\.\d{1,2}|1\.\d{1,2}|2\.0{1,2})x|x(?:0\.\d{1,2}|1\.\d{1,2}|2\.0{1,2}))\b[\)\]\s]*)"
    r"|(?:^\[\d{2,3}\]\s*)",
    re.I,
)


def _sr_bucket(sr: float) -> str:
    if sr >= 10.0:
        return "10+*"
    lo = int(sr)
    return f"{lo}-{lo + 1}*"


def _dan_bucket(dan_num: float | None) -> str | None:
    if dan_num is None:
        return None
    d = float(dan_num)
    if d < 10.0:
        return None
    if d < 12.0:
        return "10th-Alpha(10-12)"
    if d < 14.0:
        return "Beta-Gamma(12-14)"
    if d < 16.0:
        return "Delta-Epsilon(14-16)"
    if d < 18.0:
        return "Zeta-Eta(16-18)"
    return "18+(Theta+)"


def _normalize_title_no_rate(title: str) -> str:
    cleaned = RATE_TAG_RE.sub(" ", title)
    cleaned = re.sub(r"\s+", " ", cleaned).strip().lower()
    return cleaned


def _new_stats_acc() -> dict[str, Any]:
    return {
        "total_charts": 0,
        "sr_all": Counter(),
        "sr_core_dom": defaultdict(Counter),
        "dan_core_dom": defaultdict(Counter),
        "mode": Counter(),
    }


def _update_stats(acc: dict[str, Any], sr: float, mma: dict[str, Any] | None) -> None:
    acc["total_charts"] += 1
    sb = _sr_bucket(sr)
    acc["sr_all"][sb] += 1
    if not mma or not mma.get("ok"):
        return
    acc["mode"][str(mma.get("mode_tag", "RC"))] += 1
    core = mma.get("core_6d") or {}
    if core:
        dom = max(core.items(), key=lambda kv: kv[1])[0]
        if sr >= 6.0:
            acc["sr_core_dom"][sb][dom] += 1
        db = _dan_bucket(mma.get("dan_numeric"))
        if db is not None:
            acc["dan_core_dom"][db][dom] += 1


def _scan_existing_packs(out_dir: Path) -> tuple[set[str], dict[str, str], int, dict[str, Any]]:
    packed_osu: set[str] = set()
    existing_audio_split: dict[str, str] = {}
    max_pack_idx = -1
    stats = _new_stats_acc()

    for p in sorted(out_dir.glob("pack_*.tar")):
        m = PACK_NAME_RE.match(p.name)
        if not m:
            continue
        max_pack_idx = max(max_pack_idx, int(m.group(1)))
        with tarfile.open(p, "r") as tf:
            manifest = tf.extractfile("pack_manifest.json")
            if manifest is None:
                continue
            data = json.loads(manifest.read().decode("utf-8"))
            for song in data.get("songs", []):
                ah = str(song.get("song_id", ""))
                sp = str(song.get("split", "train"))
                if ah and ah not in existing_audio_split:
                    existing_audio_split[ah] = sp
                for ch in song.get("charts", []):
                    oh = str(ch.get("osu_hash", ""))
                    if oh:
                        packed_osu.add(oh)
                    _update_stats(stats, float(ch.get("star_rating", 0.0)), ch.get("mma_metrics"))

    return packed_osu, existing_audio_split, max_pack_idx + 1, stats


def _validate_osu_light(
    entry: dict[str, Any],
    files_dir: Path,
    max_events: int = 4000,
) -> tuple[str | None, dict[str, Any] | None]:
    """Fast .osu check (keycount, min_notes, timestamp bounds, sparse event count <= max_events)."""
    osu_path = files_dir / entry["osu_rel_path"]
    try:
        bmap = parse_osu_file(osu_path, require_mania=True)
    except Exception:
        return "osu_parse_error", None

    if bmap.keycount != 4:
        return "osu_wrong_keycount", None
    if len(bmap.notes) < 50:
        return "too_few_notes", None

    max_ms = max(max(n.start_time_ms, n.end_time_ms) for n in bmap.notes)
    if max_ms < 0 or max_ms > 600_000:
        return "corrupt_timestamp", None

    event_times: set[int] = set()
    for n in bmap.notes:
        event_times.add(int(n.start_time_ms))
        if n.is_ln and n.end_time_ms > n.start_time_ms:
            event_times.add(int(n.end_time_ms))
    if len(event_times) > max_events:
        return "too_many_events", None

    return None, entry


def _cap_rate_variants(records: list[dict[str, Any]], max_per_group: int = 2) -> tuple[list[dict[str, Any]], int]:
    """Keep up to `max_per_group` variants per (normalized_title, normalized_version, creator)."""
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        e = rec["entry"]
        title_norm = _normalize_title_no_rate(str(e.get("title", "")))
        ver_norm = _normalize_title_no_rate(str(e.get("version", "")))
        creator_norm = str(e.get("creator", "")).strip().lower()
        groups[(title_norm, ver_norm, creator_norm)].append(rec)

    kept: list[dict[str, Any]] = []
    dropped = 0
    for _, items in groups.items():
        if len(items) <= max_per_group:
            kept.extend(items)
            continue

        # Sort candidates to favor: non-rate original title first, LN/HB bucket, high SR, low jack ratio
        def _rank_key(item: dict[str, Any]) -> tuple[int, int, float, float]:
            e = item["entry"]
            is_base = 1 if not RATE_TAG_RE.search(f"{e.get('title', '')} {e.get('version', '')}") else 0
            is_ln_hb = 1 if item["bucket_ln"] else 0
            sr = float(e.get("star_rating", 0.0))
            return (is_base, is_ln_hb, round(sr, 2), -item["jack_w"])

        items_sorted = sorted(items, key=_rank_key, reverse=True)
        chosen: list[dict[str, Any]] = []
        used_sr_bins: set[str] = set()

        # First pass: prefer distinct SR buckets
        for item in items_sorted:
            if len(chosen) >= max_per_group:
                break
            sb = _sr_bucket(float(item["entry"].get("star_rating", 0.0)))
            if sb not in used_sr_bins:
                chosen.append(item)
                used_sr_bins.add(sb)

        # Second pass: fill remaining quota
        for item in items_sorted:
            if len(chosen) >= max_per_group:
                break
            if item not in chosen:
                chosen.append(item)

        kept.extend(chosen)
        dropped += len(items) - len(chosen)

    return kept, dropped


def _print_comparison(before: dict[str, Any], after: dict[str, Any]) -> None:
    print("\n=== Dataset Balance Comparison (BEFORE -> AFTER) ===")
    print(f"Total Charts: {before['total_charts']} -> {after['total_charts']} (+{after['total_charts'] - before['total_charts']})")
    print("Mode Tag:", dict(before["mode"]), "->", dict(after["mode"]))

    print("\nHigh-SR (6*+) Jack vs Non-Jack Breakdown:")
    for sb in ["6-7*", "7-8*", "8-9*", "9-10*", "10+*"]:
        b_cnt = before["sr_core_dom"].get(sb, Counter())
        a_cnt = after["sr_core_dom"].get(sb, Counter())
        b_tot = sum(b_cnt.values())
        a_tot = sum(a_cnt.values())
        if a_tot == 0:
            continue
        b_jack_pct = (b_cnt.get("Jacks", 0) / b_tot * 100.0) if b_tot else 0.0
        a_jack_pct = (a_cnt.get("Jacks", 0) / a_tot * 100.0) if a_tot else 0.0
        b_non = b_tot - b_cnt.get("Jacks", 0)
        a_non = a_tot - a_cnt.get("Jacks", 0)
        print(
            f"  {sb:5s} | n: {b_tot:4d} -> {a_tot:4d} | Jacks: {b_jack_pct:5.1f}% -> {a_jack_pct:5.1f}% | "
            f"Non-Jack: {b_non:4d} -> {a_non:4d}"
        )

    print("\nDan (10th+) Jack vs Non-Jack Breakdown:")
    for db in ["10th-Alpha(10-12)", "Beta-Gamma(12-14)", "Delta-Epsilon(14-16)", "Zeta-Eta(16-18)", "18+(Theta+)"]:
        b_cnt = before["dan_core_dom"].get(db, Counter())
        a_cnt = after["dan_core_dom"].get(db, Counter())
        b_tot = sum(b_cnt.values())
        a_tot = sum(a_cnt.values())
        if a_tot == 0:
            continue
        b_jack_pct = (b_cnt.get("Jacks", 0) / b_tot * 100.0) if b_tot else 0.0
        a_jack_pct = (a_cnt.get("Jacks", 0) / a_tot * 100.0) if a_tot else 0.0
        b_non = b_tot - b_cnt.get("Jacks", 0)
        a_non = a_tot - a_cnt.get("Jacks", 0)
        print(
            f"  {db:21s} | n: {b_tot:4d} -> {a_tot:4d} | Jacks: {b_jack_pct:5.1f}% -> {a_jack_pct:5.1f}% | "
            f"Non-Jack: {b_non:4d} -> {a_non:4d}"
        )


def pack_balanced_supplement(
    lazer_dir: Path,
    out_dir: Path,
    mma_dir: Path,
    max_pack_gb: float = 2.0,
    val_ratio: float = 0.05,
    seed: int = 42,
    dry_run: bool = False,
) -> dict[str, Any]:
    files_dir = lazer_dir / "files"
    work_dir = out_dir / "_tmp_supp"
    catalog_path = out_dir / "catalog_4k.json"
    if not catalog_path.exists():
        raise FileNotFoundError(f"Missing catalog file: {catalog_path}")

    packed_osu, existing_audio_split, next_pack_idx, before_stats = _scan_existing_packs(out_dir)
    print(
        f"Existing packs scanned: {before_stats['total_charts']} charts, "
        f"{len(packed_osu)} osu_hashes, next_pack_idx=pack_{next_pack_idx:03d}.tar"
    )

    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    raw_charts = catalog.get("charts", [])
    skip_reasons: Counter[str] = Counter()
    pre_candidates: list[dict[str, Any]] = []

    for e in raw_charts:
        if not e.get("files_exist", False):
            skip_reasons["missing_files"] += 1
            continue
        if int(e.get("keycount", 0)) != 4:
            skip_reasons["wrong_keycount"] += 1
            continue
        oh = str(e.get("osu_hash", ""))
        if not oh or oh in packed_osu:
            skip_reasons["already_packed_or_empty_hash"] += 1
            continue
        dur_sec = float(e.get("length_ms", 0.0)) / 1000.0
        if dur_sec < 30.0 or dur_sec > 360.0:
            skip_reasons["filtered_duration"] += 1
            continue
        sr = float(e.get("star_rating", 0.0))
        if sr < 5.5 or sr >= 11.0:
            skip_reasons["filtered_star_rating"] += 1
            continue
        txt = f"{e.get('title', '')} {e.get('version', '')}"
        if MARATHON_RE.search(txt):
            skip_reasons["filtered_marathon"] += 1
            continue
        ah = str(e.get("audio_hash", ""))
        if not ah:
            skip_reasons["empty_audio_hash"] += 1
            continue
        pre_candidates.append(e)

    # Sort by osu_rel_path for HDD sequential read locality
    pre_candidates.sort(key=lambda e: str(e.get("osu_rel_path", "")))
    print(f"Pre-filtered unpacked 5.5-11.0* non-marathon candidates: {len(pre_candidates)}")

    mma_cache_path = out_dir / "_tmp_supp_mma_cache.json"
    try:
        if mma_cache_path.exists():
            print(f"Loading cached MMA metrics from {mma_cache_path}...", flush=True)
            mma_map = json.loads(mma_cache_path.read_text(encoding="utf-8"))
            valid_entries = [
                e
                for e in pre_candidates
                if str(e.get("osu_hash", "")) in mma_map or str(e.get("beatmap_id", "")) in mma_map
            ]
            print(f"Matched {len(valid_entries)} pre-validated candidates from MMA cache.", flush=True)
        else:
            valid_entries = []
            if pre_candidates:
                with ThreadPoolExecutor(max_workers=4) as pool:
                    res_iter = pool.map(lambda entry: _validate_osu_light(entry, files_dir), pre_candidates)
                    for err_key, ok_entry in tqdm(res_iter, total=len(pre_candidates), desc="Validating .osu candidates"):
                        if err_key is not None or ok_entry is None:
                            skip_reasons[err_key or "osu_parse_error"] += 1
                        else:
                            valid_entries.append(ok_entry)
            print(f"Valid 4K >=50 notes & <=4000 events candidates: {len(valid_entries)}")
            mma_map = run_mma_batch(
                entries=valid_entries,
                files_dir=files_dir,
                mma_dir=mma_dir,
                work_dir=work_dir,
            )
            mma_cache_path.write_text(json.dumps(mma_map, ensure_ascii=False), encoding="utf-8")

        selected_records: list[dict[str, Any]] = []
        bucket_counts = Counter()

        for e in valid_entries:
            oh = str(e.get("osu_hash", ""))
            bid = str(e.get("beatmap_id", ""))
            mma = mma_map.get(oh) or mma_map.get(bid)
            if not mma or not mma.get("ok"):
                skip_reasons["mma_failed"] += 1
                continue
            if mma.get("is_vibro"):
                skip_reasons["filtered_vibro"] += 1
                continue

            core = mma.get("core_6d") or {}
            if not core:
                skip_reasons["missing_core_6d"] += 1
                continue
            dom_core = max(core.items(), key=lambda kv: kv[1])[0]
            jack_w = float(core.get("Jacks", 0.0))
            ln_r = float(mma.get("ln_ratio", 0.0))
            mode_tag = str(mma.get("mode_tag", "RC"))
            dan_num = mma.get("dan_numeric")
            sr = float(e.get("star_rating", 0.0))

            in_non_jack = (
                dom_core != "Jacks"
                and jack_w < 0.45
                and (sr >= 6.5 or (dan_num is not None and float(dan_num) >= 12.0))
                and sr < 10.5
            )
            in_ln_hb = (mode_tag in {"LN", "HB"} or ln_r >= 0.45) and jack_w < 0.50 and (5.5 <= sr < 11.0)

            if not (in_non_jack or in_ln_hb):
                skip_reasons["filtered_balance_criteria"] += 1
                continue

            if in_non_jack:
                bucket_counts["non_jack_raw"] += 1
            if in_ln_hb:
                bucket_counts["ln_hb_raw"] += 1

            selected_records.append(
                {
                    "entry": e,
                    "mma": mma,
                    "jack_w": jack_w,
                    "dom_core": dom_core,
                    "bucket_non_jack": in_non_jack,
                    "bucket_ln": in_ln_hb,
                }
            )

        selected_records, rate_dropped = _cap_rate_variants(selected_records, max_per_group=2)
        if rate_dropped:
            skip_reasons["capped_rate_variants"] += rate_dropped

        # Deduplicate by osu_hash just in case catalog had any repeated hash
        seen_sel_osu: set[str] = set()
        deduped_records: list[dict[str, Any]] = []
        for rec in selected_records:
            oh = str(rec["entry"].get("osu_hash", ""))
            if oh in seen_sel_osu:
                skip_reasons["duplicate_selected_osu_hash"] += 1
                continue
            seen_sel_osu.add(oh)
            deduped_records.append(rec)

        selected_records = deduped_records

        # Compute AFTER stats
        after_stats = {
            "total_charts": before_stats["total_charts"],
            "sr_all": Counter(before_stats["sr_all"]),
            "sr_core_dom": defaultdict(Counter, {k: Counter(v) for k, v in before_stats["sr_core_dom"].items()}),
            "dan_core_dom": defaultdict(Counter, {k: Counter(v) for k, v in before_stats["dan_core_dom"].items()}),
            "mode": Counter(before_stats["mode"]),
        }
        for rec in selected_records:
            _update_stats(after_stats, float(rec["entry"].get("star_rating", 0.0)), rec["mma"])

        _print_comparison(before_stats, after_stats)

        # Group by audio_hash
        by_audio: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for rec in selected_records:
            by_audio[str(rec["entry"]["audio_hash"])].append(rec)

        new_audio_hashes = sorted(ah for ah in by_audio if ah not in existing_audio_split)
        rng = random.Random(seed)
        shuffled_new = list(new_audio_hashes)
        rng.shuffle(shuffled_new)
        n_val_new = int(round(len(shuffled_new) * val_ratio)) if len(shuffled_new) > 1 and val_ratio > 0 else 0
        new_val_set = set(shuffled_new[:n_val_new])

        song_records: list[dict[str, Any]] = []
        audio_reuse_bytes: dict[str, int] = {}
        reused_audio_songs = 0
        for ah in sorted(by_audio.keys()):
            recs = by_audio[ah]
            first_entry = recs[0]["entry"]
            audio_rel = first_entry["audio_rel_path"]
            audio_src = files_dir / audio_rel
            a_bytes = audio_src.stat().st_size if audio_src.exists() else 0
            audio_reuse_bytes[ah] = a_bytes
            song_bytes = a_bytes
            if ah in existing_audio_split:
                reused_audio_songs += 1
                split = existing_audio_split[ah]
            else:
                split = "val" if ah in new_val_set else "train"

            song_is_core = False
            charts_meta: list[dict[str, Any]] = []
            for rec in recs:
                e = rec["entry"]
                mma = rec["mma"]
                osu_src = files_dir / e["osu_rel_path"]
                song_bytes += osu_src.stat().st_size if osu_src.exists() else 0

                title = str(e.get("title", ""))
                ver = str(e.get("version", ""))
                creator = str(e.get("creator", ""))
                status_str = str(e.get("status", ""))
                if int(e.get("status_int", 0)) == -3 and status_str == "locally_modified":
                    status_str = "unsubmitted"
                status_norm = status_str.lower()

                traits = {
                    "tournament": detect_tournament_trait(title, ver, creator),
                    "ln_practice": is_beajek_ln_pack(title, ver, creator),
                    "vibro_or_sv": False,
                }
                is_core = (
                    status_norm in {"ranked", "approved", "qualified", "loved"}
                    or traits["tournament"]
                    or traits["ln_practice"]
                )
                if is_core:
                    song_is_core = True

                charts_meta.append(
                    {
                        "beatmap_id": str(e.get("beatmap_id", "")),
                        "status": status_norm,
                        "tier": "core" if is_core else "extended",
                        "star_rating": float(e.get("star_rating", 0.0)),
                        "traits": traits,
                        "osu_hash": str(e.get("osu_hash", "")),
                        "osu_rel_path": e["osu_rel_path"],
                        "osu_arcname": f"osu/{e.get('osu_hash', e.get('beatmap_id'))}.osu",
                        "mma_metrics": mma,
                    }
                )

            song_records.append(
                {
                    "song_id": ah,
                    "beatmapset_id": str(first_entry.get("beatmapset_id", "")),
                    "split": split,
                    "tier": "core" if song_is_core else "extended",
                    "audio_rel_path": audio_rel,
                    "audio_arcname": f"audio/{ah}",
                    "est_bytes": song_bytes,
                    "charts": charts_meta,
                }
            )

        # Core songs first, then extended
        song_records.sort(key=lambda s: (0 if s["tier"] == "core" else 1, s["song_id"]))

        max_pack_bytes = max(1, int(max_pack_gb * (1024 ** 3)))
        total_bytes = sum(s["est_bytes"] for s in song_records)
        est_packs = max(1, (total_bytes + max_pack_bytes - 1) // max_pack_bytes) if song_records else 0

        if dry_run:
            summary = {
                "dry_run": True,
                "selected_songs": len(song_records),
                "reused_audio_songs": reused_audio_songs,
                "new_audio_songs": len(new_audio_hashes),
                "selected_charts": len(selected_records),
                "bucket_counts_raw": dict(bucket_counts),
                "est_pack_gb": round(total_bytes / (1024 ** 3), 3),
                "est_num_packs": est_packs,
                "next_pack_start": f"pack_{next_pack_idx:03d}.tar",
                "skip_reasons": dict(skip_reasons),
            }
            print("\n" + json.dumps(summary, indent=2, ensure_ascii=False))
            return summary

        chunks: list[tuple[int, list[dict[str, Any]]]] = []
        cur_chunk: list[dict[str, Any]] = []
        cur_bytes = 0
        cur_idx = next_pack_idx
        for song in song_records:
            s_bytes = song["est_bytes"]
            if cur_chunk and (cur_bytes + s_bytes) > max_pack_bytes:
                chunks.append((cur_idx, cur_chunk))
                cur_idx += 1
                cur_chunk = []
                cur_bytes = 0
            cur_chunk.append(song)
            cur_bytes += s_bytes
        if cur_chunk:
            chunks.append((cur_idx, cur_chunk))

        packs_meta: list[dict[str, Any]] = []
        for idx, chunk in chunks:
            pack_name = f"pack_{idx:03d}.tar"
            written_bytes = _write_tar_pack(chunk, out_dir / pack_name, files_dir)
            packs_meta.append(
                {
                    "pack": pack_name,
                    "songs": len(chunk),
                    "charts": sum(len(x["charts"]) for x in chunk),
                    "core_songs": sum(1 for x in chunk if x["tier"] == "core"),
                    "size_mb": round(written_bytes / (1024 ** 2), 2),
                }
            )

        summary = {
            "dry_run": False,
            "selected_songs": len(song_records),
            "reused_audio_songs": reused_audio_songs,
            "new_audio_songs": len(new_audio_hashes),
            "selected_charts": len(selected_records),
            "bucket_counts_raw": dict(bucket_counts),
            "num_packs": len(packs_meta),
            "total_size_gb": round(sum(p["size_mb"] for p in packs_meta) / 1024.0, 3),
            "packs": packs_meta,
            "skip_reasons": dict(skip_reasons),
        }
        (out_dir / "supplement_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print("\n" + json.dumps(summary, indent=2, ensure_ascii=False))
        return summary
    finally:
        if work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)
        if not dry_run:
            mma_cache_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Curate and pack balanced high-difficulty non-Jack & LN/HB supplement packs.")
    parser.add_argument("--lazer-dir", type=Path, default=Path(r"F:\osufile"))
    parser.add_argument("--out-dir", type=Path, default=Path(r"E:\liquid_mania_colab_upload"))
    parser.add_argument("--mma-dir", type=Path, default=Path(r"E:\liquid_mania_4k_shards\_deps\osumania_map_analyser"))
    parser.add_argument("--max-pack-gb", type=float, default=2.0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    pack_balanced_supplement(
        lazer_dir=args.lazer_dir,
        out_dir=args.out_dir,
        mma_dir=args.mma_dir,
        max_pack_gb=args.max_pack_gb,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
