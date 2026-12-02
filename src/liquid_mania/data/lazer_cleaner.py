"""Clean osu!lazer 4K mania beatmaps (Protocol v1.1 + osumania_map_analyser + int8 shards)."""

from __future__ import annotations

import json
import os
import random
import re
import subprocess
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm

from ..config import ProtocolConfig
from ..protocol.audio_features import AudioFeatureExtractor, quantize_audio_int8
from ..protocol.events import beatmap_to_events
from ..protocol.osu_parser import parse_osu_file
from ..protocol.pattern_taxonomy_v3 import detect_vibro_4layer, detect_vibro_metadata
from ..protocol.state_machine import validate_event_sequence

E_INDEXER_EXE = Path(r"E:\liquid_mania_4k_shards\_bin\LazerIndex.exe")
DEFAULT_INDEXER_EXE = (
    Path(__file__).resolve().parents[3]
    / "tools"
    / "lazer_index"
    / "bin"
    / "Release"
    / "net8.0"
    / "LazerIndex.exe"
)
DEFAULT_INDEXER_CSPROJ = (
    Path(__file__).resolve().parents[3]
    / "tools"
    / "lazer_index"
    / "LazerIndex.csproj"
)
DEFAULT_MMA_BRIDGE = (
    Path(__file__).resolve().parents[3]
    / "tools"
    / "mma_bridge"
    / "analyze_batch.mjs"
)

BEAJK_RE = re.compile(r"beajek|baejek", re.I)
LN_TOKEN_RE = re.compile(r"(?:^|[^a-z])ln(?:[^a-z]|$)", re.I)
SINGLE_SONG_LN_PACK_RE = re.compile(
    r"beajek|baejek|hylotl|nayeonie|felt\s*ln|\[full\s*ln\]|ln\s*pack|ln\s*master|"
    r"ln\s*dan\s*(?:practice|courses?.*map\s*pack)|ln\s*practice\s*pack|"
    r"dan[\s\-_]*tech\s*&\s*hybrid",
    re.I,
)
MARATHON_COURSE_RE = re.compile(
    r"\bmarathon\b|full\s*course|段位联考|全段位|compilation|\bmedley\b",
    re.I,
)
DAN_PRACTICE_RE = re.compile(
    r"\bdan\b|dan\s*~|\bdan-|reform|\bmarathon\b|practice\s*pack|training\s*part|段位",
    re.I,
)
BEAJK_PACK_RE = re.compile(r"pack|practice", re.I)
TOURNAMENT_RE = re.compile(
    r"\bmwc\b|\b4kwc\b|\bomwc\b|world\s*cup|\bcontest\b|\btourney\b|\btournament\b"
    r"|\bqual(?:ifiers?)?\b|\bro(?:16|32|64)\b|\b(?:quarter|semi|grand)\s*finals?\b"
    r"|\btiebreaker\b|\bjhc\d*\b|\b4mbc\b",
    re.I,
)


def is_beajek_ln_pack(title: str, version: str, creator: str) -> bool:
    """Return True if beatmap belongs to a Beajek/Baejek LN practice pack."""
    who = f"{creator} {title}"
    return bool(BEAJK_RE.search(who) and LN_TOKEN_RE.search(f"{title} {version}"))


def is_whitelisted_ln_pack(
    title: str,
    version: str,
    creator: str,
    duration_sec: float | None = None,
) -> bool:
    """Whitelist high-value single-song LN/HB packs (BUG-C fix) while excluding multi-song marathons."""
    if is_beajek_ln_pack(title, version, creator):
        return True
    haystack = f"{title} {version} {creator}"
    if MARATHON_COURSE_RE.search(haystack):
        return False
    if duration_sec is not None and duration_sec > 360.0:
        return False
    if re.search(r"dan[\s\-_]*tech\s*&\s*hybrid", haystack, re.I):
        return True
    if SINGLE_SONG_LN_PACK_RE.search(haystack) and LN_TOKEN_RE.search(f"{title} {version}"):
        # Exclude multi-song Dan exams explicitly titled "Dan ~" or "Reform"
        if re.search(r"dan\s*~|\breform\b", haystack, re.I):
            return False
        return True
    return False


def is_excluded_dan_or_practice(
    title: str,
    version: str,
    creator: str,
    duration_sec: float | None = None,
) -> bool:
    """Exclude Dan exams, marathons, and non-LN practice packs while whitelisting single-song LN packs."""
    if is_whitelisted_ln_pack(title, version, creator, duration_sec=duration_sec):
        return False
    who = f"{creator} {title}"
    if BEAJK_RE.search(who) and BEAJK_PACK_RE.search(f"{title} {version}"):
        return True
    return bool(DAN_PRACTICE_RE.search(f"{title} {version}"))


def detect_tournament_trait(title: str, version: str, creator: str) -> bool:
    """Detect tournament/contest beatmaps without false-matching bare 'cup'."""
    return bool(TOURNAMENT_RE.search(f"{title} {version} {creator}"))


@dataclass
class CleanConfig:
    lazer_dir: Path = Path(r"F:\osufile")
    out_dir: Path = Path(r"E:\liquid_mania_4k_shards")
    keycount: int = 4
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
    max_events: int = 4000
    songs_per_shard: int = 64
    val_ratio: float = 0.05
    seed: int = 42
    limit_songs: int | None = None
    device: str = "auto"
    audio_storage: str = "int8"  # "int8" or "fp16"
    use_stems: bool = False
    use_mma: bool = True
    mma_dir: Path = Path(r"E:\liquid_mania_4k_shards\_deps\osumania_map_analyser")


def run_lazer_indexer(
    lazer_dir: Path,
    out_json: Path,
    keycount: int = 4,
) -> dict[str, Any]:
    """Run the compiled .NET 8 LazerIndex tool in read-only mode to dump catalog JSON."""
    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_json.parent / "_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    if E_INDEXER_EXE.exists():
        cmd = [str(E_INDEXER_EXE)]
    elif DEFAULT_INDEXER_EXE.exists():
        cmd = [str(DEFAULT_INDEXER_EXE)]
    else:
        cmd = ["dotnet", "run", "--project", str(DEFAULT_INDEXER_CSPROJ), "-c", "Release", "--"]

    cmd.extend([
        "--lazer-dir",
        str(lazer_dir),
        "--out-json",
        str(out_json),
        "--keycount",
        str(keycount),
        "--temp-dir",
        str(tmp_dir),
    ])
    subprocess.run(cmd, check=True)
    return json.loads(out_json.read_text(encoding="utf-8"))


def run_mma_batch(
    entries: list[dict[str, Any]],
    files_dir: Path,
    mma_dir: Path,
    work_dir: Path,
) -> dict[str, dict[str, Any]]:
    """Run headless Node.js osumania_map_analyser bridge over candidate .osu files."""
    if not entries:
        return {}
    work_dir.mkdir(parents=True, exist_ok=True)
    in_jsonl = work_dir / "mma_input.jsonl"
    out_jsonl = work_dir / "mma_output.jsonl"

    with in_jsonl.open("w", encoding="utf-8") as f:
        for e in entries:
            f.write(
                json.dumps(
                    {
                        "beatmap_id": str(e.get("beatmap_id", "")),
                        "osu_hash": str(e.get("osu_hash", "")),
                        "osu_path": str(files_dir / e["osu_rel_path"]),
                        "title": str(e.get("title", "")),
                        "version": str(e.get("version", "")),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    subprocess.run(
        [
            "node",
            str(DEFAULT_MMA_BRIDGE),
            "--mma-dir",
            str(mma_dir),
            "--input-jsonl",
            str(in_jsonl),
            "--output-jsonl",
            str(out_jsonl),
        ],
        check=True,
    )

    results: dict[str, dict[str, Any]] = {}
    with out_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            osu_hash = str(rec.get("osu_hash", ""))
            bid = str(rec.get("beatmap_id", ""))
            if osu_hash:
                results[osu_hash] = rec
            if bid and bid not in results:
                results[bid] = rec
    return results


def _status_allowed(status: str, allowed: tuple[str, ...]) -> bool:
    if not allowed or "all" in allowed:
        return True
    s_low = status.lower()
    allowed_set = {s.lower() for s in allowed}
    # Backward compat if an older catalog_4k.json labeled -3 as locally_modified
    return s_low in allowed_set


def _flush_split_shards(
    songs_buf: list[dict[str, Any]],
    split_dir: Path,
    shard_counter: int,
    manifest: list[dict[str, Any]],
) -> int:
    """Write a batch of songs to one shard file atomically and append entries to manifest."""
    if not songs_buf:
        return shard_counter
    split_dir.mkdir(parents=True, exist_ok=True)
    shard_name = f"shard_{shard_counter:04d}.pt"
    shard_path = split_dir / shard_name
    tmp_path = split_dir / f"{shard_name}.tmp"
    torch.save(songs_buf, tmp_path)
    os.replace(tmp_path, shard_path)
    for song_offset, song in enumerate(songs_buf):
        for chart_offset, chart in enumerate(song["charts"]):
            manifest.append(
                {
                    "shard": shard_name,
                    "song_offset": song_offset,
                    "chart_offset": chart_offset,
                    "song_id": song["song_id"],
                    "beatmap_id": chart.get("beatmap_id", ""),
                    "osu_hash": chart.get("osu_hash", ""),
                    "keycount": int(chart["keycount"]),
                    "tier": chart.get("tier", "core"),
                    "num_frames": int(
                        song["audio_feat_i8"].shape[0]
                        if "audio_feat_i8" in song
                        else song["audio_feat"].shape[0]
                    ),
                    "num_events": int(chart["timestamps_ms"].shape[0]),
                }
            )
    return shard_counter + 1


def clean_and_shard_4k(
    cfg: CleanConfig,
    catalog_data: dict[str, Any] | None = None,
    mma_metrics_map: dict[str, dict[str, Any]] | None = None,
    protocol_cfg: ProtocolConfig | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Filter osu!lazer 4K catalog, run MMA analysis, extract int8/fp16 features, and write shards."""
    pcfg = protocol_cfg or ProtocolConfig()
    if cfg.use_stems:
        pcfg.use_stems = True
        pcfg.audio_dim = 192
    cfg.out_dir = Path(cfg.out_dir)
    cfg.lazer_dir = Path(cfg.lazer_dir)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)

    if catalog_data is None:
        catalog_path = cfg.out_dir / f"catalog_{cfg.keycount}k.json"
        catalog_data = run_lazer_indexer(cfg.lazer_dir, catalog_path, keycount=cfg.keycount)

    raw_charts = catalog_data.get("charts", [])
    skip_reasons: dict[str, int] = defaultdict(int)
    grouped_songs: dict[str, list[dict[str, Any]]] = defaultdict(list)

    beajek_ln_count = 0
    tournament_count = 0
    high_sr_ln_candidates = 0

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
        dur_sec = float(entry.get("length_ms", 0.0)) / 1000.0

        if detect_vibro_metadata(title, version, creator):
            skip_reasons["filtered_vibro_metadata"] += 1
            continue

        if is_excluded_dan_or_practice(title, version, creator, duration_sec=dur_sec):
            skip_reasons["excluded_dan_or_practice"] += 1
            continue

        status_str = str(entry.get("status", ""))
        # Note: if catalog_4k.json came from an older indexer build, status_int=-3 had label 'locally_modified'
        if int(entry.get("status_int", 0)) == -3 and status_str == "locally_modified":
            status_str = "unsubmitted"

        if not _status_allowed(status_str, cfg.allowed_statuses):
            skip_reasons["filtered_status"] += 1
            continue

        sr = float(entry.get("star_rating", 0.0))
        if sr < cfg.min_star_rating or sr >= cfg.max_star_rating_high_ln:
            skip_reasons["filtered_star_rating"] += 1
            continue
        if sr > cfg.max_star_rating:
            high_sr_ln_candidates += 1

        if dur_sec < cfg.min_duration_sec or dur_sec > cfg.max_duration_sec:
            skip_reasons["filtered_duration"] += 1
            continue

        audio_hash = str(entry.get("audio_hash", ""))
        if not audio_hash:
            skip_reasons["empty_audio_hash"] += 1
            continue

        is_bln = is_whitelisted_ln_pack(title, version, creator, duration_sec=dur_sec)
        is_tourn = detect_tournament_trait(title, version, creator)
        if is_bln:
            beajek_ln_count += 1
        if is_tourn:
            tournament_count += 1

        enriched = dict(entry)
        enriched["_status_norm"] = status_str
        enriched["_is_beajek_ln"] = is_bln
        enriched["_is_tournament"] = is_tourn
        grouped_songs[audio_hash].append(enriched)

    song_hashes = sorted(grouped_songs.keys())
    if cfg.limit_songs is not None and cfg.limit_songs > 0:
        song_hashes = song_hashes[: cfg.limit_songs]

    rng = random.Random(cfg.seed)
    shuffled_hashes = list(song_hashes)
    rng.shuffle(shuffled_hashes)
    n_val = int(round(len(shuffled_hashes) * cfg.val_ratio)) if len(shuffled_hashes) > 1 and cfg.val_ratio > 0 else 0
    val_set = set(shuffled_hashes[:n_val])

    filtered_entries = [e for h in song_hashes for e in grouped_songs[h]]
    est_sec = sum(max(float(c.get("length_ms", 0.0)) / 1000.0 for c in grouped_songs[h]) for h in song_hashes)
    n_dim = 192.0 if cfg.use_stems else 128.0
    bytes_per_sec = n_dim * 100.0 * (1.0 if cfg.audio_storage == "int8" else 2.0)
    est_gb = est_sec * bytes_per_sec / (1024.0 ** 3)

    if dry_run:
        report = {
            "dry_run": True,
            "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(cfg).items()},
            "raw_charts": len(raw_charts),
            "filtered_songs": len(song_hashes),
            "filtered_charts_upper_bound": len(filtered_entries),
            "high_sr_ln_candidates": high_sr_ln_candidates,
            "beajek_ln_charts": beajek_ln_count,
            "tournament_charts": tournament_count,
            "train_songs_est": len(song_hashes) - len(val_set),
            "val_songs_est": len(val_set),
            "audio_storage": cfg.audio_storage,
            "est_audio_gb": round(est_gb, 3),
            "skip_reasons": dict(skip_reasons),
        }
        (cfg.out_dir / "dry_run_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    files_dir = cfg.lazer_dir / "files"
    if mma_metrics_map is None and cfg.use_mma:
        mma_metrics_map = run_mma_batch(
            entries=filtered_entries,
            files_dir=files_dir,
            mma_dir=Path(cfg.mma_dir),
            work_dir=cfg.out_dir / "_tmp",
        )
    mma_metrics_map = mma_metrics_map or {}

    device_str = ("cuda" if torch.cuda.is_available() else "cpu") if cfg.device == "auto" else cfg.device
    device = torch.device(device_str)
    extractor = AudioFeatureExtractor(pcfg).to(device).eval()

    train_buf: list[dict[str, Any]] = []
    val_buf: list[dict[str, Any]] = []
    train_manifest: list[dict[str, Any]] = []
    val_manifest: list[dict[str, Any]] = []
    train_shard_idx = 0
    val_shard_idx = 0

    kept_songs = 0
    kept_charts = 0

    for audio_hash in tqdm(song_hashes, desc="Cleaning 4K songs"):
        entries = grouped_songs[audio_hash]
        audio_path = files_dir / entries[0]["audio_rel_path"]
        try:
            audio_fp16 = extractor.extract_from_file(audio_path, as_fp16=True).cpu()
        except Exception:
            skip_reasons["audio_decode_error"] += len(entries)
            continue

        num_frames = int(audio_fp16.shape[0])
        if num_frames < int(cfg.min_duration_sec * pcfg.fps) or num_frames > int(cfg.max_duration_sec * pcfg.fps) + 500:
            skip_reasons["actual_audio_duration_out_of_range"] += len(entries)
            continue

        chart_records: list[dict[str, Any]] = []
        for entry in entries:
            osu_path = files_dir / entry["osu_rel_path"]
            try:
                bmap = parse_osu_file(osu_path, require_mania=True)
            except Exception:
                skip_reasons["osu_parse_error"] += 1
                continue

            if bmap.keycount != cfg.keycount:
                skip_reasons["osu_wrong_keycount"] += 1
                continue
            if len(bmap.notes) < cfg.min_notes:
                skip_reasons["too_few_notes"] += 1
                continue

            sr = float(entry.get("star_rating", 0.0))
            actual_ln_ratio = sum(1 for n in bmap.notes if n.is_ln) / float(max(1, len(bmap.notes)))
            if sr > cfg.max_star_rating and actual_ln_ratio <= cfg.high_ln_threshold:
                skip_reasons["filtered_high_sr_non_ln"] += 1
                continue

            bmap.star_rating = sr
            bid = str(entry.get("beatmap_id", ""))
            osu_h = str(entry.get("osu_hash", ""))
            mma_m = (mma_metrics_map.get(osu_h) if osu_h else None) or mma_metrics_map.get(bid)

            # 4-Layer Joint Vibro Clearing (100% exclusion from train & val)
            is_vibro, vibro_reasons = detect_vibro_4layer(
                title=str(entry.get("title", "")),
                version=str(entry.get("version", "")),
                creator=str(entry.get("creator", "")),
                mma_metrics=mma_m,
                notes=bmap.notes,
                keycount=bmap.keycount,
            )
            if is_vibro:
                skip_reasons[f"filtered_vibro_{vibro_reasons[0]}"] += 1
                continue

            traits = {
                "tournament": bool(entry.get("_is_tournament", False)),
                "ln_practice": bool(entry.get("_is_beajek_ln", False)),
                "vibro_or_sv": False,
            }

            try:
                seq, dense, cond = beatmap_to_events(
                    bmap,
                    num_frames=num_frames,
                    cfg=pcfg,
                    mma_metrics=mma_m,
                    traits=traits,
                )
            except Exception:
                skip_reasons["event_build_error"] += 1
                continue

            if seq.timestamps_ms.shape[0] > cfg.max_events:
                skip_reasons["too_many_events"] += 1
                continue

            ok, _ = validate_event_sequence(seq.lane_states, seq.active_ln_mask, require_closed_end=True)
            if not ok:
                skip_reasons["illegal_state_machine"] += 1
                continue

            status_norm = entry.get("_status_norm", str(entry.get("status", "")))
            is_core = (
                status_norm in {"ranked", "approved", "qualified", "loved"}
                or traits["tournament"]
                or traits["ln_practice"]
            )
            tier = "core" if is_core else "extended"

            chart_records.append(
                {
                    "beatmap_id": bid,
                    "status": status_norm,
                    "tier": tier,
                    "star_rating": sr,
                    "dan_label": str(mma_m.get("dan_label", "")) if mma_m else "",
                    "dan_numeric": mma_m.get("dan_numeric") if mma_m else None,
                    "mode_tag": cond.mode_tag or "RC",
                    "traits": traits,
                    "keycount": cfg.keycount,
                    "cond_vec": cond.vector,
                    "timestamps_ms": seq.timestamps_ms,
                    "frame_idx": seq.frame_idx,
                    "dt_sec": seq.dt_sec,
                    "dt_beats": seq.dt_beats,
                    "lane_states": seq.lane_states,
                    "active_ln_mask": seq.active_ln_mask,
                    "ln_held_sec": seq.ln_held_sec,
                    "onset_target": dense.onset_target,
                    "density_target": dense.density_target,
                    "sv_target": dense.sv_target,
                    "beat_target": dense.beat_target,
                    "downbeat_target": dense.downbeat_target,
                    "local_diff_target": dense.local_diff_target,
                }
            )

        if not chart_records:
            continue

        song_record: dict[str, Any] = {
            "song_id": audio_hash,
            "beatmapset_id": str(entries[0].get("beatmapset_id", "")),
            "duration_ms": num_frames * 10,
            "charts": chart_records,
        }
        if cfg.audio_storage == "int8":
            q_i8, scale_fp16, zero_fp16 = quantize_audio_int8(audio_fp16)
            song_record["audio_feat_i8"] = q_i8
            song_record["audio_scale"] = scale_fp16
            song_record["audio_zero"] = zero_fp16
        else:
            song_record["audio_feat"] = audio_fp16

        kept_songs += 1
        kept_charts += len(chart_records)

        if audio_hash in val_set:
            val_buf.append(song_record)
            if len(val_buf) >= cfg.songs_per_shard:
                val_shard_idx = _flush_split_shards(val_buf, cfg.out_dir / "val", val_shard_idx, val_manifest)
                val_buf.clear()
        else:
            train_buf.append(song_record)
            if len(train_buf) >= cfg.songs_per_shard:
                train_shard_idx = _flush_split_shards(train_buf, cfg.out_dir / "train", train_shard_idx, train_manifest)
                train_buf.clear()

    if train_buf:
        train_shard_idx = _flush_split_shards(train_buf, cfg.out_dir / "train", train_shard_idx, train_manifest)
    if val_buf:
        val_shard_idx = _flush_split_shards(val_buf, cfg.out_dir / "val", val_shard_idx, val_manifest)

    (cfg.out_dir / "train").mkdir(parents=True, exist_ok=True)
    (cfg.out_dir / "val").mkdir(parents=True, exist_ok=True)
    (cfg.out_dir / "train" / "index.json").write_text(json.dumps(train_manifest, indent=2), encoding="utf-8")
    (cfg.out_dir / "val" / "index.json").write_text(json.dumps(val_manifest, indent=2), encoding="utf-8")

    report = {
        "dry_run": False,
        "audio_storage": cfg.audio_storage,
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(cfg).items()},
        "raw_charts": len(raw_charts),
        "kept_songs": kept_songs,
        "kept_charts": kept_charts,
        "train_charts": len(train_manifest),
        "val_charts": len(val_manifest),
        "train_shards": train_shard_idx,
        "val_shards": val_shard_idx,
        "skip_reasons": dict(skip_reasons),
    }
    (cfg.out_dir / "clean_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
