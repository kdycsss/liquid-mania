"""Resumable Colab shard builder: unpacks raw .tar packs, runs Demucs 4-stem extraction, and writes int8 shards."""

from __future__ import annotations

import json
import os
import shutil
import tarfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import torch
from tqdm import tqdm

from ..config import ProtocolConfig
from ..protocol.audio_features import (
    AudioFeatureExtractor,
    DemucsStemSeparator,
    quantize_audio_int8,
)
from ..protocol.events import beatmap_to_events
from ..protocol.osu_parser import parse_osu_file
from ..protocol.state_machine import validate_event_sequence
from .lazer_cleaner import _flush_split_shards


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _next_shard_idx(manifest: list[dict[str, Any]]) -> int:
    if not manifest:
        return 0
    max_idx = -1
    for item in manifest:
        name = str(item.get("shard", ""))
        if name.startswith("shard_") and name.endswith(".pt"):
            try:
                idx = int(name[len("shard_") : -len(".pt")])
                max_idx = max(max_idx, idx)
            except ValueError:
                pass
    return max_idx + 1


def build_shards_from_packs(
    packs_dir: str | Path,
    out_dir: str | Path,
    work_dir: str | Path = "/content/tmp_pack",
    use_stems: bool = True,
    audio_storage: str = "int8",
    songs_per_shard: int = 64,
    max_events: int = 4000,
    device: str = "auto",
    stem_separator: DemucsStemSeparator | None = None,
    custom_stems_fn: Callable[[Path], tuple[dict[str, torch.Tensor], int]] | None = None,
) -> dict[str, Any]:
    """Process uploaded .tar packs into train/val shards with pack-level resumability."""
    packs_root = Path(packs_dir)
    out_root = Path(out_dir)
    work_root = Path(work_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "train").mkdir(parents=True, exist_ok=True)
    (out_root / "val").mkdir(parents=True, exist_ok=True)

    state_path = out_root / "completed_packs.json"
    completed_packs: list[str] = (
        json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else []
    )
    completed_set = set(completed_packs)

    train_idx_path = out_root / "train" / "index.json"
    val_idx_path = out_root / "val" / "index.json"
    train_manifest: list[dict[str, Any]] = (
        json.loads(train_idx_path.read_text(encoding="utf-8")) if train_idx_path.exists() else []
    )
    val_manifest: list[dict[str, Any]] = (
        json.loads(val_idx_path.read_text(encoding="utf-8")) if val_idx_path.exists() else []
    )

    train_shard_idx = _next_shard_idx(train_manifest)
    val_shard_idx = _next_shard_idx(val_manifest)

    pack_files = sorted(packs_root.glob("pack_*.tar"))
    pending_packs = [p for p in pack_files if p.name not in completed_set]

    pcfg = ProtocolConfig(use_stems=use_stems, audio_dim=(192 if use_stems else 128))
    eff_device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    extractor = AudioFeatureExtractor(pcfg).to(eff_device).eval()

    if use_stems and custom_stems_fn is None and stem_separator is None and pending_packs:
        stem_separator = DemucsStemSeparator(device=eff_device)

    skip_reasons: dict[str, int] = defaultdict(int)
    packs_processed_now = 0
    songs_processed_now = 0
    charts_processed_now = 0

    for pack_path in pending_packs:
        pack_work = work_root / pack_path.stem
        if pack_work.exists():
            shutil.rmtree(pack_work, ignore_errors=True)
        pack_work.mkdir(parents=True, exist_ok=True)

        try:
            with tarfile.open(pack_path, "r") as tar:
                tar.extractall(pack_work, filter="data")

            manifest = json.loads((pack_work / "pack_manifest.json").read_text(encoding="utf-8"))
            songs = manifest.get("songs", [])

            train_buf: list[dict[str, Any]] = []
            val_buf: list[dict[str, Any]] = []

            for song_entry in tqdm(songs, desc=f"{pack_path.name}", leave=False):
                audio_path = pack_work / song_entry["audio_arcname"]
                try:
                    if use_stems and custom_stems_fn is not None:
                        stems_dict, _ = custom_stems_fn(audio_path)
                        audio_fp16 = extractor.extract_from_file(
                            audio_path,
                            as_fp16=True,
                            stems=stems_dict,
                        ).cpu()
                    else:
                        audio_fp16 = extractor.extract_from_file(
                            audio_path,
                            as_fp16=True,
                            stem_separator=stem_separator,
                        ).cpu()
                except Exception:
                    skip_reasons["audio_or_stem_error"] += len(song_entry.get("charts", []))
                    continue

                num_frames = int(audio_fp16.shape[0])
                chart_records: list[dict[str, Any]] = []

                for ch in song_entry.get("charts", []):
                    osu_path = pack_work / ch["osu_arcname"]
                    try:
                        bmap = parse_osu_file(osu_path, require_mania=True)
                    except Exception:
                        skip_reasons["osu_parse_error"] += 1
                        continue

                    bmap.star_rating = float(ch.get("star_rating", 0.0))
                    mma_m = ch.get("mma_metrics")
                    traits = ch.get("traits") or {}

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

                    if seq.timestamps_ms.shape[0] > max_events:
                        skip_reasons["too_many_events"] += 1
                        continue

                    ok, _ = validate_event_sequence(seq.lane_states, seq.active_ln_mask, require_closed_end=True)
                    if not ok:
                        skip_reasons["illegal_state_machine"] += 1
                        continue

                    chart_records.append(
                        {
                            "beatmap_id": str(ch.get("beatmap_id", "")),
                            "status": str(ch.get("status", "")),
                            "tier": str(ch.get("tier", "core")),
                            "star_rating": float(bmap.star_rating),
                            "dan_label": str(mma_m.get("dan_label", "")) if mma_m else "",
                            "dan_numeric": mma_m.get("dan_numeric") if mma_m else None,
                            "mode_tag": cond.mode_tag or "RC",
                            "traits": traits,
                            "keycount": int(bmap.keycount),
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
                    "song_id": str(song_entry["song_id"]),
                    "beatmapset_id": str(song_entry.get("beatmapset_id", "")),
                    "duration_ms": num_frames * 10,
                    "charts": chart_records,
                }
                if audio_storage == "int8":
                    q_i8, scale_fp16, zero_fp16 = quantize_audio_int8(audio_fp16)
                    song_record["audio_feat_i8"] = q_i8
                    song_record["audio_scale"] = scale_fp16
                    song_record["audio_zero"] = zero_fp16
                else:
                    song_record["audio_feat"] = audio_fp16

                songs_processed_now += 1
                charts_processed_now += len(chart_records)

                if song_entry.get("split") == "val":
                    val_buf.append(song_record)
                    if len(val_buf) >= songs_per_shard:
                        val_shard_idx = _flush_split_shards(val_buf, out_root / "val", val_shard_idx, val_manifest)
                        val_buf.clear()
                else:
                    train_buf.append(song_record)
                    if len(train_buf) >= songs_per_shard:
                        train_shard_idx = _flush_split_shards(train_buf, out_root / "train", train_shard_idx, train_manifest)
                        train_buf.clear()

            if train_buf:
                train_shard_idx = _flush_split_shards(train_buf, out_root / "train", train_shard_idx, train_manifest)
            if val_buf:
                val_shard_idx = _flush_split_shards(val_buf, out_root / "val", val_shard_idx, val_manifest)

            # Atomically commit pack completion & manifests so disconnect never loses progress
            _atomic_write_json(train_idx_path, train_manifest)
            _atomic_write_json(val_idx_path, val_manifest)
            completed_packs.append(pack_path.name)
            _atomic_write_json(state_path, completed_packs)
            packs_processed_now += 1
        finally:
            shutil.rmtree(pack_work, ignore_errors=True)

    return {
        "total_packs_found": len(pack_files),
        "completed_packs_total": len(completed_packs),
        "packs_processed_now": packs_processed_now,
        "songs_processed_now": songs_processed_now,
        "charts_processed_now": charts_processed_now,
        "train_charts_total": len(train_manifest),
        "val_charts_total": len(val_manifest),
        "audio_dim": pcfg.audio_dim,
        "audio_storage": audio_storage,
        "skip_reasons": dict(skip_reasons),
    }
