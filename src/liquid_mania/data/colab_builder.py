"""Resumable Colab shard builder: unpacks raw .tar packs, runs Demucs 4-stem extraction, and writes int8 shards."""

from __future__ import annotations

import json
import os
import shutil
import tarfile
import time
import traceback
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


def _next_shard_idx(manifest: list[dict[str, Any]], split_dir: Path | None = None) -> int:
    max_idx = -1
    for item in manifest:
        name = str(item.get("shard", ""))
        if name.startswith("shard_") and name.endswith(".pt"):
            try:
                idx = int(name[len("shard_") : -len(".pt")])
                max_idx = max(max_idx, idx)
            except ValueError:
                pass
    if split_dir is not None and split_dir.exists():
        for shard_file in split_dir.glob("shard_*.pt"):
            name = shard_file.name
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
    max_events: int = 7500,
    device: str = "auto",
    stem_separator: DemucsStemSeparator | None = None,
    custom_stems_fn: Callable[[Path], tuple[dict[str, torch.Tensor], int]] | None = None,
    only_packs: list[str] | None = None,
    shard_start_idx: int = 0,
    index_suffix: str = "",
    demucs_batch_size: int = 4,
) -> dict[str, Any]:
    """Process uploaded .tar packs into train/val shards with pack-level resumability."""
    packs_root = Path(packs_dir)
    out_root = Path(out_dir)
    work_root = Path(work_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "train").mkdir(parents=True, exist_ok=True)
    (out_root / "val").mkdir(parents=True, exist_ok=True)

    clean_suffix = index_suffix.strip().lstrip("_")
    suffix_part = f"_{clean_suffix}" if clean_suffix else ""
    state_path = out_root / f"completed_packs{suffix_part}.json"
    completed_packs: list[str] = (
        json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else []
    )
    # Respect completion markers from both main and sidecar runs (e.g. Colab + local)
    completed_set: set[str] = set(completed_packs)
    for cp_file in sorted(out_root.glob("completed_packs*.json")):
        try:
            for item in json.loads(cp_file.read_text(encoding="utf-8")):
                completed_set.add(str(item))
        except Exception:
            pass

    train_idx_path = out_root / "train" / f"index{suffix_part}.json"
    val_idx_path = out_root / "val" / f"index{suffix_part}.json"
    train_manifest: list[dict[str, Any]] = (
        json.loads(train_idx_path.read_text(encoding="utf-8")) if train_idx_path.exists() else []
    )
    val_manifest: list[dict[str, Any]] = (
        json.loads(val_idx_path.read_text(encoding="utf-8")) if val_idx_path.exists() else []
    )

    train_shard_idx = max(int(shard_start_idx), _next_shard_idx(train_manifest, out_root / "train"))
    val_shard_idx = max(int(shard_start_idx), _next_shard_idx(val_manifest, out_root / "val"))
    only_set = set(only_packs) if only_packs else None

    pcfg = ProtocolConfig(use_stems=use_stems, audio_dim=(192 if use_stems else 128))
    eff_device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    extractor = AudioFeatureExtractor(pcfg).to(eff_device).eval()

    skip_reasons: dict[str, int] = defaultdict(int)
    packs_processed_now = 0
    songs_processed_now = 0
    charts_processed_now = 0
    printed_errors = 0

    def _list_packs() -> list[Path]:
        all_p = sorted(packs_root.glob("pack_*.tar"))
        return [p for p in all_p if only_set is None or p.name in only_set]

    initial_packs = _list_packs()
    initial_pending = [p for p in initial_packs if p.name not in completed_set]
    print(
        f"[Stage 1] Found {len(initial_packs)} packs ({len(initial_pending)} pending) | "
        f"device={eff_device} | use_stems={use_stems} | storage={audio_storage} | "
        f"demucs_batch={demucs_batch_size} | suffix={clean_suffix or 'default'}",
        flush=True,
    )

    while True:
        pack_files = _list_packs()
        pending_packs = [p for p in pack_files if p.name not in completed_set]
        if not pending_packs:
            break

        if use_stems and custom_stems_fn is None and stem_separator is None:
            print(f"[Stage 1] Loading Demucs htdemucs onto {eff_device}...", flush=True)
            stem_separator = DemucsStemSeparator(device=eff_device)

        pack_path = pending_packs[0]
        pack_work = work_root / pack_path.stem
        local_tar = work_root / pack_path.name
        if pack_work.exists():
            shutil.rmtree(pack_work, ignore_errors=True)
        if local_tar.exists():
            local_tar.unlink(missing_ok=True)
        work_root.mkdir(parents=True, exist_ok=True)
        pack_work.mkdir(parents=True, exist_ok=True)

        try:
            t_copy = time.monotonic()
            shutil.copy2(pack_path, local_tar)
            with tarfile.open(local_tar, "r") as tar:
                tar.extractall(pack_work, filter="data")
            local_tar.unlink(missing_ok=True)

            manifest = json.loads((pack_work / "pack_manifest.json").read_text(encoding="utf-8"))
            songs = manifest.get("songs", [])
            # Sort by audio file size so songs in a Demucs batch have similar lengths
            songs.sort(
                key=lambda s: (pack_work / s["audio_arcname"]).stat().st_size
                if (pack_work / s["audio_arcname"]).exists()
                else 0
            )
            print(
                f"[{pack_path.name}] Unpacked {len(songs)} songs in {time.monotonic() - t_copy:.1f}s",
                flush=True,
            )

            train_buf: list[dict[str, Any]] = []
            val_buf: list[dict[str, Any]] = []
            t_pack = time.monotonic()
            pack_ok_songs = 0
            consecutive_audio_errors = 0
            batch_sz = (
                max(1, int(demucs_batch_size))
                if (use_stems and custom_stems_fn is None and stem_separator is not None)
                else 1
            )

            pbar = tqdm(total=len(songs), desc=f"{pack_path.name}", leave=False)
            try:
                for b_start in range(0, len(songs), batch_sz):
                    song_chunk = songs[b_start : b_start + batch_sz]
                    chunk_feats: list[torch.Tensor | None] = [None] * len(song_chunk)

                    if batch_sz > 1 and len(song_chunk) > 1 and stem_separator is not None:
                        try:
                            chunk_paths = [pack_work / se["audio_arcname"] for se in song_chunk]
                            sep_results = stem_separator.separate_batch(chunk_paths)
                            for c_idx, (wav_i, stems_i, sr_i) in enumerate(sep_results):
                                chunk_feats[c_idx] = extractor.extract_from_waveform_and_stems(
                                    wav_i,
                                    orig_sample_rate=sr_i,
                                    stems=stems_i,
                                    stem_sample_rate=sr_i,
                                    as_fp16=True,
                                ).cpu()
                        except Exception as batch_exc:
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                            print(
                                f"[WARN] Batch Demucs failed ({batch_exc}); falling back to per-song extraction for chunk.",
                                flush=True,
                            )
                            chunk_feats = [None] * len(song_chunk)

                    for c_idx, song_entry in enumerate(song_chunk):
                        song_num = b_start + c_idx + 1
                        pbar.update(1)
                        audio_path = pack_work / song_entry["audio_arcname"]
                        try:
                            if chunk_feats[c_idx] is not None:
                                audio_fp16 = chunk_feats[c_idx]
                            elif use_stems and custom_stems_fn is not None:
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
                            assert audio_fp16 is not None
                        except Exception as exc:
                            n_ch = len(song_entry.get("charts", []))
                            skip_reasons["audio_or_stem_error"] += n_ch
                            consecutive_audio_errors += 1
                            if printed_errors < 5:
                                print(
                                    f"[ERROR] song={song_entry.get('song_id')}: {exc}\n{traceback.format_exc()}",
                                    flush=True,
                                )
                                printed_errors += 1
                            if pack_ok_songs == 0 and consecutive_audio_errors >= 10:
                                raise RuntimeError(
                                    f"Aborting: first {consecutive_audio_errors} consecutive songs failed "
                                    f"audio/stem extraction. Last error: {exc}"
                                ) from exc
                            continue

                        consecutive_audio_errors = 0
                        pack_ok_songs += 1
                        if song_num == 1 or song_num % 10 == 0 or song_num == len(songs):
                            elapsed = max(1e-3, time.monotonic() - t_pack)
                            rate = song_num / elapsed
                            print(
                                f"[{pack_path.name}] {song_num}/{len(songs)} songs | ok={pack_ok_songs} | "
                                f"{rate:.2f} songs/s | elapsed={elapsed:.1f}s",
                                flush=True,
                            )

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
                                    "osu_hash": str(ch.get("osu_hash", "")),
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
                                print(f"[FLUSH] split=val total_charts={len(val_manifest)} next_shard={val_shard_idx}", flush=True)
                                val_buf.clear()
                        else:
                            train_buf.append(song_record)
                            if len(train_buf) >= songs_per_shard:
                                train_shard_idx = _flush_split_shards(train_buf, out_root / "train", train_shard_idx, train_manifest)
                                print(f"[FLUSH] split=train total_charts={len(train_manifest)} next_shard={train_shard_idx}", flush=True)
                                train_buf.clear()
            finally:
                pbar.close()

            if train_buf:
                train_shard_idx = _flush_split_shards(train_buf, out_root / "train", train_shard_idx, train_manifest)
                print(f"[FLUSH] split=train total_charts={len(train_manifest)} next_shard={train_shard_idx}", flush=True)
            if val_buf:
                val_shard_idx = _flush_split_shards(val_buf, out_root / "val", val_shard_idx, val_manifest)
                print(f"[FLUSH] split=val total_charts={len(val_manifest)} next_shard={val_shard_idx}", flush=True)

            if songs and pack_ok_songs == 0:
                raise RuntimeError(f"Aborting: 0/{len(songs)} songs succeeded in {pack_path.name}")

            # Atomically commit pack completion & manifests so disconnect never loses progress
            _atomic_write_json(train_idx_path, train_manifest)
            _atomic_write_json(val_idx_path, val_manifest)
            completed_packs.append(pack_path.name)
            completed_set.add(pack_path.name)
            _atomic_write_json(state_path, completed_packs)
            packs_processed_now += 1
            print(f"[DONE] {pack_path.name} committed ({len(completed_packs)}/{len(pack_files)} packs done)", flush=True)
        finally:
            local_tar.unlink(missing_ok=True)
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
