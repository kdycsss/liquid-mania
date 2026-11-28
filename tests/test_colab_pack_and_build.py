from __future__ import annotations

import hashlib
import math
import struct
import tarfile
import wave
from pathlib import Path

import torch

from liquid_mania.data import (
    LiquidManiaDataset,
    PackConfig,
    build_shards_from_packs,
    pack_lazer_for_colab,
)
from liquid_mania.protocol.audio_features import STEM_NAMES, decode_audio_ffmpeg


def _write_wav(path: Path, duration_sec: float = 1.6, sr: int = 24000) -> None:
    n = int(duration_sec * sr)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        data = b"".join(
            struct.pack("<h", int(10000 * math.sin(2.0 * math.pi * 220.0 * i / sr)))
            for i in range(n)
        )
        wf.writeframes(data)


def _store_blob(files_dir: Path, payload: bytes) -> tuple[str, str]:
    h = hashlib.sha256(payload).hexdigest()
    rel = Path(h[0]) / h[:2] / h
    dst = files_dir / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(payload)
    return h, str(rel)


def _osu_bytes(title: str) -> bytes:
    lines = [
        "osu file format v14",
        "[General]",
        "AudioFilename: song.wav",
        "Mode: 3",
        "[Metadata]",
        f"Title:{title}",
        "Artist:Test",
        "Creator:Mapper",
        "Version:4K",
        "[Difficulty]",
        "HPDrainRate:8",
        "CircleSize:4",
        "OverallDifficulty:8",
        "[TimingPoints]",
        "0,500,4,0,0,100,1,0",
        "[HitObjects]",
    ]
    for i in range(12):
        lane = i % 4
        x = int((lane + 0.5) * 512 / 4)
        lines.append(f"{x},192,{100 + i * 100},1,0,0:0:0:0:")
    return ("\n".join(lines) + "\n").encode("utf-8")


def test_pack_for_colab_core_first_and_resumable_4stem_build(tmp_path: Path) -> None:
    lazer_dir = tmp_path / "lazer"
    files_dir = lazer_dir / "files"
    packs_dir = tmp_path / "packs"
    shards_dir = tmp_path / "shards"
    work_dir = tmp_path / "work"

    # Build 3 songs (2 core: ranked + loved, 1 extended: graveyard)
    # Give them distinct song hashes so ordering can be verified
    songs_spec = [
        ("ext_graveyard", "graveyard", -2, 5.0),
        ("core_ranked", "ranked", 1, 4.5),
        ("core_loved", "loved", 4, 6.0),
    ]
    charts = []
    mma_mock = {}
    for idx, (name, status, st_int, sr) in enumerate(songs_spec):
        wav_p = tmp_path / f"{name}.wav"
        _write_wav(wav_p, duration_sec=1.6 + idx * 0.1, sr=24000)
        a_hash, a_rel = _store_blob(files_dir, wav_p.read_bytes())
        o_hash, o_rel = _store_blob(files_dir, _osu_bytes(name))
        bid = str(9000 + idx)
        charts.append(
            {
                "beatmapset_id": str(500 + idx),
                "beatmap_id": bid,
                "status": status,
                "status_int": st_int,
                "keycount": 4,
                "star_rating": sr,
                "length_ms": 1600.0 + idx * 100.0,
                "title": name,
                "version": "4K",
                "creator": "Tester",
                "audio_hash": a_hash,
                "osu_hash": o_hash,
                "audio_rel_path": a_rel,
                "osu_rel_path": o_rel,
                "files_exist": True,
            }
        )
        mma_mock[bid] = {
            "beatmap_id": bid,
            "ok": True,
            "dan_label": "Reform 5 mid",
            "dan_numeric": 5.0,
            "dan_is_ln": False,
            "mode_tag": "RC",
            "ln_ratio": 0.0,
            "sv_amount": 0.0,
            "is_vibro": False,
            "core_6d": {"Stream": 0.5, "Chordstream": 0.5},
            "subtype_28d": {"Jumpstream": 0.7, "Rolls": 0.3},
        }

    catalog = {"charts": charts}
    cfg = PackConfig(
        lazer_dir=lazer_dir,
        out_dir=packs_dir,
        max_pack_gb=0.00005,  # ~50 KB -> forces 1 song per pack (3 packs)
        min_duration_sec=1.0,
        max_duration_sec=30.0,
        min_notes=5,
        val_ratio=0.34,
        seed=42,
        use_mma=False,
    )
    pack_summary = pack_lazer_for_colab(cfg, catalog_data=catalog, mma_metrics_map=mma_mock)
    assert pack_summary["packed_songs"] == 3
    assert pack_summary["core_songs"] == 2
    assert pack_summary["extended_songs"] == 1
    assert pack_summary["num_packs"] == 3

    # Verify core songs come BEFORE extended songs in pack_000..pack_002
    assert pack_summary["packs"][0]["core_songs"] == 1
    assert pack_summary["packs"][1]["core_songs"] == 1
    assert pack_summary["packs"][2]["core_songs"] == 0
    with tarfile.open(packs_dir / "pack_000.tar", "r") as tar:
        names = tar.getnames()
        assert "pack_manifest.json" in names

    def fake_stems_fn(audio_path: Path):
        wav = decode_audio_ffmpeg(audio_path, target_sr=24000)
        return {name: wav.clone() for name in STEM_NAMES}, 24000

    build_rep_1 = build_shards_from_packs(
        packs_dir=packs_dir,
        out_dir=shards_dir,
        work_dir=work_dir,
        use_stems=True,
        audio_storage="int8",
        songs_per_shard=4,
        device="cpu",
        custom_stems_fn=fake_stems_fn,
    )
    assert build_rep_1["packs_processed_now"] == 3
    assert build_rep_1["songs_processed_now"] == 3
    assert build_rep_1["charts_processed_now"] == 3
    assert build_rep_1["audio_dim"] == 192
    assert not list(work_dir.glob("*"))  # work_dir cleaned up

    # Re-run must be 100% idempotent (0 packs reprocessed)
    build_rep_2 = build_shards_from_packs(
        packs_dir=packs_dir,
        out_dir=shards_dir,
        work_dir=work_dir,
        use_stems=True,
        audio_storage="int8",
        songs_per_shard=4,
        device="cpu",
        custom_stems_fn=fake_stems_fn,
    )
    assert build_rep_2["packs_processed_now"] == 0
    assert build_rep_2["train_charts_total"] + build_rep_2["val_charts_total"] == 3

    train_ds = LiquidManiaDataset(shards_dir / "train", keycount_filter=4)
    val_ds = LiquidManiaDataset(shards_dir / "val", keycount_filter=4)
    assert len(train_ds) + len(val_ds) == 3

    core_all = len(LiquidManiaDataset(shards_dir / "train", keycount_filter=4, tier_filter="core")) + len(
        LiquidManiaDataset(shards_dir / "val", keycount_filter=4, tier_filter="core")
    )
    assert core_all == 2

    sample = train_ds[0]
    assert sample["audio_feat"].shape[-1] == 192
    assert sample["cond_vec"].shape == (57,)
    assert sample["cond_vec"][4].item() == 1.0  # has_dan from MMA mock

    # Verify sidecar supplement mode (only_packs + shard_start_idx + index_suffix) merges cleanly
    supp_out = tmp_path / "shards_supp_merged"
    build_rep_supp = build_shards_from_packs(
        packs_dir=packs_dir,
        out_dir=supp_out,
        work_dir=work_dir,
        use_stems=True,
        audio_storage="int8",
        songs_per_shard=4,
        device="cpu",
        custom_stems_fn=fake_stems_fn,
        only_packs=["pack_002.tar"],
        shard_start_idx=1000,
        index_suffix="supp",
    )
    assert build_rep_supp["packs_processed_now"] == 1
    assert (supp_out / "completed_packs_supp.json").exists()
    train_or_val = (supp_out / "train" / "shard_1000.pt").exists() or (supp_out / "val" / "shard_1000.pt").exists()
    assert train_or_val
    # Running again without only_packs skips pack_002.tar automatically via completed_packs_supp.json
    build_rep_rest = build_shards_from_packs(
        packs_dir=packs_dir,
        out_dir=supp_out,
        work_dir=work_dir,
        use_stems=True,
        audio_storage="int8",
        songs_per_shard=4,
        device="cpu",
        custom_stems_fn=fake_stems_fn,
    )
    assert build_rep_rest["packs_processed_now"] == 2
    merged_total = len(LiquidManiaDataset(supp_out / "train", keycount_filter=4)) + len(
        LiquidManiaDataset(supp_out / "val", keycount_filter=4)
    )
    assert merged_total == 3
