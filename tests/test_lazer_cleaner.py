from __future__ import annotations

import hashlib
import math
import shutil
import struct
import wave
from pathlib import Path

import torch

from liquid_mania.config import ProtocolConfig
from liquid_mania.data import CleanConfig, LiquidManiaDataset, clean_and_shard_4k
from liquid_mania.data.lazer_cleaner import (
    detect_tournament_trait,
    is_beajek_ln_pack,
    is_excluded_dan_or_practice,
)
from liquid_mania.protocol.audio_features import (
    AudioFeatureExtractor,
    decode_audio_ffmpeg,
    dequantize_audio_int8,
    quantize_audio_int8,
)


def _write_synthetic_wav(path: Path, duration_sec: float = 1.5, sr: int = 44100) -> None:
    n_samples = int(duration_sec * sr)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(n_samples):
            t = i / sr
            val = int(12000 * math.sin(2.0 * math.pi * 220.0 * t))
            frames.extend(struct.pack("<hh", val, -val))
        wf.writeframes(bytes(frames))


def _hash_store(files_dir: Path, content: bytes) -> tuple[str, str]:
    h = hashlib.sha256(content).hexdigest()
    rel = Path(h[0]) / h[:2] / h
    dst = files_dir / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(content)
    return h, str(rel)


def _make_osu_bytes(title: str, keycount: int = 4, ln_fraction: float = 0.0) -> bytes:
    lines = [
        "osu file format v14",
        "[General]",
        "AudioFilename: audio.wav",
        "Mode: 3",
        "[Metadata]",
        f"Title:{title}",
        "Artist:Test",
        "Creator:Test",
        f"Version:{keycount}K",
        "[Difficulty]",
        "HPDrainRate:8",
        f"CircleSize:{keycount}",
        "OverallDifficulty:8",
        "[TimingPoints]",
        "0,500,4,0,0,100,1,0",
        "[HitObjects]",
    ]
    n_notes = 12
    n_ln = int(round(n_notes * ln_fraction))
    for i in range(n_notes):
        lane = i % keycount
        x = int((lane + 0.5) * 512 / keycount)
        t = 100 + i * 120
        if i < n_ln:
            lines.append(f"{x},192,{t},128,0,{t + 60}:0:0:0:0:")
        else:
            lines.append(f"{x},192,{t},1,0,0:0:0:0:")
    return ("\n".join(lines) + "\n").encode("utf-8")


def test_ffmpeg_decodes_extensionless_blob_and_int8_quantization(tmp_path: Path) -> None:
    wav_path = tmp_path / "sample.wav"
    _write_synthetic_wav(wav_path, duration_sec=1.5, sr=44100)

    blob_path = tmp_path / "a1b2c3d4e5f6"
    shutil.copyfile(wav_path, blob_path)

    pcm = decode_audio_ffmpeg(blob_path, target_sr=24000)
    assert pcm.ndim == 2
    assert pcm.shape[0] == 1
    assert 35000 <= pcm.shape[1] <= 37000

    extractor = AudioFeatureExtractor(ProtocolConfig())
    feat = extractor.extract_from_file(blob_path, as_fp16=True)
    assert feat.dtype == torch.float16
    assert feat.shape[1] == 128
    assert torch.isfinite(feat).all()

    q_i8, scale, zero = quantize_audio_int8(feat)
    assert q_i8.dtype == torch.int8
    recon = dequantize_audio_int8(q_i8, scale, zero)
    f32 = feat.to(torch.float32)
    rel_err = (recon - f32).abs().mean() / f32.abs().mean().clamp(min=1e-4)
    assert rel_err.item() < 0.01

    fp16_bytes = feat.numel() * feat.element_size()
    i8_bytes = q_i8.numel() * q_i8.element_size() + scale.numel() * scale.element_size() * 2
    assert fp16_bytes / i8_bytes > 1.85


def test_pack_whitelist_dan_exclusion_and_tournament_regex() -> None:
    assert is_beajek_ln_pack("Beajek's LN Course", "Stage 3", "-Beajek-")
    assert not is_excluded_dan_or_practice("Beajek's LN Course", "Stage 3", "-Beajek-")

    assert not is_beajek_ln_pack("Beajek's Gamma Stamina Practice Pack 3", "200BPM", "-Beajek-")
    assert is_excluded_dan_or_practice("Beajek's Gamma Stamina Practice Pack 3", "200BPM", "-Beajek-")

    assert is_excluded_dan_or_practice("Dan ~ REFORM ~ JackMap Pack", "8th", "DDMythical")
    assert is_excluded_dan_or_practice("Magikarp1234's Delta Dan Practice Pack", "Delta", "Magikarp1234")

    assert detect_tournament_trait("4K Contest Tech Pack 1", "(MWC 4K 2025 RO32 RC6)", "AutotelicBrown")
    assert detect_tournament_trait("4K World Cup 2024", "Tiebreaker", "Various")
    assert not detect_tournament_trait("Technical Complexes Vol. 1", "Sunset Tea Cup [Sakura006]", "Sakura006")


def test_clean_and_shard_4k_v11_dual_sr_and_tiers(tmp_path: Path) -> None:
    lazer_dir = tmp_path / "lazer"
    files_dir = lazer_dir / "files"
    out_dir = tmp_path / "out_shards"

    wav1 = tmp_path / "s1.wav"
    wav2 = tmp_path / "s2.wav"
    _write_synthetic_wav(wav1, duration_sec=2.0, sr=24000)
    _write_synthetic_wav(wav2, duration_sec=2.2, sr=24000)

    a1_hash, a1_rel = _hash_store(files_dir, wav1.read_bytes())
    a2_hash, a2_rel = _hash_store(files_dir, wav2.read_bytes())

    o_ranked, o_ranked_rel = _hash_store(files_dir, _make_osu_bytes("Song1_Ranked", 4, ln_fraction=0.0))
    o_hi_rc, o_hi_rc_rel = _hash_store(files_dir, _make_osu_bytes("Song1_HighRC_Drop", 4, ln_fraction=0.0))
    o_hi_ln, o_hi_ln_rel = _hash_store(files_dir, _make_osu_bytes("Song2_HighLN_Keep", 4, ln_fraction=0.75))
    o_too_hi, o_too_hi_rel = _hash_store(files_dir, _make_osu_bytes("Song2_Over11_Drop", 4, ln_fraction=0.85))
    o_beajek_ln, o_beajek_ln_rel = _hash_store(files_dir, _make_osu_bytes("Beajek's LN Course", 4, ln_fraction=0.75))
    o_beajek_stam, o_beajek_stam_rel = _hash_store(files_dir, _make_osu_bytes("Beajek's Gamma Stamina Practice Pack 3", 4, ln_fraction=0.0))

    catalog = {
        "charts": [
            {
                "beatmapset_id": "100", "beatmap_id": "1001", "status": "ranked", "status_int": 1,
                "keycount": 4, "star_rating": 4.5, "length_ms": 2000.0,
                "title": "Song1", "version": "Ranked", "creator": "MapperA",
                "audio_hash": a1_hash, "osu_hash": o_ranked,
                "audio_rel_path": a1_rel, "osu_rel_path": o_ranked_rel, "files_exist": True,
            },
            {
                "beatmapset_id": "100", "beatmap_id": "1002", "status": "graveyard", "status_int": -2,
                "keycount": 4, "star_rating": 10.2, "length_ms": 2000.0,
                "title": "Song1", "version": "HighRC", "creator": "MapperA",
                "audio_hash": a1_hash, "osu_hash": o_hi_rc,
                "audio_rel_path": a1_rel, "osu_rel_path": o_hi_rc_rel, "files_exist": True,
            },
            {
                "beatmapset_id": "200", "beatmap_id": "2001", "status": "graveyard", "status_int": -2,
                "keycount": 4, "star_rating": 10.2, "length_ms": 2200.0,
                "title": "Song2", "version": "HighLN", "creator": "MapperB",
                "audio_hash": a2_hash, "osu_hash": o_hi_ln,
                "audio_rel_path": a2_rel, "osu_rel_path": o_hi_ln_rel, "files_exist": True,
            },
            {
                "beatmapset_id": "200", "beatmap_id": "2002", "status": "graveyard", "status_int": -2,
                "keycount": 4, "star_rating": 11.0, "length_ms": 2200.0,
                "title": "Song2", "version": "TooHardLN", "creator": "MapperB",
                "audio_hash": a2_hash, "osu_hash": o_too_hi,
                "audio_rel_path": a2_rel, "osu_rel_path": o_too_hi_rel, "files_exist": True,
            },
            {
                "beatmapset_id": "200", "beatmap_id": "2003", "status": "unsubmitted", "status_int": -3,
                "keycount": 4, "star_rating": 6.5, "length_ms": 2200.0,
                "title": "Beajek's LN Course", "version": "Stage 1", "creator": "-Beajek-",
                "audio_hash": a2_hash, "osu_hash": o_beajek_ln,
                "audio_rel_path": a2_rel, "osu_rel_path": o_beajek_ln_rel, "files_exist": True,
            },
            {
                "beatmapset_id": "200", "beatmap_id": "2004", "status": "graveyard", "status_int": -2,
                "keycount": 4, "star_rating": 6.5, "length_ms": 2200.0,
                "title": "Beajek's Gamma Stamina Practice Pack 3", "version": "200BPM", "creator": "-Beajek-",
                "audio_hash": a2_hash, "osu_hash": o_beajek_stam,
                "audio_rel_path": a2_rel, "osu_rel_path": o_beajek_stam_rel, "files_exist": True,
            },
        ]
    }

    cfg = CleanConfig(
        lazer_dir=lazer_dir,
        out_dir=out_dir,
        keycount=4,
        min_star_rating=2.5,
        max_star_rating=9.5,
        max_star_rating_high_ln=11.0,
        min_duration_sec=1.0,
        max_duration_sec=30.0,
        min_notes=5,
        songs_per_shard=4,
        val_ratio=0.5,
        seed=42,
        audio_storage="int8",
        use_mma=False,
        device="cpu",
    )

    rep = clean_and_shard_4k(cfg, catalog_data=catalog, dry_run=False)
    assert rep["kept_songs"] == 2
    assert rep["kept_charts"] == 3  # Ranked(4.5), HighLN(10.2), Beajek LN(6.5)
    assert rep["skip_reasons"]["excluded_dan_or_practice"] == 1
    assert rep["skip_reasons"]["filtered_star_rating"] == 1
    assert rep["skip_reasons"]["filtered_high_sr_non_ln"] == 1

    train_ds = LiquidManiaDataset(out_dir / "train", keycount_filter=4, cond_dropout_prob=0.2)
    val_ds = LiquidManiaDataset(out_dir / "val", keycount_filter=4)
    assert len(train_ds) + len(val_ds) == 3

    core_train = LiquidManiaDataset(out_dir / "train", keycount_filter=4, tier_filter="core")
    core_val = LiquidManiaDataset(out_dir / "val", keycount_filter=4, tier_filter="core")
    assert len(core_train) + len(core_val) == 2  # Ranked + Beajek LN are core; HighLN graveyard is extended

    sample = train_ds[0]
    assert sample["audio_feat"].dtype == torch.float32
    assert sample["audio_feat"].shape[-1] == 128
    assert sample["cond_vec"].shape == (57,)
