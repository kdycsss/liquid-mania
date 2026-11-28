from __future__ import annotations

import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from liquid_mania.config import ModelConfig, ProjectConfig, ProtocolConfig, TrainConfig
from liquid_mania.data import LiquidManiaDataset, collate_mania_batch, write_song_shards
from liquid_mania.model import HybridLiquidManiaNet
from liquid_mania.protocol import AudioFeatureExtractor, beatmap_to_events, parse_osu_text
from liquid_mania.training import Trainer


def _synthetic_waveform(duration_sec: float = 2.0, sr: int = 44100) -> torch.Tensor:
    t = torch.linspace(0.0, duration_sec, int(duration_sec * sr))
    left = 0.4 * torch.sin(2 * math.pi * 220.0 * t)
    right = 0.4 * torch.sin(2 * math.pi * 440.0 * t)
    # Add transient clicks every 0.25s
    for k in range(int(duration_sec * 4)):
        idx = int((k * 0.25) * sr)
        if idx + 20 < left.shape[0]:
            left[idx : idx + 20] += 0.8
            right[idx : idx + 20] += 0.8
    return torch.stack([left, right], dim=0)


def test_audio_extractor_shard_roundtrip_and_overfit(tmp_path: Path) -> None:
    pcfg = ProtocolConfig()
    extractor = AudioFeatureExtractor(pcfg)
    wav = _synthetic_waveform(duration_sec=2.0, sr=44100)
    feat = extractor.extract_from_tensor(wav, orig_sample_rate=44100, as_fp16=True)

    assert feat.dtype == torch.float16
    assert feat.ndim == 2
    assert feat.shape[1] == 128
    assert 195 <= feat.shape[0] <= 205
    assert torch.isfinite(feat).all()

    osu_text = """osu file format v14
[General]
AudioFilename: synth.wav
Mode: 3
[Metadata]
Title:Synth
Artist:Test
Creator:Test
Version:4K
[Difficulty]
HPDrainRate:8
CircleSize:4
OverallDifficulty:8
[TimingPoints]
0,500,4,0,0,100,1,0
[HitObjects]
64,192,250,1,0,0:0:0:0:
192,192,500,128,0,750:0:0:0:0:
320,192,750,1,0,0:0:0:0:
448,192,1000,1,0,0:0:0:0:
64,192,1250,1,0,0:0:0:0:
192,192,1500,1,0,0:0:0:0:
"""
    bmap = parse_osu_text(osu_text)
    seq, dense, cond = beatmap_to_events(bmap, num_frames=feat.shape[0], cfg=pcfg)

    songs = [
        {
            "song_id": f"song_{i}",
            "audio_feat": feat,
            "duration_ms": feat.shape[0] * 10,
            "charts": [
                {
                    "beatmap_id": f"map_{i}",
                    "keycount": 4,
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
                }
            ],
        }
        for i in range(4)
    ]

    shard_dir = tmp_path / "shards"
    write_song_shards(songs, shard_dir, songs_per_shard=2)

    ds = LiquidManiaDataset(shard_dir, keycount_filter=4, mirror_prob=0.5)
    assert len(ds) == 4
    loader = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=collate_mania_batch)

    mcfg = ModelConfig(
        d_cond=32,
        d_model=64,
        n_conv_layers=2,
        conv_dilations=[1, 2],
        downsample_factor=8,
        n_gqa_layers=1,
        n_heads=4,
        n_kv_heads=2,
        d_cfc=64,
        cfc_layers=1,
        lookahead_offsets=[0, 4],
        motif_top_k=2,
        motif_min_gap=2,
        d_lane_ar=32,
        dropout=0.0,
    )
    tcfg = TrainConfig(epochs=6, batch_size=2, grad_accum_steps=1, lr=3e-3, warmup_steps=1, amp_dtype="fp32")
    cfg = ProjectConfig(protocol=pcfg, model=mcfg, train=tcfg)
    model = HybridLiquidManiaNet(pcfg, mcfg)

    trainer = Trainer(model, cfg, output_dir=tmp_path / "ckpts", device="cpu")
    history = trainer.fit(loader, val_loader=loader, epochs=6)
    assert len(history) == 6
    assert history[-1]["train_loss_total"] < history[0]["train_loss_total"]
    assert (tmp_path / "ckpts" / "best.pt").exists()
    assert (tmp_path / "ckpts" / "last.pt").exists()


def test_time_stretch_clamped_max_frames_alignment(tmp_path: Path, monkeypatch) -> None:
    ds = LiquidManiaDataset.__new__(LiquidManiaDataset)
    ds.max_frames = 1800

    old_t = 1700
    audio_feat = torch.randn(old_t, 128)
    onset_target = torch.zeros(old_t)
    peak_src = 1500
    onset_target[peak_src - 2 : peak_src + 3] = torch.tensor([0.2, 0.7, 1.0, 0.7, 0.2])
    density_target = onset_target.clone()
    sv_target = torch.zeros(old_t)
    beat_target = torch.zeros(old_t)
    downbeat_target = torch.zeros(old_t)
    local_diff_target = torch.ones(old_t) * 0.5
    frame_idx = torch.tensor([peak_src], dtype=torch.long)
    dt_sec = torch.tensor([0.2], dtype=torch.float32)
    ln_held_sec = torch.tensor([[0.1, 0.0, 0.0, 0.0]], dtype=torch.float32)
    cond_vec = torch.zeros(57, dtype=torch.float32)
    cond_vec[0] = 0.6
    cond_vec[1] = 1.0
    cond_vec[50] = 0.5
    cond_vec[52] = 1.0

    # Force rate=0.90 so round(1700 / 0.90)=1889 clamps to max_frames=1800
    monkeypatch.setattr(torch.Tensor, "uniform_", lambda self, a, b: self.fill_(0.90))
    (
        audio_rs,
        onset_rs,
        _,
        _,
        _,
        _,
        _,
        frame_rs,
        dt_sec_rs,
        _,
        cond_rs,
    ) = ds._apply_time_stretch(
        audio_feat=audio_feat,
        onset_target=onset_target,
        density_target=density_target,
        sv_target=sv_target,
        beat_target=beat_target,
        downbeat_target=downbeat_target,
        local_diff_target=local_diff_target,
        frame_idx=frame_idx,
        dt_sec=dt_sec,
        ln_held_sec=ln_held_sec,
        cond_vec=cond_vec,
    )

    assert audio_rs.shape[0] == 1800
    eff_rate = 1700.0 / 1800.0
    expected_frame = int(round(peak_src / eff_rate))  # 1588, NOT 1667
    assert int(frame_rs[0].item()) == expected_frame
    onset_peak_frame = int(onset_rs.argmax().item())
    assert abs(onset_peak_frame - int(frame_rs[0].item())) <= 1
    assert abs(float(dt_sec_rs[0].item()) - (0.2 / eff_rate)) < 1e-4
    assert abs(float(cond_rs[50].item()) - (0.5 * eff_rate)) < 1e-4


def test_load_shard_index_int8_without_index_json(tmp_path: Path) -> None:
    from liquid_mania.data.shard_io import load_shard_index
    from liquid_mania.protocol.audio_features import quantize_audio_int8

    feat = torch.randn(200, 192, dtype=torch.float16)
    q_i8, scale_fp16, zero_fp16 = quantize_audio_int8(feat)
    shard_data = [
        {
            "song_id": "s0",
            "audio_feat_i8": q_i8,
            "audio_scale": scale_fp16,
            "audio_zero": zero_fp16,
            "charts": [
                {
                    "beatmap_id": "m0",
                    "keycount": 4,
                    "tier": "extended",
                    "timestamps_ms": torch.tensor([100, 200], dtype=torch.int32),
                }
            ],
        }
    ]
    torch.save(shard_data, tmp_path / "shard_0000.pt")
    manifest = load_shard_index(tmp_path)
    assert len(manifest) == 1
    assert manifest[0]["num_frames"] == 200
    assert manifest[0]["tier"] == "extended"


def test_load_shard_index_merges_supplement_index_files(tmp_path: Path) -> None:
    import json
    from liquid_mania.data.shard_io import load_shard_index

    main_entries = [
        {"shard": "shard_0000.pt", "song_offset": 0, "chart_offset": 0, "keycount": 4, "num_frames": 100, "num_events": 10}
    ]
    supp_entries = [
        # Duplicate entry should be deduplicated cleanly
        {"shard": "shard_0000.pt", "song_offset": 0, "chart_offset": 0, "keycount": 4, "num_frames": 100, "num_events": 10},
        {"shard": "shard_1000.pt", "song_offset": 0, "chart_offset": 0, "keycount": 4, "num_frames": 150, "num_events": 20},
    ]
    (tmp_path / "index.json").write_text(json.dumps(main_entries), encoding="utf-8")
    (tmp_path / "index_supp.json").write_text(json.dumps(supp_entries), encoding="utf-8")

    merged = load_shard_index(tmp_path)
    assert len(merged) == 2
    assert {m["shard"] for m in merged} == {"shard_0000.pt", "shard_1000.pt"}
