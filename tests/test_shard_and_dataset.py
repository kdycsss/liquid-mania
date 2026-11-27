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
