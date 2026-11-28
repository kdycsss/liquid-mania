from __future__ import annotations

import math
import wave
import struct
from pathlib import Path

import pytest
import torch

from liquid_mania.config import ModelConfig, ProjectConfig, ProtocolConfig, TrainConfig, load_yaml_config
from liquid_mania.data import LengthBucketBatchSampler, LiquidManiaDataset, collate_mania_batch, write_song_shards
from liquid_mania.model import HybridLiquidManiaNet
from liquid_mania.protocol import (
    AudioFeatureExtractor,
    beatmap_to_events,
    build_condition_vector,
    compute_legality_mask,
    parse_osu_text,
)
from liquid_mania.protocol.audio_features import STEM_NAMES
from liquid_mania.training import ModelEMA, Trainer, masked_label_smoothed_ce


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_masked_label_smoothed_ce_zero_nans_and_legal_only(dtype: torch.dtype) -> None:
    logits = torch.randn(8, 4, dtype=dtype, requires_grad=True)
    active = torch.tensor([0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0])
    legal_mask = compute_legality_mask(active)
    targets = torch.tensor([1, 2, 3, 0, 1, 3, 2, 0], dtype=torch.long)
    weights = torch.tensor([0.35, 1.0, 1.15, 1.35], dtype=dtype)

    from liquid_mania.protocol import apply_legality_mask

    masked = apply_legality_mask(logits, active)
    loss = masked_label_smoothed_ce(masked, targets, legal_mask, weights, label_smoothing=0.08)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    # Illegal positions must receive ~0 gradient
    assert logits.grad[~legal_mask].abs().max().item() < 1e-4


def test_dataset_augmentations_and_time_stretch_drops_dan(tmp_path: Path) -> None:
    pcfg = ProtocolConfig()
    extractor = AudioFeatureExtractor(pcfg)
    sr = 24000
    t = torch.linspace(0.0, 2.0, 2 * sr)
    wav = 0.5 * torch.sin(2.0 * math.pi * 220.0 * t).unsqueeze(0)
    feat = extractor.extract_from_tensor(wav, sr, as_fp16=True)

    osu_text = """osu file format v14
[General]
AudioFilename: synth.wav
Mode: 3
[Metadata]
Title:Aug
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
320,192,1000,1,0,0:0:0:0:
448,192,1250,1,0,0:0:0:0:
"""
    bmap = parse_osu_text(osu_text)
    mma = {"ok": True, "dan_numeric": 7.5, "dan_is_ln": False, "ln_ratio": 0.25, "mode_tag": "Mix"}
    seq, dense, cond = beatmap_to_events(bmap, num_frames=feat.shape[0], cfg=pcfg, mma_metrics=mma)
    assert cond.vector[4].item() == 1.0  # has_dan == 1

    songs = [
        {
            "song_id": "aug_song",
            "audio_feat": feat,
            "duration_ms": feat.shape[0] * 10,
            "charts": [
                {
                    "beatmap_id": "aug_map",
                    "keycount": 4,
                    "tier": "core",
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
            ],
        }
    ]
    shard_dir = tmp_path / "shards"
    write_song_shards(songs, shard_dir, songs_per_shard=4)

    ds = LiquidManiaDataset(
        shard_dir,
        keycount_filter=4,
        frame_jitter_prob=1.0,
        spec_augment_prob=1.0,
        time_stretch_prob=1.0,
    )
    sample = ds[0]
    assert torch.isfinite(sample["audio_feat"]).all()
    assert sample["cond_vec"][4].item() == 0.0  # has_dan cleared after time-stretch


def test_ema_scheduled_sampling_and_4stem_192d_model(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    stems_cfg = load_yaml_config(root / "configs" / "model_4k_stems.yaml")
    assert stems_cfg.protocol.use_stems is True
    assert stems_cfg.protocol.audio_dim == 192

    # Build synthetic wav and 4 synthetic stem waveforms
    wav_path = tmp_path / "mix.wav"
    sr = 24000
    n_samples = int(1.5 * sr)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = b"".join(struct.pack("<h", int(8000 * math.sin(2 * math.pi * 220 * i / sr))) for i in range(n_samples))
        wf.writeframes(frames)

    stems = {name: torch.randn(1, n_samples) for name in STEM_NAMES}
    extractor = AudioFeatureExtractor(stems_cfg.protocol)
    feat_192 = extractor.extract_from_file(wav_path, as_fp16=False, stems=stems)
    assert feat_192.shape[1] == 192
    assert torch.isfinite(feat_192).all()

    small_mcfg = ModelConfig(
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
    tcfg = TrainConfig(
        epochs=2,
        batch_size=2,
        grad_accum_steps=1,
        lr=2e-3,
        warmup_steps=1,
        amp_dtype="fp32",
        ema_decay=0.95,
        scheduled_sampling_prob=0.5,
    )
    proj_cfg = ProjectConfig(protocol=stems_cfg.protocol, model=small_mcfg, train=tcfg)
    model = HybridLiquidManiaNet(stems_cfg.protocol, small_mcfg)

    t_len = feat_192.shape[0]
    n_ev = 8
    cond = build_condition_vector(keycount=4, star_rating=5.0)
    batch = {
        "audio_feat": feat_192.unsqueeze(0).expand(2, -1, -1).clone(),
        "frame_mask": torch.ones(2, t_len, dtype=torch.bool),
        "onset_target": torch.rand(2, t_len),
        "density_target": torch.rand(2, t_len),
        "sv_target": torch.zeros(2, t_len),
        "beat_target": torch.rand(2, t_len),
        "downbeat_target": torch.rand(2, t_len),
        "local_diff_target": torch.rand(2, t_len),
        "cond_vec": cond.vector.unsqueeze(0).expand(2, -1).clone(),
        "keycount": torch.tensor([4, 4], dtype=torch.long),
        "frame_idx": torch.linspace(5, t_len - 10, n_ev).long().unsqueeze(0).expand(2, -1),
        "dt_sec": torch.full((2, n_ev), 0.1),
        "dt_beats": torch.full((2, n_ev), 0.2),
        "lane_states": torch.randint(0, 3, (2, n_ev, 4)),
        "active_ln_mask": torch.zeros(2, n_ev, 4),
        "ln_held_sec": torch.zeros(2, n_ev, 4),
        "event_mask": torch.ones(2, n_ev, dtype=torch.bool),
    }

    trainer = Trainer(model, proj_cfg, output_dir=tmp_path / "ema_ckpts", device="cpu")
    assert isinstance(trainer.ema, ModelEMA)
    # Single-batch loader simulation
    loader = [batch]
    hist = trainer.fit(loader, val_loader=loader, epochs=2)
    assert len(hist) == 2
    assert "val_loss_onset_count" in hist[0]
    ckpt_path = tmp_path / "ema_ckpts" / "last.pt"
    assert ckpt_path.exists()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert "ema_state" in ckpt
    assert trainer.load_checkpoint(ckpt_path) == 2


def test_length_bucket_batch_sampler_coverage_and_padding_reduction() -> None:
    from torch.utils.data import DataLoader, Subset

    class _DummyEntriesDS:
        def __init__(self, lengths: list[int]) -> None:
            self.entries = [{"num_events": n} for n in lengths]

        def __len__(self) -> int:
            return len(self.entries)

        def __getitem__(self, idx: int) -> int:
            return int(self.entries[idx]["num_events"])

    lengths = [80 + (i * 53) % 2400 for i in range(95)]
    base_ds = _DummyEntriesDS(lengths)
    sub_ds = Subset(base_ds, list(range(10, 90)))

    sampler = LengthBucketBatchSampler.from_dataset(sub_ds, batch_size=8, shuffle=True, noise_ratio=0.15, seed=7)
    ep1 = list(sampler)
    ep2 = list(sampler)

    flat1 = [i for b in ep1 for i in b]
    flat2 = [i for b in ep2 for i in b]
    assert sorted(flat1) == list(range(len(sub_ds)))
    assert sorted(flat2) == list(range(len(sub_ds)))
    assert ep1 != ep2  # batch composition & order vary across epochs

    # Verify padding cost is substantially smaller than max length * total items
    sub_lengths = [lengths[i] for i in sub_ds.indices]
    bucketed_padded = sum(max(sub_lengths[i] for i in b) * len(b) for b in ep1)
    naive_max_padded = max(sub_lengths) * len(sub_ds)
    assert bucketed_padded < 0.72 * naive_max_padded

    loader = DataLoader(sub_ds, batch_sampler=sampler, collate_fn=lambda xs: xs)
    loaded = [v for batch in loader for v in batch]
    assert len(loaded) == len(sub_ds)


def test_loss_forward_tensors_matches_forward_and_vectorized_ema() -> None:
    from liquid_mania.training import LiquidManiaLoss

    torch.manual_seed(99)
    bsz, t_len, n_ev, k = 2, 48, 8, 4
    criterion = LiquidManiaLoss(TrainConfig())
    outputs = {
        "onset_logits": torch.randn(bsz, t_len, requires_grad=True),
        "density_pred": torch.rand(bsz, t_len, requires_grad=True),
        "sv_pred": torch.randn(bsz, t_len, requires_grad=True),
        "beat_logits": torch.randn(bsz, t_len, requires_grad=True),
        "downbeat_logits": torch.randn(bsz, t_len, requires_grad=True),
        "local_diff_pred": torch.rand(bsz, t_len, requires_grad=True),
        "lane_logits": torch.randn(bsz, n_ev, k, 4, requires_grad=True),
    }
    batch = {
        "frame_mask": torch.ones(bsz, t_len, dtype=torch.bool),
        "event_mask": torch.ones(bsz, n_ev, dtype=torch.bool),
        "onset_target": torch.rand(bsz, t_len),
        "density_target": torch.rand(bsz, t_len),
        "sv_target": torch.zeros(bsz, t_len),
        "beat_target": torch.rand(bsz, t_len),
        "downbeat_target": torch.rand(bsz, t_len),
        "local_diff_target": torch.rand(bsz, t_len),
        "lane_states": torch.randint(0, 3, (bsz, n_ev, k)),
        "active_ln_mask": torch.zeros(bsz, n_ev, k),
        "dt_sec": torch.full((bsz, n_ev), 0.06),
        "keycount": torch.full((bsz,), k, dtype=torch.long),
    }

    loss_t, metrics_t = criterion.forward_tensors(outputs, batch)
    loss_f, metrics_f = criterion(outputs, batch)
    assert torch.allclose(loss_t, loss_f, atol=1e-6)
    assert set(metrics_t.keys()) == set(metrics_f.keys())
    for key in metrics_f:
        assert abs(float(metrics_t[key].item()) - metrics_f[key]) < 1e-6
    loss_t.backward()
    assert outputs["onset_logits"].grad is not None and torch.isfinite(outputs["onset_logits"].grad).all()

    # Verify vectorized ModelEMA update equals decay * ema + (1 - decay) * cur
    m = torch.nn.Linear(4, 3)
    ema = ModelEMA(m, decay=0.9)
    prev_w = ema.module.weight.clone()
    with torch.no_grad():
        m.weight.add_(1.0)
    ema.update(m)
    expected_w = prev_w * 0.9 + m.weight.detach() * 0.1
    assert torch.allclose(ema.module.weight, expected_w, atol=1e-6)


def test_length_bucket_batch_sampler_shard_windowing() -> None:
    class _DummyShardDS:
        def __init__(self, n_items: int = 600, n_shards: int = 60) -> None:
            self.entries = [
                {
                    "shard": f"shard_{i % n_shards:04d}.pt",
                    "num_events": 100 + ((i * 73) % 2400),
                }
                for i in range(n_items)
            ]

        def __len__(self) -> int:
            return len(self.entries)

    ds = _DummyShardDS(n_items=600, n_shards=60)
    sampler = LengthBucketBatchSampler.from_dataset(
        ds,
        batch_size=16,
        shuffle=True,
        noise_ratio=0.15,
        seed=123,
        shard_window_size=12,
    )
    batches = list(sampler)
    assert len(batches) == len(sampler)
    flat = [idx for b in batches for idx in b]
    assert sorted(flat) == list(range(len(ds)))

    # Each shard should only appear in a localized window (max span much smaller than all batches)
    shard_steps: dict[str, list[int]] = {}
    for step_idx, b in enumerate(batches):
        for idx in b:
            sid = ds.entries[idx]["shard"]
            shard_steps.setdefault(sid, []).append(step_idx)

    # Window size 12 of 60 shards is 20% of the epoch; allow carry-over across 1 adjacent window
    max_allowed_span = int(0.35 * len(batches))
    spans = [max(steps) - min(steps) for steps in shard_steps.values()]
    assert max(spans) <= max_allowed_span


def test_trainer_skips_nonfinite_grad_without_poisoning_weights(tmp_path: Path) -> None:
    torch.manual_seed(11)
    pcfg = ProtocolConfig()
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
    cfg = ProjectConfig(
        protocol=pcfg,
        model=mcfg,
        train=TrainConfig(epochs=1, batch_size=2, grad_accum_steps=1, lr=1e-3, amp_dtype="fp32", ema_decay=0.9),
    )
    model = HybridLiquidManiaNet(pcfg, mcfg)
    trainer = Trainer(model, cfg, output_dir=tmp_path / "nan_guard_ckpts", device="cpu")

    init_model_params = [p.detach().clone() for p in trainer.model.parameters()]
    assert trainer.ema is not None
    init_ema_params = [p.detach().clone() for p in trainer.ema.module.parameters()]

    # Inject Inf into one parameter's gradient on backward
    target_param = next(p for p in trainer.model.parameters() if p.requires_grad)

    def _inject_inf(grad: torch.Tensor) -> torch.Tensor:
        out = grad.clone()
        out.view(-1)[0] = float("inf")
        return out

    hook = target_param.register_hook(_inject_inf)
    try:
        bsz, t_len, n_ev, k = 2, 48, 8, 4
        batch = {
            "audio_feat": torch.randn(bsz, t_len, pcfg.audio_dim),
            "frame_mask": torch.ones(bsz, t_len, dtype=torch.bool),
            "onset_target": torch.rand(bsz, t_len),
            "density_target": torch.rand(bsz, t_len),
            "sv_target": torch.zeros(bsz, t_len),
            "beat_target": torch.rand(bsz, t_len),
            "downbeat_target": torch.rand(bsz, t_len),
            "local_diff_target": torch.rand(bsz, t_len),
            "cond_vec": torch.randn(bsz, pcfg.cond_dim),
            "keycount": torch.full((bsz,), k, dtype=torch.long),
            "frame_idx": torch.linspace(4, t_len - 5, n_ev).long().unsqueeze(0).expand(bsz, -1),
            "dt_sec": torch.full((bsz, n_ev), 0.1),
            "dt_beats": torch.full((bsz, n_ev), 0.2),
            "lane_states": torch.randint(0, 3, (bsz, n_ev, k)),
            "active_ln_mask": torch.zeros(bsz, n_ev, k),
            "ln_held_sec": torch.zeros(bsz, n_ev, k),
            "event_mask": torch.ones(bsz, n_ev, dtype=torch.bool),
        }
        metrics = trainer.train_epoch([batch], total_steps=1)
    finally:
        hook.remove()

    assert metrics.get("skipped_nonfinite") == 1.0
    assert trainer.global_step == 0
    for p0, p_now in zip(init_model_params, trainer.model.parameters()):
        assert torch.isfinite(p_now).all()
        assert torch.equal(p0, p_now)
    for e0, e_now in zip(init_ema_params, trainer.ema.module.parameters()):
        assert torch.isfinite(e_now).all()
        assert torch.equal(e0, e_now)

