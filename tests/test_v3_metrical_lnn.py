"""Comprehensive CPU unit tests for Liquid-Mania v3 architecture, losses, sidecar dataset, sampler & GRPO."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from liquid_mania.config import LossWeightsConfig, ModelConfig, ProtocolConfig, TrainConfig
from liquid_mania.data.dataset import LiquidManiaDataset, collate_mania_batch
from liquid_mania.data.sampler_v3 import InvertedUModeDanSampler, compute_v3_sampling_weights
from liquid_mania.model.liquid_mania_net import HybridLiquidManiaNet
from liquid_mania.protocol.events import (
    PhysiologicalStateTracker,
    build_condition_vector_v3,
    compute_metrical_phase_features,
    compute_physiological_features,
)
from liquid_mania.protocol.schema import (
    COND_DIM_V3,
    METRICAL_NUM_CLASSES,
    STATE_EMPTY,
    STATE_LN_HEAD,
    STATE_LN_TAIL,
    STATE_TAP,
    TimingPoint,
    physiological_feat_dim,
)
from liquid_mania.training.grpo_v3 import critic_free_grpo_step
from liquid_mania.training.losses import LiquidManiaLoss


def _make_tiny_v3_configs(
    *,
    encoder_macro_type: str = "beat_bicfc",
    timing_head_type: str = "metrical",
) -> tuple[ProtocolConfig, ModelConfig]:
    pcfg = ProtocolConfig(
        protocol_version="v3",
        audio_dim=192,
        cond_dim=COND_DIM_V3,
    )
    mcfg = ModelConfig(
        d_model=64,
        d_cond=32,
        n_conv_layers=2,
        conv_dilations=(1, 2),
        downsample_factor=2,
        n_gqa_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_cfc=64,
        cfc_layers=1,
        max_keycount=4,
        event_gqa_layers=1,
        event_gqa_heads=4,
        event_gqa_kv_heads=2,
        motif_top_k=4,
        motif_min_gap=4,
        motif_min_gap_sec=3.5,
        motif_heads=4,
        d_lane_ar=32,
        dropout=0.0,
        use_timing_input=True,
        timing_in_dim=12,
        use_acoustic_enricher=True,
        use_continuous_time=True,
        timing_head_type=timing_head_type,
        use_section_heads=True,
        use_sunny_heads=True,
        use_physiological_state=True,
        use_anticipatory_cond=True,
        use_action_aware_motif=True,
        encoder_bicfc=False,
        encoder_macro_type=encoder_macro_type,
        hawkes_dim=16,
        hawkes_quad_points=4,
    )
    return pcfg, mcfg


def _make_synthetic_v3_batch(B: int = 2, T: int = 160, N: int = 24, K: int = 4) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(123)
    audio = torch.randn(B, T, 192, generator=g) * 0.2
    frame_mask = torch.ones(B, T, dtype=torch.bool)
    cond_3d = torch.zeros(B, T, COND_DIM_V3)
    for b in range(B):
        v = build_condition_vector_v3(
            mode_tag="HB" if b % 2 == 0 else "RC",
            sunny_sr=5.5 + b * 0.5,
            rc_dan=7.0,
            ln_dan=12.0 if b % 2 == 0 else None,
            ln_ratio=0.45 if b % 2 == 0 else 0.02,
            is_core=True,
        )
        cond_3d[b] = v.unsqueeze(0).expand(T, -1)

    tps = [TimingPoint(time_ms=100.0, beat_length=400.0, meter=4, uninherited=True)]
    timing_in = compute_metrical_phase_features(tps, T, 100.0).unsqueeze(0).expand(B, -1, -1).clone()

    frame_idx = torch.linspace(10, T - 10, N).long().unsqueeze(0).expand(B, -1).clone()
    event_time_sec = frame_idx.float() / 100.0
    dt_sec = torch.full((B, N), 0.1)
    dt_sec[:, 1:] = (event_time_sec[:, 1:] - event_time_sec[:, :-1]).clamp(min=0.02)
    dt_beats = dt_sec / 0.4

    lane_states = torch.zeros(B, N, K, dtype=torch.long)
    active_ln_mask = torch.zeros(B, N, K, dtype=torch.float32)
    ln_held_sec = torch.zeros(B, N, K, dtype=torch.float32)
    for b in range(B):
        for i in range(N):
            lane = (i + b) % K
            lane_states[b, i, lane] = STATE_TAP
            if i % 4 == 0:
                lane_states[b, i, (lane + 2) % K] = STATE_TAP

    phys_list = []
    for b in range(B):
        p_t = compute_physiological_features(
            (event_time_sec[b] * 1000.0),
            lane_states[b],
            active_ln_mask[b],
            ln_held_sec[b],
            keycount=K,
        )
        phys_list.append(p_t)
    phys_feat = torch.stack(phys_list, dim=0)

    return {
        "audio_feat": audio,
        "frame_mask": frame_mask,
        "cond_vec": cond_3d,
        "timing_in": timing_in,
        "keycount": torch.full((B,), K, dtype=torch.long),
        "frame_idx": frame_idx,
        "event_time_sec": event_time_sec,
        "dt_sec": dt_sec,
        "dt_beats": dt_beats,
        "lane_states": lane_states,
        "active_ln_mask": active_ln_mask,
        "ln_held_sec": ln_held_sec,
        "event_mask": torch.ones(B, N, dtype=torch.bool),
        "onset_target": torch.zeros(B, T),
        "density_target": torch.zeros(B, T),
        "sv_target": torch.zeros(B, T),
        "sv_active_mask": torch.tensor([True, False][:B], dtype=torch.bool),
        "local_diff_target": torch.full((B, T), 0.25),
        "beat_target": timing_in[..., 8].clamp(0.0, 1.0),
        "downbeat_target": timing_in[..., 10].clamp(0.0, 1.0),
        "section_energy_target": torch.full((B, T), 0.5),
        "section_boundary_target": torch.zeros(B, T),
        "stem_focus_target": torch.full((B, N, 4), 0.25),
        "sunny_phys_target": torch.full((B, T, 6), 0.35),
        "phys_feat": phys_feat,
    }


def test_v3_parameter_budgets_m_tier_and_l_tier() -> None:
    pcfg = ProtocolConfig(protocol_version="v3", audio_dim=192, cond_dim=COND_DIM_V3)
    # M-Tier (~34M target)
    m_cfg = ModelConfig(
        d_model=384,
        d_cond=128,
        n_conv_layers=4,
        conv_dilations=(1, 2, 4, 8),
        downsample_factor=4,
        n_gqa_layers=6,
        n_heads=8,
        n_kv_heads=2,
        d_cfc=384,
        cfc_layers=2,
        max_keycount=4,
        event_gqa_layers=4,
        event_gqa_heads=8,
        event_gqa_kv_heads=2,
        d_lane_ar=128,
        use_timing_input=True,
        timing_in_dim=12,
        use_acoustic_enricher=True,
        use_continuous_time=True,
        timing_head_type="metrical",
        use_section_heads=True,
        use_sunny_heads=True,
        use_physiological_state=True,
        use_anticipatory_cond=True,
        use_action_aware_motif=True,
        encoder_macro_type="beat_bicfc",
    )
    m_net = HybridLiquidManiaNet(pcfg, m_cfg)
    m_params = m_net.count_parameters()
    assert 20_000_000 <= m_params <= 45_000_000, f"Unexpected M-tier params: {m_params:,}"

    # L-Tier (~56M target)
    l_cfg = ModelConfig(**{**m_cfg.__dict__, "d_model": 512, "d_cfc": 512, "d_cond": 160})
    l_net = HybridLiquidManiaNet(pcfg, l_cfg)
    l_params = l_net.count_parameters()
    assert 40_000_000 <= l_params <= 75_000_000, f"Unexpected L-tier params: {l_params:,}"
    assert l_params > m_params


@pytest.mark.parametrize("macro_type", ["gqa_only", "bicfc", "beat_bicfc"])
def test_v3_forward_backward_all_losses_and_macro_types(macro_type: str) -> None:
    pcfg, mcfg = _make_tiny_v3_configs(encoder_macro_type=macro_type, timing_head_type="metrical")
    net = HybridLiquidManiaNet(pcfg, mcfg)
    batch = _make_synthetic_v3_batch(B=2, T=160, N=24, K=4)

    out = net(
        audio_feat=batch["audio_feat"],
        frame_mask=batch["frame_mask"],
        cond_vec=batch["cond_vec"],
        keycount=batch["keycount"],
        frame_idx=batch["frame_idx"],
        dt_sec=batch["dt_sec"],
        dt_beats=batch["dt_beats"],
        lane_states=batch["lane_states"],
        active_ln_mask=batch["active_ln_mask"],
        ln_held_sec=batch["ln_held_sec"],
        event_mask=batch["event_mask"],
        event_time_sec=batch["event_time_sec"],
        timing_in=batch["timing_in"],
        phys_feat=batch["phys_feat"],
    )

    assert out["lane_logits"].shape == (2, 24, 4, 4)
    assert "metrical_time_loss" in out and torch.isfinite(out["metrical_time_loss"])
    assert "metrical_slot_acc" in out and 0.0 <= float(out["metrical_slot_acc"].item()) <= 1.0
    assert out["sunny_phys_pred"].shape == (2, 160, 6)

    lw = LossWeightsConfig(
        lane=1.0,
        metrical_time=0.5,
        sunny_phys=0.2,
        anti_bullet=0.1,
        chord_size=0.05,
        hand_balance=0.05,
    )
    crit = LiquidManiaLoss(TrainConfig(loss_weights=lw, sv_loss_active_only=True))
    total_loss, metrics = crit(out, batch)
    assert torch.isfinite(total_loss)
    assert metrics["loss_metrical_time"] > 0.0
    assert metrics["loss_sunny_phys"] >= 0.0
    assert metrics["loss_anti_bullet"] >= 0.0
    assert metrics["loss_chord_size"] >= 0.0
    assert metrics["loss_hand_balance"] >= 0.0

    total_loss.backward()
    # Verify key v3 modules received nonzero gradients
    assert net.encoder.enricher is not None
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in net.encoder.stem_proj.parameters())
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in net.onset_head.sunny_phys_proj.parameters())
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in net.decoder.metrical_head.parameters())


def test_v3_metrical_decode_autoguidance_vs_cfg_and_phys_tracker_parity() -> None:
    pcfg, mcfg = _make_tiny_v3_configs(encoder_macro_type="gqa_only", timing_head_type="metrical")
    net = HybridLiquidManiaNet(pcfg, mcfg)
    net.eval()

    audio = torch.randn(180, 192) * 0.2
    cond = build_condition_vector_v3(mode_tag="HB", sunny_sr=6.0, rc_dan=7.0, ln_dan=12.0, ln_ratio=0.45, is_core=True)
    tps = [TimingPoint(time_ms=100.0, beat_length=400.0, meter=4, uninherited=True)]

    # Verify Quality Autoguidance negative condition keeps style/Dan intact while lowering quality/core
    neg_auto = HybridLiquidManiaNet._make_negative_cond(cond.unsqueeze(0), "autoguidance")
    neg_cfg = HybridLiquidManiaNet._make_negative_cond(cond.unsqueeze(0), "cfg")
    assert torch.allclose(neg_cfg, torch.zeros_like(neg_cfg))
    assert float(neg_auto[0, 65]) == pytest.approx(0.45, abs=1e-5)
    assert float(neg_auto[0, 66]) == pytest.approx(0.0, abs=1e-5)
    assert float(neg_auto[0, 67]) == pytest.approx(0.03, abs=1e-5)
    assert float(neg_auto[0, 69]) == pytest.approx(1.0, abs=1e-5)
    assert float(neg_auto[0, 3]) == pytest.approx(float(cond[3]), abs=1e-5)  # Sunny SR preserved

    for g_mode in ("cfg", "autoguidance"):
        gen = net.generate_from_features(
            audio_feat=audio,
            cond_vec=cond,
            keycount=4,
            cfg_scale=1.5,
            guidance_mode=g_mode,
            timing_points=tps,
            snap_divisor=48,
        )
        assert gen["timestamps_ms"].ndim == 1
        assert gen["lane_states"].shape[-1] == 4
        assert gen["sunny_phys_pred"] is not None
        assert gen["sunny_phys_pred"].shape == (180, 6)

    # Verify causal PhysiologicalStateTracker train/infer exact parity
    ts = np.array([100.0, 200.0, 300.0, 400.0, 520.0], dtype=np.float64)
    ls = np.array(
        [
            [STATE_TAP, STATE_EMPTY, STATE_EMPTY, STATE_EMPTY],
            [STATE_EMPTY, STATE_LN_HEAD, STATE_EMPTY, STATE_EMPTY],
            [STATE_EMPTY, STATE_EMPTY, STATE_TAP, STATE_EMPTY],
            [STATE_EMPTY, STATE_LN_TAIL, STATE_EMPTY, STATE_TAP],
            [STATE_TAP, STATE_EMPTY, STATE_EMPTY, STATE_EMPTY],
        ],
        dtype=np.int64,
    )
    alm = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    lhs = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.1, 0.0, 0.0],
            [0.0, 0.2, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    batch_phys = compute_physiological_features(ts, ls, alm, lhs, keycount=4).numpy()
    assert batch_phys.shape == (5, physiological_feat_dim(4))
    tracker = PhysiologicalStateTracker(keycount=4)
    for i in range(len(ts)):
        step_vec = tracker.observe(ts[i], alm[i], lhs[i])
        np.testing.assert_allclose(step_vec, batch_phys[i], atol=1e-6)
        tracker.update(ts[i], ls[i])


def test_v3_sidecar_dataset_sampler_and_pr_mirror(tmp_path: Path) -> None:
    """Mini sidecar + shard integration test for 45/45/10 sampler, Vibro skip, and pr_polarity mirror."""
    from liquid_mania.data.shard_io import write_song_shards

    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    songs: list[dict] = []
    by_hash: dict[str, dict] = {}
    bid_to_hash: dict[str, str] = {}
    modes = ["RC"] * 12 + ["HB"] * 6 + ["LN"] * 2
    for idx, mode in enumerate(modes):
        oh = f"hash_{idx:03d}"
        bid = str(1000 + idx)
        is_vibro = idx == 0  # shard 0 omitted from sidecar -> must be filtered when sidecar_filter_only=True
        T = 120
        N = 16
        lane_states = torch.zeros(N, 4, dtype=torch.int64)
        for i in range(N):
            lane_states[i, i % 4] = STATE_TAP
        ts_ms = torch.linspace(100, 1100, N).to(torch.int32)
        chart = {
            "beatmap_id": bid,
            "osu_hash": oh,
            "keycount": 4,
            "tier": "core",
            "cond_vec": torch.zeros(57, dtype=torch.float32),
            "timestamps_ms": ts_ms,
            "frame_idx": torch.round(ts_ms.float() / 10.0).to(torch.int32),
            "dt_sec": torch.full((N,), 0.066, dtype=torch.float32),
            "dt_beats": torch.full((N,), 0.165, dtype=torch.float32),
            "lane_states": lane_states,
            "active_ln_mask": torch.zeros(N, 4, dtype=torch.float32),
            "ln_held_sec": torch.zeros(N, 4, dtype=torch.float32),
            "onset_target": torch.zeros(T, dtype=torch.float32),
            "density_target": torch.zeros(T, dtype=torch.float32),
            "sv_target": torch.zeros(T, dtype=torch.float32),
            "local_diff_target": torch.full((T,), 0.2, dtype=torch.float32),
            "beat_target": torch.zeros(T, dtype=torch.float32),
            "downbeat_target": torch.zeros(T, dtype=torch.float32),
        }
        songs.append(
            {
                "song_id": f"song_{idx:03d}",
                "audio_feat": torch.zeros(T, 192, dtype=torch.float16),
                "charts": [chart],
            }
        )
        if not is_vibro:
            n_win = 3
            bid_to_hash[bid] = oh
            by_hash[oh] = {
                "osu_hash": oh,
                "split": "val" if idx == 1 else "train",
                "mode_tag": mode,
                "ln_ratio": 0.02 if mode == "RC" else (0.45 if mode == "HB" else 0.95),
                "hb_row_ratio": 0.40 if mode == "HB" else 0.0,
                "sunny_sr": 5.8,
                "rc_dan": 7.0 if mode != "LN" else None,
                "ln_dan": 12.0 if mode != "RC" else None,
                "is_core": True,
                "sv_mode_eff": "none",
                "sv_has_true_effect": False,
                "quality_score": 0.85,
                "hand_imbalance": 0.01,
                "micro_ln_ratio": 0.0,
                "mean_variety": 4.0,
                "skill_10d": torch.zeros(10, dtype=torch.float16),
                "sub_20d": torch.zeros(20, dtype=torch.float16),
                "sunny_global_7d": torch.full((7,), 0.5, dtype=torch.float16),
                "mode_2s": torch.tensor([[1, 0, 0]] * n_win, dtype=torch.float16),
                "ln_ratio_2s": torch.full((n_win,), 0.1, dtype=torch.float16),
                "hb_row_ratio_2s": torch.full((n_win,), 0.1, dtype=torch.float16),
                "skill_10d_2s": torch.zeros(n_win, 10, dtype=torch.float16),
                "sub_20d_2s": torch.zeros(n_win, 20, dtype=torch.float16),
                "sunny_2s": torch.full((n_win, 7), 0.4, dtype=torch.float16),
                "nps_2s": torch.full((n_win,), 12.0, dtype=torch.float16),
                "chord_density_2s": torch.full((n_win,), 1.5, dtype=torch.float16),
                "local_diff_delta_2s": torch.zeros(n_win, dtype=torch.float16),
                "redlines": [(100.0, 400.0, 4)],
                "window_sec": 2.0,
            }

    write_song_shards(songs, shard_dir, songs_per_shard=8)
    sidecar_path = tmp_path / "v3_sidecar.pt"
    torch.save({"version": "v3.0", "by_osu_hash": by_hash, "bid_to_osu_hash": bid_to_hash}, sidecar_path)

    ds = LiquidManiaDataset(
        shard_dir=shard_dir,
        keycount_filter=4,
        sidecar_path=sidecar_path,
        sidecar_filter_only=True,
        protocol_version="v3",
        timing_in_dim=12,
        use_physiological_state=True,
        mirror_prob=1.0,  # force mirror to test pr_polarity flip!
        dynamic_cond_train=True,
    )
    assert len(ds) == 19  # shard 0 (Vibro / missing from sidecar) filtered out!

    # Verify zero-leak expected_split enforcement via sidecar split tag
    ds_train_only = LiquidManiaDataset(
        shard_dir=shard_dir,
        keycount_filter=4,
        sidecar_path=sidecar_path,
        sidecar_filter_only=True,
        expected_split="train",
        protocol_version="v3",
    )
    ds_val_only = LiquidManiaDataset(
        shard_dir=shard_dir,
        keycount_filter=4,
        sidecar_path=sidecar_path,
        sidecar_filter_only=True,
        expected_split="val",
        protocol_version="v3",
    )
    assert len(ds_train_only) == 18
    assert len(ds_val_only) == 1

    item = ds[0]
    assert item["cond_vec"].shape == (1, COND_DIM_V3)
    assert float(item["cond_vec"][0, 68]) == pytest.approx(-1.0, abs=1e-5)  # pr_polarity flipped!
    assert item["timing_in"].shape == (120, 12)
    assert item["sunny_phys_target"].shape == (120, 6)
    assert item["phys_feat"].shape == (16, physiological_feat_dim(4))
    assert item["sv_active_mask"] is False

    batch = collate_mania_batch([ds[0], ds[1]])
    assert batch["cond_vec"].shape == (2, 1, COND_DIM_V3)
    assert batch["timing_in"].shape == (2, 120, 12)
    assert batch["sunny_phys_target"].shape == (2, 120, 6)
    assert batch["phys_feat"].shape == (2, 16, physiological_feat_dim(4))

    # Test InvertedUModeDanSampler 45/45/10 ratio & cap enforcement
    sampler = InvertedUModeDanSampler(ds.v3_records, num_samples=2000, max_oversample_cap=3.5, seed=7)
    sampled_modes = [ds.v3_records[i]["mode_tag"] for i in sampler]
    rc_p = sampled_modes.count("RC") / len(sampled_modes)
    hb_p = sampled_modes.count("HB") / len(sampled_modes)
    ln_p = sampled_modes.count("LN") / len(sampled_modes)
    assert 0.35 <= rc_p <= 0.55
    assert 0.35 <= hb_p <= 0.55
    assert 0.05 <= ln_p <= 0.20


def test_v3_critic_free_grpo_smoke() -> None:
    pcfg, mcfg = _make_tiny_v3_configs(encoder_macro_type="gqa_only", timing_head_type="metrical")
    pol = HybridLiquidManiaNet(pcfg, mcfg)
    ref = HybridLiquidManiaNet(pcfg, mcfg)
    ref.load_state_dict(pol.state_dict())
    for p in ref.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(pol.parameters(), lr=1e-3)
    audio = torch.randn(140, 192) * 0.2
    cond = build_condition_vector_v3(mode_tag="RC", sunny_sr=5.0, rc_dan=6.0, is_core=True)

    stats = critic_free_grpo_step(
        pol,
        ref,
        opt,
        audio,
        cond,
        keycount=4,
        group_size=2,
        kl_beta=0.05,
        target_sunny_sr=5.0,
        target_ln_ratio=0.02,
    )
    assert np.isfinite(stats["grpo_loss"])
    assert np.isfinite(stats["reward_mean"])
    assert stats["kl_mean"] >= 0.0


def test_v1_v2_backward_compatibility() -> None:
    """Ensure legacy v1.1 (cond_dim=57, timing_in_dim=3, hawkes) still works cleanly."""
    pcfg = ProtocolConfig()
    mcfg = ModelConfig(d_model=64, d_cond=32, n_conv_layers=2, conv_dilations=(1, 2), downsample_factor=2, n_gqa_layers=1, d_cfc=64, cfc_layers=1, event_gqa_layers=1, d_lane_ar=32, dropout=0.0)
    net = HybridLiquidManiaNet(pcfg, mcfg)
    audio = torch.randn(1, 120, pcfg.audio_dim)
    cond = torch.zeros(1, pcfg.cond_dim)
    gen = net.generate_from_features(audio[0], cond[0], keycount=4, bpm=140.0)
    assert gen["timestamps_ms"].ndim == 1
    assert gen["lane_states"].shape[-1] == 4


def test_v3_constant_scroll_multi_bpm_and_strip_model_sv() -> None:
    """Verify Q4: multi-BPM gets compensating greenlines (constant scroll) while model visual SV is stripped."""
    from liquid_mania.protocol.timing import (
        apply_constant_scroll_compensation,
        beats_to_smart_multi_timing_points,
        strip_model_sv_points,
    )

    # 1. Constant BPM track -> smart_multi emits 1 redline and 0 greenlines
    const_beats = np.arange(0.0, 40.0, 0.4)  # 150 BPM steady
    tps_const, is_multi_c = beats_to_smart_multi_timing_points(const_beats, duration_ms=42_000.0)
    assert is_multi_c is False
    assert len(tps_const) == 1
    assert tps_const[0].uninherited is True

    # 2. Genuine multi-BPM track (20s at 120 BPM -> 40s at 180 BPM)
    b1 = np.arange(0.0, 20.0, 0.5)         # 120 BPM (dominant is 180 BPM)
    b2 = np.arange(20.0, 60.0, 60.0 / 180.0)  # 180 BPM
    tps_multi, is_multi_m = beats_to_smart_multi_timing_points(np.concatenate([b1, b2]), duration_ms=62_000.0)
    assert is_multi_m is True
    reds = [tp for tp in tps_multi if tp.uninherited]
    greens = [tp for tp in tps_multi if not tp.uninherited]
    assert len(reds) == 2
    # 120 BPM section must have compensating greenline ~ 180/120 = 1.5x so visual scroll = 180 BPM everywhere!
    assert len(greens) >= 1
    assert any(abs(g.sv_multiplier - 1.5) < 0.08 for g in greens)

    # 3. Model-generated chaotic visual SV greenlines are stripped while preserving BPM compensation!
    noisy = list(tps_multi) + [
        TimingPoint(time_ms=5000.0, beat_length=-40.0, meter=4, uninherited=False),   # 2.5x model SV
        TimingPoint(time_ms=30000.0, beat_length=-250.0, meter=4, uninherited=False), # 0.4x model SV
    ]
    cleaned = strip_model_sv_points(noisy, duration_ms=62_000.0, preserve_bpm_compensation=True)
    cleaned_greens = [tp for tp in cleaned if not tp.uninherited]
    assert all(abs(g.time_ms - 5000.0) > 10.0 and abs(g.time_ms - 30000.0) > 10.0 for g in cleaned_greens)
    assert any(abs(g.sv_multiplier - 1.5) < 0.08 for g in cleaned_greens)
    # Verify single-BPM with noisy model SV leaves 0 greenlines
    single_noisy = [
        TimingPoint(time_ms=0.0, beat_length=400.0, meter=4, uninherited=True),
        TimingPoint(time_ms=4000.0, beat_length=-50.0, meter=4, uninherited=False),
    ]
    single_clean = strip_model_sv_points(single_noisy, duration_ms=60_000.0, preserve_bpm_compensation=True)
    assert len(single_clean) == 1 and single_clean[0].uninherited is True


def test_v3_configs_yaml_load_cleanly() -> None:
    from liquid_mania.config import load_yaml_config

    root = Path(__file__).resolve().parents[1]
    cfg = load_yaml_config(root / "configs" / "model_4k_stems_v3.yaml", root / "configs" / "train_colab_ultra_v3.yaml")
    assert cfg.protocol.protocol_version == "v3"
    assert cfg.protocol.cond_dim == COND_DIM_V3
    assert cfg.model.timing_head_type == "metrical"
    assert cfg.model.timing_in_dim == 12
    assert cfg.model.use_sunny_heads is True
    assert cfg.model.use_physiological_state is True
    assert cfg.train.max_frames == 36000
    assert cfg.train.max_events == 7500
    assert cfg.train.preload_all_shards is True
    assert cfg.train.grad_checkpoint_encoder is True
    assert cfg.train.batch_size == 8
    assert cfg.train.grad_accum_steps == 4
    assert cfg.train.mode_targets["RC"] == pytest.approx(0.45)
    assert cfg.train.mode_targets["HB"] == pytest.approx(0.45)
    assert cfg.train.mode_targets["LN"] == pytest.approx(0.10)
    assert cfg.train.max_oversample_cap == pytest.approx(3.5)


def test_v3_acoustic_comb_timing_verifier() -> None:
    """Verify acoustic onset-comb verifier fixes high-BPM harmonic aliasing without breaking ballads or multi-BPM."""
    from liquid_mania.protocol.timing import verify_timing_with_acoustic_comb

    sr = 24000
    dur = 30.0
    t = np.arange(int(sr * dur), dtype=np.float32) / float(sr)

    def _synth_click_track(beat_times_s: np.ndarray, amps: np.ndarray | None = None) -> np.ndarray:
        rng = np.random.default_rng(42)
        wav = rng.normal(0.0, 0.005, size=t.size).astype(np.float32)
        burst_len = int(0.018 * sr)
        burst = np.hanning(burst_len).astype(np.float32) * rng.normal(0.0, 0.8, size=burst_len).astype(np.float32)
        for i, bt in enumerate(beat_times_s):
            idx = int(round(bt * sr))
            if 0 <= idx and idx + burst_len <= wav.size:
                a = float(amps[i]) if amps is not None else 1.0
                wav[idx : idx + burst_len] += a * burst
        return wav

    # Case 1: Constant 210 BPM (offset 12ms) with hallucinated Beat-This 150/105/140/280 multi-BPM redlines
    bl_210 = 60.0 / 210.0
    beats_210 = np.arange(0.012, dur - 0.5, bl_210)
    amps_210 = np.array([1.0 if i % 2 == 0 else 0.90 for i in range(beats_210.size)], dtype=np.float32)
    wav_210 = _synth_click_track(beats_210, amps_210)
    bad_bt = [
        TimingPoint(time_ms=680.0, beat_length=60000.0 / 150.0, meter=4, uninherited=True),
        TimingPoint(time_ms=8000.0, beat_length=60000.0 / 105.0, meter=4, uninherited=True),
        TimingPoint(time_ms=16000.0, beat_length=60000.0 / 140.0, meter=4, uninherited=True),
    ]
    fixed_tps, is_m, meta = verify_timing_with_acoustic_comb(wav_210, sr, bad_bt, is_multi=True)
    assert meta["corrected"] is True
    assert is_m is False
    assert len(fixed_tps) == 1
    assert 60000.0 / fixed_tps[0].beat_length == pytest.approx(210.0, abs=0.2)

    # Case 2: Genuine 105 BPM ballad (weak 8th-note offbeats) must NOT be falsely doubled to 210 BPM
    beats_105 = np.arange(0.020, dur - 0.5, 60.0 / 105.0)
    wav_105 = _synth_click_track(beats_105)
    good_105 = [TimingPoint(time_ms=20.0, beat_length=60000.0 / 105.0, meter=4, uninherited=True)]
    tps_105, is_m2, meta2 = verify_timing_with_acoustic_comb(wav_105, sr, good_105, is_multi=False)
    assert is_m2 is False
    assert 60000.0 / tps_105[0].beat_length == pytest.approx(105.0, abs=0.5)

    # Case 3: Genuine multi-BPM song (140 BPM first 15s -> 185 BPM last 15s) must STAY multi-BPM!
    b_a = np.arange(0.05, 15.0, 60.0 / 140.0)
    b_b = np.arange(15.0, dur - 0.5, 60.0 / 185.0)
    wav_multi = _synth_click_track(np.concatenate([b_a, b_b]))
    true_multi = [
        TimingPoint(time_ms=50.0, beat_length=60000.0 / 140.0, meter=4, uninherited=True),
        TimingPoint(time_ms=15000.0, beat_length=60000.0 / 185.0, meter=4, uninherited=True),
    ]
    tps_m, is_m3, meta3 = verify_timing_with_acoustic_comb(wav_multi, sr, true_multi, is_multi=True)
    assert meta3["corrected"] is False
    assert is_m3 is True
    assert len(tps_m) == 2


