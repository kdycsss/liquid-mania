from __future__ import annotations

from pathlib import Path

import pytest
import torch

from liquid_mania.config import ModelConfig, ProtocolConfig, TrainConfig, load_yaml_config
from liquid_mania.model import HybridLiquidManiaNet
from liquid_mania.protocol import serialize_osu, validate_event_sequence
from liquid_mania.protocol.events import events_to_beatmap
from liquid_mania.training import LiquidManiaLoss


def _small_model_cfg() -> ModelConfig:
    return ModelConfig(
        max_keycount=10,
        d_cond=32,
        d_model=64,
        n_conv_layers=2,
        conv_dilations=[1, 2],
        conv_kernel_size=5,
        downsample_factor=8,
        n_gqa_layers=1,
        n_heads=4,
        n_kv_heads=2,
        d_cfc=64,
        cfc_layers=2,
        cfc_mixed_memory=True,
        lookahead_offsets=[0, 4, 8],
        event_gqa_layers=1,
        event_gqa_heads=4,
        event_gqa_kv_heads=2,
        motif_top_k=4,
        motif_min_gap=4,
        motif_heads=4,
        d_lane_ar=32,
        dropout=0.0,
    )


def test_4k_base_config_parameter_budget() -> None:
    root = Path(__file__).resolve().parents[1]
    cfg = load_yaml_config(root / "configs" / "model_4k_base.yaml")
    model = HybridLiquidManiaNet(cfg.protocol, cfg.model)
    n_params = model.count_parameters()
    assert 10_000_000 <= n_params <= 25_000_000, f"Unexpected param count: {n_params:,}"


@pytest.mark.parametrize("keycount", [4, 7])
def test_forward_backward_and_generation(keycount: int) -> None:
    torch.manual_seed(7)
    pcfg = ProtocolConfig()
    mcfg = _small_model_cfg()
    model = HybridLiquidManiaNet(pcfg, mcfg)
    criterion = LiquidManiaLoss(TrainConfig())

    bsz, t_len, n_ev = 2, 160, 24
    audio_feat = torch.randn(bsz, t_len, pcfg.audio_dim)
    frame_mask = torch.ones(bsz, t_len, dtype=torch.bool)
    cond_vec = torch.randn(bsz, pcfg.cond_dim)
    kc_tensor = torch.full((bsz,), keycount, dtype=torch.long)

    frame_idx = torch.linspace(5, t_len - 10, n_ev).long().unsqueeze(0).expand(bsz, -1)
    dt_sec = torch.full((bsz, n_ev), 0.08)
    dt_beats = torch.full((bsz, n_ev), 0.2)
    lane_states = torch.randint(0, 3, (bsz, n_ev, keycount))
    active_ln_mask = torch.zeros(bsz, n_ev, keycount)
    ln_held_sec = torch.zeros(bsz, n_ev, keycount)
    event_mask = torch.ones(bsz, n_ev, dtype=torch.bool)

    batch = {
        "audio_feat": audio_feat,
        "frame_mask": frame_mask,
        "onset_target": torch.rand(bsz, t_len),
        "density_target": torch.rand(bsz, t_len),
        "sv_target": torch.zeros(bsz, t_len),
        "beat_target": torch.rand(bsz, t_len),
        "downbeat_target": torch.rand(bsz, t_len),
        "local_diff_target": torch.rand(bsz, t_len),
        "cond_vec": cond_vec,
        "keycount": kc_tensor,
        "frame_idx": frame_idx,
        "dt_sec": dt_sec,
        "dt_beats": dt_beats,
        "lane_states": lane_states,
        "active_ln_mask": active_ln_mask,
        "ln_held_sec": ln_held_sec,
        "event_mask": event_mask,
    }

    outputs = model(
        audio_feat=audio_feat,
        frame_mask=frame_mask,
        cond_vec=cond_vec,
        keycount=kc_tensor,
        frame_idx=frame_idx,
        dt_sec=dt_sec,
        dt_beats=dt_beats,
        lane_states=lane_states,
        active_ln_mask=active_ln_mask,
        ln_held_sec=ln_held_sec,
        event_mask=event_mask,
    )
    assert outputs["onset_logits"].shape == (bsz, t_len)
    assert outputs["beat_logits"].shape == (bsz, t_len)
    assert outputs["downbeat_logits"].shape == (bsz, t_len)
    assert outputs["local_diff_pred"].shape == (bsz, t_len)
    assert outputs["lane_logits"].shape == (bsz, n_ev, keycount, 4)

    loss, metrics = criterion(outputs, batch)
    assert "loss_beat" in metrics
    assert "loss_downbeat" in metrics
    assert "loss_local_diff" in metrics
    assert torch.isfinite(loss)
    loss.backward()

    # Every parameter must receive finite gradients; core blocks must be non-zero
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"Missing grad for {name}"
            assert torch.isfinite(p.grad).all(), f"Non-finite grad for {name}"

    core_grad_norm = sum(
        p.grad.abs().sum().item()
        for n, p in model.named_parameters()
        if "cfc_stack" in n and p.grad is not None
    )
    assert core_grad_norm > 0.0

    # Inference generation produces 100% legal sequence & valid .osu
    gen = model.generate_from_features(
        audio_feat=audio_feat[0],
        cond_vec=cond_vec[0],
        keycount=keycount,
        onset_threshold=0.2,
        temperature=0.8,
        bpm=140.0,
    )
    ok, errs = validate_event_sequence(
        gen["lane_states"],
        gen["active_ln_mask"],
        require_closed_end=False,
    )
    assert ok, f"Generated sequence illegal: {errs}"
    osu_txt = serialize_osu(
        events_to_beatmap(
            gen["timestamps_ms"],
            gen["lane_states"],
            keycount=keycount,
            sv_pred=gen["sv_pred"],
        )
    )
    assert "[HitObjects]" in osu_txt


def test_bf16_autocast_forward_backward() -> None:
    pcfg = ProtocolConfig()
    mcfg = _small_model_cfg()
    model = HybridLiquidManiaNet(pcfg, mcfg)
    criterion = LiquidManiaLoss(TrainConfig())

    bsz, t_len, n_ev, k = 2, 96, 12, 4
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

    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        out = model(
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
        )
        loss, _ = criterion(out, batch)
    assert torch.isfinite(loss)
    loss.backward()


def test_causal_event_gqa_and_motif_kv_cache_equivalence() -> None:
    from liquid_mania.model.cfc_decoder import CausalEventGQABlock, CausalMotifAttention

    torch.manual_seed(13)
    bsz, n_len, d_model, d_cond = 2, 20, 64, 32

    gqa = CausalEventGQABlock(d_model=d_model, d_cond=d_cond, n_heads=4, n_kv_heads=2, dropout=0.0).eval()
    motif = CausalMotifAttention(d_model=d_model, top_k=4, min_gap=4, n_heads=4, dropout=0.0).eval()

    x = torch.randn(bsz, n_len, d_model)
    audio_ctx = torch.randn(bsz, n_len, d_model)
    cond_emb = torch.randn(bsz, d_cond)

    with torch.no_grad():
        gqa_full = gqa(x, cond_emb, event_mask=None)
        kv_cache = None
        gqa_steps: list[torch.Tensor] = []
        for i in range(n_len):
            y_i, kv_cache = gqa.step(x[:, i : i + 1, :], cond_emb, kv_cache, pos_offset=i)
            gqa_steps.append(y_i)
        gqa_inc = torch.cat(gqa_steps, dim=1)
        assert torch.allclose(gqa_full, gqa_inc, atol=1e-4, rtol=1e-4)

        motif_full = motif(audio_ctx, gqa_full, event_mask=None)
        motif_steps: list[torch.Tensor] = []
        for i in range(n_len):
            if i == 0:
                m_i = motif.step(audio_ctx[:, 0], gqa_full[:, 0], audio_ctx[:, :0], gqa_full[:, :0])
            else:
                m_i = motif.step(audio_ctx[:, i], gqa_full[:, i], audio_ctx[:, :i], gqa_full[:, :i])
            motif_steps.append(m_i)
        motif_inc = torch.stack(motif_steps, dim=1)
        assert torch.allclose(motif_full, motif_inc, atol=1e-4, rtol=1e-4)


def test_event_cfc_decoder_train_vs_decode_motif_alignment() -> None:
    from liquid_mania.model.cfc_decoder import EventCfCDecoder
    from liquid_mania.protocol.state_machine import apply_legality_mask, step_ln_state

    torch.manual_seed(21)
    bsz, n_ev, t_len, k = 1, 12, 160, 4
    d_model, d_cond = 64, 32

    decoder = EventCfCDecoder(
        d_model=d_model,
        d_cond=d_cond,
        d_cfc=64,
        cfc_layers=2,
        cfc_mixed_memory=True,
        max_keycount=10,
        lookahead_offsets=[0, 4],
        event_gqa_layers=1,
        event_gqa_heads=4,
        event_gqa_kv_heads=2,
        motif_top_k=4,
        motif_min_gap=4,
        motif_heads=4,
        d_lane_ar=32,
        dropout=0.0,
    ).eval()

    enc_out = torch.randn(bsz, t_len, d_model)
    cond_emb = torch.randn(bsz, d_cond)
    frame_idx = torch.linspace(5, t_len - 10, n_ev).long().unsqueeze(0)
    dt_sec = torch.full((bsz, n_ev), 0.1)
    dt_beats = torch.full((bsz, n_ev), 0.2)

    with torch.no_grad():
        dec_lanes, dec_active_ln = decoder.autoregressive_decode(
            enc_out=enc_out,
            cond_emb=cond_emb,
            keycount=k,
            frame_idx=frame_idx,
            dt_sec=dt_sec,
            dt_beats=dt_beats,
            temperature=0.0,
            enforce_non_empty=False,
        )

        # Reconstruct exact ln_held_sec trajectory matching autoregressive_decode
        held_hist: list[torch.Tensor] = []
        cur_active = torch.zeros(bsz, k, dtype=torch.float32)
        cur_held = torch.zeros(bsz, k, dtype=torch.float32)
        for i in range(n_ev):
            held_hist.append(cur_held.clone())
            dt_next = dt_sec[:, i + 1] if (i + 1) < n_ev else torch.full((bsz,), 0.1)
            cur_active, cur_held = step_ln_state(cur_active, cur_held, dec_lanes[:, i], dt_next)
        ln_held_sec = torch.stack(held_hist, dim=1)

        tf_logits = decoder.forward_train(
            enc_out=enc_out,
            cond_emb=cond_emb,
            keycount=torch.tensor([k], dtype=torch.long),
            frame_idx=frame_idx,
            dt_sec=dt_sec,
            dt_beats=dt_beats,
            lane_states=dec_lanes,
            active_ln_mask=dec_active_ln,
            ln_held_sec=ln_held_sec,
        )
        tf_preds = apply_legality_mask(tf_logits, dec_active_ln).argmax(dim=-1)
        assert torch.equal(tf_preds, dec_lanes)
