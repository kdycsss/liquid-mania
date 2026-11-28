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


def test_encoder_grad_checkpoint_equivalence() -> None:
    import copy
    from liquid_mania.model.encoder import HybridLiquidEncoder

    torch.manual_seed(31)
    bsz, t_len, audio_dim, d_cond, d_model = 2, 72, 16, 16, 32

    enc_ref = HybridLiquidEncoder(
        audio_dim=audio_dim,
        d_cond=d_cond,
        d_model=d_model,
        n_conv_layers=3,
        conv_dilations=[1, 2, 4],
        downsample_factor=8,
        n_gqa_layers=1,
        n_heads=4,
        n_kv_heads=2,
        dropout=0.0,
        grad_checkpoint=False,
    ).train()

    audio_base = torch.randn(bsz, t_len, audio_dim)
    cond_base = torch.randn(bsz, d_cond)
    mask_pad = torch.ones(bsz, t_len, dtype=torch.bool)
    mask_pad[0, 51:] = False
    mask_pad[1, 63:] = False

    for frame_mask in (None, mask_pad):
        m_ref = copy.deepcopy(enc_ref).train()
        m_ckpt = copy.deepcopy(enc_ref).train()
        m_ckpt.grad_checkpoint = True

        a_ref = audio_base.clone().requires_grad_(True)
        c_ref = cond_base.clone().requires_grad_(True)
        out_ref = m_ref(a_ref, c_ref, frame_mask=frame_mask)
        (out_ref.pow(2).mean()).backward()

        a_ckpt = audio_base.clone().requires_grad_(True)
        c_ckpt = cond_base.clone().requires_grad_(True)
        out_ckpt = m_ckpt(a_ckpt, c_ckpt, frame_mask=frame_mask)
        (out_ckpt.pow(2).mean()).backward()

        assert torch.allclose(out_ref, out_ckpt, atol=1e-5, rtol=1e-5)
        assert torch.allclose(a_ref.grad, a_ckpt.grad, atol=1e-5, rtol=1e-5)
        assert torch.allclose(c_ref.grad, c_ckpt.grad, atol=1e-5, rtol=1e-5)
        for (n1, p1), (_, p2) in zip(m_ref.named_parameters(), m_ckpt.named_parameters()):
            assert p1.grad is not None and p2.grad is not None, f"Missing grad for {n1}"
            assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-5), f"Grad mismatch for {n1}"

    # Verify partial checkpointing (first 2 of 3 conv_blocks) matches uncheckpointed reference
    m_partial = copy.deepcopy(enc_ref).train()
    m_partial.grad_checkpoint = True
    m_partial.grad_checkpoint_layers = 2
    a_part = audio_base.clone().requires_grad_(True)
    c_part = cond_base.clone().requires_grad_(True)
    out_part = m_partial(a_part, c_part, frame_mask=mask_pad)
    (out_part.pow(2).mean()).backward()
    assert torch.allclose(out_ref, out_part, atol=1e-5, rtol=1e-5)
    assert torch.allclose(a_ref.grad, a_part.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(c_ref.grad, c_part.grad, atol=1e-5, rtol=1e-5)
    for (n1, p1), (_, p2) in zip(m_ref.named_parameters(), m_partial.named_parameters()):
        assert p1.grad is not None and p2.grad is not None
        assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-5), f"Partial ckpt grad mismatch for {n1}"

    # Verify finite loss and grads under bf16 autocast with grad_checkpoint=True
    m_bf16 = copy.deepcopy(enc_ref).train()
    m_bf16.grad_checkpoint = True
    a_bf = audio_base.clone().requires_grad_(True)
    c_bf = cond_base.clone().requires_grad_(True)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        out_bf = m_bf16(a_bf, c_bf, frame_mask=mask_pad)
        loss_bf = out_bf.float().pow(2).mean()
    assert torch.isfinite(loss_bf)
    loss_bf.backward()
    assert torch.isfinite(a_bf.grad).all() and torch.isfinite(c_bf.grad).all()
    for n, p in m_bf16.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Non-finite bf16 grad for {n}"


def test_causal_motif_attention_chunked_equivalence() -> None:
    import copy
    from liquid_mania.model.cfc_decoder import CausalMotifAttention

    torch.manual_seed(42)
    bsz, d_model, top_k, min_gap, n_heads = 2, 32, 6, 4, 4
    base = CausalMotifAttention(
        d_model=d_model,
        top_k=top_k,
        min_gap=min_gap,
        n_heads=n_heads,
        dropout=0.0,
        q_chunk_size=1024,
    ).train()

    for n_len in (7, 23):  # n_len=7 exercises n_len - min_gap < top_k; n_len=23 exercises n_len > min_gap + top_k
        audio_base = torch.randn(bsz, n_len, d_model)
        hid_base = torch.randn(bsz, n_len, d_model)
        mask_pad = torch.ones(bsz, n_len, dtype=torch.bool)
        mask_pad[0, max(1, n_len - 2) :] = False
        mask_pad[1, max(1, n_len - 4) :] = False

        for event_mask in (None, mask_pad):
            m_full = copy.deepcopy(base).train()
            m_full.q_chunk_size = 1024
            m_chunk = copy.deepcopy(base).train()
            m_chunk.q_chunk_size = 5

            a1 = audio_base.clone().requires_grad_(True)
            h1 = hid_base.clone().requires_grad_(True)
            o1 = m_full(a1, h1, event_mask=event_mask)
            o1.pow(2).mean().backward()

            a2 = audio_base.clone().requires_grad_(True)
            h2 = hid_base.clone().requires_grad_(True)
            o2 = m_chunk(a2, h2, event_mask=event_mask)
            o2.pow(2).mean().backward()

            assert torch.allclose(o1, o2, atol=1e-5, rtol=1e-5)
            assert torch.allclose(a1.grad, a2.grad, atol=1e-5, rtol=1e-5)
            assert torch.allclose(h1.grad, h2.grad, atol=1e-5, rtol=1e-5)
            for (n1, p1), (_, p2) in zip(m_full.named_parameters(), m_chunk.named_parameters()):
                assert p1.grad is not None and p2.grad is not None, f"Missing grad for {n1}"
                assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-5), f"Grad mismatch for {n1}"


def test_causal_event_gqa_right_padded_fast_path() -> None:
    import copy
    from liquid_mania.model.cfc_decoder import CausalEventGQABlock

    torch.manual_seed(55)
    bsz, n_len, d_model, d_cond = 2, 19, 32, 16
    base = CausalEventGQABlock(d_model=d_model, d_cond=d_cond, n_heads=4, n_kv_heads=2, dropout=0.0).train()

    x_base = torch.randn(bsz, n_len, d_model)
    cond_base = torch.randn(bsz, d_cond)
    event_mask = torch.ones(bsz, n_len, dtype=torch.bool)
    event_mask[0, 12:] = False
    event_mask[1, 16:] = False

    m_fast = copy.deepcopy(base).train()
    m_mask = copy.deepcopy(base).train()

    x1 = x_base.clone().requires_grad_(True)
    c1 = cond_base.clone().requires_grad_(True)
    o1 = m_fast(x1, c1, event_mask=event_mask, right_padded=True)
    o1.pow(2).mean().backward()

    x2 = x_base.clone().requires_grad_(True)
    c2 = cond_base.clone().requires_grad_(True)
    o2 = m_mask(x2, c2, event_mask=event_mask, right_padded=False)
    o2.pow(2).mean().backward()

    assert torch.allclose(o1, o2, atol=1e-5, rtol=1e-5)
    assert torch.allclose(x1.grad, x2.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(c1.grad, c2.grad, atol=1e-5, rtol=1e-5)
    for (n1, p1), (_, p2) in zip(m_fast.named_parameters(), m_mask.named_parameters()):
        assert p1.grad is not None and p2.grad is not None, f"Missing grad for {n1}"
        assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-5), f"Grad mismatch for {n1}"


def test_fast_cfc_autograd_matches_ncps_and_gradcheck() -> None:
    import copy
    from ncps.torch import CfC
    from liquid_mania.model.fast_cfc import _FastCfCMixedFn, can_use_fast_cfc, fast_cfc_forward

    torch.manual_seed(77)
    bsz, d_cfc = 3, 48
    cfc_ref = CfC(input_size=d_cfc, units=d_cfc, return_sequences=True, batch_first=True, mixed_memory=True)
    assert can_use_fast_cfc(cfc_ref)

    for n_len in (25, 0):
        x_base = torch.randn(bsz, n_len, d_cfc)
        h0_base = torch.randn(bsz, d_cfc)
        c0_base = torch.randn(bsz, d_cfc)
        ts_2d = torch.rand(bsz, n_len).clamp(0.01, 2.0)
        ts_3d = ts_2d.unsqueeze(-1).expand(-1, -1, d_cfc)

        for ts_in in (ts_3d, ts_2d):
            if n_len == 0:
                m_fast = copy.deepcopy(cfc_ref)
                o_fast, (h_fast, c_fast) = fast_cfc_forward(m_fast, x_base, timespans=ts_in)
                assert o_fast.shape == (bsz, 0, d_cfc)
                assert h_fast.shape == (bsz, d_cfc) and c_fast.shape == (bsz, d_cfc)
                continue

            m1 = copy.deepcopy(cfc_ref)
            m2 = copy.deepcopy(cfc_ref)
            x1 = x_base.clone().requires_grad_(True)
            h1_in = h0_base.clone().requires_grad_(True)
            c1_in = c0_base.clone().requires_grad_(True)
            x2 = x_base.clone().requires_grad_(True)
            h2_in = h0_base.clone().requires_grad_(True)
            c2_in = c0_base.clone().requires_grad_(True)

            ts_ncps = ts_in.unsqueeze(-1).expand(-1, -1, d_cfc) if ts_in.ndim == 2 else ts_in
            o1, (h1, c1) = m1(x1, hx=(h1_in, c1_in), timespans=ts_ncps)
            (o1.pow(2).mean() + h1.pow(2).mean() * 0.1 + c1.pow(2).mean() * 0.05).backward()

            o2, (h2, c2) = fast_cfc_forward(m2, x2, timespans=ts_in, hx=(h2_in, c2_in))
            (o2.pow(2).mean() + h2.pow(2).mean() * 0.1 + c2.pow(2).mean() * 0.05).backward()

            assert torch.allclose(o1, o2, atol=1e-5, rtol=1e-5)
            assert torch.allclose(h1, h2, atol=1e-5, rtol=1e-5)
            assert torch.allclose(c1, c2, atol=1e-5, rtol=1e-5)
            assert torch.allclose(x1.grad, x2.grad, atol=1e-5, rtol=1e-5)
            assert torch.allclose(h1_in.grad, h2_in.grad, atol=1e-5, rtol=1e-5)
            assert torch.allclose(c1_in.grad, c2_in.grad, atol=1e-5, rtol=1e-5)
            for (n1, p1), (_, p2) in zip(m1.named_parameters(), m2.named_parameters()):
                assert p1.grad is not None and p2.grad is not None, f"Missing grad for {n1}"
                assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-5), f"Grad mismatch for {n1}"

    # Finite-difference gradcheck in float64 across all 9 inputs including timespans
    n_gc, b_gc, d_gc, h_gc = 4, 2, 4, 3
    gc_inputs = (
        torch.randn(n_gc, b_gc, 4 * d_gc, dtype=torch.float64, requires_grad=True),
        torch.randn(n_gc, b_gc, h_gc, dtype=torch.float64, requires_grad=True),
        torch.rand(n_gc, b_gc, 1, dtype=torch.float64).clamp(0.05, 1.5).requires_grad_(True),
        torch.randn(b_gc, d_gc, dtype=torch.float64, requires_grad=True),
        torch.randn(b_gc, d_gc, dtype=torch.float64, requires_grad=True),
        torch.randn(4 * d_gc, d_gc, dtype=torch.float64, requires_grad=True),
        torch.randn(h_gc, d_gc, dtype=torch.float64, requires_grad=True),
        torch.randn(4 * d_gc, h_gc, dtype=torch.float64, requires_grad=True),
        torch.randn(4 * d_gc, dtype=torch.float64, requires_grad=True),
    )
    assert torch.autograd.gradcheck(_FastCfCMixedFn.apply, gc_inputs, eps=1e-6, atol=1e-4, rtol=1e-4)


