from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from liquid_mania.config import load_yaml_config
from liquid_mania.data.dataset import LiquidManiaDataset, collate_mania_batch
from liquid_mania.model.cfc_decoder import LiquidHawkesTimeHead, gather_continuous
from liquid_mania.model.encoder import HybridLiquidEncoder
from liquid_mania.model.liquid_mania_net import HybridLiquidManiaNet
from liquid_mania.protocol.schema import STATE_LN_HEAD, STATE_LN_TAIL, STATE_TAP
from liquid_mania.protocol.timing import estimate_timing_from_logits
from liquid_mania.training.losses import LiquidManiaLoss


def test_v2_m_tier_parameter_budget() -> None:
    cfg = load_yaml_config(
        Path("configs/model_4k_stems_v2.yaml"),
        Path("configs/train_colab_l4_v2.yaml"),
    )
    model = HybridLiquidManiaNet(cfg.protocol, cfg.model)
    n_params = model.count_parameters()
    assert 20_000_000 <= n_params <= 36_000_000, f"Unexpected M-tier param count: {n_params:,}"


def test_gather_continuous_and_hawkes_gradcheck() -> None:
    torch.manual_seed(0)
    seq = torch.randn(2, 16, 4, dtype=torch.float64, requires_grad=True)
    pos = torch.tensor([[1.25, 5.75, 14.5], [0.5, 8.2, 12.1]], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(gather_continuous, (seq, pos), eps=1e-6, atol=1e-4)

    head = LiquidHawkesTimeHead(
        d_cfc=16, d_model=16, d_cond=8, max_keycount=4, hawkes_dim=8, quad_points=8
    ).double().eval()
    h_out = torch.randn(1, 5, 16, dtype=torch.float64, requires_grad=True)
    enc_out = torch.randn(1, 40, 16, dtype=torch.float64, requires_grad=True)
    t_sec = torch.tensor([[0.05, 0.12, 0.21, 0.29, 0.36]], dtype=torch.float64)
    lane_states = torch.zeros(1, 5, 4, dtype=torch.long)
    active_ln = torch.zeros(1, 5, 4, dtype=torch.float64)
    stem_probs = torch.full((1, 5, 4), 0.25, dtype=torch.float64)
    cond_emb = torch.randn(1, 8, dtype=torch.float64, requires_grad=True)

    def _fn(h: torch.Tensor, e: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return head.compute_nll(h, e, t_sec, lane_states, active_ln, stem_probs, c, fps=100.0)

    assert torch.autograd.gradcheck(_fn, (h_out, enc_out, cond_emb), eps=1e-6, atol=1e-4)


def test_synthetic_hawkes_tpp_learns_sub10ms_rhythms_and_breaks() -> None:
    torch.manual_seed(7)
    head = LiquidHawkesTimeHead(
        d_cfc=32, d_model=32, d_cond=16, max_keycount=4, hawkes_dim=16, quad_points=12
    )
    opt = torch.optim.AdamW(head.parameters(), lr=3e-3)

    # Rhythm with 53.8ms sextuplets (beyond 80ms floor), 107.5ms triplets, and a 1.2s break
    times = [0.500]
    for _ in range(8):
        times.append(times[-1] + 0.0538)
    times.append(times[-1] + 1.200)
    for _ in range(8):
        times.append(times[-1] + 0.1075)
    t_len = int(math.ceil((times[-1] + 0.5) * 100.0))

    enc = torch.randn(1, t_len, 32) * 0.1
    for t in times:
        f = int(round(t * 100.0))
        enc[0, max(0, f - 1) : min(t_len, f + 2), :4] += 2.5
    h_out = torch.randn(1, len(times), 32) * 0.1
    t_sec = torch.tensor(times, dtype=torch.float32).unsqueeze(0)
    lane_states = torch.zeros(1, len(times), 4, dtype=torch.long)
    active_ln = torch.zeros(1, len(times), 4, dtype=torch.float32)
    stem_probs = torch.full((1, len(times), 4), 0.25)
    cond_emb = torch.zeros(1, 16)

    head.train()
    nll0 = float(head.compute_nll(h_out, enc, t_sec, lane_states, active_ln, stem_probs, cond_emb, fps=100.0).item())
    for _ in range(25):
        opt.zero_grad()
        loss = head.compute_nll(h_out, enc, t_sec, lane_states, active_ln, stem_probs, cond_emb, fps=100.0)
        loss.backward()
        opt.step()
    head.eval()
    nll1 = float(head.compute_nll(h_out, enc, t_sec, lane_states, active_ln, stem_probs, cond_emb, fps=100.0).item())
    assert math.isfinite(nll0) and math.isfinite(nll1) and nll1 < nll0 - 0.5


def test_v2_end_to_end_forward_backward_losses_and_continuous_cfg_decode(tmp_path: Path) -> None:
    cfg = load_yaml_config(
        Path("configs/model_4k_stems_v2.yaml"),
        Path("configs/train_colab_l4_v2.yaml"),
    )
    cfg.model.d_model = 48
    cfg.model.d_cond = 24
    cfg.model.d_cfc = 48
    cfg.model.n_conv_layers = 2
    cfg.model.n_gqa_layers = 1
    cfg.model.event_gqa_layers = 1
    cfg.model.d_lane_ar = 16
    cfg.model.hawkes_dim = 16
    cfg.model.hawkes_quad_points = 8

    # Build minimal synthetic 4-stem shard with timestamps_ms and verify dataset v2 targets
    t_len = 320
    audio_feat = torch.randn(t_len, 192, dtype=torch.float16)
    ts_ms = torch.arange(200, 2200, 120, dtype=torch.int32)
    n_ev = len(ts_ms)
    frame_idx = (ts_ms.float() / 10.0).round().to(torch.int32)
    dt_sec = torch.full((n_ev,), 0.12, dtype=torch.float32)
    dt_beats = torch.full((n_ev,), 0.25, dtype=torch.float32)
    lane_states = torch.zeros(n_ev, 4, dtype=torch.long)
    lane_states[:, 0] = STATE_TAP
    lane_states[2, 1] = STATE_LN_HEAD
    lane_states[5, 1] = STATE_LN_TAIL
    active_ln = torch.zeros(n_ev, 4, dtype=torch.float32)
    active_ln[3:6, 1] = 1.0
    ln_held = torch.zeros(n_ev, 4, dtype=torch.float32)
    ln_held[3:6, 1] = 0.2

    shard = [
        {
            "song_id": "v2_syn",
            "beatmapset_id": "1",
            "duration_ms": 3200,
            "audio_feat": audio_feat,
            "charts": [
                {
                    "beatmap_id": "101",
                    "keycount": 4,
                    "tier": "core",
                    "cond_vec": torch.zeros(57, dtype=torch.float32),
                    "timestamps_ms": ts_ms,
                    "frame_idx": frame_idx,
                    "dt_sec": dt_sec,
                    "dt_beats": dt_beats,
                    "lane_states": lane_states,
                    "active_ln_mask": active_ln,
                    "ln_held_sec": ln_held,
                    "onset_target": torch.zeros(t_len, dtype=torch.float32),
                    "density_target": torch.full((t_len,), 0.2, dtype=torch.float32),
                    "sv_target": torch.zeros(t_len, dtype=torch.float32),
                    "beat_target": torch.zeros(t_len, dtype=torch.float32),
                    "downbeat_target": torch.zeros(t_len, dtype=torch.float32),
                    "local_diff_target": torch.full((t_len,), 0.3, dtype=torch.float32),
                }
            ],
        }
    ]
    torch.save(shard, tmp_path / "shard_0000.pt")

    ds = LiquidManiaDataset(
        shard_dir=tmp_path,
        timing_input_dropout_prob=0.5,
        sharp_onset_sigma=0.6,
        compute_section_and_stem_targets=True,
    )
    batch = collate_mania_batch([ds[0], ds[0]])
    assert batch["timing_in"].shape == (2, t_len, 3)
    assert batch["section_energy_target"].shape == (2, t_len)
    assert batch["section_boundary_target"].shape == (2, t_len)
    assert batch["stem_focus_target"].shape == (2, n_ev, 4)

    model = HybridLiquidManiaNet(cfg.protocol, cfg.model)
    criterion = LiquidManiaLoss(cfg.train)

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
        scheduled_sampling_prob=0.2,
        event_time_sec=batch["event_time_sec"],
        timing_in=batch["timing_in"],
        ss_logit_bias=-torch.log(criterion.class_weights),
    )
    loss, metrics = criterion(out, batch)
    assert torch.isfinite(loss)
    assert metrics["loss_tpp"] > 0.0
    assert metrics["loss_stem_focus"] >= 0.0
    loss.backward()

    model.eval()
    gen = model.generate_from_features(
        audio_feat=torch.randn(t_len, 192),
        cond_vec=torch.ones(57) * 0.5,
        keycount=4,
        bpm=160.0,
        snap_divisor=0,
        cfg_scale=1.5,
        time_temperature=0.5,
    )
    ts_out = gen["timestamps_ms"]
    ls_out = gen["lane_states"]
    assert len(ts_out) == len(ls_out)
    assert len(ts_out) > 0
    if len(ts_out) > 1:
        assert torch.all(ts_out[1:] > ts_out[:-1])
    # Verify strict LN legality
    holding = [False] * 4
    for row in ls_out.tolist():
        for lane, act in enumerate(row):
            if act == STATE_LN_TAIL:
                assert holding[lane]
                holding[lane] = False
            elif act in (STATE_TAP, STATE_LN_HEAD):
                assert not holding[lane]
                if act == STATE_LN_HEAD:
                    holding[lane] = True


def test_subframe_parabolic_beat_refinement_accuracy() -> None:
    # True beats every 373.5ms (not aligned to 10ms frames!) -> 160.64 BPM
    fps = 100.0
    t_len = 2000
    f = torch.arange(t_len, dtype=torch.float32)
    beat_probs = torch.zeros(t_len, dtype=torch.float32)
    true_ms = 504.0
    while true_ms < 19000.0:
        center = true_ms * fps / 1000.0
        beat_probs = torch.maximum(beat_probs, torch.exp(-0.5 * ((f - center) / 2.2) ** 2))
        true_ms += 373.5
    logits = torch.logit(beat_probs.clamp(1e-4, 1.0 - 1e-4))
    tps = estimate_timing_from_logits(logits, fps=fps)
    assert len(tps) >= 1
    est_bpm = 60000.0 / tps[0].beat_length
    assert abs(est_bpm - (60000.0 / 373.5)) < 0.5


def test_compiled_encoder_varying_lengths_no_constraint_violation() -> None:
    torch.manual_seed(0)
    enc = HybridLiquidEncoder(
        audio_dim=32,
        d_cond=16,
        d_model=32,
        n_conv_layers=2,
        conv_dilations=[1, 2],
        conv_kernel_size=5,
        downsample_factor=16,
        n_gqa_layers=1,
        n_heads=4,
        n_kv_heads=2,
        dropout=0.0,
        grad_checkpoint=True,
        grad_checkpoint_layers=2,
        use_timing_input=True,
        encoder_bicfc=True,
    )
    enc.compile_conv_blocks(dynamic=True, backend="aot_eager")
    enc.train()

    for bsz, seq_len in ((2, 128), (2, 192), (1, 96)):
        audio = torch.randn(bsz, seq_len, 32, requires_grad=True)
        cond_emb = torch.randn(bsz, 16, requires_grad=True)
        frame_mask = torch.ones(bsz, seq_len, dtype=torch.bool)
        timing_in = torch.zeros(bsz, seq_len, 3)
        out = enc(audio, cond_emb, frame_mask=frame_mask, timing_in=timing_in)
        assert out.shape == (bsz, seq_len, 32)
        assert torch.isfinite(out).all()
        out.mean().backward()
        enc.zero_grad(set_to_none=True)


def test_vectorized_hawkes_sampler_cdf_accuracy_and_cfg() -> None:
    import torch.nn.functional as F

    head = LiquidHawkesTimeHead(
        d_cfc=16, d_model=16, d_cond=8, max_keycount=4, hawkes_dim=8, quad_points=8
    ).eval()
    with torch.no_grad():
        for p in head.parameters():
            p.zero_()

    h_1 = torch.zeros(1, 16)
    lanes_1 = torch.zeros(1, 4, dtype=torch.long)
    active_1 = torch.zeros(1, 4)
    stem_1 = torch.full((1, 4), 0.25)
    cond_1 = torch.zeros(1, 8)
    k_all_1 = torch.zeros(1, 800, 8)

    # Constant intensity: softplus(bias) + 1e-5; refractory = softplus(0) = ln(2) decay over 25ms
    # Set param_proj.bias refractory slot to -30 so softplus(-30) ~ 0, isolating pure constant rate.
    bias_idx = head.hawkes_dim * 3
    refr_idx = head.hawkes_dim * 3 + 1
    with torch.no_grad():
        head.param_proj.bias[refr_idx] = -30.0

        # 1) Short interval (< 0.5s): bias = 1.5
        head.param_proj.bias[bias_idx] = 1.5
    lam_short = float(F.softplus(torch.tensor(1.5)).item()) + 1e-5
    t_short = head.sample_next_time_sec(
        h_1, lanes_1, active_1, stem_1, cond_1, k_all_1,
        t_cur_sec=1.0, max_time_sec=6.0, fps=100.0, cfg_scale=1.0, time_temperature=0.0,
    )
    assert t_short is not None
    assert abs((t_short - 1.0) - (math.log(2.0) / lam_short)) < 0.01

    # 2) Long interval crossing chunk boundary (> 2.0s): bias = -1.5
    with torch.no_grad():
        head.param_proj.bias[bias_idx] = -1.5
    lam_long = float(F.softplus(torch.tensor(-1.5)).item()) + 1e-5
    t_long = head.sample_next_time_sec(
        h_1, lanes_1, active_1, stem_1, cond_1, k_all_1,
        t_cur_sec=0.5, max_time_sec=7.0, fps=100.0, cfg_scale=1.0, time_temperature=0.0,
    )
    assert t_long is not None and (t_long - 0.5) > 2.0
    assert abs((t_long - 0.5) - (math.log(2.0) / lam_long)) < 0.025

    # 3) CFG (bsz=2) combining distinct cond vs uncond biases
    with torch.no_grad():
        head.param_proj.bias[bias_idx] = 0.0
        # Make state_mlp output channel 0 linear in cond_emb[:, 0] -> base_bias
        head.state_mlp[0].weight.zero_()
        head.state_mlp[0].bias.zero_()
        head.state_mlp[0].weight[0, -8] = 1.0
        head.state_mlp[1].weight.fill_(1.0)
        head.param_proj.weight.zero_()
        head.param_proj.weight[bias_idx, 0] = 1.0

    cond_2 = torch.zeros(2, 8)
    cond_2[0, 0] = 2.0
    cond_2[1, 0] = 0.5
    h_2 = torch.zeros(2, 16)
    lanes_2 = torch.zeros(2, 4, dtype=torch.long)
    active_2 = torch.zeros(2, 4)
    stem_2 = torch.full((2, 4), 0.25)
    k_all_2 = torch.zeros(2, 800, 8)
    f_r, _, _, b_2, _ = head._project_state_params(
        h_2.unsqueeze(1), lanes_2.unsqueeze(1), active_2.unsqueeze(1), stem_2.unsqueeze(1), cond_2
    )
    lam_c = float(F.softplus(b_2[0, 0]).item()) + 1e-5
    lam_u = float(F.softplus(b_2[1, 0]).item()) + 1e-5
    cfg_scale = 1.6
    lam_eff = math.exp(math.log(lam_u) + cfg_scale * (math.log(lam_c) - math.log(lam_u)))
    t_cfg = head.sample_next_time_sec(
        h_2, lanes_2, active_2, stem_2, cond_2, k_all_2,
        t_cur_sec=0.2, max_time_sec=6.0, fps=100.0, cfg_scale=cfg_scale, time_temperature=0.0,
    )
    assert t_cfg is not None
    assert abs((t_cfg - 0.2) - (math.log(2.0) / lam_eff)) < 0.015

    # 4) min_step_sec guard prevents double-triggering inside a high-intensity peak
    with torch.no_grad():
        head.state_mlp[0].weight.zero_()
        head.param_proj.weight.zero_()
        head.param_proj.bias[bias_idx] = 4.0  # very high ~4.02/s -> would fire early without min_step_sec
        head.param_proj.bias[refr_idx] = -30.0
    t_min = head.sample_next_time_sec(
        h_1, lanes_1, active_1, stem_1, cond_1, k_all_1,
        t_cur_sec=1.0, max_time_sec=6.0, fps=100.0, cfg_scale=1.0, time_temperature=0.0, min_step_sec=0.06,
    )
    assert t_min is not None and (t_min - 1.0) >= 0.06 - 1e-6


def test_anti_bullet_cooldown_and_per_section_cond() -> None:
    from liquid_mania.protocol.schema import STATE_EMPTY

    cfg = load_yaml_config(Path("configs/model_4k_stems_v2.yaml"), Path("configs/train_colab_l4_v2.yaml"))
    cfg.model.d_model = 32
    cfg.model.d_cond = 16
    cfg.model.d_cfc = 32
    cfg.model.n_conv_layers = 1
    cfg.model.n_gqa_layers = 1
    cfg.model.event_gqa_layers = 1
    cfg.model.d_lane_ar = 16
    cfg.model.hawkes_dim = 8
    cfg.model.hawkes_quad_points = 8

    model = HybridLiquidManiaNet(cfg.protocol, cfg.model).eval()
    # Bias lane 0 heavily towards TAP while keeping LN-head rare
    with torch.no_grad():
        model.decoder.lane_head.out_proj.bias.copy_(torch.tensor([-0.5, 4.0, -4.0, -4.0]))

    audio = torch.randn(500, cfg.protocol.audio_dim)
    cond = torch.zeros(cfg.protocol.cond_dim)
    secs = [
        (0.0, 2.5, torch.zeros(cfg.protocol.cond_dim)),
        (2.5, 5.0, torch.ones(cfg.protocol.cond_dim) * 0.5),
    ]
    gen = model.generate_from_features(
        audio_feat=audio,
        cond_vec=cond,
        keycount=4,
        bpm=180.0,
        snap_divisor=0,
        cfg_scale=1.4,
        time_temperature=0.0,
        min_event_gap_ms=48.0,
        min_same_lane_gap_ms=110.0,
        section_cond_vecs=secs,
    )
    ts = gen["timestamps_ms"].tolist()
    ls = gen["lane_states"].tolist()
    assert len(ts) >= 2
    # Enforce minimum inter-event gap
    for a, b in zip(ts, ts[1:]):
        assert b - a >= 47
    # Enforce per-lane cooldown across consecutive hits (TAP/LN_HEAD)
    last_hit = [-1e9] * 4
    holding = [False] * 4
    for t_val, row in zip(ts, ls):
        for lane, act in enumerate(row):
            if act == STATE_LN_TAIL:
                assert holding[lane]
                holding[lane] = False
            elif act in (STATE_TAP, STATE_LN_HEAD):
                assert not holding[lane]
                assert (t_val - last_hit[lane]) >= 109
                last_hit[lane] = t_val
                if act == STATE_LN_HEAD:
                    holding[lane] = True
            else:
                assert act == STATE_EMPTY
