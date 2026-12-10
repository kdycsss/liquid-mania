"""TDD suite for Liquid-Mania v4.3.1 upgrades:
1. 25 ms same-lane physical refractory legality mask (generate / rollout / PPO exact parity).
2. Gentle, wide-tolerance 4K local ergonomics soft guardrails (OHT/split, OHjump, 8th anchor).
3. v4.3.1 asymmetric stream under-mapping fix, Jumpstream-friendly stream r_pattern, & un-saturated r_tech.
4. Style-major balanced prompt sampling (1/3 stream : 1/3 chordstream : 1/3 jacks) for GRPO.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from liquid_mania.v4.eval.diagnostics import compute_offline_diagnostics
from liquid_mania.v4.eval.grpo_reward import compute_grpo_reward
from liquid_mania.v4.eval.schema import AudioSalience, CalibrationConfig, EvalChart, OfflineDiagnostics
from liquid_mania.v4.model.liquid_decoder import (
    SAME_LANE_REFRACTORY_MS,
    compute_causal_lane_last_tap_ms,
    compute_chord_legality_mask,
)
from liquid_mania.v4.model.liquid_v4_net import _compute_blocked_and_legal_np
from liquid_mania.v4.timing.interface import BeatGrid, RedLine
from liquid_mania.v4.training.trainer_grpo import compute_style_balanced_probs


def _dummy_calibration() -> CalibrationConfig:
    return CalibrationConfig(
        calibration_split="train",
        active_hole_p99_beats=32.0,
        boundary_uncovered_p99_beats=100.0,
        mechanical_loop_p99_bars=3,
        dan_median_sunny_sr={"alpha": 6.5, "beta": 6.8},
        layer_a_quantiles={},
        train_ref_lag_ms=26.0,
        reward_version="v4.3",
        fast_vibro_p99_streak_75=7,
        fast_vibro_p99_streak_95=26,
        drumless_4k_p99=0.38,
        train_mj_p25=0.05,
        train_lj_p25=0.09,
        train_tech_p25=0.685,
    )


def _dummy_diag(**overrides) -> OfflineDiagnostics:
    base = dict(
        prec_no_air=0.55,
        recall_skeleton=0.92,
        max_active_gap_beats=2.0,
        boundary_uncovered_beats=2.0,
        accent_corr=0.60,
        layer_consistency=0.15,
        section_consistency=0.85,
        section_contrast=0.65,
        sunny_sr=6.5,
        osu_mania_sr=None,
        note_count=2000,
        ln_count=0,
        stub_ln_count=0,
        mechanical_loop_bars=1,
        anchor_excess_ratio=0.05,
        illegal_snap_flip_rate=0.0,
        pr_corr=0.0,
        minijack_spacing_ok=0.8,
        wrist_degen_ratio=0.0,
        fast_vibro_max_streak=2,
        fast_jack_95_max_streak=3,
        windowed_sr_p10=5.5,
        drum_density_corr=0.65,
        drumless_4k_ratio=0.0,
        consec_jack_ratio=0.08,
        chord_1k_ratio=0.60,
        chord_2k_ratio=0.35,
        chord_3k_plus_ratio=0.05,
        fast_minijack_ratio=0.05,
        longjack_run_ratio=0.0,
        structure_boundary_alignment=0.75,
        rest_section_compliance=1.0,
        active_consec_jack_ratio=0.08,
        active_chord_1k_ratio=0.60,
        active_chord_2k_ratio=0.35,
        active_chord_3k_plus_ratio=0.05,
        active_fast_minijack_ratio=0.05,
        active_longjack_run_ratio=0.0,
        tech_complexity_score=0.70,
        oht_excess_ratio=0.0,
        ohjump_ratio=0.45,
        jump_row_count=100,
        fast_gap1_anchor_max_run=6,
    )
    base.update(overrides)
    return OfflineDiagnostics(**base)


def _dummy_chart(**overrides) -> EvalChart:
    grid = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=180.0, meter=4)])
    base = dict(
        start_ms=np.array([0.0, 100.0], dtype=np.float64),
        end_ms=np.array([0.0, 100.0], dtype=np.float64),
        lane=np.array([0, 1], dtype=np.uint8),
        is_ln=np.array([False, False], dtype=bool),
        hitsound=np.array([0, 0], dtype=np.uint8),
        volume=np.array([80, 80], dtype=np.uint8),
        beat_grid=grid,
        rc_ln_mode="pure_rice",
        target_sunny_sr=6.5,
        style_major="chordstream",
        style_subtype="jumpstream",
        style_tech=False,
    )
    base.update(overrides)
    return EvalChart(**base)


def test_same_lane_refractory_25ms_numpy_and_torch_parity() -> None:
    assert SAME_LANE_REFRACTORY_MS == pytest.approx(25.0)

    # Sequence of 4 steps:
    # step 0: t=100ms, lane 0
    # step 1: t=115ms (dt=15ms < 25ms) -> lane 0 MUST be blocked; lanes 1,2,3 legal!
    # step 2: t=124ms (lane 0 dt=24ms < 25ms; lane 1,2,3 tapped at 115ms -> dt=9ms < 25ms!) -> ALL 4 blocked -> fallback unblocks oldest lane (lane 0, t=100ms)!
    # step 3: t=175ms (dt >= 50ms everywhere -> 300 BPM 1/4 vibro!) -> ALL 4 legal!
    t_after = torch.tensor([[100.0, 115.0, 124.0, 175.0]], dtype=torch.float64)
    is_note = torch.tensor([[True, True, True, True]], dtype=torch.bool)
    active = torch.tensor(
        [
            [
                [True, False, False, False],  # step 0: lane 0
                [False, True, True, True],    # step 1: lanes 1,2,3
                [True, False, False, False],  # step 2: lane 0 (oldest!)
                [True, True, False, False],   # step 3: lanes 0,1
            ]
        ],
        dtype=torch.bool,
    )
    last_tap_prev = compute_causal_lane_last_tap_ms(t_after, is_note, active)
    assert torch.all(torch.isneginf(last_tap_prev[0, 0]))
    assert float(last_tap_prev[0, 1, 0]) == pytest.approx(100.0)
    assert float(last_tap_prev[0, 2, 0]) == pytest.approx(100.0)
    assert float(last_tap_prev[0, 2, 1]) == pytest.approx(115.0)

    hold_end = torch.full((1, 4, 4), float("-inf"), dtype=torch.float64)
    b_after = t_after / 333.333
    legal_t, blocked_t = compute_chord_legality_mask(
        hold_end,
        b_after,
        release_buf_b=0.25,
        lane_last_tap_ms_prev=last_tap_prev,
        cur_t_ms=t_after,
        min_same_lane_ms=SAME_LANE_REFRACTORY_MS,
    )

    # Verify exact step-by-step parity with NumPy _compute_blocked_and_legal_np
    for s in range(4):
        b_np, leg_np = _compute_blocked_and_legal_np(
            hold_end[0, s].numpy(),
            float(b_after[0, s]),
            0.25,
            lane_last_hit_ms=last_tap_prev[0, s].numpy(),
            t_cur_ms=float(t_after[0, s]),
            min_same_lane_ms=SAME_LANE_REFRACTORY_MS,
        )
        np.testing.assert_array_equal(b_np, blocked_t[0, s].numpy())
        np.testing.assert_array_equal(leg_np, legal_t[0, s].numpy())

    # Step 1: lane 0 blocked, lanes 1/2/3 free
    assert blocked_t[0, 1].tolist() == [True, False, False, False]
    # Step 2: all 4 < 25ms, oldest lane (0, t=100ms) unblocked cleanly!
    assert blocked_t[0, 2].tolist() == [False, True, True, True]
    assert bool(legal_t[0, 2].any())
    # Step 3: 51ms after step 2 -> ALL 4 free (zero impact on 300 BPM 1/4 vibro!)
    assert blocked_t[0, 3].tolist() == [False, False, False, False]


def test_refractory_fallback_never_violates_active_ln_hold() -> None:
    # Lane 0 is held by active LN (end_b = 10.0, cur_b = 1.0) even though its last_tap is oldest (t=0ms).
    # Lanes 1,2,3 had taps at t=110, 112, 114 ms; cur_t = 120 ms (all < 25 ms).
    # Fallback MUST unblock lane 1 (oldest non-LN-blocked lane), NOT lane 0!
    hold_end = torch.tensor([[10.0, float("-inf"), float("-inf"), float("-inf")]], dtype=torch.float64)
    b_cur = torch.tensor([1.0], dtype=torch.float64)
    last_tap = torch.tensor([[0.0, 110.0, 112.0, 114.0]], dtype=torch.float64)
    cur_t = torch.tensor([120.0], dtype=torch.float64)

    legal_t, blocked_t = compute_chord_legality_mask(
        hold_end,
        b_cur,
        release_buf_b=0.25,
        lane_last_tap_ms_prev=last_tap,
        cur_t_ms=cur_t,
        min_same_lane_ms=25.0,
    )
    assert blocked_t[0].tolist() == [True, False, True, True]
    b_np, leg_np = _compute_blocked_and_legal_np(
        hold_end[0].numpy(), 1.0, 0.25, lane_last_hit_ms=last_tap[0].numpy(), t_cur_ms=120.0, min_same_lane_ms=25.0
    )
    np.testing.assert_array_equal(b_np, blocked_t[0].numpy())
    np.testing.assert_array_equal(leg_np, legal_t[0].numpy())


def test_diagnostics_computes_gentle_local_ergonomics() -> None:
    # Construct a chart with a 12-row left-hand OHT (0,1,0,1...) at 100ms spacing + 10 jumps (8 OHjumps [0,1])
    grid = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=150.0, meter=4)])
    starts: list[float] = []
    lanes: list[int] = []
    t = 1000.0
    for i in range(12):
        starts.append(t)
        lanes.append(i % 2)  # left-hand OHT 0,1,0,1... (12 rows >= 10 threshold!)
        t += 100.0
    t += 500.0
    for i in range(10):
        # 8 same-hand jumps [0,1], 2 split jumps [0,3]
        if i < 8:
            starts.extend([t, t])
            lanes.extend([0, 1])
        else:
            starts.extend([t, t])
            lanes.extend([0, 3])
        t += 200.0

    s_arr = np.asarray(starts, dtype=np.float64)
    l_arr = np.asarray(lanes, dtype=np.uint8)
    chart = EvalChart(
        start_ms=s_arr,
        end_ms=s_arr.copy(),
        lane=l_arr,
        is_ln=np.zeros_like(l_arr, dtype=bool),
        hitsound=np.zeros_like(l_arr, dtype=np.uint8),
        volume=np.full_like(l_arr, 80, dtype=np.uint8),
        beat_grid=grid,
    )
    t_sal = np.arange(0.0, 6000.0, 10.0, dtype=np.float64)
    sal = AudioSalience(
        times_ms=t_sal,
        band_flux=np.ones((t_sal.size, 4), dtype=np.float32) * 0.5,
        salience=np.ones(t_sal.size, dtype=np.float32) * 0.5,
        frame_rms_db=np.full(t_sal.size, -10.0, dtype=np.float32),
        active_mask=np.ones(t_sal.size, dtype=bool),
        peak_times_ms=np.arange(1000.0, 5000.0, 100.0, dtype=np.float64),
        skeleton_times_ms=np.arange(1000.0, 5000.0, 200.0, dtype=np.float64),
        melody_pitch_hz=np.full(t_sal.size, 440.0, dtype=np.float32),
    )
    from liquid_mania.v4.audio_ssm import AudioSSMResult
    ssm = AudioSSMResult(
        matched_prior_bar=np.array([-1, -1, -1, -1], dtype=np.int32),
        matched_prior_sim=np.zeros(4, dtype=np.float32),
        adjacent_bar_sim=np.zeros(4, dtype=np.float32),
        novelty=np.zeros(4, dtype=np.float32),
    )
    diag = compute_offline_diagnostics(chart, waveform=None, sample_rate=48000, audio_ssm=ssm, salience=sal)
    # 12 of 22 rows are in the >=10-row OHT run
    assert diag.oht_excess_ratio == pytest.approx(12.0 / 22.0, abs=1e-4)
    assert diag.ohjump_ratio == pytest.approx(0.80, abs=1e-4)
    assert diag.jump_row_count == 10
    assert diag.fast_gap1_anchor_max_run >= 6


def test_v431_reward_gentle_ergo_stream_undermap_and_tech() -> None:
    cal = _dummy_calibration()

    # 1. Wide tolerance: comfortable human ergonomics (oht=0.03, ohjump=0.55, anchor_run=9) => ZERO penalty!
    ch_cs = _dummy_chart(style_major="chordstream", style_subtype="jumpstream", target_sunny_sr=6.5)
    d_clean = _dummy_diag(oht_excess_ratio=0.0, ohjump_ratio=0.40, fast_gap1_anchor_max_run=5)
    d_mild = _dummy_diag(oht_excess_ratio=0.03, ohjump_ratio=0.55, fast_gap1_anchor_max_run=9)
    d_extreme = _dummy_diag(oht_excess_ratio=0.25, ohjump_ratio=0.90, fast_gap1_anchor_max_run=20)

    r_clean = compute_grpo_reward(ch_cs, d_clean, 0.90, cal, reward_profile="v4.3.1")
    r_mild = compute_grpo_reward(ch_cs, d_mild, 0.90, cal, reward_profile="v4.3.1")
    r_ext = compute_grpo_reward(ch_cs, d_extreme, 0.90, cal, reward_profile="v4.3.1")
    assert r_mild.r_env == pytest.approx(r_clean.r_env, abs=1e-6)
    # Extreme bad flow is penalized, yet smoothly bounded (<= 0.06 impact, never cliff!)
    assert 0.02 < (r_clean.r_env - r_ext.r_env) <= 0.07

    # 2. Stream allows normal jumpstream 1K ratio (0.58 -> full r_style=1.0) AND penalizes under-mapping > over-mapping!
    ch_st = _dummy_chart(style_major="stream", style_subtype="minitrills", target_sunny_sr=7.0)
    d_st_ok = _dummy_diag(sunny_sr=7.0, windowed_sr_p10=6.0, active_chord_1k_ratio=0.58, active_consec_jack_ratio=0.10)
    d_st_under = _dummy_diag(sunny_sr=5.8, windowed_sr_p10=4.8, active_chord_1k_ratio=0.58, active_consec_jack_ratio=0.10)
    d_st_over = _dummy_diag(sunny_sr=8.2, windowed_sr_p10=6.5, active_chord_1k_ratio=0.58, active_consec_jack_ratio=0.10)
    ro_ok = compute_grpo_reward(ch_st, d_st_ok, 0.90, cal, reward_profile="v4.3.1")
    ro_un = compute_grpo_reward(ch_st, d_st_under, 0.90, cal, reward_profile="v4.3.1")
    ro_ov = compute_grpo_reward(ch_st, d_st_over, 0.90, cal, reward_profile="v4.3.1")
    assert ro_ok.r_style == pytest.approx(1.0, abs=1e-6)
    assert ro_un.r_diff < ro_ov.r_diff  # asymmetric under-mapping guard!

    # 3. Tech reward is no longer saturated at 0.685!
    ch_tech = _dummy_chart(style_major="chordstream", style_subtype="jumpstream", style_tech=True)
    d_t_low = _dummy_diag(tech_complexity_score=0.69)
    d_t_hi = _dummy_diag(tech_complexity_score=0.84)
    rt_low = compute_grpo_reward(ch_tech, d_t_low, 0.90, cal, reward_profile="v4.3.1")
    rt_hi = compute_grpo_reward(ch_tech, d_t_hi, 0.90, cal, reward_profile="v4.3.1")
    assert rt_hi.r_style > rt_low.r_style + 0.10

    # 4. Legacy default reward_profile="v4.3" remains bit-exact unchanged!
    r_leg_clean = compute_grpo_reward(ch_cs, d_clean, 0.90, cal)
    r_leg_ext = compute_grpo_reward(ch_cs, d_extreme, 0.90, cal)
    assert r_leg_clean.r_env == pytest.approx(r_leg_ext.r_env, abs=1e-9)


def test_balance_style_major_sampling_weights() -> None:
    class _Stub:
        def __init__(self, m: str | None) -> None:
            self.style_major = m

    rows = [_Stub("jacks")] * 50 + [_Stub("chordstream")] * 30 + [_Stub("stream")] * 10
    base_w = np.ones(len(rows), dtype=np.float64)
    probs = compute_style_balanced_probs(rows, base_w)
    assert probs.sum() == pytest.approx(1.0)
    assert probs[:50].sum() == pytest.approx(1.0 / 3.0, abs=1e-6)
    assert probs[50:80].sum() == pytest.approx(1.0 / 3.0, abs=1e-6)
    assert probs[80:].sum() == pytest.approx(1.0 / 3.0, abs=1e-6)


def test_rollout_vs_ppo_exact_logp_parity_under_25ms_refractory() -> None:
    """Verify exact bit-level logp_chord & logp_ptr parity between rollout_from_encoded and PPO when <25ms fires."""
    from liquid_mania.v4.audio_ssm import AudioSSMResult
    from liquid_mania.v4.model.liquid_v4_net import LiquidManiaV4Net, V4ModelConfig
    from liquid_mania.v4.training.trainer_grpo import collate_grpo_trajectories, evaluate_grpo_policy_and_kl

    torch.manual_seed(1234)
    cfg = V4ModelConfig(
        sample_rate=48000,
        trigger_variant="A3",
        demucs_variant="D0",
        frontend_version="v4.3",
        d_model=64,
        enc_layers=1,
        dec_layers=1,
        d_ff=128,
        n_heads=4,
        d_ptr=32,
        q_chunk_size=16,
        w_look_sec=0.05,  # 50 ms lookahead forces dense <25 ms consecutive notes!
        w_stride_sec=0.04,
        d_z=16,
        sustain_pos_weight=4.0,
        residual_dropout=0.0,
    )
    policy = LiquidManiaV4Net(cfg).eval()
    # Bias pointer toward note intervals over EOS/SKIP so rollouts emit dense <25ms notes deterministically
    with torch.no_grad():
        policy.decoder.ptr_k_eos.zero_()
        policy.decoder.ptr_k_skip.zero_()
        policy.decoder.bias_t_table.fill_(4.0)

    times_ms_np = np.arange(0.0, 240.0, 8.0, dtype=np.float64)  # 30 events, 8ms apart
    grid = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=180.0, meter=4)])
    beats_np = grid.ms_to_beat(times_ms_np).astype(np.float64)
    d_in = int(policy.encoder.acoustic_dim)
    rng = np.random.default_rng(7)
    u_np = rng.standard_normal((times_ms_np.size, d_in)).astype(np.float32) * 0.2
    ssm = AudioSSMResult(
        matched_prior_bar=np.array([-1, -1], dtype=np.int32),
        matched_prior_sim=np.zeros(2, dtype=np.float32),
        adjacent_bar_sim=np.zeros(2, dtype=np.float32),
        novelty=np.zeros(2, dtype=np.float32),
    )

    with torch.no_grad():
        enc_out = policy.encode(
            torch.from_numpy(u_np).unsqueeze(0),
            torch.from_numpy(times_ms_np).unsqueeze(0),
            torch.from_numpy(beats_np).unsqueeze(0),
            torch.tensor([times_ms_np.size], dtype=torch.long),
        )
        trajs = policy.rollout_from_encoded(
            enc_out=enc_out,
            times_ms_np=times_ms_np,
            beats_np=beats_np,
            t_song_ms=250.0,
            beat_grid=grid,
            audio_ssm=ssm,
            diff_token="sunny:7.0",
            rc_ln_mode="pure_rice",
            style_major="chordstream",
            style_subtype="jumpstream",
            style_tech=False,
            num_rollouts=2,
            temperature=0.85,
            seeds=[101, 102],
            max_steps=16,
            use_cuda_graphs=False,
        )

    assert all(int(tr.chart.note_start_ms.size) >= 4 for tr in trajs)
    # Confirm consecutive-step intervals < 25ms actually occurred AND respected refractory mask!
    saw_sub25_step = False
    for tr in trajs:
        note_mask = tr.step_type == 1  # STEP_NOTE
        nt = tr.t_after_ms[note_mask]
        nc = tr.chord_class[note_mask]
        assert nt.size >= 4
        if np.any(np.diff(nt) < 25.0):
            saw_sub25_step = True
        last_t = np.full(4, -np.inf, dtype=np.float64)
        for t_i, cid in zip(nt, nc):
            lanes_i = [l for l in range(4) if ((int(cid) + 1) >> l) & 1]
            blocked_prev = (t_i - last_t) < 25.0
            if not np.all(blocked_prev):
                for l in lanes_i:
                    assert not blocked_prev[l], f"Same-lane tap {t_i - last_t[l]:.2f}ms < 25ms when other lane free!"
            for l in lanes_i:
                last_t[l] = float(t_i)
    assert saw_sub25_step, "Test fixture failed to trigger <25ms consecutive steps!"

    batch = collate_grpo_trajectories(
        trajs,
        times_ms_np=times_ms_np,
        beats_np=beats_np,
        beat_grid=grid,
        audio_ssm=ssm,
        prefix_vocab=policy.prefix_vocab,
        diff_token="sunny:7.0",
        rc_ln_mode="pure_rice",
        style_major="chordstream",
        style_subtype="jumpstream",
        style_tech=False,
        q_chunk_size=cfg.q_chunk_size,
        w_look_ms=cfg.w_look_sec * 1000.0,
    )
    with torch.no_grad():
        ev = evaluate_grpo_policy_and_kl(
            policy.decoder,
            policy.decoder,
            enc_out.expand(len(trajs), -1, -1),
            batch,
            temperature=0.85,
            sustain_pos_weight=cfg.sustain_pos_weight,
        )
    max_chord_diff = float((ev["logp_chord"] - batch["old_logp_chord"]).abs().max().item())
    max_ptr_diff = float((ev["logp_ptr"] - batch["old_logp_ptr"]).abs().max().item())
    max_kl_chord = float(ev["kl_chord"].abs().max().item())
    assert max_chord_diff < 1e-4, f"PPO vs rollout logp_chord mismatch: {max_chord_diff}"
    assert max_ptr_diff < 1e-4, f"PPO vs rollout logp_ptr mismatch: {max_ptr_diff}"
    assert max_kl_chord < 1e-5, f"Self-KL should be 0, got {max_kl_chord}"


def test_review_fixes_monotonic_stream_rdiff_exemptions_and_edge_cases() -> None:
    """Regression suite covering every MAJOR/MINOR finding from v4.3.1 pre-training code review."""
    cal = _dummy_calibration()

    # 1. Strictly monotonic positive r_diff gradient for severe stream under-mapping (0.6 -> 2.0 star, zero plateau!)
    ch_st = _dummy_chart(style_major="stream", style_subtype="minitrills", target_sunny_sr=7.5)
    vals = []
    for sr in (6.9, 6.6, 6.2, 5.5):
        ro = compute_grpo_reward(ch_st, _dummy_diag(sunny_sr=sr, windowed_sr_p10=4.0), 0.90, cal, reward_profile="v4.3.1")
        vals.append(ro.r_diff)
    assert vals[0] > vals[1] > vals[2] > vals[3] > 0.0

    # 2. reward_profile='v4.3.1' rejects non-v4.3 calibration explicitly
    cal_v42 = CalibrationConfig(
        calibration_split="train",
        active_hole_p99_beats=32.0,
        boundary_uncovered_p99_beats=100.0,
        mechanical_loop_p99_bars=3,
        dan_median_sunny_sr={"alpha": 6.5},
        layer_a_quantiles={},
        train_ref_lag_ms=26.0,
        reward_version="v4.2",
    )
    with pytest.raises(ValueError, match="reward_version='v4.3'"):
        compute_grpo_reward(ch_st, _dummy_diag(), 0.90, cal_v42, reward_profile="v4.3.1")

    # 3. ohjump penalty exempt on jacks AND when jump_row_count < 20
    d_ohj_hi = _dummy_diag(ohjump_ratio=0.95, jump_row_count=100, oht_excess_ratio=0.0, fast_gap1_anchor_max_run=5)
    d_ohj_lo = _dummy_diag(ohjump_ratio=0.30, jump_row_count=100, oht_excess_ratio=0.0, fast_gap1_anchor_max_run=5)
    ch_jacks = _dummy_chart(style_major="jacks", style_subtype="chordjacks")
    rj_hi = compute_grpo_reward(ch_jacks, d_ohj_hi, 0.90, cal, reward_profile="v4.3.1")
    rj_lo = compute_grpo_reward(ch_jacks, d_ohj_lo, 0.90, cal, reward_profile="v4.3.1")
    assert rj_hi.r_env == pytest.approx(rj_lo.r_env, abs=1e-9)

    ch_cs = _dummy_chart(style_major="chordstream", style_subtype="jumpstream")
    d_few_hi = _dummy_diag(ohjump_ratio=0.95, jump_row_count=15, oht_excess_ratio=0.0, fast_gap1_anchor_max_run=5)
    d_few_lo = _dummy_diag(ohjump_ratio=0.30, jump_row_count=15, oht_excess_ratio=0.0, fast_gap1_anchor_max_run=5)
    rf_hi = compute_grpo_reward(ch_cs, d_few_hi, 0.90, cal, reward_profile="v4.3.1")
    rf_lo = compute_grpo_reward(ch_cs, d_few_lo, 0.90, cal, reward_profile="v4.3.1")
    assert rf_hi.r_env == pytest.approx(rf_lo.r_env, abs=1e-9)

    # 4. Cross-hand 2-lane trill (0-2-0-2...) and slow 170ms 8th-note OHT do NOT trigger ergonomics penalties
    from liquid_mania.v4.eval.diagnostics import _compute_gentle_local_ergonomics, _group_rows_2ms

    # 24-row fast cross-hand trill (0-2-0-2 at 90ms)
    s_tr = np.arange(0.0, 24.0 * 90.0, 90.0, dtype=np.float64)
    l_tr = np.array([0 if i % 2 == 0 else 2 for i in range(24)], dtype=np.uint8)
    oht_r, _, _, anc_run = _compute_gentle_local_ergonomics(_group_rows_2ms(s_tr, l_tr, np.zeros_like(l_tr)))
    assert oht_r == 0.0
    assert anc_run == 0

    # 12-row slow 170ms 8th-note left-hand alternation (not fast OHT!)
    s_slow = np.arange(0.0, 12.0 * 170.0, 170.0, dtype=np.float64)
    l_slow = np.array([i % 2 for i in range(12)], dtype=np.uint8)
    oht_slow, _, _, _ = _compute_gentle_local_ergonomics(_group_rows_2ms(s_slow, l_slow, np.zeros_like(l_slow)))
    assert oht_slow == 0.0

    # 5. All-4-LN-hard fallback + jump-chord last_tap tie-breaking parity (NumPy vs PyTorch)
    hold_all = torch.tensor([[5.0, 5.0, 5.0, 5.0]], dtype=torch.float64)
    b_all = torch.tensor([1.0], dtype=torch.float64)
    last_tie = torch.tensor([[100.0, 100.0, 110.0, 110.0]], dtype=torch.float64)
    cur_t = torch.tensor([115.0], dtype=torch.float64)
    leg_t, blk_t = compute_chord_legality_mask(
        hold_all, b_all, release_buf_b=0.25, lane_last_tap_ms_prev=last_tie, cur_t_ms=cur_t, min_same_lane_ms=25.0
    )
    blk_np, leg_np = _compute_blocked_and_legal_np(
        hold_all[0].numpy(), 1.0, 0.25, lane_last_hit_ms=last_tie[0].numpy(), t_cur_ms=115.0, min_same_lane_ms=25.0
    )
    np.testing.assert_array_equal(blk_np, blk_t[0].numpy())
    np.testing.assert_array_equal(leg_np, leg_t[0].numpy())
    assert blk_t[0].tolist() == [False, True, True, True]  # all-4-LN-hard unblocks lane 0 identically in NumPy & Torch
    assert bool(leg_t[0].any())

    # Tie on non-LN-blocked lanes 1 & 2 (both tapped at 105ms; lane 0 LN-hard, lane 3 at 112ms) -> picks lowest index (1)
    hold_one = torch.tensor([[5.0, float("-inf"), float("-inf"), float("-inf")]], dtype=torch.float64)
    last_tie2 = torch.tensor([[0.0, 105.0, 105.0, 112.0]], dtype=torch.float64)
    leg_t2, blk_t2 = compute_chord_legality_mask(
        hold_one, b_all, release_buf_b=0.25, lane_last_tap_ms_prev=last_tie2, cur_t_ms=cur_t, min_same_lane_ms=25.0
    )
    blk_np2, leg_np2 = _compute_blocked_and_legal_np(
        hold_one[0].numpy(), 1.0, 0.25, lane_last_hit_ms=last_tie2[0].numpy(), t_cur_ms=115.0, min_same_lane_ms=25.0
    )
    assert blk_t2[0].tolist() == [True, False, True, True]
    np.testing.assert_array_equal(blk_np2, blk_t2[0].numpy())
    np.testing.assert_array_equal(leg_np2, leg_t2[0].numpy())

    # 6. compute_style_balanced_probs edge cases (NaN, all-zero, single-group, None, 2D weights)
    class _Stub:
        def __init__(self, m: str | None) -> None:
            self.style_major = m

    rows_edge = [_Stub("stream"), _Stub("jacks"), _Stub(None)]
    p_nan = compute_style_balanced_probs(rows_edge, np.array([np.nan, 0.0, -1.0]))
    assert np.all(np.isfinite(p_nan)) and p_nan.sum() == pytest.approx(1.0)
    p_single = compute_style_balanced_probs([_Stub("stream"), _Stub("stream")], np.array([1.0, 3.0]))
    np.testing.assert_allclose(p_single, [0.25, 0.75])
    with pytest.raises(ValueError):
        compute_style_balanced_probs(rows_edge, np.ones((1, 3)))


def test_deco_ln_not_cancelled_by_sub25ms_rice_taps_and_ppo_parity() -> None:
    """Verify transient 25 ms Rice taps never falsely cancel DECO_LNs in generate/rollout and PPO parity holds."""
    from liquid_mania.v4.audio_ssm import AudioSSMResult
    from liquid_mania.v4.model.liquid_v4_net import LiquidManiaV4Net, V4ModelConfig
    from liquid_mania.v4.training.trainer_grpo import collate_grpo_trajectories, evaluate_grpo_policy_and_kl

    torch.manual_seed(99)
    cfg = V4ModelConfig(
        sample_rate=48000,
        trigger_variant="A3",
        demucs_variant="D0",
        frontend_version="v4.3",
        d_model=64,
        enc_layers=1,
        dec_layers=1,
        d_ff=128,
        n_heads=4,
        d_ptr=32,
        q_chunk_size=16,
        w_look_sec=0.05,
        w_stride_sec=0.04,
        d_z=16,
        sustain_pos_weight=4.0,
        residual_dropout=0.0,
    )
    policy = LiquidManiaV4Net(cfg).eval()
    with torch.no_grad():
        policy.decoder.ptr_k_eos.zero_()
        policy.decoder.ptr_k_skip.zero_()
        policy.decoder.bias_t_table.fill_(4.0)
        # Encourage DECO_LN sustain gate to fire often so simultaneous-hold cap is exercised
        policy.decoder.sustain_head[2].bias[:4].fill_(3.0)

    times_ms_np = np.arange(0.0, 300.0, 10.0, dtype=np.float64)
    grid = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=180.0, meter=4)])
    beats_np = grid.ms_to_beat(times_ms_np).astype(np.float64)
    rng = np.random.default_rng(13)
    u_np = rng.standard_normal((times_ms_np.size, int(policy.encoder.acoustic_dim))).astype(np.float32) * 0.2
    ssm = AudioSSMResult(
        matched_prior_bar=np.array([-1, -1], dtype=np.int32),
        matched_prior_sim=np.zeros(2, dtype=np.float32),
        adjacent_bar_sim=np.zeros(2, dtype=np.float32),
        novelty=np.zeros(2, dtype=np.float32),
    )

    with torch.no_grad():
        enc_out = policy.encode(
            torch.from_numpy(u_np).unsqueeze(0),
            torch.from_numpy(times_ms_np).unsqueeze(0),
            torch.from_numpy(beats_np).unsqueeze(0),
            torch.tensor([times_ms_np.size], dtype=torch.long),
        )
        trajs = policy.rollout_from_encoded(
            enc_out=enc_out,
            times_ms_np=times_ms_np,
            beats_np=beats_np,
            t_song_ms=4000.0,
            beat_grid=grid,
            audio_ssm=ssm,
            diff_token="sunny:7.0",
            rc_ln_mode="deco_ln_only",
            style_major="chordstream",
            style_subtype="jumpstream",
            style_tech=False,
            num_rollouts=2,
            temperature=0.85,
            seeds=[201, 202],
            max_steps=16,
            use_cuda_graphs=False,
        )

    assert any(bool(np.any(tr.final_sustain_gate)) for tr in trajs)
    batch = collate_grpo_trajectories(
        trajs,
        times_ms_np=times_ms_np,
        beats_np=beats_np,
        beat_grid=grid,
        audio_ssm=ssm,
        prefix_vocab=policy.prefix_vocab,
        diff_token="sunny:7.0",
        rc_ln_mode="deco_ln_only",
        style_major="chordstream",
        style_subtype="jumpstream",
        style_tech=False,
        q_chunk_size=cfg.q_chunk_size,
        w_look_ms=cfg.w_look_sec * 1000.0,
    )
    with torch.no_grad():
        ev = evaluate_grpo_policy_and_kl(
            policy.decoder,
            policy.decoder,
            enc_out.expand(len(trajs), -1, -1),
            batch,
            temperature=0.85,
            sustain_pos_weight=cfg.sustain_pos_weight,
        )
    assert float((ev["logp_chord"] - batch["old_logp_chord"]).abs().max().item()) < 1e-4
    assert float((ev["logp_ptr"] - batch["old_logp_ptr"]).abs().max().item()) < 1e-4
    assert float((ev["logp_sg"] - batch["old_logp_sg"]).abs().max().item()) < 1e-4


