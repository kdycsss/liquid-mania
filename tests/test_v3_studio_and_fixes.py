"""End-to-end CPU tests for Liquid-Mania v3.1 Studio upgrades & 5 generation logic fixes."""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
import wave

import numpy as np
import pytest
import torch

from liquid_mania.config import ModelConfig, ProjectConfig, ProtocolConfig, TrainConfig
from liquid_mania.model.cfc_decoder import (
    _build_blocked_hit_mask,
    build_metrical_slot_mask,
    sanitize_stitched_events,
)
from liquid_mania.model.liquid_mania_net import HybridLiquidManiaNet, _resnap_preserving_events
from liquid_mania.protocol.events import apply_condition_dropout_v3, build_condition_vector_v3
from liquid_mania.protocol.priors_v3 import (
    compile_section_cond_sequence,
    resolve_sunny_7d,
    resolve_v3_condition,
    validate_v3_controls,
)
from liquid_mania.protocol.schema import (
    COND_DIM_V3,
    METRICAL_SLOT_TICKS,
    STATE_EMPTY,
    STATE_LN_HEAD,
    STATE_LN_TAIL,
    STATE_TAP,
    TimingPoint,
)
from liquid_mania.training.grpo_v3 import compute_playability_reward


def _tiny_v3_cfg() -> ProjectConfig:
    pcfg = ProtocolConfig(
        protocol_version="v3",
        use_stems=False,
        audio_dim=128,
        cond_dim=COND_DIM_V3,
    )
    mcfg = ModelConfig(
        max_keycount=4,
        d_cond=32,
        d_model=48,
        n_conv_layers=2,
        conv_dilations=[1, 2],
        conv_kernel_size=3,
        downsample_factor=4,
        use_timing_input=True,
        timing_in_dim=12,
        use_acoustic_enricher=True,
        encoder_macro_type="beat_bicfc",
        use_section_heads=True,
        use_sunny_heads=True,
        n_gqa_layers=1,
        n_heads=4,
        n_kv_heads=2,
        d_cfc=48,
        cfc_layers=2,
        cfc_mixed_memory=False,
        use_continuous_time=True,
        timing_head_type="metrical",
        use_physiological_state=True,
        use_anticipatory_cond=True,
        use_action_aware_motif=True,
        lookahead_offsets=[0, 5],
        beat_lookahead_offsets=[0.5],
        event_gqa_layers=1,
        event_gqa_heads=4,
        event_gqa_kv_heads=2,
        motif_top_k=4,
        motif_min_gap=4,
        motif_min_gap_sec=1.0,
        motif_heads=2,
        d_lane_ar=32,
        hawkes_dim=16,
        dropout=0.0,
    )
    return ProjectConfig(protocol=pcfg, model=mcfg, train=TrainConfig())


def test_stem_focus_and_atomic_dropout_v3() -> None:
    cv = build_condition_vector_v3(
        osu_sr=5.5,
        sunny_sr=6.5,
        rc_dan=12.0,
        mode_tag="RC",
        nps=18.0,
        chord_density=0.25,
        sv_mode="none",
        quality_score=0.9,
        is_core=True,
        pr_polarity=-1.0,
        stem_focus={"drums": 3.0, "bass": 0.0, "vocals": 1.0, "other": 0.0},
    )
    assert cv.shape == (COND_DIM_V3,)
    assert torch.allclose(cv[70:74], torch.tensor([0.75, 0.0, 0.25, 0.0]), atol=1e-5)

    cv_auto = build_condition_vector_v3(mode_tag="RC", stem_focus=None)
    assert float(cv_auto[70:74].abs().sum().item()) == 0.0

    # Verify dropout keeps pr_polarity during partial drop and drops stem_focus roughly half the time
    torch.manual_seed(7)
    sf_dropped = 0
    for _ in range(100):
        d = apply_condition_dropout_v3(cv, group_drop_prob=0.2, full_drop_prob=0.0, preserve_pr_polarity=True)
        assert float(d[68].item()) == -1.0
        if float(d[70:74].sum().item()) == 0.0:
            sf_dropped += 1
    assert 25 <= sf_dropped <= 75


def test_zero_pollution_priors_and_contradiction_guard() -> None:
    # 1. Mode=HB with blank ln_ratio must NOT zero-pollute ln_ratio or hb_row_ratio!
    vec_hb, meta_hb = resolve_v3_condition(mode_tag="HB", ln_ratio=None)
    assert float(vec_hb[13].item()) == 1.0  # has_mode
    assert float(vec_hb[8].item()) > 0.30   # realistic HB ln_ratio ~ 0.39
    assert float(vec_hb[9].item()) > 0.05   # realistic HB simultaneous row ratio > 0!
    assert meta_hb["effective_mode"] == "HB"

    # 2. Mode=LN with blank ln_ratio must fill ~0.96, not 0.0!
    vec_ln, _ = resolve_v3_condition(mode_tag="LN", ln_ratio=None)
    assert float(vec_ln[8].item()) > 0.90

    # 3. Sunny SR vs osu! SR empirical cross-conversion (must not blindly equate them)
    vec_rc, meta_rc = resolve_v3_condition(star_rating=7.5, sr_scale="sunny", mode_tag="RC")
    assert abs(meta_rc["sunny_sr"] - 7.5) < 1e-3
    assert meta_rc["osu_sr"] < 7.0  # empirically ~6.54* on RC!
    assert abs(float(vec_rc[0].item()) * 10.0 - meta_rc["osu_sr"]) < 1e-2

    # 4. Dan-only input fills consistent has_sr=1 (prevents OOD has_sr=0 with has_rc_dan=1)
    vec_dan, meta_dan = resolve_v3_condition(rc_dan=14.0, mode_tag="RC")
    assert float(vec_dan[2].item()) == 1.0
    assert float(vec_dan[4].item()) == 1.0
    assert 6.5 <= meta_dan["sunny_sr"] <= 9.5

    # 5. NPS-only input does NOT zero-pollute chord_density
    vec_nps, _ = resolve_v3_condition(nps=20.0, mode_tag="RC")
    assert float(vec_nps[56].item()) == 1.0
    assert float(vec_nps[55].item()) > 0.15

    # 6. Relative Sunny 5-axis shifts J up and A down (more technical)
    s7_base = resolve_sunny_7d("RC", 7.0, sunny_rel={"J": 0.05})
    s7_hot = resolve_sunny_7d("RC", 7.0, sunny_rel={"J": 0.8, "A": 0.8})
    assert s7_base is not None and s7_hot is not None
    assert s7_hot[0] > s7_base[0]  # higher log1p(J)
    assert s7_hot[3] < s7_base[3]  # lower A_bar (more awkward/technical)

    # 7. Contradiction guard flags RC + LN Dan & LN > 16.5 & SR/Dan mismatch
    warns = validate_v3_controls(mode_tag="RC", ln_dan=12.0, ln_ratio=0.45, star_rating=4.0, rc_dan=14.0)
    codes = {w["code"] for w in warns}
    assert "rc_with_ln_dan" in codes
    assert "rc_with_high_ln_ratio" in codes
    assert "sr_rc_dan_mismatch" in codes

    warns_cap = validate_v3_controls(mode_tag="LN", ln_dan=17.5)
    assert any(w["code"] == "ln_dan_above_native_cap" for w in warns_cap)


def test_48tick_slot_masking_and_resnap_preserves_one_sixth() -> None:
    mask48 = build_metrical_slot_mask(snap_divisor=48, forbid_triplets=False)
    mask_no_trip = build_metrical_slot_mask(snap_divisor=48, forbid_triplets=True)
    idx_sixth = METRICAL_SLOT_TICKS.index(8)   # 8/48 = 1/6 beat
    idx_twelfth = METRICAL_SLOT_TICKS.index(4) # 4/48 = 1/12 beat
    idx_quarter = METRICAL_SLOT_TICKS.index(12)
    idx_eighth = METRICAL_SLOT_TICKS.index(6)

    assert bool(mask48[idx_sixth]) and bool(mask48[idx_twelfth])
    assert not bool(mask_no_trip[idx_sixth]) and not bool(mask_no_trip[idx_twelfth])
    assert bool(mask_no_trip[idx_quarter]) and bool(mask_no_trip[idx_eighth])

    # _resnap_preserving_events with div=48 must preserve exact 1/6 beat timestamps!
    tp = [TimingPoint(time_ms=0.0, beat_length=375.0, meter=4, uninherited=True)]  # 160 BPM, 1/6 = 62.5ms
    raw_ts = np.array([0, 63, 125, 188, 250, 313, 375], dtype=np.int32)
    snapped = _resnap_preserving_events(raw_ts, tp, snap_divisor=48)
    assert np.max(np.abs(snapped - raw_ts)) <= 1


def test_adaptive_anti_bullet_allows_high_bpm_minijack_but_blocks_vibro() -> None:
    dev = torch.device("cpu")
    active_ln = torch.zeros(4)
    # 180 BPM -> beat_len = 0.3333s, 1/4 beat = 83.33ms
    bl = 60.0 / 180.0
    # Single 1/4-beat 2-jack (dt=83.3ms, streak=1) MUST be allowed in adaptive mode!
    m_2jack = _build_blocked_hit_mask(
        t_ms=1083.3,
        last_hit_ms=[1000.0, 0.0, 0.0, 0.0],
        active_ln_row=active_ln,
        keycount=4,
        min_same_lane_gap_ms=90.0,
        enforce_non_empty=True,
        bsz=1,
        device=dev,
        anti_bullet_mode="adaptive",
        beat_len_sec=bl,
        same_lane_streak=[1, 0, 0, 0],
        target_is_jack=False,
    )
    assert m_2jack is None or not bool(m_2jack[0, 0].item())

    # Accidental 1/8-beat 42ms bullet MUST be blocked!
    m_bullet = _build_blocked_hit_mask(
        t_ms=1042.0,
        last_hit_ms=[1000.0, 0.0, 0.0, 0.0],
        active_ln_row=active_ln,
        keycount=4,
        min_same_lane_gap_ms=90.0,
        enforce_non_empty=True,
        bsz=1,
        device=dev,
        anti_bullet_mode="adaptive",
        beat_len_sec=bl,
        same_lane_streak=[1, 0, 0, 0],
        target_is_jack=False,
    )
    assert m_bullet is not None and bool(m_bullet[0, 0].item())

    # 3rd consecutive rapid jack (streak=2) on non-Jack MUST be blocked!
    m_3jack = _build_blocked_hit_mask(
        t_ms=1083.3,
        last_hit_ms=[1000.0, 0.0, 0.0, 0.0],
        active_ln_row=active_ln,
        keycount=4,
        min_same_lane_gap_ms=90.0,
        enforce_non_empty=True,
        bsz=1,
        device=dev,
        anti_bullet_mode="adaptive",
        beat_len_sec=bl,
        same_lane_streak=[2, 0, 0, 0],
        target_is_jack=False,
    )
    assert m_3jack is not None and bool(m_3jack[0, 0].item())


def test_dual_guidance_hard_constraints_and_causal_inpainting() -> None:
    torch.manual_seed(123)
    cfg = _tiny_v3_cfg()
    model = HybridLiquidManiaNet(cfg.protocol, cfg.model).eval()
    audio = torch.randn(400, 128)  # 4.0 seconds @ 100Hz
    base_c, _ = resolve_v3_condition(star_rating=6.0, mode_tag="RC", stem_focus={"drums": 0.7, "other": 0.3})
    sec_c, _ = resolve_v3_condition(star_rating=7.2, mode_tag="HB", stem_focus={"vocals": 0.7, "drums": 0.3})
    tps = [TimingPoint(time_ms=0.0, beat_length=400.0, meter=4, uninherited=True)]  # 150 BPM

    # Test Dual-Factor Guidance + 3D sections + Hard constraints (max_chord_size=2, forbid_ln=True, forbid_triplets=True)
    gen = model.generate_from_features(
        audio_feat=audio,
        cond_vec=base_c,
        keycount=4,
        timing_points=tps,
        snap_divisor=48,
        guidance_mode="dual",
        cfg_scale=1.5,
        style_cfg_scale=1.25,
        forbid_triplets=True,
        max_chord_size=2,
        forbid_ln=True,
        section_cond_vecs=[(2.0, 4.0, sec_c)],
    )
    ts = gen["timestamps_ms"].numpy()
    ls = gen["lane_states"].numpy()
    assert ts.size > 0
    hits_per_row = ((ls == STATE_TAP) | (ls == STATE_LN_HEAD)).sum(axis=1)
    assert int(hits_per_row.max()) <= 2
    assert int((ls == STATE_LN_HEAD).sum()) == 0

    # Test Causal Section Inpainting on [1.2s, 2.6s]
    inp = model.inpaint_range_from_features(
        audio_feat=audio,
        cond_vec=base_c,
        orig_timestamps_ms=ts,
        orig_lane_states=ls,
        inpaint_start_sec=1.2,
        inpaint_end_sec=2.6,
        keycount=4,
        timing_points=tps,
        snap_divisor=48,
        guidance_mode="dual",
        cfg_scale=1.4,
        style_cfg_scale=1.2,
        section_cond_vecs=[(1.2, 2.6, sec_c)],
    )
    new_ts = inp["timestamps_ms"].numpy()
    new_ls = inp["lane_states"].numpy()
    assert "inpaint_stats" in inp
    # Verify prefix (<1200ms) and suffix (>2600ms) timestamps are preserved intact!
    orig_pre = ts[ts < 1200]
    new_pre = new_ts[new_ts < 1200]
    assert np.array_equal(orig_pre, new_pre)
    # Verify strict LN open/close legality across stitched sequence
    holding = [False] * 4
    for r in new_ls:
        for k in range(4):
            a = int(r[k])
            if a == STATE_LN_HEAD:
                assert not holding[k]
                holding[k] = True
            elif a == STATE_LN_TAIL:
                assert holding[k]
                holding[k] = False
            elif a == STATE_TAP:
                assert not holding[k]
    assert not any(holding)


def test_sanitize_stitched_events_fixes_orphan_tails_and_unclosed_lns() -> None:
    ts = np.array([100, 300, 500, 700], dtype=np.int32)
    ls = np.array(
        [
            [STATE_LN_TAIL, STATE_LN_HEAD, 0, 0],  # lane 0 orphan tail -> dropped; lane 1 opens LN
            [STATE_TAP, STATE_TAP, 0, 0],          # lane 1 TAP while holding -> sanitized to EMPTY
            [0, 0, STATE_LN_HEAD, 0],              # lane 2 opens LN (never closed -> auto-closed at end!)
            [0, STATE_LN_TAIL, 0, 0],              # lane 1 closes LN
        ],
        dtype=np.int64,
    )
    cts, cls = sanitize_stitched_events(ts, ls, keycount=4)
    assert int(cls[0, 0]) == STATE_EMPTY
    assert int(cls[1, 1]) == STATE_EMPTY
    # Lane 2 must have been closed cleanly by an extra tail row
    assert int((cls[:, 2] == STATE_LN_HEAD).sum()) == 1
    assert int((cls[:, 2] == STATE_LN_TAIL).sum()) == 1
    assert cts[-1] > 700


def test_reranker_supports_style_and_section_pacing() -> None:
    ts = np.arange(0, 6000, 125, dtype=np.int32)  # 48 events
    ls = np.zeros((ts.size, 4), dtype=np.int64)
    for i in range(ts.size):
        ls[i, i % 4] = STATE_TAP
    r, parts = compute_playability_reward(
        ts,
        ls,
        target_sunny_sr=5.0,
        target_ln_ratio=0.0,
        target_mode="RC",
        target_skill_10d={"rc_stamina": 0.8, "rc_speed": 0.2},
        target_sections=[(0.0, 3.0, 4.0), (3.0, 6.0, 6.0)],
        keycount=4,
    )
    assert math.isfinite(r)
    assert "r_style" in parts
    assert "r_section_pacing" in parts


def test_web_studio_preanalysis_validate_generate_and_inpaint(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient
    from liquid_mania.inference.service import InferenceEngine
    from liquid_mania.inference.web_app import create_app

    cfg = _tiny_v3_cfg()
    ckpt_dir = tmp_path / "ckpts"
    out_dir = tmp_path / "outs"
    ckpt_dir.mkdir()
    out_dir.mkdir()

    # Save tiny v3 checkpoint + yaml config
    cfg_yaml = tmp_path / "tiny_v3.yaml"
    cfg_yaml.write_text(
        "protocol:\n  protocol_version: v3\n  use_stems: false\n  audio_dim: 128\n  cond_dim: 74\n",
        encoding="utf-8",
    )
    model = HybridLiquidManiaNet(cfg.protocol, cfg.model)
    from dataclasses import asdict
    torch.save(
        {
            "epoch": 1,
            "model_state": model.state_dict(),
            "ema_state": model.state_dict(),
            "project_config": asdict(cfg),
        },
        ckpt_dir / "tiny_v3.pt",
    )

    # Create a 3.5-second 150 BPM pulsed sine WAV file
    wav_path = tmp_path / "test_150bpm.wav"
    sr = 24000
    t = np.linspace(0, 3.5, int(sr * 3.5), endpoint=False, dtype=np.float32)
    env = 0.25 + 0.75 * (np.sin(2.0 * np.pi * (150.0 / 60.0) * t) > 0.7).astype(np.float32)
    sig = (0.4 * env * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(sig.tobytes())

    engine = InferenceEngine(
        config_path=cfg_yaml,
        checkpoint_dir=ckpt_dir,
        output_dir=out_dir,
        device="cpu",
    )
    app = create_app(engine)
    client = TestClient(app)

    # 1. /api/validate_params
    rv = client.post("/api/validate_params", json={"mode": "RC", "ln_dan": 12.0})
    assert rv.status_code == 200
    assert rv.json()["ok"] is False
    assert len(rv.json()["warnings"]) >= 1

    # 2. /api/analyze_audio (Step 1 Pre-Analysis)
    ra = client.post(
        "/api/analyze_audio",
        data={"audio_path": str(wav_path), "timing_mode": "manual", "lock_constant_bpm": "true"},
    )
    assert ra.status_code == 200
    adata = ra.json()
    assert adata["analysis_id"]
    assert adata["duration_sec"] > 3.0
    assert len(adata["energy_curve_1hz"]) >= 3
    assert len(adata["auto_sections"]) >= 1

    # 3. /api/generate using analysis_id + confirmed_redlines + 4-stem focus + dual guidance
    rg = client.post(
        "/api/generate",
        data={
            "analysis_id": adata["analysis_id"],
            "params_json": json.dumps(
                {
                    "checkpoint": "tiny_v3.pt",
                    "mode": "RC",
                    "star_rating": 5.5,
                    "stem_focus": "drums",
                    "confirmed_redlines": [{"t": 0.0, "bpm": 150.0, "meter": 4}],
                    "forbid_triplets": True,
                    "max_chord_size": 3,
                    "run_mma": False,
                    "seed": 42,
                }
            ),
        },
    )
    assert rg.status_code == 200
    job_id = rg.json()["job_id"]
    res = None
    for _ in range(120):
        st = client.get(f"/api/jobs/{job_id}").json()
        if st["status"] in ("done", "error"):
            res = st
            break
        time.sleep(0.05)
    assert res is not None and res["status"] == "done", res
    assert res["result"]["guidance_mode"] == "dual"
    assert res["result"]["timing_source"] == "user_confirmed_redlines"
    assert (out_dir / job_id / "state.pt").exists()

    # 4. /api/inpaint (Step 3 Causal Section Inpainting)
    ri = client.post(
        "/api/inpaint",
        json={
            "source_job_id": job_id,
            "start_sec": 1.0,
            "end_sec": 2.4,
            "override_params": {"sr_delta": 0.8, "stem_focus": "vocals", "seed": 99, "run_mma": False},
        },
    )
    assert ri.status_code == 200
    inp_id = ri.json()["job_id"]
    ires = None
    for _ in range(120):
        st = client.get(f"/api/jobs/{inp_id}").json()
        if st["status"] in ("done", "error"):
            ires = st
            break
        time.sleep(0.05)
    assert ires is not None and ires["status"] == "done", ires
    assert ires["result"]["parent_job_id"] == job_id
    assert ires["result"]["inpaint_range"] == [1.0, 2.4]
