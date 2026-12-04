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

    # 4. Dan-only input fills consistent has_sr=1, has_density=1, has_sunny=1 (pattern-aware!)
    vec_dan, meta_dan = resolve_v3_condition(rc_dan=14.0, mode_tag="RC")
    assert float(vec_dan[2].item()) == 1.0
    assert float(vec_dan[4].item()) == 1.0
    assert float(vec_dan[53].item()) == 1.0  # has_sunny auto-completed
    assert float(vec_dan[56].item()) == 1.0  # has_density auto-completed
    assert 6.5 <= meta_dan["sunny_sr"] <= 9.5

    # 4b. Pattern-aware osu! SR & chord_density: at Gamma (13.0), Jack > Tech in osu! SR & cd
    vec_g_jack, meta_g_jack = resolve_v3_condition(rc_dan=13.0, mode_tag="RC", skill_10d={"rc_jack": 1.0})
    vec_g_tech, meta_g_tech = resolve_v3_condition(rc_dan=13.0, mode_tag="RC", skill_10d={"rc_tech": 1.0})
    assert meta_g_jack["osu_sr"] > meta_g_tech["osu_sr"] + 0.5
    assert meta_g_jack["chord_density"] > meta_g_tech["chord_density"] + 0.10
    assert float(vec_g_tech[53].item()) == 1.0 and float(vec_g_tech[56].item()) == 1.0

    # 5. NPS-only input does NOT zero-pollute chord_density
    vec_nps, _ = resolve_v3_condition(nps=20.0, mode_tag="RC")
    assert float(vec_nps[56].item()) == 1.0
    assert float(vec_nps[55].item()) > 0.15

    # 6. Relative Sunny 5-axis shifts J up and A up (higher A_bar = more awkward/technical in Sunny Rebirth)
    s7_base = resolve_sunny_7d("RC", 7.0, sunny_rel={"J": 0.05})
    s7_hot = resolve_sunny_7d("RC", 7.0, sunny_rel={"J": 0.8, "A": 0.8})
    assert s7_base is not None and s7_hot is not None
    assert s7_hot[0] > s7_base[0]  # higher log1p(J)
    assert s7_hot[3] > s7_base[3]  # higher A_bar (more awkward/technical)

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


def test_sampler_epoch_advances_and_cond_seq_aligns_under_stretch_truncation(tmp_path: Path) -> None:
    from liquid_mania.data.dataset import LiquidManiaDataset
    from liquid_mania.data.sampler_v3 import InvertedUModeDanSampler
    from liquid_mania.data.shard_io import write_song_shards

    # 1. Sampler must advance epoch automatically and when set_epoch is called
    recs = [{"mode_tag": "RC", "rc_dan": 6.0 + (i % 8), "is_core": (i % 2 == 0)} for i in range(40)]
    sampler = InvertedUModeDanSampler(recs, num_samples=40, seed=42)
    ep0 = list(sampler)
    ep1 = list(sampler)
    assert ep0 != ep1, "InvertedUModeDanSampler must not repeat identical epoch draws!"
    sampler.set_epoch(0)
    assert list(sampler) == ep0, "set_epoch(0) must remain deterministically reproducible!"

    # 2. v3 Dataset cond_seq must stay aligned to ceil(cur_t_len / 200) under max_frames truncation & time_stretch
    t_orig = 1200  # 12s -> 6 windows in sidecar
    n_ev = 24
    ts = torch.arange(0, n_ev, dtype=torch.int32) * 400
    f_idx = (ts // 10).clamp(0, t_orig - 1)
    ls = torch.zeros(n_ev, 4, dtype=torch.long)
    ls[:, 0] = 1
    song = {
        "song_id": "s_trunc",
        "duration_ms": t_orig * 10,
        "audio_feat": torch.randn(t_orig, 192, dtype=torch.float32),
        "charts": [
            {
                "beatmap_id": "999001",
                "osu_hash": "hash_trunc_1",
                "keycount": 4,
                "tier": "core",
                "star_rating": 6.0,
                "mode_tag": "RC",
                "cond_vec": torch.zeros(57, dtype=torch.float32),
                "timestamps_ms": ts,
                "frame_idx": f_idx,
                "dt_sec": torch.full((n_ev,), 0.4, dtype=torch.float32),
                "dt_beats": torch.full((n_ev,), 1.0, dtype=torch.float32),
                "lane_states": ls,
                "active_ln_mask": torch.zeros(n_ev, 4, dtype=torch.float32),
                "ln_held_sec": torch.zeros(n_ev, 4, dtype=torch.float32),
                "onset_target": torch.zeros(t_orig, dtype=torch.float32),
                "density_target": torch.zeros(t_orig, dtype=torch.float32),
                "sv_target": torch.zeros(t_orig, dtype=torch.float32),
            }
        ],
    }
    shard_dir = tmp_path / "shards"
    write_song_shards([song], shard_dir)
    # Sidecar has 12 windows (24s > truncated 8s = 800 frames)
    s_sc = 12
    sc_path = tmp_path / "sc.pt"
    torch.save(
        {
            "version": "v3.0",
            "num_charts": 1,
            "by_osu_hash": {
                "hash_trunc_1": {
                    "osu_hash": "hash_trunc_1",
                    "beatmap_id": "999001",
                    "split": "train",
                    "mode_tag": "RC",
                    "ln_ratio": 0.01,
                    "hb_row_ratio": 0.0,
                    "osu_sr": 5.5,
                    "sunny_sr": 6.2,
                    "rc_dan": 10.0,
                    "ln_dan": None,
                    "is_core": True,
                    "dominant_bpm": 150.0,
                    "sv_mode_eff": "none",
                    "sv_has_true_effect": False,
                    "quality_score": 0.9,
                    "hand_imbalance": 0.01,
                    "skill_10d": torch.zeros(10),
                    "sub_20d": torch.zeros(20),
                    "sunny_global_7d": torch.zeros(7),
                    "mode_2s": torch.tensor([[1.0, 0.0, 0.0]] * s_sc),
                    "ln_ratio_2s": torch.zeros(s_sc),
                    "hb_row_ratio_2s": torch.zeros(s_sc),
                    "skill_10d_2s": torch.zeros(s_sc, 10),
                    "sub_20d_2s": torch.zeros(s_sc, 20),
                    "sunny_2s": torch.zeros(s_sc, 7),
                    "nps_2s": torch.full((s_sc,), 12.0),
                    "chord_density_2s": torch.full((s_sc,), 0.2),
                    "local_diff_delta_2s": torch.zeros(s_sc),
                    "redlines": [(0.0, 400.0, 4)],
                    "window_sec": 2.0,
                }
            },
            "bid_to_osu_hash": {"999001": "hash_trunc_1"},
        },
        sc_path,
    )
    ds = LiquidManiaDataset(
        shard_dir,
        keycount_filter=4,
        sidecar_path=sc_path,
        protocol_version="v3",
        timing_in_dim=12,
        use_physiological_state=True,
        compute_section_and_stem_targets=True,
        time_stretch_prob=1.0,
        max_frames=800,
    )
    item = ds[0]
    t_cur = int(item["audio_feat"].shape[0])
    s_exp = max(1, int(math.ceil(t_cur / 200.0)))
    assert item["cond_vec"].shape == (s_exp, COND_DIM_V3), (t_cur, item["cond_vec"].shape)
    assert item["sunny_phys_target"].shape == (t_cur, 6)


def test_grpo_with_timing_and_section_sr_delta_scale_guard(tmp_path: Path) -> None:
    from liquid_mania.inference.service import InferenceEngine, _is_v3_checkpoint
    from liquid_mania.protocol.events import compute_metrical_phase_features
    from liquid_mania.training.grpo_v3 import critic_free_grpo_step

    # 1. _is_v3_checkpoint detects onset_head.sunny_phys_proj.* even without project_config
    assert _is_v3_checkpoint({"model_state": {"onset_head.sunny_phys_proj.weight": torch.zeros(1)}})

    # 2. GRPO step works end-to-end with real timing_points, timing_in, phys_state, and 3D cond_seq
    torch.manual_seed(7)
    cfg = _tiny_v3_cfg()
    pol = HybridLiquidManiaNet(cfg.protocol, cfg.model)
    ref = HybridLiquidManiaNet(cfg.protocol, cfg.model)
    ref.load_state_dict(pol.state_dict())
    opt = torch.optim.AdamW(pol.parameters(), lr=1e-4)

    t_len = 250
    audio = torch.randn(t_len, 128)
    tps = [TimingPoint(time_ms=0.0, beat_length=60000.0 / 160.0, meter=4, uninherited=True)]
    t_in = compute_metrical_phase_features(tps, t_len, fps=100.0)
    cond_3d = build_condition_vector_v3(mode_tag="RC", sunny_sr=6.0, is_core=True).unsqueeze(0).expand(2, -1).clone()
    st = critic_free_grpo_step(
        pol,
        ref,
        opt,
        audio,
        cond_3d,
        keycount=4,
        group_size=2,
        target_sunny_sr=6.0,
        target_ln_ratio=0.01,
        target_mode="RC",
        dominant_bpm=160.0,
        timing_points=tps,
        timing_in=t_in,
        snap_divisor=48,
    )
    assert math.isfinite(st["grpo_loss"]) and math.isfinite(st["kl_mean"])

    # 3. Section sr_delta must NOT double-convert Sunny SR as osu! SR when sr_scale='osu' and star_rating is None
    cfg_yaml = tmp_path / "v3.yaml"
    cfg_yaml.write_text("protocol:\n  protocol_version: v3\n  cond_dim: 74\n", encoding="utf-8")
    eng = InferenceEngine(cfg_yaml, tmp_path, tmp_path / "out", device="cpu")
    base_v, sec_vecs, base_meta, sec_sr = eng._compile_v3_cond_and_sections(
        {
            "sr_scale": "osu",
            "rc_dan": 14.0,
            "mode": "RC",
            "sections": [{"start_sec": 10.0, "end_sec": 30.0, "sr_delta": 0.5}],
        },
        is_v3=True,
        keycount=4,
        is_multi_bpm_detected=False,
        eff_sv_mode="none",
        audio_dur_sec=40.0,
    )
    assert sec_vecs is not None and len(sec_sr) == 1
    expected_delta = sec_sr[0][2] - base_meta["expected_sunny_sr"]
    assert abs(expected_delta - 0.5) < 0.05, (base_meta["expected_sunny_sr"], sec_sr[0][2])


def test_v3_architecture_audit_fixes_interleave_metrical_break_and_inpaint() -> None:
    from liquid_mania.model.cfc_decoder import EventCfCDecoder, LiquidMetricalTimeHead
    from liquid_mania.protocol.schema import METRICAL_BREAK_CLASS, METRICAL_EOS_CLASS, METRICAL_NUM_CLASSES
    from liquid_mania.training.grpo_v3 import critic_free_grpo_step

    # 1. V3 EventCfCDecoder interleaves 4 CausalEventGQA blocks 2-and-2 across 2 CfC layers,
    #    while V2 (hawkes) preserves legacy checkpoint layout bit-identically.
    dec_v3 = EventCfCDecoder(
        d_model=32, d_cond=16, d_cfc=32, cfc_layers=2, event_gqa_layers=4,
        event_gqa_heads=4, event_gqa_kv_heads=2, max_keycount=4,
        use_continuous_time=True, timing_head_type="metrical",
    )
    assert dec_v3._gqa_after_cfc == {0: [0, 1], 1: [2, 3]}

    dec_v2 = EventCfCDecoder(
        d_model=32, d_cond=16, d_cfc=32, cfc_layers=2, event_gqa_layers=2,
        event_gqa_heads=4, event_gqa_kv_heads=2, max_keycount=4,
        use_continuous_time=True, timing_head_type="hawkes",
    )
    assert dec_v2._gqa_after_cfc == {0: [0, 1]}

    # 2. build_metrical_slot_mask with forbid_triplets=True respects div=1 and div=2
    m1 = build_metrical_slot_mask(snap_divisor=1, forbid_triplets=True)
    m2 = build_metrical_slot_mask(snap_divisor=2, forbid_triplets=True)
    assert all(METRICAL_SLOT_TICKS[i] % 48 == 0 for i, ok in enumerate(m1.tolist()) if ok)
    assert all(METRICAL_SLOT_TICKS[i] % 24 == 0 for i, ok in enumerate(m2.tolist()) if ok)

    # 3. LiquidMetricalTimeHead.compute_loss classifies a 6s break at 55 BPM (clamped dt_sec=4.0s,
    #    dt_beats=3.67 < 4.0) as METRICAL_BREAK_CLASS using unclipped event_time_sec!
    head = LiquidMetricalTimeHead(d_cfc=32, d_model=32, d_cond=16, max_keycount=4, slot_dim=16).eval()
    beat_len_55 = 60.0 / 55.0  # 1.0909s
    ev_t = torch.tensor([[1.0, 7.0]], dtype=torch.float32)  # 6.0s true gap = 5.5 beats -> BREAK!
    dt_s = torch.tensor([[1.0, 4.0]], dtype=torch.float32)  # shard-clamped at 4.0s
    dt_b = dt_s / beat_len_55                               # 3.667 < 4.0!
    h_out = torch.zeros(1, 2, 32)
    enc_out = torch.zeros(1, 800, 32)
    ls_t = torch.tensor([[[1, 0, 0, 0], [0, 1, 0, 0]]], dtype=torch.long)
    alm_t = torch.zeros(1, 2, 4)
    st_t = torch.full((1, 2, 4), 0.25)
    c_t = torch.zeros(1, 2, 16)

    orig_chunk = head._compute_slot_logits_chunk
    try:
        # Force event 0 -> BREAK (56), event 1 -> EOS (57): must achieve 100% top-1 accuracy!
        def _fake_logits(**kwargs):
            b, c_len = kwargs["h_ev"].shape[:2]
            out = torch.full((b, c_len, METRICAL_NUM_CLASSES), -5.0)
            out[:, 0, METRICAL_BREAK_CLASS] = 10.0
            if c_len > 1:
                out[:, 1, METRICAL_EOS_CLASS] = 10.0
            return out

        head._compute_slot_logits_chunk = _fake_logits  # type: ignore[method-assign]
        loss_val, acc_val = head.compute_loss(
            h_out=h_out, enc_out=enc_out, event_time_sec=ev_t, dt_sec=dt_s, dt_beats=dt_b,
            lane_states=ls_t, active_ln_mask=alm_t, stem_probs=st_t, cond_ev=c_t,
        )
        assert math.isfinite(float(loss_val.item()))
        assert float(acc_val.item()) == 1.0

        # 4. sample_next_time_sec: BREAK_JUMP without Stage A peaks mid-song jumps 1 bar instead of killing song;
        #    and premature-EOS guard stays active during bounded inpainting when song_end_sec >> max_time_sec.
        k_all = torch.zeros(1, 100, 16)
        # (a) Mid-song BREAK_JUMP with no peaks -> returns jump_floor (10.0 + 4*0.5 = 12.0s)
        nxt_mid = head.sample_next_time_sec(
            h_i=torch.zeros(1, 32), cur_lanes_i=ls_t[:, 0], cur_active_ln_i=alm_t[:, 0],
            stem_probs_i=st_t[:, 0], cond_i=c_t[:, 0], k_all=k_all,
            t_cur_sec=10.0, beat_len_sec=0.5, max_time_sec=60.0, song_end_sec=60.0,
            time_temperature=0.0, stage_a_onset_sec=np.zeros(0, dtype=np.float64),
        )
        assert nxt_mid is not None and abs(nxt_mid - 12.0) < 1e-4

        # (b) Near true song end BREAK_JUMP with no peaks -> returns None cleanly
        nxt_end = head.sample_next_time_sec(
            h_i=torch.zeros(1, 32), cur_lanes_i=ls_t[:, 0], cur_active_ln_i=alm_t[:, 0],
            stem_probs_i=st_t[:, 0], cond_i=c_t[:, 0], k_all=k_all,
            t_cur_sec=57.0, beat_len_sec=0.5, max_time_sec=60.0, song_end_sec=60.0,
            time_temperature=0.0, stage_a_onset_sec=np.zeros(0, dtype=np.float64),
        )
        assert nxt_end is None

        # (c) Inpainting near inpaint_end_sec=20.0 of a 120s song: EOS logit slightly above slot 12 (+2.0 vs +0.0)
        #     must be penalized by -4.0 -> chooses slot instead of terminating mid-chorus!
        def _eos_vs_slot(**kwargs):
            b, c_len = kwargs["h_ev"].shape[:2]
            out = torch.full((b, c_len, METRICAL_NUM_CLASSES), -5.0)
            out[:, :, METRICAL_SLOT_TICKS.index(12)] = 0.0
            out[:, :, METRICAL_EOS_CLASS] = 2.0
            return out

        head._compute_slot_logits_chunk = _eos_vs_slot  # type: ignore[method-assign]
        nxt_inp = head.sample_next_time_sec(
            h_i=torch.zeros(1, 32), cur_lanes_i=ls_t[:, 0], cur_active_ln_i=alm_t[:, 0],
            stem_probs_i=st_t[:, 0], cond_i=c_t[:, 0], k_all=k_all,
            t_cur_sec=18.5, beat_len_sec=0.5, max_time_sec=20.0, song_end_sec=120.0,
            time_temperature=0.0,
        )
        assert nxt_inp is not None and abs(nxt_inp - 18.625) < 1e-4
    finally:
        head._compute_slot_logits_chunk = orig_chunk  # type: ignore[method-assign]

    # 5. compile_section_cond_sequence: no zero-dilution across inactive->active boundaries
    base_rc, _ = resolve_v3_condition(star_rating=6.0, mode_tag="RC", rc_dan=12.0)
    sec_hb, _ = resolve_v3_condition(
        star_rating=7.0, mode_tag="HB", ln_dan=11.0,
        stem_focus={"vocals": 0.8, "drums": 0.2},
    )
    seq = compile_section_cond_sequence(base_rc, duration_sec=20.0, sections=[(8.0, 14.0, sec_hb)], window_sec=2.0, crossfade_windows=1)
    # Window 4 ([8s, 10s]) is the first window of sec_hb: ln_dan must stay 11.0/18 (NOT diluted by 0.0 from window 3!)
    assert float(seq[4, 6].item()) == 1.0
    assert abs(float(seq[4, 5].item()) * 18.0 - 11.0) < 1e-3
    # Window 3 ([6s, 8s]) is still base_rc (has_ln_dan=0): ln_dan payload must stay exact 0.0!
    assert float(seq[3, 6].item()) == 0.0
    assert abs(float(seq[3, 5].item())) < 1e-6
    # stem_focus active in window 4 stays exact [0.2, 0.0, 0.8, 0.0], auto (0.0) in window 3 stays exact 0.0!
    assert float(seq[3, 70:74].abs().sum().item()) < 1e-6
    assert abs(float(seq[4, 72].item()) - 0.8) < 1e-3
    # Meanwhile active->active sunny_sr smoothly crossfades between 6.0 and 7.0 at boundary window 4!
    assert 6.1 < float(seq[4, 1].item()) * 10.0 < 6.9

    # 6. Inpainting end-boundary open LN never overflows > inpaint_end_sec into suffix
    torch.manual_seed(9)
    cfg = _tiny_v3_cfg()
    model = HybridLiquidManiaNet(cfg.protocol, cfg.model).eval()
    enc_fake = torch.zeros(1, 400, cfg.model.d_model)
    cond_fake = torch.zeros(1, cfg.model.d_cond)
    orig_sample = model.decoder.lane_head.sample_step
    try:
        # Force lane 0 to always emit STATE_LN_HEAD when idle so an LN is guaranteed open at end boundary
        def _force_ln_head(hidden_i, active_ln_i, **kwargs):
            b = hidden_i.shape[0]
            act = torch.zeros(b, 4, dtype=torch.long, device=hidden_i.device)
            if float(active_ln_i[0, 0].item()) < 0.5:
                act[:, 0] = STATE_LN_HEAD
            else:
                act[:, 1] = STATE_TAP
            return act

        model.decoder.lane_head.sample_step = _force_ln_head  # type: ignore[method-assign]
        res_mid = model.decoder.autoregressive_decode_continuous(
            enc_out=enc_fake,
            cond_emb=cond_fake,
            keycount=4,
            t_start_sec=1.96,  # 40ms before inpaint_end_sec=2.0 -> brand-new LN_HEAD must become TAP!
            max_time_sec=4.0,
            beat_lengths_fn=lambda _t: 0.5,
            inpaint_end_sec=2.0,
            time_temperature=0.0,
        )
        mts = res_mid["timestamps_ms"].numpy()
        mls = res_mid["lane_states"].numpy()
        assert mts.size >= 1
        assert int(mts.max()) <= 2000
        assert int((mls == STATE_LN_HEAD).sum()) == int((mls == STATE_LN_TAIL).sum())

        # Also test earlier-opened LN still held at end boundary: must close at <= 2000ms
        res_mid2 = model.decoder.autoregressive_decode_continuous(
            enc_out=enc_fake,
            cond_emb=cond_fake,
            keycount=4,
            t_start_sec=1.50,
            max_time_sec=4.0,
            beat_lengths_fn=lambda _t: 0.5,
            inpaint_end_sec=2.0,
            time_temperature=0.0,
        )
        mts2 = res_mid2["timestamps_ms"].numpy()
        mls2 = res_mid2["lane_states"].numpy()
        assert mts2.size >= 2
        assert int(mts2.max()) <= 2000
        assert int((mls2[:, 0] == STATE_LN_HEAD).sum()) == int((mls2[:, 0] == STATE_LN_TAIL).sum())
    finally:
        model.decoder.lane_head.sample_step = orig_sample  # type: ignore[method-assign]

    # 7. critic_free_grpo_step without explicit timing_in auto-builds 12ch timing_in and updates weights
    #    even when policy has drifted significantly from frozen ref_model!
    torch.manual_seed(11)
    pol = HybridLiquidManiaNet(cfg.protocol, cfg.model)
    ref = HybridLiquidManiaNet(cfg.protocol, cfg.model)
    with torch.no_grad():
        for p_ref, p_pol in zip(ref.parameters(), pol.parameters()):
            p_ref.copy_(p_pol + 0.35 * torch.randn_like(p_pol))
    opt = torch.optim.AdamW(pol.parameters(), lr=1e-3)
    w_before = pol.decoder.lane_head.out_proj.weight.detach().clone()
    st = critic_free_grpo_step(
        pol, ref, opt,
        audio_feat=torch.randn(220, 128),
        cond_vec=base_rc,
        keycount=4,
        group_size=2,
        target_sunny_sr=6.0,
        dominant_bpm=150.0,
        timing_points=[TimingPoint(time_ms=0.0, beat_length=400.0, meter=4, uninherited=True)],
        timing_in=None,
    )
    assert math.isfinite(st["grpo_loss"]) and math.isfinite(st["kl_mean"])
    # Either rewards differed and weights updated, or identical rollout rewards returned 0 cleanly
    if st["reward_std"] >= 1e-5:
        assert not torch.allclose(w_before, pol.decoder.lane_head.out_proj.weight.detach())


def test_windowed_length_bucket_batch_sampler_subset_epoch_and_bucketing() -> None:
    from torch.utils.data import Subset

    from liquid_mania.data.sampler_v3 import InvertedUModeDanSampler, WindowedLengthBucketBatchSampler

    class _DummyDataset:
        def __init__(self, n: int) -> None:
            self.entries = [
                {
                    "num_frames": 2000 + (i % 10) * 3200,
                    "num_events": 200 + (i % 10) * 600,
                }
                for i in range(n)
            ]

        def __len__(self) -> int:
            return len(self.entries)

    n_items = 120
    ds = _DummyDataset(n_items)
    sub = Subset(ds, list(range(10, 110)))
    recs = [{"mode_tag": ("RC" if i % 2 == 0 else "HB"), "rc_dan": 8.0 + (i % 6), "ln_dan": 9.0 + (i % 5), "is_core": True} for i in range(len(sub))]
    base_sampler = InvertedUModeDanSampler(recs, num_samples=len(sub), seed=42)
    bs = WindowedLengthBucketBatchSampler.from_dataset(
        base_sampler, sub, batch_size=8, window_size=64, noise_ratio=0.05, seed=42
    )

    assert len(bs) == math.ceil(len(sub) / 8)
    bs.set_epoch(0)
    ep0_a = list(bs)
    ep1 = list(bs)
    assert ep0_a != ep1, "Advancing epochs must produce distinct batches"
    bs.set_epoch(0)
    ep0_b = list(bs)
    assert ep0_a == ep0_b, "set_epoch(0) must be deterministically reproducible"

    # Compare average within-batch max/min length ratio vs unbucketed random order
    spreads_bucketed = [
        max(bs.lengths[i] for i in batch) / max(1.0, min(bs.lengths[i] for i in batch))
        for batch in ep0_a
        if len(batch) >= 2
    ]
    base_sampler.set_epoch(0)
    raw_idx = list(base_sampler)
    raw_batches = [raw_idx[p : p + 8] for p in range(0, len(raw_idx), 8)]
    spreads_raw = [
        max(bs.lengths[i] for i in batch) / max(1.0, min(bs.lengths[i] for i in batch))
        for batch in raw_batches
        if len(batch) >= 2
    ]
    assert float(np.mean(spreads_bucketed)) < float(np.mean(spreads_raw)) * 0.65


def test_trainer_ema_num_updates_resume_grad_accum_tail_and_grad_norm_avg(tmp_path: Path) -> None:
    from torch.utils.data import DataLoader, Dataset

    from liquid_mania.data.dataset import collate_mania_batch
    from liquid_mania.training.trainer import Trainer

    class _TinyBatchDS(Dataset):
        def __init__(self, n: int = 5) -> None:
            self.items = []
            for i in range(n):
                torch.manual_seed(100 + i)
                t_len = 120
                n_ev = 12
                f_idx = torch.linspace(4, t_len - 4, n_ev).long()
                ls = torch.zeros(n_ev, 4, dtype=torch.long)
                ls[:, i % 4] = STATE_TAP
                self.items.append(
                    {
                        "keycount": 4,
                        "cond_vec": build_condition_vector_v3(mode_tag="RC", sunny_sr=6.0, is_core=True).unsqueeze(0),
                        "audio_feat": torch.randn(t_len, 128),
                        "timing_in": torch.zeros(t_len, 12),
                        "timing_dropped": False,
                        "onset_target": torch.zeros(t_len),
                        "density_target": torch.zeros(t_len),
                        "sv_target": torch.zeros(t_len),
                        "sv_active_mask": False,
                        "beat_target": torch.zeros(t_len),
                        "downbeat_target": torch.zeros(t_len),
                        "local_diff_target": torch.zeros(t_len),
                        "section_energy_target": torch.zeros(t_len),
                        "section_boundary_target": torch.zeros(t_len),
                        "sunny_phys_target": torch.zeros(t_len, 6),
                        "sunny_phys_valid": True,
                        "stem_focus_target": torch.full((n_ev, 4), 0.25),
                        "frame_idx": f_idx,
                        "event_time_sec": f_idx.float() / 100.0,
                        "dt_sec": torch.full((n_ev,), 0.1),
                        "dt_beats": torch.full((n_ev,), 0.25),
                        "lane_states": ls,
                        "active_ln_mask": torch.zeros(n_ev, 4),
                        "ln_held_sec": torch.zeros(n_ev, 4),
                        "phys_feat": torch.zeros(n_ev, 26),
                    }
                )

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int) -> dict:
            return self.items[idx]

    cfg = _tiny_v3_cfg()
    cfg.train.batch_size = 1
    cfg.train.grad_accum_steps = 3
    cfg.train.ema_decay = 0.999
    cfg.train.ema_warmup_steps = 50
    cfg.train.log_grad_norms = True
    cfg.train.amp_dtype = "fp32"
    cfg.train.grad_checkpoint_encoder = False

    torch.manual_seed(7)
    model = HybridLiquidManiaNet(cfg.protocol, cfg.model)
    trainer = Trainer(model, cfg, output_dir=tmp_path / "run1", device="cpu")
    loader = DataLoader(_TinyBatchDS(5), batch_size=1, shuffle=False, collate_fn=collate_mania_batch)

    # 5 batches with grad_accum_steps=3 => 2 optimizer steps (window 1 = 3, tail window 2 = 2)
    metrics = trainer.train_epoch(loader, total_steps=10)
    assert trainer.global_step == 2
    assert trainer.ema is not None and trainer.ema.num_updates == 2
    assert metrics["grad_norm_encoder"] > 0.0 and math.isfinite(metrics["grad_norm_encoder"])

    # Per-key reduction must not dilute sparse keys (grad_norm_* logged once per 50 steps)
    reduced = Trainer._reduce_epoch_tensors(
        {"loss_total": torch.tensor(100.0), "grad_norm_encoder": torch.tensor(2.5)},
        {"loss_total": 50, "grad_norm_encoder": 1},
    )
    assert reduced["loss_total"] == pytest.approx(2.0, abs=1e-6)
    assert reduced["grad_norm_encoder"] == pytest.approx(2.5, abs=1e-6)

    # Save & restore ema_num_updates (and test backward-compat fallback to global_step)
    trainer.ema.num_updates = 37
    ckpt_path = trainer.save_checkpoint(tmp_path / "ckpt.pt", epoch=3)
    fresh = Trainer(HybridLiquidManiaNet(cfg.protocol, cfg.model), cfg, output_dir=tmp_path / "run2", device="cpu")
    loaded_ep = fresh.load_checkpoint(ckpt_path)
    assert loaded_ep == 3
    assert fresh.global_step == 2
    assert fresh.ema is not None and fresh.ema.num_updates == 37

    legacy_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    legacy_ckpt.pop("ema_num_updates", None)
    legacy_path = tmp_path / "legacy_ckpt.pt"
    torch.save(legacy_ckpt, legacy_path)
    fresh_leg = Trainer(HybridLiquidManiaNet(cfg.protocol, cfg.model), cfg, output_dir=tmp_path / "run3", device="cpu")
    fresh_leg.load_checkpoint(legacy_path)
    assert fresh_leg.ema is not None and fresh_leg.ema.num_updates == 2


def test_colab_builder_next_shard_idx_disk_collision_guard(tmp_path: Path) -> None:
    import inspect

    from liquid_mania.data.colab_builder import _next_shard_idx, build_shards_from_packs

    split_dir = tmp_path / "train"
    split_dir.mkdir()
    (split_dir / "shard_1000.pt").write_bytes(b"")
    (split_dir / "shard_1007.pt").write_bytes(b"")

    assert _next_shard_idx([], split_dir) == 1008
    assert _next_shard_idx([{"shard": "shard_2003.pt"}], split_dir) == 2004
    assert inspect.signature(build_shards_from_packs).parameters["max_events"].default == 7500


def test_dataset_time_stretch_sunny_mask_and_loss_masking(tmp_path: Path) -> None:
    from liquid_mania.config import LossWeightsConfig
    from liquid_mania.data.dataset import LiquidManiaDataset, collate_mania_batch
    from liquid_mania.data.shard_io import write_song_shards
    from liquid_mania.training.losses import LiquidManiaLoss

    t_orig = 800
    n_ev = 16
    ts = torch.arange(0, n_ev, dtype=torch.int32) * 400
    f_idx = (ts // 10).clamp(0, t_orig - 1)
    ls = torch.zeros(n_ev, 4, dtype=torch.long)
    ls[:, 0] = STATE_TAP
    song = {
        "song_id": "s_sunny_mask",
        "duration_ms": t_orig * 10,
        "audio_feat": torch.randn(t_orig, 128, dtype=torch.float32),
        "charts": [
            {
                "beatmap_id": "888001",
                "osu_hash": "hash_sunny_mask",
                "keycount": 4,
                "tier": "core",
                "star_rating": 6.0,
                "mode_tag": "RC",
                "cond_vec": torch.zeros(57, dtype=torch.float32),
                "timestamps_ms": ts,
                "frame_idx": f_idx,
                "dt_sec": torch.full((n_ev,), 0.4, dtype=torch.float32),
                "dt_beats": torch.full((n_ev,), 1.0, dtype=torch.float32),
                "lane_states": ls,
                "active_ln_mask": torch.zeros(n_ev, 4, dtype=torch.float32),
                "ln_held_sec": torch.zeros(n_ev, 4, dtype=torch.float32),
                "onset_target": torch.zeros(t_orig, dtype=torch.float32),
                "density_target": torch.zeros(t_orig, dtype=torch.float32),
                "sv_target": torch.zeros(t_orig, dtype=torch.float32),
            }
        ],
    }
    shard_dir = tmp_path / "shards"
    write_song_shards([song], shard_dir)
    s_sc = 4
    sunny_2s = torch.full((s_sc, 7), 0.75, dtype=torch.float32)
    sunny_2s[:, 6] = torch.tensor([0.50, 0.65, 0.80, 0.90])  # D/10 => 5.0..9.0 SR
    sc_path = tmp_path / "sc.pt"
    torch.save(
        {
            "version": "v3.0",
            "num_charts": 1,
            "by_osu_hash": {
                "hash_sunny_mask": {
                    "osu_hash": "hash_sunny_mask",
                    "beatmap_id": "888001",
                    "split": "train",
                    "mode_tag": "RC",
                    "ln_ratio": 0.01,
                    "hb_row_ratio": 0.0,
                    "osu_sr": 5.5,
                    "sunny_sr": 6.5,
                    "rc_dan": 10.0,
                    "ln_dan": None,
                    "is_core": True,
                    "dominant_bpm": 150.0,
                    "sv_mode_eff": "none",
                    "sv_has_true_effect": False,
                    "quality_score": 0.84,
                    "hand_imbalance": 0.004,
                    "skill_10d": torch.zeros(10),
                    "sub_20d": torch.zeros(20),
                    "sunny_global_7d": torch.full((7,), 0.75),
                    "mode_2s": torch.tensor([[1.0, 0.0, 0.0]] * s_sc),
                    "ln_ratio_2s": torch.zeros(s_sc),
                    "hb_row_ratio_2s": torch.zeros(s_sc),
                    "skill_10d_2s": torch.zeros(s_sc, 10),
                    "sub_20d_2s": torch.zeros(s_sc, 20),
                    "sunny_2s": sunny_2s,
                    "nps_2s": torch.full((s_sc,), 14.0),
                    "chord_density_2s": torch.full((s_sc,), 0.25),
                    "local_diff_delta_2s": torch.zeros(s_sc),
                    "redlines": [(0.0, 400.0, 4)],
                    "window_sec": 2.0,
                }
            },
            "bid_to_osu_hash": {"888001": "hash_sunny_mask"},
        },
        sc_path,
    )

    ds_no = LiquidManiaDataset(
        shard_dir, keycount_filter=4, sidecar_path=sc_path, protocol_version="v3",
        timing_in_dim=12, use_physiological_state=True, dynamic_cond_train=False, time_stretch_prob=0.0,
    )
    ds_ts = LiquidManiaDataset(
        shard_dir, keycount_filter=4, sidecar_path=sc_path, protocol_version="v3",
        timing_in_dim=12, use_physiological_state=True, dynamic_cond_train=False, time_stretch_prob=1.0,
    )
    item_no = ds_no[0]
    assert bool(item_no["sunny_phys_valid"]) is True
    assert float(item_no["cond_vec"][:, 53].min().item()) == 1.0
    assert float(item_no["cond_vec"][:, 46:53].abs().sum().item()) > 0.0
    # Unstretched local_diff_delta channel [7] = (D_local - sunny_sr) / 3.0
    exp_delta = torch.tensor([(5.0 - 6.5) / 3.0, (6.5 - 6.5) / 3.0, (8.0 - 6.5) / 3.0, (9.0 - 6.5) / 3.0])
    assert torch.allclose(item_no["cond_vec"][:, 7], exp_delta, atol=1e-4)

    torch.manual_seed(3)
    item_ts = ds_ts[0]
    assert item_ts["audio_feat"].shape[0] != t_orig
    assert bool(item_ts["sunny_phys_valid"]) is False
    assert float(item_ts["cond_vec"][:, 46:54].abs().max().item()) == 0.0

    batch = collate_mania_batch([item_no, item_ts])
    assert batch["sunny_phys_valid"].dtype == torch.bool
    assert batch["sunny_phys_valid"].tolist() == [True, False]

    # Verify LiquidManiaLoss masks stretched items out of sunny_phys_loss
    bsz, max_t = batch["audio_feat"].shape[:2]
    max_n = batch["lane_states"].shape[1]
    dummy_out = {
        "onset_logits": torch.zeros(bsz, max_t),
        "density_pred": torch.zeros(bsz, max_t),
        "sv_pred": torch.zeros(bsz, max_t),
        "sunny_phys_pred": torch.full((bsz, max_t, 6), 5.0),
        "lane_logits": torch.zeros(bsz, max_n, 4, 4),
    }
    crit = LiquidManiaLoss(TrainConfig(loss_weights=LossWeightsConfig(sunny_phys=1.0)))
    batch_none = dict(batch, sunny_phys_valid=torch.tensor([False, False]))
    _, m_none = crit(dummy_out, batch_none)
    assert m_none["loss_sunny_phys"] == pytest.approx(0.0, abs=1e-7)

    _, m_mixed = crit(dummy_out, batch)
    assert m_mixed["loss_sunny_phys"] > 0.0
    # Changing stretched sample's target must not change loss_sunny_phys when sunny_phys_valid[1] is False
    batch_pert = dict(batch, sunny_phys_target=batch["sunny_phys_target"].clone())
    batch_pert["sunny_phys_target"][1] = 999.0
    _, m_pert = crit(dummy_out, batch_pert)
    assert m_pert["loss_sunny_phys"] == pytest.approx(m_mixed["loss_sunny_phys"], abs=1e-6)


def test_grpo_step0_zero_kl_with_dropout_and_rc_tech_a_bar_band(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from liquid_mania.training import grpo_v3
    from liquid_mania.training.grpo_v3 import critic_free_grpo_step

    torch.manual_seed(21)
    cfg = _tiny_v3_cfg()
    cfg.model.dropout = 0.10
    pol = HybridLiquidManiaNet(cfg.protocol, cfg.model).train()
    ref = HybridLiquidManiaNet(cfg.protocol, cfg.model).eval()
    ref.load_state_dict(pol.state_dict())
    opt = torch.optim.AdamW(pol.parameters(), lr=1e-4)

    cond = build_condition_vector_v3(mode_tag="RC", sunny_sr=6.0, is_core=True)
    tps = [TimingPoint(time_ms=0.0, beat_length=400.0, meter=4, uninherited=True)]
    st = critic_free_grpo_step(
        pol, ref, opt,
        audio_feat=torch.randn(220, 128),
        cond_vec=cond,
        keycount=4,
        group_size=2,
        target_sunny_sr=6.0,
        dominant_bpm=150.0,
        timing_points=tps,
    )
    assert st["kl_mean"] == pytest.approx(0.0, abs=1e-6)
    assert pol.training is True  # training mode restored cleanly

    # Verify rc_tech rewards A_bar in [0.95, 1.00] higher than 0.85
    ts = np.arange(0, 4800, 120, dtype=np.int32)
    ls = np.zeros((ts.size, 4), dtype=np.int64)
    for i in range(ts.size):
        ls[i, i % 4] = STATE_TAP

    def _make_fake_sunny(mean_a: float):
        return SimpleNamespace(
            total_notes=int(ts.size),
            star_rating=6.0,
            ln_ratio=0.0,
            p90_j=10.0,
            p90_x=4.0,
            p90_r=0.0,
            mean_a=mean_a,
            interlude=SimpleNamespace(mean_variety=5.0),
        )

    monkeypatch.setattr(grpo_v3, "compute_sunny_from_events", lambda *a, **kw: _make_fake_sunny(0.97))
    _, parts_hi = compute_playability_reward(ts, ls, target_skill_10d={"rc_tech": 1.0}, keycount=4)
    monkeypatch.setattr(grpo_v3, "compute_sunny_from_events", lambda *a, **kw: _make_fake_sunny(0.85))
    _, parts_lo = compute_playability_reward(ts, ls, target_skill_10d={"rc_tech": 1.0}, keycount=4)
    assert parts_hi["r_style"] == pytest.approx(1.0, abs=1e-5)
    assert parts_hi["r_style"] > parts_lo["r_style"]


def test_priors_v3_rc_median_a_sign_and_indist_quality_endpoints() -> None:
    from liquid_mania.protocol.priors_v3 import MODE_PRIORS_V3

    assert MODE_PRIORS_V3["RC"]["sunny_sr_p50"] == pytest.approx(6.82, abs=1e-4)
    s_hi = resolve_sunny_7d("RC", 7.0, sunny_rel={"A": 0.8})
    s_lo = resolve_sunny_7d("RC", 7.0, sunny_rel={"A": -0.8})
    assert s_hi is not None and s_lo is not None and s_hi[3] > s_lo[3]

    pos_vec, _ = resolve_v3_condition(mode_tag="RC")
    assert float(pos_vec[65].item()) == pytest.approx(0.84, abs=1e-5)
    assert float(pos_vec[67].item()) == pytest.approx(0.004, abs=1e-5)

    neg_vec = HybridLiquidManiaNet._make_negative_cond(pos_vec.unsqueeze(0), "autoguidance")
    assert float(neg_vec[0, 65].item()) == pytest.approx(0.45, abs=1e-5)
    assert float(neg_vec[0, 67].item()) == pytest.approx(0.03, abs=1e-5)


def test_beats_to_timing_points_pickup_downbeat_phase() -> None:
    from liquid_mania.protocol.events import compute_metrical_phase_features
    from liquid_mania.protocol.timing import beats_to_timing_points

    # 120 BPM (0.5s/beat) 4/4 with 2 pickup beats at 0.2s, 0.7s; true downbeats at 1.2s, 3.2s, 5.2s, 7.2s
    beats = np.arange(0.2, 10.0, 0.5)
    downbeats = np.array([1.2, 3.2, 5.2, 7.2, 9.2])

    for const_flag in (True, False):
        tps = beats_to_timing_points(beats, downbeat_times_sec=downbeats, constant_bpm=const_flag)
        feats = compute_metrical_phase_features(tps, num_frames=1000, fps=100.0)
        for db_s in (1.2, 3.2, 5.2, 7.2):
            f = int(round(db_s * 100.0))
            assert float(feats[f, 9].item()) > 0.99, (const_flag, db_s, feats[f, 9].item())
            assert float(feats[f, 11].item()) > 0.99, (const_flag, db_s, feats[f, 11].item())


def test_inference_engine_128d_loads_192d_v3_checkpoint_and_slices_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import asdict

    from liquid_mania.inference.service import InferenceEngine

    # Write minimal valid mono WAV
    wav_path = tmp_path / "song.wav"
    sr = 24000
    t_arr = np.linspace(0.0, 2.0, sr * 2, endpoint=False)
    pcm = (np.sin(2.0 * math.pi * 440.0 * t_arr) * 16000.0).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    # Save 192D V3 checkpoint + 128D non-stem checkpoint
    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir()

    cfg_192 = _tiny_v3_cfg()
    cfg_192.protocol.use_stems = True
    cfg_192.protocol.audio_dim = 192
    m_192 = HybridLiquidManiaNet(cfg_192.protocol, cfg_192.model).eval()
    ckpt_192 = ckpt_dir / "v3_192.pt"
    torch.save({"epoch": 1, "project_config": asdict(cfg_192), "ema_state": m_192.state_dict()}, ckpt_192)

    cfg_128 = _tiny_v3_cfg()
    cfg_128.protocol.use_stems = False
    cfg_128.protocol.audio_dim = 128
    m_128 = HybridLiquidManiaNet(cfg_128.protocol, cfg_128.model).eval()
    ckpt_128 = ckpt_dir / "v3_128.pt"
    torch.save({"epoch": 1, "project_config": asdict(cfg_128), "ema_state": m_128.state_dict()}, ckpt_128)

    # Initialize InferenceEngine with 128D default config!
    cfg_yaml = tmp_path / "default_128.yaml"
    cfg_yaml.write_text("protocol:\n  use_stems: false\n  audio_dim: 128\n", encoding="utf-8")
    eng = InferenceEngine(cfg_yaml, ckpt_dir, tmp_path / "out", device="cpu")

    calls: list[tuple[bool, int, bool]] = []

    class _FakeExtractor:
        def __init__(self, pcfg: ProtocolConfig) -> None:
            self.pcfg = pcfg

        def extract_from_file(self, audio_path: Path, as_fp16: bool = True, stem_separator=None) -> torch.Tensor:
            calls.append((bool(self.pcfg.use_stems), int(self.pcfg.audio_dim), stem_separator is not None))
            return torch.randn(200, int(self.pcfg.audio_dim), dtype=torch.float16 if as_fp16 else torch.float32)

    monkeypatch.setattr(eng, "_get_extractor", lambda pcfg=None: _FakeExtractor(pcfg or eng.cfg.protocol))
    monkeypatch.setattr(eng, "_get_stem_separator", lambda use_stems=None: ("FAKE_DEMUCS" if use_stems else None))

    res_192 = eng.generate(
        wav_path,
        {"checkpoint": ckpt_192.name, "bpm": 150.0, "timing_mode": "manual", "run_mma": False, "seed": 42},
    )
    assert Path(res_192["osu_path"]).exists()
    assert calls == [(True, 192, True)]

    res_128 = eng.generate(
        wav_path,
        {"checkpoint": ckpt_128.name, "bpm": 150.0, "timing_mode": "manual", "run_mma": False, "seed": 42},
    )
    assert Path(res_128["osu_path"]).exists()
    assert res_128["feature_cached"] is True
    assert len(calls) == 1  # Sliced cached 192D features -> zero re-extraction!


def test_solo_vs_padded_batch_parity_encoder_film_and_gather_cond() -> None:
    from liquid_mania.protocol.events import compute_metrical_phase_features

    torch.manual_seed(17)
    cfg = _tiny_v3_cfg()
    cfg.protocol.use_stems = True
    cfg.protocol.audio_dim = 192
    cfg.model.dropout = 0.0
    model = HybridLiquidManiaNet(cfg.protocol, cfg.model).eval()

    t_a, t_b = 310, 640
    s_a = max(1, int(math.ceil(t_a / 200.0)))
    s_b = max(1, int(math.ceil(t_b / 200.0)))

    audio_a = torch.randn(1, t_a, 192)
    tps = [TimingPoint(time_ms=0.0, beat_length=400.0, meter=4, uninherited=True)]
    timing_a = compute_metrical_phase_features(tps, t_a, 100.0).unsqueeze(0)
    cond_a = torch.randn(1, s_a, COND_DIM_V3)
    k_a = torch.tensor([4], dtype=torch.long)

    audio_bat = torch.zeros(2, t_b, 192)
    audio_bat[0, :t_a] = audio_a[0]
    audio_bat[1] = torch.randn(t_b, 192)
    timing_bat = torch.zeros(2, t_b, 12)
    timing_bat[0, :t_a] = timing_a[0]
    timing_bat[1] = compute_metrical_phase_features(tps, t_b, 100.0)
    cond_bat = torch.zeros(2, s_b, COND_DIM_V3)
    cond_bat[0, :s_a] = cond_a[0]
    cond_bat[0, s_a:] = cond_a[0, -1:]
    cond_bat[1] = torch.randn(s_b, COND_DIM_V3)
    fmask_bat = torch.zeros(2, t_b, dtype=torch.bool)
    fmask_bat[0, :t_a] = True
    fmask_bat[1, :] = True
    k_bat = torch.tensor([4, 4], dtype=torch.long)

    with torch.no_grad():
        ce_solo = model.cond_encoder(cond_a, k_a)
        ce_bat = model.cond_encoder(cond_bat, k_bat)

        enc_solo = model.encoder(audio_a, ce_solo, frame_mask=None, timing_in=timing_a)
        enc_bat = model.encoder(audio_bat, ce_bat, frame_mask=fmask_bat, timing_in=timing_bat)
        assert float((enc_solo[0] - enc_bat[0, :t_a]).abs().max().item()) < 1e-4

        # Direct FiLM parity
        x_solo = torch.randn(1, t_a, cfg.model.d_model)
        x_bat = torch.zeros(2, t_b, cfg.model.d_model)
        x_bat[0, :t_a] = x_solo[0]
        film = model.onset_head.film
        f_solo = film(x_solo, ce_solo)
        f_bat = film(x_bat, ce_bat)
        assert float((f_solo[0] - f_bat[0, :t_a]).abs().max().item()) < 1e-4

        # Direct _gather_cond_at_events parity
        ev_t = torch.linspace(0.05, 3.05, 12).unsqueeze(0)
        ev_dt = torch.full((1, 12), 0.25)
        ev_dtb = torch.full((1, 12), 0.5)
        g_solo, ant_solo = model.decoder._gather_cond_at_events(ce_solo, ev_t, ev_dt, ev_dtb, t_len_frames=t_a)
        g_bat, ant_bat = model.decoder._gather_cond_at_events(
            ce_bat, ev_t.expand(2, -1), ev_dt.expand(2, -1), ev_dtb.expand(2, -1), t_len_frames=t_b
        )
        assert float((g_solo[0] - g_bat[0]).abs().max().item()) < 1e-4
        assert ant_solo is not None and ant_bat is not None
        assert float((ant_solo[0] - ant_bat[0]).abs().max().item()) < 1e-4


def test_metrical_head_checkpointed_backward_and_full_song_trailing_ln_closure() -> None:
    from liquid_mania.protocol.state_machine import validate_event_sequence

    # 1. LiquidMetricalTimeHead checkpointed training backward produces exact finite non-zero grads
    torch.manual_seed(31)
    cfg = _tiny_v3_cfg()
    model = HybridLiquidManiaNet(cfg.protocol, cfg.model).train()
    head = model.decoder.metrical_head
    assert head is not None
    # Disable label smoothing so train() checkpointed grads and eval() non-checkpointed grads match identically
    head.label_smoothing = 0.0

    bsz, n_ev, t_len = 2, 16, 200
    h_out = torch.randn(bsz, n_ev, cfg.model.d_cfc, requires_grad=True)
    enc_out = torch.randn(bsz, t_len, cfg.model.d_model, requires_grad=True)
    ev_t = torch.linspace(0.1, 1.8, n_ev).unsqueeze(0).expand(bsz, -1).clone()
    dt_sec = torch.full((bsz, n_ev), 0.1)
    dt_beats = torch.full((bsz, n_ev), 0.25)
    ls = torch.zeros(bsz, n_ev, 4, dtype=torch.long)
    ls[:, :, 0] = STATE_TAP
    alm = torch.zeros(bsz, n_ev, 4)
    stems = torch.full((bsz, n_ev, 4), 0.25)
    cond_ev = torch.randn(bsz, n_ev, cfg.model.d_cond, requires_grad=True)
    ev_mask = torch.ones(bsz, n_ev, dtype=torch.bool)

    loss_ckpt, acc_ckpt = head.compute_loss(
        h_out, enc_out, ev_t, dt_sec, dt_beats, ls, alm, stems, cond_ev,
        event_mask=ev_mask, fps=100.0, chunk_size=4,
    )
    assert torch.isfinite(loss_ckpt) and float(loss_ckpt.item()) > 0.0
    assert 0.0 <= float(acc_ckpt.item()) <= 1.0
    loss_ckpt.backward()
    grads_ckpt = {k: p.grad.detach().clone() for k, p in head.named_parameters() if p.grad is not None}
    assert len(grads_ckpt) > 0
    assert all(torch.isfinite(g).all() for g in grads_ckpt.values())
    assert sum(float(g.abs().sum().item()) for g in grads_ckpt.values()) > 0.0

    # Compare against non-checkpointed eval-mode backward (dropout=0.0 => identical gradients)
    head.zero_grad(set_to_none=True)
    head.eval()
    loss_eval, _ = head.compute_loss(
        h_out.detach().requires_grad_(True),
        enc_out.detach().requires_grad_(True),
        ev_t, dt_sec, dt_beats, ls, alm, stems,
        cond_ev.detach().requires_grad_(True),
        event_mask=ev_mask, fps=100.0, chunk_size=4,
    )
    loss_eval.backward()
    for k, g_ck in grads_ckpt.items():
        p = dict(head.named_parameters())[k]
        assert p.grad is not None
        assert torch.allclose(g_ck, p.grad.detach(), atol=1e-5, rtol=1e-4), k

    # 2. Full-song generate_from_features (inpaint_end_sec=None) auto-closes trailing open LNs
    model.eval()
    orig_sample = model.decoder.lane_head.sample_step
    try:
        def _force_open_ln(hidden_i, active_ln_i, **kwargs):
            b = hidden_i.shape[0]
            act = torch.zeros(b, 4, dtype=torch.long, device=hidden_i.device)
            if float(active_ln_i[0, 0].item()) < 0.5:
                act[:, 0] = STATE_LN_HEAD
            else:
                act[:, 1] = STATE_TAP
            return act

        model.decoder.lane_head.sample_step = _force_open_ln  # type: ignore[method-assign]
        cond_v, _ = resolve_v3_condition(star_rating=6.0, mode_tag="HB")
        tps = [TimingPoint(time_ms=0.0, beat_length=400.0, meter=4, uninherited=True)]
        gen = model.generate_from_features(
            audio_feat=torch.randn(250, 128),
            cond_vec=cond_v,
            keycount=4,
            timing_points=tps,
            snap_divisor=48,
            guidance_mode="dual",
            cfg_scale=1.5,
            style_cfg_scale=1.25,
        )
        ok, errs = validate_event_sequence(gen["lane_states"], gen["active_ln_mask"], require_closed_end=True)
        assert ok, f"Full-song decode left unclosed/illegal LNs: {errs}"
        assert int((gen["lane_states"][:, 0] == STATE_LN_HEAD).sum().item()) >= 1
        assert int((gen["lane_states"][:, 0] == STATE_LN_TAIL).sum().item()) == int(
            (gen["lane_states"][:, 0] == STATE_LN_HEAD).sum().item()
        )
    finally:
        model.decoder.lane_head.sample_step = orig_sample  # type: ignore[method-assign]


def test_gamma_tech_priors_phase_closure_and_bpm_aware_bullet_gate() -> None:
    import sys as _sys
    from liquid_mania.model.cfc_decoder import LiquidMetricalTimeHead, build_metrical_phase_mask

    # 1. Per-skill corpus-fitted chord_density & Sunny 7D for Gamma Tech vs Gamma Jack
    cv_tech, m_tech = resolve_v3_condition(rc_dan=13.0, mode_tag="RC", skill_10d={"rc_tech": 1.0})
    cv_jack, m_jack = resolve_v3_condition(rc_dan=13.0, mode_tag="RC", skill_10d={"rc_jack": 1.0})
    assert 0.12 <= m_tech["chord_density"] <= 0.17, m_tech
    assert m_jack["chord_density"] >= 0.40, m_jack
    assert float(cv_tech[47].item()) >= 2.48  # log1p(X) aligned with real Gamma Tech (~2.54)
    assert float(cv_tech[48].item()) >= 3.30  # log1p(P) aligned with real Gamma Tech (~3.35)

    # 2. Landing-phase mask closure for 24-tick (blocks 5/24, 7/24, 11/24 off-grid drift!)
    pm24 = build_metrical_phase_mask(snap_divisor=24, forbid_triplets=False)
    for valid_p in (0, 6, 8, 12, 16, 18, 24, 30, 32, 36, 40, 42):
        assert bool(pm24[valid_p]), valid_p
    for invalid_p in (2, 4, 10, 14, 20, 22, 26, 28, 34, 38, 44, 46):
        assert not bool(pm24[invalid_p]), invalid_p

    # Sampling from phase 8/48 (1/6) with min_step_sec=0.042 at 210 BPM MUST land on a legal 24-tick phase
    head = LiquidMetricalTimeHead(d_cfc=32, d_model=32, d_cond=16, max_keycount=4, slot_dim=16)
    head.eval()
    beat_len = 60.0 / 210.0
    anchor = 0.514
    t_cur = anchor + (8.0 / 48.0) * beat_len  # on 1/6th beat
    k_all = torch.randn(1, 2000, 16)
    n_landed = 0
    for seed in range(25):
        torch.manual_seed(seed)
        t_nxt = head.sample_next_time_sec(
            h_i=torch.randn(1, 32),
            cur_lanes_i=torch.tensor([[1, 0, 0, 0]]),
            cur_active_ln_i=torch.zeros(1, 4),
            stem_probs_i=torch.full((1, 4), 0.25),
            cond_i=torch.randn(1, 16),
            k_all=k_all,
            t_cur_sec=t_cur,
            beat_len_sec=beat_len,
            max_time_sec=20.0,
            fps=100.0,
            time_temperature=1.0,
            min_step_sec=0.042,
            beat_anchor_sec=anchor,
            phase_valid_mask=pm24,
        )
        if t_nxt is None:
            continue
        n_landed += 1
        land_tick = int(round(((t_nxt - anchor) / beat_len) * 48.0)) % 48
        assert bool(pm24[land_tick]), f"Drifted onto illegal phase {land_tick}/48!"
    assert n_landed >= 20

    # 3. BPM-aware bullet gate: 210 BPM clean 1/4th minijacks (71.4ms) pass, 45ms vibro fails!
    _scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if _scripts_dir not in _sys.path:
        _sys.path.insert(0, _scripts_dir)
    from eval_playability import evaluate_beatmap_playability  # type: ignore[import-not-found]
    from liquid_mania.protocol.schema import ManiaBeatmap, ManiaNote

    bl210 = 60000.0 / 210.0  # 285.714ms, 1/4 = 71.43ms
    notes_210 = []
    for i in range(160):
        t_ms = int(round(514.0 + i * (bl210 / 4.0)))
        # Alternate lanes with 5% clean 1/4th minijacks (71.4ms)
        lane = 0 if (i % 20 in (0, 1)) else (i % 4)
        notes_210.append(ManiaNote(lane=lane, start_time_ms=t_ms, end_time_ms=t_ms, is_ln=False))
    bm_210 = ManiaBeatmap(
        keycount=4,
        notes=notes_210,
        timing_points=[TimingPoint(time_ms=514.0, beat_length=bl210, meter=4, uninherited=True)],
    )
    ev_210 = evaluate_beatmap_playability(bm_210, target_is_jack=False)
    assert ev_210["feasibility"]["bullet_85_rate"] >= 0.04
    assert ev_210["feasibility"]["bullet_eff_ms"] < 66.0
    assert ev_210["feasibility"]["bullet_eff_rate"] == 0.0
    assert ev_210["feasibility"]["pass_bullet"] is True

