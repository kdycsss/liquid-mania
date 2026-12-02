"""Unit tests for v3 BUG-A/B/C fixes, 4-layer Vibro clearing, 4K taxonomy, and timing/phase features."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from liquid_mania.data.lazer_cleaner import (
    is_excluded_dan_or_practice,
    is_whitelisted_ln_pack,
)
from liquid_mania.protocol.events import (
    PhysiologicalStateTracker,
    _compute_sv_curve,
    apply_condition_dropout_v3,
    build_condition_vector_v3,
    compute_dominant_bpm,
    compute_metrical_phase_features,
    compute_physiological_features,
    detect_multi_bpm,
    quantize_dt_beats_to_metrical_slot,
)
from liquid_mania.protocol.pattern_taxonomy_v3 import (
    DEAD_7K_SUBTYPES,
    SUBTYPE_20D_NAMES,
    annotate_chart_2s_v3,
    detect_vibro_4layer,
    detect_vibro_metadata,
    detect_vibro_physics_wall,
    normalize_mode_v3,
    parse_dual_dan_label,
    project_subtype_28d_to_20d,
)
from liquid_mania.protocol.schema import (
    COND_DIM_V3,
    METRICAL_BREAK_CLASS,
    METRICAL_NUM_CLASSES,
    ManiaBeatmap,
    ManiaNote,
    TimingPoint,
    physiological_feat_dim,
)

BRIDGE_PATH = Path(__file__).resolve().parents[1] / "tools" / "mma_bridge" / "analyze_batch.mjs"


def test_bug_a_dual_dan_label_parsing_100_percent_coverage():
    """BUG-A: Verify RC Dan + LN Dan (including named high-LN tiers) never coerce null -> 0."""
    rc, ln = parse_dual_dan_label("Epsilon low || Hypersovae LN 16 high", raw_numeric=None, ln_ratio=0.45)
    assert rc == pytest.approx(14.6)
    assert ln == pytest.approx(16.4)

    rc2, ln2 = parse_dual_dan_label("Lnlism LN 17 mid", raw_numeric=0.0, ln_ratio=0.95)
    assert rc2 is None
    assert ln2 == pytest.approx(17.0)

    rc3, ln3 = parse_dual_dan_label("Delta mid/high || LN 12 mid/low", raw_numeric=None, ln_ratio=0.35)
    assert rc3 == pytest.approx(14.2)
    assert ln3 == pytest.approx(11.8)

    rc4, ln4 = parse_dual_dan_label("Reform 4 mid", raw_numeric=4.0, ln_ratio=0.02)
    assert rc4 == pytest.approx(4.0)
    assert ln4 is None

    rc5, ln5 = parse_dual_dan_label("CloverWisp Theta low", raw_numeric=17.6, ln_ratio=0.05)
    assert rc5 == pytest.approx(17.6)
    assert ln5 is None


def test_bug_b_multi_bpm_constant_scroll_sv_target_zero():
    """BUG-B: Multi-BPM song with BPM-compensating greenlines must have sv_target == 0 everywhere."""
    tps = [
        TimingPoint(time_ms=0.0, beat_length=500.0, meter=4, uninherited=True),      # 120 BPM
        TimingPoint(time_ms=5000.0, beat_length=250.0, meter=4, uninherited=True),   # 240 BPM
        TimingPoint(time_ms=5000.0, beat_length=-200.0, meter=4, uninherited=False), # SV = 0.5x -> eff = 120 BPM
        TimingPoint(time_ms=10000.0, beat_length=333.3333, meter=4, uninherited=True), # 180 BPM
        TimingPoint(time_ms=10000.0, beat_length=-150.0, meter=4, uninherited=False),  # SV = 0.6667x -> eff = 120 BPM
    ]
    sv = _compute_sv_curve(tps, num_frames=1500, fps=100.0)
    assert sv.shape == (1500,)
    assert float(sv.abs().max().item()) < 0.01, f"Expected zero effective SV, got max={sv.abs().max().item()}"
    assert detect_multi_bpm(tps, duration_ms=15000.0) is True
    assert compute_dominant_bpm(tps, duration_ms=15000.0) in {120.0, 180.0, 240.0}

    # True visual SV effect (single BPM with 0.5x slowdown greenline) MUST remain nonzero
    tps_sv = [
        TimingPoint(time_ms=0.0, beat_length=333.3333, meter=4, uninherited=True),   # 180 BPM
        TimingPoint(time_ms=4000.0, beat_length=-200.0, meter=4, uninherited=False), # 0.5x slowdown
        TimingPoint(time_ms=6000.0, beat_length=-100.0, meter=4, uninherited=False), # back to 1.0x
    ]
    sv_true = _compute_sv_curve(tps_sv, num_frames=1000, fps=100.0)
    assert sv_true[500].item() == pytest.approx(np.log(0.5), abs=0.02)
    assert sv_true[200].item() == pytest.approx(0.0, abs=0.01)


def test_bug_c_single_song_ln_pack_whitelist_and_4layer_vibro():
    """BUG-C + 4-layer Vibro clearing: whitelist single-song LN packs, block vibro & marathons."""
    assert is_whitelisted_ln_pack("Hylotl's LN Pack", "LN 12", "Hylotl", duration_sec=140.0)
    assert not is_excluded_dan_or_practice("Hylotl's LN Pack", "LN 12", "Hylotl", duration_sec=140.0)
    assert not is_excluded_dan_or_practice("nayeonie LN Pack", "[Full LN]", "nayeonie", duration_sec=180.0)
    assert is_excluded_dan_or_practice("Hylotl's LN Pack Marathon", "Full Course", "Hylotl", duration_sec=600.0)

    # Layer 3 Metadata vibro with negative-phrase exemption
    assert detect_vibro_metadata("4k Vibro pack", "Arpia97's Vibro Inside")
    assert detect_vibro_metadata("arpia97's Vibro Anthology", "CLOSER")
    assert not detect_vibro_metadata("Blue_Potion's Handstream Pack #2", "wa. - Black Lotus (Less Vibro)")
    assert not detect_vibro_metadata("Normal Song", "No Vibro Edit")

    # Layer 1 Etterna MSD vibro vs high-BPM Chordjack
    is_v_ett, reasons_ett = detect_vibro_4layer(
        title="Unlabeled Map",
        version="Hard",
        mma_metrics={"etterna_8d": {"Overall": 26.0, "JackSpeed": 25.5, "Chordjack": 18.0}},
    )
    assert is_v_ett and "etterna_msd" in reasons_ett

    is_v_cj, _ = detect_vibro_4layer(
        title="Too Late Snow",
        version="x1.4",
        mma_metrics={"etterna_8d": {"Overall": 37.8, "JackSpeed": 27.2, "Chordjack": 37.8}},
    )
    assert not is_v_cj

    # Layer 4 pure-Python physics vibro wall (30-note 80ms direct jack)
    vibro_notes = [
        ManiaNote(lane=0, start_time_ms=1000 + i * 80, end_time_ms=1000 + i * 80, is_ln=False)
        for i in range(60)
    ]
    is_wall, wall_reasons = detect_vibro_physics_wall(vibro_notes, keycount=4)
    assert is_wall and "physics_direct_86ms" in wall_reasons

    # Normal stream must NOT trigger physics vibro wall
    stream_notes = [
        ManiaNote(lane=i % 4, start_time_ms=1000 + i * 75, end_time_ms=1000 + i * 75, is_ln=False)
        for i in range(120)
    ]
    is_wall_s, _ = detect_vibro_physics_wall(stream_notes, keycount=4)
    assert not is_wall_s


def test_4k_taxonomy_v3_cond74_phase12_and_causal_physiology():
    """Verify 20D subtype projection, 74-dim cond, 12ch phase, 48-tick slots, and causal physiology."""
    sub_28 = {name: 0.05 for name in SUBTYPE_20D_NAMES}
    for dead in DEAD_7K_SUBTYPES:
        sub_28[dead] = 0.5
    sub_20 = project_subtype_28d_to_20d(sub_28)
    assert len(sub_20) == 20
    assert abs(sum(sub_20.values()) - 1.0) < 1e-4
    for dead in DEAD_7K_SUBTYPES:
        assert dead not in sub_20

    assert normalize_mode_v3(0.05) == "RC"
    assert normalize_mode_v3(0.45) == "HB"
    assert normalize_mode_v3(0.95) == "LN"

    # 74-dim condition vector + dropout preserving pr_polarity
    cv = build_condition_vector_v3(
        osu_sr=6.5, sunny_sr=6.8, rc_dan=14.2, ln_dan=12.4,
        ln_ratio=0.42, hb_row_ratio=0.35, mode_tag="HB",
        quality_score=0.95, is_core=True, pr_polarity=-1.0,
    )
    assert cv.shape == (COND_DIM_V3,)
    assert cv[68].item() == pytest.approx(-1.0)
    dropped = apply_condition_dropout_v3(cv, group_drop_prob=1.0, full_drop_prob=0.0, preserve_pr_polarity=True)
    assert dropped[68].item() == pytest.approx(-1.0)

    # 12ch metrical phase
    tps = [TimingPoint(time_ms=0.0, beat_length=500.0, meter=4, uninherited=True)]
    phase = compute_metrical_phase_features(tps, num_frames=400, fps=100.0)
    assert phase.shape == (400, 12)
    assert torch.all(torch.isfinite(phase))

    # 48-tick metrical quantization
    dts = torch.tensor([0.25, 0.5, 1.0 / 3.0, 1.0, 2.0, 6.5], dtype=torch.float32)
    slots, res = quantize_dt_beats_to_metrical_slot(dts)
    assert slots.max().item() < METRICAL_NUM_CLASSES
    assert slots[-1].item() == METRICAL_BREAK_CLASS
    assert float(res[:-1].abs().max().item()) < 1e-4

    # Causal physiological state: batched == step-by-step tracker (zero train/infer drift)
    ts = np.array([1000, 1100, 1180, 1300, 1450, 1600], dtype=np.int32)
    ls = np.array(
        [[1, 0, 2, 0], [0, 1, 0, 0], [1, 0, 3, 1], [0, 2, 1, 0], [0, 3, 0, 1], [1, 0, 1, 0]],
        dtype=np.int64,
    )
    alm = np.array(
        [[0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 1, 0], [0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0]],
        dtype=np.float32,
    )
    lhs = np.array(
        [[0, 0, 0, 0], [0, 0, 0.1, 0], [0, 0, 0.18, 0], [0, 0, 0, 0], [0, 0.15, 0, 0], [0, 0, 0, 0]],
        dtype=np.float32,
    )
    batched = compute_physiological_features(ts, ls, alm, lhs, keycount=4)
    assert batched.shape == (6, physiological_feat_dim(4))
    tracker = PhysiologicalStateTracker(keycount=4)
    for i in range(len(ts)):
        step_obs = tracker.observe(float(ts[i]), alm[i], lhs[i])
        assert np.allclose(batched[i].numpy(), step_obs, atol=1e-6)
        tracker.update(float(ts[i]), ls[i])

    # 2s dynamic annotation sanity
    bm = ManiaBeatmap(
        keycount=4,
        notes=[
            ManiaNote(lane=i % 4, start_time_ms=500 + i * 120, end_time_ms=500 + i * 120 + (200 if i % 3 == 0 else 0), is_ln=(i % 3 == 0))
            for i in range(60)
        ],
        timing_points=tps,
    )
    ann = annotate_chart_2s_v3(bm)
    assert ann.mode_tag == "HB"
    assert ann.skill_10d_2s.shape == (ann.num_windows, 10)
    assert ann.sub_20d_2s.shape == (ann.num_windows, 20)
    assert ann.sunny_2s.shape == (ann.num_windows, 7)


def test_mma_bridge_js_syntax():
    """Verify analyze_batch.mjs passes Node.js syntax check cleanly."""
    proc = subprocess.run(["node", "--check", str(BRIDGE_PATH)], capture_output=True, text=True)
    assert proc.returncode == 0, f"node --check failed: {proc.stderr}"


def test_rate_clone_dedup_and_zero_leak_splits():
    """Verify multi-rate clone collapsing, solo-rate preservation, and 0.0% train/val leakage."""
    from liquid_mania.data.rate_dedup import (
        assign_zero_leak_splits,
        audit_split_leakage,
        compute_rate_invariant_pattern_fps,
        deduplicate_rate_clones,
        extract_rate_factor,
        strip_rate_and_normalize,
    )
    from liquid_mania.data.sampler_v3 import HB_LN_DAN_BINS, LN_DAN_BINS

    assert extract_rate_factor("Song A (1.15x)", "Hard") == (pytest.approx(1.15), True)
    assert extract_rate_factor("Song B", "x0.95 [210bpm]") == (pytest.approx(0.95), True)
    assert extract_rate_factor("Mega Pack Vol.3", "Song (1.2) [204 bpm]") == (pytest.approx(1.2), True)
    assert extract_rate_factor("saihate", "[4K] Coma [1,15x Rate]") == (pytest.approx(1.15), True)
    assert extract_rate_factor("Normal Song", "4K Insane") == (pytest.approx(1.0), False)
    assert strip_rate_and_normalize("Galaxy Collapse (1.2x) [270bpm]") == strip_rate_and_normalize("Galaxy Collapse")

    # Verify rate- & mirror-invariant exact pattern_fp catches cross-pack solo-rate clones!
    base_notes = [
        ManiaNote(lane=(i * 3 + (i // 4)) % 4, start_time_ms=1000 + i * 120, end_time_ms=1000 + i * 120 + (200 if i % 5 == 0 else 0), is_ln=(i % 5 == 0))
        for i in range(120)
    ]
    scaled_mirrored_notes = [
        ManiaNote(lane=3 - n.lane, start_time_ms=int(round(n.start_time_ms / 1.35)), end_time_ms=int(round(n.end_time_ms / 1.35)), is_ln=n.is_ln)
        for n in base_notes
    ]
    different_notes = [
        ManiaNote(lane=(i + 1) % 4, start_time_ms=1000 + i * 120, end_time_ms=1000 + i * 120, is_ln=False)
        for i in range(120)
    ]
    fp_base = compute_rate_invariant_pattern_fps(base_notes, keycount=4)
    fp_scaled_mir = compute_rate_invariant_pattern_fps(scaled_mirrored_notes, keycount=4)
    fp_diff = compute_rate_invariant_pattern_fps(different_notes, keycount=4)
    assert fp_base["pattern_fp"] and fp_base["pattern_fp"] == fp_scaled_mir["pattern_fp"]
    assert fp_base["pattern_mid80_fp"] and fp_base["pattern_mid80_fp"] == fp_scaled_mir["pattern_mid80_fp"]
    assert fp_base["pattern_fp"] != fp_diff["pattern_fp"]

    # Verify native 1.0x LN 1..16.5 bins sum to 1.0 with LN 10-13 peak & <=5% top tail
    assert sum(w for _, _, _, w in HB_LN_DAN_BINS) == pytest.approx(1.0)
    assert sum(w for _, _, _, w in LN_DAN_BINS) == pytest.approx(1.0)
    assert HB_LN_DAN_BINS[3] == ("HB_LN_10_13", 10.0, 13.0, 0.38)
    assert HB_LN_DAN_BINS[-1] == ("HB_LN_14.5_16.5", 14.5, 25.0, 0.04)
    assert LN_DAN_BINS[3] == ("LN_10_13", 10.0, 13.0, 0.35)
    assert LN_DAN_BINS[-1] == ("LN_14.5_16.5", 14.5, 25.0, 0.05)

    records = [
        # Cluster 1: 3 rate clones of same chart (should keep native 1.0x)
        {"osu_hash": "h1", "audio_hash": "a1", "beatmapset_id": "100", "beatmap_id": "1001", "artist": "Kurokotei", "title": "Galaxy Collapse", "version": "1.0x", "num_notes": 1500, "ln_ratio": 0.05, "hb_row_ratio": 0.02, "mode_tag": "RC", "in_existing_pack": True, "is_core": False, "quality_score": 0.7},
        {"osu_hash": "h2", "audio_hash": "a2", "beatmapset_id": "100", "beatmap_id": "1002", "artist": "Kurokotei", "title": "Galaxy Collapse (1.1x)", "version": "1.1x", "num_notes": 1500, "ln_ratio": 0.05, "hb_row_ratio": 0.02, "mode_tag": "RC", "in_existing_pack": True, "is_core": False, "quality_score": 0.7},
        {"osu_hash": "h3", "audio_hash": "a3", "beatmapset_id": "101", "beatmap_id": "1003", "artist": "Kurokotei", "title": "Galaxy Collapse 1.2x", "version": "x1.2", "num_notes": 1501, "ln_ratio": 0.05, "hb_row_ratio": 0.02, "mode_tag": "RC", "in_existing_pack": True, "is_core": False, "quality_score": 0.7},
        # Solo rate-tagged chart (unique in library -> MUST BE KEPT!)
        {"osu_hash": "h4", "audio_hash": "a4", "beatmapset_id": "200", "beatmap_id": "2001", "artist": "Camellia", "title": "Solo Speed Map", "version": "1.15x", "num_notes": 1100, "ln_ratio": 0.35, "hb_row_ratio": 0.30, "mode_tag": "HB", "in_existing_pack": True, "is_core": False, "quality_score": 0.75, "pattern_fp": fp_diff["pattern_fp"]},
        # Hidden cross-pack solo-rate clone (completely different pack title/artist/set, same rate+mirror invariant pattern_fp!)
        {"osu_hash": "h6", "audio_hash": "a6", "beatmapset_id": "400", "beatmap_id": "4001", "artist": "Various Artists", "title": "Impossible Jack Pack", "version": "The Light x1.35 [Mirrored]", "num_notes": 120, "ln_ratio": 0.20, "hb_row_ratio": 0.15, "mode_tag": "HB", "in_existing_pack": True, "is_core": False, "quality_score": 0.65, "pattern_fp": fp_scaled_mir["pattern_fp"]},
        {"osu_hash": "h7", "audio_hash": "a7", "beatmapset_id": "401", "beatmap_id": "4002", "artist": "OrigArtist", "title": "The Light", "version": "Light", "num_notes": 120, "ln_ratio": 0.20, "hb_row_ratio": 0.15, "mode_tag": "HB", "in_existing_pack": False, "is_core": True, "quality_score": 0.90, "pattern_fp": fp_base["pattern_fp"]},
        # Same song ("Galaxy Collapse") mapped completely differently by another mapper -> kept, but MUST share split with h1!
        {"osu_hash": "h5", "audio_hash": "a5", "beatmapset_id": "300", "beatmap_id": "3001", "artist": "Kurokotei", "title": "Galaxy Collapse", "version": "LN Remap", "num_notes": 2200, "ln_ratio": 0.65, "hb_row_ratio": 0.45, "mode_tag": "HB", "in_existing_pack": False, "is_core": True, "quality_score": 0.9},
    ]

    kept, dropped, stats = deduplicate_rate_clones(records)
    kept_hashes = {r["osu_hash"] for r in kept}
    assert kept_hashes == {"h1", "h4", "h5", "h7"}
    assert len(dropped) == 3
    assert stats["solo_rate_charts_kept"] == 1

    # Simulate legacy split conflict where a1 was train and a5 was val -> must resolve cleanly with 0 leaks!
    existing_splits = {"a1": "train", "a4": "val", "a5": "val"}
    sp_stats = assign_zero_leak_splits(kept, existing_splits, val_ratio=0.2, seed=42)
    leak = audit_split_leakage(kept)
    assert leak["zero_leak_pass"] is True
    assert leak["rate_clone_cross_split"] == 0
    assert leak["song_title_cross_split"] == 0
    assert sp_stats["resolved_legacy_conflicts"] == 1
    by_h = {r["osu_hash"]: r["split"] for r in kept}
    assert by_h["h1"] == by_h["h5"]
