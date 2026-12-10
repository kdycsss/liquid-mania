"""Unit & integration tests for Liquid-Mania v4.4 Pillar D (Eval, Diagnostics, 15-Family Critic & GRPO Reward)."""

from __future__ import annotations

import ast
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import struct
import wave

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import yaml

from liquid_mania.v4.audio_ssm import AudioSSMResult, compute_audio_ssm
from liquid_mania.v4.eval._corpus_io import FeatureCache
from liquid_mania.v4.eval.audio_salience import compute_audio_salience
from liquid_mania.v4.eval.critic import (
    CORRUPTION_FAMILIES_V44,
    CRITIC_IN_CHANNELS_V43,
    CRITIC_IN_CHANNELS_V44,
    NUM_STYLE_TOKENS_V43,
    CraftCriticV4,
    _GLOBAL_ALIGN_DIM_V43,
    _GLOBAL_ALIGN_DIM_V44,
    _compute_global_align_features,
    _corrupt_fill_accent_inversion,
    _ensure_v44_salience_and_ssm,
    build_critic_frame_features,
    corrupt_chart,
    expand_critic_to_v44,
    train_craft_critic,
)
from liquid_mania.v4.eval.diagnostics import (
    attach_drums_3band_to_salience,
    compute_beat_gated_motif_consistency,
    compute_drums_3band_100hz,
    compute_note_attack_lag_ms,
    compute_offline_diagnostics,
    compute_subbeat_accent_fidelity,
)
from liquid_mania.v4.eval.grpo_reward import (
    GrpoRewardEngine,
    compute_grpo_reward,
    compute_hard_vetoes,
    min_soft,
)
from liquid_mania.v4.eval.schema import (
    LAYER_A_QUANTILE_KEYS_V44,
    AudioSalience,
    CalibrationConfig,
    EvalChart,
    OfflineDiagnostics,
)
from liquid_mania.v4.eval.validate_real_charts import run_real_chart_validation_gate
from liquid_mania.v4.structure import StructureFeatures
from liquid_mania.v4.timing.interface import BeatGrid, RedLine

SR = 48000
REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_chord_chart(
    beat_patterns: list[list[int]],
    *,
    bpm: float = 205.0,
    offset_ms: float = 100.0,
    mirror: bool = False,
    time_shift_ms: float = 0.0,
    style_major: str | None = "jacks",
    style_subtype: str | None = "chordjacks",
    target_sunny_sr: float | None = 8.5,
) -> EvalChart:
    """Build a deterministic 1/4th-beat chart from per-beat 4-subdivision chord sizes [n0, n1, n2, n3]."""
    bg = BeatGrid.from_red_lines([RedLine(time_ms=offset_ms, bpm=bpm, meter=4)])
    starts: list[float] = []
    lanes: list[int] = []
    rng = np.random.default_rng(1234)
    for b_idx, pat in enumerate(beat_patterns):
        for s_idx, sz in enumerate(pat):
            if sz <= 0:
                continue
            t_ms = float(bg.beat_to_ms(float(b_idx) + 0.25 * float(s_idx))) + float(time_shift_ms)
            # Deterministic non-degenerate lanes per chord size
            if sz == 4:
                chosen = [0, 1, 2, 3]
            elif sz == 3:
                chosen = [0, 1, 3] if (s_idx % 2 == 0) else [0, 2, 3]
            elif sz == 2:
                chosen = [0, 2] if (s_idx % 2 == 0) else [1, 3]
            else:
                chosen = [int(rng.integers(0, 4))]
            for ln in chosen:
                starts.append(t_ms)
                lanes.append((3 - ln) if mirror else ln)
    s_arr = np.array(starts, dtype=np.float64)
    l_arr = np.array(lanes, dtype=np.uint8)
    order = np.lexsort((l_arr, s_arr))
    s_arr = s_arr[order]
    l_arr = l_arr[order]
    n = s_arr.size
    return EvalChart(
        start_ms=s_arr,
        end_ms=s_arr.copy(),
        lane=l_arr,
        is_ln=np.zeros(n, dtype=bool),
        hitsound=np.zeros(n, dtype=np.uint8),
        volume=np.full(n, 80, dtype=np.uint8),
        beat_grid=bg,
        rc_ln_mode="pure_rice",
        is_generated_v4_rc=True,
        target_sunny_sr=target_sunny_sr,
        style_major=style_major,
        style_subtype=style_subtype,
    )


def _synth_double_snare_audio(
    n_bars: int = 8,
    *,
    bpm: float = 205.0,
    offset_ms: float = 100.0,
    fill_beats_in_bar: tuple[int, ...] = (3,),
) -> tuple[np.ndarray, BeatGrid]:
    """Synthesize clean 48 kHz kick/snare/hat drums with double-1/4th snare fills (.50 & .75)."""
    bg = BeatGrid.from_red_lines([RedLine(time_ms=offset_ms, bpm=bpm, meter=4)])
    total_ms = float(bg.beat_to_ms(n_bars * 4 + 2))
    n_samp = int(round(total_ms * SR / 1000.0))
    wav = np.zeros(n_samp, dtype=np.float32)

    t_k = np.arange(int(0.060 * SR), dtype=np.float32) / SR
    kick_env = (np.sin(2.0 * np.pi * 65.0 * t_k) * np.exp(-t_k / 0.020)).astype(np.float32) * 0.90
    t_s = np.arange(int(0.045 * SR), dtype=np.float32) / SR
    rng_s = np.random.default_rng(77)
    snare_env = (
        (0.70 * np.sin(2.0 * np.pi * 1000.0 * t_s) + 0.30 * rng_s.standard_normal(t_s.size))
        * np.exp(-t_s / 0.015)
    ).astype(np.float32) * 0.75
    t_h = np.arange(int(0.018 * SR), dtype=np.float32) / SR
    hat_env = (np.sin(2.0 * np.pi * 8000.0 * t_h) * np.exp(-t_h / 0.005)).astype(np.float32) * 0.15

    def _add(t_ms: float, kernel: np.ndarray) -> None:
        i0 = int(round(t_ms * SR / 1000.0))
        i1 = min(n_samp, i0 + kernel.size)
        if i0 >= 0 and i1 > i0:
            wav[i0:i1] += kernel[: i1 - i0]

    for b in range(n_bars):
        for beat_i in range(4):
            gb = float(b * 4 + beat_i)
            _add(float(bg.beat_to_ms(gb + 0.00)), kick_env)
            _add(float(bg.beat_to_ms(gb + 0.25)), hat_env)
            _add(float(bg.beat_to_ms(gb + 0.50)), snare_env)
            if beat_i in fill_beats_in_bar:
                _add(float(bg.beat_to_ms(gb + 0.75)), snare_env)
            else:
                _add(float(bg.beat_to_ms(gb + 0.75)), hat_env)

    wav = np.clip(wav, -0.99, 0.99)
    return wav, bg


def _make_dummy_diag(**overrides: object) -> OfflineDiagnostics:
    base = dict(
        prec_no_air=0.90,
        recall_skeleton=0.90,
        max_active_gap_beats=2.0,
        boundary_uncovered_beats=1.0,
        accent_corr=0.60,
        layer_consistency=0.80,
        section_consistency=0.80,
        section_contrast=0.60,
        sunny_sr=8.5,
        osu_mania_sr=None,
        note_count=500,
        ln_count=0,
        stub_ln_count=0,
        mechanical_loop_bars=0,
        anchor_excess_ratio=0.0,
        illegal_snap_flip_rate=0.0,
        pr_corr=0.10,
        minijack_spacing_ok=0.80,
        wrist_degen_ratio=0.0,
        fast_vibro_max_streak=2,
        fast_jack_95_max_streak=3,
        windowed_sr_p10=7.5,
        drum_density_corr=0.60,
        drumless_4k_ratio=0.0,
        consec_jack_ratio=0.45,
        chord_1k_ratio=0.20,
        chord_2k_ratio=0.40,
        chord_3k_plus_ratio=0.40,
        fast_minijack_ratio=0.12,
        longjack_run_ratio=0.05,
        structure_boundary_alignment=0.80,
        rest_section_compliance=1.0,
        active_consec_jack_ratio=0.45,
        active_chord_1k_ratio=0.20,
        active_chord_2k_ratio=0.40,
        active_chord_3k_plus_ratio=0.40,
        active_fast_minijack_ratio=0.12,
        active_longjack_run_ratio=0.05,
        tech_complexity_score=0.40,
        oht_excess_ratio=0.02,
        ohjump_ratio=0.35,
        jump_row_count=40,
        fast_gap1_anchor_max_run=6,
        subbeat_accent_fidelity=0.90,
        beat_gated_motif_consistency=0.95,
    )
    base.update(overrides)
    return OfflineDiagnostics(**base)  # type: ignore[arg-type]


def _make_cal(reward_version: str = "v4.4") -> CalibrationConfig:
    return CalibrationConfig(
        calibration_split="train",
        active_hole_p99_beats=8.0,
        boundary_uncovered_p99_beats=12.0,
        mechanical_loop_p99_bars=4,
        dan_median_sunny_sr={"1st": 3.5, "alpha": 7.5, "beta": 8.5, "gamma": 9.5},
        layer_a_quantiles={},
        train_ref_lag_ms=0.0,
        reward_version=reward_version,  # type: ignore[arg-type]
        fast_vibro_p99_streak_75=3,
        fast_vibro_p99_streak_95=5,
        drumless_4k_p99=0.22,
        train_mj_p25=0.08,
        train_lj_p25=0.06,
        train_tech_p25=0.35,
    )


def _write_wav_mono(path: Path, wav: np.ndarray, sr: int = SR) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm16 = np.clip(np.round(wav * 32767.0), -32767, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())


# ---------------------------------------------------------------------------
# 1. Sub-Beat Accent Fidelity: 42334 > 42244 on double-snare beats
# ---------------------------------------------------------------------------


def test_subbeat_accent_fidelity_strictly_ranks_42334_over_42244() -> None:
    n_bars = 4
    wav, bg = _synth_double_snare_audio(n_bars=n_bars, bpm=205.0, offset_ms=100.0, fill_beats_in_bar=(3,))
    sal_mix = compute_audio_salience(wav, SR)
    d3 = compute_drums_3band_100hz(wav, SR, n_frames=sal_mix.times_ms.size)
    assert d3.shape == (sal_mix.times_ms.size, 3)
    assert d3.dtype == np.float32
    sal_3b = attach_drums_3band_to_salience(sal_mix, d3)

    # Normal beats: 4-2-3-2; Fill beat (beat 3): good 4-2-3-3(+4) vs inverted 4-2-2-4(+4)
    good_pats = [[4, 2, 3, 2], [4, 2, 3, 2], [4, 2, 3, 2], [4, 2, 3, 3]] * n_bars
    bad_pats = [[4, 2, 3, 2], [4, 2, 3, 2], [4, 2, 3, 2], [4, 2, 2, 4]] * n_bars
    # Also pure double-snare inverted beat comparison on every beat
    all_fill_wav, _ = _synth_double_snare_audio(n_bars=2, bpm=205.0, offset_ms=100.0, fill_beats_in_bar=(0, 1, 2, 3))
    sal_af = attach_drums_3band_to_salience(
        compute_audio_salience(all_fill_wav, SR),
        drums_waveform=all_fill_wav,
        sample_rate=SR,
    )
    ch_good = _make_chord_chart(good_pats, bpm=205.0, offset_ms=100.0)
    ch_bad = _make_chord_chart(bad_pats, bpm=205.0, offset_ms=100.0)
    ch_42334 = _make_chord_chart([[4, 2, 3, 3]] * 8, bpm=205.0, offset_ms=100.0)
    ch_42244 = _make_chord_chart([[4, 2, 2, 4]] * 8, bpm=205.0, offset_ms=100.0)

    # (a) Pure-DSP 3-band drums attached on salience
    s_good_3b = compute_subbeat_accent_fidelity(ch_good, sal_3b)
    s_bad_3b = compute_subbeat_accent_fidelity(ch_bad, sal_3b)
    assert 0.0 <= s_bad_3b < s_good_3b <= 1.0
    assert s_good_3b >= 0.85

    # (b) Every-beat double-snare 42334 vs 42244 (explicit + synthetic ideal 3-band impulse curve)
    s_42334_dsp = compute_subbeat_accent_fidelity(ch_42334, sal_af)
    s_42244_dsp = compute_subbeat_accent_fidelity(ch_42244, sal_af)
    assert s_42334_dsp > s_42244_dsp + 0.08

    # Synthetic analytic 3-band impulse curve with exact kick=1.0 on .00, snare=1.0 on .50 and .75
    t_len = sal_af.times_ms.size
    ideal_3b = np.zeros((t_len, 3), dtype=np.float32)
    for b_i in range(8):
        k_idx = int(round(float(bg.beat_to_ms(b_i + 0.00)) / 10.0))
        s2_idx = int(round(float(bg.beat_to_ms(b_i + 0.50)) / 10.0))
        s3_idx = int(round(float(bg.beat_to_ms(b_i + 0.75)) / 10.0))
        if 0 <= k_idx < t_len:
            ideal_3b[k_idx, 0] = 1.0
        if 0 <= s2_idx < t_len:
            ideal_3b[s2_idx, 1] = 1.0
        if 0 <= s3_idx < t_len:
            ideal_3b[s3_idx, 1] = 1.0
    s_42334_ideal = compute_subbeat_accent_fidelity(ch_42334, sal_af, drums_3band_100hz=ideal_3b)
    s_42244_ideal = compute_subbeat_accent_fidelity(ch_42244, sal_af, drums_3band_100hz=ideal_3b)
    assert s_42334_ideal >= 0.97
    assert s_42334_ideal > s_42244_ideal + 0.12

    # (c) Mix high-band flux fallback (stems unavailable)
    s_good_mix = compute_subbeat_accent_fidelity(ch_good, sal_mix)
    s_bad_mix = compute_subbeat_accent_fidelity(ch_bad, sal_mix)
    assert 0.0 <= s_bad_mix < s_good_mix <= 1.0

    # (d) Neutral fallback on empty / sparse chart with no 1/4th runs
    ch_empty = _make_chord_chart([], bpm=205.0, offset_ms=100.0)
    assert compute_subbeat_accent_fidelity(ch_empty, sal_3b) == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# 2. Beat-Gated Motif Consistency: Mirror Invariance & < 0.96 Exclusion
# ---------------------------------------------------------------------------


def test_beat_gated_motif_consistency_mirror_invariant_and_excludes_below_096() -> None:
    # 8 bars: Bar 4 matches Bar 0; Beats 0-1 are identical (sim >= 0.96), Beats 2-3 are variations (< 0.96)
    pats_consistent = [
        # Bar 0 (reference)
        [4, 2, 3, 2], [4, 2, 3, 2], [4, 2, 3, 2], [4, 2, 3, 2],
        # Bars 1..3
        [2, 1, 2, 1], [2, 1, 2, 1], [2, 1, 2, 1], [2, 1, 2, 1],
        [2, 1, 2, 1], [2, 1, 2, 1], [2, 1, 2, 1], [2, 1, 2, 1],
        [2, 1, 2, 1], [2, 1, 2, 1], [2, 1, 2, 1], [2, 1, 2, 1],
        # Bar 4 (repeats Bar 0 on beats 0-1, completely different fills on variation beats 2-3!)
        [4, 2, 3, 2], [4, 2, 3, 2], [1, 4, 1, 4], [4, 4, 4, 4],
    ]
    pats_inconsistent = [list(p) for p in pats_consistent]
    # Perturb high-sim repeated beat (Bar 4, Beat 0: 4232 -> 4222, Beat 1: 4232 -> 1414)
    pats_inconsistent[16] = [4, 2, 2, 2]
    pats_inconsistent[17] = [1, 4, 1, 4]

    ch_orig = _make_chord_chart(pats_consistent, bpm=180.0, offset_ms=0.0, mirror=False)
    ch_mirrored = _make_chord_chart(pats_consistent, bpm=180.0, offset_ms=0.0, mirror=True)
    # Also test hybrid mirroring (Bar 0 unmirrored, Bar 4 mirrored 0123 <-> 3210!)
    bar4_start = float(ch_orig.beat_grid.bar_bounds_ms(4)[0])
    lanes_hybrid = np.where(ch_orig.start_ms >= bar4_start - 1.0, 3 - ch_orig.lane, ch_orig.lane).astype(np.uint8)
    ch_hybrid_mirror = replace(ch_orig, lane=lanes_hybrid)
    ch_bad = _make_chord_chart(pats_inconsistent, bpm=180.0, offset_ms=0.0, mirror=False)

    n_bars = 5
    mp_bar = np.array([-1, -1, -1, -1, 0], dtype=np.int32)
    mp_sim = np.array([0.0, 0.0, 0.0, 0.0, 0.98], dtype=np.float32)
    adj_sim = np.zeros(n_bars, dtype=np.float32)
    nov = np.zeros(n_bars, dtype=np.float32)
    ssm = AudioSSMResult(
        matched_prior_bar=mp_bar,
        matched_prior_sim=mp_sim,
        adjacent_bar_sim=adj_sim,
        novelty=nov,
    )
    beat_sim = np.zeros((n_bars, 4), dtype=np.float32)
    beat_sim[4] = np.array([0.99, 0.96, 0.959, 0.85], dtype=np.float32)  # beats 2-3 strictly < 0.96!

    c_orig = compute_beat_gated_motif_consistency(ch_orig, ssm, matched_prior_beat_sim=beat_sim)
    c_mir = compute_beat_gated_motif_consistency(ch_mirrored, ssm, matched_prior_beat_sim=beat_sim)
    c_hyb = compute_beat_gated_motif_consistency(ch_hybrid_mirror, ssm, matched_prior_beat_sim=beat_sim)
    c_bad = compute_beat_gated_motif_consistency(ch_bad, ssm, matched_prior_beat_sim=beat_sim)

    # Identical on beats >= 0.96 even though beats 2-3 (< 0.96) differ wildly!
    assert c_orig == pytest.approx(1.0, abs=1e-9)
    # Strictly invariant to horizontal lane mirroring (0123 <-> 3210)!
    assert c_mir == pytest.approx(c_orig, abs=1e-12)
    assert c_hyb == pytest.approx(c_orig, abs=1e-12)
    # Perturbing >= 0.96 matched beats strictly drops consistency
    assert 0.0 <= c_bad < c_orig - 0.15

    # If all beats are < 0.96, neutral 0.5 returned
    beat_sim_low = np.full((n_bars, 4), 0.95, dtype=np.float32)
    assert compute_beat_gated_motif_consistency(ch_bad, ssm, matched_prior_beat_sim=beat_sim_low) == pytest.approx(0.5)
    # None beat_sim fallback returns 0.5
    assert compute_beat_gated_motif_consistency(ch_orig, ssm, matched_prior_beat_sim=None) == pytest.approx(0.5)

    # NaN entries in matched_prior_beat_sim are strictly skipped (never sneak past < thr)
    beat_sim_nan = np.full((n_bars, 4), np.nan, dtype=np.float32)
    beat_sim_nan[4, 0] = np.float32(0.99)
    assert compute_beat_gated_motif_consistency(ch_orig, ssm, matched_prior_beat_sim=beat_sim_nan) == pytest.approx(
        1.0, abs=1e-9
    )
    beat_sim_all_nan = np.full((n_bars, 4), np.nan, dtype=np.float32)
    assert compute_beat_gated_motif_consistency(ch_bad, ssm, matched_prior_beat_sim=beat_sim_all_nan) == pytest.approx(
        0.5
    )

    # BeatGrid jitter crossing 0.0 (which wraps t_bar0 by +1 bar!) stays exact via ssm_beat_grid + ssm_crop_offset_ms
    jitter_ms = 3.5
    ch_jit = replace(ch_orig, beat_grid=ch_orig.beat_grid.shift_offset(jitter_ms))
    c_jit = compute_beat_gated_motif_consistency(
        ch_jit,
        ssm,
        matched_prior_beat_sim=beat_sim,
        ssm_beat_grid=ch_orig.beat_grid,
        ssm_crop_offset_ms=-jitter_ms,
    )
    assert c_jit == pytest.approx(1.0, abs=1e-9)


# ---------------------------------------------------------------------------
# 3. Live Timing Self-Audit: compute_note_attack_lag_ms
# ---------------------------------------------------------------------------


def test_compute_note_attack_lag_ms_zero_early_and_late() -> None:
    wav, _ = _synth_double_snare_audio(n_bars=4, bpm=150.0, offset_ms=100.0, fill_beats_in_bar=())
    sal = compute_audio_salience(wav, SR)
    d3 = compute_drums_3band_100hz(wav, SR, n_frames=sal.times_ms.size)
    pats = [[4, 0, 3, 0]] * 16  # Hits on exact Kick (.00) and Snare (.50)

    ch_zero = _make_chord_chart(pats, bpm=150.0, offset_ms=100.0, time_shift_ms=0.0)
    ch_early = _make_chord_chart(pats, bpm=150.0, offset_ms=100.0, time_shift_ms=-4.0)
    ch_late = _make_chord_chart(pats, bpm=150.0, offset_ms=100.0, time_shift_ms=+6.0)

    res_0 = compute_note_attack_lag_ms(ch_zero, sal, drums_3band_100hz=d3)
    res_e = compute_note_attack_lag_ms(ch_early, sal, drums_3band_100hz=d3)
    res_l = compute_note_attack_lag_ms(ch_late, sal, drums_3band_100hz=d3)

    assert res_0["n_matched_drum_rows"] >= 20
    assert abs(float(res_0["note_vs_grid_median_ms"])) <= 0.1
    assert abs(float(res_0["note_vs_drum_attack_median_ms"])) <= 1.5
    assert float(res_e["note_vs_grid_median_ms"]) == pytest.approx(-4.0, abs=0.2)
    assert float(res_e["note_vs_drum_attack_median_ms"]) < -2.5
    assert float(res_l["note_vs_grid_median_ms"]) == pytest.approx(+6.0, abs=0.2)
    assert float(res_l["note_vs_drum_attack_median_ms"]) > +4.5

    ch_empty = _make_chord_chart([], bpm=150.0, offset_ms=100.0)
    res_emp = compute_note_attack_lag_ms(ch_empty, sal, drums_3band_100hz=d3)
    assert res_emp["n_matched_drum_rows"] == 0
    assert res_emp["note_vs_grid_median_ms"] == 0.0
    assert res_emp["note_vs_drum_attack_median_ms"] == 0.0


# ---------------------------------------------------------------------------
# 4. CraftCriticV4 v4.4 (37ch / 37d) + v4.3 (34ch / 35d) Backward Compat
# ---------------------------------------------------------------------------


def test_craft_critic_v44_37ch_37d_pad_invariance_expansion_and_v43_compat(tmp_path: Path) -> None:
    wav, bg = _synth_double_snare_audio(n_bars=4, bpm=180.0, offset_ms=100.0, fill_beats_in_bar=(3,))
    sal = attach_drums_3band_to_salience(compute_audio_salience(wav, SR), drums_waveform=wav, sample_rate=SR)
    ssm = compute_audio_ssm(wav, bg, sample_rate=SR)
    ch = _make_chord_chart([[4, 2, 3, 2], [4, 2, 3, 2], [4, 2, 3, 2], [4, 2, 3, 3]] * 4, bpm=180.0, offset_ms=100.0)

    sf = StructureFeatures(
        duration_sec=float(sal.times_ms[-1] / 1000.0),
        frame_rate_hz=2.0,
        section_probs=np.full((max(4, int(sal.times_ms[-1] / 500.0) + 1), 8), 0.125, dtype=np.float32),
        boundary_prob=np.zeros(max(4, int(sal.times_ms[-1] / 500.0) + 1), dtype=np.float32),
        segments=(),
    )

    # 37ch feature builder (+6ch cochlear slice auto-extraction!)
    feat37 = build_critic_frame_features(ch, sal, ssm, structure=sf, in_channels=CRITIC_IN_CHANNELS_V44)
    assert feat37.shape == (sal.times_ms.size, 37)
    assert float(np.max(feat37[:, 34:37])) > 0.1
    coch_6 = np.zeros((sal.times_ms.size, 6), dtype=np.float32)
    coch_6[:, [1, 3, 5]] = sal.drums_3band_100hz  # type: ignore[assignment]
    feat37_coch = build_critic_frame_features(
        ch, replace(sal, drums_3band_100hz=None), ssm, structure=sf, drums_3band_100hz=coch_6, in_channels=37
    )
    np.testing.assert_allclose(feat37_coch, feat37, atol=1e-6)
    # Missing stems -> zero-filled 34..36
    feat37_nostem = build_critic_frame_features(ch, replace(sal, drums_3band_100hz=None), ssm, in_channels=37)
    assert float(np.max(np.abs(feat37_nostem[:, 34:37]))) == 0.0

    # Global align 37d exact pad invariance (standalone 5-arg AND extra_global_v44)
    x1 = torch.from_numpy(feat37).unsqueeze(0)
    m1 = torch.ones((1, feat37.shape[0]), dtype=torch.bool)
    x_pad = torch.cat([x1, torch.randn((1, 128, 37), dtype=torch.float32) * 5.0], dim=1)
    m_pad = torch.cat([m1, torch.zeros((1, 128), dtype=torch.bool)], dim=1)
    g1 = _compute_global_align_features(x1, m1, global_align_dim=_GLOBAL_ALIGN_DIM_V44)
    g_pad = _compute_global_align_features(x_pad, m_pad, global_align_dim=_GLOBAL_ALIGN_DIM_V44)
    assert g1.shape == (1, 37)
    assert torch.allclose(g1, g_pad, atol=1e-5)

    # Model forward pad invariance & checkpoint round-trip (weights_only=True)
    torch.manual_seed(7)
    c44 = CraftCriticV4(
        in_channels=CRITIC_IN_CHANNELS_V44,
        global_align_dim=_GLOBAL_ALIGN_DIM_V44,
        num_style_tokens=NUM_STYLE_TOKENS_V43,
        style_vocab_version="v4.3",
        d_model=32,
        d_ff=64,
        cond_dim=16,
        dilations=(1, 2, 4),
        dropout=0.0,
        grad_checkpoint=False,
    ).eval()
    d_id = torch.tensor([20], dtype=torch.long)
    mo_id = torch.tensor([1], dtype=torch.long)
    st_id = torch.tensor([[3, 9]], dtype=torch.long)
    with torch.no_grad():
        z1 = c44(x1, m1, d_id, mo_id, st_id)
        z_pad = c44(x_pad, m_pad, d_id, mo_id, st_id)
        assert torch.allclose(z1, z_pad, atol=1e-4)
        ext = torch.tensor([[0.91, 0.88]], dtype=torch.float32)
        z1_e = c44(x1, m1, d_id, mo_id, st_id, extra_global_v44=ext)
        z_pad_e = c44(x_pad, m_pad, d_id, mo_id, st_id, extra_global_v44=ext)
        assert torch.allclose(z1_e, z_pad_e, atol=1e-4)

    p44 = tmp_path / "critic_v44.pt"
    c44.save_checkpoint(p44)
    c44_loaded = CraftCriticV4.from_checkpoint(p44, device="cpu", weights_only=True)
    assert c44_loaded.in_channels == 37
    assert c44_loaded.global_align_dim == 37
    sc44_a = c44.score(ch, sal, ssm, structure=sf)
    sc44_b = c44_loaded.score(ch, sal, ssm, structure=sf)
    assert sc44_a == pytest.approx(sc44_b, abs=1e-6)

    # Legacy v4.3 (34ch / 35d) checkpoint loading, scoring & warm-start expansion -> v4.4 (37ch / 37d)
    torch.manual_seed(9)
    c43 = CraftCriticV4(
        in_channels=CRITIC_IN_CHANNELS_V43,
        global_align_dim=_GLOBAL_ALIGN_DIM_V43,
        num_style_tokens=NUM_STYLE_TOKENS_V43,
        style_vocab_version="v4.3",
        d_model=32,
        d_ff=64,
        cond_dim=16,
        dilations=(1, 2, 4),
        dropout=0.0,
        grad_checkpoint=False,
    ).eval()
    p43 = tmp_path / "critic_v43.pt"
    c43.save_checkpoint(p43)
    c43_loaded = CraftCriticV4.from_checkpoint(p43, device="cpu", weights_only=True)
    assert c43_loaded.in_channels == 34 and c43_loaded.global_align_dim == 35
    # Scores cleanly even when v4.4 drums_3band_100hz & matched_prior_beat_sim are supplied!
    beat_sim_dummy = np.ones((max(1, ssm.matched_prior_bar.size), 4), dtype=np.float32)
    sc43 = c43_loaded.score(ch, sal, ssm, structure=sf, drums_3band_100hz=sal.drums_3band_100hz, matched_prior_beat_sim=beat_sim_dummy)
    assert 0.0 <= sc43 <= 1.0

    # Zero-init expansion v4.3 -> v4.4 loads strictly with exact tensor shapes
    exp_sd = expand_critic_to_v44(c43.state_dict(), num_style_tokens=NUM_STYLE_TOKENS_V43)
    assert exp_sd["stem.weight"].shape[1] == 37
    assert exp_sd["g_align_proj.0.weight"].shape[0] == 37
    assert exp_sd["g_align_proj.2.weight"].shape[1] == 37
    c44_exp = CraftCriticV4(
        in_channels=37,
        global_align_dim=37,
        num_style_tokens=NUM_STYLE_TOKENS_V43,
        style_vocab_version="v4.3",
        d_model=32,
        d_ff=64,
        cond_dim=16,
        dilations=(1, 2, 4),
        dropout=0.0,
        grad_checkpoint=False,
    ).eval()
    c44_exp.load_state_dict(exp_sd, strict=True)
    assert 0.0 <= c44_exp.score(ch, sal, ssm, structure=sf) <= 1.0


# ---------------------------------------------------------------------------
# 5. All 15 Corruption Families (incl. fill_accent_inversion & inconsistent_repeat_motif)
# ---------------------------------------------------------------------------


def test_all_15_corruption_families_and_v44_new_corruptions() -> None:
    assert len(CORRUPTION_FAMILIES_V44) == 15
    assert CORRUPTION_FAMILIES_V44[-2:] == ("fill_accent_inversion", "inconsistent_repeat_motif")

    # Build 8-bar chart with repeating motifs (bars 4..7 repeat bars 0..3) and double-snare fills on beat 3
    wav_4, bg_4 = _synth_double_snare_audio(n_bars=4, bpm=180.0, offset_ms=0.0, fill_beats_in_bar=(3,))
    bar4_len_s = int(round(float(bg_4.bar_bounds_ms(4)[0]) * SR / 1000.0))
    phrase = wav_4[:bar4_len_s]
    wav = np.concatenate([phrase, phrase, np.zeros(SR // 2, dtype=np.float32)])
    bg = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=180.0, meter=4)])
    sal = attach_drums_3band_to_salience(compute_audio_salience(wav, SR), drums_waveform=wav, sample_rate=SR)
    ssm_base = compute_audio_ssm(wav, bg, sample_rate=SR)

    n_bars_s = int(ssm_base.matched_prior_bar.size)
    mp_bar = ssm_base.matched_prior_bar.copy()
    mp_sim = ssm_base.matched_prior_sim.copy()
    beat_sim = np.zeros((n_bars_s, 4), dtype=np.float32)
    for b_i in range(4, min(8, n_bars_s)):
        mp_bar[b_i] = b_i - 4
        mp_sim[b_i] = 0.99
        beat_sim[b_i] = np.array([0.99, 0.99, 0.98, 0.98], dtype=np.float32)
    # Attach matched_prior_beat_sim onto AudioSSMResult if field exists (v4.4 audio_ssm), else pass explicitly
    if hasattr(ssm_base, "matched_prior_beat_sim"):
        ssm = AudioSSMResult(
            matched_prior_bar=mp_bar,
            matched_prior_sim=mp_sim,
            adjacent_bar_sim=ssm_base.adjacent_bar_sim,
            novelty=ssm_base.novelty,
            matched_prior_beat_sim=beat_sim,
        )
    else:
        ssm = AudioSSMResult(
            matched_prior_bar=mp_bar,
            matched_prior_sim=mp_sim,
            adjacent_bar_sim=ssm_base.adjacent_bar_sim,
            novelty=ssm_base.novelty,
        )

    bar_pats = [[4, 2, 3, 2], [4, 2, 3, 2], [4, 2, 3, 2], [4, 2, 3, 3]]
    ch = _make_chord_chart(bar_pats * 8, bpm=180.0, offset_ms=0.0)

    # Wrong-song pool (different cluster)
    wav_other, bg_other = _synth_double_snare_audio(n_bars=5, bpm=145.0, offset_ms=50.0, fill_beats_in_bar=(1,))
    sal_other = attach_drums_3band_to_salience(
        compute_audio_salience(wav_other, SR), drums_waveform=wav_other, sample_rate=SR
    )
    ssm_other = compute_audio_ssm(wav_other, bg_other, sample_rate=SR)
    wrong_pool = [{"cluster_id": "other_cl", "salience": sal_other, "audio_ssm": ssm_other, "beat_grid": bg_other}]

    # All 15 families execute cleanly and yield valid 37ch features
    for idx_f, fam in enumerate(CORRUPTION_FAMILIES_V44):
        cor = corrupt_chart(
            fam,
            ch,
            sal,
            ssm,
            rng=np.random.default_rng(500 + idx_f),
            cluster_id="orig_cl",
            wrong_song_pool=wrong_pool,
            style_vocab_version="v4.3",
        )
        feat = build_critic_frame_features(
            cor.chart,
            cor.salience,
            cor.audio_ssm,
            ssm_beat_grid=cor.ssm_beat_grid,
            ssm_crop_offset_ms=cor.ssm_crop_offset_ms,
            in_channels=37,
        )
        assert feat.shape == (sal.times_ms.size, 37)
        assert np.all(np.isfinite(feat))
        if fam == "wrong_song":
            assert cor.salience.drums_3band_100hz is not None
            assert cor.salience.drums_3band_100hz.shape == (sal.times_ms.size, 3)
            assert float(np.max(np.abs(cor.salience.drums_3band_100hz[0]))) == 0.0

    # Deep test #14A: fill_accent_inversion (fill inversion variant)
    cor_fill = _corrupt_fill_accent_inversion(
        ch, sal, ssm, np.random.default_rng(44), force_variant="fill_inversion"
    )
    assert cor_fill.meta["variant"] == "fill_inversion"
    assert cor_fill.meta["n_inverted_beats"] >= 4
    # Preserves global note count tightly (global SR nearly unchanged!)
    assert abs(cor_fill.chart.start_ms.size - ch.start_ms.size) / max(1, ch.start_ms.size) <= 0.05
    fid_orig = compute_subbeat_accent_fidelity(ch, sal)
    fid_cor = compute_subbeat_accent_fidelity(cor_fill.chart, sal)
    assert fid_cor < fid_orig - 0.15

    # Deep test #14B: fill_accent_inversion (brake overrun ghost notes variant)
    # Create audio + chart with explicit 2-beat abrupt silence brakes every 2 bars
    wav_brk = wav.copy()
    pats_brk: list[list[int]] = []
    for b_i in range(8):
        if b_i % 2 == 1:
            # Beat 0-1 active, Beats 2-3 complete abrupt silence brake!
            pats_brk.extend([[4, 2, 3, 2], [4, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
            t_stop0 = int(round((float(bg.beat_to_ms(b_i * 4 + 1.0)) + 25.0) * SR / 1000.0))
            t_stop1 = int(round((float(bg.beat_to_ms((b_i + 1) * 4)) - 15.0) * SR / 1000.0))
            wav_brk[max(0, t_stop0) : min(wav_brk.size, t_stop1)] = 0.0
        else:
            pats_brk.extend(bar_pats)
    sal_brk = attach_drums_3band_to_salience(compute_audio_salience(wav_brk, SR), drums_waveform=wav_brk, sample_rate=SR)
    ch_brk = _make_chord_chart(pats_brk, bpm=180.0, offset_ms=0.0)
    cor_brk = _corrupt_fill_accent_inversion(
        ch_brk, sal_brk, ssm, np.random.default_rng(77), force_variant="brake_overrun"
    )
    assert cor_brk.meta["variant"] == "brake_overrun"
    assert cor_brk.meta["n_overrun_notes"] >= 4
    assert cor_brk.chart.start_ms.size > ch_brk.start_ms.size

    # Deep test #15: inconsistent_repeat_motif
    cor_rep = corrupt_chart(
        "inconsistent_repeat_motif",
        ch,
        sal,
        ssm,
        rng=np.random.default_rng(88),
        style_vocab_version="v4.3",
    )
    assert cor_rep.salience is sal
    assert cor_rep.audio_ssm is ssm
    assert cor_rep.meta["n_perturbed_beats"] >= 4
    mc_orig = compute_beat_gated_motif_consistency(ch, ssm, matched_prior_beat_sim=beat_sim)
    mc_cor = compute_beat_gated_motif_consistency(cor_rep.chart, ssm, matched_prior_beat_sim=beat_sim)
    assert mc_orig == pytest.approx(1.0, abs=1e-6)
    assert mc_cor < mc_orig - 0.05


# ---------------------------------------------------------------------------
# 6. GRPO Reward v4.4 Exact Formula & Backward Compat with v4.0/v4.2/v4.3/v4.3.1
# ---------------------------------------------------------------------------


def test_grpo_reward_profile_v44_exact_formula_vetoes_and_legacy_compat() -> None:
    cal_v44 = _make_cal("v4.4")
    cal_v43 = _make_cal("v4.3")
    bg = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=180.0, meter=4)])
    ch = EvalChart(
        start_ms=np.array([100.0], dtype=np.float64),
        end_ms=np.array([100.0], dtype=np.float64),
        lane=np.array([0], dtype=np.uint8),
        is_ln=np.array([False], dtype=bool),
        hitsound=np.array([0], dtype=np.uint8),
        volume=np.array([80], dtype=np.uint8),
        beat_grid=bg,
        rc_ln_mode="pure_rice",
        is_generated_v4_rc=True,
        target_sunny_sr=8.5,
        style_major="jacks",
        style_subtype="chordjacks",
    )
    diag = _make_dummy_diag(
        sunny_sr=8.5,
        windowed_sr_p10=7.5,
        drum_density_corr=0.40,         # r_drum_2s = 0.5 + 0.5*0.4 = 0.70
        subbeat_accent_fidelity=0.80,   # r_energy_v44 = 0.55*0.70 + 0.45*0.80 = 0.745
        structure_boundary_alignment=0.80,
        section_consistency=0.60,
        beat_gated_motif_consistency=0.90,  # r_struct_v44 = 0.45*0.80 + 0.25*0.60 + 0.30*0.90 = 0.78
        oht_excess_ratio=0.12,          # p_oht = (0.12-0.04)/0.16 = 0.50
        ohjump_ratio=0.72,              # jacks exempt -> p_ohj = 0.0
        fast_gap1_anchor_max_run=14,    # p_anc = (14-10)/8 = 0.50 -> r_ergo_soft = 1 - (0.40*0.5 + 0.30*0.5) = 0.65
    )

    out_v44 = compute_grpo_reward(ch, diag, 0.85, cal_v44, reward_profile="v4.4")
    exp_r_energy = 0.55 * 0.70 + 0.45 * 0.80
    exp_r_struct = 0.45 * 0.80 + 0.25 * 0.60 + 0.30 * 0.90
    exp_r_ergo = 1.0 - (0.40 * 0.50 + 0.30 * 0.50)
    exp_r_quality = 0.56 * 0.85 + 0.12 * exp_r_energy + 0.16 * out_v44.r_style + 0.10 * exp_r_struct + 0.06 * exp_r_ergo
    exp_r_env = min_soft(exp_r_quality, out_v44.r_diff)

    assert out_v44.r_energy == pytest.approx(exp_r_energy, abs=1e-6)
    assert out_v44.r_struct == pytest.approx(exp_r_struct, abs=1e-6)
    assert out_v44.r_ergo_soft == pytest.approx(exp_r_ergo, abs=1e-6)
    assert out_v44.r_env == pytest.approx(exp_r_env, abs=1e-6)
    assert set(out_v44.veto_flags.keys()) == {
        "active_hole",
        "stub_ln",
        "mechanical_loop",
        "fast_vibro",
        "drumless_4k",
    }

    # Asymmetric r_diff: under-shooting by -1.0* is penalized strictly harder than over-shooting by +1.0*
    r_under = compute_grpo_reward(ch, replace(diag, sunny_sr=7.5), 0.85, cal_v44, reward_profile="v4.4")
    r_over = compute_grpo_reward(ch, replace(diag, sunny_sr=9.5), 0.85, cal_v44, reward_profile="v4.4")
    assert r_under.r_diff < r_over.r_diff

    # Hard vetoes still fire identically on v4.4 calibration
    v_flags = compute_hard_vetoes(
        replace(diag, fast_vibro_max_streak=10, drumless_4k_ratio=0.50), ch, cal_v44
    )
    assert v_flags["fast_vibro"] == pytest.approx(1.0)
    assert v_flags["drumless_4k"] == pytest.approx(1.0)

    # Legacy v4.3 / v4.3.1 profiles remain 100% intact and distinct from v4.4
    out_v43 = compute_grpo_reward(ch, diag, 0.85, cal_v43, reward_profile="v4.3")
    out_v431 = compute_grpo_reward(ch, diag, 0.85, cal_v43, reward_profile="v4.3.1")
    assert out_v43.r_energy == pytest.approx(0.70, abs=1e-6)
    assert out_v431.r_energy == pytest.approx(0.70, abs=1e-6)
    assert out_v431.r_struct == pytest.approx(0.55 * 0.80 + 0.45 * 0.60, abs=1e-6)
    # v4.4 also accepts v4.3 calibration gracefully
    out_v44_on_v43cal = compute_grpo_reward(ch, diag, 0.85, cal_v43, reward_profile="v4.4")
    assert out_v44_on_v43cal.r_env == pytest.approx(out_v44.r_env, abs=1e-6)

    # Reject invalid reward_profile
    with pytest.raises(ValueError, match="Unsupported reward_profile"):
        compute_grpo_reward(ch, diag, 0.85, cal_v44, reward_profile="v9.9")  # type: ignore[arg-type]

    # GrpoRewardEngine.score_rollout end-to-end with 37ch/37d Critic & 5-ch waveform
    wav, bg_s = _synth_double_snare_audio(n_bars=4, bpm=180.0, offset_ms=100.0, fill_beats_in_bar=(3,))
    wav5 = np.stack([wav, wav, np.zeros_like(wav), np.zeros_like(wav), np.zeros_like(wav)], axis=0)
    ch_roll = _make_chord_chart([[4, 2, 3, 2], [4, 2, 3, 2], [4, 2, 3, 2], [4, 2, 3, 3]] * 4, bpm=180.0, offset_ms=100.0)
    critic_tiny = CraftCriticV4(
        in_channels=37,
        global_align_dim=37,
        num_style_tokens=NUM_STYLE_TOKENS_V43,
        style_vocab_version="v4.3",
        d_model=16,
        d_ff=32,
        cond_dim=16,
        dilations=(1, 2),
        dropout=0.0,
        grad_checkpoint=False,
    ).eval()
    engine = GrpoRewardEngine(critic=critic_tiny, calibration=cal_v44)
    res_eng = engine.score_rollout(ch_roll, wav5, SR, reward_profile="v4.4")
    assert 0.0 <= res_eng.r_craft <= 1.0
    assert 0.0 <= res_eng.diagnostics.subbeat_accent_fidelity <= 1.0
    assert 0.0 <= res_eng.diagnostics.beat_gated_motif_consistency <= 1.0
    assert np.isfinite(res_eng.r_env)


# ---------------------------------------------------------------------------
# 7. critic_v4_4.yaml Config + Mini Train + 15-Family Gate Round-Trip
# ---------------------------------------------------------------------------


def test_critic_v44_config_and_mini_train_gate_roundtrip(tmp_path: Path) -> None:
    cfg_path = REPO_ROOT / "configs" / "v4" / "critic_v4_4.yaml"
    assert cfg_path.is_file()
    raw_txt = cfg_path.read_text(encoding="utf-8")
    assert "C:\\" not in raw_txt and "C:/" not in raw_txt
    cfg = yaml.safe_load(raw_txt)
    assert cfg["critic_version"] == "v4.4"
    assert cfg["in_channels"] == 37
    assert cfg["global_align_dim"] == 37
    assert cfg["batch_size"] == 30
    assert "demucs_ft_v4_4" in str(cfg["demucs_dir"])
    assert "structure_v4_3" in str(cfg["structure_dir"])

    # Build tiny synthetic canonical corpus (4 train + 2 val charts) and run 2-step train + v4.4 gate!
    cdir = tmp_path / "canonical"
    blobs_dir = cdir / "extra_blobs"
    cdir.mkdir(parents=True, exist_ok=True)
    blobs_dir.mkdir(parents=True, exist_ok=True)

    songs_rows = []
    charts_rows = []
    sidecar_rows = []
    asc_rows = []
    tp_rows = []
    ev_by_split: dict[str, list[dict[str, object]]] = {"train": [], "val": []}

    for idx in range(6):
        split = "train" if idx < 4 else "val"
        bpm = 170.0 + 5.0 * idx
        wav, _ = _synth_double_snare_audio(n_bars=5, bpm=bpm, offset_ms=0.0, fill_beats_in_bar=(3,))
        sha = f"{idx + 440:064x}"
        wav_path = blobs_dir / f"{sha}.wav"
        _write_wav_mono(wav_path, wav, SR)
        dur_s = float(wav.size / SR)
        cid = f"c_{idx:03d}"
        ch = _make_chord_chart(
            [[4, 2, 3, 2], [4, 2, 3, 2], [4, 2, 3, 2], [4, 2, 3, 3]] * 5,
            bpm=bpm,
            offset_ms=0.0,
        )
        songs_rows.append(
            {
                "audio_sha256": sha,
                "source_root": "extra_blobs",
                "local_blob_relpath": f"extra_blobs/{sha}.wav",
                "duration_sec": dur_s,
            }
        )
        charts_rows.append(
            {
                "chart_id": cid,
                "audio_sha256": sha,
                "cluster_id": f"cl_{idx}",
                "split": split,
                "source_tier": "dan_single",
                "note_count": int(ch.start_ms.size),
                "duration_sec": dur_s,
                "audio_filename": f"song_{idx}.wav",
                "has_nontrivial_hitsounds": False,
            }
        )
        sidecar_rows.append(
            {
                "chart_id": cid,
                "sunny_sr": 7.5 + 0.2 * idx,
                "dan_tier": "alpha" if idx % 2 == 0 else "beta",
                "is_vibro_spam": False,
                "chart_mode_v4": "PURE_RC",
                "tags": ["chordjack"],
                "style_major": "jacks",
                "style_subtype": "chordjacks",
                "style_tech": False,
            }
        )
        asc_rows.append({"chart_id": cid, "pr_corr": 0.05, "is_pitch_relevant": False})
        tp_rows.append(
            {
                "chart_id": cid,
                "tp_order": 0,
                "time_ms": 0.0,
                "beat_length_ms": 60000.0 / bpm,
                "meter": 4,
                "uninherited": True,
            }
        )
        for s_t, e_t, ln_v, is_ln_v, hs_v, vol_v in zip(
            ch.start_ms, ch.end_ms, ch.lane, ch.is_ln, ch.hitsound, ch.volume
        ):
            ev_by_split[split].append(
                {
                    "chart_id": cid,
                    "start_time_ms": float(s_t),
                    "end_time_ms": float(e_t),
                    "lane": int(ln_v),
                    "is_ln": bool(is_ln_v),
                    "hitsound": int(hs_v),
                    "volume": int(vol_v),
                }
            )

    pq.write_table(pa.Table.from_pylist(songs_rows), cdir / "songs.parquet")
    pq.write_table(pa.Table.from_pylist(charts_rows), cdir / "charts.parquet")
    pq.write_table(pa.Table.from_pylist(sidecar_rows), cdir / "sidecar_v4_3.parquet")
    pq.write_table(pa.Table.from_pylist(sidecar_rows), cdir / "sidecar_v4.parquet")
    pq.write_table(pa.Table.from_pylist(asc_rows), cdir / "audio_sidecar_v4.parquet")
    pq.write_table(pa.Table.from_pylist(tp_rows), cdir / "timing_points.parquet")
    for sp, rows_sp in ev_by_split.items():
        pq.write_table(pa.Table.from_pylist(rows_sp), cdir / f"events_{sp}.parquet")

    mini_cfg = dict(cfg)
    mini_cfg.update(
        {
            "d_model": 16,
            "d_ff": 32,
            "cond_dim": 16,
            "dilations": [1, 2],
            "batch_size": 4,
            "total_steps": 2,
            "val_every": 2,
            "grad_checkpoint": False,
            "demucs_dir": None,
            "structure_dir": None,
        }
    )
    mini_cfg_path = tmp_path / "mini_critic_v44.yaml"
    mini_cfg_path.write_text(yaml.safe_dump(mini_cfg), encoding="utf-8")

    out_ckpt = tmp_path / "craft_critic_v4_4.pt"
    saved = train_craft_critic(
        config_path=mini_cfg_path,
        canonical_dir=cdir,
        out_ckpt=out_ckpt,
        audio_mode="local_ref",
        salience_cache_dir=tmp_path / "cache",
        device_str="cpu",
        max_steps_override=2,
    )
    assert saved.is_file()
    loaded_c = CraftCriticV4.from_checkpoint(saved, device="cpu", weights_only=True)
    assert loaded_c.in_channels == 37
    assert loaded_c.global_align_dim == 37

    out_cal = tmp_path / "calibration_v4_4.json"
    out_rep = tmp_path / "gate_v4_4.json"
    report = run_real_chart_validation_gate(
        canonical_dir=cdir,
        critic_ckpt=out_ckpt,
        v3_manifest=None,
        out_calibration=out_cal,
        out_report=out_rep,
        audio_mode="local_ref",
        salience_cache_dir=tmp_path / "cache",
        reward_version="v4.4",
        min_val_positives=2,
        min_v3_pairs=0,
        min_ood_pairs=0,
        device="cpu",
    )
    assert report["reward_version"] == "v4.4"
    assert set(report["per_corruption_win_rates"].keys()) == set(CORRUPTION_FAMILIES_V44)
    assert len(report["per_corruption_win_rates"]) == 15

    cal_loaded = CalibrationConfig.from_json(out_cal)
    assert cal_loaded.reward_version == "v4.4"
    for k in LAYER_A_QUANTILE_KEYS_V44:
        assert k in cal_loaded.layer_a_quantiles


# ---------------------------------------------------------------------------
# 8. Cold-vs-Warm _ensure_v44_salience_and_ssm Stem-Aware SSM Parity (float32)
# ---------------------------------------------------------------------------


def test_ensure_v44_cold_vs_warm_stem_ssm_parity(tmp_path: Path) -> None:
    """Cold and warm cache runs must BOTH produce exact stem-aware float32 AudioSSMResult & 3-band drums."""
    # Construct 8-bar 5-ch audio where mix has a loud constant harmonic synth pad across bars 0..7,
    # while drums stem has a quiet beat-3 fill in bar 0..3 and a distinct double-snare fill in bar 4..7!
    drums_4a, bg_4 = _synth_double_snare_audio(n_bars=4, bpm=180.0, offset_ms=0.0, fill_beats_in_bar=())
    drums_4b, _ = _synth_double_snare_audio(n_bars=4, bpm=180.0, offset_ms=0.0, fill_beats_in_bar=(2, 3))
    bar4_len = int(round(float(bg_4.bar_bounds_ms(4)[0]) * SR / 1000.0))
    drums_wav = np.concatenate([drums_4a[:bar4_len], drums_4b[:bar4_len], np.zeros(SR // 4, dtype=np.float32)])
    t_all = np.arange(drums_wav.size, dtype=np.float32) / float(SR)
    synth_pad = (0.55 * np.sin(2.0 * np.pi * 220.0 * t_all) + 0.35 * np.sin(2.0 * np.pi * 440.0 * t_all)).astype(
        np.float32
    )
    mix_wav = np.clip(synth_pad + 0.40 * drums_wav, -0.99, 0.99).astype(np.float32)
    wav5 = np.stack(
        [mix_wav, drums_wav, np.zeros_like(mix_wav), np.zeros_like(mix_wav), synth_pad], axis=0
    )
    bg = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=180.0, meter=4)])

    class _Stub5ChLoader:
        def __init__(self, demucs_dir: Path) -> None:
            self.demucs_dir = demucs_dir

        def load_5ch_48k(self, _sha: str) -> np.ndarray:
            return wav5

        def load_mono_48k(self, _sha: str) -> np.ndarray:
            return mix_wav

    cache_dir = tmp_path / "v44_parity_cache"
    demucs_dir = tmp_path / "fake_demucs"
    demucs_dir.mkdir(parents=True)
    loader = _Stub5ChLoader(demucs_dir)
    cache = FeatureCache(cache_dir)
    sha = "a" * 64

    gt_stem_ssm = compute_audio_ssm(mix_wav, bg, sample_rate=SR, drums_waveform=drums_wav)
    assert gt_stem_ssm.matched_prior_beat_sim is not None

    # Run 1 (cold cache): FeatureCache misses and computes mix-only ssm; _ensure_v44 MUST upgrade to stem-aware!
    sal_cold, ssm_cold_raw = cache.get_or_compute(sha, bg, loader, need_stems=True)  # type: ignore[arg-type]
    sal_cold, ssm_cold = _ensure_v44_salience_and_ssm(
        sal_cold,
        ssm_cold_raw,
        audio_sha256=sha,
        beat_grid=bg,
        loader=loader,  # type: ignore[arg-type]
        cache_dir=cache_dir,
        need_stems=True,
    )
    assert sal_cold.drums_3band_100hz is not None
    assert ssm_cold.matched_prior_beat_sim is not None
    assert ssm_cold.matched_prior_beat_sim.dtype == np.float32
    np.testing.assert_array_equal(ssm_cold.matched_prior_bar, gt_stem_ssm.matched_prior_bar)
    np.testing.assert_array_equal(ssm_cold.matched_prior_beat_sim, gt_stem_ssm.matched_prior_beat_sim)

    # Run 2 (warm cache): FeatureCache hits legacy v4.3 ssm/ (no matched_prior_beat_sim); _ensure_v44 reloads ssm_v44/!
    sal_warm, ssm_warm_raw = cache.get_or_compute(sha, bg, loader, need_stems=True)  # type: ignore[arg-type]
    sal_warm, ssm_warm = _ensure_v44_salience_and_ssm(
        sal_warm,
        ssm_warm_raw,
        audio_sha256=sha,
        beat_grid=bg,
        loader=loader,  # type: ignore[arg-type]
        cache_dir=cache_dir,
        need_stems=True,
    )
    assert sal_warm.drums_3band_100hz is not None
    assert ssm_warm.matched_prior_beat_sim is not None
    assert ssm_warm.matched_prior_beat_sim.dtype == np.float32
    # Exact bit-for-bit float32 parity between cold and warm runs (zero float16 rounding!)
    np.testing.assert_array_equal(ssm_warm.matched_prior_bar, ssm_cold.matched_prior_bar)
    np.testing.assert_array_equal(ssm_warm.matched_prior_sim, ssm_cold.matched_prior_sim)
    np.testing.assert_array_equal(ssm_warm.matched_prior_beat_sim, ssm_cold.matched_prior_beat_sim)


# ---------------------------------------------------------------------------
# 9. Strict AST Isolation across src/liquid_mania/v4/eval/
# ---------------------------------------------------------------------------


def test_eval_package_strict_ast_isolation() -> None:
    eval_dir = REPO_ROOT / "src" / "liquid_mania" / "v4" / "eval"
    forbidden_roots = {
        "demucs",
        "transformers",
        "songformer",
        "audio_separator",
        "torchaudio",
        "ncps",
        "beat_this",
    }
    forbidden_prefixes = (
        "liquid_mania.inference",
        "liquid_mania.v4.inference",
        "liquid_mania.v4.model",
    )

    py_files = sorted(eval_dir.glob("*.py"))
    assert len(py_files) >= 6
    for py_path in py_files:
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    mod = alias.name
                    assert mod.split(".")[0] not in forbidden_roots, f"{py_path.name} imports {mod}"
                    assert not mod.startswith(forbidden_prefixes), f"{py_path.name} imports {mod}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                mod = node.module
                assert mod.split(".")[0] not in forbidden_roots, f"{py_path.name} imports from {mod}"
                assert not mod.startswith(forbidden_prefixes), f"{py_path.name} imports from {mod}"
