"""Comprehensive unit & integration tests for Liquid-Mania v4 Wave 2 (eval-and-grpo).

Self-contained v4 synthetic 48 kHz audio + EvalChart fixture builders (zero imports
from legacy scripts/eval_playability.py or tests/test_eval_corruption_sanity.py).
"""

from __future__ import annotations

import ast
from dataclasses import replace
import math
from pathlib import Path
import tracemalloc

import numpy as np
import pytest
import torch

from liquid_mania.v4.timing.interface import BeatGrid, RedLine

SR = 48000


# ---------------------------------------------------------------------------
# Self-contained synthetic 48 kHz audio & chart fixture helpers
# ---------------------------------------------------------------------------


def synth_click_train(
    click_times_ms: list[float] | np.ndarray,
    duration_sec: float,
    *,
    sr: int = SR,
    amp: float = 0.8,
) -> np.ndarray:
    """Synthesize sharp broadband clicks (5 ms exp-decay burst) at exact timestamps."""
    n = int(round(duration_sec * sr))
    wav = np.zeros(n, dtype=np.float32)
    burst_len = int(round(0.006 * sr))
    t_b = np.arange(burst_len, dtype=np.float64) / float(sr)
    rng = np.random.default_rng(12345)
    noise = rng.standard_normal(burst_len)
    # Mix a kick-like punch + crisp transient so all 4 FLUX_BANDS fire cleanly.
    kernel = (
        0.55 * np.sin(2.0 * np.pi * 110.0 * t_b)
        + 0.25 * np.sin(2.0 * np.pi * 1200.0 * t_b)
        + 0.20 * noise
    ) * np.exp(-t_b / 0.0018)
    kernel = (kernel / max(float(np.max(np.abs(kernel))), 1e-8) * amp).astype(np.float32)
    for t_ms in click_times_ms:
        idx = int(round(float(t_ms) * sr / 1000.0))
        if 0 <= idx < n:
            end = min(n, idx + burst_len)
            wav[idx:end] += kernel[: end - idx]
    return np.clip(wav, -0.99, 0.99).astype(np.float32)


def synth_bar_pattern(
    bar_len_sec: float,
    *,
    sr: int = SR,
    base_freq: float = 220.0,
    chord_freqs: tuple[float, ...] = (261.63, 329.63, 392.00),
    kick_beats: tuple[float, ...] = (0.0, 2.0),
    snare_beats: tuple[float, ...] = (1.0, 3.0),
    noise_seed: int = 7,
    noise_gain: float = 0.05,
    amp: float = 0.35,
) -> np.ndarray:
    """Synthesize one deterministic musical 4-beat bar with tonal harmony + drums."""
    n = int(round(bar_len_sec * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    sig = np.zeros(n, dtype=np.float64)
    for idx_f, f in enumerate(chord_freqs):
        sig += (0.25 / (1.0 + 0.3 * idx_f)) * np.sin(2.0 * np.pi * f * t + 0.4 * idx_f)
    sig += 0.20 * np.sin(2.0 * np.pi * base_freq * t)

    beat_sec = bar_len_sec / 4.0
    rng = np.random.default_rng(noise_seed)
    # Kick bursts
    k_len = int(round(0.060 * sr))
    tk = np.arange(k_len, dtype=np.float64) / float(sr)
    kick = 0.7 * np.sin(2.0 * np.pi * (120.0 * np.exp(-tk / 0.025) + 45.0) * tk) * np.exp(-tk / 0.022)
    for b in kick_beats:
        i0 = int(round(b * beat_sec * sr))
        i1 = min(n, i0 + k_len)
        if i0 < n:
            sig[i0:i1] += kick[: i1 - i0]

    # Snare bursts
    s_len = int(round(0.050 * sr))
    ts = np.arange(s_len, dtype=np.float64) / float(sr)
    snare = (0.4 * np.sin(2.0 * np.pi * 240.0 * ts) + 0.5 * rng.standard_normal(s_len)) * np.exp(-ts / 0.015)
    for b in snare_beats:
        i0 = int(round(b * beat_sec * sr))
        i1 = min(n, i0 + s_len)
        if i0 < n:
            sig[i0:i1] += snare[: i1 - i0]

    if noise_gain > 0.0:
        sig += noise_gain * rng.standard_normal(n)

    peak = max(float(np.max(np.abs(sig))), 1e-8)
    return (sig / peak * amp).astype(np.float32)


def synth_verse_drop_track(
    bpm: float = 150.0,
    n_verse_bars: int = 8,
    n_drop_bars: int = 8,
    n_reprise_bars: int = 8,
    *,
    sr: int = SR,
) -> tuple[np.ndarray, BeatGrid, int, int]:
    """Synthesize Verse(A) -> Drop(B) -> Verse/Chorus reprise(A) at exact BPM."""
    bar_sec = 4.0 * 60.0 / bpm
    verse_bar = synth_bar_pattern(
        bar_sec,
        sr=sr,
        base_freq=130.81,
        chord_freqs=(261.63, 329.63, 392.00),  # C major low/mid
        kick_beats=(0.0, 2.0),
        snare_beats=(1.0, 3.0),
        noise_seed=11,
        noise_gain=0.02,
        amp=0.35,
    )
    # Contrasting timbre + pitch + rhythm for Drop
    drop_bar = synth_bar_pattern(
        bar_sec,
        sr=sr,
        base_freq=185.00,
        chord_freqs=(739.99, 932.33, 1108.73, 1479.98),  # F# major bright high register
        kick_beats=(0.0, 0.5, 1.5, 2.0, 2.5, 3.5),
        snare_beats=(1.0, 2.75, 3.0),
        noise_seed=99,
        noise_gain=0.22,
        amp=0.75,
    )
    bars = [verse_bar] * n_verse_bars + [drop_bar] * n_drop_bars + [verse_bar] * n_reprise_bars
    wav = np.concatenate(bars).astype(np.float32)
    grid = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=bpm, meter=4)])
    return wav, grid, n_verse_bars, n_verse_bars + n_drop_bars


# ---------------------------------------------------------------------------
# Group 1: Shared Wave-2 Audio-SSM & Chunked Spectral Features (audio_ssm.py)
# ---------------------------------------------------------------------------


class TestAudioSSM:
    def test_semitone_filterbank_shape_low_notes_and_equal_gain(self) -> None:
        from liquid_mania.v4.audio_ssm import build_semitone_filterbank

        fb = build_semitone_filterbank(sample_rate=48000, n_fft=8192, n_chroma_bands=24)
        assert fb.shape == (4097, 24)
        assert fb.dtype == np.float32
        assert np.all(np.isfinite(fb))
        assert np.all(fb >= 0.0)
        # C2 (band 0) and F2 (band 5) must be strictly non-zero
        assert float(fb[:, 0].sum()) > 0.5
        assert float(fb[:, 5].sum()) > 0.5
        # Strictly equal unit-sum gain across all 24 bands (low 2-octave vs high 3-octave)
        col_sums = fb.sum(axis=0)
        assert np.allclose(col_sums, 1.0, atol=1e-4)

    def test_loudness_invariance_preserves_raw_rms_db(self) -> None:
        from liquid_mania.v4.audio_ssm import extract_shared_100hz_features

        bar = synth_bar_pattern(1.6, sr=SR, amp=1.0)
        wav = np.tile(bar, 4)
        # Scale to exact -30 dBFS and -10 dBFS RMS
        rms = float(np.sqrt(np.mean(wav.astype(np.float64) ** 2)))
        wav_m30 = (wav * (10.0 ** (-30.0 / 20.0) / rms)).astype(np.float32)
        wav_m10 = (wav * (10.0 ** (-10.0 / 20.0) / rms)).astype(np.float32)

        f_m30 = extract_shared_100hz_features(wav_m30, sample_rate=SR)
        f_m10 = extract_shared_100hz_features(wav_m10, sample_rate=SR)

        assert f_m30.band_flux_4.shape == (len(f_m30.times_ms), 4)
        assert np.allclose(f_m30.band_flux_4, f_m10.band_flux_4, atol=1e-4)
        assert np.allclose(f_m30.chroma_24, f_m10.chroma_24, atol=1e-4)
        assert np.allclose(f_m30.mel_64, f_m10.mel_64, atol=1e-4)
        assert np.allclose(f_m30.melody_pitch_hz, f_m10.melody_pitch_hz, atol=1e-3)
        # Raw frame_rms_db must reflect the true 20 dB loudness difference
        diff_db = float(np.median(f_m10.frame_rms_db - f_m30.frame_rms_db))
        assert abs(diff_db - 20.0) < 0.25

    def test_repeating_vs_unrelated_bars_and_verse_drop_novelty(self) -> None:
        from liquid_mania.v4.audio_ssm import compute_audio_ssm, extract_shared_100hz_features

        wav, grid, b_drop, b_reprise = synth_verse_drop_track(
            bpm=150.0, n_verse_bars=8, n_drop_bars=8, n_reprise_bars=8
        )
        spectral = extract_shared_100hz_features(wav, sample_rate=SR)
        res = compute_audio_ssm(wav, grid, sample_rate=SR, spectral=spectral)

        n_bars = grid.num_bars(spectral.duration_ms)
        assert res.matched_prior_bar.shape == (n_bars,)
        assert res.adjacent_bar_sim.shape == (n_bars,)
        assert res.novelty.shape == (n_bars,)
        assert res.adjacent_bar_sim[0] == 0.0

        # Identical repeating interior bars -> adjacent_bar_sim === 1.0
        for b in (2, 3, 4, 5, b_drop + 2, b_drop + 3):
            assert res.adjacent_bar_sim[b] > 0.995, f"bar {b}: {res.adjacent_bar_sim[b]}"

        # Unrelated broadband transition at Verse -> Drop must drop < 0.35
        assert res.adjacent_bar_sim[b_drop] < 0.35, f"sim at drop: {res.adjacent_bar_sim[b_drop]}"

        # Even 8x8 checkerboard novelty peaks uniquely on b_drop (not b_drop - 1) and >= 1.5
        verse_drop_nov = res.novelty[: b_reprise - 2]
        assert int(np.argmax(verse_drop_nov)) == b_drop
        assert res.novelty[b_drop] > res.novelty[b_drop - 1]
        assert res.novelty[b_drop] >= 1.5

        # Reprise bars match earlier Verse bars cleanly
        reprise_matches = res.matched_prior_bar[b_reprise + 1 : b_reprise + 6]
        assert np.all(reprise_matches >= 0)
        assert np.all(reprise_matches < b_drop)

        # Cached waveform=None path yields bit-identical result
        res_cached = compute_audio_ssm(None, grid, sample_rate=SR, spectral=spectral)
        assert np.array_equal(res.matched_prior_bar, res_cached.matched_prior_bar)
        assert np.allclose(res.adjacent_bar_sim, res_cached.adjacent_bar_sim, atol=1e-6)
        assert np.allclose(res.novelty, res_cached.novelty, atol=1e-6)

        with pytest.raises(ValueError):
            compute_audio_ssm(None, grid, sample_rate=SR, spectral=None)

    def test_band_flux_exact_length_alignment_and_edge_cases(self) -> None:
        from liquid_mania.v4.audio_ssm import compute_audio_ssm, extract_shared_100hz_features

        # 1) Exact (T, 4) length and 0.0 ms alignment
        wav = synth_click_train([500.0, 1000.0, 1500.0], duration_sec=2.5, sr=SR)
        spec = extract_shared_100hz_features(wav, sample_rate=SR)
        hop = int(round(0.010 * SR))
        expected_t = 1 + len(wav) // hop
        assert spec.times_ms.shape == (expected_t,)
        assert spec.band_flux_4.shape == (expected_t, 4)
        assert spec.mel_64.shape == (expected_t, 64)
        assert spec.chroma_24.shape == (expected_t, 24)
        assert spec.times_ms[0] == 0.0
        assert abs(spec.times_ms[50] - 500.0) < 1e-9

        # 2) Short < 80 ms redline & negative t_0 bars yield zero NaN
        grid_weird = BeatGrid.from_red_lines(
            [
                RedLine(time_ms=-250.0, bpm=150.0, meter=4),
                RedLine(time_ms=800.0, bpm=1800.0, meter=1),  # 33.3 ms bar (< 80 ms)
                RedLine(time_ms=1100.0, bpm=150.0, meter=4),
            ]
        )
        res_weird = compute_audio_ssm(wav, grid_weird, sample_rate=SR, spectral=spec)
        assert np.all(np.isfinite(res_weird.adjacent_bar_sim))
        assert np.all(np.isfinite(res_weird.matched_prior_sim))
        assert np.all(np.isfinite(res_weird.novelty))

        # 3) n_bars == 1 and < 5 bars
        wav_short = synth_bar_pattern(1.6, sr=SR)
        grid_1bar = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=150.0, meter=4)])
        res_1 = compute_audio_ssm(wav_short, grid_1bar, sample_rate=SR)
        assert res_1.matched_prior_bar.shape == (1,)
        assert int(res_1.matched_prior_bar[0]) == -1
        assert np.all(np.isfinite(res_1.novelty))

        # 4) Silent audio -> finite zeros & -1
        silent = np.zeros(SR * 4, dtype=np.float32)
        res_sil = compute_audio_ssm(silent, grid_1bar, sample_rate=SR)
        assert np.all(res_sil.matched_prior_bar == -1)
        assert np.all(res_sil.adjacent_bar_sim == 0.0)
        assert np.all(res_sil.novelty == 0.0)

    def test_melody_pitch_hz_monotonic_c4_to_c6_no_octave_wrap(self) -> None:
        from liquid_mania.v4.audio_ssm import extract_shared_100hz_features

        # Sweep pure sines from C4 (MIDI 60) through C6 (MIDI 84) in 0.4 s steps
        midi_notes = list(range(60, 85, 2))
        step_sec = 0.40
        step_n = int(round(step_sec * SR))
        segs = []
        for m in midi_notes:
            f = 440.0 * (2.0 ** ((m - 69) / 12.0))
            t = np.arange(step_n, dtype=np.float64) / float(SR)
            segs.append((0.4 * np.sin(2.0 * np.pi * f * t)).astype(np.float32))
        wav = np.concatenate(segs)
        spec = extract_shared_100hz_features(wav, sample_rate=SR)

        medians = []
        for idx, m in enumerate(midi_notes):
            t0 = (idx * step_sec + 0.12) * 1000.0
            t1 = ((idx + 1) * step_sec - 0.12) * 1000.0
            mask = (spec.times_ms >= t0) & (spec.times_ms <= t1)
            medians.append(float(np.median(spec.melody_pitch_hz[mask])))

        # Strictly monotonically increasing with zero B->C octave-wrap drop
        for a, b in zip(medians[:-1], medians[1:]):
            assert b > a * 1.05, f"Non-monotonic pitch sequence: {medians}"
        assert abs(medians[0] - 261.63) < 12.0
        assert abs(medians[-1] - 1046.50) < 25.0

    def test_extract_shared_100hz_features_bounded_ram(self) -> None:
        from liquid_mania.v4.audio_ssm import extract_shared_100hz_features

        # 30 s waveform (3 chunks) must stay well under 80 MB peak traced allocation
        rng = np.random.default_rng(0)
        wav = (0.2 * rng.standard_normal(30 * SR)).astype(np.float32)
        tracemalloc.start()
        try:
            spec = extract_shared_100hz_features(wav, sample_rate=SR)
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert spec.mel_64.shape[0] == 1 + wav.size // 480
        assert peak_bytes < 80 * 1024 * 1024, f"Peak RAM {peak_bytes / 1e6:.2f} MB >= 80 MB"


# ---------------------------------------------------------------------------
# Group 2a: Pure-DSP AudioSalience & FeatureCache
# ---------------------------------------------------------------------------


class TestAudioSalienceAndCache:
    def test_brickwall_active_mask_dead_band_floor_and_click_alignment(self) -> None:
        from liquid_mania.v4.audio_ssm import extract_shared_100hz_features
        from liquid_mania.v4.eval.audio_salience import compute_audio_salience

        # 1) Brickwalled loud track (85% at -8 dBFS, 15% breakdown at -35 dBFS)
        rng = np.random.default_rng(42)
        n_total = 20 * SR
        n_loud = int(0.85 * n_total)
        n_quiet = n_total - n_loud
        loud_raw = rng.standard_normal(n_loud)
        loud = (loud_raw / float(np.sqrt(np.mean(loud_raw**2))) * (10.0 ** (-8.0 / 20.0))).astype(np.float32)
        quiet_raw = rng.standard_normal(n_quiet)
        quiet = (quiet_raw / float(np.sqrt(np.mean(quiet_raw**2))) * (10.0 ** (-35.0 / 20.0))).astype(np.float32)
        wav_bw = np.concatenate([loud, quiet])
        sal_bw = compute_audio_salience(wav_bw, sample_rate=SR)
        # Interior of loud body active, interior of -35 dBFS breakdown inactive
        assert float(np.mean(sal_bw.active_mask[100:1600])) > 0.95
        assert float(np.mean(sal_bw.active_mask[1780:1950])) < 0.05

        # 2) Dead-band P95 floor prevents silent-band noise amplification (pure 80 Hz sub-bass only)
        t = np.arange(8 * SR, dtype=np.float64) / float(SR)
        # Periodic 80 Hz pulses every 0.5 s + tiny -90 dBFS broadband dither
        env = np.zeros_like(t)
        for k in range(1, 15):
            dt = t - k * 0.5
            env += np.where(dt >= 0.0, np.exp(-dt / 0.04), 0.0)
        wav_sub = (0.5 * env * np.sin(2.0 * np.pi * 80.0 * t) + 3e-5 * rng.standard_normal(t.size)).astype(np.float32)
        sal_sub = compute_audio_salience(wav_sub, sample_rate=SR)
        # High-frequency dead bands (2 & 3) must NOT blow up above low band
        assert float(np.percentile(sal_sub.band_flux[:, 3], 99)) < 0.25
        assert float(np.percentile(sal_sub.band_flux[:, 0], 99)) > 0.80

        # 3) Click-train peak_times_ms mean alignment error < 2.0 ms
        gt_clicks = [500.0 + 400.0 * i for i in range(15)]
        wav_clicks = synth_click_train(gt_clicks, duration_sec=7.0, sr=SR)
        spec_clicks = extract_shared_100hz_features(wav_clicks, sample_rate=SR)
        sal_clicks = compute_audio_salience(None, sample_rate=SR, spectral=spec_clicks)
        assert sal_clicks.peak_times_ms.size >= len(gt_clicks)
        errs = [float(np.min(np.abs(sal_clicks.peak_times_ms - g))) for g in gt_clicks]
        mean_err = float(np.mean(errs))
        assert mean_err < 2.0, f"Click mean alignment error {mean_err:.3f} ms >= 2.0 ms (errs={errs})"

        # Missing both waveform & spectral raises ValueError
        with pytest.raises(ValueError):
            compute_audio_salience(None, sample_rate=SR, spectral=None)

    def test_audio_salience_module_stays_pure_dsp(self) -> None:
        sal_path = Path("src/liquid_mania/v4/eval/audio_salience.py")
        tree = ast.parse(sal_path.read_text(encoding="utf-8"))
        forbidden = {"pyarrow", "argparse", "pathlib", "os", "torch"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden

    def test_feature_cache_atomic_wb_handle_float32_and_version_invalidation(self, tmp_path: Path) -> None:
        from liquid_mania.v4.audio_ssm import compute_audio_ssm, extract_shared_100hz_features
        from liquid_mania.v4.eval._corpus_io import FeatureCache
        from liquid_mania.v4.eval.audio_salience import compute_audio_salience

        wav, grid, _, _ = synth_verse_drop_track(bpm=150.0, n_verse_bars=4, n_drop_bars=4, n_reprise_bars=4)
        spec = extract_shared_100hz_features(wav, sample_rate=SR)
        sal = compute_audio_salience(None, sample_rate=SR, spectral=spec)
        ssm = compute_audio_ssm(None, grid, sample_rate=SR, spectral=spec)

        cache = FeatureCache(tmp_path / "cache_root")
        sha = "a" * 64
        grid_hash = grid.base_beat_grid_hash()

        assert cache.load_salience(sha) is None
        assert cache.load_ssm(sha, grid_hash) is None

        cache.save_salience(sha, sal)
        cache.save_ssm(sha, grid_hash, ssm)

        # Verify no stray .tmp files and exact float32 band_flux stored on disk
        sal_file = tmp_path / "cache_root" / "salience" / f"{sha}.npz"
        ssm_file = tmp_path / "cache_root" / "ssm" / f"{sha}_{grid_hash}.npz"
        assert sal_file.is_file()
        assert ssm_file.is_file()
        assert not list((tmp_path / "cache_root").rglob("*.tmp*"))

        with np.load(sal_file, allow_pickle=False) as raw:
            assert raw["band_flux"].dtype == np.float32
            assert str(raw["cache_version"].item()) == "v4.0"

        sal_rt = cache.load_salience(sha)
        ssm_rt = cache.load_ssm(sha, grid_hash)
        assert sal_rt is not None and ssm_rt is not None
        assert sal_rt.band_flux.dtype == np.float32
        assert np.array_equal(sal_rt.band_flux, sal.band_flux)
        assert np.allclose(sal_rt.salience, sal.salience, atol=1e-6)
        assert np.array_equal(sal_rt.active_mask, sal.active_mask)
        assert np.array_equal(sal_rt.peak_times_ms, sal.peak_times_ms)
        assert np.array_equal(sal_rt.skeleton_times_ms, sal.skeleton_times_ms)
        assert np.array_equal(ssm_rt.matched_prior_bar, ssm.matched_prior_bar)
        assert np.allclose(ssm_rt.adjacent_bar_sim, ssm.adjacent_bar_sim, atol=2e-3)

        # Mismatched cache_version must be treated as cache miss
        with open(sal_file, "wb") as fh:
            np.savez_compressed(fh, cache_version=np.asarray("v3.9"), band_flux=sal.band_flux)
        assert cache.load_salience(sha) is None


# ---------------------------------------------------------------------------
# EvalChart synthetic helper for Groups 2b, 2c, 3+
# ---------------------------------------------------------------------------


def make_eval_chart(
    notes: list[tuple[float, float, int, bool, int, int]],
    beat_grid: BeatGrid,
    *,
    rc_ln_mode: str = "deco_ln_only",
    is_generated_v4_rc: bool = False,
    dan_tier: str | None = None,
    target_sunny_sr: float | None = None,
    style_tags: tuple[str, ...] = (),
    has_nontrivial_hitsounds: bool = False,
):
    from liquid_mania.v4.eval.schema import EvalChart

    ordered = sorted(notes, key=lambda x: (x[0], x[2], x[1]))
    if not ordered:
        return EvalChart(
            start_ms=np.zeros(0, dtype=np.float64),
            end_ms=np.zeros(0, dtype=np.float64),
            lane=np.zeros(0, dtype=np.uint8),
            is_ln=np.zeros(0, dtype=bool),
            hitsound=np.zeros(0, dtype=np.uint8),
            volume=np.zeros(0, dtype=np.uint8),
            beat_grid=beat_grid,
            rc_ln_mode=rc_ln_mode,  # type: ignore[arg-type]
            is_generated_v4_rc=is_generated_v4_rc,
            dan_tier=dan_tier,
            target_sunny_sr=target_sunny_sr,
            style_tags=style_tags,
            has_nontrivial_hitsounds=has_nontrivial_hitsounds,
        )
    return EvalChart(
        start_ms=np.array([x[0] for x in ordered], dtype=np.float64),
        end_ms=np.array([x[1] for x in ordered], dtype=np.float64),
        lane=np.array([x[2] for x in ordered], dtype=np.uint8),
        is_ln=np.array([x[3] for x in ordered], dtype=bool),
        hitsound=np.array([x[4] for x in ordered], dtype=np.uint8),
        volume=np.array([x[5] for x in ordered], dtype=np.uint8),
        beat_grid=beat_grid,
        rc_ln_mode=rc_ln_mode,  # type: ignore[arg-type]
        is_generated_v4_rc=is_generated_v4_rc,
        dan_tier=dan_tier,
        target_sunny_sr=target_sunny_sr,
        style_tags=style_tags,
        has_nontrivial_hitsounds=has_nontrivial_hitsounds,
    )


# ---------------------------------------------------------------------------
# Group 2b: Layer-A Offline Diagnostics (diagnostics.py)
# ---------------------------------------------------------------------------


class TestLayerADiagnostics:
    def test_cold_vs_cached_pr_corr_parity_and_silence_floor_exclusion(self) -> None:
        from liquid_mania.v4.audio_ssm import compute_audio_ssm, extract_shared_100hz_features
        from liquid_mania.v4.eval.audio_salience import compute_audio_salience
        from liquid_mania.v4.eval.diagnostics import compute_offline_diagnostics

        # Build ascending C4..C6 melody bursts (300 ms apart) interleaved with pure silence gaps
        bpm = 150.0  # beat = 400 ms
        grid = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=bpm, meter=4)])
        n_steps = 20
        dur_sec = 10.0
        wav = np.zeros(int(dur_sec * SR), dtype=np.float32)
        notes = []
        midi_seq = [60, 65, 72, 79, 72, 65, 60, 65, 72, 79] * 2
        lane_seq = [0, 1, 2, 3, 2, 1, 0, 1, 2, 3] * 2
        for i in range(n_steps):
            t_ms = 400.0 + i * 400.0
            f = 440.0 * (2.0 ** ((midi_seq[i] - 69) / 12.0))
            i0 = int(round(t_ms * SR / 1000.0))
            seg_n = int(round(0.38 * SR))
            t = np.arange(seg_n, dtype=np.float64) / float(SR)
            wav[i0 : i0 + seg_n] += (0.5 * np.sin(2.0 * np.pi * f * t) * np.exp(-t / 0.25)).astype(np.float32)
            notes.append((t_ms, t_ms, lane_seq[i], False, 0, 80))

        # Add an extra note in a dead-silent tail (9500 ms -> 65.0 Hz floor, must be ignored by pr_corr!)
        notes.append((9500.0, 9500.0, 0, False, 0, 80))
        chart = make_eval_chart(notes, grid)

        spec = extract_shared_100hz_features(wav, sample_rate=SR)
        sal = compute_audio_salience(None, sample_rate=SR, spectral=spec)
        ssm = compute_audio_ssm(None, grid, sample_rate=SR, spectral=spec)

        d_cold = compute_offline_diagnostics(chart, wav, sample_rate=SR)
        d_cached = compute_offline_diagnostics(chart, None, sample_rate=SR, audio_ssm=ssm, salience=sal)

        assert d_cold.pr_corr == d_cached.pr_corr  # bit-exact parity!
        assert d_cold.pr_corr > 0.50
        assert d_cold.osu_mania_sr is None

    def test_interior_vs_boundary_gaps_layer_consistency_and_loop_jitter(self) -> None:
        from liquid_mania.v4.audio_ssm import compute_audio_ssm, extract_shared_100hz_features
        from liquid_mania.v4.eval.audio_salience import compute_audio_salience
        from liquid_mania.v4.eval.diagnostics import compute_offline_diagnostics

        bpm = 150.0  # beat = 400 ms, bar = 1600 ms
        grid = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=bpm, meter=4)])
        # Build 12 distinct bars (low adjacent_bar_sim < 0.80) so identical pattern triggers mechanical_loop_bars
        rng = np.random.default_rng(77)
        bars = []
        for b in range(12):
            f_base = 110.0 + 35.0 * (b % 6)
            chord = tuple(280.0 + 180.0 * ((b * 3 + k) % 7) for k in range(3))
            bars.append(
                synth_bar_pattern(
                    1.6,
                    sr=SR,
                    base_freq=f_base,
                    chord_freqs=chord,
                    kick_beats=(0.0, 2.0) if (b % 2 == 0) else (0.5, 2.5),
                    snare_beats=(1.0, 3.0) if (b % 3 == 0) else (1.5, 3.5),
                    noise_seed=100 + b * 17,
                    noise_gain=0.12 if (b % 2 == 0) else 0.03,
                    amp=0.55,
                )
            )
        wav = np.concatenate(bars).astype(np.float32)
        spec = extract_shared_100hz_features(wav, sample_rate=SR)
        sal = compute_audio_salience(None, sample_rate=SR, spectral=spec)
        ssm = compute_audio_ssm(None, grid, sample_rate=SR, spectral=spec)
        # Force clearly non-identical adjacent_bar_sim for bars 4..10 to test mechanical loop precisely
        ssm_nonident = type(ssm)(
            matched_prior_bar=ssm.matched_prior_bar,
            matched_prior_sim=ssm.matched_prior_sim,
            adjacent_bar_sim=np.full_like(ssm.adjacent_bar_sim, 0.30),
            novelty=ssm.novelty,
        )

        # Leave bars 0..3 (16 beats = 6400 ms) unmapped as a loud intro!
        # Map bars 4..9 with exact 1-bar repeating pattern + +/-2 ms jitter
        notes = []
        for b in range(4, 10):
            bar_t0 = b * 1600.0
            for k, lane in enumerate((0, 1, 2, 3, 2, 1, 0, 3)):
                jitter = float(rng.uniform(-2.0, 2.0))
                t = bar_t0 + k * 200.0 + jitter
                notes.append((t, t, lane, False, 0, 80))
        chart = make_eval_chart(notes, grid)
        diag = compute_offline_diagnostics(chart, None, sample_rate=SR, audio_ssm=ssm_nonident, salience=sal)

        # Interior max_active_gap_beats is tiny (<= 1.0 beat), while boundary_uncovered_beats captures the 16-beat intro!
        assert diag.max_active_gap_beats <= 1.25
        assert diag.boundary_uncovered_beats >= 12.0
        # +/-2 ms jittered 6-bar loop across non-identical audio -> mechanical_loop_bars >= 4 (actually 6)
        assert diag.mechanical_loop_bars >= 6
        assert 0.0 <= diag.layer_consistency <= 1.0
        assert 0.0 <= diag.section_consistency <= 1.0
        assert 0.0 <= diag.section_contrast <= 1.0

    def test_craft_metrics_anchors_snaps_minijacks_wrist_stub_ln_and_sunny_parity(self) -> None:
        from liquid_mania.protocol.sunny_rebirth import analyze_sunny_rebirth
        from liquid_mania.v4.audio_ssm import compute_audio_ssm, extract_shared_100hz_features
        from liquid_mania.v4.eval.audio_salience import compute_audio_salience
        from liquid_mania.v4.eval.diagnostics import compute_offline_diagnostics

        wav = np.tile(synth_bar_pattern(1.0, sr=SR), 8)
        spec = extract_shared_100hz_features(wav, sample_rate=SR)
        sal = compute_audio_salience(None, sample_rate=SR, spectral=spec)

        # 1) 240 BPM staircase & 180 BPM 2-lane trill -> anchor_excess_ratio == 0.0 & wrist_degen_ratio == 0.0
        grid_240 = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=240.0, meter=4)])
        ssm_240 = compute_audio_ssm(None, grid_240, sample_rate=SR, spectral=spec)
        stair_notes = [(i * 62.5, i * 62.5, i % 4, False, 0, 80) for i in range(64)]
        d_stair = compute_offline_diagnostics(make_eval_chart(stair_notes, grid_240), None, audio_ssm=ssm_240, salience=sal)
        assert d_stair.anchor_excess_ratio == 0.0
        assert d_stair.wrist_degen_ratio == 0.0

        grid_180 = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=180.0, meter=4)])
        ssm_180 = compute_audio_ssm(None, grid_180, sample_rate=SR, spectral=spec)
        trill_notes = [(i * (60000.0 / 180.0 / 4.0), i * (60000.0 / 180.0 / 4.0), i % 2, False, 0, 80) for i in range(40)]
        d_trill = compute_offline_diagnostics(make_eval_chart(trill_notes, grid_180), None, audio_ssm=ssm_180, salience=sal)
        assert d_trill.anchor_excess_ratio == 0.0
        assert d_trill.wrist_degen_ratio == 0.0

        # 2) Single-stream 4-hit jack (> 2 threshold) -> anchor_excess_ratio > 0
        jack_notes = [(i * 100.0, i * 100.0, 0 if 10 <= i <= 13 else (i % 4), False, 0, 80) for i in range(32)]
        d_jack = compute_offline_diagnostics(make_eval_chart(jack_notes, grid_180), None, audio_ssm=ssm_180, salience=sal)
        assert d_jack.anchor_excess_ratio > 0.0

        # 3) Infinite 1/4 vibro on lane 0 at 180 BPM (83.3 ms spacing) -> minijack_spacing_ok < 0.1
        vibro_notes = [(i * 83.333, i * 83.333, 0, False, 0, 80) for i in range(30)]
        d_vibro = compute_offline_diagnostics(make_eval_chart(vibro_notes, grid_180), None, audio_ssm=ssm_180, salience=sal)
        assert d_vibro.minijack_spacing_ok < 0.1

        # 4) Exact 2-key same-hand chord burst ({0,1} x 6 at 90 ms) -> wrist_degen_ratio > 0
        wrist_notes = []
        for i in range(6):
            t = 500.0 + i * 90.0
            wrist_notes.append((t, t, 0, False, 0, 80))
            wrist_notes.append((t, t, 1, False, 0, 80))
        d_wrist = compute_offline_diagnostics(make_eval_chart(wrist_notes, grid_180), None, audio_ssm=ssm_180, salience=sal)
        assert d_wrist.wrist_degen_ratio > 0.5

        # 5) Illegal snap flip: contiguous 0.5-beat windows alternating 1/6 <-> 1/8 vs distant separated bars
        grid_120 = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=120.0, meter=4)])  # beat = 500 ms
        ssm_120 = compute_audio_ssm(None, grid_120, sample_rate=SR, spectral=spec)
        # Contiguous windows w=0 (1/6), w=1 (1/8), w=2 (1/6), w=3 (1/8)
        flip_notes = [
            (grid_120.beat_to_ms(1.0 / 6.0), grid_120.beat_to_ms(1.0 / 6.0), 0, False, 0, 80),
            (grid_120.beat_to_ms(0.5 + 1.0 / 8.0), grid_120.beat_to_ms(0.5 + 1.0 / 8.0), 1, False, 0, 80),
            (grid_120.beat_to_ms(1.0 + 1.0 / 6.0), grid_120.beat_to_ms(1.0 + 1.0 / 6.0), 2, False, 0, 80),
            (grid_120.beat_to_ms(1.5 + 1.0 / 8.0), grid_120.beat_to_ms(1.5 + 1.0 / 8.0), 3, False, 0, 80),
        ]
        d_flip = compute_offline_diagnostics(make_eval_chart(flip_notes, grid_120), None, audio_ssm=ssm_120, salience=sal)
        assert d_flip.illegal_snap_flip_rate == 1.0

        # Distant bars (bar 0 has 1/6, bar 3 has 1/8) must NOT bridge across gap -> 0.0
        distant_notes = [
            (grid_120.beat_to_ms(1.0 / 6.0), grid_120.beat_to_ms(1.0 / 6.0), 0, False, 0, 80),
            (grid_120.beat_to_ms(12.0 + 1.0 / 8.0), grid_120.beat_to_ms(12.0 + 1.0 / 8.0), 1, False, 0, 80),
        ]
        d_dist = compute_offline_diagnostics(make_eval_chart(distant_notes, grid_120), None, audio_ssm=ssm_120, salience=sal)
        assert d_dist.illegal_snap_flip_rate == 0.0

        # 6) 285 ms 1-beat LN at 210 BPM (~0.9975 beat >= 0.95) gives stub_ln_count == 0; 200 ms gives 1
        grid_210 = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=210.0, meter=4)])
        ssm_210 = compute_audio_ssm(None, grid_210, sample_rate=SR, spectral=spec)
        ln_notes = [
            (1000.0, 1285.0, 0, True, 0, 80),
            (1500.0, 1500.0, 1, False, 0, 80),
            (1700.0, 1700.0, 2, False, 0, 80),
        ]
        ln_chart = make_eval_chart(ln_notes, grid_210)
        d_ln = compute_offline_diagnostics(ln_chart, None, audio_ssm=ssm_210, salience=sal)
        assert d_ln.ln_count == 1
        assert d_ln.stub_ln_count == 0
        # Sunny SR parity with analyze_sunny_rebirth(..., od=8.0)
        ref_sr = analyze_sunny_rebirth(ln_chart.to_sunny_notes(), keycount=4, od=8.0, with_interlude=False).star_rating
        assert abs(d_ln.sunny_sr - ref_sr) < 1e-6

        stub_chart = make_eval_chart([(1000.0, 1200.0, 0, True, 0, 80)], grid_210)
        assert compute_offline_diagnostics(stub_chart, None, audio_ssm=ssm_210, salience=sal).stub_ln_count == 1

        # 7) Edge cases: empty, 1-note, negative start_ms -> zero NaN
        for edge_notes in ([], [(500.0, 500.0, 0, False, 0, 80)], [(-50.0, -50.0, 0, False, 0, 80)]):
            de = compute_offline_diagnostics(make_eval_chart(edge_notes, grid_180), None, audio_ssm=ssm_180, salience=sal)
            for val in (
                de.prec_no_air,
                de.recall_skeleton,
                de.max_active_gap_beats,
                de.boundary_uncovered_beats,
                de.accent_corr,
                de.layer_consistency,
                de.section_consistency,
                de.section_contrast,
                de.sunny_sr,
                de.anchor_excess_ratio,
                de.illegal_snap_flip_rate,
                de.pr_corr,
                de.minijack_spacing_ok,
                de.wrist_degen_ratio,
            ):
                assert math.isfinite(val)


# ---------------------------------------------------------------------------
# Group 2c: Wave-2 Audio Sidecar Builder (build_audio_sidecar.py)
# ---------------------------------------------------------------------------


class TestBuildAudioSidecar:
    def test_build_audio_sidecar_synthetic_end_to_end(self, tmp_path: Path) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq
        import wave as std_wave

        from liquid_mania.v4.dataset.schema import (
            charts_pa_schema,
            events_pa_schema,
            sidecar_pa_schema,
            songs_pa_schema,
            timing_points_pa_schema,
        )
        from liquid_mania.v4.eval.build_audio_sidecar import build_audio_sidecar

        cdir = tmp_path / "canonical"
        cdir.mkdir(parents=True)
        cache_dir = tmp_path / "cache"
        blobs_dir = cdir / "extra_blobs"
        blobs_dir.mkdir(parents=True)

        # Write a real 48 kHz WAV blob (audio_loader decodes via ffmpeg)
        wav_data, grid, _, _ = synth_verse_drop_track(bpm=150.0, n_verse_bars=2, n_drop_bars=2, n_reprise_bars=2)
        sha = "b" * 64
        wav_path = blobs_dir / f"{sha}.wav"
        pcm16 = np.clip(np.round(wav_data * 32767.0), -32767, 32767).astype(np.int16)
        with std_wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SR)
            wf.writeframes(pcm16.tobytes())

        pq.write_table(
            pa.table(
                {
                    "audio_sha256": [sha],
                    "source_root": ["extra_blobs"],
                    "local_blob_relpath": [f"extra_blobs/{sha}.wav"],
                    "duration_sec": [float(wav_data.size) / float(SR)],
                },
                schema=songs_pa_schema(),
            ),
            cdir / "songs.parquet",
        )
        cid_rc = "chart_rc_01"
        cid_hyb = "chart_hyb_01"
        pq.write_table(
            pa.table(
                {
                    "chart_id": [cid_rc, cid_hyb],
                    "audio_sha256": [sha, sha],
                    "cluster_id": ["cl_1", "cl_1"],
                    "pattern_fp": ["fp1", "fp2"],
                    "split": ["train", "train"],
                    "source_tier": ["dan_single", "dan_single"],
                    "keycount": [4, 4],
                    "duration_sec": [9.6, 9.6],
                    "note_count": [120, 120],
                    "grouped_rows_1ms": [100, 100],
                    "ln_ratio": [0.0, 0.5],
                    "overall_difficulty": [8.0, 8.0],
                    "hp_drain_rate": [8.0, 8.0],
                    "preview_time_ms": [0, 0],
                    "audio_filename": ["test.wav", "test.wav"],
                    "general_sample_set": ["Normal", "Normal"],
                    "has_nontrivial_hitsounds": [False, False],
                    "title": ["T", "T"],
                    "title_unicode": ["T", "T"],
                    "artist": ["A", "A"],
                    "artist_unicode": ["A", "A"],
                    "creator": ["C", "C"],
                    "version": ["RC", "HYB"],
                    "beatmap_id": [1, 2],
                    "beatmapset_id": [1, 1],
                    "source_origin": ["lazer", "lazer"],
                },
                schema=charts_pa_schema(),
            ),
            cdir / "charts.parquet",
        )
        pq.write_table(
            pa.table(
                {
                    "chart_id": [cid_rc, cid_hyb],
                    "sunny_sr": [5.5, 5.5],
                    "sunny_sr_rates": [[5.0, 5.2, 5.5, 5.8, 6.1, 6.4]] * 2,
                    "dan_tier": ["7th", "7th"],
                    "is_vibro_spam": [False, False],
                    "ln_median_beats": [0.0, 1.5],
                    "ln_stub_frac_095": [0.0, 0.0],
                    "chart_mode_v4": ["PURE_RC", "HYBRID"],
                    "tags": [["tech"], ["tech"]],
                },
                schema=sidecar_pa_schema(),
            ),
            cdir / "sidecar_v4.parquet",
        )
        pq.write_table(
            pa.table(
                {
                    "chart_id": [cid_rc, cid_hyb],
                    "tp_order": [0, 0],
                    "time_ms": [0.0, 0.0],
                    "beat_length_ms": [400.0, 400.0],
                    "meter": [4, 4],
                    "sample_set": [1, 1],
                    "sample_index": [0, 0],
                    "volume": [80, 80],
                    "uninherited": [True, True],
                    "effects": [0, 0],
                },
                schema=timing_points_pa_schema(),
            ),
            cdir / "timing_points.parquet",
        )
        n_ev = 120
        ev_rows = {
            "chart_id": [cid_rc] * n_ev + [cid_hyb] * n_ev,
            "start_time_ms": [200.0 + i * 75.0 for i in range(n_ev)] * 2,
            "end_time_ms": [200.0 + i * 75.0 for i in range(n_ev)] * 2,
            "lane": [i % 4 for i in range(n_ev)] * 2,
            "is_ln": [False] * (2 * n_ev),
            "hitsound": [0] * (2 * n_ev),
            "normal_set": [1] * (2 * n_ev),
            "addition_set": [1] * (2 * n_ev),
            "sample_index": [0] * (2 * n_ev),
            "volume": [80] * (2 * n_ev),
            "filename": [None] * (2 * n_ev),
        }
        pq.write_table(pa.table(ev_rows, schema=events_pa_schema()), cdir / "events_train.parquet")

        out_path = build_audio_sidecar(
            canonical_dir=cdir,
            audio_mode="local_ref",
            splits=("train",),
            workers=1,
            salience_cache_dir=cache_dir,
            all_modes=False,
        )
        assert out_path == cdir / "audio_sidecar_v4.parquet"
        assert out_path.is_file()
        tbl = pq.read_table(out_path)
        assert tbl.column_names == ["chart_id", "pr_corr", "is_pitch_relevant"]
        assert tbl.schema.field("pr_corr").type == pa.float32()
        assert tbl.schema.field("is_pitch_relevant").type == pa.bool_()
        # Only PURE_RC processed when all_modes=False
        assert tbl["chart_id"].to_pylist() == [cid_rc]
        assert math.isfinite(float(tbl["pr_corr"][0].as_py()))
        # Both salience/ and ssm/ caches must be warmed!
        assert (cache_dir / "salience" / f"{sha}.npz").is_file()
        assert (cache_dir / "ssm" / f"{sha}_{grid.base_beat_grid_hash()}.npz").is_file()

        # Re-run via CLI main() on warm cache with --all-modes to cover CLI + multi-mode path
        from liquid_mania.v4.eval.build_audio_sidecar import main as sidecar_main

        rc = sidecar_main(
            [
                "--canonical-dir",
                str(cdir),
                "--audio-mode",
                "local_ref",
                "--splits",
                "train",
                "--workers",
                "1",
                "--salience-cache-dir",
                str(cache_dir),
                "--all-modes",
            ]
        )
        assert rc == 0
        tbl_all = pq.read_table(out_path)
        assert sorted(tbl_all["chart_id"].to_pylist()) == sorted([cid_rc, cid_hyb])


# ---------------------------------------------------------------------------
# Group 3: Deterministic 48 kHz Keysound-Only & Stereo A/B WAV Renderer
# ---------------------------------------------------------------------------


class TestKeysoundRender:
    def test_keysound_only_stereo_ab_headers_determinism_and_validation(self, tmp_path: Path) -> None:
        import io
        import wave as std_wave

        from liquid_mania.v4.eval.keysound_render import render_keysound_to_file, render_keysound_wav

        grid = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=150.0, meter=4)])
        notes = [
            (-50.0, -50.0, 0, False, 0, 80),  # negative -> dropped
            (200.0, 200.0, 0, False, 0, 80),  # Normal
            (400.0, 400.0, 1, False, 2, 90),  # Normal + Whistle
            (600.0, 600.0, 2, False, 4, 100), # Normal + Finish
            (800.0, 800.0, 3, False, 8, 85),  # Normal + Clap
            (1000.0, 1000.0, 0, False, 14, 100),  # All additive hitsounds layered
        ]
        chart = make_eval_chart(notes, grid)

        # 1) Mono keysound_only: deterministic, valid 48 kHz PCM16 WAV, duration = last_start + 500 ms, peak <= 0.99
        wav_bytes_1 = render_keysound_wav(chart, sample_rate=SR, mix="keysound_only")
        wav_bytes_2 = render_keysound_wav(chart, sample_rate=SR, mix="keysound_only")
        assert wav_bytes_1 == wav_bytes_2

        with std_wave.open(io.BytesIO(wav_bytes_1), "rb") as wf:
            assert wf.getnchannels() == 1
            assert wf.getsampwidth() == 2
            assert wf.getframerate() == SR
            n_frames = wf.getnframes()
            assert abs(n_frames - int(round(1.500 * SR))) <= 2
            pcm = np.frombuffer(wf.readframes(n_frames), dtype=np.int16).astype(np.float32) / 32767.0
            assert float(np.max(np.abs(pcm))) > 0.05
            assert float(np.max(np.abs(pcm))) <= 0.99

        # Additive hitsound layering: Whistle+Finish+Clap produces strictly different/stronger burst than Normal alone
        c_norm = make_eval_chart([(200.0, 200.0, 0, False, 0, 100)], grid)
        c_add = make_eval_chart([(200.0, 200.0, 0, False, 2 | 4 | 8, 100)], grid)
        b_norm = render_keysound_wav(c_norm, sample_rate=SR)
        b_add = render_keysound_wav(c_add, sample_rate=SR)
        assert b_norm != b_add

        # 2) Empty chart -> 1.0 s silence
        empty_bytes = render_keysound_wav(make_eval_chart([], grid), sample_rate=SR)
        with std_wave.open(io.BytesIO(empty_bytes), "rb") as wf:
            assert wf.getnframes() == SR
            pcm_e = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
            assert int(np.max(np.abs(pcm_e))) == 0

        # 3) Stereo A/B zero-padded without truncating longer original AND +24 dB silence gain cap
        orig_long = np.zeros(int(2.5 * SR), dtype=np.float32)
        t = np.arange(orig_long.size, dtype=np.float64) / float(SR)
        orig_long[:] = (0.0005 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)  # quiet -> tests +24 dB cap
        stereo_bytes = render_keysound_wav(chart, original_waveform=orig_long, sample_rate=SR, mix="stereo_ab")
        with std_wave.open(io.BytesIO(stereo_bytes), "rb") as wf:
            assert wf.getnchannels() == 2
            assert wf.getsampwidth() == 2
            assert wf.getframerate() == SR
            assert wf.getnframes() == orig_long.size  # zero truncation!
            pcm_st = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).reshape(-1, 2).astype(np.float32) / 32767.0
            assert float(np.max(np.abs(pcm_st))) <= 0.99
            # +24 dB cap (15.85x) on 0.0005 sine -> peak must stay <= 0.01 (not boosted to -14 dBFS!)
            assert float(np.max(np.abs(pcm_st[:, 0]))) < 0.012

        # 4) File export & error validation
        out_wav = render_keysound_to_file(chart, tmp_path / "sub" / "audition.wav", sample_rate=SR)
        assert out_wav.is_file()
        assert out_wav.read_bytes() == wav_bytes_1

        with pytest.raises(ValueError):
            render_keysound_wav(chart, mix="invalid_mode")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            render_keysound_wav(chart, original_waveform=None, mix="stereo_ab")


# ---------------------------------------------------------------------------
# Group 5: 8 Corruption Families & Self-Contained CraftCriticV4 (critic.py)
# ---------------------------------------------------------------------------


def _assert_collision_free_chart(chart) -> None:
    assert chart.start_ms.size > 0
    assert np.all(chart.start_ms >= 0.0)
    assert np.all(chart.end_ms >= chart.start_ms)
    last_end_by_lane: dict[int, float] = {}
    last_start_by_lane: dict[int, float] = {}
    for s, e, ln, is_ln in zip(chart.start_ms, chart.end_ms, chart.lane, chart.is_ln):
        li = int(ln)
        if li in last_start_by_lane:
            assert float(s) - last_start_by_lane[li] > 2.0 - 1e-6
            assert float(s) >= last_end_by_lane[li]
        last_start_by_lane[li] = float(s)
        last_end_by_lane[li] = float(e) if bool(is_ln) else float(s)


class TestCraftCriticAndCorruptions:
    def test_all_8_corruption_families_invariants_and_ssm_alignment(self) -> None:
        from liquid_mania.v4.audio_ssm import compute_audio_ssm, extract_shared_100hz_features
        from liquid_mania.v4.eval.audio_salience import compute_audio_salience
        from liquid_mania.v4.eval.critic import (
            CORRUPTION_FAMILIES,
            build_critic_frame_features,
            corrupt_chart,
        )

        # Build Song A (12 bars @ 150 BPM = 19.2 s) & shorter Song B (5 bars @ 135 BPM = 8.9 s) to test tiling!
        wav_a, grid_a, _, _ = synth_verse_drop_track(bpm=150.0, n_verse_bars=4, n_drop_bars=4, n_reprise_bars=4)
        spec_a = extract_shared_100hz_features(wav_a, sample_rate=SR)
        sal_a = compute_audio_salience(None, sample_rate=SR, spectral=spec_a)
        ssm_a = compute_audio_ssm(None, grid_a, sample_rate=SR, spectral=spec_a)

        wav_b = np.concatenate(
            [synth_bar_pattern(4.0 * 60.0 / 135.0, sr=SR, base_freq=170.0 + 25.0 * i, noise_seed=50 + i) for i in range(5)]
        ).astype(np.float32)
        grid_b = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=135.0, meter=4)])
        spec_b = extract_shared_100hz_features(wav_b, sample_rate=SR)
        sal_b = compute_audio_salience(None, sample_rate=SR, spectral=spec_b)
        ssm_b = compute_audio_ssm(None, grid_b, sample_rate=SR, spectral=spec_b)

        # Populate a rich collision-free 4K chart across Song A (16th notes on bars 0..11)
        notes_a = []
        for b in range(12):
            for k in range(16):
                t = b * 1600.0 + k * 100.0
                lane_k = (b + k) % 4
                if b == 2 and k == 0:
                    notes_a.append((t, t + 350.0, lane_k, True, 0, 80))
                else:
                    # Keep LN on bar 2 lane 2 (3200..3550 ms) collision-free
                    if b == 2 and lane_k == 2 and t <= 3550.0:
                        continue
                    notes_a.append((t, t, lane_k, False, 0, 80))
        chart_a = make_eval_chart(
            notes_a,
            grid_a,
            rc_ln_mode="deco_ln_only",
            target_sunny_sr=6.5,
            style_tags=("tech", "jumpstream"),
        )
        tag_freqs = {"tech": 100, "stream": 80, "jumpstream": 90, "chordjack": 40, "stamina": 60, "minijack": 30, "broken": 20, "polystream": 25, "pitch_relevant": 15}
        wrong_pool = [
            {
                "cluster_id": "cluster_B",
                "salience": sal_b,
                "audio_ssm": ssm_b,
                "beat_grid": grid_b,
            }
        ]

        assert len(CORRUPTION_FAMILIES) == 8
        for fam in CORRUPTION_FAMILIES:
            rng = np.random.default_rng(100 + CORRUPTION_FAMILIES.index(fam))
            out = corrupt_chart(
                fam,
                chart_a,
                sal_a,
                ssm_a,
                rng=rng,
                cluster_id="cluster_A",
                is_pitch_relevant=False,
                pr_corr=0.02,
                source_tier="ranked",
                tag_frequencies=tag_freqs,
                wrong_song_pool=wrong_pool,
            )
            _assert_collision_free_chart(out.chart)
            assert out.salience.times_ms.size == sal_a.times_ms.size

            # Verify bar_broadcast_ssm transitions align strictly with neg chart.beat_grid!
            feat_neg = build_critic_frame_features(
                out.chart,
                out.salience,
                out.audio_ssm,
                ssm_beat_grid=out.ssm_beat_grid,
                ssm_crop_offset_ms=out.ssm_crop_offset_ms,
            )
            assert feat_neg.shape == (sal_a.times_ms.size, 23)
            assert np.all(np.isfinite(feat_neg))
            if fam == "mechanical_loop":
                # BPM-invariant chart structural channel 20 (chart_adj_bar_sim) must light up!
                assert float(np.max(feat_neg[:, 20])) >= 0.99
            ssm_ch = feat_neg[:, 8:10]
            # Check transitions only occur at out.chart.beat_grid bar boundaries
            bar_ids = out.chart.beat_grid.bar_index(out.salience.times_ms)
            diff_ssm = np.any(np.abs(np.diff(ssm_ch, axis=0)) > 1e-6, axis=1)
            diff_bar = np.diff(bar_ids) != 0
            assert np.all(diff_bar[diff_ssm]), f"SSM transition off barline for family={fam}"

            if fam == "wrong_song":
                # Critical #2 regression: frame 0 flux/salience & bar 0..3 SSM boundary invariants must match real songs!
                assert np.all(out.salience.band_flux[0, :] == 0.0)
                assert float(out.salience.salience[0]) == 0.0
                assert float(out.audio_ssm.adjacent_bar_sim[0]) == 0.0
                assert float(out.audio_ssm.novelty[0]) == 0.0
                assert np.all(out.audio_ssm.matched_prior_sim[: min(4, out.audio_ssm.matched_prior_sim.size)] == 0.0)

        # Verify #1 time_shift covers both note-only and joint (chart + beat_grid) shift without t_bar0 +/-1 bar wrap!
        seen_joint = set()
        for seed in range(20):
            o = corrupt_chart("time_shift", chart_a, sal_a, ssm_a, rng=np.random.default_rng(seed))
            seen_joint.add(bool(o.meta.get("joint_shift")))
            if o.meta.get("joint_shift"):
                assert o.ssm_beat_grid == chart_a.beat_grid
                assert abs(o.ssm_crop_offset_ms - (-float(o.meta["delta_ms"]))) < 1e-9
        assert seen_joint == {True, False}

        # Critical #1 regression: shifting t_0=0.0 by +20 ms and t_0=15.0 by -20 ms keeps exact bar index k (no +/-1 wrap!)
        for t0_base, delta_ms in ((0.0, 20.0), (15.0, -20.0)):
            g_base = BeatGrid.from_red_lines([RedLine(time_ms=t0_base, bpm=150.0, meter=4)])
            g_shift = g_base.shift_offset(delta_ms)
            c_shift = make_eval_chart([(500.0, 500.0, 0, False, 0, 80)], g_shift)
            f_base = build_critic_frame_features(make_eval_chart([(500.0, 500.0, 0, False, 0, 80)], g_base), sal_a, ssm_a)
            f_shift = build_critic_frame_features(
                c_shift, sal_a, ssm_a, ssm_beat_grid=g_base, ssm_crop_offset_ms=-delta_ms
            )
            # Mid-bar frame at 800 ms (bar 0) must stay in bar 0, NOT jump to bar 1!
            assert np.allclose(f_shift[80, 8:10], f_base[80, 8:10], atol=1e-6)
            # Mid-bar frame at 2400 ms (bar 1) must stay in bar 1!
            assert np.allclose(f_shift[240, 8:10], f_base[240, 8:10], atol=1e-6)
            # Transitions still align strictly with shifted beat_grid barlines!
            b_ids_shift = g_shift.bar_index(sal_a.times_ms)
            d_ssm = np.any(np.abs(np.diff(f_shift[:, 8:10], axis=0)) > 1e-6, axis=1)
            assert np.all((np.diff(b_ids_shift) != 0)[d_ssm])

        # Critical #3 regression: anchors, wrist_degen & stub_ln all produce genuine structural defects!
        from liquid_mania.v4.eval.diagnostics import compute_offline_diagnostics

        wrist_hits = 0
        anchor_hits = 0
        stub_hits = 0
        for seed in range(40):
            o = corrupt_chart("broken_flow", chart_a, sal_a, ssm_a, rng=np.random.default_rng(seed), is_pitch_relevant=False)
            sm = o.meta.get("sub_mode")
            if sm == "wrist_degen":
                wrist_hits += 1
                diag_w = compute_offline_diagnostics(o.chart, None, audio_ssm=ssm_a, salience=sal_a)
                assert diag_w.wrist_degen_ratio > 0.0
                # All notes stay on original 100 ms grid (zero hardcoded 90 ms off-grid timestamps!)
                assert np.all(np.abs(np.round(o.chart.start_ms / 100.0) * 100.0 - o.chart.start_ms) < 1e-6)
            elif sm == "anchors":
                anchor_hits += 1
                diag_a = compute_offline_diagnostics(o.chart, None, audio_ssm=ssm_a, salience=sal_a)
                assert diag_a.anchor_excess_ratio > 0.0
            elif sm == "stub_ln":
                stub_hits += 1
                diag_s = compute_offline_diagnostics(o.chart, None, audio_ssm=ssm_a, salience=sal_a)
                assert diag_s.stub_ln_count > 0
        assert wrist_hits >= 1 and anchor_hits >= 1 and stub_hits >= 1

        # Required #1 regression: chorus_hole on chart with empty midpoint break never returns neg == pos
        sparse_notes = [(400.0 + k * 200.0, 400.0 + k * 200.0, k % 4, False, 0, 80) for k in range(10)] + [
            (15000.0 + k * 200.0, 15000.0 + k * 200.0, k % 4, False, 0, 80) for k in range(10)
        ]
        c_sparse = make_eval_chart(sparse_notes, grid_a)
        o_hole = corrupt_chart("chorus_hole", c_sparse, sal_a, ssm_a, rng=np.random.default_rng(5))
        assert not np.array_equal(o_hole.chart.start_ms, c_sparse.start_ms)

        # Required #2 regression: NaN r_craft raises ValueError in compute_grpo_reward
        from liquid_mania.v4.eval.grpo_reward import compute_grpo_reward

        with pytest.raises(ValueError):
            compute_grpo_reward(chart_a, _make_diag(), float("nan"), _sample_calibration())

        # Verify #7 condition_mismatch disables dropout slot symmetrically & respects matched cardinality
        seen_slots = set()
        for seed in range(30):
            o = corrupt_chart(
                "condition_mismatch",
                chart_a,
                sal_a,
                ssm_a,
                rng=np.random.default_rng(seed),
                pr_corr=0.02,
                source_tier="ranked",
                tag_frequencies=tag_freqs,
            )
            seen_slots.add(o.disable_dropout_slot)
            if o.disable_dropout_slot == "diff":
                assert abs((o.chart.target_sunny_sr or 0.0) - 6.5) >= 2.0 - 1e-6
            elif o.disable_dropout_slot == "style":
                assert len(o.chart.style_tags) == len(chart_a.style_tags)
                assert set(o.chart.style_tags).isdisjoint(set(chart_a.style_tags))
        assert seen_slots == {"diff", "style"}

        # Zero-support tags (freq == 0.0) must never be sampled into #7 condition_mismatch!
        zero_freq = dict(tag_freqs)
        zero_freq["pitch_relevant"] = 0.0
        zero_freq["broken"] = 0.0
        for seed in range(25):
            o_z = corrupt_chart(
                "condition_mismatch",
                chart_a,
                sal_a,
                ssm_a,
                rng=np.random.default_rng(seed),
                pr_corr=0.02,
                source_tier="ranked",
                tag_frequencies=zero_freq,
            )
            assert "pitch_relevant" not in o_z.chart.style_tags
            assert "broken" not in o_z.chart.style_tags

        # Verify #4 broken_flow PR inversion is NEVER chosen when is_pitch_relevant=False
        for seed in range(25):
            o = corrupt_chart(
                "broken_flow",
                chart_a,
                sal_a,
                ssm_a,
                rng=np.random.default_rng(seed),
                is_pitch_relevant=False,
            )
            assert o.meta.get("sub_mode") != "pr_inversion"

    def test_critic_model_features_hitsound_invariance_bounds_and_checkpoint_roundtrip(self, tmp_path: Path) -> None:
        import torch
        import yaml

        from liquid_mania.v4.audio_ssm import compute_audio_ssm, extract_shared_100hz_features
        from liquid_mania.v4.eval.audio_salience import compute_audio_salience
        from liquid_mania.v4.eval.critic import (
            CraftCriticV4,
            MAX_CRITIC_FRAMES,
            build_critic_frame_features,
        )

        # Config YAML exists and has required keys
        cfg_path = Path("configs/v4/critic_v4.yaml")
        assert cfg_path.is_file()
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        assert cfg["batch_size"] == 16
        assert cfg["salience_cache_dir"] is None
        assert cfg["label_smoothing"] == 0.05
        assert cfg["internal_val_frac"] == 0.05

        wav, grid, _, _ = synth_verse_drop_track(bpm=150.0, n_verse_bars=3, n_drop_bars=3, n_reprise_bars=3)
        spec = extract_shared_100hz_features(wav, sample_rate=SR)
        sal = compute_audio_salience(None, sample_rate=SR, spectral=spec)
        ssm = compute_audio_ssm(None, grid, sample_rate=SR, spectral=spec)

        notes_1 = [(b * 1600.0 + k * 200.0, b * 1600.0 + k * 200.0, k % 4, False, 0, 80) for b in range(9) for k in range(8)]
        # Identical chart with completely different hitsounds & volumes -> MUST yield bit-identical logits!
        notes_2 = [(b * 1600.0 + k * 200.0, b * 1600.0 + k * 200.0, k % 4, False, 14, 15) for b in range(9) for k in range(8)]
        c1 = make_eval_chart(notes_1, grid, target_sunny_sr=6.5, style_tags=("tech",))
        c2 = make_eval_chart(notes_2, grid, target_sunny_sr=6.5, style_tags=("tech",), has_nontrivial_hitsounds=True)

        # Verify pitch_valid & log2_pitch_norm behavior across silence floor
        f1 = build_critic_frame_features(c1, sal, ssm)
        assert f1.shape == (sal.times_ms.size, 23)
        sil_frames = sal.melody_pitch_hz <= 65.5
        if np.any(sil_frames):
            assert np.all(f1[sil_frames, 6] == 0.0)
            assert np.all(f1[sil_frames, 7] == 0.0)

        model = CraftCriticV4(grad_checkpoint=False)
        model.eval()
        n_params = sum(p.numel() for p in model.parameters())
        assert 2_500_000 <= n_params <= 3_300_000, f"Unexpected param count {n_params}"

        s1 = model.score(c1, sal, ssm)
        s2 = model.score(c2, sal, ssm)
        assert 0.0 <= s1 <= 1.0
        assert s1 == s2  # Bit-identical! Zero hitsound/volume leak!

        # Verify T=0 and T>36,100 raise ValueError, while T=36,001 passes
        with pytest.raises(ValueError):
            model.forward(
                torch.zeros((1, 0, 23), dtype=torch.float32),
                torch.zeros((1, 0), dtype=torch.bool),
                torch.zeros(1, dtype=torch.long),
                torch.zeros(1, dtype=torch.long),
                torch.zeros((1, 1), dtype=torch.long),
            )
        with pytest.raises(ValueError):
            model.forward(
                torch.zeros((1, MAX_CRITIC_FRAMES + 1, 23), dtype=torch.float32),
                torch.ones((1, MAX_CRITIC_FRAMES + 1), dtype=torch.bool),
                torch.zeros(1, dtype=torch.long),
                torch.zeros(1, dtype=torch.long),
                torch.zeros((1, 1), dtype=torch.long),
            )
        # Validate T=36,001 passes shape validation (run on lightweight mock / small d_model for fast CPU test)
        tiny = CraftCriticV4(d_model=16, d_ff=32, cond_dim=16, grad_checkpoint=False)
        tiny.eval()
        with torch.no_grad():
            z_36k = tiny.forward(
                torch.zeros((1, 36001, 23), dtype=torch.float32),
                torch.ones((1, 36001), dtype=torch.bool),
                torch.zeros(1, dtype=torch.long),
                torch.zeros(1, dtype=torch.long),
                torch.zeros((1, 1), dtype=torch.long),
            )
        assert z_36k.shape == (1,)
        assert torch.isfinite(z_36k).all()

        # Verify unified sunny_sr FiLM + UNK dropout & checkpoint round-trip (weights_only=True!)
        c_unk = make_eval_chart(notes_1, grid, target_sunny_sr=None, style_tags=())
        s_unk = model.score(c_unk, sal, ssm)
        assert 0.0 <= s_unk <= 1.0

        ckpt_path = tmp_path / "craft_critic_v4.pt"
        model.temperature = 1.37
        model.save_checkpoint(ckpt_path)
        loaded = CraftCriticV4.from_checkpoint(ckpt_path, device="cpu", weights_only=True)
        assert abs(loaded.temperature - 1.37) < 1e-6
        assert loaded.score(c1, sal, ssm) == model.score(c1, sal, ssm)

        # Verify pad-mask invariance: padding extra tail zeros yields identical logit & 30-dim g_align
        from liquid_mania.v4.eval.critic import _compute_global_align_features

        x1 = torch.from_numpy(f1).unsqueeze(0)
        m1 = torch.ones((1, f1.shape[0]), dtype=torch.bool)
        x_pad = torch.cat([x1, torch.full((1, 50, 23), 9.9, dtype=torch.float32)], dim=1)
        m_pad = torch.cat([m1, torch.zeros((1, 50), dtype=torch.bool)], dim=1)
        d_id = torch.tensor([19], dtype=torch.long)
        mo_id = torch.tensor([0], dtype=torch.long)
        st_id = torch.tensor([[1]], dtype=torch.long)
        with torch.no_grad():
            g1 = _compute_global_align_features(x1, m1)
            g_pad = _compute_global_align_features(x_pad, m_pad)
            assert g1.shape == (1, 30)
            assert torch.allclose(g1, g_pad, atol=1e-6)
            # g_stream_stub_ln (dim 29): 0.0 on pure_rice & clean >=1-beat LNs, > 0.35 on stream-embedded micro-LNs!
            assert float(g1[0, 29]) == 0.0
            clean_ln_notes = [
                (b * 1600.0 + k * 200.0, b * 1600.0 + k * 200.0 + (400.0 if k == 0 else 0.0), k % 4, k == 0, 0, 80)
                for b in range(9)
                for k in range(8)
                if not (k in (1, 2) and (k % 4) == 0)
            ]
            f_cln = build_critic_frame_features(make_eval_chart(clean_ln_notes, grid), sal, ssm)
            g_cln = _compute_global_align_features(
                torch.from_numpy(f_cln).unsqueeze(0), torch.ones((1, f_cln.shape[0]), dtype=torch.bool)
            )
            assert float(g_cln[0, 29]) == 0.0
            # Spray 0.25-beat (100 ms) micro-stub LNs inside dense 100 ms stream -> dim 29 lights up!
            stub_stream_notes = [
                (400.0 + k * 100.0, 400.0 + k * 100.0 + (100.0 if k % 5 == 0 else 0.0), k % 4, (k % 5 == 0), 0, 80)
                for k in range(80)
            ]
            f_stub = build_critic_frame_features(make_eval_chart(stub_stream_notes, grid), sal, ssm)
            g_stub = _compute_global_align_features(
                torch.from_numpy(f_stub).unsqueeze(0), torch.ones((1, f_stub.shape[0]), dtype=torch.bool)
            )
            assert float(g_stub[0, 29]) > 0.35

            # Lane-invariant 16-slot section_consistency (dim 23): mirrored lanes on repeated audio sections stay >= 0.95!
            ssm_rep = type(ssm)(
                matched_prior_bar=np.array([-1, -1, -1, -1, 0, 1, 2, 3, 4], dtype=np.int32),
                matched_prior_sim=np.array([0.0, 0.0, 0.0, 0.0, 0.95, 0.95, 0.95, 0.95, 0.95], dtype=np.float32),
                adjacent_bar_sim=ssm.adjacent_bar_sim,
                novelty=ssm.novelty,
            )
            mirrored_notes = [
                (b * 1600.0 + k * 200.0, b * 1600.0 + k * 200.0, (k % 4) if b < 4 else (3 - (k % 4)), False, 0, 80)
                for b in range(9)
                for k in range(8)
            ]
            f_mir = build_critic_frame_features(make_eval_chart(mirrored_notes, grid), sal, ssm_rep)
            g_mir = _compute_global_align_features(
                torch.from_numpy(f_mir).unsqueeze(0), torch.ones((1, f_mir.shape[0]), dtype=torch.bool)
            )
            assert float(g_mir[0, 23]) >= 0.95

            # Span-weighted section_contrast (dim 22): flat note soup stays < 0.20, expressive verse/drop > 0.55!
            assert float(g1[0, 22]) < 0.20  # notes_1 has identical 8 notes on every single bar (zero dynamic range!)
            dyn_notes = []
            for b in range(9):
                step = 100.0 if (3 <= b <= 5) else 800.0  # dense drop bars 3..5, sparse verse bars 0..2 & 6..8
                t_b = b * 1600.0
                k = 0
                while t_b + k * step < (b + 1) * 1600.0 - 1.0:
                    dyn_notes.append((t_b + k * step, t_b + k * step, k % 4, False, 0, 80))
                    k += 1
            f_dyn = build_critic_frame_features(make_eval_chart(dyn_notes, grid), sal, ssm)
            g_dyn = _compute_global_align_features(
                torch.from_numpy(f_dyn).unsqueeze(0), torch.ones((1, f_dyn.shape[0]), dtype=torch.bool)
            )
            assert float(g_dyn[0, 22]) > 0.55
            # g_alt_anchor (dim 28): 0 on clean staircase & 2-lane trill, > 0.5 on chord-embedded alternating anchor!
            assert float(g1[0, 28]) == 0.0
            trill_c = make_eval_chart([(200.0 + k * 100.0, 200.0 + k * 100.0, k % 2, False, 0, 80) for k in range(30)], grid)
            f_trill = build_critic_frame_features(trill_c, sal, ssm)
            g_trill = _compute_global_align_features(
                torch.from_numpy(f_trill).unsqueeze(0), torch.ones((1, f_trill.shape[0]), dtype=torch.bool)
            )
            assert float(g_trill[0, 28]) == 0.0
            alt_notes = []
            for k in range(30):
                t_k = 200.0 + k * 100.0
                if k % 2 == 0:
                    alt_notes.extend([(t_k, t_k, 0, False, 0, 80), (t_k, t_k, 1 + ((k // 2) % 3), False, 0, 80)])
                else:
                    alt_notes.extend([(t_k, t_k, 1 + ((k // 2) % 3), False, 0, 80), (t_k, t_k, 1 + ((k // 2 + 1) % 3), False, 0, 80)])
            f_alt = build_critic_frame_features(make_eval_chart(alt_notes, grid), sal, ssm)
            g_alt = _compute_global_align_features(
                torch.from_numpy(f_alt).unsqueeze(0), torch.ones((1, f_alt.shape[0]), dtype=torch.bool)
            )
            assert float(g_alt[0, 28]) > 0.5
            z_a = model.forward(x1, m1, d_id, mo_id, st_id).item()
            z_b = model.forward(x_pad, m_pad, d_id, mo_id, st_id).item()
        assert abs(z_a - z_b) < 1e-5

        # Verify shared sync-hygiene helper accepts clean charts & rejects partial cuts, off-grid redlines, and >20ms drift
        from liquid_mania.v4.eval._corpus_io import is_chart_sync_healthy

        ok_clean, lag_clean = is_chart_sync_healthy(c1, sal, ref_lag_ms=None)
        assert ok_clean is True and lag_clean is not None
        ok_ref, _ = is_chart_sync_healthy(c1, sal, ref_lag_ms=lag_clean)
        assert ok_ref is True
        ok_drift, _ = is_chart_sync_healthy(c1, sal, ref_lag_ms=lag_clean + 35.0)
        assert ok_drift is False
        # Partial cut (< 50% coverage)
        c_partial = make_eval_chart(notes_1[:10], grid)
        assert is_chart_sync_healthy(c_partial, sal, ref_lag_ms=lag_clean)[0] is False
        # Broken timing redline (> 50% off-grid by +60 ms)
        c_offgrid = make_eval_chart([(t + 60.0, t + 60.0, l, False, 0, 80) for t, _, l, *_ in notes_1], grid)
        assert is_chart_sync_healthy(c_offgrid, sal, ref_lag_ms=lag_clean)[0] is False

    def test_train_craft_critic_synthetic_smoke_and_missing_audio_sidecar_failfast(self, tmp_path: Path) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq
        import wave as std_wave
        import yaml

        from liquid_mania.v4.dataset.schema import (
            charts_pa_schema,
            events_pa_schema,
            sidecar_pa_schema,
            songs_pa_schema,
            timing_points_pa_schema,
        )
        from liquid_mania.v4.eval.build_audio_sidecar import build_audio_sidecar
        from liquid_mania.v4.eval.critic import CraftCriticV4, train_craft_critic

        cdir = tmp_path / "canonical"
        cdir.mkdir(parents=True)
        blobs = cdir / "extra_blobs"
        blobs.mkdir(parents=True)
        cache_dir = tmp_path / "cache"

        # Create 6 synthetic train songs/charts (6 distinct clusters) for internal critic_dev split
        song_rows = []
        chart_rows = []
        sidecar_rows = []
        tp_rows = []
        ev_rows = []
        for idx in range(6):
            sha = f"{idx:064x}"
            bpm = 140.0 + idx * 5.0
            wav_data, _, _, _ = synth_verse_drop_track(bpm=bpm, n_verse_bars=2, n_drop_bars=2, n_reprise_bars=2)
            wav_path = blobs / f"{sha}.wav"
            pcm16 = np.clip(np.round(wav_data * 32767.0), -32767, 32767).astype(np.int16)
            with std_wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(SR)
                wf.writeframes(pcm16.tobytes())
            dur = float(wav_data.size) / float(SR)
            song_rows.append((sha, "extra_blobs", f"extra_blobs/{sha}.wav", dur))

            cid = f"train_chart_{idx:02d}"
            chart_rows.append(
                (
                    cid, sha, f"cl_{idx}", f"fp_{idx}", "train", "dan_single", 4, dur, 110, 90, 0.0,
                    8.0, 8.0, 0, f"s{idx}.wav", "Normal", False, f"T{idx}", f"T{idx}", "A", "A", "C", "V",
                    idx + 1, idx + 1, "lazer",
                )
            )
            sidecar_rows.append(
                (cid, 5.0 + 0.5 * idx, [5.0] * 6, "7th", False, 0.0, 0.0, "PURE_RC", ["tech", "jumpstream"])
            )
            tp_rows.append((cid, 0, 0.0, 60000.0 / bpm, 4, 1, 0, 80, True, 0))
            for k in range(110):
                t_ms = 200.0 + k * 75.0
                ev_rows.append((cid, t_ms, t_ms, k % 4, False, 0, 1, 1, 0, 80, None))

        pq.write_table(
            pa.table(dict(zip(songs_pa_schema().names, zip(*song_rows))), schema=songs_pa_schema()),
            cdir / "songs.parquet",
        )
        pq.write_table(
            pa.table(dict(zip(charts_pa_schema().names, zip(*chart_rows))), schema=charts_pa_schema()),
            cdir / "charts.parquet",
        )
        pq.write_table(
            pa.table(dict(zip(sidecar_pa_schema().names, zip(*sidecar_rows))), schema=sidecar_pa_schema()),
            cdir / "sidecar_v4.parquet",
        )
        pq.write_table(
            pa.table(dict(zip(timing_points_pa_schema().names, zip(*tp_rows))), schema=timing_points_pa_schema()),
            cdir / "timing_points.parquet",
        )
        pq.write_table(
            pa.table(dict(zip(events_pa_schema().names, zip(*ev_rows))), schema=events_pa_schema()),
            cdir / "events_train.parquet",
        )

        tiny_cfg = tmp_path / "tiny_critic.yaml"
        tiny_cfg.write_text(
            yaml.safe_dump(
                {
                    "seed": 42,
                    "internal_val_frac": 0.20,
                    "val_every": 2,
                    "val_max_charts": 4,
                    "eval_seed": 42,
                    "d_model": 16,
                    "d_ff": 32,
                    "cond_dim": 16,
                    "dilations": [1, 2, 4],
                    "grad_checkpoint": False,
                    "batch_size": 4,
                    "amp_dtype": "bf16",
                    "length_bucket": False,
                    "lr": 1e-3,
                    "min_lr": 1e-4,
                    "weight_decay": 0.01,
                    "warmup_steps": 1,
                    "total_steps": 4,
                    "grad_clip": 1.0,
                    "label_smoothing": 0.05,
                    "bce_weight": 0.7,
                    "margin_weight": 0.3,
                    "prob_margin": 0.35,
                    "salience_cache_dir": None,
                }
            ),
            encoding="utf-8",
        )

        # Fail fast if audio_sidecar_v4.parquet is missing!
        with pytest.raises(FileNotFoundError):
            train_craft_critic(
                config_path=tiny_cfg,
                canonical_dir=cdir,
                out_ckpt=tmp_path / "fail.pt",
                audio_mode="local_ref",
                salience_cache_dir=cache_dir,
                device_str="cpu",
            )

        # Build audio_sidecar_v4.parquet then run 4-step train_craft_critic
        build_audio_sidecar(
            canonical_dir=cdir,
            audio_mode="local_ref",
            splits=("train",),
            workers=1,
            salience_cache_dir=cache_dir,
        )
        ckpt_out = train_craft_critic(
            config_path=tiny_cfg,
            canonical_dir=cdir,
            out_ckpt=tmp_path / "tiny_critic.pt",
            audio_mode="local_ref",
            salience_cache_dir=cache_dir,
            device_str="cpu",
            max_steps_override=4,
        )
        assert ckpt_out.is_file()
        loaded = CraftCriticV4.from_checkpoint(ckpt_out, device="cpu", weights_only=True)
        assert 0.05 <= loaded.temperature <= 15.0


# ---------------------------------------------------------------------------
# Group 4, 6 & 7: Hard Vetoes, GrpoRewardEngine, Validate Gate, Latency & Isolation
# ---------------------------------------------------------------------------


def _sample_calibration() -> "CalibrationConfig":
    from liquid_mania.v4.dataset.schema import DAN_TIERS
    from liquid_mania.v4.eval.schema import CalibrationConfig, LAYER_A_QUANTILE_KEYS

    return CalibrationConfig(
        calibration_split="train",
        active_hole_p99_beats=6.0,
        boundary_uncovered_p99_beats=12.0,
        mechanical_loop_p99_bars=4,
        dan_median_sunny_sr={t: 3.0 + 0.4 * idx for idx, t in enumerate(DAN_TIERS)},
        layer_a_quantiles={k: {"p10": 0.1, "p50": 0.5, "p90": 0.9, "p99": 0.99} for k in LAYER_A_QUANTILE_KEYS},
    )


def _make_diag(**overrides):
    from liquid_mania.v4.eval.schema import OfflineDiagnostics

    base = dict(
        prec_no_air=0.9,
        recall_skeleton=0.9,
        max_active_gap_beats=2.0,
        boundary_uncovered_beats=4.0,
        accent_corr=0.6,
        layer_consistency=0.8,
        section_consistency=0.8,
        section_contrast=0.7,
        sunny_sr=6.5,
        osu_mania_sr=None,
        note_count=500,
        ln_count=0,
        stub_ln_count=0,
        mechanical_loop_bars=2,
        anchor_excess_ratio=0.0,
        illegal_snap_flip_rate=0.0,
        pr_corr=0.2,
        minijack_spacing_ok=1.0,
        wrist_degen_ratio=0.0,
    )
    base.update(overrides)
    return OfflineDiagnostics(**base)


class TestHardVetoesAndGrpoReward:
    def test_hard_vetoes_exact_boundaries_early_eos_and_stub_ln(self) -> None:
        from liquid_mania.v4.eval.grpo_reward import compute_grpo_reward, compute_hard_vetoes, min_soft

        cal = _sample_calibration()
        grid = BeatGrid.from_red_lines([RedLine(0.0, 180.0, 4)])
        chart_human_deco = make_eval_chart(
            [(1000.0, 1100.0, 0, True, 0, 80)], grid, rc_ln_mode="deco_ln_only", is_generated_v4_rc=False
        )
        chart_gen_deco = make_eval_chart(
            [(1000.0, 1100.0, 0, True, 0, 80)], grid, rc_ln_mode="deco_ln_only", is_generated_v4_rc=True
        )
        chart_pure_rice = make_eval_chart(
            [(1000.0, 1400.0, 0, True, 0, 80)], grid, rc_ln_mode="pure_rice", is_generated_v4_rc=False
        )

        # Exact == P99 must give exact 0.0 for interior hole, boundary gap, and mechanical loop!
        d_at_p99 = _make_diag(
            max_active_gap_beats=cal.active_hole_p99_beats,
            boundary_uncovered_beats=cal.boundary_uncovered_p99_beats,
            mechanical_loop_bars=cal.mechanical_loop_p99_bars,
            ln_count=1,
            stub_ln_count=1,
        )
        v_human = compute_hard_vetoes(d_at_p99, chart_human_deco, cal)
        assert v_human == {"active_hole": 0.0, "stub_ln": 0.0, "mechanical_loop": 0.0}

        # Early-<EOS> truncated chart fires veto_active_hole > 0 via boundary_uncovered_p99_beats
        d_eos = _make_diag(max_active_gap_beats=1.0, boundary_uncovered_beats=cal.boundary_uncovered_p99_beats + 4.0)
        v_eos = compute_hard_vetoes(d_eos, chart_gen_deco, cal)
        assert v_eos["active_hole"] == 1.0

        # Empty chart on active audio fires veto_active_hole == 1.0; on silent audio == 0.0
        d_empty = _make_diag(note_count=0, max_active_gap_beats=0.0, boundary_uncovered_beats=0.0)
        assert compute_hard_vetoes(d_empty, chart_gen_deco, cal, has_active_audio=True)["active_hole"] == 1.0
        assert compute_hard_vetoes(d_empty, chart_gen_deco, cal, has_active_audio=False)["active_hole"] == 0.0

        # stub_ln fires on PURE_RICE ln_count > 0 and is_generated_v4_rc=True stub_ln_count > 0 (not human DECO_LN)
        assert compute_hard_vetoes(_make_diag(ln_count=1, stub_ln_count=0), chart_pure_rice, cal)["stub_ln"] == 1.0
        assert compute_hard_vetoes(_make_diag(ln_count=1, stub_ln_count=1), chart_gen_deco, cal)["stub_ln"] == 1.0
        assert compute_hard_vetoes(_make_diag(ln_count=1, stub_ln_count=1), chart_human_deco, cal)["stub_ln"] == 0.0

        # mechanical_loop scales linearly above P99 up to 1.0
        v_loop = compute_hard_vetoes(_make_diag(mechanical_loop_bars=cal.mechanical_loop_p99_bars + 3), chart_human_deco, cal)
        assert abs(v_loop["mechanical_loop"] - 1.0) < 1e-6

        # min_soft stays in [0, 1] and smooths min(a, b)
        assert 0.0 <= min_soft(0.0, 0.0) <= 1.0
        assert 0.0 <= min_soft(1.0, 1.0) <= 1.0
        assert min_soft(0.9, 0.2) < 0.21

        # compute_grpo_reward validates dan_tier & enforces precedence (target_sunny_sr -> dan_tier -> 1.0)
        bad_dan = make_eval_chart([(1000.0, 1000.0, 0, False, 0, 80)], grid, dan_tier="nonexistent_dan")
        with pytest.raises(ValueError):
            compute_grpo_reward(bad_dan, _make_diag(), 0.8, cal)

        c_dan = make_eval_chart([(1000.0, 1000.0, 0, False, 0, 80)], grid, dan_tier="7th")
        out = compute_grpo_reward(c_dan, _make_diag(sunny_sr=cal.dan_median_sunny_sr["7th"]), 0.9, cal)
        assert abs(out.r_diff - 1.0) < 1e-6
        assert out.diagnostics.note_count == 500
        assert out.r_env == pytest.approx(min_soft(0.9, 1.0) - out.p_floor, abs=1e-6)

    def test_grpo_engine_provenance_tamper_rejection_and_validate_gate_e2e(self, tmp_path: Path) -> None:
        import json
        import pyarrow as pa
        import pyarrow.parquet as pq
        import time
        import wave as std_wave

        from liquid_mania.v4.audio_ssm import compute_audio_ssm, extract_shared_100hz_features
        from liquid_mania.v4.dataset.osu_lossless import (
            LosslessNote,
            LosslessOsuChart,
            LosslessTimingPoint,
            serialize_osu_lossless,
        )
        from liquid_mania.v4.dataset.schema import (
            charts_pa_schema,
            events_pa_schema,
            sidecar_pa_schema,
            songs_pa_schema,
            timing_points_pa_schema,
        )
        from liquid_mania.v4.eval._corpus_io import sha256_file
        from liquid_mania.v4.eval.audio_salience import compute_audio_salience
        from liquid_mania.v4.eval.build_audio_sidecar import build_audio_sidecar
        from liquid_mania.v4.eval.critic import CraftCriticV4
        from liquid_mania.v4.eval.grpo_reward import GrpoRewardEngine
        from liquid_mania.v4.eval.schema import CalibrationConfig, LAYER_A_QUANTILE_KEYS
        from liquid_mania.v4.eval.validate_real_charts import run_real_chart_validation_gate

        # 1) CalibrationConfig JSON round-trip (18 keys excluding osu_mania_sr)
        cal = _sample_calibration()
        cal_path = tmp_path / "calibration_v4.json"
        cal.to_json(cal_path)
        cal_rt = CalibrationConfig.from_json(cal_path)
        assert cal_rt == cal
        assert len(cal_rt.layer_a_quantiles) == 18
        assert "osu_mania_sr" not in cal_rt.layer_a_quantiles

        # 2) Startup provenance SHA-256 verification & tamper rejection (no bypass flag!)
        critic = CraftCriticV4(d_model=16, d_ff=32, cond_dim=16, dilations=(1, 2), grad_checkpoint=False)
        ckpt_path = tmp_path / "critic.pt"
        critic.save_checkpoint(ckpt_path)

        good_gate = {
            "schema_version": "v4.0",
            "gate_passed": True,
            "critic_ckpt_sha256": sha256_file(ckpt_path),
            "calibration_config_sha256": sha256_file(cal_path),
        }
        gate_path = tmp_path / "gate.json"
        gate_path.write_text(json.dumps(good_gate), encoding="utf-8")

        engine = GrpoRewardEngine.from_verified_gate(gate_path, ckpt_path, cal_path, device="cpu")
        assert engine.calibration == cal

        # Verify score_rollout requires is_generated_v4_rc=True and runs < 0.4 s cached!
        wav, grid, _, _ = synth_verse_drop_track(bpm=150.0, n_verse_bars=3, n_drop_bars=3, n_reprise_bars=3)
        spec = extract_shared_100hz_features(wav, sample_rate=SR)
        sal = compute_audio_salience(None, sample_rate=SR, spectral=spec)
        ssm = compute_audio_ssm(None, grid, sample_rate=SR, spectral=spec)
        notes = [(b * 1600.0 + k * 200.0, b * 1600.0 + k * 200.0, k % 4, False, 0, 80) for b in range(9) for k in range(8)]
        c_human = make_eval_chart(notes, grid, is_generated_v4_rc=False, dan_tier="7th")
        c_rollout = make_eval_chart(notes, grid, is_generated_v4_rc=True, dan_tier="7th")
        with pytest.raises(ValueError):
            engine.score_rollout(c_human, audio_ssm=ssm, salience=sal)
        t0 = time.perf_counter()
        rew = engine.score_rollout(c_rollout, audio_ssm=ssm, salience=sal)
        dt_roll = time.perf_counter() - t0
        assert dt_roll < 0.4, f"Cached score_rollout took {dt_roll:.3f}s >= 0.4s"
        assert rew.diagnostics.osu_mania_sr is None
        assert math.isfinite(rew.r_env)

        # Tampered gate_passed=False, wrong schema_version, tampered ckpt, tampered calibration -> RuntimeError
        for bad_patch in (
            {"gate_passed": False},
            {"schema_version": "v3.9"},
            {"critic_ckpt_sha256": "0" * 64},
            {"calibration_config_sha256": "f" * 64},
        ):
            bad_p = tmp_path / f"bad_gate_{next(iter(bad_patch))}.json"
            bad_d = dict(good_gate)
            bad_d.update(bad_patch)
            bad_p.write_text(json.dumps(bad_d), encoding="utf-8")
            with pytest.raises(RuntimeError):
                GrpoRewardEngine.from_verified_gate(bad_p, ckpt_path, cal_path, device="cpu")

        # 3) Synthetic end-to-end validate_real_charts.py (train calibration + val gate + v3 split guard!)
        cdir = tmp_path / "canonical"
        cdir.mkdir(parents=True)
        blobs = cdir / "extra_blobs"
        blobs.mkdir(parents=True)
        cache_dir = tmp_path / "cache"
        v3_dir = tmp_path / "v3_baselines"
        v3_dir.mkdir(parents=True)

        song_rows, chart_rows, sidecar_rows, tp_rows = [], [], [], []
        ev_by_split: dict[str, list] = {"train": [], "val": []}
        val_cids: list[str] = []

        for idx in range(8):
            split = "train" if idx < 4 else "val"
            sha = f"{idx + 10:064x}"
            bpm = 150.0
            # Build crisp click-aligned beats every 400 ms so |median_offset| <= 5 ms for Gate #5!
            clicks = [400.0 + k * 400.0 for k in range(28)]
            wav_c = synth_click_train(clicks, duration_sec=12.8, sr=SR, amp=0.8)
            # Add continuous low-level pad so active_mask is True across [0.4s .. 11.6s]
            t_all = np.arange(wav_c.size, dtype=np.float64) / float(SR)
            pad_env = np.where((t_all >= 0.3) & (t_all <= 11.8), 0.12, 0.0)
            wav_c = np.clip(wav_c + (pad_env * np.sin(2.0 * np.pi * (220.0 + 30.0 * idx) * t_all)).astype(np.float32), -0.99, 0.99)
            wav_path = blobs / f"{sha}.wav"
            pcm16 = np.clip(np.round(wav_c * 32767.0), -32767, 32767).astype(np.int16)
            with std_wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(SR)
                wf.writeframes(pcm16.tobytes())
            dur = float(wav_c.size) / float(SR)
            song_rows.append((sha, "extra_blobs", f"extra_blobs/{sha}.wav", dur))

            cid = f"{split}_c_{idx:02d}"
            if split == "val":
                val_cids.append(cid)
            afn = f"song_{idx}.mp3" if (idx % 2 == 0) else f"song_{idx}.ogg"
            chart_rows.append(
                (
                    cid, sha, f"cl_{idx}", f"fp_{idx}", split, "dan_single", 4, dur, 112, 28, 0.0,
                    8.0, 8.0, 0, afn, "Normal", False, f"T{idx}", f"T{idx}", "A", "A", "C", "V",
                    idx + 1, idx + 1, "lazer",
                )
            )
            dan_t = "7th" if (idx % 2 == 0) else "alpha"
            sidecar_rows.append((cid, 5.5 if dan_t == "7th" else 7.0, [5.5] * 6, dan_t, False, 0.0, 0.0, "PURE_RC", ["tech"]))
            tp_rows.append((cid, 0, 0.0, 400.0, 4, 1, 0, 80, True, 0))
            for k_i, t_ms in enumerate(clicks):
                for ln_i in range(4):
                    ev_by_split[split].append((cid, t_ms, t_ms, ln_i, False, 0, 1, 1, 0, 80, None))

        pq.write_table(pa.table(dict(zip(songs_pa_schema().names, zip(*song_rows))), schema=songs_pa_schema()), cdir / "songs.parquet")
        pq.write_table(pa.table(dict(zip(charts_pa_schema().names, zip(*chart_rows))), schema=charts_pa_schema()), cdir / "charts.parquet")
        pq.write_table(pa.table(dict(zip(sidecar_pa_schema().names, zip(*sidecar_rows))), schema=sidecar_pa_schema()), cdir / "sidecar_v4.parquet")
        pq.write_table(pa.table(dict(zip(timing_points_pa_schema().names, zip(*tp_rows))), schema=timing_points_pa_schema()), cdir / "timing_points.parquet")
        for sp, rows_sp in ev_by_split.items():
            pq.write_table(pa.table(dict(zip(events_pa_schema().names, zip(*rows_sp))), schema=events_pa_schema()), cdir / f"events_{sp}.parquet")

        build_audio_sidecar(
            canonical_dir=cdir,
            audio_mode="local_ref",
            splits=("train", "val"),
            workers=1,
            salience_cache_dir=cache_dir,
        )

        # Write 2 synthetic v3 .osu failure files paired with val charts
        manifest_entries = []
        for j, v_cid in enumerate(val_cids[:2]):
            v3_chart = LosslessOsuChart(
                title="v3", title_unicode="v3", artist="A", artist_unicode="A", creator="v3", version="bad",
                tags="", beatmap_id=None, beatmapset_id=None, audio_filename="a.wav", preview_time_ms=0,
                general_sample_set="Normal", overall_difficulty=8.0, hp_drain_rate=8.0, keycount=4,
                timing_points=(LosslessTimingPoint(0, 0.0, 400.0, 4, 1, 0, 80, True, 0),),
                notes=tuple(LosslessNote(500.0 + k * 450.0, 620.0 + k * 450.0, 0, True, 0, 1, 1, 0, 80, None) for k in range(6)),
            )
            osu_file = v3_dir / f"v3_{j}.osu"
            osu_file.write_text(serialize_osu_lossless(v3_chart), encoding="utf-8")
            manifest_entries.append(
                {
                    "id": f"v3_fail_{j}",
                    "v3_osu_path": f"v3_{j}.osu",
                    "paired_human_chart_id": v_cid,
                    "target_dan_tier": "7th",
                    "target_sunny_sr": None,
                    "rc_ln_mode": "pure_rice",
                    "style_tags": ["tech"],
                }
            )
        v3_manifest_path = v3_dir / "manifest.json"
        v3_manifest_path.write_text(json.dumps({"schema_version": 1, "entries": manifest_entries}), encoding="utf-8")

        out_cal_p = tmp_path / "out_cal.json"
        out_rep_p = tmp_path / "out_gate.json"
        report = run_real_chart_validation_gate(
            canonical_dir=cdir,
            critic_ckpt=ckpt_path,
            v3_manifest=v3_manifest_path,
            out_calibration=out_cal_p,
            out_report=out_rep_p,
            audio_mode="local_ref",
            salience_cache_dir=cache_dir,
            seed=42,
            min_val_positives=2,
            min_v3_pairs=2,
            min_ood_pairs=2,
            device="cpu",
        )
        assert report["schema_version"] == "v4.0"
        assert report["calibration_split"] == "train"
        assert report["eval_split"] == "val"
        assert report["critic_ckpt_sha256"] == sha256_file(ckpt_path)
        assert report["calibration_config_sha256"] == sha256_file(out_cal_p)
        assert set(report["per_corruption_win_rates"].keys()) == set(
            (
                "time_shift",
                "chorus_hole",
                "air_stuffing",
                "broken_flow",
                "mechanical_loop",
                "layer_flip",
                "condition_mismatch",
                "wrong_song",
            )
        )
        assert report["v3_failure_subgate"]["n_pairs"] == 2
        assert report["ood_drift_subgate"]["n_pairs"] >= 2
        assert "mp3_signed_median_offset_bias_ms" in report["ood_drift_subgate"]
        assert "non_mp3_signed_median_offset_bias_ms" in report["ood_drift_subgate"]

        # Reject v3_manifest referencing a train chart_id!
        bad_manifest = v3_dir / "bad_manifest.json"
        bad_entry = dict(manifest_entries[0])
        bad_entry["paired_human_chart_id"] = "train_c_00"
        bad_manifest.write_text(json.dumps({"schema_version": 1, "entries": [bad_entry]}), encoding="utf-8")
        with pytest.raises(ValueError):
            run_real_chart_validation_gate(
                canonical_dir=cdir,
                critic_ckpt=ckpt_path,
                v3_manifest=bad_manifest,
                out_calibration=out_cal_p,
                out_report=out_rep_p,
                audio_mode="local_ref",
                salience_cache_dir=cache_dir,
                seed=42,
                min_val_positives=2,
                min_v3_pairs=1,
                min_ood_pairs=2,
                device="cpu",
            )


# ---------------------------------------------------------------------------
# Group 7: Latency SLA (< 2.0 s @ 3-min CPU) & Static AST Import Isolation
# ---------------------------------------------------------------------------


class TestWave2LatencyAndIsolation:
    def test_shared_spectral_cpu_latency_under_2s_on_3min_track(self) -> None:
        import time

        from liquid_mania.v4.audio_ssm import compute_audio_ssm, extract_shared_100hz_features
        from liquid_mania.v4.eval.audio_salience import compute_audio_salience
        from liquid_mania.v4.eval.diagnostics import compute_offline_diagnostics
        from liquid_mania.v4.eval.keysound_render import render_keysound_wav

        wav = (0.25 * np.random.default_rng(7).standard_normal(180 * SR)).astype(np.float32)
        grid = BeatGrid.from_red_lines([RedLine(0.0, 180.0, 4)])
        n = 1800
        ts = np.linspace(500.0, 178000.0, n, dtype=np.float64)
        chart = make_eval_chart([(float(t), float(t), i % 4, False, 0, 80) for i, t in enumerate(ts)], grid)

        t0 = time.perf_counter()
        spec = extract_shared_100hz_features(wav, sample_rate=SR)
        ssm = compute_audio_ssm(None, grid, sample_rate=SR, spectral=spec)
        sal = compute_audio_salience(None, sample_rate=SR, spectral=spec)
        diag = compute_offline_diagnostics(chart, None, sample_rate=SR, audio_ssm=ssm, salience=sal)
        _ = render_keysound_wav(chart, sample_rate=SR)
        elapsed = time.perf_counter() - t0

        assert diag.note_count == n
        assert elapsed < 2.0, f"3-min shared-spectral pipeline took {elapsed:.3f}s >= 2.0s"

    def test_rc_sr_window_and_inverted_u_weights(self) -> None:
        from liquid_mania.v4.eval._corpus_io import (
            CorpusChartMetaRow,
            compute_rc_inverted_u_weights,
            is_eligible_rc_row,
        )

        # 3.0*..9.5* & non-tachyon RC gate
        assert is_eligible_rc_row(source_tier="ranked", chart_mode_v4="DECO_LN", is_vibro_spam=False, note_count=500, sunny_sr=6.5, dan_tier="alpha")
        assert not is_eligible_rc_row(source_tier="ranked", chart_mode_v4="PURE_RC", is_vibro_spam=False, note_count=500, sunny_sr=2.1, dan_tier="2nd")
        assert not is_eligible_rc_row(source_tier="graveyard", chart_mode_v4="PURE_RC", is_vibro_spam=False, note_count=500, sunny_sr=11.2, dan_tier="eta")
        assert not is_eligible_rc_row(source_tier="dan_single", chart_mode_v4="PURE_RC", is_vibro_spam=False, note_count=500, sunny_sr=9.2, dan_tier="tachyon")

        # Inverted-U weights: Core 2x over graveyard within same SR bin + capped <= 3.5x oversample
        def _mk(cid: str, tier: str, sr: float) -> CorpusChartMetaRow:
            return CorpusChartMetaRow(
                chart_id=cid, audio_sha256="a" * 64, cluster_id=cid, split="train", source_tier=tier,
                note_count=500, duration_sec=120.0, audio_filename="a.mp3", has_nontrivial_hitsounds=False,
                chart_mode_v4="PURE_RC", is_vibro_spam=False, sunny_sr=sr, dan_tier=None, tags=("tech",),
            )

        rows = (
            [_mk(f"lo_{i}", "ranked", 3.5) for i in range(4)]
            + [_mk(f"mid_c_{i}", "tournament", 7.2) for i in range(4)]
            + [_mk(f"mid_g_{i}", "graveyard", 7.2) for i in range(4)]
            + [_mk(f"hi_{i}", "graveyard", 9.2) for i in range(2)]
        )
        w = compute_rc_inverted_u_weights(rows, core_multiplier=2.0, max_oversample_cap=3.5)
        assert float(np.sum(w)) == pytest.approx(1.0, abs=1e-6)
        assert float(np.max(w)) <= (3.5 / len(rows)) + 1e-6
        # Core tournament chart in 7-8* gets 2.0x weight of graveyard chart in same bin
        assert float(w[4] / w[8]) == pytest.approx(2.0, abs=1e-4)

    def test_static_ast_isolation_zero_ncps_beat_this_v4_model_and_legacy_eval(self) -> None:
        files = [Path("src/liquid_mania/v4/audio_ssm.py")] + sorted(Path("src/liquid_mania/v4/eval").glob("*.py"))
        assert len(files) >= 9
        for fpath in files:
            tree = ast.parse(fpath.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        name = alias.name
                        assert not name.startswith("ncps"), f"{fpath} imports {name}"
                        assert not name.startswith("beat_this"), f"{fpath} imports {name}"
                        assert "v4.model" not in name, f"{fpath} imports {name}"
                        assert "grpo_v3" not in name, f"{fpath} imports {name}"
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    assert not mod.startswith("ncps"), f"{fpath} imports from {mod}"
                    assert not mod.startswith("beat_this"), f"{fpath} imports from {mod}"
                    assert "v4.model" not in mod, f"{fpath} imports from {mod}"
                    assert "grpo_v3" not in mod, f"{fpath} imports from {mod}"
                    for alias in node.names:
                        assert alias.name not in ("ncps", "beat_this", "model", "grpo_v3"), (
                            f"{fpath} imports {alias.name} from {mod}"
                        )


def test_phase8_v42_salience_stems_diagnostics_and_calibration(tmp_path: Path) -> None:
    """TDD Task 2 (SPEC-v4_2 §2.2): 10 Hz stem envelopes, 4 new Layer-A diagnostics, v4.2 CalibrationConfig."""
    from liquid_mania.v4.audio_ssm import compute_audio_ssm
    from liquid_mania.v4.eval._corpus_io import FeatureCache
    from liquid_mania.v4.eval.audio_salience import compute_audio_salience
    from liquid_mania.v4.eval.diagnostics import compute_offline_diagnostics
    from liquid_mania.v4.eval.schema import CalibrationConfig, LAYER_A_QUANTILE_KEYS, LAYER_A_QUANTILE_KEYS_V42

    assert "fast_vibro_max_streak" in LAYER_A_QUANTILE_KEYS_V42
    assert "drumless_4k_ratio" in LAYER_A_QUANTILE_KEYS_V42
    assert len(LAYER_A_QUANTILE_KEYS) == 18

    # 1. compute_audio_salience extracts 10Hz drums/bass on D1 (5, S), returns None on 1D D0
    dur_s = 60.0
    n_s = int(dur_s * SR)
    t = np.arange(n_s, dtype=np.float32) / float(SR)
    # 0..20s loud drums+bass, 20..40s drumless/bassless vocal interlude, 40..60s loud drums+bass
    drums = np.zeros(n_s, dtype=np.float32)
    bass = np.zeros(n_s, dtype=np.float32)
    vocals = np.zeros(n_s, dtype=np.float32)
    other = np.zeros(n_s, dtype=np.float32)
    s20, s40 = int(20.0 * SR), int(40.0 * SR)
    drums[:s20] = 0.45 * np.sin(2.0 * np.pi * 600.0 * t[:s20])
    bass[:s20] = 0.45 * np.sin(2.0 * np.pi * 70.0 * t[:s20])
    drums[s20:s40] = 0.005 * np.sin(2.0 * np.pi * 600.0 * t[s20:s40])
    bass[s20:s40] = 0.002 * np.sin(2.0 * np.pi * 70.0 * t[s20:s40])
    vocals[s20:s40] = 0.40 * np.sin(2.0 * np.pi * 1200.0 * t[s20:s40])
    other[s20:s40] = 0.35 * np.sin(2.0 * np.pi * 2200.0 * t[s20:s40])
    drums[s40:] = 0.45 * np.sin(2.0 * np.pi * 600.0 * t[s40:])
    bass[s40:] = 0.45 * np.sin(2.0 * np.pi * 70.0 * t[s40:])
    mix = np.clip(drums + bass + vocals + other, -1.0, 1.0)
    wav5 = np.stack([mix, drums, bass, vocals, other], axis=0).astype(np.float32)

    sal_d0 = compute_audio_salience(mix, sample_rate=SR)
    assert sal_d0.drums_rms_db_10hz is None and sal_d0.bass_rms_db_10hz is None

    sal_d1 = compute_audio_salience(wav5, sample_rate=SR)
    assert sal_d1.drums_rms_db_10hz is not None and sal_d1.bass_rms_db_10hz is not None
    assert sal_d1.drums_rms_db_10hz.size == 600
    assert float(np.median(sal_d1.drums_rms_db_10hz[:180])) > -15.0
    assert float(np.median(sal_d1.drums_rms_db_10hz[210:390])) < -25.0

    # FeatureCache round-trips optional stem envelopes cleanly
    fcache = FeatureCache(tmp_path / "fcache")
    fcache.save_salience("a" * 64, sal_d1)
    loaded = fcache.load_salience("a" * 64)
    assert loaded is not None and loaded.drums_rms_db_10hz is not None
    assert np.allclose(loaded.drums_rms_db_10hz, sal_d1.drums_rms_db_10hz, atol=0.2)

    grid = BeatGrid.from_red_lines([RedLine(0.0, 200.0, 4)])
    ssm = compute_audio_ssm(mix, grid, sample_rate=SR)

    def _mk_rows(t0: float, t1: float, dt: float, masks: list[int]) -> list[tuple[float, float, int, bool, int, int]]:
        out = []
        tc = t0
        idx = 0
        while tc < t1:
            m = masks[idx % len(masks)]
            for ln in range(4):
                if m & (1 << ln):
                    out.append((tc, tc, ln, False, 0, 80))
            tc += dt
            idx += 1
        return out

    cj_masks = [0b1100, 0b1011, 0b0101, 0b0110, 0b1011, 0b1100, 0b0011, 0b0101]
    light_1k = [0b0001, 0b0010, 0b0100, 0b1000]
    quad_spam = [0b1111, 0b1110, 0b1111, 0b0111]

    # 2a. Good chart: dense chordjack on drums (0..20, 40..60), light 1K on drumless interlude (20..40)
    good_notes = (
        _mk_rows(200.0, 19800.0, 75.0, cj_masks)
        + _mk_rows(20200.0, 39800.0, 150.0, light_1k)
        + _mk_rows(40200.0, 59800.0, 75.0, cj_masks)
    )
    d_good = compute_offline_diagnostics(make_eval_chart(good_notes, grid), None, audio_ssm=ssm, salience=sal_d1)
    assert d_good.fast_vibro_max_streak <= 2
    assert d_good.windowed_sr_p10 >= 7.0
    assert d_good.drum_density_corr > 0.5
    assert d_good.drumless_4k_ratio <= 0.05
    assert d_good.consec_jack_ratio >= 0.5

    # 2b. Energy-inverted + vibro chart: light 1/1 jumps on 0..20s drums, 50% 4K on 20..40s drumless interlude,
    #     and 12-hit 70ms single-lane vibro on 40..60s!
    bad_notes = (
        _mk_rows(200.0, 19800.0, 250.0, [0b0011, 0b1100])
        + _mk_rows(20200.0, 39800.0, 75.0, quad_spam)
        + [(41000.0 + k * 70.0, 41000.0 + k * 70.0, 2, False, 0, 80) for k in range(12)]
        + _mk_rows(42500.0, 59800.0, 75.0, cj_masks)
    )
    d_bad = compute_offline_diagnostics(make_eval_chart(bad_notes, grid), None, audio_ssm=ssm, salience=sal_d1)
    assert d_bad.fast_vibro_max_streak >= 12
    assert d_bad.windowed_sr_p10 < 4.5
    assert d_bad.drum_density_corr < 0.0
    assert d_bad.drumless_4k_ratio >= 0.45

    # 3. CalibrationConfig v4.2 JSON round-trip + v4.0 legacy JSON backward compatibility
    cal_42 = CalibrationConfig(
        calibration_split="train",
        active_hole_p99_beats=8.0,
        boundary_uncovered_p99_beats=12.0,
        mechanical_loop_p99_bars=4,
        dan_median_sunny_sr={"zeta": 9.1},
        layer_a_quantiles={k: {"p10": 0.1, "p50": 0.5, "p90": 0.9, "p99": 0.99} for k in LAYER_A_QUANTILE_KEYS},
        reward_version="v4.2",
        fast_vibro_p99_streak_75=3,
        fast_vibro_p99_streak_95=5,
        drumless_4k_p99=0.22,
    )
    cal_p = tmp_path / "cal_v42.json"
    cal_42.to_json(cal_p)
    cal_rt = CalibrationConfig.from_json(cal_p)
    assert cal_rt.reward_version == "v4.2"
    assert cal_rt.fast_vibro_p99_streak_75 == 3
    assert cal_rt.drumless_4k_p99 == pytest.approx(0.22)


def test_phase8_v42_critic_25ch_corruptions_and_warm_start(tmp_path: Path) -> None:
    """TDD Task 3 (SPEC-v4_2 §2.2): 25-ch/32-align CraftCriticV4, 3 new corruptions, warm-start expansion."""
    import torch
    from liquid_mania.v4.audio_ssm import compute_audio_ssm
    from liquid_mania.v4.eval.audio_salience import compute_audio_salience
    from liquid_mania.v4.eval.critic import (
        CORRUPTION_FAMILIES,
        CORRUPTION_FAMILIES_V42,
        CRITIC_IN_CHANNELS,
        CRITIC_IN_CHANNELS_V42,
        CraftCriticV4,
        _GLOBAL_ALIGN_DIM,
        _GLOBAL_ALIGN_DIM_V42,
        build_critic_frame_features,
        corrupt_chart,
        expand_critic_v40_to_v42,
    )
    from liquid_mania.v4.eval.diagnostics import compute_offline_diagnostics

    assert len(CORRUPTION_FAMILIES) == 8
    assert len(CORRUPTION_FAMILIES_V42) == 11
    assert CRITIC_IN_CHANNELS == 23 and CRITIC_IN_CHANNELS_V42 == 25
    assert _GLOBAL_ALIGN_DIM == 30 and _GLOBAL_ALIGN_DIM_V42 == 32

    # Build 40s D1 5-ch signal: 0..20s loud drums climax, 20..40s drumless vocal interlude
    n_s = int(40.0 * SR)
    t = np.arange(n_s, dtype=np.float32) / float(SR)
    mid = n_s // 2
    drums = np.zeros(n_s, dtype=np.float32)
    bass = np.zeros(n_s, dtype=np.float32)
    vocals = np.zeros(n_s, dtype=np.float32)
    other = np.zeros(n_s, dtype=np.float32)
    drums[:mid] = 0.45 * np.sin(2.0 * np.pi * 600.0 * t[:mid])
    bass[:mid] = 0.45 * np.sin(2.0 * np.pi * 70.0 * t[:mid])
    drums[mid:] = 0.004 * np.sin(2.0 * np.pi * 600.0 * t[mid:])
    bass[mid:] = 0.002 * np.sin(2.0 * np.pi * 70.0 * t[mid:])
    vocals[mid:] = 0.40 * np.sin(2.0 * np.pi * 1200.0 * t[mid:])
    other[mid:] = 0.35 * np.sin(2.0 * np.pi * 2200.0 * t[mid:])
    mix = np.clip(drums + bass + vocals + other, -1.0, 1.0)
    wav5 = np.stack([mix, drums, bass, vocals, other], axis=0).astype(np.float32)

    sal = compute_audio_salience(wav5, sample_rate=SR)
    grid = BeatGrid.from_red_lines([RedLine(0.0, 200.0, 4)])
    ssm = compute_audio_ssm(mix, grid, sample_rate=SR)

    cj_masks = [0b1100, 0b1011, 0b0101, 0b0110, 0b1011, 0b1100, 0b0011, 0b0101]
    notes = []
    tc = 200.0
    idx = 0
    while tc < 39600.0:
        m = cj_masks[idx % len(cj_masks)] if tc < 20000.0 else (1 << (idx % 4))
        for ln in range(4):
            if m & (1 << ln):
                notes.append((tc, tc, ln, False, 0, 80))
        tc += 75.0 if tc < 20000.0 else 150.0
        idx += 1
    clean_chart = make_eval_chart(notes, grid, style_tags=("chordjack",), target_sunny_sr=9.0)

    # 1. Feature builder supports both 23-ch (v4.0) and 25-ch (v4.2) with stem channels [23..24]
    f23 = build_critic_frame_features(clean_chart, sal, ssm, in_channels=23)
    f25 = build_critic_frame_features(clean_chart, sal, ssm, in_channels=25)
    assert f23.shape[1] == 23 and f25.shape[1] == 25
    assert np.allclose(f23, f25[:, :23], atol=1e-6)
    assert float(np.median(f25[200:1800, 24])) > 0.80   # percussive_gate ON in drums half
    assert float(np.median(f25[2200:3800, 24])) < 0.15  # percussive_gate OFF in drumless half

    # 2. All 3 new v4.2 corruption families produce valid, targeted corruptions
    rng = np.random.default_rng(123)
    c_vibro = corrupt_chart("single_lane_vibro", clean_chart, sal, ssm, rng=rng)
    d_vibro = compute_offline_diagnostics(c_vibro.chart, None, audio_ssm=ssm, salience=sal)
    assert d_vibro.fast_vibro_max_streak >= 8

    c_4k = corrupt_chart("drumless_interlude_4k", clean_chart, sal, ssm, rng=rng)
    d_4k = compute_offline_diagnostics(c_4k.chart, None, audio_ssm=ssm, salience=sal)
    assert d_4k.drumless_4k_ratio >= 0.35

    c_col = corrupt_chart("climax_light_stream_collapse", clean_chart, sal, ssm, rng=rng)
    d_col = compute_offline_diagnostics(c_col.chart, None, audio_ssm=ssm, salience=sal)
    assert d_col.note_count < clean_chart.start_ms.size

    # 3. Warm-start v4.0 (23ch/30align) -> v4.2 (25ch/32align) + checkpoint round-trip
    torch.manual_seed(11)
    c40 = CraftCriticV4(in_channels=23, global_align_dim=30, d_model=32, d_ff=64, cond_dim=16, dilations=(1, 2), dropout=0.0, grad_checkpoint=False).eval()
    c42 = CraftCriticV4(in_channels=25, global_align_dim=32, d_model=32, d_ff=64, cond_dim=16, dilations=(1, 2), dropout=0.0, grad_checkpoint=False).eval()
    exp_sd = expand_critic_v40_to_v42(c40.state_dict())
    c42.load_state_dict(exp_sd, strict=True)
    score_v42 = c42.score(clean_chart, sal, ssm)
    assert 0.0 <= score_v42 <= 1.0

    ckpt_42 = tmp_path / "critic_v42.pt"
    c42.save_checkpoint(ckpt_42)
    c42_rt = CraftCriticV4.from_checkpoint(ckpt_42, device="cpu", weights_only=True)
    assert c42_rt.in_channels == 25 and c42_rt.global_align_dim == 32
    assert c42_rt.score(clean_chart, sal, ssm) == pytest.approx(score_v42, abs=1e-5)

    # 4. End-to-end 2-step train_craft_critic(critic_version="v4.2", init_ckpt=v4.0) smoke test
    import pyarrow as pa
    import pyarrow.parquet as pq
    import wave as std_wave
    import yaml
    from liquid_mania.v4.dataset.schema import (
        charts_pa_schema,
        events_pa_schema,
        sidecar_pa_schema,
        songs_pa_schema,
        timing_points_pa_schema,
    )
    from liquid_mania.v4.eval.build_audio_sidecar import build_audio_sidecar
    from liquid_mania.v4.eval.critic import train_craft_critic

    cdir = tmp_path / "canonical_v42"
    blobs = cdir / "extra_blobs"
    blobs.mkdir(parents=True)
    song_rows, chart_rows, sidecar_rows, tp_rows, ev_rows = [], [], [], [], []
    for idx in range(6):
        sha = f"{idx + 100:064x}"
        bpm = 150.0 + idx * 5.0
        wav_data, _, _, _ = synth_verse_drop_track(bpm=bpm, n_verse_bars=2, n_drop_bars=2, n_reprise_bars=2)
        wav_path = blobs / f"{sha}.wav"
        pcm16 = np.clip(np.round(wav_data * 32767.0), -32767, 32767).astype(np.int16)
        with std_wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SR)
            wf.writeframes(pcm16.tobytes())
        dur = float(wav_data.size) / float(SR)
        song_rows.append((sha, "extra_blobs", f"extra_blobs/{sha}.wav", dur))
        cid = f"v42_tr_{idx:02d}"
        chart_rows.append(
            (
                cid, sha, f"cl42_{idx}", f"fp42_{idx}", "train", "dan_single", 4, dur, 110, 90, 0.0,
                8.0, 8.0, 0, f"s{idx}.wav", "Hard", False, f"T{idx}", f"T{idx}", "A", "A", "C", "V",
                idx + 1, idx + 1, "lazer",
            )
        )
        sidecar_rows.append((cid, 6.0 + 0.4 * idx, [6.0] * 6, "8th", False, 0.0, 0.0, "PURE_RC", ["chordjack"]))
        tp_rows.append((cid, 0, 0.0, 60000.0 / bpm, 4, 1, 0, 80, True, 0))
        for k in range(110):
            t_ms = 200.0 + k * 75.0
            ev_rows.append((cid, t_ms, t_ms, k % 4, False, 0, 1, 1, 0, 80, None))

    pq.write_table(pa.table(dict(zip(songs_pa_schema().names, zip(*song_rows))), schema=songs_pa_schema()), cdir / "songs.parquet")
    pq.write_table(pa.table(dict(zip(charts_pa_schema().names, zip(*chart_rows))), schema=charts_pa_schema()), cdir / "charts.parquet")
    pq.write_table(pa.table(dict(zip(sidecar_pa_schema().names, zip(*sidecar_rows))), schema=sidecar_pa_schema()), cdir / "sidecar_v4.parquet")
    pq.write_table(pa.table(dict(zip(timing_points_pa_schema().names, zip(*tp_rows))), schema=timing_points_pa_schema()), cdir / "timing_points.parquet")
    pq.write_table(pa.table(dict(zip(events_pa_schema().names, zip(*ev_rows))), schema=events_pa_schema()), cdir / "events_train.parquet")
    build_audio_sidecar(canonical_dir=cdir, audio_mode="local_ref", splits=("train",), salience_cache_dir=tmp_path / "sal_cache")

    ckpt_v40_init = tmp_path / "init_v40.pt"
    c40.save_checkpoint(ckpt_v40_init)
    cfg_v42 = tmp_path / "critic_v42_tiny.yaml"
    cfg_v42.write_text(
        yaml.safe_dump(
            {
                "critic_version": "v4.2",
                "seed": 7,
                "internal_val_frac": 0.25,
                "d_model": 32,
                "d_ff": 64,
                "cond_dim": 16,
                "dilations": [1, 2],
                "batch_size": 4,
                "total_steps": 2,
                "val_every": 2,
                "lr": 1e-3,
                "grad_checkpoint": False,
            }
        ),
        encoding="utf-8",
    )
    out_v42 = tmp_path / "trained_v42.pt"
    train_craft_critic(
        config_path=cfg_v42,
        canonical_dir=cdir,
        out_ckpt=out_v42,
        audio_mode="local_ref",
        salience_cache_dir=tmp_path / "sal_cache",
        init_ckpt=ckpt_v40_init,
        device_str="cpu",
    )
    trained = CraftCriticV4.from_checkpoint(out_v42, device="cpu", weights_only=True)
    assert trained.in_channels == 25 and trained.global_align_dim == 32


def test_phase8_v42_grpo_reward_vetoes_and_real_chart_gate(tmp_path: Path) -> None:
    """TDD Task 5 (SPEC-v4_2 §2.2.3–2.2.5): v4.2 vetoes, composite reward, and 11-family Real-Chart Gate."""
    import json
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch
    import wave as std_wave

    from liquid_mania.v4.dataset.schema import (
        charts_pa_schema,
        events_pa_schema,
        sidecar_pa_schema,
        songs_pa_schema,
        timing_points_pa_schema,
    )
    from liquid_mania.v4.eval.build_audio_sidecar import build_audio_sidecar
    from liquid_mania.v4.eval.critic import CORRUPTION_FAMILIES_V42, CraftCriticV4
    from liquid_mania.v4.eval.grpo_reward import compute_grpo_reward, compute_hard_vetoes
    from liquid_mania.v4.eval.schema import (
        LAYER_A_QUANTILE_KEYS,
        LAYER_A_QUANTILE_KEYS_V42,
        CalibrationConfig,
        OfflineDiagnostics,
    )
    from liquid_mania.v4.eval.validate_real_charts import run_real_chart_validation_gate

    grid = BeatGrid.from_red_lines([RedLine(0.0, 200.0, 4)])
    chart_cj = make_eval_chart([(200.0, 200.0, 0, False, 0, 80)], grid, target_sunny_sr=9.0, style_tags=("chordjack",))
    chart_st = make_eval_chart([(200.0, 200.0, 0, False, 0, 80)], grid, target_sunny_sr=8.5, style_tags=("stream",))

    cal_40 = CalibrationConfig(
        calibration_split="train",
        active_hole_p99_beats=8.0,
        boundary_uncovered_p99_beats=12.0,
        mechanical_loop_p99_bars=4,
        dan_median_sunny_sr={"zeta": 9.0},
        layer_a_quantiles={k: {"p10": 0.1, "p50": 0.5, "p90": 0.9, "p99": 0.99} for k in LAYER_A_QUANTILE_KEYS},
        reward_version="v4.0",
    )
    cal_42 = CalibrationConfig(
        calibration_split="train",
        active_hole_p99_beats=8.0,
        boundary_uncovered_p99_beats=12.0,
        mechanical_loop_p99_bars=4,
        dan_median_sunny_sr={"zeta": 9.0},
        layer_a_quantiles={k: {"p10": 0.1, "p50": 0.5, "p90": 0.9, "p99": 0.99} for k in LAYER_A_QUANTILE_KEYS_V42},
        reward_version="v4.2",
        fast_vibro_p99_streak_75=3,
        fast_vibro_p99_streak_95=5,
        drumless_4k_p99=0.22,
    )

    def _mk_diag(**kw: float | int) -> OfflineDiagnostics:
        base = dict(
            prec_no_air=0.8, recall_skeleton=0.8, max_active_gap_beats=2.0, boundary_uncovered_beats=2.0,
            accent_corr=0.4, layer_consistency=0.7, section_consistency=0.6, section_contrast=0.3,
            sunny_sr=9.0, osu_mania_sr=None, note_count=1000, ln_count=0, stub_ln_count=0,
            mechanical_loop_bars=1, anchor_excess_ratio=0.05, illegal_snap_flip_rate=0.0, pr_corr=0.0,
            minijack_spacing_ok=1.0, wrist_degen_ratio=0.0,
            fast_vibro_max_streak=2, fast_jack_95_max_streak=3, windowed_sr_p10=8.6,
            drum_density_corr=0.75, drumless_4k_ratio=0.02,
            consec_jack_ratio=0.65, chord_1k_ratio=0.12, chord_2k_ratio=0.35,
        )
        base.update(kw)
        return OfflineDiagnostics(**base)

    # 1. Clean high-BPM chordjack: v4.0 keeps exact 3 veto keys; v4.2 has 5 keys all 0.0 & high reward
    d_clean = _mk_diag()
    v40 = compute_hard_vetoes(d_clean, chart_cj, cal_40)
    v42 = compute_hard_vetoes(d_clean, chart_cj, cal_42)
    assert set(v40.keys()) == {"active_hole", "stub_ln", "mechanical_loop"}
    assert set(v42.keys()) == {"active_hole", "stub_ln", "mechanical_loop", "fast_vibro", "drumless_4k"}
    assert sum(v42.values()) == 0.0

    r_clean = compute_grpo_reward(chart_cj, d_clean, 0.90, cal_42)
    assert r_clean.p_floor == 0.0
    assert r_clean.r_diff > 0.99
    assert r_clean.r_env > 0.85

    # 2. 07:52 vibro & 22:05 drumless 4K trigger hard vetoes = 1.0 under v4.2
    d_vibro = _mk_diag(fast_vibro_max_streak=12, fast_jack_95_max_streak=12)
    r_vibro = compute_grpo_reward(chart_cj, d_vibro, 0.90, cal_42)
    assert r_vibro.veto_flags["fast_vibro"] == pytest.approx(1.0)
    assert r_vibro.p_floor >= 1.0
    assert r_vibro.r_env < 0.0

    d_4k = _mk_diag(drumless_4k_ratio=0.53)
    r_4k = compute_grpo_reward(chart_cj, d_4k, 0.90, cal_42)
    assert r_4k.veto_flags["drumless_4k"] == pytest.approx(1.0)
    assert r_4k.r_env < 0.0

    # 3. 21:08 climax collapse + 15:13 energy inversion + style collapse sharply reduce v4.2 reward
    d_collapse = _mk_diag(windowed_sr_p10=4.2, drum_density_corr=-0.5, consec_jack_ratio=0.05, chord_1k_ratio=0.80)
    r_collapse = compute_grpo_reward(chart_cj, d_collapse, 0.90, cal_42)
    assert r_collapse.r_diff < 0.70
    assert r_collapse.r_env < r_clean.r_env - 0.20

    # 4. Stream style prompt rewards clean stream and penalizes heavy chordjack
    d_stream_ok = _mk_diag(sunny_sr=8.5, windowed_sr_p10=8.2, consec_jack_ratio=0.08, chord_1k_ratio=0.55, chord_2k_ratio=0.30)
    d_stream_bad = _mk_diag(sunny_sr=8.5, windowed_sr_p10=8.2, consec_jack_ratio=0.70, chord_1k_ratio=0.10, chord_2k_ratio=0.20)
    assert compute_grpo_reward(chart_st, d_stream_ok, 0.85, cal_42).r_env > compute_grpo_reward(chart_st, d_stream_bad, 0.85, cal_42).r_env + 0.05

    # 5. Real-Chart Gate v4.2 calibrates v4.2 thresholds and evaluates all 11 corruption families
    cdir = tmp_path / "gate_v42"
    blobs = cdir / "extra_blobs"
    blobs.mkdir(parents=True)
    song_rows, chart_rows, sidecar_rows, tp_rows = [], [], [], []
    ev_by_split: dict[str, list[tuple]] = {"train": [], "val": []}
    for sp, n_c in (("train", 3), ("val", 2)):
        for i in range(n_c):
            idx_g = i if sp == "train" else i + 50
            sha = f"{idx_g + 200:064x}"
            bpm = 155.0 + i * 5.0
            wav_data, _, _, _ = synth_verse_drop_track(bpm=bpm, n_verse_bars=2, n_drop_bars=2, n_reprise_bars=2)
            wav_path = blobs / f"{sha}.wav"
            pcm16 = np.clip(np.round(wav_data * 32767.0), -32767, 32767).astype(np.int16)
            with std_wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(SR)
                wf.writeframes(pcm16.tobytes())
            dur = float(wav_data.size) / float(SR)
            song_rows.append((sha, "extra_blobs", f"extra_blobs/{sha}.wav", dur))
            cid = f"g42_{sp}_{i}"
            chart_rows.append(
                (
                    cid, sha, f"clg_{idx_g}", f"fpg_{idx_g}", sp, "dan_single", 4, dur, 120, 100, 0.0,
                    8.0, 8.0, 0, f"g{idx_g}.wav", "Hard", False, f"T{idx_g}", f"T{idx_g}", "A", "A", "C", "V",
                    idx_g + 1, idx_g + 1, "lazer",
                )
            )
            sidecar_rows.append((cid, 6.5 + 0.3 * i, [6.5] * 6, "8th", False, 0.0, 0.0, "PURE_RC", ["chordjack"]))
            tp_rows.append((cid, 0, 0.0, 60000.0 / bpm, 4, 1, 0, 80, True, 0))
            for k in range(120):
                t_ms = 200.0 + k * 75.0
                ev_by_split[sp].append((cid, t_ms, t_ms, k % 4, False, 0, 1, 1, 0, 80, None))

    pq.write_table(pa.table(dict(zip(songs_pa_schema().names, zip(*song_rows))), schema=songs_pa_schema()), cdir / "songs.parquet")
    pq.write_table(pa.table(dict(zip(charts_pa_schema().names, zip(*chart_rows))), schema=charts_pa_schema()), cdir / "charts.parquet")
    pq.write_table(pa.table(dict(zip(sidecar_pa_schema().names, zip(*sidecar_rows))), schema=sidecar_pa_schema()), cdir / "sidecar_v4.parquet")
    pq.write_table(pa.table(dict(zip(timing_points_pa_schema().names, zip(*tp_rows))), schema=timing_points_pa_schema()), cdir / "timing_points.parquet")
    for sp, rows_sp in ev_by_split.items():
        pq.write_table(pa.table(dict(zip(events_pa_schema().names, zip(*rows_sp))), schema=events_pa_schema()), cdir / f"events_{sp}.parquet")

    build_audio_sidecar(canonical_dir=cdir, audio_mode="local_ref", splits=("train", "val"), salience_cache_dir=tmp_path / "gcache")
    torch.manual_seed(55)
    c42 = CraftCriticV4(in_channels=25, global_align_dim=32, d_model=32, d_ff=64, cond_dim=16, dilations=(1, 2), dropout=0.0, grad_checkpoint=False).eval()
    ckpt_42 = tmp_path / "gate_c42.pt"
    c42.save_checkpoint(ckpt_42)

    out_cal = tmp_path / "cal_v42.json"
    out_rep = tmp_path / "gate_v42.json"
    rep = run_real_chart_validation_gate(
        canonical_dir=cdir,
        critic_ckpt=ckpt_42,
        v3_manifest=None,
        out_calibration=out_cal,
        out_report=out_rep,
        audio_mode="local_ref",
        salience_cache_dir=tmp_path / "gcache",
        reward_version="v4.2",
        seed=42,
        min_val_positives=2,
        min_v3_pairs=0,
        min_ood_pairs=0,
        device="cpu",
    )
    assert rep["schema_version"] == "v4.0"
    assert rep["reward_version"] == "v4.2"
    assert set(rep["per_corruption_win_rates"].keys()) == set(CORRUPTION_FAMILIES_V42)
    cal_loaded = CalibrationConfig.from_json(out_cal)
    assert cal_loaded.reward_version == "v4.2"
    assert cal_loaded.fast_vibro_p99_streak_75 >= 3
    assert cal_loaded.drumless_4k_p99 >= 0.22
    assert set(LAYER_A_QUANTILE_KEYS_V42).issubset(set(cal_loaded.layer_a_quantiles.keys()))


# ===========================================================================
# Pillar D v4.3 Tests: Diagnostics, 34-ch 13-Family Critic, Gate v4.3, Reward v4.3 & Training
# ===========================================================================


def _mk_rc_eval(starts: list[float], lanes: list[int], bg: BeatGrid):
    return make_eval_chart([(float(s), float(s), int(l), False, 0, 80) for s, l in zip(starts, lanes)], bg)


def test_v43_layer_a_diagnostics_minijack_longjack_boundary_rest_and_tech() -> None:
    from liquid_mania.v4.audio_ssm import compute_audio_ssm, extract_shared_100hz_features
    from liquid_mania.v4.eval.audio_salience import compute_audio_salience
    from liquid_mania.v4.eval.diagnostics import compute_offline_diagnostics
    from liquid_mania.v4.structure import StructureFeatures, StructureSegment
    from liquid_mania.v4.timing.interface import BeatGrid, RedLine

    bg = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=150.0, meter=4)])  # 400 ms/beat, 1600 ms/bar
    wav, _, _, _ = synth_verse_drop_track(bpm=150.0, n_verse_bars=4, n_drop_bars=4, n_reprise_bars=4)
    spec = extract_shared_100hz_features(wav, sample_rate=SR)
    sal = compute_audio_salience(None, sample_rate=SR, spectral=spec)
    dur_s = float(wav.size) / float(SR)
    fps = 8.333
    n_f = int(round(dur_s * fps))
    probs = np.zeros((n_f, 8), dtype=np.float32)
    bprob = np.zeros(n_f, dtype=np.float32)
    t_b1, t_b2 = 4 * 1.6, 8 * 1.6  # exact bar 4 & bar 8 boundaries (6.4s, 12.8s)
    for fi in range(n_f):
        ts = fi / fps
        probs[fi, 1 if (ts < t_b1 or ts >= t_b2) else 3] = 1.0
    bprob[int(round(t_b1 * fps))] = 0.92
    bprob[int(round(t_b2 * fps))] = 0.92
    sf = StructureFeatures(
        duration_sec=dur_s,
        frame_rate_hz=fps,
        section_probs=probs,
        boundary_prob=bprob,
        segments=(
            StructureSegment(0.0, t_b1, "verse"),
            StructureSegment(t_b1, t_b2, "chorus"),
            StructureSegment(t_b2, dur_s, "verse"),
        ),
    )
    ssm = compute_audio_ssm(wav, bg, sample_rate=SR, spectral=spec, structure=sf)

    # Chart A: rapid 95ms minijacks during chorus [6.4..12.8s] + sparse verse + explicit REST on [0..6.4s]
    s_mj, l_mj = [], []
    # Sparse 2 notes in REST [0..6.4s]
    s_mj.extend([1000.0, 4000.0])
    l_mj.extend([0, 3])
    # Dense minijacks in chorus [6.4..12.8s] (dt = 95ms pairs on alternating lanes)
    t_cur = t_b1 * 1000.0
    step_i = 0
    while t_cur < t_b2 * 1000.0 - 100.0:
        ln_base = (step_i // 2) % 4
        s_mj.append(t_cur)
        l_mj.append(ln_base)
        t_cur += 95.0
        step_i += 1
    ch_mj = _mk_rc_eval(s_mj, l_mj, bg)
    ch_mj = replace(ch_mj, section_overrides=({"start_sec": 0.0, "end_sec": t_b1, "mode": "rest"},))
    d_mj = compute_offline_diagnostics(ch_mj, None, audio_ssm=ssm, salience=sal, structure=sf)
    assert d_mj.fast_minijack_ratio >= 0.40
    assert d_mj.structure_boundary_alignment > 0.60
    assert d_mj.rest_section_compliance >= 0.95

    # None structure fallback returns exact 0.5 boundary alignment
    d_none = compute_offline_diagnostics(ch_mj, None, audio_ssm=ssm, salience=sal, structure=None)
    assert d_none.structure_boundary_alignment == 0.5

    # Blasted REST section fails rest_section_compliance
    s_blast = list(s_mj) + [500.0 + 80.0 * k for k in range(60)]
    l_blast = list(l_mj) + [k % 4 for k in range(60)]
    ch_blast = replace(_mk_rc_eval(s_blast, l_blast, bg), section_overrides=({"start_sec": 0.0, "end_sec": t_b1, "mode": "rest"},))
    d_blast = compute_offline_diagnostics(ch_blast, None, audio_ssm=ssm, salience=sal, structure=sf)
    assert d_blast.rest_section_compliance < 0.50

    # Chart B: musical 4-hit longjack runs at 130 ms (> 95 ms, <= 185 ms) -> high longjack_run_ratio, zero vibro!
    s_lj, l_lj = [], []
    t_cur = 1000.0
    for block in range(12):
        ln_b = block % 4
        for hit in range(4):
            s_lj.append(t_cur + hit * 130.0)
            l_lj.append(ln_b)
        t_cur += 700.0
    ch_lj = _mk_rc_eval(s_lj, l_lj, bg)
    d_lj = compute_offline_diagnostics(ch_lj, None, audio_ssm=ssm, salience=sal, structure=sf)
    assert d_lj.longjack_run_ratio >= 0.85
    assert d_lj.fast_vibro_max_streak <= 1


def test_v43_critic_34ch_13_families_and_gate_roundtrip(tmp_path: Path) -> None:
    import wave as std_wave
    import pyarrow as pa
    import pyarrow.parquet as pq

    from liquid_mania.v4.audio_ssm import compute_audio_ssm, extract_shared_100hz_features
    from liquid_mania.v4.dataset.schema import (
        charts_pa_schema,
        events_pa_schema,
        sidecar_pa_schema,
        songs_pa_schema,
        timing_points_pa_schema,
    )
    from liquid_mania.v4.eval.audio_salience import compute_audio_salience
    from liquid_mania.v4.eval.build_audio_sidecar import build_audio_sidecar
    from liquid_mania.v4.eval.critic import (
        CORRUPTION_FAMILIES_V43,
        CRITIC_IN_CHANNELS_V43,
        NUM_STYLE_TOKENS_V43,
        CraftCriticV4,
        _GLOBAL_ALIGN_DIM_V43,
        build_critic_frame_features,
        corrupt_chart,
        expand_critic_to_v43,
    )
    from liquid_mania.v4.eval.schema import CalibrationConfig, LAYER_A_QUANTILE_KEYS_V43
    from liquid_mania.v4.eval.validate_real_charts import run_real_chart_validation_gate
    from liquid_mania.v4.structure import StructureFeatures, StructureSegment
    from liquid_mania.v4.timing.interface import BeatGrid, RedLine

    assert len(CORRUPTION_FAMILIES_V43) == 13
    assert CRITIC_IN_CHANNELS_V43 == 34
    assert _GLOBAL_ALIGN_DIM_V43 == 35

    # Warm-start expand v4.2 -> v4.3 + checkpoint weights_only=True roundtrip
    c42 = CraftCriticV4(in_channels=25, global_align_dim=32, d_model=32, d_ff=64, cond_dim=16, dilations=(1, 2), dropout=0.0, grad_checkpoint=False)
    c43 = CraftCriticV4(
        in_channels=34,
        global_align_dim=35,
        num_style_tokens=NUM_STYLE_TOKENS_V43,
        style_vocab_version="v4.3",
        d_model=32,
        d_ff=64,
        cond_dim=16,
        dilations=(1, 2),
        dropout=0.0,
        grad_checkpoint=False,
    )
    c43.load_state_dict(expand_critic_to_v43(c42.state_dict()), strict=True)
    ck43 = tmp_path / "critic_v43.pt"
    c43.save_checkpoint(ck43)
    c43_reloaded = CraftCriticV4.from_checkpoint(ck43, device="cpu", weights_only=True)
    assert c43_reloaded.in_channels == 34
    assert c43_reloaded.global_align_dim == 35
    assert c43_reloaded.style_vocab_version == "v4.3"
    assert c43_reloaded.num_style_tokens == NUM_STYLE_TOKENS_V43

    # Verify all 13 corruption families produce collision-free charts & valid 34-ch features
    bg = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=160.0, meter=4)])
    wav, _, _, _ = synth_verse_drop_track(bpm=160.0, n_verse_bars=4, n_drop_bars=4, n_reprise_bars=4)
    spec = extract_shared_100hz_features(wav, sample_rate=SR)
    sal = compute_audio_salience(None, sample_rate=SR, spectral=spec)
    dur_s = float(wav.size) / float(SR)
    n_f = int(round(dur_s * 8.333))
    probs = np.zeros((n_f, 8), dtype=np.float32)
    probs[: n_f // 2, 1] = 1.0
    probs[n_f // 2 :, 3] = 1.0
    bprob = np.zeros(n_f, dtype=np.float32)
    bprob[n_f // 2] = 0.90
    sf = StructureFeatures(
        duration_sec=dur_s,
        frame_rate_hz=8.333,
        section_probs=probs,
        boundary_prob=bprob,
        segments=(StructureSegment(0.0, dur_s / 2.0, "verse"), StructureSegment(dur_s / 2.0, dur_s, "chorus")),
    )
    ssm = compute_audio_ssm(wav, bg, sample_rate=SR, spectral=spec, structure=sf)
    s_base = [500.0 + 100.0 * k for k in range(140)]
    l_base = [k % 4 for k in range(140)]
    ch = replace(
        _mk_rc_eval(s_base, l_base, bg),
        style_major="stream",
        style_subtype="rolls",
        style_tech=True,
        style_tags=("major:stream", "sub:rolls", "style:tech"),
    )
    feat34 = build_critic_frame_features(ch, sal, ssm, structure=sf, in_channels=34)
    assert feat34.shape[1] == 34
    assert float(feat34[:, 25:33].sum()) > 0.0
    score_v = c43_reloaded.score(ch, sal, ssm, structure=sf)
    assert 0.0 <= score_v <= 1.0

    rng = np.random.default_rng(43)
    for fam in CORRUPTION_FAMILIES_V43:
        cor = corrupt_chart(
            fam,
            ch,
            sal,
            ssm,
            rng=rng,
            cluster_id="cl_0",
            wrong_song_pool=[{"cluster_id": "cl_1", "salience": sal, "audio_ssm": ssm, "beat_grid": bg}],
            structure=sf,
            style_vocab_version="v4.3",
        )
        _assert_collision_free_chart(cor.chart)
        if fam == "style_minijack_collapse":
            # Anti-shortcut invariant: preserves s_pos == s_neg identically and collapses pure 1K stream flow!
            assert cor.chart.effective_style_tokens == ch.effective_style_tokens
            assert cor.meta.get("collapsed_all_patterns") is True
            assert cor.disable_dropout_slot == "style"

    # Full Gate v4.3 run on synthetic canonical corpus with structure_dir
    cdir = tmp_path / "canon_v43"
    blobs = cdir / "extra_blobs"
    sf_dir = tmp_path / "sf_v43"
    blobs.mkdir(parents=True)
    sf_dir.mkdir(parents=True)
    song_rows, chart_rows, sidecar_rows, tp_rows = [], [], [], []
    ev_by_split: dict[str, list[tuple]] = {"train": [], "val": []}
    for sp, n_c in (("train", 4), ("val", 2)):
        for i in range(n_c):
            idx_g = i if sp == "train" else i + 50
            sha = f"{idx_g + 430:064x}"
            bpm = 155.0 + i * 5.0
            w_d, _, _, _ = synth_verse_drop_track(bpm=bpm, n_verse_bars=3, n_drop_bars=3, n_reprise_bars=3)
            wav_path = blobs / f"{sha}.wav"
            pcm16 = np.clip(np.round(w_d * 32767.0), -32767, 32767).astype(np.int16)
            with std_wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(SR)
                wf.writeframes(pcm16.tobytes())
            d_s = float(w_d.size) / float(SR)
            # Save matching StructureFeatures .npz
            nf_i = int(round(d_s * 8.333))
            pr_i = np.zeros((nf_i, 8), dtype=np.float32)
            pr_i[: nf_i // 2, 1] = 1.0
            pr_i[nf_i // 2 :, 3] = 1.0
            bp_i = np.zeros(nf_i, dtype=np.float32)
            bp_i[nf_i // 2] = 0.88
            StructureFeatures(
                duration_sec=d_s,
                frame_rate_hz=8.333,
                section_probs=pr_i,
                boundary_prob=bp_i,
                segments=(StructureSegment(0.0, d_s / 2.0, "verse"), StructureSegment(d_s / 2.0, d_s, "chorus")),
            ).save_npz(sf_dir / sha[:2] / f"{sha}.npz")

            song_rows.append((sha, "extra_blobs", f"extra_blobs/{sha}.wav", d_s))
            cid = f"g43_{sp}_{i}"
            chart_rows.append(
                (
                    cid, sha, f"clg_{idx_g}", f"fpg_{idx_g}", sp, "dan_single", 4, d_s, 140, 120, 0.0,
                    8.0, 8.0, 0, f"g{idx_g}.wav", "Hard", False, f"T{idx_g}", f"T{idx_g}", "A", "A", "C", "V",
                    idx_g + 1, idx_g + 1, "lazer",
                )
            )
            sidecar_rows.append((cid, 6.5 + 0.3 * i, [6.5] * 6, "8th", False, 0.0, 0.0, "PURE_RC", ["chordjack"]))
            tp_rows.append((cid, 0, 0.0, 60000.0 / bpm, 4, 1, 0, 80, True, 0))
            for k in range(140):
                t_ms = 200.0 + k * 85.0
                ev_by_split[sp].append((cid, t_ms, t_ms, k % 4, False, 0, 1, 1, 0, 80, None))

    pq.write_table(pa.table(dict(zip(songs_pa_schema().names, zip(*song_rows))), schema=songs_pa_schema()), cdir / "songs.parquet")
    pq.write_table(pa.table(dict(zip(charts_pa_schema().names, zip(*chart_rows))), schema=charts_pa_schema()), cdir / "charts.parquet")
    pq.write_table(pa.table(dict(zip(sidecar_pa_schema().names, zip(*sidecar_rows))), schema=sidecar_pa_schema()), cdir / "sidecar_v4.parquet")
    pq.write_table(pa.table(dict(zip(timing_points_pa_schema().names, zip(*tp_rows))), schema=timing_points_pa_schema()), cdir / "timing_points.parquet")
    for sp, rows_sp in ev_by_split.items():
        pq.write_table(pa.table(dict(zip(events_pa_schema().names, zip(*rows_sp))), schema=events_pa_schema()), cdir / f"events_{sp}.parquet")

    build_audio_sidecar(canonical_dir=cdir, audio_mode="local_ref", splits=("train", "val"), salience_cache_dir=tmp_path / "gcache43")
    out_cal = tmp_path / "cal_v43.json"
    out_rep = tmp_path / "gate_v43.json"
    rep = run_real_chart_validation_gate(
        canonical_dir=cdir,
        critic_ckpt=ck43,
        v3_manifest=None,
        out_calibration=out_cal,
        out_report=out_rep,
        audio_mode="local_ref",
        salience_cache_dir=tmp_path / "gcache43",
        structure_dir=sf_dir,
        reward_version="v4.3",
        seed=43,
        min_val_positives=2,
        min_v3_pairs=0,
        min_ood_pairs=0,
        device="cpu",
    )
    assert rep["reward_version"] == "v4.3"
    assert set(rep["per_corruption_win_rates"].keys()) == set(CORRUPTION_FAMILIES_V43)
    cal43 = CalibrationConfig.from_json(out_cal)
    assert cal43.reward_version == "v4.3"
    assert set(LAYER_A_QUANTILE_KEYS_V43).issubset(set(cal43.layer_a_quantiles.keys()))
    assert cal43.train_mj_p25 >= 0.05 and cal43.train_lj_p25 >= 0.04 and cal43.train_tech_p25 >= 0.30


def test_v43_grpo_reward_all_majors_subtypes_orthogonal_tech_and_rest() -> None:
    from liquid_mania.v4.eval.grpo_reward import compute_grpo_reward
    from liquid_mania.v4.eval.schema import CalibrationConfig
    from liquid_mania.v4.timing.interface import BeatGrid, RedLine

    cal43 = replace(_sample_calibration(), reward_version="v4.3", train_mj_p25=0.10, train_lj_p25=0.08, train_tech_p25=0.40)
    bg = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=160.0, meter=4)])
    base_ch = _mk_rc_eval([100.0, 200.0, 300.0], [0, 1, 2], bg)

    # 1) Stream vs Jacks distinction
    d_stream = replace(_make_diag(sunny_sr=7.0), active_consec_jack_ratio=0.05, active_chord_1k_ratio=0.85, active_fast_minijack_ratio=0.02, tech_complexity_score=0.20, structure_boundary_alignment=0.80)
    d_mj_tech = replace(_make_diag(sunny_sr=7.0), active_consec_jack_ratio=0.42, active_chord_1k_ratio=0.35, active_fast_minijack_ratio=0.14, minijack_spacing_ok=0.70, tech_complexity_score=0.55, structure_boundary_alignment=0.80)
    d_mj_plain = replace(d_mj_tech, tech_complexity_score=0.15)
    d_lj = replace(_make_diag(sunny_sr=7.0), active_consec_jack_ratio=0.40, active_longjack_run_ratio=0.12, fast_vibro_max_streak=1, fast_jack_95_max_streak=2)
    d_hs = replace(_make_diag(sunny_sr=7.0), active_consec_jack_ratio=0.20, active_chord_2k_ratio=0.32, active_chord_3k_plus_ratio=0.18)

    r_st_ok = compute_grpo_reward(replace(base_ch, target_sunny_sr=7.0, style_major="stream", style_subtype="rolls"), d_stream, 0.90, cal43)
    r_st_bad = compute_grpo_reward(replace(base_ch, target_sunny_sr=7.0, style_major="stream", style_subtype="rolls"), d_mj_tech, 0.90, cal43)
    assert r_st_ok.r_style > r_st_bad.r_style + 0.40

    # 2) Orthogonal +tech: complex minijacks beats plain minijacks AND beats stream when jacks/minijacks+tech requested!
    r_mjt_ok = compute_grpo_reward(replace(base_ch, target_sunny_sr=7.0, style_major="jacks", style_subtype="minijacks", style_tech=True), d_mj_tech, 0.90, cal43)
    r_mjt_plain = compute_grpo_reward(replace(base_ch, target_sunny_sr=7.0, style_major="jacks", style_subtype="minijacks", style_tech=True), d_mj_plain, 0.90, cal43)
    r_mjt_stream = compute_grpo_reward(replace(base_ch, target_sunny_sr=7.0, style_major="jacks", style_subtype="minijacks", style_tech=True), d_stream, 0.90, cal43)
    assert r_mjt_ok.r_style > r_mjt_plain.r_style + 0.15
    assert r_mjt_ok.r_style > r_mjt_stream.r_style + 0.35

    # 3) Longjacks rewarded with zero vibro veto; Handstream rewarded on 2K+3K
    r_lj = compute_grpo_reward(replace(base_ch, target_sunny_sr=7.0, style_major="jacks", style_subtype="longjacks"), d_lj, 0.90, cal43)
    assert r_lj.r_style >= 0.95 and r_lj.veto_flags["fast_vibro"] == 0.0
    r_hs = compute_grpo_reward(replace(base_ch, target_sunny_sr=7.0, style_major="chordstream", style_subtype="handstream"), d_hs, 0.90, cal43)
    assert r_hs.r_style >= 0.95

    # 4) Explicit REST section compliance penalty
    ch_rest = replace(base_ch, target_sunny_sr=7.0, section_overrides=({"start_sec": 0.0, "end_sec": 10.0, "mode": "rest"},))
    r_rest_ok = compute_grpo_reward(ch_rest, replace(d_stream, rest_section_compliance=1.0), 0.90, cal43)
    r_rest_bad = compute_grpo_reward(ch_rest, replace(d_stream, rest_section_compliance=0.1), 0.90, cal43)
    assert r_rest_ok.r_style > r_rest_bad.r_style + 0.80


def test_v43_rare_combo_weights_configs_and_grpo_section_replay_parity() -> None:
    import yaml
    from liquid_mania.v4.audio_ssm import compute_audio_ssm
    from liquid_mania.v4.model.cochlear_async import extract_cochlear_events
    from liquid_mania.v4.model.liquid_v4_net import LiquidManiaV4Net, V4ModelConfig
    from liquid_mania.v4.structure import evaluate_structure_at_events
    from liquid_mania.v4.timing.interface import BeatGrid, RedLine
    from liquid_mania.v4.training.dataset import V4ChartMeta, compute_v4_sampling_weights
    from liquid_mania.v4.training.trainer_grpo import collate_grpo_trajectories, evaluate_grpo_policy_and_kl

    # 1) Validate all 3 v4.3 YAML configs parse cleanly
    c_crit = yaml.safe_load(Path("configs/v4/critic_v4_3.yaml").read_text(encoding="utf-8"))
    c_sft = yaml.safe_load(Path("configs/v4/train_v4_3_sft.yaml").read_text(encoding="utf-8"))
    c_grpo = yaml.safe_load(Path("configs/v4/train_v4_3_grpo.yaml").read_text(encoding="utf-8"))
    assert c_crit["critic_version"] == "v4.3" and c_crit["in_channels"] == 34 and c_crit["global_align_dim"] == 35
    m_cfg = V4ModelConfig(**c_sft["model"])
    assert m_cfg.frontend_version == "v4.3" and m_cfg.acoustic_dim == 366 and m_cfg.has_section_channel is True
    assert c_grpo["grpo"]["total_steps"] == 80 and c_grpo["data"]["rare_combo_boost"] is True

    # 2) Rare-combo oversampling boosts jacks/minijacks+tech & handstream+tech while obeying cap=3.5
    metas = []
    for i in range(40):
        is_rare = i < 4
        metas.append(
            V4ChartMeta(
                chart_id=f"rc_{i}",
                audio_sha256=f"{i:064x}",
                cluster_id=f"cl_{i}",
                split="train",
                source_tier="graveyard",
                note_count=500,
                grouped_rows_1ms=300,
                duration_sec=100.0,
                audio_filename="a.mp3",
                has_nontrivial_hitsounds=False,
                chart_mode_v4="PURE_RC",
                is_vibro_spam=False,
                sunny_sr=6.5,
                sunny_sr_rates=(6.5,) * 6,
                dan_tier=None,
                tags=(),
                style_major="chordstream" if is_rare else "jacks",
                style_subtype="handstream" if is_rare else "chordjacks",
                style_tech=is_rare,
            )
        )
    w_base = compute_v4_sampling_weights(metas, rare_combo_boost=False, max_oversample_cap=3.5)
    w_boost = compute_v4_sampling_weights(metas, rare_combo_boost=True, max_oversample_cap=3.5)
    assert float(w_boost[:4].mean()) > float(w_base[:4].mean()) * 2.0
    assert float(w_boost.max()) <= 3.5 / len(metas) + 1e-6

    # 3) GRPO collate_grpo_trajectories + evaluate_grpo_policy_and_kl exact fp32 parity with step_section_ids
    torch.manual_seed(433)
    cfg = V4ModelConfig(
        trigger_variant="A3",
        demucs_variant="D0",
        frontend_version="v4.3",
        d_model=64,
        enc_layers=2,
        dec_layers=2,
        d_ff=128,
        n_heads=4,
        d_ptr=32,
        d_z=16,
        q_chunk_size=16,
    )
    pol = LiquidManiaV4Net(cfg).eval()
    wav = synth_click_train([300.0 * i for i in range(1, 18)], duration_sec=6.0)
    bg = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=150.0, meter=4)])
    coch = extract_cochlear_events(wav, cfg.to_frontend_config())
    u_full = np.concatenate([coch.acoustic_u, evaluate_structure_at_events(None, coch.times_ms, bg)], axis=1)
    beats_np = bg.ms_to_beat(coch.times_ms).astype(np.float64)
    ssm = compute_audio_ssm(wav, bg, sample_rate=SR)
    overrides = (
        {"start_sec": 0.0, "end_sec": 2.5, "mode": "rest"},
        {"start_sec": 2.5, "end_sec": 6.0, "mode": "style", "major": "jacks", "subtype": "minijacks", "tech": True},
    )
    with torch.no_grad():
        enc_out = pol.encode(
            torch.from_numpy(u_full).unsqueeze(0),
            torch.from_numpy(coch.times_ms).unsqueeze(0),
            torch.from_numpy(beats_np).unsqueeze(0),
            torch.tensor([coch.times_ms.size], dtype=torch.long),
        )
        trajs = pol.rollout_from_encoded(
            enc_out=enc_out,
            times_ms_np=coch.times_ms,
            beats_np=beats_np,
            t_song_ms=coch.duration_ms,
            beat_grid=bg,
            audio_ssm=ssm,
            diff_token="sunny:6.50",
            rc_ln_mode="pure_rice",
            style_major="jacks",
            style_subtype="minijacks",
            style_tech=True,
            section_overrides=overrides,
            num_rollouts=2,
            temperature=0.9,
            max_steps=30,
            use_cuda_graphs=False,
        )
        batch = collate_grpo_trajectories(
            trajs,
            times_ms_np=coch.times_ms,
            beats_np=beats_np,
            beat_grid=bg,
            audio_ssm=ssm,
            prefix_vocab=pol.prefix_vocab,
            diff_token="sunny:6.50",
            rc_ln_mode="pure_rice",
            style_major="jacks",
            style_subtype="minijacks",
            style_tech=True,
            q_chunk_size=cfg.q_chunk_size,
            w_look_ms=cfg.w_look_sec * 1000.0,
        )
        assert "step_section_ids" in batch
        ev = evaluate_grpo_policy_and_kl(
            pol.decoder,
            pol.decoder,
            enc_out.expand(2, -1, -1),
            batch,
            temperature=0.9,
        )
        is_note = batch["step_type"] == 1
        max_chord_diff = float((ev["logp_chord"][is_note] - batch["old_logp_chord"][is_note]).abs().max().item())
        assert max_chord_diff < 1e-4, f"GRPO section replay parity drift: {max_chord_diff}"


def test_v43_review_regressions_section_json_acoustic_bnd_rest_gap_wrong_sf_and_dropout(tmp_path: Path) -> None:
    """Regression tests for Pillar D code-review blockers & warnings."""
    import json
    import pyarrow as pa
    import pyarrow.parquet as pq

    from liquid_mania.v4.audio_ssm import compute_audio_ssm, extract_shared_100hz_features
    from liquid_mania.v4.dataset.build_structure_cache import section_labels_v43_pa_schema
    from liquid_mania.v4.eval.audio_salience import compute_audio_salience
    from liquid_mania.v4.eval.critic import (
        STYLE_TO_IDX_V43,
        _V43_MAJOR_IDS,
        _V43_SUB_IDS,
        _apply_hierarchical_style_dropout_v43,
        corrupt_chart,
    )
    from liquid_mania.v4.eval.diagnostics import compute_offline_diagnostics
    from liquid_mania.v4.eval.grpo_reward import compute_grpo_reward
    from liquid_mania.v4.structure import StructureFeatures, StructureSegment
    from liquid_mania.v4.timing.interface import BeatGrid, RedLine
    from liquid_mania.v4.training.dataset import load_section_labels_map

    # 1) Blocker #1: section_labels_v4_3.parquet canonical sections_json roundtrip
    sec_payload = [
        {"start_sec": 0.0, "end_sec": 8.0, "sf_label": "intro", "mode": "rest", "major": None, "subtype": None, "tech": False},
        {"start_sec": 8.0, "end_sec": 24.0, "sf_label": "chorus", "mode": "style", "major": "jacks", "subtype": "minijacks", "tech": True},
    ]
    tbl = pa.Table.from_pylist(
        [
            {
                "chart_id": "chart_json_1",
                "audio_sha256": "a" * 64,
                "n_sections": 2,
                "n_rest": 1,
                "n_edm_subsplit": 0,
                "sections_json": json.dumps(sec_payload),
            }
        ],
        schema=section_labels_v43_pa_schema(),
    )
    pq.write_table(tbl, tmp_path / "section_labels_v4_3.parquet")
    sec_map = load_section_labels_map(tmp_path)
    assert "chart_json_1" in sec_map and len(sec_map["chart_json_1"]) == 2
    assert sec_map["chart_json_1"][0]["mode"] == "rest"
    assert sec_map["chart_json_1"][1]["major"] == "jacks"
    assert sec_map["chart_json_1"][1]["subtype"] == "minijacks"
    assert sec_map["chart_json_1"][1]["tech"] is True

    # 2) Blocker #4 & Warning #1: hallucinated SF boundary on flat audio -> 0.5; explicit <SEC_REST> masks active_hole
    bg = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=150.0, meter=4)])  # 1600 ms/bar
    bar_wav = synth_bar_pattern(1.6, sr=SR, base_freq=220.0, noise_seed=11, noise_gain=0.04, amp=0.5)
    flat_wav = np.tile(bar_wav, 12).astype(np.float32)  # 19.2 s identical bars (zero acoustic boundary!)
    spec_flat = extract_shared_100hz_features(flat_wav, sample_rate=SR)
    sal_flat = compute_audio_salience(None, sample_rate=SR, spectral=spec_flat)
    dur_s = float(flat_wav.size) / float(SR)
    n_f = int(round(dur_s * 8.333))
    probs_flat = np.zeros((n_f, 8), dtype=np.float32)
    probs_flat[: n_f // 2, 1] = 1.0
    probs_flat[n_f // 2 :, 3] = 1.0
    bprob_flat = np.zeros(n_f, dtype=np.float32)
    bprob_flat[n_f // 2] = 0.95  # high-confidence hallucinated boundary on flat audio!
    sf_flat = StructureFeatures(
        duration_sec=dur_s,
        frame_rate_hz=8.333,
        section_probs=probs_flat,
        boundary_prob=bprob_flat,
        segments=(StructureSegment(0.0, dur_s / 2.0, "verse"), StructureSegment(dur_s / 2.0, dur_s, "chorus")),
    )
    ssm_flat = compute_audio_ssm(flat_wav, bg, sample_rate=SR, spectral=spec_flat, structure=sf_flat)
    # Leave a big 8-second rest [3.2..11.2s] over loud music, marked explicitly as <SEC_REST>
    s_rest = [400.0 + 200.0 * k for k in range(12)] + [11600.0 + 200.0 * k for k in range(32)]
    l_rest = [k % 4 for k in range(len(s_rest))]
    ch_no_ov = _mk_rc_eval(s_rest, l_rest, bg)
    ch_rest_ov = replace(ch_no_ov, section_overrides=({"start_sec": 3.0, "end_sec": 11.4, "mode": "rest"},))
    d_no_ov = compute_offline_diagnostics(ch_no_ov, None, audio_ssm=ssm_flat, salience=sal_flat, structure=sf_flat)
    d_rest_ov = compute_offline_diagnostics(ch_rest_ov, None, audio_ssm=ssm_flat, salience=sal_flat, structure=sf_flat)
    assert d_no_ov.structure_boundary_alignment == pytest.approx(0.5, abs=1e-6)
    assert d_no_ov.max_active_gap_beats >= 15.0
    assert d_rest_ov.max_active_gap_beats < 3.0

    # 3) Anti-shortcut invariant: style_minijack_collapse preserves exact s_pos == s_neg style tokens
    #    (never mutates neg to major:jacks/sub:minijacks on non-minijack charts, preventing anti-jacks prior bias!)
    s_inc = []
    l_inc = []
    for k in range(160):
        t_k = 400.0 + 100.0 * k
        s_inc.append(t_k)
        l_inc.append(0 if (k in (10, 11, 20, 21, 30, 31, 40, 41, 50, 51, 60, 61, 70, 71, 80, 81, 90, 91, 100, 101)) else (k % 4))
    ch_stream = replace(_mk_rc_eval(s_inc, l_inc, bg), style_major="stream", style_subtype="rolls", style_tech=False)
    cor_mj = corrupt_chart(
        "style_minijack_collapse",
        ch_stream,
        sal_flat,
        ssm_flat,
        rng=np.random.default_rng(7),
        style_vocab_version="v4.3",
    )
    assert cor_mj.meta["collapsed_all_patterns"] is True
    assert cor_mj.disable_dropout_slot == "style"
    assert cor_mj.chart.effective_style_tokens == ch_stream.effective_style_tokens
    assert cor_mj.chart.style_major == "stream" and cor_mj.chart.style_subtype == "rolls"

    # Also verify boundary_lag_smear stays strictly on-beat (zero one-sided +45ms off-grid timing bias!)
    cor_bls = corrupt_chart(
        "boundary_lag_smear",
        ch_stream,
        sal_flat,
        ssm_flat,
        rng=np.random.default_rng(13),
        structure=sf_flat,
        style_vocab_version="v4.3",
    )
    rem_ms = np.mod(cor_bls.chart.start_ms - 400.0, 100.0)
    off_grid_ms = np.minimum(rem_ms, 100.0 - rem_ms)
    assert float(np.max(off_grid_ms)) < 1.0, f"boundary_lag_smear introduced off-grid lag: {np.max(off_grid_ms):.2f} ms"

    # 4) Blocker #5: wrong_song swaps Song B StructureFeatures (consistent with Audio B)
    sf_b = StructureFeatures(
        duration_sec=dur_s,
        frame_rate_hz=8.333,
        section_probs=np.eye(8, dtype=np.float32)[np.full(n_f, 5)],
        boundary_prob=np.zeros(n_f, dtype=np.float32),
        segments=(StructureSegment(0.0, dur_s, "inst"),),
    )
    cor_ws = corrupt_chart(
        "wrong_song",
        ch_stream,
        sal_flat,
        ssm_flat,
        rng=np.random.default_rng(11),
        cluster_id="cl_A",
        wrong_song_pool=[
            {"cluster_id": "cl_B", "salience": sal_flat, "audio_ssm": ssm_flat, "beat_grid": bg, "structure": sf_b}
        ],
        structure=sf_flat,
        style_vocab_version="v4.3",
    )
    assert cor_ws.structure is not None
    assert float(cor_ws.structure.section_probs[:, 5].mean()) > 0.99

    # 5) Warning #2: hierarchical v4.3 Critic style dropout NEVER emits orphan sub:* without major:*
    rng_d = np.random.default_rng(43)
    full_ids = [
        STYLE_TO_IDX_V43["major:jacks"],
        STYLE_TO_IDX_V43["sub:minijacks"],
        STYLE_TO_IDX_V43["style:tech"],
    ]
    seen_standalone_tech = False
    for _ in range(250):
        out_ids = _apply_hierarchical_style_dropout_v43(full_ids, rng_d)
        has_sub = any(t in _V43_SUB_IDS for t in out_ids)
        has_maj = any(t in _V43_MAJOR_IDS for t in out_ids)
        assert not (has_sub and not has_maj), f"Orphan subtype emitted: {out_ids}"
        if out_ids == [STYLE_TO_IDX_V43["style:tech"]]:
            seen_standalone_tech = True
    assert seen_standalone_tech

    # 6) Nit #4: standalone style_tech=True (style_major=None) rewards tech complexity in v4.3 GRPO reward
    cal43 = replace(_sample_calibration(), reward_version="v4.3", train_mj_p25=0.10, train_lj_p25=0.08, train_tech_p25=0.40)
    ch_tech_only = replace(ch_stream, style_major=None, style_subtype=None, style_tech=True, style_tags=())
    d_base = compute_offline_diagnostics(ch_tech_only, None, audio_ssm=ssm_flat, salience=sal_flat, structure=sf_flat)
    d_lo_tech = replace(d_base, tech_complexity_score=0.15)
    d_hi_tech = replace(d_base, tech_complexity_score=0.75)
    r_lo = compute_grpo_reward(ch_tech_only, d_lo_tech, 0.85, cal43, has_active_audio=True)
    r_hi = compute_grpo_reward(ch_tech_only, d_hi_tech, 0.85, cal43, has_active_audio=True)
    assert r_hi.r_style > r_lo.r_style + 0.25


def test_v43_condition_mismatch_respects_chart_geometry_and_raw_mma() -> None:
    """v4.3 condition_mismatch enforces MMA/geometry absence, symmetric subtype cardinality, edge-case safety & v4.3 field forwarding."""
    from liquid_mania.v4.audio_ssm import compute_audio_ssm, extract_shared_100hz_features
    from liquid_mania.v4.eval.audio_salience import compute_audio_salience
    from liquid_mania.v4.eval.critic import (
        _rebuild_chart,
        apply_symmetric_beatgrid_jitter,
        corrupt_chart,
    )
    from liquid_mania.v4.eval.schema import EvalChart

    dur_s = 16.0
    bg = BeatGrid([RedLine(time_ms=0.0, bpm=150.0, meter=4)])
    t = np.arange(int(dur_s * SR), dtype=np.float64) / float(SR)
    wav = (0.20 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    spec = extract_shared_100hz_features(wav, sample_rate=SR)
    sal = compute_audio_salience(None, sample_rate=SR, spectral=spec)
    ssm = compute_audio_ssm(None, bg, sample_rate=SR, spectral=spec)

    def _mk_chart(
        s_list: list[float],
        l_list: list[int],
        *,
        major: str | None,
        subtype: str | None,
        tech: bool = False,
        section_overrides: tuple[dict[str, Any], ...] = (),
    ) -> EvalChart:
        return EvalChart(
            start_ms=np.asarray(s_list, dtype=np.float64),
            end_ms=np.asarray(s_list, dtype=np.float64),
            lane=np.asarray(l_list, dtype=np.int64),
            is_ln=np.zeros(len(s_list), dtype=bool),
            hitsound=np.zeros(len(s_list), dtype=np.int64),
            volume=np.full(len(s_list), 80, dtype=np.int64),
            beat_grid=bg,
            target_sunny_sr=6.0,
            style_major=major,
            style_subtype=subtype,
            style_tech=tech,
            section_overrides=section_overrides,
        )

    # 1) Borderline stream-like chart labeled "jacks" (jack_frac < 0.18):
    #    must fall back strictly to difficulty mismatch ("diff") on geometry-only path and preserve style_tech!
    s_border = [400.0 + 100.0 * k for k in range(120)]
    l_border = [k % 4 for k in range(120)]
    l_border[11] = l_border[10]
    l_border[41] = l_border[40]
    ch_border_jacks = _mk_chart(s_border, l_border, major="jacks", subtype="minijacks", tech=True)
    for seed_i in range(40):
        cor = corrupt_chart(
            "condition_mismatch",
            ch_border_jacks,
            sal,
            ssm,
            rng=np.random.default_rng(100 + seed_i),
            style_vocab_version="v4.3",
        )
        assert cor.meta.get("corrupted_slot") == "diff", (
            f"Ambiguous stream-like jacks chart should fall back to diff, got: {cor.meta}"
        )
        assert cor.chart.style_tech is True

    # 2) Pure dense chordjack chart (chord_frac=1.0, jack_frac=1.0):
    #    geometry-only swaps strictly to "stream" with symmetric subtype cardinality (2 tokens -> 2 tokens, 1 -> 1)!
    s_cj: list[float] = []
    l_cj: list[int] = []
    for k in range(80):
        tk = 400.0 + 150.0 * k
        lanes = (0, 1) if (k % 2 == 0) else (0, 2, 3)
        for ln in lanes:
            s_cj.append(tk)
            l_cj.append(ln)
    ch_pure_cj = _mk_chart(s_cj, l_cj, major="jacks", subtype="chordjacks", tech=False)
    saw_stream_swap = False
    for seed_i in range(40):
        cor = corrupt_chart(
            "condition_mismatch",
            ch_pure_cj,
            sal,
            ssm,
            rng=np.random.default_rng(200 + seed_i),
            style_vocab_version="v4.3",
        )
        assert cor.chart.style_tech is False
        if cor.meta.get("corrupted_slot") == "style":
            assert cor.meta.get("new_major") == "stream"
            assert cor.chart.style_subtype is not None, "Matched subtype cardinality violated (dropped sub!)"
            saw_stream_swap = True
    assert saw_stream_swap

    # Subtype=None -> negative must ALSO keep style_subtype=None (matched 1-token cardinality!)
    ch_pure_cj_nosub = _mk_chart(s_cj, l_cj, major="jacks", subtype=None, tech=False)
    saw_nosub_style = False
    for seed_i in range(40):
        cor = corrupt_chart(
            "condition_mismatch",
            ch_pure_cj_nosub,
            sal,
            ssm,
            rng=np.random.default_rng(250 + seed_i),
            style_vocab_version="v4.3",
        )
        if cor.meta.get("corrupted_slot") == "style":
            assert cor.chart.style_subtype is None
            saw_nosub_style = True
    assert saw_nosub_style

    # 3) Pure stream and pure chordstream charts receive real style swaps on geometry + raw_mma paths!
    s_str = [400.0 + 100.0 * k for k in range(120)]
    l_str = [k % 4 for k in range(120)]
    ch_pure_stream = _mk_chart(s_str, l_str, major="stream", subtype="rolls", tech=False)
    saw_stream_neg_majors: set[str] = set()
    for seed_i in range(60):
        cor = corrupt_chart(
            "condition_mismatch",
            ch_pure_stream,
            sal,
            ssm,
            rng=np.random.default_rng(300 + seed_i),
            tag_frequencies={"major:jacks": 3000.0, "major:chordstream": 2000.0, "major:stream": 1000.0},
            style_vocab_version="v4.3",
        )
        if cor.meta.get("corrupted_slot") == "style":
            saw_stream_neg_majors.add(str(cor.meta["new_major"]))
            assert cor.chart.style_subtype is not None
    assert saw_stream_neg_majors == {"chordstream", "jacks"}

    # Pure jumpstream (chordstream: 50% alternating 2-note jumps, 0% jacks): swaps cleanly to stream or jacks
    s_js: list[float] = []
    l_js: list[int] = []
    for k in range(100):
        tk = 400.0 + 100.0 * k
        lanes = (0, 2) if (k % 2 == 0) else (1, 3)
        for ln in lanes:
            s_js.append(tk)
            l_js.append(ln)
    ch_pure_cs = _mk_chart(s_js, l_js, major="chordstream", subtype="jumpstream", tech=False)
    saw_cs_neg_majors: set[str] = set()
    for seed_i in range(60):
        cor = corrupt_chart(
            "condition_mismatch",
            ch_pure_cs,
            sal,
            ssm,
            rng=np.random.default_rng(350 + seed_i),
            style_vocab_version="v4.3",
        )
        if cor.meta.get("corrupted_slot") == "style":
            saw_cs_neg_majors.add(str(cor.meta["new_major"]))
            assert cor.chart.style_subtype is not None
    assert saw_cs_neg_majors == {"stream", "jacks"}

    # 4) Partial raw_mma checks: minority MMA keys (Split Trill, Gluts, Longjacks, Trills) block their majors!
    for seed_i in range(25):
        cor_mma = corrupt_chart(
            "condition_mismatch",
            ch_pure_cj,
            sal,
            ssm,
            rng=np.random.default_rng(400 + seed_i),
            raw_mma={"subtype_20d": {"Trills": 0.12, "Split Trill": 0.15}},
            style_vocab_version="v4.3",
        )
        assert cor_mma.meta.get("corrupted_slot") == "diff"

    for seed_i in range(25):
        cor_lj = corrupt_chart(
            "condition_mismatch",
            ch_pure_stream,
            sal,
            ssm,
            rng=np.random.default_rng(430 + seed_i),
            raw_mma={"subtype_20d": {"Longjacks": 0.10, "Split Trill": 0.08}},
            style_vocab_version="v4.3",
        )
        assert cor_lj.meta.get("corrupted_slot") == "diff"

    # 5) Edge cases: empty chart, 1-note chart, NaN/negative-lane resilience, style_major=None -> diff fallback, zero crash!
    for ch_edge in (
        _mk_chart([], [], major="jacks", subtype="chordjacks"),
        _mk_chart([500.0], [0], major="stream", subtype="rolls"),
        _mk_chart([float("nan"), -10.0, 500.0], [-1, 5, 2], major="jacks", subtype="minijacks"),
        _mk_chart(s_cj, l_cj, major=None, subtype=None, tech=True),
    ):
        for seed_i in range(10):
            cor_e = corrupt_chart(
                "condition_mismatch",
                ch_edge,
                sal,
                ssm,
                rng=np.random.default_rng(500 + seed_i),
                style_vocab_version="v4.3",
            )
            assert cor_e.meta.get("corrupted_slot") == "diff"

    # 6) _rebuild_chart & apply_symmetric_beatgrid_jitter preserve v4.3 style_major/subtype/tech/section_overrides!
    ov = ({"start_sec": 2.0, "end_sec": 6.0, "mode": "rest"},)
    ch_ov = _mk_chart(s_cj, l_cj, major="jacks", subtype="chordjacks", tech=True, section_overrides=ov)
    rebuilt = _rebuild_chart(ch_ov, ch_ov.start_ms, ch_ov.end_ms, ch_ov.lane, ch_ov.is_ln, ch_ov.hitsound, ch_ov.volume)
    assert rebuilt.style_major == "jacks" and rebuilt.style_subtype == "chordjacks" and rebuilt.style_tech is True
    assert rebuilt.section_overrides == ov
    p_j, n_j, _ = apply_symmetric_beatgrid_jitter(ch_ov, ch_ov, rng=np.random.default_rng(7), p=1.0)
    assert p_j.style_major == "jacks" and p_j.style_subtype == "chordjacks" and p_j.style_tech is True
    assert n_j.section_overrides == ov

    # 7) _corrupt_broken_flow recognizes v4.3 major:jacks via effective_style_tokens without error
    cor_bf = corrupt_chart(
        "broken_flow",
        ch_pure_cj,
        sal,
        ssm,
        rng=np.random.default_rng(9),
        style_vocab_version="v4.3",
    )
    assert cor_bf.chart.style_major == "jacks" and cor_bf.chart.style_subtype == "chordjacks"








