"""Comprehensive unit & integration tests for Liquid-Mania v4 Wave 2 (eval-and-grpo).

Self-contained v4 synthetic 48 kHz audio + EvalChart fixture builders (zero imports
from legacy scripts/eval_playability.py or tests/test_eval_corruption_sanity.py).
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
import tracemalloc

import numpy as np
import pytest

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
