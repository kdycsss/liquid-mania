"""Unit & integration tests for Liquid-Mania v4 Wave 3 (liquid-v4-model).

Phase 1 (Test Group 1 + AST isolation): Stage-1 chunked strictly causal
complex Gammatone ERB + n_fft=8192 semitone chroma + A1/A2/A3 asynchronous
event trigger frontend (`src/liquid_mania/v4/model/cochlear_async.py`).
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
import time
import tracemalloc

import numpy as np
import pytest

SR = 48000


# ---------------------------------------------------------------------------
# Self-contained synthetic 48 kHz audio fixture helpers
# ---------------------------------------------------------------------------


def _synth_tone(freq_hz: float, duration_sec: float, *, sr: int = SR, amp: float = 0.25) -> np.ndarray:
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    return (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def _synth_impulse(impulse_ms: float, duration_sec: float, *, sr: int = SR, amp: float = 1.0) -> np.ndarray:
    n = int(round(duration_sec * sr))
    wav = np.zeros(n, dtype=np.float32)
    idx = int(round(impulse_ms * sr / 1000.0))
    wav[idx] = np.float32(amp)
    return wav


def _synth_broadband_clicks(
    click_times_ms: list[float],
    duration_sec: float,
    *,
    sr: int = SR,
    amp: float = 0.6,
) -> np.ndarray:
    n = int(round(duration_sec * sr))
    wav = np.zeros(n, dtype=np.float32)
    rng = np.random.default_rng(20261205)
    burst_len = int(round(0.004 * sr))
    tb = np.arange(burst_len, dtype=np.float64) / float(sr)
    burst = (
        0.5 * np.sin(2.0 * np.pi * 100.0 * tb)
        + 0.3 * np.sin(2.0 * np.pi * 2500.0 * tb)
        + 0.2 * rng.standard_normal(burst_len)
    ) * np.exp(-tb / 0.0012)
    burst = (burst / max(float(np.max(np.abs(burst))), 1e-8) * amp).astype(np.float32)
    for t_ms in click_times_ms:
        i0 = int(round(t_ms * sr / 1000.0))
        if 0 <= i0 < n:
            i1 = min(n, i0 + burst_len)
            wav[i0:i1] += burst[: i1 - i0]
    return wav


# ===========================================================================
# Test Group 1: Stage-1 Chunked Causal Cochlear Async Frontend
# ===========================================================================


class TestGroup1CochlearAsyncFrontend:
    def test_erb_spacing_bandwidth_and_peak_delay_formulas(self) -> None:
        from liquid_mania.v4.model.cochlear_async import (
            erb_center_frequencies,
            gammatone_bandwidth_hz,
            gammatone_peak_delay_sec,
        )

        fc = erb_center_frequencies(n_bands=64, f_min_hz=30.0, f_max_hz=18000.0)
        assert fc.shape == (64,)
        assert fc.dtype == np.float64
        assert float(fc[0]) == pytest.approx(30.0, rel=1e-6)
        assert float(fc[-1]) == pytest.approx(18000.0, rel=1e-6)
        assert np.all(np.diff(fc) > 0.0)

        # Verify exact Glasberg-Moore ERB-rate uniform spacing
        erb_rates = 21.4 * np.log10(4.37 * fc / 1000.0 + 1.0)
        erb_diffs = np.diff(erb_rates)
        assert np.allclose(erb_diffs, erb_diffs[0], rtol=1e-6, atol=1e-6)

        bw = gammatone_bandwidth_hz(fc)
        expected_bw = 1.019 * 24.7 * (4.37 * fc / 1000.0 + 1.0)
        assert np.allclose(bw, expected_bw, rtol=1e-12)

        t_peak = gammatone_peak_delay_sec(fc)
        expected_t_peak = 3.0 / (2.0 * np.pi * bw)
        assert np.allclose(t_peak, expected_t_peak, rtol=1e-12)
        # 30 Hz peak delay (~16.8 ms) >> 18 kHz peak delay (~0.24 ms)
        assert float(t_peak[0]) > 0.015
        assert float(t_peak[-1]) < 0.001

    def test_strictly_causal_gammatone_impulse_alignment_40hz_vs_4khz_and_seam_free(self) -> None:
        from liquid_mania.v4.model.cochlear_async import (
            erb_center_frequencies,
            extract_cochlear_events,
            extract_erb_envelopes_2khz,
        )

        fc = erb_center_frequencies(64, 30.0, 18000.0)
        b_40 = int(np.argmin(np.abs(fc - 40.0)))
        b_4k = int(np.argmin(np.abs(fc - 4000.0)))

        # Test impulse both inside chunk 0 (1000.0 ms) and right on the 2.0 s chunk boundary (2000.0 ms)
        for imp_ms in (1000.0, 2000.0):
            wav = _synth_impulse(imp_ms, duration_sec=3.0, sr=SR, amp=1.0)
            e_unshifted, e_fast, e_harm = extract_erb_envelopes_2khz(wav, sample_rate=SR, norm_gain=1.0)

            assert e_unshifted.dtype == np.float32
            assert e_fast.dtype == np.float32
            assert e_harm.dtype == np.float32
            assert e_unshifted.shape == (6000, 64)
            assert e_fast.shape == (6000, 64)
            assert e_harm.shape == (6000, 64)

            # Strictly causal unshifted envelope: ZERO Paley-Wiener pre-ringing before impulse
            imp_bin = int(round(imp_ms * 2.0))  # 2 kHz -> 0.5 ms per bin
            pre_low_mid = float(np.max(e_unshifted[: imp_bin - 2, : b_4k + 1]))
            assert pre_low_mid < 1e-5, (
                f"Non-causal pre-ringing detected in 30Hz-4kHz before {imp_ms}ms: {pre_low_mid:.3e}"
            )
            pre_ratio_all = float(
                np.max(e_unshifted[: imp_bin - 2]) / max(float(np.max(e_unshifted)), 1e-12)
            )
            assert pre_ratio_all < 1e-3, (
                f"Pre-impulse leakage across 64 bands before {imp_ms}ms: {pre_ratio_all:.3e}"
            )

            # Group-delay-aligned E_fast peaks align across 40 Hz and 4 kHz within < 1.0 ms
            t_peak_40_ms = float(np.argmax(e_fast[:, b_40])) * 0.5
            t_peak_4k_ms = float(np.argmax(e_fast[:, b_4k])) * 0.5
            assert abs(t_peak_40_ms - t_peak_4k_ms) < 1.0, (
                f"40Hz ({t_peak_40_ms:.2f}ms) vs 4kHz ({t_peak_4k_ms:.2f}ms) diff >= 1.0ms"
            )
            assert abs(t_peak_40_ms - imp_ms) < 1.0
            assert abs(t_peak_4k_ms - imp_ms) < 1.0

            # End-to-end trigger fires within < 1.0 ms of impulse (including at 2.0 s chunk seam!)
            out = extract_cochlear_events(wav, trigger_variant="A1", demucs_variant="D0")
            nearest_err = float(np.min(np.abs(out.times_ms - imp_ms)))
            assert nearest_err < 1.0, f"Trigger missed {imp_ms}ms impulse by {nearest_err:.3f}ms"

    def test_complex_gammatone_carrier_ripple_40hz_and_150hz(self) -> None:
        from liquid_mania.v4.model.cochlear_async import (
            erb_center_frequencies,
            extract_erb_envelopes_2khz,
        )

        fc = erb_center_frequencies(64, 30.0, 18000.0)

        for freq_hz, max_ripple in ((40.0, 0.02), (150.0, 0.001)):
            wav = _synth_tone(freq_hz, duration_sec=2.0, sr=SR, amp=0.3)
            e_unshifted, _, _ = extract_erb_envelopes_2khz(wav, sample_rate=SR, norm_gain=1.0)
            b_idx = int(np.argmin(np.abs(fc - freq_hz)))
            # Steady-state interior [0.5 s, 1.5 s] -> bins [1000, 3000]
            steady = e_unshifted[1000:3000, b_idx].astype(np.float64)
            mean_val = float(np.mean(steady))
            assert mean_val > 1e-3
            # Carrier modulation depth (amplitude ripple) = (max - min) / (2 * mean)
            ripple = float((np.max(steady) - np.min(steady)) / (2.0 * mean_val))
            assert ripple < max_ripple, (
                f"{freq_hz} Hz carrier ripple {ripple * 100:.4f}% >= {max_ripple * 100:.2f}%"
            )

    def test_nfft_8192_semitone_chroma_c2_f2_support_and_silence_guard(self) -> None:
        from liquid_mania.v4.audio_ssm import build_semitone_filterbank
        from liquid_mania.v4.model.cochlear_async import extract_chroma_100hz

        fb = build_semitone_filterbank(48000, 8192, 24)
        assert fb.shape == (4097, 24)
        assert float(np.sum(fb[:, 0])) > 0.0  # low C (C2..C3)
        assert float(np.sum(fb[:, 5])) > 0.0  # low F (F2..F3)

        # Pure C2 (65.4064 Hz, MIDI 36 -> pc 0 low) and F2 (87.3071 Hz, MIDI 41 -> pc 5 low)
        for freq_hz, expected_band in ((65.4064, 0), (87.3071, 5)):
            wav = _synth_tone(freq_hz, duration_sec=1.0, sr=SR, amp=0.3)
            t_ms, chroma = extract_chroma_100hz(wav, sample_rate=SR, norm_gain=1.0)
            assert t_ms.dtype == np.float64
            assert chroma.dtype == np.float32
            assert chroma.shape == (101, 24)
            # Check interior frames away from start/end boundaries
            mid = chroma[20:80]
            norms = np.linalg.norm(mid, axis=1)
            assert np.allclose(norms, 1.0, atol=1e-4)
            dom_bands = np.argmax(mid[:, :12], axis=1)
            assert int(np.median(dom_bands)) == expected_band
            mean_chroma = np.mean(mid, axis=0)
            target_val = float(mean_chroma[expected_band])
            other_max = float(np.max(np.delete(mean_chroma, expected_band)))
            tritone_val = float(mean_chroma[(expected_band + 6) % 12])
            assert target_val > 0.35
            assert target_val > other_max
            assert tritone_val < 0.05

        # Parity check against Wave-2 audio_ssm.extract_shared_100hz_features
        from liquid_mania.v4.audio_ssm import extract_shared_100hz_features

        tone = _synth_tone(87.3071, duration_sec=1.0, sr=SR, amp=0.3)
        ref_spec = extract_shared_100hz_features(tone, sample_rate=SR)
        _, our_chroma = extract_chroma_100hz(tone, sample_rate=SR)
        assert np.allclose(our_chroma, ref_spec.chroma_24, atol=1e-5)

        # Pure silence -> exact 0.0 with zero NaN
        silent = np.zeros(SR, dtype=np.float32)
        _, chroma_sil = extract_chroma_100hz(silent, sample_rate=SR, norm_gain=0.0)
        assert np.all(np.isfinite(chroma_sil))
        assert float(np.max(np.abs(chroma_sil))) == 0.0

    def test_loudness_norm_minus14_dbfs_and_plus24db_silence_cap(self) -> None:
        from liquid_mania.v4.model.cochlear_async import (
            compute_loudness_norm_gain,
            extract_cochlear_events,
        )

        # Loudness invariance below the +24 dB cap: -12 dBFS vs -24 dBFS normalize identically to -14 dBFS
        base = (
            _synth_tone(220.0, duration_sec=1.5, sr=SR, amp=0.35)
            + _synth_broadband_clicks([300.0, 700.0, 1100.0], duration_sec=1.5, sr=SR, amp=0.5)
        ).astype(np.float32)
        quiet = (base * 0.25).astype(np.float32)
        g_base = compute_loudness_norm_gain(base)
        g_quiet = compute_loudness_norm_gain(quiet)
        assert g_quiet == pytest.approx(g_base * 4.0, rel=1e-4)

        out_base = extract_cochlear_events(base, trigger_variant="A2", demucs_variant="D0")
        out_quiet = extract_cochlear_events(quiet, trigger_variant="A2", demucs_variant="D0")
        assert np.allclose(out_base.times_ms, out_quiet.times_ms, atol=1e-3)
        assert np.allclose(out_base.acoustic_u, out_quiet.acoustic_u, atol=1e-3)

        # +24 dB silence gain cap on tiny near-zero signal
        max_lin = 10.0 ** (24.0 / 20.0)
        tiny = np.full(SR, 1e-7, dtype=np.float32)
        g_tiny = compute_loudness_norm_gain(tiny)
        assert g_tiny <= max_lin + 1e-6

        # Exact silence -> finite, zero NaN, valid 60 ms heartbeats from 0.0 to T+1.0
        zero_wav = np.zeros(2 * SR, dtype=np.float32)
        out_sil = extract_cochlear_events(zero_wav, trigger_variant="A2", demucs_variant="D0")
        assert np.all(np.isfinite(out_sil.acoustic_u))
        assert float(out_sil.times_ms[0]) == 0.0
        assert float(out_sil.times_ms[-1]) == pytest.approx(2001.0, abs=1e-9)
        assert float(np.max(np.diff(out_sil.times_ms))) <= 60.0 + 1e-9

    def test_a2_pitch_trigger_detects_smooth_harmonic_transition(self) -> None:
        from liquid_mania.v4.model.cochlear_async import extract_cochlear_events

        # Constant-amplitude legato pitch transition at t = 1000 ms (C4 -> F#4 with 40 ms crossfade)
        dur_sec = 2.0
        n = int(dur_sec * SR)
        t = np.arange(n, dtype=np.float64) / float(SR)
        fade = 0.5 * (1.0 + np.tanh((t - 1.0) / 0.015))
        # Equal-power crossfade keeps overall loudness flat while chroma shifts cleanly!
        w_a = np.sqrt(1.0 - fade)
        w_b = np.sqrt(fade)
        wav = (
            0.25 * w_a * np.sin(2.0 * np.pi * 261.63 * t)
            + 0.25 * w_b * np.sin(2.0 * np.pi * 369.99 * t)
        ).astype(np.float32)

        out_a2 = extract_cochlear_events(wav, trigger_variant="A2", demucs_variant="D0")
        assert out_a2.n_triggered_peaks >= 1
        # Must fire near the 1000 ms harmonic change (within 40 ms of crossfade center)
        near_change = out_a2.times_ms[(out_a2.times_ms >= 960.0) & (out_a2.times_ms <= 1060.0)]
        assert near_change.size >= 1
        assert np.all(np.isfinite(out_a2.acoustic_u))

    def test_a1_a2_pre_heartbeat_cap_and_60ms_max_gap_on_360s_noisy_signal(self) -> None:
        from liquid_mania.v4.model.cochlear_async import extract_cochlear_events

        # Construct a 360 s (360,000 ms) signal with dense 5 ms clicks in first 180 s (> 30k raw peaks!)
        # followed by 180 s of pure silence (requiring 3,000+ heartbeats!)
        dur_sec = 360.0
        n = int(dur_sec * SR)
        wav = np.zeros(n, dtype=np.float32)
        rng = np.random.default_rng(99)
        # Every 5 ms (240 samples) in [0, 180 s): sharp 1 ms noise burst -> ~36,000 raw peaks!
        n_half = n // 2
        burst_grid = wav[:n_half].reshape(-1, 240)
        burst_grid[:, :24] = (0.5 * rng.standard_normal((burst_grid.shape[0], 24))).astype(np.float32)

        for variant in ("A1", "A2"):
            out = extract_cochlear_events(
                wav,
                trigger_variant=variant,
                demucs_variant="D0",
                theta_trig=0.05,  # aggressively low threshold to guarantee > 24,000 raw peaks
                m_max=24000,
            )
            ts = out.times_ms
            assert ts.dtype == np.float64
            assert float(ts[0]) == 0.0
            assert float(ts[-1]) == pytest.approx(360_001.0, abs=1e-9)
            diffs = np.diff(ts)
            assert np.all(diffs > 0.0), f"{variant}: timestamps not strictly increasing"
            assert ts.size <= 24000, f"{variant}: L={ts.size} exceeded m_max=24000"
            max_gap = float(np.max(diffs))
            assert max_gap <= 60.0 + 1e-9, f"{variant}: max_gap={max_gap:.6f}ms > 60.0ms"
            assert out.acoustic_u.shape == (ts.size, 216)
            assert out.acoustic_u.dtype == np.float32
            assert np.all(np.isfinite(out.acoustic_u))

    def test_a3_uniform_100hz_409_1s_varispeed_within_m_max_a3(self) -> None:
        from liquid_mania.v4.model.cochlear_async import extract_cochlear_events

        # 360 s @ 0.88x varispeed = 409.1 s -> 40,912 events (0.0, 10.0, ..., 409100.0, 409101.0)
        dur_sec = 409.1
        n = int(round(dur_sec * SR))
        rng = np.random.default_rng(123)
        wav = (0.1 * rng.standard_normal(n)).astype(np.float32)

        out = extract_cochlear_events(wav, trigger_variant="A3", demucs_variant="D0", m_max_a3=42000)
        ts = out.times_ms
        assert ts.dtype == np.float64
        assert ts.size == 40912
        assert ts.size <= 42000
        assert float(ts[0]) == 0.0
        assert float(ts[1]) == pytest.approx(10.0, abs=1e-9)
        assert float(ts[-2]) == pytest.approx(409_100.0, abs=1e-9)
        assert float(ts[-1]) == pytest.approx(out.duration_ms + 1.0, abs=1e-9)
        assert np.all(np.diff(ts) > 0.0)
        assert out.acoustic_u.shape == (40912, 216)
        assert out.acoustic_u.dtype == np.float32
        assert np.all(np.isfinite(out.acoustic_u))

    def test_dE_dt_slope_2ms_clamp_and_non_negativity(self) -> None:
        from liquid_mania.v4.model.cochlear_async import extract_cochlear_events

        wav = _synth_broadband_clicks([500.0, 1000.0], duration_sec=1.5, sr=SR, amp=0.8)
        out = extract_cochlear_events(wav, trigger_variant="A2", demucs_variant="D0")

        slope = out.acoustic_u[:, 128:192]
        assert np.all(np.isfinite(slope))
        # Strictly non-negative everywhere
        assert float(np.min(slope)) >= 0.0
        # At t_0 = 0.0 ms, max(0.0, t_0 - 2.0) == 0.0 => Z_fast(0) - Z_fast(0) == 0.0 identically
        assert np.allclose(slope[0], 0.0, atol=1e-6)
        # Positive slope right near the 500 ms click onset
        near_500 = np.argmin(np.abs(out.times_ms - 500.0))
        assert float(np.max(slope[max(0, near_500 - 2) : near_500 + 3])) > 0.5

    def test_d1_shape_validation_and_mix_stat_standardization_preserving_silent_stems(self) -> None:
        from liquid_mania.v4.model.cochlear_async import (
            STEM_CHANNEL_ORDER,
            extract_cochlear_events,
        )

        assert STEM_CHANNEL_ORDER == ("mix", "drums", "bass", "vocals", "other")

        dur_sec = 2.0
        n = int(dur_sec * SR)
        drums = _synth_broadband_clicks([400.0, 900.0, 1400.0], duration_sec=dur_sec, sr=SR, amp=0.6)
        bass = _synth_tone(90.0, duration_sec=dur_sec, sr=SR, amp=0.25)
        vocals = np.zeros(n, dtype=np.float32)  # true instrumental silence!
        other = np.full(n, 1e-7, dtype=np.float32)  # tiny numerical floor
        mix = (drums + bass).astype(np.float32)
        wav_5ch = np.stack([mix, drums, bass, vocals, other], axis=0)

        # Strict shape validation
        with pytest.raises(ValueError):
            extract_cochlear_events(wav_5ch, trigger_variant="A2", demucs_variant="D0")
        with pytest.raises(ValueError):
            extract_cochlear_events(mix, trigger_variant="A2", demucs_variant="D1")
        with pytest.raises(ValueError):
            extract_cochlear_events(wav_5ch[:4], trigger_variant="A2", demucs_variant="D1")

        out_d0 = extract_cochlear_events(mix, trigger_variant="A2", demucs_variant="D0")
        out_d1 = extract_cochlear_events(wav_5ch, trigger_variant="A2", demucs_variant="D1")

        # Trigger and mix 216-dim payload MUST be bit-identical between D0(mix) and D1(5ch)
        assert np.array_equal(out_d1.times_ms, out_d0.times_ms)
        assert out_d1.acoustic_u.shape == (out_d0.times_ms.size, 344)
        assert out_d1.acoustic_u.dtype == np.float32
        assert np.all(np.isfinite(out_d1.acoustic_u))
        assert np.allclose(out_d1.acoustic_u[:, :216], out_d0.acoustic_u, atol=1e-6)

        # Stem slice layout: drums[216:248], bass[248:280], vocals[280:312], other[312:344]
        drums_feat = out_d1.acoustic_u[:, 216:248]
        vocals_feat = out_d1.acoustic_u[:, 280:312]
        other_feat = out_d1.acoustic_u[:, 312:344]

        # Silent vocals stem stays bit-exact constant across time (0 variance, NOT blown up by per-stem Z-norm!)
        assert float(np.max(np.ptp(vocals_feat, axis=0))) == 0.0
        assert float(np.max(np.std(vocals_feat, axis=0, dtype=np.float64))) < 1e-12
        # Tiny 1e-7 other stem stays nearly identical to silent vocals (NOT amplified to O(1)!)
        assert float(np.max(np.abs(other_feat - vocals_feat))) < 1e-3
        # Active drums stem has strictly higher peak standardized energy than silent vocals
        assert float(np.max(drums_feat)) > float(np.max(vocals_feat)) + 1.0

    def test_frontend_cfg_hash_determinism_and_sensitivity(self) -> None:
        from liquid_mania.v4.model.cochlear_async import (
            CochlearFrontendConfig,
            frontend_cfg_hash,
        )

        cfg_a2_d0 = CochlearFrontendConfig(trigger_variant="A2", demucs_variant="D0")
        h1 = frontend_cfg_hash(cfg_a2_d0)
        h2 = frontend_cfg_hash(CochlearFrontendConfig(trigger_variant="A2", demucs_variant="D0"))
        assert isinstance(h1, str) and len(h1) >= 16
        assert h1 == h2

        assert h1 != frontend_cfg_hash(CochlearFrontendConfig(trigger_variant="A1", demucs_variant="D0"))
        assert h1 != frontend_cfg_hash(CochlearFrontendConfig(trigger_variant="A3", demucs_variant="D0"))
        assert h1 != frontend_cfg_hash(CochlearFrontendConfig(trigger_variant="A2", demucs_variant="D1"))
        assert h1 != frontend_cfg_hash(CochlearFrontendConfig(theta_trig=0.30))
        assert h1 != frontend_cfg_hash(CochlearFrontendConfig(theta_pitch=0.40))
        assert h1 != frontend_cfg_hash(CochlearFrontendConfig(m_max=20000))

        # Dict and duck-typed config object support (for Phase 3/4 V4ModelConfig)
        class _DuckCfg:
            trigger_variant = "A2"
            demucs_variant = "D0"
            theta_trig = 0.25
            theta_pitch = 0.35

        assert frontend_cfg_hash(_DuckCfg()) == h1
        assert frontend_cfg_hash({"trigger_variant": "A1", "demucs_variant": "D0"}) == frontend_cfg_hash(
            CochlearFrontendConfig(trigger_variant="A1", demucs_variant="D0")
        )

    def test_config_validation_short_edge_cases_and_multichunk_d1(self) -> None:
        from liquid_mania.v4.model.cochlear_async import (
            CochlearFrontendConfig,
            extract_chroma_100hz,
            extract_cochlear_events,
            extract_erb_envelopes_2khz,
        )

        # Config validation guards
        with pytest.raises(ValueError):
            CochlearFrontendConfig(sample_rate=44100)
        with pytest.raises(ValueError):
            CochlearFrontendConfig(trigger_variant="A9")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            CochlearFrontendConfig(demucs_variant="D9")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            CochlearFrontendConfig(theta_trig=0.0)
        with pytest.raises(ValueError):
            CochlearFrontendConfig(m_max=1)
        with pytest.raises(ValueError):
            CochlearFrontendConfig(tau_max_ms=0.0)
        with pytest.raises(ValueError):
            CochlearFrontendConfig(n_erb_bands=32)

        # Empty waveform & sample_rate guards
        empty = np.zeros(0, dtype=np.float32)
        with pytest.raises(ValueError):
            extract_cochlear_events(empty)
        with pytest.raises(ValueError):
            extract_erb_envelopes_2khz(empty)
        with pytest.raises(ValueError):
            extract_chroma_100hz(empty)
        with pytest.raises(ValueError):
            extract_erb_envelopes_2khz(np.zeros(480, dtype=np.float32), sample_rate=44100)
        with pytest.raises(ValueError):
            extract_chroma_100hz(np.zeros(480, dtype=np.float32), sample_rate=44100)

        # Ultra-short 5 ms clip (t_2k < 64, n_frames_100 < 2 -> direct non-decimated path)
        tiny = _synth_tone(440.0, duration_sec=0.005, sr=SR, amp=0.3)
        out_tiny = extract_cochlear_events(tiny, trigger_variant="A2", demucs_variant="D0")
        assert out_tiny.times_ms[0] == 0.0
        assert out_tiny.times_ms[-1] == pytest.approx(out_tiny.duration_ms + 1.0, abs=1e-9)
        assert np.all(np.isfinite(out_tiny.acoustic_u))
        eu_t, ef_t, eh_t = extract_erb_envelopes_2khz(tiny)
        assert eu_t.shape == ef_t.shape == eh_t.shape
        assert np.all(np.isfinite(eh_t))

        # Multi-chunk (>= 4 chunks = 8.5 s) D1 threaded path + D0 parity check
        dur_sec = 8.5
        drums = _synth_broadband_clicks([500.0, 2500.0, 5000.0, 7500.0], duration_sec=dur_sec, sr=SR, amp=0.5)
        bass = _synth_tone(80.0, duration_sec=dur_sec, sr=SR, amp=0.2)
        zeros = np.zeros_like(drums)
        mix = (drums + bass).astype(np.float32)
        wav_5 = np.stack([mix, drums, bass, zeros, zeros], axis=0)
        out_d0_mc = extract_cochlear_events(mix, trigger_variant="A2", demucs_variant="D0")
        out_d1_mc = extract_cochlear_events(wav_5, trigger_variant="A2", demucs_variant="D1")
        assert np.array_equal(out_d1_mc.times_ms, out_d0_mc.times_ms)
        assert out_d1_mc.acoustic_u.shape == (out_d0_mc.times_ms.size, 344)
        assert np.allclose(out_d1_mc.acoustic_u[:, :216], out_d0_mc.acoustic_u, atol=1e-6)
        assert float(np.max(np.ptp(out_d1_mc.acoustic_u[:, 280:344], axis=0))) == 0.0

    def test_chunk_memory_bound_under_100mb_and_3min_cpu_latency_under_0_5s(self) -> None:
        from liquid_mania.v4.model.cochlear_async import extract_cochlear_events

        rng = np.random.default_rng(777)

        # 1) Memory bound check on a multi-chunk (6.0 s = 3 chunks) signal via tracemalloc
        short_wav = (0.15 * rng.standard_normal(6 * SR)).astype(np.float32)
        # Warm filterbank lru_cache once outside measurement
        _ = extract_cochlear_events(short_wav[: SR // 2], trigger_variant="A2", demucs_variant="D0")

        tracemalloc.start()
        try:
            _ = extract_cochlear_events(short_wav, trigger_variant="A2", demucs_variant="D0")
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        peak_mb = peak_bytes / (1024.0 * 1024.0)
        assert peak_mb < 100.0, f"Multi-chunk Stage-1 traced peak RAM {peak_mb:.1f} MB >= 100 MB"

        # 2) CPU latency SLA: 3-minute (180 s) 48 kHz mono track strictly < 0.5 s
        wav_3min = (0.15 * rng.standard_normal(180 * SR)).astype(np.float32)
        t0 = time.perf_counter()
        out = extract_cochlear_events(wav_3min, trigger_variant="A2", demucs_variant="D0")
        elapsed = time.perf_counter() - t0
        assert out.acoustic_u.shape[1] == 216
        assert out.times_ms.size <= 24000
        assert elapsed < 0.5, f"3-min Stage-1 CPU latency {elapsed:.3f}s >= 0.500s"


# ===========================================================================
# Static Two-Tier DAG Isolation Gate for src/liquid_mania/v4/model/
# ===========================================================================


def test_static_ast_isolation_v4_model_zero_forbidden_imports() -> None:
    model_dir = Path("src/liquid_mania/v4/model")
    files = sorted(model_dir.glob("*.py"))
    assert len(files) >= 2, f"Expected at least __init__.py & cochlear_async.py in {model_dir}"

    forbidden_prefixes = (
        "ncps",
        "beat_this",
        "torchaudio",
        "liquid_mania.protocol",
        "liquid_mania.data",
        "liquid_mania.training",
    )
    forbidden_substrings = ("v4.eval", "grpo_v3")

    for fpath in files:
        tree = ast.parse(fpath.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.name
                    for pref in forbidden_prefixes:
                        assert not name.startswith(pref), f"{fpath} imports forbidden {name}"
                    for sub in forbidden_substrings:
                        assert sub not in name, f"{fpath} imports forbidden {name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for pref in forbidden_prefixes:
                    assert not mod.startswith(pref), f"{fpath} imports from forbidden {mod}"
                for sub in forbidden_substrings:
                    assert sub not in mod, f"{fpath} imports from forbidden {mod}"
                for alias in node.names:
                    assert alias.name not in ("ncps", "beat_this", "torchaudio", "grpo_v3"), (
                        f"{fpath} imports forbidden {alias.name} from {mod}"
                    )
