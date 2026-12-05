"""Unit & integration tests for Liquid-Mania v4 Wave 3 (liquid-v4-model).

Phase 1 (Test Group 1 + AST isolation): Stage-1 chunked strictly causal
complex Gammatone ERB + n_fft=8192 semitone chroma + A1/A2/A3 asynchronous
event trigger frontend (`src/liquid_mania/v4/model/cochlear_async.py`).
Phase 2 (Test Group 2): Stage-2 portable fp32 parallel ContinuousLiquidScan,
RMSNorm/SwiGLU layers, and Unconditional 6-layer 3-timescale Bi-Liquid Encoder.
"""

from __future__ import annotations

import ast
import inspect
import math
from pathlib import Path
import time
import tracemalloc

import numpy as np
import pytest
import torch
import torch.nn.functional as F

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
                    assert alias.name not in (
                        "ncps",
                        "beat_this",
                        "torchaudio",
                        "grpo_v3",
                        "flex_attention",
                    ), f"{fpath} imports forbidden {alias.name} from {mod}"
            elif isinstance(node, ast.Attribute):
                assert node.attr != "flex_attention", f"{fpath} references forbidden flex_attention"


# ===========================================================================
# Test Group 2: Stage-2 Portable fp32 Parallel ContinuousLiquidScan & Encoder
# ===========================================================================


def _naive_linear_scan_ref(
    a: torch.Tensor,
    u: torch.Tensor,
    h_init: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reference O(L) sequential PyTorch autograd recurrence: h_k = a_k * h_{k-1} + u_k."""
    bsz, seq_len, dim = a.shape
    if seq_len == 0:
        return u.clone()
    h_prev = torch.zeros((bsz, dim), dtype=a.dtype, device=a.device) if h_init is None else h_init
    outs: list[torch.Tensor] = []
    for k in range(seq_len):
        h_prev = a[:, k] * h_prev + u[:, k]
        outs.append(h_prev)
    return torch.stack(outs, dim=1)


def _naive_continuous_liquid_scan_ref(
    scan: torch.nn.Module,
    x: torch.Tensor,
    dt_sec: torch.Tensor,
    dt_beat: torch.Tensor,
    lengths: torch.Tensor | None = None,
    *,
    reverse: bool = False,
    extra_rate: torch.Tensor | None = None,
    h_init: torch.Tensor | None = None,
) -> torch.Tensor:
    """Naive O(L) sequential reference matching SPEC-liquid-v4-model.md §3.2 & §3.4."""
    bsz, seq_len, _ = x.shape
    work_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    proj = scan.in_proj(x).to(work_dtype)
    h_raw, tau_phys_raw, tau_beat_raw = proj.chunk(3, dim=-1)
    h_tilde = F.silu(h_raw + scan.h_bias.to(work_dtype))
    log_tau_phys = torch.clamp(
        scan.log_tau0_phys.to(work_dtype) + tau_phys_raw,
        min=math.log(1e-3),
        max=math.log(1e2),
    )
    log_tau_beat = torch.clamp(
        scan.log_tau0_beat.to(work_dtype) + tau_beat_raw,
        min=math.log(1e-2),
        max=math.log(512.0),
    )
    tau_phys = torch.exp(log_tau_phys)
    tau_beat = torch.exp(log_tau_beat)

    dt_s = dt_sec.to(work_dtype).clamp_min(0.0)
    dt_b = dt_beat.to(work_dtype).clamp_min(0.0)
    if dt_s.ndim == 2:
        dt_s = dt_s.unsqueeze(-1)
    if dt_b.ndim == 2:
        dt_b = dt_b.unsqueeze(-1)
    r = dt_s / tau_phys + dt_b / tau_beat
    if extra_rate is not None:
        d_z = extra_rate.shape[-1]
        r = torch.cat([r[..., :d_z] + extra_rate.to(work_dtype), r[..., d_z:]], dim=-1)

    a = torch.exp(-r)
    u = (-torch.expm1(-r)) * h_tilde

    pos = torch.arange(seq_len, device=x.device).unsqueeze(0)
    if h_init is None:
        if lengths is None:
            first_mask = pos == (seq_len - 1 if reverse else 0)
        elif reverse:
            last_idx = (lengths - 1).clamp_min(0).unsqueeze(1)
            first_mask = (pos == last_idx) & (lengths.unsqueeze(1) > 0)
        else:
            first_mask = (pos == 0) & (lengths.unsqueeze(1) > 0)
        first_3d = first_mask.unsqueeze(-1)
        a = torch.where(first_3d, torch.zeros_like(a), a)
        u = torch.where(first_3d, h_tilde, u)

    if lengths is not None:
        valid_3d = (pos < lengths.unsqueeze(1)).unsqueeze(-1)
        a = torch.where(valid_3d, a, torch.ones_like(a))
        u = torch.where(valid_3d, u, torch.zeros_like(u))

    if reverse:
        a = torch.flip(a, dims=[1])
        u = torch.flip(u, dims=[1])
        h = _naive_linear_scan_ref(a, u, h_init=h_init)
        return torch.flip(h, dims=[1])
    return _naive_linear_scan_ref(a, u, h_init=h_init)


class TestGroup2LiquidScanAndEncoder:
    def test_rmsnorm_fp32_variance_fp16_fallback_parity_and_overflow_safety(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from liquid_mania.v4.model import layers
        from liquid_mania.v4.model.layers import RMSNorm, rms_norm_fallback

        torch.manual_seed(11)
        norm = RMSNorm(dim=64, eps=1e-6)
        with torch.no_grad():
            norm.weight.uniform_(0.5, 1.5)

        # 1) fp16 large-magnitude input (400.0^2 = 160,000 > fp16 max 65504) must NOT overflow!
        x_large_f16 = (torch.randn(2, 16, 64) * 150.0 + 350.0).to(torch.float16)
        y_f16 = norm(x_large_f16)
        assert y_f16.dtype == torch.float16
        assert torch.isfinite(y_f16).all(), "RMSNorm overflowed under fp16!"

        ref_f32 = rms_norm_fallback(x_large_f16.float(), norm.weight.float(), norm.eps).to(torch.float16)
        assert torch.allclose(y_f16, ref_f32, atol=1e-2, rtol=1e-2)

        # 2) Fallback path parity vs F.rms_norm fast path on fp32 and bf16 (forward & backward)
        for dtype, atol, rtol in ((torch.float32, 1e-6, 1e-5), (torch.bfloat16, 2e-2, 2e-2)):
            x1 = torch.randn(2, 12, 64, dtype=dtype, requires_grad=True)
            x2 = x1.detach().clone().requires_grad_(True)
            norm_fb = RMSNorm(dim=64, eps=1e-6, force_fallback=True)
            norm_fb.load_state_dict(norm.state_dict())

            y_fast = norm(x1)
            y_fb = norm_fb(x2)
            assert y_fast.dtype == dtype
            assert y_fb.dtype == dtype
            assert torch.allclose(y_fast.float(), y_fb.float(), atol=atol, rtol=rtol)

            grad_out = torch.randn_like(y_fast)
            y_fast.backward(grad_out)
            y_fb.backward(grad_out)
            assert x1.grad is not None and x2.grad is not None
            assert torch.allclose(x1.grad.float(), x2.grad.float(), atol=atol, rtol=rtol)
            assert norm.weight.grad is not None and norm_fb.weight.grad is not None
            assert torch.allclose(norm.weight.grad.float(), norm_fb.weight.grad.float(), atol=atol, rtol=rtol)
            norm.zero_grad(set_to_none=True)

        # 3) Monkeypatching _HAS_F_RMS_NORM=False exercises the PyTorch 2.2/2.3 fallback seamlessly
        monkeypatch.setattr(layers, "_HAS_F_RMS_NORM", False)
        x_f32 = torch.randn(2, 8, 64, dtype=torch.float32)
        y_patched = norm(x_f32)
        y_direct = rms_norm_fallback(x_f32, norm.weight, norm.eps)
        assert torch.allclose(y_patched, y_direct, atol=1e-7)

    def test_swiglu_384_1024_bias_false_exact_math_and_param_count(self) -> None:
        from liquid_mania.v4.model.layers import SwiGLU

        torch.manual_seed(17)
        ffn = SwiGLU(d_model=384, d_ff=1024, bias=False)
        assert sum(p.numel() for p in ffn.parameters()) == 3 * 384 * 1024
        for lin in (ffn.w_gate, ffn.w_up, ffn.w_down):
            assert lin.bias is None

        x = torch.randn(2, 9, 384, requires_grad=True)
        y = ffn(x)
        expected = ffn.w_down(F.silu(ffn.w_gate(x)) * ffn.w_up(x))
        assert y.shape == (2, 9, 384)
        assert torch.allclose(y, expected, atol=1e-6)
        y.sum().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()

    def test_parallel_linear_scan_fwd_bwd_parity_and_gradcheck(self) -> None:
        from liquid_mania.v4.model.liquid_scan import parallel_linear_scan

        torch.manual_seed(23)
        for seq_len in (1, 2, 3, 7, 8, 15, 16, 17, 63, 129):
            a1 = torch.rand(2, seq_len, 16, dtype=torch.float32) * 0.95
            u1 = torch.randn(2, seq_len, 16, dtype=torch.float32)
            h0_1 = torch.randn(2, 16, dtype=torch.float32)

            for use_init in (False, True):
                a_p = a1.clone().requires_grad_(True)
                u_p = u1.clone().requires_grad_(True)
                h0_p = h0_1.clone().requires_grad_(True) if use_init else None

                a_r = a1.clone().requires_grad_(True)
                u_r = u1.clone().requires_grad_(True)
                h0_r = h0_1.clone().requires_grad_(True) if use_init else None

                y_par = parallel_linear_scan(a_p, u_p, h_init=h0_p)
                y_ref = _naive_linear_scan_ref(a_r, u_r, h_init=h0_r)
                assert torch.allclose(y_par, y_ref, atol=1e-5), (
                    f"L={seq_len}, init={use_init}: fwd max diff={(y_par - y_ref).abs().max().item():.3e}"
                )

                grad_out = torch.randn_like(y_par)
                y_par.backward(grad_out)
                y_ref.backward(grad_out)
                assert a_p.grad is not None and a_r.grad is not None
                assert u_p.grad is not None and u_r.grad is not None
                assert torch.allclose(a_p.grad, a_r.grad, atol=1e-5), (
                    f"L={seq_len}, init={use_init}: grad_a max diff={(a_p.grad - a_r.grad).abs().max().item():.3e}"
                )
                assert torch.allclose(u_p.grad, u_r.grad, atol=1e-5), (
                    f"L={seq_len}, init={use_init}: grad_u max diff={(u_p.grad - u_r.grad).abs().max().item():.3e}"
                )
                if use_init:
                    assert h0_p is not None and h0_r is not None
                    assert h0_p.grad is not None and h0_r.grad is not None
                    assert torch.allclose(h0_p.grad, h0_r.grad, atol=1e-5)

        # Finite-difference torch.autograd.gradcheck in float64 (both with and without h_init)
        a_f64 = (torch.rand(2, 9, 4, dtype=torch.float64) * 0.9 + 0.05).requires_grad_(True)
        u_f64 = torch.randn(2, 9, 4, dtype=torch.float64, requires_grad=True)
        h0_f64 = torch.randn(2, 4, dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(parallel_linear_scan, (a_f64, u_f64), eps=1e-6, atol=1e-5)
        assert torch.autograd.gradcheck(
            parallel_linear_scan, (a_f64, u_f64, h0_f64), eps=1e-6, atol=1e-5
        )

    def test_continuous_liquid_scan_parallel_vs_sequential_and_extra_rate_contract(self) -> None:
        from liquid_mania.v4.model.liquid_scan import ContinuousLiquidScan

        torch.manual_seed(31)
        for reverse in (False, True):
            scan_p = ContinuousLiquidScan(
                d_in=32,
                d_state=24,
                tau_phys_range=(0.01, 1.5),
                tau_beat_range=(0.05, 8.0),
                d_z=8,
                tau_beat_z_range=(8.0, 64.0),
            )
            scan_r = ContinuousLiquidScan(
                d_in=32,
                d_state=24,
                tau_phys_range=(0.01, 1.5),
                tau_beat_range=(0.05, 8.0),
                d_z=8,
                tau_beat_z_range=(8.0, 64.0),
            )
            scan_r.load_state_dict(scan_p.state_dict())

            bsz, seq_len = 2, 37
            lengths = torch.tensor([37, 25], dtype=torch.long)
            x_base = torch.randn(bsz, seq_len, 32)
            dt_sec_base = torch.rand(bsz, seq_len) * 0.06 + 0.002
            dt_beat_base = torch.rand(bsz, seq_len) * 0.25 + 0.005
            extra_base = F.softplus(torch.randn(bsz, seq_len, 8)) * 0.5

            x_p = x_base.clone().requires_grad_(True)
            dt_s_p = dt_sec_base.clone().requires_grad_(True)
            dt_b_p = dt_beat_base.clone().requires_grad_(True)
            ex_p = extra_base.clone().requires_grad_(True)

            x_r = x_base.clone().requires_grad_(True)
            dt_s_r = dt_sec_base.clone().requires_grad_(True)
            dt_b_r = dt_beat_base.clone().requires_grad_(True)
            ex_r = extra_base.clone().requires_grad_(True)

            y_par = scan_p(x_p, dt_s_p, dt_b_p, lengths=lengths, reverse=reverse, extra_rate=ex_p)
            y_ref = _naive_continuous_liquid_scan_ref(
                scan_r, x_r, dt_s_r, dt_b_r, lengths=lengths, reverse=reverse, extra_rate=ex_r
            )
            assert y_par.dtype == torch.float32
            assert torch.allclose(y_par, y_ref, atol=1e-5), (
                f"reverse={reverse}: fwd max diff={(y_par - y_ref).abs().max().item():.3e}"
            )

            grad_out = torch.randn_like(y_par)
            y_par.backward(grad_out)
            y_ref.backward(grad_out)

            assert x_p.grad is not None and x_r.grad is not None
            assert dt_s_p.grad is not None and dt_s_r.grad is not None
            assert dt_b_p.grad is not None and dt_b_r.grad is not None
            assert ex_p.grad is not None and ex_r.grad is not None
            assert torch.allclose(x_p.grad, x_r.grad, atol=1e-5)
            assert torch.allclose(dt_s_p.grad, dt_s_r.grad, atol=1e-5)
            assert torch.allclose(dt_b_p.grad, dt_b_r.grad, atol=1e-5)
            assert torch.allclose(ex_p.grad, ex_r.grad, atol=1e-5)
            for (n1, p1), (n2, p2) in zip(scan_p.named_parameters(), scan_r.named_parameters()):
                assert n1 == n2 and p1.grad is not None and p2.grad is not None
                assert torch.allclose(p1.grad, p2.grad, atol=1e-5), (
                    f"reverse={reverse} param {n1}: max diff={(p1.grad - p2.grad).abs().max().item():.3e}"
                )

            # Verify extra_rate only alters [:d_z] subspace while [d_z:] is bit-identical to extra_rate=None
            with torch.no_grad():
                y_no_ex = scan_p(x_base, dt_sec_base, dt_beat_base, lengths=lengths, reverse=reverse)
                y_with_ex = scan_p(
                    x_base, dt_sec_base, dt_beat_base, lengths=lengths, reverse=reverse, extra_rate=extra_base
                )
                assert torch.equal(y_with_ex[:, :, 8:], y_no_ex[:, :, 8:])
                assert float((y_with_ex[:, :, :8] - y_no_ex[:, :, :8]).abs().max().item()) > 1e-3

            # Verify Decoder Layer-3 tau_beat_z_range initialization on [:d_z]
            tau_b_init = torch.exp(scan_p.log_tau0_beat.detach())
            assert float(tau_b_init[:8].min()) == pytest.approx(8.0, rel=1e-5)
            assert float(tau_b_init[:8].max()) == pytest.approx(64.0, rel=1e-5)

    def test_continuous_liquid_scan_single_step_parity_vs_parallel(self) -> None:
        from liquid_mania.v4.model.liquid_scan import ContinuousLiquidScan

        torch.manual_seed(41)
        scan = ContinuousLiquidScan(
            d_in=48,
            d_state=32,
            tau_phys_range=(0.01, 20.0),
            tau_beat_range=(0.05, 32.0),
            d_z=8,
            tau_beat_z_range=(8.0, 64.0),
        )
        bsz, seq_len = 2, 45
        x = torch.randn(bsz, seq_len, 48)
        dt_sec = torch.rand(bsz, seq_len) * 0.08 + 0.001
        dt_beat = torch.rand(bsz, seq_len) * 0.5 + 0.002
        extra = torch.zeros(bsz, seq_len, 8)
        extra[:, 10, :] = 1.75
        extra[:, 27, :] = 3.20

        with torch.no_grad():
            h_par = scan(x, dt_sec, dt_beat, extra_rate=extra)

            state: torch.Tensor | None = None
            step_outs: list[torch.Tensor] = []
            for k in range(seq_len):
                h_t, state = scan.step(
                    x[:, k],
                    dt_sec[:, k],
                    dt_beat[:, k],
                    state,
                    is_first_step=(k == 0),
                    extra_rate_t=extra[:, k],
                )
                assert h_t.dtype == torch.float32
                assert state.dtype == torch.float32
                step_outs.append(h_t)
            h_step = torch.stack(step_outs, dim=1)
            assert torch.allclose(h_step, h_par, atol=1e-5), (
                f"step vs parallel max diff={(h_step - h_par).abs().max().item():.3e}"
            )

            # Under bf16 AMP, step() must still keep state strictly fp32!
            with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
                h0, st0 = scan.step(x[:, 0], dt_sec[:, 0], dt_beat[:, 0], None, is_first_step=True)
                h1, st1 = scan.step(x[:, 1], dt_sec[:, 1], dt_beat[:, 1], st0, is_first_step=False)
                assert h0.dtype == torch.float32 and st0.dtype == torch.float32
                assert h1.dtype == torch.float32 and st1.dtype == torch.float32

    def test_exp_clamp_overflow_free_backward(self) -> None:
        from liquid_mania.v4.model.liquid_scan import ContinuousLiquidScan

        torch.manual_seed(53)
        scan = ContinuousLiquidScan(
            d_in=32,
            d_state=16,
            tau_phys_range=(2e-3, 30.0),
            tau_beat_range=(0.01, 256.0),
        )
        # Extreme inputs that would overflow exp(x) > fp32 max (~88.7) if clamped outside exp!
        x = (torch.randn(2, 16, 32) * 500.0).requires_grad_(True)
        dt_sec = (torch.rand(2, 16) * 50.0 + 1e-4).requires_grad_(True)
        dt_beat = (torch.rand(2, 16) * 100.0 + 1e-4).requires_grad_(True)

        y = scan(x, dt_sec, dt_beat)
        assert torch.isfinite(y).all(), "Forward produced non-finite values on extreme inputs!"
        y.pow(2).mean().backward()

        assert x.grad is not None and torch.isfinite(x.grad).all()
        assert dt_sec.grad is not None and torch.isfinite(dt_sec.grad).all()
        assert dt_beat.grad is not None and torch.isfinite(dt_beat.grad).all()
        for name, param in scan.named_parameters():
            assert param.grad is not None and torch.isfinite(param.grad).all(), (
                f"Non-finite gradient in {name} under extreme exp(clamp) saturation!"
            )

    def test_separate_dt_sec_and_dt_beat_gradient_flow_slow_tier_bf16_amp(self) -> None:
        from liquid_mania.v4.model.liquid_scan import ContinuousLiquidScan

        torch.manual_seed(61)
        # Slow tier: tau_phys in [2.0, 30.0] s, tau_beat in [8.0, 256.0] beats
        scan = ContinuousLiquidScan(
            d_in=32,
            d_state=32,
            tau_phys_range=(2.0, 30.0),
            tau_beat_range=(8.0, 256.0),
        )
        bsz, seq_len = 2, 48
        x = torch.randn(bsz, seq_len, 32)
        dt_sec = torch.full((bsz, seq_len), 0.010, dtype=torch.float32, requires_grad=True)
        dt_beat = torch.full((bsz, seq_len), 0.025, dtype=torch.float32, requires_grad=True)

        # Sensitivity to dt_sec alone and dt_beat alone
        with torch.no_grad():
            y_base = scan(x, dt_sec, dt_beat)
            y_dt_s = scan(x, dt_sec * 5.0, dt_beat)
            y_dt_b = scan(x, dt_sec, dt_beat * 5.0)
            assert float((y_dt_s - y_base).abs().max().item()) > 1e-4
            assert float((y_dt_b - y_base).abs().max().item()) > 1e-4

        # Under bf16 AMP, Slow tier (tau=30s, tau_beat=256) must retain strictly non-zero finite grads!
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            y_amp = scan(x, dt_sec, dt_beat)
            assert y_amp.dtype == torch.float32
            loss = y_amp.pow(2).mean()
        loss.backward()

        assert dt_sec.grad is not None and torch.isfinite(dt_sec.grad).all()
        assert dt_beat.grad is not None and torch.isfinite(dt_beat.grad).all()
        assert float(dt_sec.grad.abs().max().item()) > 1e-7, "Slow-tier dt_sec grad underflowed!"
        assert float(dt_beat.grad.abs().max().item()) > 1e-7, "Slow-tier dt_beat grad underflowed!"
        assert scan.log_tau0_phys.grad is not None
        assert scan.log_tau0_beat.grad is not None
        assert torch.isfinite(scan.log_tau0_phys.grad).all()
        assert torch.isfinite(scan.log_tau0_beat.grad).all()
        # Check specifically the slowest channels (tau_phys ~ 30 s, tau_beat ~ 256 beats)!
        assert float(scan.log_tau0_phys.grad[-1].abs().item()) > 0.0
        assert float(scan.log_tau0_beat.grad[-1].abs().item()) > 0.0

    def test_padded_batch_vs_single_item_equivalence_scan_and_encoder(self) -> None:
        from liquid_mania.v4.model.liquid_encoder import LiquidEncoder

        torch.manual_seed(71)
        enc = LiquidEncoder(acoustic_dim=32, d_model=64, n_layers=3, d_ff=128)
        enc.eval()

        item_lens = [13, 31, 20]
        max_len = 36
        bsz = len(item_lens)

        # Deliberately fill padded slots with adversarial finite garbage & 0.0 timestamps!
        u_pad = torch.randn(bsz, max_len, 32) * 5.0
        t_pad = torch.zeros(bsz, max_len, dtype=torch.float64)
        b_pad = torch.zeros(bsz, max_len, dtype=torch.float32)

        singles: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for idx, length in enumerate(item_lens):
            u_i = torch.randn(1, length, 32)
            dt_ms = torch.rand(length, dtype=torch.float64) * 40.0 + 2.0
            dt_ms[0] = 0.0
            t_i = torch.cumsum(dt_ms, dim=0).unsqueeze(0)
            b_i = (t_i / 500.0).to(torch.float32)  # 120 BPM
            singles.append((u_i, t_i, b_i))
            u_pad[idx, :length] = u_i[0]
            t_pad[idx, :length] = t_i[0]
            b_pad[idx, :length] = b_i[0]

        lengths = torch.tensor(item_lens, dtype=torch.long)

        # Forward + backward equivalence between padded batch and individual items
        u_pad_req = u_pad.clone().requires_grad_(True)
        e_batch = enc(u_pad_req, t_pad, b_pad, lengths)
        assert e_batch.shape == (bsz, max_len, 64)

        grad_weights = torch.randn_like(e_batch)
        mask_2d = torch.arange(max_len).unsqueeze(0) < lengths.unsqueeze(1)
        # Padded encoder outputs must be exact zeros
        assert float(e_batch[~mask_2d].abs().max().item()) == 0.0
        (e_batch * grad_weights).sum().backward()
        assert u_pad_req.grad is not None
        # Zero gradient leakage into padded inputs!
        assert float(u_pad_req.grad[~mask_2d].abs().max().item()) == 0.0

        max_fwd_diff = 0.0
        max_bwd_diff = 0.0
        for idx, (u_i, t_i, b_i) in enumerate(singles):
            length = item_lens[idx]
            u_i_req = u_i.clone().requires_grad_(True)
            len_i = torch.tensor([length], dtype=torch.long)
            e_single = enc(u_i_req, t_i, b_i, len_i)
            diff = float((e_batch[idx, :length] - e_single[0]).abs().max().item())
            max_fwd_diff = max(max_fwd_diff, diff)
            assert diff < 1e-4, f"Item {idx} padded vs single fwd diff={diff:.3e} >= 1e-4"

            (e_single * grad_weights[idx : idx + 1, :length]).sum().backward()
            assert u_i_req.grad is not None
            g_diff = float((u_pad_req.grad[idx, :length] - u_i_req.grad[0]).abs().max().item())
            max_bwd_diff = max(max_bwd_diff, g_diff)
            assert g_diff < 1e-4, f"Item {idx} padded vs single bwd diff={g_diff:.3e} >= 1e-4"

    def test_beat_phase_features_float64_times_ms_and_dynamic_encode(self) -> None:
        from liquid_mania.v4.model.liquid_encoder import (
            LiquidEncoder,
            compute_beat_phase_features,
            compute_time_and_beat_deltas,
        )

        # 1) Exact 8-dim beat_phase_sin_cos formula and large-beat periodicity
        beats = torch.tensor([[0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 2000.25]], dtype=torch.float32)
        feat = compute_beat_phase_features(beats)
        assert feat.shape == (1, 7, 8)
        assert torch.allclose(feat[0, 0], feat[0, 5], atol=1e-6)  # b=0.0 vs b=4.0
        assert torch.allclose(feat[0, 1], feat[0, 6], atol=1e-5)  # b=0.25 vs b=2000.25
        # Check exact values at b = 0.25:
        # P=0.25 -> 2*pi*1 -> (0, 1); P=0.5 -> pi -> (0, -1); P=1.0 -> pi/2 -> (1, 0); P=4.0 -> pi/8
        expected_q = torch.tensor(
            [
                0.0,
                1.0,
                0.0,
                -1.0,
                1.0,
                0.0,
                math.sin(2.0 * math.pi * 0.25 / 4.0),
                math.cos(2.0 * math.pi * 0.25 / 4.0),
            ],
            dtype=torch.float32,
        )
        assert torch.allclose(feat[0, 1], expected_q, atol=1e-6)

        # 2) float64 times_ms subtraction preserves sub-ULP-fp32 deltas at t ≈ 400,000 ms!
        t_f64 = torch.tensor([[400_000.00, 400_000.01, 400_000.02]], dtype=torch.float64)
        b_f32 = torch.tensor([[800.0, 800.00002, 800.00004]], dtype=torch.float32)
        _, _, dt_fwd, _, dt_rev, _, _ = compute_time_and_beat_deltas(t_f64, b_f32, lengths=None)
        assert dt_fwd.dtype == torch.float32
        assert float(dt_fwd[0, 1]) == pytest.approx(1e-5, rel=1e-4)
        assert float(dt_rev[0, 0]) == pytest.approx(1e-5, rel=1e-4)

        # 3) Dynamic beat_phase inside LiquidEncoder.forward reacts to BeatGrid phase shift
        torch.manual_seed(79)
        enc = LiquidEncoder(acoustic_dim=32, d_model=64, n_layers=2, d_ff=128)
        enc.eval()
        u = torch.randn(1, 16, 32)
        t = torch.arange(16, dtype=torch.float64).unsqueeze(0) * 20.0
        b1 = (t / 500.0).float()
        b2 = b1 + 0.125  # phase shift only (same Δb, different beat phase!)
        with torch.no_grad():
            e1 = enc(u, t, b1, torch.tensor([16]))
            e2 = enc(u, t, b2, torch.tensor([16]))
        assert float((e1 - e2).abs().max().item()) > 1e-3

    def test_unconditional_encoder_budget_timescales_and_grad_checkpoint_non_reentrant(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from liquid_mania.v4.model.liquid_encoder import LiquidEncoder

        # 1) Strictly unconditional API signature (zero style/difficulty/mode/prefix args!)
        forbidden_arg_tokens = ("style", "diff", "mode", "prefix", "cond", "polarity")
        for fn in (LiquidEncoder.__init__, LiquidEncoder.forward):
            params = list(inspect.signature(fn).parameters.keys())
            for pname in params:
                parts = pname.lower().split("_")
                for tok in forbidden_arg_tokens:
                    assert tok not in parts, f"Encoder exposes conditional arg {pname!r}!"

        # 2) Full 6-layer D0 Encoder parameter budget (~10.7M, within [9.5M, 11.8M]) & tier init
        enc_full = LiquidEncoder(acoustic_dim=216, d_model=384, n_layers=6, d_ff=1024)
        n_params = sum(p.numel() for p in enc_full.parameters())
        assert 9_500_000 <= n_params <= 11_800_000, f"Encoder param count {n_params:,} out of 9.5M-11.8M!"

        expected_tiers = [
            ((2e-3, 50e-3), (0.01, 0.25)),
            ((2e-3, 50e-3), (0.01, 0.25)),
            ((0.1, 1.5), (0.5, 4.0)),
            ((0.1, 1.5), (0.5, 4.0)),
            ((2.0, 30.0), (8.0, 256.0)),
            ((2.0, 30.0), (8.0, 256.0)),
        ]
        for layer_idx, ((p_lo, p_hi), (b_lo, b_hi)) in enumerate(expected_tiers):
            blk = enc_full.layers[layer_idx]
            for scan in (blk.fwd_scan, blk.rev_scan):
                tp = torch.exp(scan.log_tau0_phys.detach())
                tb = torch.exp(scan.log_tau0_beat.detach())
                assert float(tp.min()) == pytest.approx(p_lo, rel=1e-5)
                assert float(tp.max()) == pytest.approx(p_hi, rel=1e-5)
                assert float(tb.min()) == pytest.approx(b_lo, rel=1e-5)
                assert float(tb.max()) == pytest.approx(b_hi, rel=1e-5)

        # Verify D1 acoustic_dim=344 constructs cleanly too
        enc_d1 = LiquidEncoder(acoustic_dim=344, d_model=384, n_layers=6, d_ff=1024)
        assert enc_d1.in_proj.in_features == 352

        # 3) grad_checkpoint=True uses torch.utils.checkpoint.checkpoint(..., use_reentrant=False)
        #    and produces identical forward outputs & parameter gradients!
        torch.manual_seed(89)
        enc_no_ckpt = LiquidEncoder(acoustic_dim=32, d_model=64, n_layers=3, d_ff=128, grad_checkpoint=False)
        enc_ckpt = LiquidEncoder(acoustic_dim=32, d_model=64, n_layers=3, d_ff=128, grad_checkpoint=True)
        enc_ckpt.load_state_dict(enc_no_ckpt.state_dict())
        enc_no_ckpt.train()
        enc_ckpt.train()

        ckpt_calls: list[bool] = []
        orig_checkpoint = torch.utils.checkpoint.checkpoint

        def _spy_checkpoint(function, *args, **kwargs):
            ckpt_calls.append(kwargs.get("use_reentrant", True))
            return orig_checkpoint(function, *args, **kwargs)

        monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", _spy_checkpoint)

        u = torch.randn(2, 24, 32)
        t = torch.arange(24, dtype=torch.float64).unsqueeze(0).expand(2, -1) * 15.0
        b = (t / 500.0).float()
        lengths = torch.tensor([24, 18], dtype=torch.long)

        y1 = enc_no_ckpt(u, t, b, lengths)
        y2 = enc_ckpt(u, t, b, lengths)
        assert len(ckpt_calls) == 3, f"Expected 3 checkpointed layers, got {len(ckpt_calls)}"
        assert all(flag is False for flag in ckpt_calls), f"use_reentrant must be False: {ckpt_calls}"
        assert torch.allclose(y1, y2, atol=1e-6)

        grad_out = torch.randn_like(y1)
        y1.backward(grad_out)
        y2.backward(grad_out)
        for (n1, p1), (n2, p2) in zip(enc_no_ckpt.named_parameters(), enc_ckpt.named_parameters()):
            assert n1 == n2 and p1.grad is not None and p2.grad is not None
            assert torch.allclose(p1.grad, p2.grad, atol=1e-5), (
                f"grad_checkpoint mismatch on {n1}: max diff={(p1.grad - p2.grad).abs().max().item():.3e}"
            )

    def test_edge_cases_empty_single_len_validation_and_manual_fp16(self) -> None:
        from liquid_mania.v4.model.layers import RMSNorm, SwiGLU
        from liquid_mania.v4.model.liquid_encoder import (
            LiquidEncoder,
            LiquidEncoderBlock,
            compute_time_and_beat_deltas,
        )
        from liquid_mania.v4.model.liquid_scan import ContinuousLiquidScan, parallel_linear_scan

        # L=0 and L=1 edge cases for scan, deltas, and encoder
        a0 = torch.empty(2, 0, 8, requires_grad=True)
        u0 = torch.empty(2, 0, 8, requires_grad=True)
        h0 = torch.zeros(2, 8, requires_grad=True)
        y0 = parallel_linear_scan(a0, u0, h0)
        assert y0.shape == (2, 0, 8)
        y0.sum().backward()
        assert a0.grad is not None and u0.grad is not None and h0.grad is not None

        enc = LiquidEncoder(acoustic_dim=16, d_model=32, n_layers=2, d_ff=64).eval()
        with torch.no_grad():
            e_empty = enc(
                torch.empty(2, 0, 16),
                torch.empty(2, 0, dtype=torch.float64),
                torch.empty(2, 0),
                torch.tensor([0, 0]),
            )
            assert e_empty.shape == (2, 0, 32)

            e_one = enc(
                torch.randn(2, 1, 16),
                torch.zeros(2, 1, dtype=torch.float64),
                torch.zeros(2, 1),
                torch.tensor([1, 0]),
            )
            assert e_one.shape == (2, 1, 32)
            assert torch.isfinite(e_one).all()
            assert float(e_one[1].abs().max().item()) == 0.0

            # Manual fp16 (no autocast) must keep internal scan fp32 and produce finite fp16 output
            enc_f16 = LiquidEncoder(acoustic_dim=16, d_model=32, n_layers=2, d_ff=64).half().eval()
            u16 = torch.randn(1, 12, 16, dtype=torch.float16)
            t64 = torch.arange(12, dtype=torch.float64).unsqueeze(0) * 20.0
            b32 = (t64 / 500.0).float()
            e16 = enc_f16(u16, t64, b32, torch.tensor([12]))
            assert e16.dtype == torch.float16
            assert torch.isfinite(e16).all()

        # Validation guards
        with pytest.raises(ValueError):
            RMSNorm(0)
        with pytest.raises(ValueError):
            RMSNorm(16, eps=0.0)
        with pytest.raises(ValueError):
            SwiGLU(0, 64)
        with pytest.raises(ValueError):
            LiquidEncoderBlock(d_model=31)
        with pytest.raises(ValueError):
            LiquidEncoder(acoustic_dim=0)
        with pytest.raises(ValueError):
            ContinuousLiquidScan(16, 8, (1.0, 0.5), (0.1, 1.0))
        with pytest.raises(ValueError):
            ContinuousLiquidScan(16, 8, (0.1, 1.0), (0.1, 1.0), d_z=0, tau_beat_z_range=(1.0, 2.0))
        scan_no_z = ContinuousLiquidScan(16, 8, (0.1, 1.0), (0.1, 1.0), d_z=0)
        with pytest.raises(ValueError):
            scan_no_z(torch.randn(1, 4, 16), torch.ones(1, 4), torch.ones(1, 4), extra_rate=torch.ones(1, 4, 2))
        with pytest.raises(ValueError):
            scan_no_z.step(torch.randn(1, 16), torch.ones(1), torch.ones(1), None, is_first_step=False)
        with pytest.raises(ValueError):
            compute_time_and_beat_deltas(torch.zeros(2, 4, dtype=torch.float64), torch.zeros(2, 5))
