"""Unit & integration tests for Liquid-Mania v4 Wave 3 (liquid-v4-model).

Phase 1 (Test Group 1 + AST isolation): Stage-1 chunked strictly causal
complex Gammatone ERB + n_fft=8192 semitone chroma + A1/A2/A3 asynchronous
event trigger frontend (`src/liquid_mania/v4/model/cochlear_async.py`).
Phase 2 (Test Group 2): Stage-2 portable fp32 parallel ContinuousLiquidScan,
RMSNorm/SwiGLU layers, and Unconditional 6-layer 3-timescale Bi-Liquid Encoder.
Phase 3 (Test Groups 3-7): Stage-3/4 Prefix Conditioning, Two-Phase Causal
Liquid Decoder, K=1 SSM Recall, LiquidManiaV4Net, and RTX 4080 CUDA SLA.
"""

from __future__ import annotations

import ast
import contextlib
import inspect
import math
from pathlib import Path
import time
import tracemalloc
from typing import Any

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
    files = sorted(model_dir.glob("*.py")) + [
        Path("src/liquid_mania/v4/structure.py"),
        Path("src/liquid_mania/v4/audio_ssm.py"),
    ]
    assert len(files) >= 4, f"Expected model files + structure.py + audio_ssm.py in {model_dir}"

    forbidden_prefixes = (
        "ncps",
        "beat_this",
        "torchaudio",
        "transformers",
        "muq",
        "musicfm",
        "SongFormer",
        "liquid_mania.protocol",
        "liquid_mania.data",
        "liquid_mania.training",
        "liquid_mania.inference",
    )
    forbidden_substrings = ("v4.eval", "grpo_v3", "structure_songformer", "songformer")
    forbidden_names = {
        "ncps",
        "beat_this",
        "torchaudio",
        "transformers",
        "muq",
        "musicfm",
        "SongFormer",
        "structure_songformer",
        "grpo_v3",
        "flex_attention",
    }

    for fpath in files:
        tree = ast.parse(fpath.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.name
                    for pref in forbidden_prefixes:
                        assert not name.startswith(pref), f"{fpath} imports forbidden {name}"
                    for sub in forbidden_substrings:
                        assert sub not in name.lower(), f"{fpath} imports forbidden {name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for pref in forbidden_prefixes:
                    assert not mod.startswith(pref), f"{fpath} imports from forbidden {mod}"
                for sub in forbidden_substrings:
                    assert sub not in mod.lower(), f"{fpath} imports from forbidden {mod}"
                for alias in node.names:
                    assert alias.name not in forbidden_names, f"{fpath} imports forbidden {alias.name} from {mod}"
                    for sub in forbidden_substrings:
                        assert sub not in alias.name.lower(), f"{fpath} imports forbidden {alias.name} from {mod}"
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


# ===========================================================================
# Shared Phase-3 Synthetic Fixture Helpers
# ===========================================================================


def _make_small_v4_config(**overrides: object):
    from liquid_mania.v4.model.liquid_v4_net import V4ModelConfig

    defaults: dict[str, object] = {
        "d_model": 64,
        "enc_layers": 2,
        "dec_layers": 3,
        "d_ff": 128,
        "n_heads": 4,
        "d_ptr": 32,
        "q_chunk_size": 8,
        "d_z": 16,
    }
    defaults.update(overrides)
    return V4ModelConfig(**defaults)  # type: ignore[arg-type]


def _make_synthetic_batch(
    *,
    enc_lens: list[int],
    note_times_list: list[list[float]],
    bpm: float = 120.0,
    acoustic_dim: int = 216,
    seed: int = 101,
    ssm_override: dict[str, torch.Tensor] | None = None,
    sustain_override: list[tuple[np.ndarray, np.ndarray]] | None = None,
    chord_override: list[np.ndarray] | None = None,
    ssm_disabled: list[bool] | None = None,
    meter: int = 4,
) -> dict[str, torch.Tensor]:
    from liquid_mania.v4.audio_ssm import AudioSSMResult
    from liquid_mania.v4.model.liquid_decoder import build_decoder_step_targets
    from liquid_mania.v4.model.prefix_cond import PrefixVocab
    from liquid_mania.v4.timing.interface import BeatGrid, RedLine

    rng = np.random.default_rng(seed)
    bg = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=bpm, meter=meter)])
    vocab = PrefixVocab()

    bsz = len(enc_lens)
    max_l = max(enc_lens)
    acoustic_u = torch.zeros((bsz, max_l, acoustic_dim), dtype=torch.float32)
    times_ms = torch.zeros((bsz, max_l), dtype=torch.float64)
    beats = torch.zeros((bsz, max_l), dtype=torch.float32)

    built_items: list[dict[str, np.ndarray]] = []
    max_bars = 1
    for b in range(bsz):
        l_b = enc_lens[b]
        n_notes = len(note_times_list[b])
        t_max_note = max(note_times_list[b]) if n_notes > 0 else 1000.0
        t_end = max(t_max_note + 250.0, float(l_b - 1) * 40.0 + 1.0)
        ts = np.linspace(0.0, t_end, l_b, dtype=np.float64)
        bs_arr = bg.ms_to_beat(ts).astype(np.float32)

        acoustic_u[b, :l_b] = torch.from_numpy(rng.standard_normal((l_b, acoustic_dim)).astype(np.float32))
        times_ms[b, :l_b] = torch.from_numpy(ts)
        if l_b < max_l:
            times_ms[b, l_b:] = float(ts[-1])
            beats[b, l_b:] = float(bs_arr[-1])
        beats[b, :l_b] = torch.from_numpy(bs_arr)

        row_ts = np.asarray(note_times_list[b], dtype=np.float64)
        if chord_override is not None:
            chords = chord_override[b].astype(np.int64)
        else:
            chords = rng.integers(0, 15, size=n_notes, dtype=np.int64)
        if sustain_override is not None:
            sg, db = sustain_override[b]
        else:
            sg = np.zeros((n_notes, 4), dtype=bool)
            db = np.zeros((n_notes, 4), dtype=np.float32)

        item = build_decoder_step_targets(
            row_times_ms=row_ts,
            chord_classes=chords,
            sustain_gate=sg,
            dur_beats=db,
            times_ms=ts,
            beat_grid=bg,
        )
        built_items.append(item)
        max_bars = max(max_bars, int(bg.num_bars(t_end)) + 1)

    max_n = max(item["step_type"].size for item in built_items)
    step_type = torch.zeros((bsz, max_n), dtype=torch.long)
    dec_lengths = torch.zeros((bsz,), dtype=torch.long)
    target_k = torch.zeros((bsz, max_n), dtype=torch.long)
    k_anchor = torch.zeros((bsz, max_n), dtype=torch.long)
    t_before_ms = torch.full((bsz, max_n), -1.0, dtype=torch.float64)
    b_before = torch.zeros((bsz, max_n), dtype=torch.float64)
    t_after_ms = torch.zeros((bsz, max_n), dtype=torch.float64)
    b_after = torch.zeros((bsz, max_n), dtype=torch.float64)
    chord_class = torch.zeros((bsz, max_n), dtype=torch.long)
    sustain_gate = torch.zeros((bsz, max_n, 4), dtype=torch.bool)
    dur_beats = torch.zeros((bsz, max_n, 4), dtype=torch.float32)
    step_bars = torch.zeros((bsz, max_n), dtype=torch.long)
    step_beat_in_bar = torch.zeros((bsz, max_n), dtype=torch.float32)
    step_meter = torch.full((bsz, max_n), float(meter), dtype=torch.float32)

    for b, item in enumerate(built_items):
        n_b = item["step_type"].size
        dec_lengths[b] = n_b
        step_type[b, :n_b] = torch.from_numpy(item["step_type"])
        target_k[b, :n_b] = torch.from_numpy(item["target_k"])
        k_anchor[b, :n_b] = torch.from_numpy(item["k_anchor"])
        t_before_ms[b, :n_b] = torch.from_numpy(item["t_before_ms"])
        b_before[b, :n_b] = torch.from_numpy(item["b_before"])
        t_after_ms[b, :n_b] = torch.from_numpy(item["t_after_ms"])
        b_after[b, :n_b] = torch.from_numpy(item["b_after"])
        chord_class[b, :n_b] = torch.from_numpy(item["chord_class"])
        sustain_gate[b, :n_b] = torch.from_numpy(item["sustain_gate"])
        dur_beats[b, :n_b] = torch.from_numpy(item["dur_beats"])
        step_bars[b, :n_b] = torch.from_numpy(item["step_bars"])
        step_beat_in_bar[b, :n_b] = torch.from_numpy(item["step_beat_in_bar"])
        step_meter[b, :n_b] = torch.from_numpy(item["step_meter"])
        if n_b < max_n:
            k_anchor[b, n_b:] = int(item["k_anchor"][-1])
            t_after_ms[b, n_b:] = float(item["t_after_ms"][-1])
            b_after[b, n_b:] = float(item["b_after"][-1])
            t_before_ms[b, n_b:] = float(item["t_after_ms"][-1])
            b_before[b, n_b:] = float(item["b_after"][-1])
            step_bars[b, n_b:] = int(item["step_bars"][-1])

    p_seqs = [
        vocab.encode_tokens(
            vocab.build_prefix_tokens("dan:gamma", "deco_ln_only", "pr_pol:pos", ("tech",))
        )
        for _ in range(bsz)
    ]
    prefix_ids, prefix_mask = vocab.pad_prefix_batch(p_seqs)

    ssm_matched_prior_bar = torch.full((bsz, max_bars), -1, dtype=torch.long)
    ssm_matched_prior_sim = torch.zeros((bsz, max_bars), dtype=torch.float32)
    ssm_novelty = torch.zeros((bsz, max_bars), dtype=torch.float32)
    ssm_n_bars = torch.full((bsz,), max_bars, dtype=torch.long)
    ssm_dis = (
        torch.tensor(ssm_disabled, dtype=torch.bool)
        if ssm_disabled is not None
        else torch.zeros((bsz,), dtype=torch.bool)
    )

    batch: dict[str, torch.Tensor] = {
        "acoustic_u": acoustic_u,
        "times_ms": times_ms,
        "beats": beats,
        "enc_lengths": torch.tensor(enc_lens, dtype=torch.long),
        "prefix_ids": prefix_ids,
        "prefix_mask": prefix_mask,
        "step_type": step_type,
        "dec_lengths": dec_lengths,
        "target_k": target_k,
        "k_anchor": k_anchor,
        "t_before_ms": t_before_ms,
        "b_before": b_before,
        "t_after_ms": t_after_ms,
        "b_after": b_after,
        "chord_class": chord_class,
        "sustain_gate": sustain_gate,
        "dur_beats": dur_beats,
        "step_bars": step_bars,
        "step_beat_in_bar": step_beat_in_bar,
        "step_meter": step_meter,
        "ssm_matched_prior_bar": ssm_matched_prior_bar,
        "ssm_matched_prior_sim": ssm_matched_prior_sim,
        "ssm_novelty": ssm_novelty,
        "ssm_n_bars": ssm_n_bars,
        "ssm_disabled": ssm_dis,
    }
    if ssm_override is not None:
        batch.update(ssm_override)
    _ = AudioSSMResult  # verify import available
    return batch


# ===========================================================================
# Test Group 3: Phase-A Causality, Chunked 1D-Bias Pointer & float64 Bijection
# ===========================================================================


class TestGroup3PhaseAPointerAndBijectiveMonotonicity:
    def test_phase_a_strict_causality_and_padded_tail_masking(self) -> None:
        from liquid_mania.v4.model.liquid_v4_net import LiquidManiaV4Net

        torch.manual_seed(301)
        cfg = _make_small_v4_config()
        model = LiquidManiaV4Net(cfg).eval()

        batch = _make_synthetic_batch(
            enc_lens=[42, 26],
            note_times_list=[
                [120.0, 260.0, 410.0, 620.0, 880.0, 1100.0],
                [80.0, 240.0, 500.0, 740.0],
            ],
            seed=301,
        )

        # 1) score_pointer_step(..., lengths=...) strictly masks padded tails k >= L_b - 1
        with torch.no_grad():
            enc_out = model.encode(
                batch["acoustic_u"], batch["times_ms"], batch["beats"], batch["enc_lengths"]
            )
            enc_k = model.decoder.project_encoder_keys(enc_out)
            q_step = torch.randn(2, cfg.d_ptr)
            t_cur = torch.tensor([100.0, 100.0], dtype=torch.float64)
            b_cur = (t_cur / 500.0).float()

            logits_f32 = model.score_pointer_step(
                q_step, enc_k, batch["times_ms"], batch["beats"], t_cur, b_cur, lengths=batch["enc_lengths"]
            )
            assert logits_f32.shape == (2, 42 + 1)
            # Item 1 has L_1 = 26 -> valid intervals are 0..24; columns 25..40 MUST be masked (-1e9)!
            assert torch.all(logits_f32[1, 25:41] <= -1e8), (
                f"Padded interval tail leaked into W_i: max={logits_f32[1, 25:41].max().item()}"
            )
            # Intervals with t_{k+1} <= t_cur + 1.0 are strictly masked out!
            t_right_0 = batch["times_ms"][0, 1:]
            past_cols = torch.nonzero(t_right_0 <= 101.0, as_tuple=False).squeeze(-1)
            assert past_cols.numel() > 0
            assert torch.all(logits_f32[0, past_cols] <= -1e8)
            # Non-empty W_i keeps both <SKIP_BREAK> (col L-1=41) and <EOS> (col L=42) unmasked
            assert float(logits_f32[0, 41]) > -1e4
            assert float(logits_f32[0, 42]) > -1e4

            # fp16 uses dtype-safe -1e4 (zero overflow to -inf)
            model_f16 = LiquidManiaV4Net(cfg).half().eval()
            logits_f16 = model_f16.score_pointer_step(
                q_step.half(),
                enc_k.half(),
                batch["times_ms"],
                batch["beats"].half(),
                t_cur,
                b_cur.half(),
                lengths=batch["enc_lengths"],
            )
            assert logits_f16.dtype == torch.float16
            assert torch.isfinite(logits_f16).all()
            assert torch.all(logits_f16[1, 25:41] <= -9e3)

        # 2) Strict Phase-A causality: perturbing step i's GT target changes step i pointer logits by EXACT 0.0!
        probe_step = 3
        batch_pert = {k: v.clone() for k, v in batch.items()}
        batch_pert["t_after_ms"][0, probe_step] += 17.5
        batch_pert["b_after"][0, probe_step] += 0.035
        batch_pert["chord_class"][0, probe_step] = (batch_pert["chord_class"][0, probe_step] + 5) % 15
        batch_pert["sustain_gate"][0, probe_step, 0] = True
        batch_pert["dur_beats"][0, probe_step, 0] = 3.5

        with torch.no_grad():
            enc_out = model.encode(
                batch["acoustic_u"], batch["times_ms"], batch["beats"], batch["enc_lengths"]
            )
            enc_k = model.decoder.project_encoder_keys(enc_out)
            h_prev_base = model.decoder.compute_phase_a_queries(enc_out, batch)
            h_prev_pert = model.decoder.compute_phase_a_queries(enc_out, batch_pert)

            # Exact 0.0 perturbation on step i (and all earlier steps <= i)
            assert torch.equal(h_prev_base[:, : probe_step + 1], h_prev_pert[:, : probe_step + 1])
            q_base = model.decoder.project_pointer_query(h_prev_base[:, probe_step])
            q_pert = model.decoder.project_pointer_query(h_prev_pert[:, probe_step])
            p_base = model.score_pointer_step(
                q_base,
                enc_k,
                batch["times_ms"],
                batch["beats"],
                batch["t_before_ms"][:, probe_step],
                batch["b_before"][:, probe_step],
                lengths=batch["enc_lengths"],
            )
            p_pert = model.score_pointer_step(
                q_pert,
                enc_k,
                batch["times_ms"],
                batch["beats"],
                batch["t_before_ms"][:, probe_step],
                batch["b_before"][:, probe_step],
                lengths=batch["enc_lengths"],
            )
            assert float((p_base - p_pert).abs().max().item()) == 0.0
            # Step i+1 MUST react to step i's perturbation!
            assert float((h_prev_base[0, probe_step + 1] - h_prev_pert[0, probe_step + 1]).abs().max().item()) > 1e-4

    def test_chunked_1d_additive_bias_pointer_nll_parity_and_empty_window_eos(self) -> None:
        from liquid_mania.v4.model.liquid_decoder import (
            STEP_EOS,
            STEP_NOTE,
            STEP_SKIP,
            precompute_pointer_chunk_spans,
        )
        from liquid_mania.v4.model.liquid_v4_net import LiquidManiaV4Net

        torch.manual_seed(307)
        cfg = _make_small_v4_config(q_chunk_size=4)
        model = LiquidManiaV4Net(cfg).eval()
        # Non-zero 1D additive relative bias tables to guarantee both tables are exercised!
        with torch.no_grad():
            model.decoder.bias_t_table.copy_(torch.linspace(-0.4, 0.7, 64))
            model.decoder.bias_b_table.copy_(torch.sin(torch.linspace(0.0, 3.14, 64)) * 0.5)

        # Build 2-item batch spanning multiple chunks (N > 12) + push final <EOS> past T_song so W_i = empty!
        notes_0 = [50.0 + 180.0 * i for i in range(14)]
        notes_1 = [90.0 + 210.0 * i for i in range(10)]
        batch = _make_synthetic_batch(enc_lens=[80, 60], note_times_list=[notes_0, notes_1], seed=307)
        # Force item 0's final <EOS> step to have t_before_ms = times_ms[0, 79] -> W_i strictly empty!
        eos_idx_0 = int(batch["dec_lengths"][0].item()) - 1
        assert int(batch["step_type"][0, eos_idx_0].item()) == STEP_EOS
        batch["t_before_ms"][0, eos_idx_0] = float(batch["times_ms"][0, 79].item())
        batch["b_before"][0, eos_idx_0] = float(batch["beats"][0, 79].item())

        # Also test explicit precomputed CPU chunk spans (zero .item() GPU->CPU sync path)
        chunk_k_min, chunk_s_max = precompute_pointer_chunk_spans(
            batch["times_ms"],
            batch["enc_lengths"],
            batch["t_before_ms"],
            batch["step_type"] != 0,
            q_chunk_size=cfg.q_chunk_size,
            w_look_ms=cfg.w_look_sec * 1000.0,
        )
        batch["ptr_chunk_k_min"] = chunk_k_min
        batch["ptr_chunk_s_max"] = chunk_s_max

        out = model(batch)
        ptr_nll = out["pointer_nll"]
        assert ptr_nll.shape == batch["step_type"].shape
        assert ptr_nll.dtype == torch.float32
        assert torch.isfinite(ptr_nll).all()

        # Unchunked exact dense (B, N, L + 1) reference via score_pointer_step()
        with torch.no_grad():
            enc_out = model.encode(
                batch["acoustic_u"], batch["times_ms"], batch["beats"], batch["enc_lengths"]
            )
            enc_k = model.decoder.project_encoder_keys(enc_out)
            h_prev = model.decoder.compute_phase_a_queries(enc_out, batch)
            q_all = model.decoder.project_pointer_query(h_prev)
            bsz, max_n = batch["step_type"].shape
            max_l = batch["times_ms"].shape[1]

            for step_i in range(max_n):
                logits_step = model.score_pointer_step(
                    q_all[:, step_i],
                    enc_k,
                    batch["times_ms"],
                    batch["beats"],
                    batch["t_before_ms"][:, step_i],
                    batch["b_before"][:, step_i],
                    lengths=batch["enc_lengths"],
                )
                log_p = F.log_softmax(logits_step.float(), dim=-1)
                for b in range(bsz):
                    st = int(batch["step_type"][b, step_i].item())
                    if st == 0:
                        assert float(ptr_nll[b, step_i].item()) == 0.0
                        continue
                    if st == STEP_NOTE:
                        tgt = int(batch["target_k"][b, step_i].item())
                    elif st == STEP_SKIP:
                        tgt = max_l - 1
                    else:
                        tgt = max_l
                    ref_nll = float(-log_p[b, tgt].item())
                    assert float(ptr_nll[b, step_i].item()) == pytest.approx(ref_nll, abs=1e-5)

            # Empty W_i check on eos_idx_0: <SKIP_BREAK> (col L-1) MUST ALSO be masked, ONLY <EOS> (col L) legal!
            empty_logits = model.score_pointer_step(
                q_all[:, eos_idx_0],
                enc_k,
                batch["times_ms"],
                batch["beats"],
                batch["t_before_ms"][:, eos_idx_0],
                batch["b_before"][:, eos_idx_0],
                lengths=batch["enc_lengths"],
            )
            assert torch.all(empty_logits[0, : max_l] <= -1e8), (
                "Empty W_i must mask all intervals AND <SKIP_BREAK> (col L-1)!"
            )
            assert float(empty_logits[0, max_l]) > -1e4
            assert float(ptr_nll[0, eos_idx_0].item()) == pytest.approx(0.0, abs=1e-6)

        # Gradients flow cleanly into both 1D bias tables
        loss = ptr_nll.sum()
        loss.backward()
        assert model.decoder.bias_t_table.grad is not None
        assert model.decoder.bias_b_table.grad is not None
        assert torch.isfinite(model.decoder.bias_t_table.grad).all()
        assert torch.isfinite(model.decoder.bias_b_table.grad).all()
        assert float(model.decoder.bias_t_table.grad.abs().sum().item()) > 0.0
        assert float(model.decoder.bias_b_table.grad.abs().sum().item()) > 0.0

    def test_float64_zero_dead_zone_bijective_monotonicity_edge_timestamps(self) -> None:
        from liquid_mania.v4.model.liquid_v4_net import LiquidManiaV4Net

        torch.manual_seed(313)
        cfg = _make_small_v4_config()
        model = LiquidManiaV4Net(cfg).eval()

        # 1) t_0^{gt} = 0.0 ms cleanly reachable from initial t_cur = -1.0 ms
        ts_edge = torch.tensor(
            [[0.0, 60.0, 1000.0, 1060.0, 399_940.0, 400_000.0, 400_060.0]],
            dtype=torch.float64,
        )
        beats_edge = (ts_edge / 500.0).float()
        enc_out = torch.randn(1, 7, cfg.d_model)
        enc_k = model.decoder.project_encoder_keys(enc_out)
        q_step = torch.randn(1, cfg.d_ptr)

        with torch.no_grad():
            logits_t0 = model.score_pointer_step(
                q_step,
                enc_k,
                ts_edge,
                beats_edge,
                torch.tensor([-1.0], dtype=torch.float64),
                torch.tensor([-1.0 / 500.0], dtype=torch.float32),
                lengths=torch.tensor([7]),
            )
            assert float(logits_t0[0, 0]) > -1e4, "Interval k=0 ([0, 60)) must be legal at t_cur=-1.0 ms!"
            t_hat_0, t_lo_0, alpha_0 = model.decoder.predict_sub_interval_time(
                torch.randn(1, cfg.d_model),
                enc_out[:, 0],
                enc_out[:, 1],
                t_k=ts_edge[:, 0],
                t_k_next=ts_edge[:, 1],
                t_cur=torch.tensor([-1.0], dtype=torch.float64),
            )
            assert t_hat_0.dtype == torch.float64
            assert float(t_lo_0[0]) == 0.0
            assert 0.0 < float(alpha_0[0]) < 1.0
            assert 0.0 < float(t_hat_0[0]) < 60.0

            # 2) Multiple notes inside ONE 60 ms heartbeat gap [1000.0, 1060.0) & at t ≈ 400,000 ms!
            for k_gap, t_start_cur in ((2, 999.0), (5, 399_999.0)):
                t_cur_val = t_start_cur
                emitted: list[float] = []
                for step_j in range(4):
                    t_cur_t = torch.tensor([t_cur_val], dtype=torch.float64)
                    b_cur_t = (t_cur_t / 500.0).float()
                    lg = model.score_pointer_step(
                        q_step, enc_k, ts_edge, beats_edge, t_cur_t, b_cur_t, lengths=torch.tensor([7])
                    )
                    assert float(lg[0, k_gap]) > -1e4, f"Gap k={k_gap} closed prematurely at step {step_j}"
                    t_hat, t_lo, _ = model.decoder.predict_sub_interval_time(
                        torch.randn(1, cfg.d_model),
                        enc_out[:, k_gap],
                        enc_out[:, k_gap + 1],
                        t_k=ts_edge[:, k_gap],
                        t_k_next=ts_edge[:, k_gap + 1],
                        t_cur=t_cur_t,
                    )
                    t_val = float(t_hat[0])
                    assert t_hat.dtype == torch.float64
                    assert t_val >= float(t_lo[0]) >= t_cur_val + 1.0
                    assert t_val < float(ts_edge[0, k_gap + 1])
                    if emitted:
                        assert t_val > emitted[-1] + 1.0 - 1e-9
                    emitted.append(t_val)
                    t_cur_val = t_val


# ===========================================================================
# Test Group 4: <SKIP_BREAK>/<EOS> State Machine & Layer-3 z_layer Novelty
# ===========================================================================


class TestGroup4SkipBreakStateMachineAndZLayerNovelty:
    def test_skip_break_and_eos_state_machine_10s_intro_and_8s_mid_break(self) -> None:
        from liquid_mania.v4.model.liquid_decoder import (
            STEP_EOS,
            STEP_NOTE,
            STEP_SKIP,
            build_decoder_step_targets,
        )
        from liquid_mania.v4.model.liquid_v4_net import LiquidManiaV4Net
        from liquid_mania.v4.timing.interface import BeatGrid, RedLine

        torch.manual_seed(401)
        bg = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=120.0, meter=4)])
        # 30 s audio with 60 ms spacing (501 events)
        ts = np.linspace(0.0, 30_001.0, 501, dtype=np.float64)
        # 10 s silent intro (first note @ 10,500 ms), 3 notes, 8 s break (12,000 -> 20,500 ms), 2 notes
        note_times = np.array([10_500.0, 11_250.0, 12_000.0, 20_500.0, 21_000.0], dtype=np.float64)
        chords = np.array([0, 1, 4, 2, 8], dtype=np.int64)
        sg = np.zeros((5, 4), dtype=bool)
        db = np.zeros((5, 4), dtype=np.float32)

        built = build_decoder_step_targets(note_times, chords, sg, db, ts, bg)
        st = built["step_type"]
        # Intro: -1 -> +2500 -> +5000 -> +7500 (7499 + 3000 = 10499 < 10500) -> +10000 (4 skips!)
        # Break: 12000 -> 14500 -> 17000 -> 19500 (3 skips!)
        n_skips = int(np.sum(st == STEP_SKIP))
        n_notes = int(np.sum(st == STEP_NOTE))
        n_eos = int(np.sum(st == STEP_EOS))
        assert n_notes == 5
        assert n_eos == 1
        assert int(st[-1]) == STEP_EOS
        assert n_skips == 7, f"Expected 4 intro + 3 mid-break skips = 7, got {n_skips}"

        # Verify every <SKIP_BREAK> advances t_cur by exactly 2,500 ms
        skip_pos = np.flatnonzero(st == STEP_SKIP)
        assert np.allclose(
            built["t_after_ms"][skip_pos] - built["t_before_ms"][skip_pos], 2500.0, atol=1e-9
        )

        # Forward + backward verify L_time pointer_ce active on SKIP & EOS while Huber masks to NOTE only!
        cfg = _make_small_v4_config()
        model = LiquidManiaV4Net(cfg)
        batch = _make_synthetic_batch(
            enc_lens=[501],
            note_times_list=[note_times.tolist()],
            seed=401,
        )
        out = model(batch)
        is_valid = out["is_valid_step"]
        is_note = out["is_note_step"]
        is_skip_or_eos = is_valid & (~is_note)
        assert int(is_skip_or_eos.sum().item()) >= 7

        # pointer_nll is active and finite on SKIP & EOS steps
        assert torch.all(out["pointer_nll"][is_skip_or_eos] > 0.0)
        # Verify gradients flow from SKIP/EOS pointer_nll ONLY (with NOTE masked out)
        loss_skip_eos = out["pointer_nll"][is_skip_or_eos].mean()
        loss_skip_eos.backward()
        assert model.decoder.ptr_k_skip.grad is not None
        assert model.decoder.ptr_k_eos.grad is not None
        assert float(model.decoder.ptr_k_skip.grad.abs().sum().item()) > 0.0
        assert float(model.decoder.ptr_k_eos.grad.abs().sum().item()) > 0.0

        # Offset loss masked strictly to is_note_step produces zero grad on SKIP/EOS steps
        model.zero_grad(set_to_none=True)
        out2 = model(batch)
        offset_err = (out2["t_hat_ms"] - batch["t_after_ms"]).float()
        offset_loss = (
            F.huber_loss(offset_err, torch.zeros_like(offset_err), reduction="none", delta=2.0)
            * out2["is_note_step"].float()
        ).sum() / out2["is_note_step"].float().sum().clamp_min(1.0)
        offset_loss.backward()
        assert torch.isfinite(offset_loss)
        assert model.decoder.ptr_k_skip.grad is None

    def test_layer3_z_layer_r_nov_before_a_and_u_zero_intrabars_drop_reset_and_bounds(self) -> None:
        from liquid_mania.v4.model.liquid_decoder import compute_crossed_bar_novelty
        from liquid_mania.v4.model.liquid_v4_net import LiquidManiaV4Net

        torch.manual_seed(409)
        cfg = _make_small_v4_config(d_model=64, d_z=16)
        model = LiquidManiaV4Net(cfg).eval()
        layer3 = model.decoder.layers[-1]
        assert layer3.scan.d_z == 16
        assert torch.allclose(layer3.w_nov.detach(), torch.ones(16))
        assert torch.allclose(layer3.b_nov.detach(), torch.full((16,), -2.0))
        tau_z = torch.exp(layer3.scan.log_tau0_beat.detach()[:16])
        assert float(tau_z.min()) == pytest.approx(8.0, rel=1e-5)
        assert float(tau_z.max()) == pytest.approx(64.0, rel=1e-5)

        # 1) Pure helper tests: intra-bar == 0, crossed Drop max, bounds guard bar >= len, octave-relabel 0
        # Bars sequence: [0, 0, 1, 1, 5, 10, 12] with len(v_nov) = 9 (indices 0..8)
        step_bars = torch.tensor([[0, 0, 1, 1, 5, 10, 12]], dtype=torch.long)
        v_nov = torch.tensor([[0.1, 0.2, 0.3, 4.5, 0.4, 0.5, 0.0, 0.0, 2.2]], dtype=torch.float32)
        n_bars = torch.tensor([9], dtype=torch.long)

        bb, v_crossed = compute_crossed_bar_novelty(step_bars, v_nov, n_bars, ssm_disabled=None)
        # step 0 (i=0): 0.0
        # step 1 (0->0 intra-bar): 0.0
        # step 2 (0->1): bar 1 -> 0.2
        # step 3 (1->1 intra-bar): 0.0
        # step 4 (1->5 multi-bar jump): max(v_nov[2..5]) = 4.5!
        # step 5 (5->10 partially past len=9): max(v_nov[6..8]) = 2.2! (NO IndexError!)
        # step 6 (10->12 fully past len=9): valid slice empty -> bb=0.0, v_crossed=0.0!
        assert bb[0].tolist() == [0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0]
        assert v_crossed[0].tolist() == pytest.approx([0.0, 0.0, 0.2, 0.0, 4.5, 2.2, 0.0], abs=1e-6)

        # 2x octave-relabel (ssm_disabled=True) zeroes BOTH bar_boundary and v_nov_crossed!
        bb_dis, v_dis = compute_crossed_bar_novelty(
            step_bars, v_nov, n_bars, ssm_disabled=torch.tensor([True])
        )
        assert float(bb_dis.abs().max().item()) == 0.0
        assert float(v_dis.abs().max().item()) == 0.0

        # 2) Verify r_nov is injected BEFORE BOTH a_i and u_i^{in} on [:d_z] only
        #    and produces exact 0.0 intra-bar change & strong crossed-bar Drop reset!
        x = torch.randn(1, 6, 64)
        dt_s = torch.full((1, 6), 0.1)
        dt_b = torch.full((1, 6), 0.25)
        bars_test = torch.tensor([[2, 2, 2, 3, 3, 4]], dtype=torch.long)
        # Only bar 3 has a Drop peak (v_nov[3] = 6.0); bar 2 intra-bar has huge v_nov[2] = 99.0!
        nov_base = torch.zeros((1, 6), dtype=torch.float32)
        nov_intra = torch.tensor([[0.0, 0.0, 99.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
        nov_drop = torch.tensor([[0.0, 0.0, 0.0, 6.0, 0.0, 0.0]], dtype=torch.float32)
        nb = torch.tensor([6], dtype=torch.long)

        with torch.no_grad():
            r_base = layer3.compute_r_nov(bars_test, nov_base, nb)
            r_intra = layer3.compute_r_nov(bars_test, nov_intra, nb)
            r_drop = layer3.compute_r_nov(bars_test, nov_drop, nb)

            # Zero intra-bar decay: steps 0, 1, 2, 4 have bar_boundary=0 -> r_nov == 0.0 identically!
            assert float(r_intra[:, [0, 1, 2, 4]].abs().max().item()) == 0.0
            assert torch.equal(r_intra, r_base), "Intra-bar novelty must never alter r_nov!"

            # Crossed-bar Drop reset at step 3 (2 -> 3): r_nov[3] = softplus(1.0 * 6.0 - 2.0) = softplus(4.0)
            expected_drop = float(F.softplus(torch.tensor(4.0)).item())
            assert torch.allclose(r_drop[0, 3], torch.full((16,), expected_drop), atol=1e-6)

            # Verify ContinuousLiquidScan uses r_drop BEFORE BOTH a_i and u_i^{in}
            h_base = layer3.scan(x, dt_s, dt_b, extra_rate=r_base)
            h_drop = layer3.scan(x, dt_s, dt_b, extra_rate=r_drop)
            # Channels [d_z:] are bit-identical; channels [:d_z] at step 3 reset strongly!
            assert torch.equal(h_base[:, :, 16:], h_drop[:, :, 16:])
            assert torch.equal(h_base[:, :3, :16], h_drop[:, :3, :16])
            assert float((h_drop[0, 3, :16] - h_base[0, 3, :16]).abs().max().item()) > 1e-2

            # Manual exact check of BOTH a_3 = exp(-r_3) and u_3 = (-expm1(-r_3)) * h_tilde_3 at step 3
            h_tilde, tau_p, tau_b = layer3.scan._project_params(x, torch.float32)
            r3_manual = dt_s[0, 3] / tau_p[0, 3, :16] + dt_b[0, 3] / tau_b[0, 3, :16] + r_drop[0, 3]
            h3_manual = torch.exp(-r3_manual) * h_drop[0, 2, :16] + (-torch.expm1(-r3_manual)) * h_tilde[0, 3, :16]
            assert torch.allclose(h_drop[0, 3, :16], h3_manual, atol=1e-5)


# ===========================================================================
# Test Group 5: DECO_LN Sanitization, Legality, Chord Bitmask & Hitsound
# ===========================================================================


class TestGroup5DecoLNLegalityChordBitmaskAndDecoupledHitsound:
    def test_deco_ln_overlap_first_pre_and_post_jitter_sanitization_and_zero_log0_nan(self) -> None:
        from liquid_mania.v4.model.liquid_v4_net import LiquidManiaV4Net, sanitize_deco_ln_targets
        from liquid_mania.v4.timing.interface import BeatGrid, RedLine

        # 120 BPM -> 1 beat = 500 ms
        bg_1x = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=120.0, meter=4)])
        bg_2x = bg_1x.scale_octave(2.0)  # 240 BPM -> 1 beat = 250 ms
        bg_half = bg_1x.scale_octave(0.5)  # 60 BPM -> 1 beat = 1000 ms

        # Row 0 (t=0): lane 0 has overlapping 750 ms LN (1.5 beats), next lane-0 note at t=350 -> clamped to 349 ms (0.698 beats < 1.0 -> Rice!)
        #              lane 1 has genuine 300 ms stub LN (0.6 beats < 1.0 -> stripped pre-jitter so 2x octave can't make it 1.2 beats!)
        #              lane 2 has clean 700 ms LN (1.4 beats >= 1.0 -> survives pre-jitter, then stripped by 0.5x post-jitter to 0.7 beats!)
        #              lane 3 has clean 1200 ms LN (2.4 beats -> survives BOTH pre-jitter and 0.5x post-jitter as 1.2 beats!)
        row_ts = np.array([0.0, 350.0, 2000.0], dtype=np.float64)
        active = np.array(
            [
                [True, True, True, True],
                [True, False, False, False],
                [False, False, False, True],
            ],
            dtype=bool,
        )
        raw_gate = np.array(
            [
                [True, True, True, True],
                [False, False, False, False],
                [False, False, False, False],
            ],
            dtype=bool,
        )
        raw_end = np.array(
            [
                [750.0, 300.0, 700.0, 1200.0],
                [350.0, 350.0, 350.0, 350.0],
                [2000.0, 2000.0, 2000.0, 2000.0],
            ],
            dtype=np.float64,
        )

        # Pre-jitter sanitization on 1x grid
        gate_pre, end_pre, dur_pre = sanitize_deco_ln_targets(row_ts, active, raw_gate, raw_end, bg_1x)
        assert gate_pre[0].tolist() == [False, False, True, True]
        assert float(end_pre[0, 0]) == 0.0  # converted to Rice
        assert float(end_pre[0, 1]) == 0.0  # stub stripped before 2x doubling!
        assert float(dur_pre[0, 2]) == pytest.approx(1.4, abs=1e-5)
        assert float(dur_pre[0, 3]) == pytest.approx(2.4, abs=1e-5)

        # Post-jitter 2x octave: lane 1 stays Rice because it was stripped pre-jitter!
        gate_2x, _, dur_2x = sanitize_deco_ln_targets(row_ts, active, gate_pre, end_pre, bg_2x)
        assert gate_2x[0].tolist() == [False, False, True, True]
        assert float(dur_2x[0, 2]) == pytest.approx(2.8, abs=1e-5)

        # Post-jitter 0.5x octave: lane 2 shrinks to 0.7 beats < 1.0 -> converted to Rice; lane 3 stays 1.2 beats!
        gate_half, _, dur_half = sanitize_deco_ln_targets(row_ts, active, gate_pre, end_pre, bg_half)
        assert gate_half[0].tolist() == [False, False, False, True]
        assert float(dur_half[0, 3]) == pytest.approx(1.2, abs=1e-5)

        # Zero log(0) NaN on pure-Rice batch (dur_gt == 0.0 everywhere, mask all False)
        torch.manual_seed(501)
        model = LiquidManiaV4Net(_make_small_v4_config())
        batch = _make_synthetic_batch(enc_lens=[40], note_times_list=[[100.0, 300.0, 500.0]], seed=501)
        out = model(batch)
        dur_pred = out["dur_beats_pred"]
        assert float(dur_pred.min().item()) >= 1.0
        assert float(dur_pred.max().item()) <= 16.0
        ln_mask = out["is_note_step"].unsqueeze(-1) & batch["sustain_gate"]
        assert int(ln_mask.sum().item()) == 0
        # Exact §5 formula: clamp dur_gt to [1.0, 16.0] inside log AND mask to ln_mask -> zero log(0) NaN!
        dur_loss = (
            F.huber_loss(
                torch.log(dur_pred),
                torch.log(batch["dur_beats"].clamp(1.0, 16.0)),
                reduction="none",
                delta=0.2,
            )
            * ln_mask.float()
        ).sum() / ln_mask.float().sum().clamp_min(1.0)
        assert float(dur_loss.item()) == 0.0
        assert torch.isfinite(dur_loss)
        (dur_loss + out["pointer_nll"].mean()).backward()
        for p in model.parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all()

    def test_causal_remaining_ln_hold_b_cummax_step_parity_and_step0_unblocked(self) -> None:
        from liquid_mania.v4.model.liquid_decoder import (
            chord_class_to_lane_mask,
            compute_causal_lane_hold_end_b,
            compute_chord_legality_mask,
            compute_remaining_ln_hold_b,
        )

        # 6 steps: step 0 LN on lane 0 (b=0 -> 3.0), step 1 SKIP (b=2.0), step 2 LN on lane 1 (b=2.5 -> 5.5),
        #          step 3 Rice on lane 2 (b=3.5), step 4 LN on lane 0 (b=4.0 -> 14.0), step 5 Rice (b=5.0)
        step_beats = torch.tensor([[0.0, 2.0, 2.5, 3.5, 4.0, 5.0]], dtype=torch.float64)
        is_note = torch.tensor([[True, False, True, True, True, True]], dtype=torch.bool)
        active = torch.tensor(
            [
                [
                    [True, False, False, False],
                    [False, False, False, False],  # SKIP_BREAK
                    [False, True, False, False],
                    [False, False, True, False],
                    [True, False, False, False],
                    [False, False, False, True],
                ]
            ],
            dtype=torch.bool,
        )
        sustain = torch.tensor(
            [
                [
                    [True, False, False, False],
                    [True, True, True, True],  # adversarial non-zero on SKIP_BREAK MUST be ignored!
                    [False, True, False, False],
                    [False, False, False, False],
                    [True, False, False, False],
                    [False, False, False, False],
                ]
            ],
            dtype=torch.bool,
        )
        dur = torch.tensor(
            [
                [
                    [3.0, 0.0, 0.0, 0.0],
                    [9.0, 9.0, 9.0, 9.0],
                    [0.0, 3.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0],
                    [10.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0],
                ]
            ],
            dtype=torch.float32,
        )

        hold_end_par = compute_causal_lane_hold_end_b(step_beats, is_note, active, sustain, dur)
        rem_par = compute_remaining_ln_hold_b(hold_end_par, step_beats)

        # Step 0 must be -inf (unblocked, rem == 0.0, all 15 chord classes legal!)
        assert torch.isneginf(hold_end_par[0, 0]).all()
        assert torch.allclose(rem_par[0, 0], torch.zeros(4))
        legal_0, blocked_0 = compute_chord_legality_mask(hold_end_par[:, 0], step_beats[:, 0], release_buf_b=0.25)
        assert not blocked_0.any()
        assert legal_0.all()

        # Zero step-i leakage: perturbing step 4 dur_beats from 10.0 -> 15.0 MUST NOT change step 4's hold_end_par!
        dur_pert = dur.clone()
        dur_pert[0, 4, 0] = 15.0
        hold_end_pert = compute_causal_lane_hold_end_b(step_beats, is_note, active, sustain, dur_pert)
        assert torch.equal(hold_end_par[:, :5], hold_end_pert[:, :5])
        assert float(hold_end_pert[0, 5, 0]) == 19.0

        # Exact parity vs sequential step-by-step tracking
        cur_end = torch.full((1, 4), float("-inf"), dtype=torch.float64)
        for i in range(6):
            assert torch.equal(hold_end_par[:, i], cur_end), f"Step {i} cummax mismatch!"
            rem_step = compute_remaining_ln_hold_b(cur_end, step_beats[:, i])
            assert torch.allclose(rem_par[:, i], rem_step, atol=1e-7)
            if bool(is_note[0, i]):
                emitted_ln = active[:, i] & sustain[:, i]
                end_i = step_beats[:, i].unsqueeze(-1) + dur[:, i].to(torch.float64)
                cur_end = torch.where(emitted_ln, torch.maximum(cur_end, end_i), cur_end)

        # Verify chord_class_to_lane_mask LSB-first layout
        m = chord_class_to_lane_mask(torch.tensor([0, 1, 4, 8, 14]))
        assert m[0].tolist() == [True, False, False, False]
        assert m[1].tolist() == [False, True, False, False]
        assert m[2].tolist() == [True, False, True, False]
        assert m[3].tolist() == [True, False, False, True]
        assert m[4].tolist() == [True, True, True, True]

    def test_lsb_first_chord_bitmask_post_cfg_legality_cap3_tsong_clamp_and_pure_rice(self) -> None:
        from liquid_mania.v4.model.liquid_decoder import (
            compute_chord_legality_mask,
            enforce_deco_ln_inference_constraints,
            lanes_to_chord_class,
        )
        from liquid_mania.v4.model.liquid_v4_net import (
            LiquidManiaV4Net,
            V4GenerationRequest,
        )
        from liquid_mania.v4.model.prefix_cond import apply_legality_mask, blend_cfg_logits
        from liquid_mania.v4.timing.interface import BeatGrid, RedLine

        # 1) LSB-first bitmask bijective check over all 15 non-empty subsets
        for mask in range(1, 16):
            lanes = [l for l in range(4) if (mask >> l) & 1]
            assert lanes_to_chord_class(lanes) == mask - 1

        # 2) Post-CFG legality mask in fp16 (-1e4), bf16 (-1e9), fp32 (-1e9) -> ZERO NaN!
        hold_end = torch.tensor([[5.0, 5.0, 5.0, float("-inf")]], dtype=torch.float64)
        b_cur = torch.tensor([4.0], dtype=torch.float64)
        legal, blocked = compute_chord_legality_mask(hold_end, b_cur, release_buf_b=0.25)
        assert blocked[0].tolist() == [True, True, True, False]
        # Only lane 3 (mask = 1<<3 = 8, class_id = 7) is legal!
        assert torch.nonzero(legal[0], as_tuple=False).squeeze(-1).tolist() == [7]

        for dtype, expected_fill in ((torch.float16, -1e4), (torch.bfloat16, -1e9), (torch.float32, -1e9)):
            pos_lg = torch.randn(1, 15, dtype=dtype)
            neg_lg = torch.randn(1, 15, dtype=dtype)
            blended = blend_cfg_logits(pos_lg, neg_lg, cfg_scale=1.5)
            masked = apply_legality_mask(blended, legal)
            assert torch.isfinite(masked).all(), f"Non-finite post-CFG masked logits for {dtype}"
            assert float(masked[0, 0]) == pytest.approx(expected_fill, rel=1e-2)
            probs = F.softmax(masked.float(), dim=-1)
            assert torch.isfinite(probs).all()
            assert float(probs[0, 7]) == pytest.approx(1.0, abs=1e-5)

        # 3) Safety fallback when all 4 lanes blocked under release_buf_b=0.25 -> relaxes to 0.0!
        hold_4 = torch.tensor([[3.9, 3.9, 3.9, 3.9]], dtype=torch.float64)
        legal_fb, blocked_fb = compute_chord_legality_mask(hold_4, torch.tensor([4.0], dtype=torch.float64), release_buf_b=0.25)
        assert not blocked_fb.any()
        assert legal_fb.all()

        # 4) Sequential 3-held + 4th-lane <= 3 cap & T_song LN clamp converting < 1.0 beat to Rice!
        bg = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=120.0, meter=4)])  # 1 beat = 500 ms
        # Case A: 3 lanes already blocked -> 4th lane sustain MUST be forced to False (0 new sustains)!
        s_mask_a, end_a, dur_a = enforce_deco_ln_inference_constraints(
            rc_ln_mode="deco_ln_only",
            active_lanes=np.array([False, False, False, True]),
            currently_blocked=np.array([True, True, True, False]),
            sampled_sustain=np.array([False, False, False, True]),
            debiased_logits=np.array([-5.0, -5.0, -5.0, 10.0], dtype=np.float32),
            dur_beats_pred=np.array([2.0, 2.0, 2.0, 4.0], dtype=np.float32),
            t_cur_ms=2000.0,
            b_cur=4.0,
            t_song_ms=10_000.0,
            beat_grid=bg,
        )
        assert s_mask_a.tolist() == [False, False, False, False]
        assert float(dur_a[3]) == 0.0
        assert float(end_a[3]) == 2000.0

        # Case B: 1 lane blocked + 3-lane chord all wanting LN -> retain top-2 highest-logit lanes (total=3)!
        s_mask_b, end_b, dur_b = enforce_deco_ln_inference_constraints(
            rc_ln_mode="deco_ln_only",
            active_lanes=np.array([False, True, True, True]),
            currently_blocked=np.array([True, False, False, False]),
            sampled_sustain=np.array([False, True, True, True]),
            debiased_logits=np.array([-9.0, 1.5, 4.2, 2.8], dtype=np.float32),
            dur_beats_pred=np.array([2.0, 2.0, 2.0, 2.0], dtype=np.float32),
            t_cur_ms=2000.0,
            b_cur=4.0,
            t_song_ms=10_000.0,
            beat_grid=bg,
        )
        assert s_mask_b.tolist() == [False, False, True, True]
        assert int(np.sum(np.array([True, False, False, False]) | s_mask_b)) == 3

        # Case C: T_song clamp converts < 1.0 beat LN near song end to Rice, keeps >= 1.0 beat clamped!
        s_mask_c, end_c, dur_c = enforce_deco_ln_inference_constraints(
            rc_ln_mode="deco_ln_only",
            active_lanes=np.array([True, True, False, False]),
            currently_blocked=np.array([False, False, False, False]),
            sampled_sustain=np.array([True, True, False, False]),
            debiased_logits=np.array([5.0, 5.0, -5.0, -5.0], dtype=np.float32),
            dur_beats_pred=np.array([3.0, 3.0, 1.0, 1.0], dtype=np.float32),
            t_cur_ms=9700.0,  # only 300 ms = 0.6 beats left before T_song=10,000 ms!
            b_cur=bg.ms_to_beat(9700.0),
            t_song_ms=10_000.0,
            beat_grid=bg,
        )
        assert s_mask_c.tolist() == [False, False, False, False]
        assert np.allclose(end_c, 9700.0)
        assert np.allclose(dur_c, 0.0)

        # Case D: pure_rice forces 0 LN unconditionally + end-to-end generate() PURE_RICE & DECO_LN invariants!
        torch.manual_seed(509)
        model = LiquidManiaV4Net(_make_small_v4_config()).eval()
        # Bias sustain gate strongly positive to stress-test pure_rice hard 0-LN & deco_ln legality!
        with torch.no_grad():
            model.decoder.sustain_head[-1].bias[:4].fill_(8.0)
            model.decoder.ptr_k_eos.zero_()
            model.decoder.bias_t_table.fill_(8.0)
        wav = _synth_broadband_clicks([200.0, 500.0, 900.0, 1300.0, 1700.0], duration_sec=2.5, sr=SR)
        req_rice = V4GenerationRequest(
            waveform=wav,
            beat_grid=bg,
            diff_token="dan:gamma",
            rc_ln_mode="pure_rice",
            style_tags=("tech",),
            cfg_scale=1.5,
            seed=42,
        )
        chart_rice = model.generate(req_rice, max_steps=60)
        assert np.array_equal(chart_rice.note_end_ms, chart_rice.note_start_ms)

        req_ln = V4GenerationRequest(
            waveform=wav,
            beat_grid=bg,
            diff_token="dan:gamma",
            rc_ln_mode="deco_ln_only",
            style_tags=("tech",),
            cfg_scale=1.5,
            seed=42,
        )
        chart_ln = model.generate(req_ln, max_steps=60)
        for idx in range(chart_ln.note_start_ms.size):
            st_ms = float(chart_ln.note_start_ms[idx])
            en_ms = float(chart_ln.note_end_ms[idx])
            assert en_ms >= st_ms
            if en_ms > st_ms:
                assert en_ms <= 2500.0 + 1e-6
                assert bg.ms_to_beat(en_ms) - bg.ms_to_beat(st_ms) >= 1.0 - 1e-6
        # Check zero same-lane LN overlaps
        for lane in range(4):
            sel = np.flatnonzero(chart_ln.lanes == lane)
            for j in range(sel.size - 1):
                assert float(chart_ln.note_end_ms[sel[j]]) < float(chart_ln.note_start_ms[sel[j + 1]])

    def test_hitsound_volume_encoding_and_strict_emit_emb_decoupling(self) -> None:
        from liquid_mania.v4.model.liquid_decoder import (
            VOLUME_BUCKET_VALUES,
            decode_hitsound_class,
            decode_volume_bucket,
            encode_hitsound_class,
            encode_volume_bucket,
        )
        from liquid_mania.v4.model.liquid_v4_net import LiquidManiaV4Net

        assert VOLUME_BUCKET_VALUES == (15, 35, 55, 75, 95)
        for cls_i in range(8):
            hs = decode_hitsound_class(cls_i)
            assert hs == (cls_i << 1)
            assert encode_hitsound_class(hs) == cls_i
        assert encode_volume_bucket(0) == 0
        assert encode_volume_bucket(1) == 0
        assert encode_volume_bucket(20) == 0
        assert encode_volume_bucket(21) == 1
        assert encode_volume_bucket(40) == 1
        assert encode_volume_bucket(60) == 2
        assert encode_volume_bucket(80) == 3
        assert encode_volume_bucket(100) == 4
        assert [decode_volume_bucket(b) for b in range(5)] == [15, 35, 55, 75, 95]

        # Strict emit_emb decoupling: altering hitsound_head weights MUST change pointer/chord/sustain by EXACT 0.0!
        torch.manual_seed(521)
        model = LiquidManiaV4Net(_make_small_v4_config()).eval()
        batch = _make_synthetic_batch(enc_lens=[36], note_times_list=[[100.0, 300.0, 520.0, 800.0]], seed=521)
        with torch.no_grad():
            out1 = model(batch)
            for p in model.decoder.hitsound_head.parameters():
                p.add_(1.5)
            out2 = model(batch)
            assert torch.equal(out1["pointer_nll"], out2["pointer_nll"])
            assert torch.equal(out1["alpha_pred"], out2["alpha_pred"])
            assert torch.equal(out1["logits_chord"], out2["logits_chord"])
            assert torch.equal(out1["logits_sustain_gate"], out2["logits_sustain_gate"])
            assert torch.equal(out1["dur_beats_pred"], out2["dur_beats_pred"])
            # Hitsound/volume logits themselves DID change!
            assert float((out1["logits_hitsound"] - out2["logits_hitsound"]).abs().max().item()) > 0.1
            assert float((out1["logits_volume"] - out2["logits_volume"]).abs().max().item()) > 0.1


# ===========================================================================
# Test Group 6: CFG, Prefix Dropout/Polarity, K=1 SSM Recall, D1 Guard & Ckpt
# ===========================================================================


class TestGroup6CFGPrefixSSMRecallD1GuardCheckpointAndBudget:
    def test_unconditional_encoder_1x_pass_under_cfg_prefix_dropout_and_pr_polarity(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from liquid_mania.v4.model.liquid_v4_net import LiquidManiaV4Net, V4GenerationRequest
        from liquid_mania.v4.model.prefix_cond import PrefixVocab
        from liquid_mania.v4.timing.interface import BeatGrid, RedLine

        vocab = PrefixVocab()
        assert vocab.pad_id == 0
        assert vocab.id_to_token(0) == "<PAD>"
        assert vocab.format_sunny_token(7.49) == "sunny:7.50"
        assert vocab.format_sunny_token(1.0) == "sunny:2.00"
        assert vocab.format_sunny_token(15.0) == "sunny:12.00"
        assert vocab.flip_pr_polarity("pr_pol:pos") == "pr_pol:neg"
        assert vocab.flip_pr_polarity("pr_pol:neg") == "pr_pol:pos"

        # Disjoint style_tags vs negative_style_tags validation
        with pytest.raises(ValueError):
            vocab.build_cfg_prefix_pair(
                "dan:gamma", "pure_rice", style_tags=("tech", "stream"), negative_style_tags=("stream",)
            )

        # Identical pos/neg (empty style_tags & negative_style_tags) holds diff/rc/pr identical and short-circuits
        pair_same = vocab.build_cfg_prefix_pair("dan:gamma", "pure_rice", style_tags=(), negative_style_tags=())
        assert pair_same.is_identical
        assert pair_same.pos_tokens == ["dan:gamma", "rc_mode:pure_rice", "pr_pol:pos", "style:unk"]
        assert pair_same.neg_tokens == pair_same.pos_tokens

        pair_diff = vocab.build_cfg_prefix_pair(
            "dan:gamma", "deco_ln_only", style_tags=("tech",), negative_style_tags=("chordjack",)
        )
        assert not pair_diff.is_identical
        assert pair_diff.pos_tokens[:3] == pair_diff.neg_tokens[:3]
        assert pair_diff.pos_tokens[3:] == ["style:tech"]
        assert pair_diff.neg_tokens[3:] == ["style:chordjack"]

        # Training dropout: rc_mode and pr_pol NEVER dropped; diff drops ~15%; styles drop all ~20% else per-tag ~25%
        rng = np.random.default_rng(601)
        n_trials = 4000
        diff_dropped = 0
        all_style_dropped = 0
        partial_drop = 0
        for _ in range(n_trials):
            toks = vocab.apply_training_dropout(
                diff_token="dan:gamma",
                rc_ln_mode="deco_ln_only",
                pr_polarity="pr_pol:neg",
                style_tags=("tech", "stream", "broken"),
                rng=rng,
            )
            assert toks[1] == "rc_mode:deco_ln_only"
            assert toks[2] == "pr_pol:neg"
            if toks[0] == "diff:unk":
                diff_dropped += 1
            if toks[3:] == ["style:unk"]:
                all_style_dropped += 1
            elif len(toks[3:]) < 3:
                partial_drop += 1
        assert 0.12 <= diff_dropped / n_trials <= 0.18
        assert 0.18 <= all_style_dropped / n_trials <= 0.25
        assert partial_drop > 1000

        # 1x Encoder pass under CFG + short-circuit at cfg_scale==1.0 or identical prefix + pos-only pointer
        torch.manual_seed(601)
        model = LiquidManiaV4Net(_make_small_v4_config()).eval()
        with torch.no_grad():
            model.decoder.ptr_k_eos.zero_()
            model.decoder.bias_t_table.fill_(8.0)
        bg = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=120.0, meter=4)])
        wav = _synth_broadband_clicks([250.0, 600.0, 1000.0, 1400.0], duration_sec=2.0, sr=SR)

        encode_calls = 0
        orig_encode = model.encode

        def _spy_encode(*args, **kwargs):
            nonlocal encode_calls
            encode_calls += 1
            return orig_encode(*args, **kwargs)

        monkeypatch.setattr(model, "encode", _spy_encode)

        req_cfg = V4GenerationRequest(
            waveform=wav,
            beat_grid=bg,
            diff_token="dan:gamma",
            rc_ln_mode="pure_rice",
            style_tags=("tech",),
            negative_style_tags=("chordjack",),
            cfg_scale=1.5,
            temperature=0.85,
            seed=7,
        )
        chart_cfg = model.generate(req_cfg, max_steps=25)
        assert encode_calls == 1, f"Encoder MUST run exactly 1x under CFG, ran {encode_calls}x!"
        assert chart_cfg.metadata["cfg_two_pass"] is True

        # Short-circuit when cfg_scale == 1.0 or pos_tokens == neg_tokens
        req_sc1 = V4GenerationRequest(
            waveform=wav,
            beat_grid=bg,
            diff_token="dan:gamma",
            rc_ln_mode="pure_rice",
            style_tags=("tech",),
            negative_style_tags=("chordjack",),
            cfg_scale=1.0,
            seed=7,
        )
        chart_sc1 = model.generate(req_sc1, max_steps=25)
        assert chart_sc1.metadata["cfg_two_pass"] is False

        req_sc2 = V4GenerationRequest(
            waveform=wav,
            beat_grid=bg,
            diff_token="dan:gamma",
            rc_ln_mode="pure_rice",
            style_tags=(),
            negative_style_tags=(),
            cfg_scale=1.5,
            seed=7,
        )
        chart_sc2 = model.generate(req_sc2, max_steps=25)
        assert chart_sc2.metadata["cfg_two_pass"] is False

        # Pointer logits come strictly from pos branch (w_cfg = 1.0): greedy step-0 timestamp is invariant to negative_style_tags!
        req_pos_a = V4GenerationRequest(
            waveform=wav,
            beat_grid=bg,
            diff_token="dan:gamma",
            rc_ln_mode="pure_rice",
            style_tags=("tech",),
            negative_style_tags=("chordjack",),
            cfg_scale=2.5,
            temperature=0.0,
            seed=11,
        )
        req_pos_b = V4GenerationRequest(
            waveform=wav,
            beat_grid=bg,
            diff_token="dan:gamma",
            rc_ln_mode="pure_rice",
            style_tags=("tech",),
            negative_style_tags=("stream",),
            cfg_scale=2.5,
            temperature=0.0,
            seed=11,
        )
        ca = model.generate(req_pos_a, max_steps=1)
        cb = model.generate(req_pos_b, max_steps=1)
        if ca.note_start_ms.size > 0 and cb.note_start_ms.size > 0:
            assert float(ca.note_start_ms[0]) == float(cb.note_start_ms[0])

    def test_k1_subchunked_bar_grouped_ssm_recall_causality_edge_cases_and_parity(self) -> None:
        from liquid_mania.v4.model.liquid_decoder import BarGroupedSSMRecall

        torch.manual_seed(613)
        d_model = 64
        recall = BarGroupedSSMRecall(d_model=d_model, n_heads=4, emit_dim=144, dropout_p=0.0).eval()

        # Construct a 1-item sequence with:
        # - bar 0: 70 note steps + 2 interleaved SKIP_BREAK steps (prior bar; only first 64 NOTE steps used!)
        # - bar 2: 0 note steps (empty prior bar!)
        # - bar 6: 80 note steps + 1 SKIP_BREAK step matching prior bar 0 (splits into 64 + 16 sub-chunks!)
        # - bar 7: 3 note steps matching empty prior bar 2 -> 0 residual!
        # - bar 8: 3 note steps with matched_prior_bar == -1 -> 0 residual!
        # - bar 12: 3 note steps with b >= len(matched_prior_bar) (= 10) -> 0 residual!
        bars_list: list[int] = []
        is_note_list: list[bool] = []
        # bar 0: 2 skips + 70 notes
        bars_list.extend([0, 0])
        is_note_list.extend([False, False])
        bars_list.extend([0] * 70)
        is_note_list.extend([True] * 70)
        # bar 6: 80 notes + 1 skip
        bars_list.extend([6] * 80)
        is_note_list.extend([True] * 80)
        bars_list.append(6)
        is_note_list.append(False)
        # bar 7 (matches empty bar 2), bar 8 (matches -1), bar 12 (>= n_bars=10)
        for b_id in (7, 8, 12):
            bars_list.extend([b_id] * 3)
            is_note_list.extend([True] * 3)

        n_steps = len(bars_list)
        h_pre = torch.randn(1, n_steps, d_model)
        emit_emb = torch.randn(1, n_steps, 144)
        step_bars = torch.tensor([bars_list], dtype=torch.long)
        is_note = torch.tensor([is_note_list], dtype=torch.bool)
        beat_in_bar = torch.rand(1, n_steps) * 4.0
        meter = torch.full((1, n_steps), 4.0)

        matched_prior = torch.full((1, 10), -1, dtype=torch.long)
        matched_prior[0, 6] = 0
        matched_prior[0, 7] = 2  # empty bar 2!
        matched_sim = torch.zeros((1, 10), dtype=torch.float32)
        matched_sim[0, 6] = 0.85
        matched_sim[0, 7] = 0.90
        n_bars = torch.tensor([10], dtype=torch.long)

        with torch.no_grad():
            out_par = recall(
                h_pre, emit_emb, is_note, step_bars, beat_in_bar, meter, matched_prior, matched_sim, n_bars
            )
            delta = out_par - h_pre

            # Edge cases MUST yield exact 0.0 residual:
            skip_bar6_idx = 72 + 80
            bar7_slice = slice(skip_bar6_idx + 1, skip_bar6_idx + 4)
            bar8_slice = slice(skip_bar6_idx + 4, skip_bar6_idx + 7)
            bar12_slice = slice(skip_bar6_idx + 7, skip_bar6_idx + 10)
            assert float(delta[0, :72].abs().max().item()) == 0.0  # bar 0 (-1)
            assert float(delta[0, skip_bar6_idx].abs().max().item()) == 0.0  # SKIP_BREAK in matched bar 6
            assert float(delta[0, bar7_slice].abs().max().item()) == 0.0  # 0-note prior bar 2
            assert float(delta[0, bar8_slice].abs().max().item()) == 0.0  # sentinel -1
            assert float(delta[0, bar12_slice].abs().max().item()) == 0.0  # b >= len(matched_prior_bar)

            # Bar 6 (> 64 notes!) MUST have non-zero recall residual
            bar6_notes = slice(72, 72 + 80)
            assert float(delta[0, bar6_notes].abs().max().item()) > 1e-3

            # Verify ONLY first 64 NOTE steps of bar 0 (excluding its 2 SKIPs and notes 65..70) affect bar 6!
            emit_pert_tail = emit_emb.clone()
            emit_pert_tail[0, :2] += 50.0  # bar 0's 2 SKIP_BREAK steps
            emit_pert_tail[0, 2 + 64 : 72] += 50.0  # bar 0's 65th..70th notes
            emit_pert_tail[0, 72:] += 50.0  # bar 6+ future/current steps (strict causality!)
            out_pert_tail = recall(
                h_pre, emit_pert_tail, is_note, step_bars, beat_in_bar, meter, matched_prior, matched_sim, n_bars
            )
            assert torch.equal(out_par, out_pert_tail)

            # SFT sub-chunked (>64 notes) vs single-step incremental inference exact parity!
            kv_src_bar0 = recall.build_kv_source(
                emit_emb[0, 2 : 2 + 64], beat_in_bar[0, 2 : 2 + 64], meter[0, 2 : 2 + 64]
            )
            cached_kv_bar0 = recall.project_kv(kv_src_bar0.unsqueeze(0))
            for q_idx in range(72, 72 + 80):
                out_step = recall.recall_step(h_pre[:, q_idx], cached_kv_bar0, sim_weight=0.85)
                assert torch.allclose(out_step, out_par[:, q_idx], atol=1e-5), (
                    f"Sub-chunk vs step parity mismatch at note {q_idx - 72}"
                )

            # ssm_disabled=True zeroes residual identically
            out_dis = recall(
                h_pre,
                emit_emb,
                is_note,
                step_bars,
                beat_in_bar,
                meter,
                matched_prior,
                matched_sim,
                n_bars,
                ssm_disabled=torch.tensor([True]),
            )
            assert torch.equal(out_dis, h_pre)

    def test_d1_5ch_waveform_mix_slice_before_compute_audio_ssm(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from liquid_mania.v4.model import liquid_v4_net
        from liquid_mania.v4.model.liquid_v4_net import LiquidManiaV4Net, V4GenerationRequest
        from liquid_mania.v4.timing.interface import BeatGrid, RedLine

        torch.manual_seed(619)
        bg = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=120.0, meter=4)])
        drums = _synth_broadband_clicks([300.0, 800.0, 1300.0], duration_sec=2.0, sr=SR)
        bass = _synth_tone(90.0, duration_sec=2.0, sr=SR, amp=0.2)
        zeros = np.zeros_like(drums)
        mix = (drums + bass).astype(np.float32)
        wav_5ch = np.stack([mix, drums, bass, zeros, zeros], axis=0)

        model_d1 = LiquidManiaV4Net(_make_small_v4_config(demucs_variant="D1")).eval()
        model_d0 = LiquidManiaV4Net(_make_small_v4_config(demucs_variant="D0")).eval()

        # Shape validation guards
        with pytest.raises(ValueError):
            model_d1.generate(
                V4GenerationRequest(waveform=mix, beat_grid=bg, diff_token="dan:gamma", rc_ln_mode="pure_rice"),
                max_steps=5,
            )
        with pytest.raises(ValueError):
            model_d0.generate(
                V4GenerationRequest(waveform=wav_5ch, beat_grid=bg, diff_token="dan:gamma", rc_ln_mode="pure_rice"),
                max_steps=5,
            )

        seen_shapes: list[tuple[int, ...]] = []
        orig_compute_ssm = liquid_v4_net.compute_audio_ssm

        def _spy_ssm(waveform, beat_grid, sample_rate=48000, **kwargs):
            seen_shapes.append(tuple(np.asarray(waveform).shape))
            assert np.array_equal(waveform, mix)
            return orig_compute_ssm(waveform, beat_grid, sample_rate=sample_rate, **kwargs)

        monkeypatch.setattr(liquid_v4_net, "compute_audio_ssm", _spy_ssm)

        req_d1 = V4GenerationRequest(
            waveform=wav_5ch,
            beat_grid=bg,
            diff_token="dan:gamma",
            rc_ln_mode="pure_rice",
            cfg_scale=1.0,
            seed=19,
            audio_ssm=None,
        )
        _ = model_d1.generate(req_d1, max_steps=10)
        assert seen_shapes == [(mix.size,)], f"compute_audio_ssm MUST receive 1D mix (S,), got {seen_shapes}"

    def test_checkpoint_weights_only_roundtrip_use_ema_fallback_and_19m_param_budget(
        self, tmp_path: Path
    ) -> None:
        from liquid_mania.v4.model.liquid_v4_net import LiquidManiaV4Net, V4ModelConfig

        # 1) Full default ~19.0M parameter budget (Encoder ~10.7M + Decoder ~8.3M-8.8M)
        full_model = LiquidManiaV4Net(V4ModelConfig())
        enc_params = sum(p.numel() for p in full_model.encoder.parameters())
        dec_params = sum(p.numel() for p in full_model.decoder.parameters())
        total_params = sum(p.numel() for p in full_model.parameters())
        assert 9_500_000 <= enc_params <= 11_800_000, f"Encoder params={enc_params:,}"
        assert 7_500_000 <= dec_params <= 9_500_000, f"Decoder params={dec_params:,}"
        assert 18_000_000 <= total_params <= 21_000_000, f"Total params={total_params:,} outside ~19M budget!"

        # 2) weights_only=True checkpoint save + from_checkpoint(use_ema=True/False) + None EMA fallback
        torch.manual_seed(631)
        small = LiquidManiaV4Net(_make_small_v4_config(trigger_variant="A1", theta_trig=0.28)).eval()
        base_sd = {k: v.detach().clone() for k, v in small.state_dict().items()}
        ema_sd = {k: (v.detach().clone() * 0.5) for k, v in small.state_dict().items()}

        ckpt_path = tmp_path / "v4_model_ema.pt"
        small.save_checkpoint(ckpt_path, ema_state=ema_sd, ablation_meta={"variant": "A1_D0", "step": 4000})

        raw_loaded = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        assert set(raw_loaded.keys()) == {
            "schema_version",
            "model_config",
            "prefix_vocab",
            "weights",
            "ema_weights",
            "ablation_meta",
        }
        assert raw_loaded["schema_version"] == "v4.0"
        assert raw_loaded["ablation_meta"]["variant"] == "A1_D0"

        restored_ema = LiquidManiaV4Net.from_checkpoint(ckpt_path, device="cpu", use_ema=True)
        assert restored_ema.config == small.config
        for k, v in restored_ema.state_dict().items():
            assert torch.equal(v, ema_sd[k]), f"EMA weight mismatch on {k}"

        restored_base = LiquidManiaV4Net.from_checkpoint(ckpt_path, device="cpu", use_ema=False)
        for k, v in restored_base.state_dict().items():
            assert torch.equal(v, base_sd[k]), f"Base weight mismatch on {k}"

        # Fallback to weights when ema_weights is None
        ckpt_no_ema = tmp_path / "v4_model_no_ema.pt"
        small.save_checkpoint(ckpt_no_ema, ema_state=None, ablation_meta={"step": 100})
        restored_fb = LiquidManiaV4Net.from_checkpoint(ckpt_no_ema, device="cpu", use_ema=True)
        for k, v in restored_fb.state_dict().items():
            assert torch.equal(v, base_sd[k])

    def test_prefix_vocab_roundtrip_50_50_diff_sampling_and_validation_guards(self) -> None:
        from liquid_mania.v4.model.liquid_v4_net import V4ModelConfig
        from liquid_mania.v4.model.prefix_cond import PrefixVocab

        vocab = PrefixVocab()
        rebuilt = PrefixVocab.from_tokens(vocab.to_list())
        assert rebuilt.vocab_size == vocab.vocab_size == 77
        ids = vocab.encode_tokens(["dan:alpha", "rc_mode:pure_rice", "pr_pol:pos", "style:tech"])
        assert vocab.decode_ids(ids) == ["dan:alpha", "rc_mode:pure_rice", "pr_pol:pos", "style:tech"]
        assert vocab.format_diff_token(None) == "diff:unk"
        assert vocab.format_diff_token("sunny:7.4") == "sunny:7.50"

        # 50/50 dan vs sunny sampling when both exist + single-source fallbacks
        rng = np.random.default_rng(641)
        dan_cnt = sum(vocab.sample_diff_token("gamma", 7.25, rng=rng).startswith("dan:") for _ in range(1000))
        assert 420 <= dan_cnt <= 580
        assert vocab.sample_diff_token("beta", None, rng=rng) == "dan:beta"
        assert vocab.sample_diff_token(None, 6.1, rng=rng) == "sunny:6.00"
        assert vocab.sample_diff_token(None, None, rng=rng) == "diff:unk"

        # Validation error guards
        with pytest.raises(ValueError):
            PrefixVocab(["not_pad"])
        with pytest.raises(ValueError):
            PrefixVocab(["<PAD>", "a", "a"])
        with pytest.raises(KeyError):
            vocab.token_to_id("style:nonexistent")
        with pytest.raises(IndexError):
            vocab.id_to_token(999)
        with pytest.raises(ValueError):
            vocab.format_dan_token("unknown_tier")
        with pytest.raises(ValueError):
            vocab.format_diff_token("nps:20")
        with pytest.raises(ValueError):
            vocab.format_rc_mode_token("full_ln")
        with pytest.raises(ValueError):
            vocab.format_pr_polarity_token("neutral")
        with pytest.raises(ValueError):
            vocab.normalize_style_tags(["invalid_tag"])
        with pytest.raises(ValueError):
            V4ModelConfig(sample_rate=44100)
        with pytest.raises(ValueError):
            V4ModelConfig(d_model=63, n_heads=3)
        with pytest.raises(ValueError):
            V4ModelConfig(sustain_pos_weight=0.0)


# ===========================================================================
# Test Group 7: RTX 4080 CUDA SLA Benchmark (< 4.0 GB VRAM, < 15 s Latency)
# ===========================================================================


class TestGroup7CudaSLABenchmark:
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_cuda_2500_step_decode_vram_under_4gb_and_latency_under_15s(self) -> None:
        from liquid_mania.v4.model.liquid_v4_net import (
            LiquidManiaV4Net,
            V4GenerationRequest,
            V4ModelConfig,
        )
        from liquid_mania.v4.timing.interface import BeatGrid, RedLine

        device = torch.device("cuda")
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

        torch.manual_seed(701)
        model = LiquidManiaV4Net(V4ModelConfig()).to(device=device, dtype=amp_dtype).eval()
        # Ensure random untrained model executes a genuine full 2,500-step decode across the 3.5-min song
        # (suppressing premature random <EOS> / runaway <SKIP_BREAK> jumps, keeping full CFG + SSM + LN active!)
        with torch.no_grad():
            model.decoder.ptr_k_eos.zero_()
            model.decoder.ptr_k_skip.zero_()
            # Bias pointer towards small forward delta (~30-70 ms/step -> ~100-180 s over 2,500 steps)
            model.decoder.bias_t_table.copy_(torch.linspace(16.0, 0.0, 64, device=device, dtype=amp_dtype))

        # 3.5-minute (210 s) rhythmic 48 kHz track @ 160 BPM
        dur_sec = 210.0
        n_samples = int(dur_sec * SR)
        bg = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=160.0, meter=4)])
        rng = np.random.default_rng(701)
        wav = (0.05 * rng.standard_normal(n_samples)).astype(np.float32)
        # Rhythmic pulses every 93.75 ms (1/4 beat @ 160 BPM)
        step_samp = int(round(0.09375 * SR))
        burst_len = 96
        for start in range(0, n_samples - burst_len, step_samp):
            wav[start : start + burst_len] += 0.45

        req_warm = V4GenerationRequest(
            waveform=wav[: 4 * SR],
            beat_grid=bg,
            diff_token="dan:gamma",
            rc_ln_mode="deco_ln_only",
            style_tags=("tech",),
            negative_style_tags=("chordjack",),
            cfg_scale=1.5,
            temperature=0.85,
            top_p=0.92,
            seed=700,
        )
        _ = model.generate(req_warm, max_steps=16)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

        req_full = V4GenerationRequest(
            waveform=wav,
            beat_grid=bg,
            diff_token="dan:gamma",
            rc_ln_mode="deco_ln_only",
            style_tags=("tech",),
            negative_style_tags=("chordjack",),
            cfg_scale=1.5,
            temperature=0.85,
            top_p=0.92,
            seed=701,
        )
        t0 = time.perf_counter()
        chart = model.generate(req_full, max_steps=2500)
        torch.cuda.synchronize()
        elapsed_sec = time.perf_counter() - t0
        peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)

        assert chart.metadata["cfg_two_pass"] is True
        assert chart.metadata["steps_executed"] == 2500, (
            f"Expected full 2,500-step decode, executed {chart.metadata['steps_executed']} "
            f"(eos_reason={chart.metadata.get('eos_reason')})"
        )
        assert peak_vram_gb < 4.0, f"Peak VRAM {peak_vram_gb:.3f} GB >= 4.0 GB SLA!"
        assert elapsed_sec < 15.0, f"2,500-step latency {elapsed_sec:.3f} s >= 15.0 s SLA!"
        # Structural integrity on full 2,500-step CUDA rollout
        assert chart.note_start_ms.size >= 2000
        assert np.all(np.diff(chart.note_start_ms) >= 0.0)
        ln_idx = np.flatnonzero(chart.note_end_ms > chart.note_start_ms)
        if ln_idx.size > 0:
            dur_b = bg.ms_to_beat(chart.note_end_ms[ln_idx]) - bg.ms_to_beat(chart.note_start_ms[ln_idx])
            assert float(np.min(dur_b)) >= 1.0 - 1e-6


# ===========================================================================
# Static Two-Tier DAG Isolation Gate for src/liquid_mania/v4/training/
# ===========================================================================


def test_static_ast_isolation_v4_training_zero_forbidden_imports() -> None:
    train_dir = Path("src/liquid_mania/v4/training")
    files = sorted(train_dir.glob("*.py"))
    expected = {"__init__.py", "dataset.py", "losses.py", "trainer_sft.py"}
    assert expected.issubset({f.name for f in files}), (
        f"Expected {sorted(expected)} in {train_dir}, got {[f.name for f in files]}"
    )

    forbidden_prefixes = (
        "ncps",
        "beat_this",
        "torchaudio",
        "liquid_mania.protocol",
        "liquid_mania.data",
        "liquid_mania.training",
    )
    forbidden_names = {"ncps", "beat_this", "torchaudio", "grpo_v3", "flex_attention"}

    for fpath in files:
        tree = ast.parse(fpath.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for pref in forbidden_prefixes:
                        assert not alias.name.startswith(pref), f"{fpath} imports forbidden {alias.name}"
                    assert "grpo_v3" not in alias.name, f"{fpath} imports forbidden {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for pref in forbidden_prefixes:
                    assert not mod.startswith(pref), f"{fpath} imports from forbidden {mod}"
                assert "grpo_v3" not in mod, f"{fpath} imports from forbidden {mod}"
                for alias in node.names:
                    assert alias.name not in forbidden_names, f"{fpath} imports forbidden {alias.name} from {mod}"
            elif isinstance(node, ast.Attribute):
                assert node.attr != "flex_attention", f"{fpath} references forbidden flex_attention"


# ===========================================================================
# Test Group 8: Phase-4 Training Pipeline, Tri-Modal Alignment & Bridged Eval
# ===========================================================================


def _write_wav_mono_48k(path: Path, wav: np.ndarray, sr: int = SR) -> None:
    import wave

    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(np.asarray(wav, dtype=np.float32), -1.0, 1.0)
    pcm_i16 = np.round(pcm * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm_i16.tobytes())


def _build_synthetic_canonical_corpus(
    root: Path,
    *,
    n_train: int = 4,
    n_val: int = 2,
    duration_sec: float = 4.0,
    bpm: float = 150.0,
    include_audio_sidecar: bool = True,
) -> dict[str, Any]:
    """Create a minimal canonical v4 Parquet + local WAV + FeatureCache fixture strictly under root."""
    import hashlib
    import pyarrow as pa
    import pyarrow.parquet as pq

    from liquid_mania.v4.dataset.build_sidecar import SUNNY_RATE_ANCHORS
    from liquid_mania.v4.dataset.schema import (
        ablation_subset_pa_schema,
        charts_pa_schema,
        events_pa_schema,
        sidecar_pa_schema,
        songs_pa_schema,
        timing_points_pa_schema,
    )
    from liquid_mania.v4.eval._corpus_io import FeatureCache
    from liquid_mania.v4.eval.audio_salience import PEAK_RISING_EDGE_SHIFT_MS
    from liquid_mania.v4.timing.interface import BeatGrid, RedLine

    canonical_dir = root / "canonical"
    canonical_dir.mkdir(parents=True, exist_ok=True)
    blobs_dir = canonical_dir / "extra_blobs"
    blobs_dir.mkdir(parents=True, exist_ok=True)
    sal_cache_dir = root / "salience_cache"
    fcache = FeatureCache(sal_cache_dir)

    beat_ms = 60000.0 / bpm
    n_beats = int(duration_sec * 1000.0 / beat_ms) - 1
    song_rows: list[dict[str, Any]] = []
    chart_rows: list[dict[str, Any]] = []
    sidecar_rows: list[dict[str, Any]] = []
    audio_sc_rows: list[dict[str, Any]] = []
    tp_rows: list[dict[str, Any]] = []
    ev_by_split: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    subset_rows: list[dict[str, Any]] = []

    total = n_train + n_val
    for idx in range(total):
        split = "train" if idx < n_train else "val"
        cid = f"chart_{split}_{idx:02d}"
        # Alternate .mp3 (with +26ms LAME delay on audio vs notes) and .ogg (0ms)
        is_mp3 = (idx % 2 == 0)
        ext = ".mp3" if is_mp3 else ".ogg"
        true_lag_ms = 29.0 if is_mp3 else 3.0
        click_shift_ms = true_lag_ms + PEAK_RISING_EDGE_SHIFT_MS

        # Click times on every 1/2 beat (stronger on downbeats)
        click_ts = [b * beat_ms + click_shift_ms for b in range(n_beats)]
        click_ts_half = [(b + 0.5) * beat_ms + click_shift_ms for b in range(n_beats)]
        wav = _synth_broadband_clicks(click_ts, duration_sec=duration_sec, sr=SR, amp=0.85)
        wav = np.clip(
            wav + _synth_broadband_clicks(click_ts_half, duration_sec=duration_sec, sr=SR, amp=0.45),
            -0.98,
            0.98,
        ).astype(np.float32)

        rel_wav = f"extra_blobs/song_{idx:02d}.wav"
        wav_path = canonical_dir / rel_wav
        _write_wav_mono_48k(wav_path, wav, sr=SR)
        sha = hashlib.sha256(f"song_{idx:02d}".encode()).hexdigest()

        song_rows.append(
            {
                "audio_sha256": sha,
                "source_root": "extra_blobs",
                "local_blob_relpath": rel_wav,
                "duration_sec": float(duration_sec),
            }
        )

        # Notes: >= 104 notes so note_count >= 100! 4 rows per beat with chords on downbeats/half-beats
        note_rows_this: list[dict[str, Any]] = []
        n_rows_chart = 0
        row_lane_sets: list[tuple[float, set[int]]] = []
        for step_q in range(n_beats * 4):
            t_ms = float(step_q) * (beat_ms / 4.0)
            if t_ms >= duration_sec * 1000.0 - 100.0:
                break
            n_rows_chart += 1
            if step_q % 4 == 0:
                lanes_here = [0, 1, 2]
            elif step_q % 2 == 0:
                lanes_here = [1, 3]
            else:
                lanes_here = [step_q % 4, (step_q + 2) % 4]
            row_lane_sets.append((t_ms, set(lanes_here)))
            is_deco_chart = (idx % 2 == 1)
            for l_i in lanes_here:
                make_ln = is_deco_chart and (step_q == 4 and l_i == 0)
                end_t = t_ms + 1.5 * beat_ms if make_ln else t_ms
                hs_val = 4 if (idx % 2 == 0 and step_q % 4 == 0) else 0
                vol_val = 80 if (idx % 2 == 0 and step_q % 4 == 0) else 50
                note_rows_this.append(
                    {
                        "chart_id": cid,
                        "start_time_ms": t_ms,
                        "end_time_ms": end_t,
                        "lane": l_i,
                        "is_ln": make_ln,
                        "hitsound": hs_val,
                        "normal_set": 1,
                        "addition_set": 1,
                        "sample_index": 0,
                        "volume": vol_val,
                        "filename": None,
                    }
                )

        # Pad unused lanes on existing rows if short duration_sec yields < 104 notes
        for r_i, (t_ms, used_lanes) in enumerate(row_lane_sets):
            if len(note_rows_this) >= 104:
                break
            for cand_l in range(4):
                if cand_l not in used_lanes:
                    used_lanes.add(cand_l)
                    note_rows_this.append(
                        {
                            "chart_id": cid,
                            "start_time_ms": t_ms,
                            "end_time_ms": t_ms,
                            "lane": cand_l,
                            "is_ln": False,
                            "hitsound": 2 if (idx % 2 == 0 and r_i % 3 == 0) else 0,
                            "normal_set": 1,
                            "addition_set": 1,
                            "sample_index": 0,
                            "volume": 75 if (idx % 2 == 0 and r_i % 3 == 0) else 50,
                            "filename": None,
                        }
                    )
                    if len(note_rows_this) >= 104:
                        break

        ev_by_split[split].extend(note_rows_this)
        ln_cnt = sum(1 for r in note_rows_this if r["is_ln"])
        tier = ["dan_single", "tech_pack", "unsubmitted", "ranked", "loved", "graveyard"][idx % 6]
        sr_base = 5.5 + 0.5 * (idx % 4)
        sr_rates = [float(sr_base * r) for r in SUNNY_RATE_ANCHORS]

        chart_rows.append(
            {
                "chart_id": cid,
                "audio_sha256": sha,
                "cluster_id": f"cl_{idx:02d}",
                "pattern_fp": f"fp_{idx:02d}",
                "split": split,
                "source_tier": tier,
                "keycount": 4,
                "duration_sec": float(duration_sec),
                "note_count": len(note_rows_this),
                "grouped_rows_1ms": n_rows_chart,
                "ln_ratio": float(ln_cnt) / float(max(1, len(note_rows_this))),
                "overall_difficulty": 8.0,
                "hp_drain_rate": 8.0,
                "preview_time_ms": 0,
                "audio_filename": f"audio_{idx:02d}{ext}",
                "general_sample_set": "Normal",
                "has_nontrivial_hitsounds": bool(idx % 2 == 0),
                "title": f"Song {idx}",
                "title_unicode": f"Song {idx}",
                "artist": "Synth",
                "artist_unicode": "Synth",
                "creator": "Mapper",
                "version": f"Diff {idx}",
                "beatmap_id": 1000 + idx,
                "beatmapset_id": 2000 + idx,
                "source_origin": "exports_osz",
            }
        )
        sidecar_rows.append(
            {
                "chart_id": cid,
                "sunny_sr": float(sr_base),
                "sunny_sr_rates": sr_rates,
                "dan_tier": "gamma" if idx % 2 == 0 else "alpha",
                "is_vibro_spam": False,
                "ln_median_beats": 1.5 if ln_cnt > 0 else 0.0,
                "ln_stub_frac_095": 0.0,
                "chart_mode_v4": "DECO_LN" if ln_cnt > 0 else "PURE_RC",
                "tags": ["tech", "stream"] if idx % 2 == 0 else ["jumpstream"],
            }
        )
        audio_sc_rows.append(
            {
                "chart_id": cid,
                "pr_corr": -0.45 if idx == 1 else 0.40,
                "is_pitch_relevant": bool(idx % 2 == 0),
            }
        )
        tp_rows.append(
            {
                "chart_id": cid,
                "tp_order": 0,
                "time_ms": 0.0,
                "beat_length_ms": beat_ms,
                "meter": 4,
                "sample_set": 1,
                "sample_index": 0,
                "volume": 80,
                "uninherited": True,
                "effects": 0,
            }
        )
        if split == "train":
            subset_rows.append(
                {
                    "chart_id": cid,
                    "audio_sha256": sha,
                    "cluster_id": f"cl_{idx:02d}",
                    "source_tier": tier,
                    "primary_stratum": "tech_pack:tech",
                }
            )

        # Pre-warm Wave-2 FeatureCache (salience + unshifted raw_grid SSM)
        bg = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=bpm, meter=4)])
        fcache.get_or_compute(sha, bg, audio_loader=None, sample_rate=SR, waveform=wav)

    pq.write_table(pa.Table.from_pylist(song_rows, schema=songs_pa_schema()), canonical_dir / "songs.parquet")
    pq.write_table(pa.Table.from_pylist(chart_rows, schema=charts_pa_schema()), canonical_dir / "charts.parquet")
    pq.write_table(pa.Table.from_pylist(sidecar_rows, schema=sidecar_pa_schema()), canonical_dir / "sidecar_v4.parquet")
    pq.write_table(
        pa.Table.from_pylist(tp_rows, schema=timing_points_pa_schema()), canonical_dir / "timing_points.parquet"
    )
    for sp, evs in ev_by_split.items():
        pq.write_table(
            pa.Table.from_pylist(evs, schema=events_pa_schema()), canonical_dir / f"events_{sp}.parquet"
        )
    pq.write_table(
        pa.Table.from_pylist(subset_rows, schema=ablation_subset_pa_schema()),
        canonical_dir / "ablation_subset_2k.parquet",
    )
    if include_audio_sidecar:
        asc_schema = pa.schema(
            [
                pa.field("chart_id", pa.string(), nullable=False),
                pa.field("pr_corr", pa.float32(), nullable=False),
                pa.field("is_pitch_relevant", pa.bool_(), nullable=False),
            ]
        )
        pq.write_table(
            pa.Table.from_pylist(audio_sc_rows, schema=asc_schema), canonical_dir / "audio_sidecar_v4.parquet"
        )

    return {
        "canonical_dir": canonical_dir,
        "salience_cache_dir": sal_cache_dir,
        "subset_path": canonical_dir / "ablation_subset_2k.parquet",
    }


class TestGroup8Phase4TrainingPipelineAndBridgedEval:
    def test_corpus_eligibility_unsubmitted_and_dual_sampling_caps(self, tmp_path: Path) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        from liquid_mania.v4.dataset.schema import charts_pa_schema, sidecar_pa_schema
        from liquid_mania.v4.training.dataset import (
            V4ChartMeta,
            compute_v4_sampling_weights,
            load_v4_rc_corpus_metadata,
        )

        # Build corpus with valid + invalid edge cases
        cdir = tmp_path / "canon"
        cdir.mkdir(parents=True, exist_ok=True)
        base_chart = {
            "audio_sha256": "a" * 64,
            "cluster_id": "cl_ok",
            "pattern_fp": "fp",
            "split": "train",
            "source_tier": "unsubmitted",
            "keycount": 4,
            "duration_sec": 120.0,
            "note_count": 500,
            "grouped_rows_1ms": 400,
            "ln_ratio": 0.0,
            "overall_difficulty": 8.0,
            "hp_drain_rate": 8.0,
            "preview_time_ms": 0,
            "audio_filename": "song.mp3",
            "general_sample_set": "Normal",
            "has_nontrivial_hitsounds": True,
            "title": "T",
            "title_unicode": "T",
            "artist": "A",
            "artist_unicode": "A",
            "creator": "C",
            "version": "V",
            "beatmap_id": 1,
            "beatmapset_id": 1,
            "source_origin": "exports_osz",
        }
        base_sc = {
            "sunny_sr": 6.5,
            "sunny_sr_rates": [5.7, 6.1, 6.5, 6.9, 7.3, 7.7],
            "dan_tier": "gamma",
            "is_vibro_spam": False,
            "ln_median_beats": 0.0,
            "ln_stub_frac_095": 0.0,
            "chart_mode_v4": "PURE_RC",
            "tags": ["tech"],
        }

        cases = [
            ("ok_unsubmitted", {}, {}),
            ("ok_deco_core", {"source_tier": "dan_single"}, {"chart_mode_v4": "DECO_LN"}),
            ("bad_hybrid", {}, {"chart_mode_v4": "HYBRID"}),
            ("bad_vibro", {}, {"is_vibro_spam": True}),
            ("bad_low_sr", {}, {"sunny_sr": 2.9}),
            ("bad_high_sr", {}, {"sunny_sr": 9.6}),
            ("bad_tachyon", {}, {"dan_tier": "tachyon"}),
            ("bad_low_notes", {"note_count": 99}, {}),
            ("bad_too_many_rows", {"grouped_rows_1ms": 8001}, {}),
        ]
        ch_rows = []
        sc_rows = []
        for cid, ch_ov, sc_ov in cases:
            ch = dict(base_chart, chart_id=cid, **ch_ov)
            sc = dict(base_sc, chart_id=cid, **sc_ov)
            ch_rows.append(ch)
            sc_rows.append(sc)

        pq.write_table(pa.Table.from_pylist(ch_rows, schema=charts_pa_schema()), cdir / "charts.parquet")
        pq.write_table(pa.Table.from_pylist(sc_rows, schema=sidecar_pa_schema()), cdir / "sidecar_v4.parquet")
        # Audio sidecar present for only ok_unsubmitted (pr_corr=-0.42 -> pr_pol:neg), missing for ok_deco_core!
        asc_schema = pa.schema(
            [
                pa.field("chart_id", pa.string(), nullable=False),
                pa.field("pr_corr", pa.float32(), nullable=False),
                pa.field("is_pitch_relevant", pa.bool_(), nullable=False),
            ]
        )
        pq.write_table(
            pa.Table.from_pylist(
                [{"chart_id": "ok_unsubmitted", "pr_corr": -0.42, "is_pitch_relevant": True}],
                schema=asc_schema,
            ),
            cdir / "audio_sidecar_v4.parquet",
        )

        loaded = load_v4_rc_corpus_metadata(cdir, splits=("train",))
        ids = {r.chart_id for r in loaded}
        assert ids == {"ok_unsubmitted", "ok_deco_core"}
        by_id = {r.chart_id: r for r in loaded}
        assert by_id["ok_unsubmitted"].initial_pr_polarity == "pr_pol:neg"
        assert by_id["ok_unsubmitted"].is_pitch_relevant is True
        assert by_id["ok_deco_core"].initial_pr_polarity == "pr_pol:pos"
        assert by_id["ok_deco_core"].is_pitch_relevant is False
        assert len(by_id["ok_deco_core"].sunny_sr_rates) == 6

        # Non-contradictory dual sampling caps:
        # 10 charts in cluster_big (same SR 6.5, Core) vs 1 chart in cluster_single (SR 6.5, Core)
        # + 1 rare chart in sr_9_95 (Core) triggering <= 3.5/N per-chart cap!
        def _mk_meta(cid: str, cl: str, sr: float, tier: str) -> V4ChartMeta:
            return V4ChartMeta(
                chart_id=cid,
                audio_sha256=cid,
                cluster_id=cl,
                split="train",
                source_tier=tier,
                note_count=500,
                grouped_rows_1ms=400,
                duration_sec=120.0,
                audio_filename="a.mp3",
                has_nontrivial_hitsounds=False,
                chart_mode_v4="PURE_RC",
                is_vibro_spam=False,
                sunny_sr=sr,
                sunny_sr_rates=(sr,) * 6,
                dan_tier=None,
                tags=(),
            )

        rows_cap: list[V4ChartMeta] = []
        for i in range(10):
            rows_cap.append(_mk_meta(f"big_{i}", "cluster_big", 6.5, "dan_single"))
        rows_cap.append(_mk_meta("single_core", "cluster_single_core", 6.5, "dan_single"))
        rows_cap.append(_mk_meta("single_unsub", "cluster_single_unsub", 6.5, "unsubmitted"))
        rows_cap.append(_mk_meta("rare_9", "cluster_rare", 9.2, "dan_single"))
        for i in range(6):
            rows_cap.append(_mk_meta(f"mid_{i}", f"cl_mid_{i}", 5.5, "ranked"))

        w = compute_v4_sampling_weights(
            rows_cap, core_multiplier=2.0, max_cluster_mult=2.5, max_oversample_cap=3.5
        )
        n = len(rows_cap)
        assert float(np.sum(w)) == pytest.approx(1.0, abs=1e-9)
        assert float(np.max(w)) <= (3.5 / float(n)) + 1e-9, f"Exceeded 3.5x cap: max={np.max(w)} vs {3.5/n}"
        # Core 2.0x vs unsubmitted 1.0x ratio preserved!
        assert w[10] == pytest.approx(2.0 * w[11], rel=1e-5)
        # 10-chart cluster capped at <= 2.5x single-chart cluster of identical SR/tier!
        big_sum = float(np.sum(w[:10]))
        assert big_sum <= 2.5 * float(w[10]) + 1e-9, f"Cluster cap violated: {big_sum} > 2.5 * {w[10]}"
        assert big_sum == pytest.approx(2.5 * float(w[10]), rel=1e-5)

    def test_discrete_trimodal_lame_lag_estimator_240bpm_anti_aliasing_and_sync_cache(
        self, tmp_path: Path
    ) -> None:
        from liquid_mania.v4.eval._corpus_io import sha256_file
        from liquid_mania.v4.eval.audio_salience import compute_audio_salience
        from liquid_mania.v4.eval.schema import EvalChart
        from liquid_mania.v4.timing.interface import BeatGrid, RedLine
        from liquid_mania.v4.training.dataset import (
            build_or_load_sync_index,
            estimate_discrete_lame_lag_ms,
            load_v4_rc_corpus_metadata,
        )

        # 240 BPM (1 beat = 250 ms, 1/4 beat = 62.5 ms): test anti-aliasing across 0x, 1x, 2x!
        bpm = 240.0
        beat_ms = 60000.0 / bpm  # 250 ms
        q_ms = beat_ms / 4.0  # 62.5 ms
        dur_sec = 4.0
        bg = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=bpm, meter=4)])

        # 1/4-beat stream with jumps (k=2) on downbeats and single notes on off-beats
        starts_l: list[float] = []
        lanes_l: list[int] = []
        for q in range(4, 56):
            t_q = float(q) * q_ms
            if q % 4 == 0:
                starts_l.extend([t_q, t_q])
                lanes_l.extend([0, 3])
            else:
                starts_l.append(t_q)
                lanes_l.append(q % 4)
        s_arr = np.asarray(starts_l, dtype=np.float64)
        chart_240 = EvalChart(
            start_ms=s_arr,
            end_ms=s_arr.copy(),
            lane=np.asarray(lanes_l, dtype=np.uint8),
            is_ln=np.zeros(s_arr.size, dtype=bool),
            hitsound=np.zeros(s_arr.size, dtype=np.uint8),
            volume=np.full(s_arr.size, 80, dtype=np.uint8),
            beat_grid=bg,
        )

        from liquid_mania.v4.eval.audio_salience import PEAK_RISING_EDGE_SHIFT_MS

        def _make_sal(true_lag: float):
            # AudioSalience raw flux peaks ~PEAK_RISING_EDGE_SHIFT_MS (5.2 ms) before physical click onset
            click_lag = true_lag + PEAK_RISING_EDGE_SHIFT_MS
            downbeats = [b * beat_ms + click_lag for b in range(1, 15)]
            halfbeats = [(b + 0.5) * beat_ms + click_lag for b in range(1, 15)]
            quarters = [(b + 0.25) * beat_ms + click_lag for b in range(1, 15)] + [
                (b + 0.75) * beat_ms + click_lag for b in range(1, 15)
            ]
            wav = _synth_broadband_clicks(downbeats, duration_sec=dur_sec, sr=SR, amp=0.90)
            wav += _synth_broadband_clicks(halfbeats, duration_sec=dur_sec, sr=SR, amp=0.50)
            wav += _synth_broadband_clicks(quarters, duration_sec=dur_sec, sr=SR, amp=0.18)
            wav = np.clip(wav, -0.99, 0.99).astype(np.float32)
            return compute_audio_salience(wav, sample_rate=SR)

        # 0x, 1x (+29 ms), and 2x (+52 ms) on .mp3
        for expected_mode, true_lag in (("0x", 3.0), ("1x", 29.0), ("2x", 52.0)):
            sal = _make_sal(true_lag)
            res = estimate_discrete_lame_lag_ms(chart_240, sal, "track.mp3")
            assert res.is_synced is True, f"Failed {expected_mode}: {res}"
            assert res.lame_mode == expected_mode
            assert abs(res.lag_ms - true_lag) <= 4.0, f"{expected_mode}: lag={res.lag_ms} vs {true_lag}"
            assert res.contrast >= 3.0

        # .ogg & .wav strictly locked to 0x: +3 ms passes, +29 ms (1x) REJECTED!
        sal_0x = _make_sal(3.0)
        sal_1x = _make_sal(29.0)
        assert estimate_discrete_lame_lag_ms(chart_240, sal_0x, "track.ogg").is_synced is True
        assert estimate_discrete_lame_lag_ms(chart_240, sal_0x, "track.wav").is_synced is True
        res_ogg_1x = estimate_discrete_lame_lag_ms(chart_240, sal_1x, "track.ogg")
        assert res_ogg_1x.is_synced is False
        res_wav_1x = estimate_discrete_lame_lag_ms(chart_240, sal_1x, "track.wav")
        assert res_wav_1x.is_synced is False

        # Out-of-window peak (-42 ms) & flat zero-contrast salience rejected
        res_oob = estimate_discrete_lame_lag_ms(chart_240, _make_sal(-42.0), "track.mp3")
        assert res_oob.is_synced is False
        sal_flat = compute_audio_salience(np.zeros(int(dur_sec * SR), dtype=np.float32), sample_rate=SR)
        res_flat = estimate_discrete_lame_lag_ms(chart_240, sal_flat, "track.mp3")
        assert res_flat.is_synced is False

        # Lazy <cache_dir>/sync_index_v4.parquet write & reload with ZERO mutation to audio_sidecar_v4.parquet!
        fix = _build_synthetic_canonical_corpus(tmp_path / "syn", n_train=2, n_val=1)
        asc_path = fix["canonical_dir"] / "audio_sidecar_v4.parquet"
        asc_sha_before = sha256_file(asc_path)
        meta_all = load_v4_rc_corpus_metadata(fix["canonical_dir"], splits=("train", "val"))
        cache_dir = tmp_path / "stage1_cache"

        idx1 = build_or_load_sync_index(
            meta_all,
            canonical_dir=fix["canonical_dir"],
            salience_cache_dir=fix["salience_cache_dir"],
            cache_dir=cache_dir,
        )
        sync_pq = cache_dir / "sync_index_v4.parquet"
        assert sync_pq.is_file()
        assert len(idx1) == len(meta_all)
        assert all(e.is_synced for e in idx1.values())
        assert sha256_file(asc_path) == asc_sha_before, "audio_sidecar_v4.parquet MUST NOT be mutated!"

        # Reload purely from cached parquet without touching salience cache!
        idx2 = build_or_load_sync_index(
            meta_all,
            canonical_dir=fix["canonical_dir"],
            salience_cache_dir=tmp_path / "nonexistent_sal_cache",
            cache_dir=cache_dir,
        )
        assert set(idx2.keys()) == set(idx1.keys())
        for cid in idx1:
            assert idx2[cid].shift_ms == pytest.approx(idx1[cid].shift_ms, abs=1e-9)

    def test_varispeed_early_clamp_stage1_cache_raw_grid_ssm_and_dataset_collate(
        self, tmp_path: Path
    ) -> None:
        from liquid_mania.v4.dataset.audio_loader import AudioLoader
        from liquid_mania.v4.dataset.build_sidecar import SUNNY_RATE_ANCHORS
        from liquid_mania.v4.model.cochlear_async import CochlearFrontendConfig, frontend_cfg_hash
        from liquid_mania.v4.model.liquid_v4_net import LiquidManiaV4Net
        from liquid_mania.v4.training.dataset import (
            Stage1FeatureCache,
            V4SFTDataset,
            apply_trimodal_alignment_to_notes,
            build_or_load_sync_index,
            collate_v4_sft_batch,
            load_v4_rc_corpus_metadata,
            resample_varispeed_anchor,
        )

        # 1) Early [0, 15) ms note shifted negatively clamps safely to >= 0.0 ms with end >= start
        s_al, e_al, keep = apply_trimodal_alignment_to_notes(
            np.array([4.0, 12.0, 200.0], dtype=np.float64),
            np.array([4.0, 600.0, 200.0], dtype=np.float64),
            shift_ms=-8.0,
        )
        assert keep.tolist() == [True, True, True]
        assert s_al.tolist() == pytest.approx([0.0, 4.0, 192.0])
        assert float(e_al[0]) >= float(s_al[0])
        assert float(e_al[1]) == pytest.approx(592.0)

        # 2) 6-anchor polyphase resampling for 1D (D0) & 5-ch (D1)
        wav_1d = _synth_broadband_clicks([250.0, 500.0], duration_sec=1.0, sr=SR)
        wav_5ch = np.stack([wav_1d] * 5, axis=0)
        for rate in SUNNY_RATE_ANCHORS:
            r1 = resample_varispeed_anchor(wav_1d, rate)
            r5 = resample_varispeed_anchor(wav_5ch, rate)
            assert r1.ndim == 1 and r5.shape == (5, r1.shape[0])
            expected_len = int(round(wav_1d.shape[0] / rate))
            assert abs(r1.shape[0] - expected_len) <= 16
            assert np.all(np.isfinite(r5))

        # 3) Lock-free write-once Stage1FeatureCache keyed by (sha, rate_pct, frontend_cfg_hash) + cap!
        fcfg = CochlearFrontendConfig()
        fhash = frontend_cfg_hash(fcfg)
        s1_cache = Stage1FeatureCache(tmp_path / "s1_cap", max_gb=0.0004)  # ~400 KB cap
        t_arr = np.linspace(0.0, 2001.0, 600, dtype=np.float64)
        u_arr = np.ones((600, 216), dtype=np.float32) * 0.25  # ~259 KB in float16
        assert s1_cache.save("sha_1", 100, fhash, t_arr, u_arr, 2000.0) is True
        loaded_s1 = s1_cache.load("sha_1", 100, fhash)
        assert loaded_s1 is not None
        assert np.array_equal(loaded_s1[0], t_arr)
        assert np.allclose(loaded_s1[1], u_arr, atol=1e-3)
        # Different rate_pct misses cleanly
        assert s1_cache.load("sha_1", 112, fhash) is None
        # Second save pushes past 400 KB cap -> third save skipped (populate-until-cap, zero eviction!)
        s1_cache.save("sha_2", 100, fhash, t_arr, u_arr, 2000.0)
        assert s1_cache.save("sha_3", 100, fhash, t_arr, u_arr, 2000.0) is False
        assert s1_cache.load("sha_1", 100, fhash) is not None

        # 4) V4SFTDataset end-to-end (varispeed drops dan->anchor sunny, mirror flips pr_pol,
        #    octave relabel zeroes ssm_disabled, raw_grid bar lookup at t*rate - shift_ms, forward passes!)
        fix = _build_synthetic_canonical_corpus(tmp_path / "ds", n_train=2, n_val=1)
        meta_tr = load_v4_rc_corpus_metadata(fix["canonical_dir"], splits=("train",))
        cache_dir = tmp_path / "ds_cache"
        sync_idx = build_or_load_sync_index(
            meta_tr,
            canonical_dir=fix["canonical_dir"],
            salience_cache_dir=fix["salience_cache_dir"],
            cache_dir=cache_dir,
        )
        audio_loader = AudioLoader(mode="local_ref", canonical_dir=fix["canonical_dir"])
        model_cfg = _make_small_v4_config()

        # Force varispeed=1.0, mirror=1.0, grid_jitter=1.0, octave_relabel=1.0 to assert every augmentation!
        ds_aug = V4SFTDataset(
            meta_tr,
            sync_index=sync_idx,
            canonical_dir=fix["canonical_dir"],
            audio_loader=audio_loader,
            salience_cache_dir=fix["salience_cache_dir"],
            cache_dir=cache_dir,
            model_config=model_cfg,
            is_train=True,
            p_varispeed=1.0,
            p_mirror=1.0,
            p_grid_jitter=1.0,
            p_octave_relabel=1.0,
            p_diff_drop=0.0,
            seed=77,
        )
        item0 = ds_aug[0]
        assert item0["rate"] != 1.0 and item0["rate"] in SUNNY_RATE_ANCHORS
        assert item0["ssm_disabled"] is True
        # Varispeed dropped dan:* -> sunny:<anchor_bin>!
        from liquid_mania.v4.model.prefix_cond import PrefixVocab

        vocab = PrefixVocab()
        toks0 = vocab.decode_ids(item0["prefix_ids"])
        assert toks0[0].startswith("sunny:"), f"Expected varispeed to drop dan->sunny, got {toks0[0]}"
        # Mirror flipped initial pr_pol:pos -> pr_pol:neg (idx 0 had pr_corr=+0.40 -> pos -> mirrored neg!)
        assert toks0[2] == "pr_pol:neg"
        # Raw grid bar invariant: step_bars == raw_grid.bar_index(t_after_ms * rate - shift_ms)!
        raw_grid = ds_aug.get_raw_grid(meta_tr[0].chart_id)
        expected_bars = raw_grid.bar_index(item0["t_after_ms"] * item0["rate"] - item0["shift_ms"])
        assert np.array_equal(item0["step_bars"], expected_bars)

        # Collate 2 items and run through real LiquidManiaV4Net.forward(batch)!
        item1 = ds_aug[1]
        batch = collate_v4_sft_batch([item0, item1], q_chunk_size=model_cfg.q_chunk_size)
        model = LiquidManiaV4Net(model_cfg)
        out = model(batch)
        assert torch.isfinite(out["pointer_nll"]).all()
        assert batch["is_deco_ln"].shape == (2,)
        assert batch["has_nontrivial_hitsounds"].shape == (2,)
        assert batch["target_hitsound"].shape == batch["step_type"].shape
        assert batch["target_volume"].shape == batch["step_type"].shape
        assert batch["active_lanes"].shape == (*batch["step_type"].shape, 4)

    def test_windowed_length_bucket_sampler_micro_splitting_and_grad_accum_parity(self) -> None:
        from liquid_mania.v4.model.liquid_v4_net import LiquidManiaV4Net
        from liquid_mania.v4.training.dataset import (
            V4WindowedLengthBucketBatchSampler,
            split_batch_to_token_budget,
        )
        from liquid_mania.v4.training.losses import compute_v4_sft_losses

        # 1) V4WindowedLengthBucketBatchSampler buckets by L_est + 4*N deterministically
        n_items = 64
        costs = [float(2000 + (i % 16) * 1500) for i in range(n_items)]
        weights = np.ones(n_items, dtype=np.float64) / float(n_items)
        sampler_a = V4WindowedLengthBucketBatchSampler(
            weights=weights, length_costs=costs, batch_size=4, num_samples=64, window_size=32, seed=42
        )
        sampler_b = V4WindowedLengthBucketBatchSampler(
            weights=weights, length_costs=costs, batch_size=4, num_samples=64, window_size=32, seed=42
        )
        batches_a = list(sampler_a)
        batches_b = list(sampler_b)
        assert batches_a == batches_b
        assert len(batches_a) == 16
        assert all(len(b) == 4 for b in batches_a)
        mean_spread = float(np.mean([max(costs[i] for i in b) - min(costs[i] for i in b) for b in batches_a]))
        assert mean_spread < 6000.0, f"Windowed bucketing failed to tighten cost spread: {mean_spread}"

        # 2) Dual-budget runtime micro-splitting (max_n_budget=18000, max_l_budget=96000)
        ok_items = [{"id": i, "enc_len": 12000, "dec_len": 3000} for i in range(4)]
        assert len(split_batch_to_token_budget(ok_items, max_n_budget=18000, max_l_budget=96000)) == 1

        over_n = [{"id": i, "enc_len": 10000, "dec_len": 6000} for i in range(4)]
        subs_n = split_batch_to_token_budget(over_n, max_n_budget=18000, max_l_budget=96000)
        assert [len(s) for s in subs_n] == [2, 2]
        assert sorted(x["id"] for s in subs_n for x in s) == [0, 1, 2, 3]

        over_l = [{"id": i, "enc_len": 30000, "dec_len": 1000} for i in range(4)]
        subs_l = split_batch_to_token_budget(over_l, max_n_budget=18000, max_l_budget=96000)
        assert [len(s) for s in subs_l] == [2, 2]

        extreme = [
            {"id": 0, "enc_len": 10000, "dec_len": 2000},
            {"id": 1, "enc_len": 10000, "dec_len": 2000},
            {"id": 2, "enc_len": 10000, "dec_len": 9500},
            {"id": 3, "enc_len": 10000, "dec_len": 9500},
        ]
        subs_ex = split_batch_to_token_budget(extreme, max_n_budget=18000, max_l_budget=96000)
        assert [len(s) for s in subs_ex] == [2, 1, 1]
        for s in subs_ex:
            if len(s) > 1:
                assert len(s) * max(x["dec_len"] for x in s) <= 18000
                assert len(s) * max(x["enc_len"] for x in s) <= 96000

        # 3) Exact gradient accumulation parity with len(sub_batch) / eff_batch_size scaling
        torch.manual_seed(811)
        cfg = _make_small_v4_config()
        model_full = LiquidManiaV4Net(cfg).eval()
        model_split = LiquidManiaV4Net(cfg).eval()
        model_split.load_state_dict(model_full.state_dict())

        # Equal-length items so per-step mean over batch matches mean of sub-batch means exactly
        b_full = _make_synthetic_batch(
            enc_lens=[40, 40, 40, 40],
            note_times_list=[
                [100.0, 300.0, 600.0],
                [120.0, 340.0, 620.0],
                [150.0, 380.0, 650.0],
                [180.0, 400.0, 700.0],
            ],
            seed=811,
        )
        b_full["is_deco_ln"] = torch.tensor([False, False, False, False])
        b_full["has_nontrivial_hitsounds"] = torch.tensor([False, False, False, False])
        b_full["target_hitsound"] = torch.zeros_like(b_full["step_type"])
        b_full["target_volume"] = torch.zeros_like(b_full["step_type"])

        loss_full = compute_v4_sft_losses(model_full(b_full), b_full).total
        loss_full.backward()

        eff_b = 4
        for sl in (slice(0, 2), slice(2, 3), slice(3, 4)):
            sub_b = {
                k: (v[sl] if isinstance(v, torch.Tensor) and v.shape[0] == 4 else v)
                for k, v in b_full.items()
            }
            sub_b.pop("ptr_chunk_k_min", None)
            sub_b.pop("ptr_chunk_s_max", None)
            sub_len = int(sub_b["step_type"].shape[0])
            l_sub = compute_v4_sft_losses(model_split(sub_b), sub_b).total * (float(sub_len) / float(eff_b))
            l_sub.backward()

        for (n1, p1), (_, p2) in zip(model_full.named_parameters(), model_split.named_parameters()):
            if p1.grad is not None and p2.grad is not None:
                assert torch.allclose(p1.grad, p2.grad, atol=1e-4, rtol=1e-3), f"Grad mismatch on {n1}"

    def test_3loss_sft_exact_weighting_zero_log0_nan_and_strict_masking(self) -> None:
        from liquid_mania.v4.model.liquid_v4_net import LiquidManiaV4Net
        from liquid_mania.v4.training.losses import compute_v4_sft_losses

        torch.manual_seed(821)
        cfg = _make_small_v4_config()
        model = LiquidManiaV4Net(cfg)

        # Case A: PURE_RC + flat hitsounds -> zero sustain/dur/hitsound losses, zero log(0) NaN, zero hitsound grad!
        b_rice = _make_synthetic_batch(enc_lens=[40], note_times_list=[[100.0, 350.0, 700.0]], seed=821)
        b_rice["is_deco_ln"] = torch.tensor([False])
        b_rice["has_nontrivial_hitsounds"] = torch.tensor([False])
        b_rice["target_hitsound"] = torch.zeros_like(b_rice["step_type"])
        b_rice["target_volume"] = torch.zeros_like(b_rice["step_type"])

        out_r = model(b_rice)
        bd_r = compute_v4_sft_losses(out_r, b_rice, w_time=1.0, w_note=1.0, w_hs=0.3, sustain_pos_weight=4.0)
        assert torch.isfinite(bd_r.total)
        assert float(bd_r.l_sustain_gate.item()) == 0.0
        assert float(bd_r.l_sustain_dur.item()) == 0.0
        assert float(bd_r.l_hitsound.item()) == 0.0
        assert float(bd_r.total.item()) == pytest.approx(
            float(bd_r.l_time.item() + bd_r.l_note.item()), abs=1e-6
        )
        bd_r.total.backward()
        for p in model.decoder.hitsound_head.parameters():
            assert p.grad is None or float(p.grad.abs().sum().item()) == 0.0
        for p in model.decoder.sustain_head.parameters():
            assert p.grad is None or float(p.grad.abs().sum().item()) == 0.0

        # Case B: DECO_LN + nontrivial hitsounds -> all 3 losses active with exact weights
        model.zero_grad(set_to_none=True)
        sg = np.array([[True, False, False, False], [False, False, False, False], [False, True, False, False]])
        db = np.array([[2.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 1.5, 0.0, 0.0]], dtype=np.float32)
        ch = np.array([0, 2, 1], dtype=np.int64)  # lane 0, lane 1, lane 1 -> wait: 0=lane0, 1=lane1!
        ch = np.array([0, 3, 1], dtype=np.int64)  # 0->lane0, 3->lanes 0,1, 1->lane1
        b_ln = _make_synthetic_batch(
            enc_lens=[48],
            note_times_list=[[100.0, 1200.0, 1800.0]],
            sustain_override=[(sg, db)],
            chord_override=[ch],
            seed=822,
        )
        b_ln["is_deco_ln"] = torch.tensor([True])
        b_ln["has_nontrivial_hitsounds"] = torch.tensor([True])
        b_ln["target_hitsound"] = torch.full_like(b_ln["step_type"], 2)
        b_ln["target_volume"] = torch.full_like(b_ln["step_type"], 3)

        out_ln = model(b_ln)
        bd_ln = compute_v4_sft_losses(out_ln, b_ln, w_time=1.0, w_note=1.0, w_hs=0.3, sustain_pos_weight=4.0)
        assert float(bd_ln.l_time.item()) > 0.0
        assert float(bd_ln.l_sustain_gate.item()) > 0.0
        assert float(bd_ln.l_sustain_dur.item()) > 0.0
        assert float(bd_ln.l_hitsound.item()) > 0.0
        assert float(bd_ln.total.item()) == pytest.approx(
            float(1.0 * bd_ln.l_time.item() + 1.0 * bd_ln.l_note.item() + 0.3 * bd_ln.l_hitsound.item()),
            abs=1e-5,
        )
        bd_ln.total.backward()
        assert any(p.grad is not None and float(p.grad.abs().sum()) > 0.0 for p in model.decoder.hitsound_head.parameters())
        assert any(p.grad is not None and float(p.grad.abs().sum()) > 0.0 for p in model.decoder.sustain_head.parameters())

    def test_model_ema_resume_num_updates_grad_scaler_and_yaml_configs(self) -> None:
        import yaml

        from liquid_mania.v4.model.liquid_v4_net import V4ModelConfig
        from liquid_mania.v4.training.trainer_sft import ModelEMA, make_grad_scaler

        # 1) ModelEMA persists num_updates across resume & strips _orig_mod. prefix!
        lin = torch.nn.Linear(4, 4, bias=False)
        torch.nn.init.ones_(lin.weight)
        ema = ModelEMA(lin, decay=0.999, warmup_steps=500)
        for _ in range(500):
            ema.update(lin)
        assert ema.num_updates == 500
        sd = ema.state_dict()
        assert sd["num_updates"] == 500

        # Simulate compiled-model _orig_mod. prefix in shadow & update
        class _CompiledWrap(torch.nn.Module):
            def __init__(self, inner: torch.nn.Module) -> None:
                super().__init__()
                self._orig_mod = inner

        wrapped = _CompiledWrap(lin)
        ema_resumed = ModelEMA(wrapped, decay=0.999, warmup_steps=500)
        ema_resumed.load_state_dict(sd)
        assert ema_resumed.num_updates == 500
        assert "weight" in ema_resumed.shadow and "_orig_mod.weight" not in ema_resumed.shadow

        with torch.no_grad():
            lin.weight.fill_(10.0)
        eff_d = ema_resumed.update(wrapped)
        assert ema_resumed.num_updates == 501
        assert eff_d == pytest.approx(0.999, abs=1e-9), f"EMA warmup reset on resume! decay={eff_d}"
        # shadow = 0.999 * 1.0 + 0.001 * 10.0 = 1.009 (NOT ~9.98 as a reset warmup would yield!)
        assert float(ema_resumed.shadow["weight"][0, 0].item()) == pytest.approx(1.009, abs=1e-5)

        # 2) PyTorch 2.2.x GradScaler guard
        scaler = make_grad_scaler(enabled=False, device_type="cpu")
        assert hasattr(scaler, "scale") and hasattr(scaler, "step") and hasattr(scaler, "update")

        # 3) Both self-contained YAML configs validate cleanly
        abl_cfg = yaml.safe_load(Path("configs/v4/ablation_phase1.yaml").read_text(encoding="utf-8"))
        ultra_cfg = yaml.safe_load(Path("configs/v4/train_v4_rc_ultra.yaml").read_text(encoding="utf-8"))
        V4ModelConfig(**abl_cfg["model"])
        V4ModelConfig(**ultra_cfg["model"])
        assert abl_cfg["training"]["total_steps"] == 4000
        assert abl_cfg["training"]["warmup_steps"] == 200
        assert abl_cfg["training"]["val_every"] == 500
        assert abl_cfg["training"]["early_stopping_patience"] == 0
        assert abl_cfg["data"]["cache_max_gb"] == 30
        assert ultra_cfg["model"]["residual_dropout"] == pytest.approx(0.10)
        assert ultra_cfg["training"]["total_steps"] == 20000
        assert ultra_cfg["training"]["warmup_steps"] == 600
        assert ultra_cfg["training"]["val_every"] == 2000
        assert ultra_cfg["training"]["early_stopping_patience"] == 0
        assert ultra_cfg["training"]["weight_decay"] == pytest.approx(0.05)
        assert ultra_cfg["training"]["chord_label_smoothing"] == pytest.approx(0.05)
        assert ultra_cfg["training"]["val_eval_ids"] == "configs/v4/val_eval_48.yaml"
        assert ultra_cfg["training"]["grad_checkpoint_encoder"] is True
        assert ultra_cfg["data"]["p_varispeed"] == pytest.approx(0.50)
        assert ultra_cfg["data"]["cache_max_gb"] == 165
        assert ultra_cfg["model"]["trigger_variant"] == "A3"
        assert ultra_cfg["model"]["demucs_variant"] == "D1"
        assert len(ultra_cfg["data"]["drop_packs_all"]) == 2
        assert len(ultra_cfg["data"]["drop_packs_lt_epsilon"]) == 4

    def test_critic_bridge_val_selector_advisory_scalars_and_e2e_train_resume_eval_smoke(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import json
        import yaml

        from liquid_mania.v4.audio_ssm import compute_audio_ssm
        from liquid_mania.v4.dataset.schema import DAN_TIERS
        from liquid_mania.v4.eval.audio_salience import compute_audio_salience
        from liquid_mania.v4.eval.critic import CraftCriticV4
        from liquid_mania.v4.eval.schema import LAYER_A_QUANTILE_KEYS, CalibrationConfig
        from liquid_mania.v4.model.liquid_v4_net import V4GeneratedChart
        from liquid_mania.v4.timing.interface import BeatGrid, RedLine
        from liquid_mania.v4.training.dataset import V4ChartMeta
        from liquid_mania.v4.training.trainer_sft import (
            compute_advisory_craft_scalars,
            generated_chart_to_eval_chart,
            main as trainer_main,
            score_rollout_with_critic_bridge,
            select_deterministic_val_eval_subset,
        )

        # 1) Advisory v3-regression scalars: {0,1}<->{2,3} split-jump oscillation & 4K quad ratio
        gen = V4GeneratedChart(
            note_start_ms=np.array([100.0, 100.0, 200.0, 200.0, 300.0, 300.0, 600.0, 600.0, 600.0, 600.0]),
            note_end_ms=np.array([100.0, 100.0, 200.0, 200.0, 300.0, 300.0, 600.0, 600.0, 600.0, 600.0]),
            lanes=np.array([0, 1, 2, 3, 0, 1, 0, 1, 2, 3], dtype=np.uint8),
            hitsound=np.array([0, 0, 4, 4, 0, 0, 8, 8, 8, 8], dtype=np.uint8),
            volume=np.array([55, 55, 75, 75, 55, 55, 95, 95, 95, 95], dtype=np.uint8),
            metadata={},
        )
        # 4 rows: {0,1}@100 -> {2,3}@200 (osc!), {2,3}@200 -> {0,1}@300 (osc!), {0,1}@300 -> {0,1,2,3}@600 (quad!)
        adv = compute_advisory_craft_scalars(gen)
        assert adv["split_jump_osc_rate"] == pytest.approx(2.0 / 3.0, abs=1e-6)
        assert adv["quad_4k_ratio"] == pytest.approx(1.0 / 4.0, abs=1e-6)

        # 2) Adapter + Thin Phase-4 Critic Zero-Point Offset Bridge
        bg = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=150.0, meter=4)])
        ev_chart = generated_chart_to_eval_chart(
            gen, bg, rc_ln_mode="pure_rice", dan_tier="gamma", target_sunny_sr=None, style_tags=("tech",)
        )
        assert ev_chart.is_generated_v4_rc is True
        assert not np.any(ev_chart.is_ln)
        assert ev_chart.has_nontrivial_hitsounds is True

        cal = CalibrationConfig(
            calibration_split="train",
            active_hole_p99_beats=8.0,
            boundary_uncovered_p99_beats=8.0,
            mechanical_loop_p99_bars=6,
            dan_median_sunny_sr={t: 4.0 + 0.3 * i for i, t in enumerate(DAN_TIERS)},
            layer_a_quantiles={k: {"p10": 0.0, "p50": 0.5, "p90": 1.0} for k in LAYER_A_QUANTILE_KEYS},
            train_ref_lag_ms=26.13,
        )
        critic = CraftCriticV4(d_model=32, d_ff=64, cond_dim=16, dilations=(1, 2), grad_checkpoint=False).eval()
        wav_c = _synth_broadband_clicks([100.0, 500.0, 900.0], duration_sec=1.5, sr=SR)
        sal_c = compute_audio_salience(wav_c, sample_rate=SR)
        ssm_c = compute_audio_ssm(wav_c, bg, sample_rate=SR)

        captured_bridge: dict[str, Any] = {}
        orig_score = critic.score

        def _spy_score(chart_arg, sal_arg, ssm_arg, *, ssm_beat_grid=None, ssm_crop_offset_ms=0.0):
            captured_bridge["chart"] = chart_arg
            captured_bridge["ssm_beat_grid"] = ssm_beat_grid
            captured_bridge["ssm_crop_offset_ms"] = ssm_crop_offset_ms
            return orig_score(
                chart_arg,
                sal_arg,
                ssm_arg,
                ssm_beat_grid=ssm_beat_grid,
                ssm_crop_offset_ms=ssm_crop_offset_ms,
            )

        monkeypatch.setattr(critic, "score", _spy_score)
        r_craft = score_rollout_with_critic_bridge(critic, ev_chart, sal_c, ssm_c, cal, target_zero_lag_ms=3.0)
        assert 0.0 <= r_craft <= 1.0
        expected_delta = -(26.13 - 3.0)
        assert captured_bridge["ssm_beat_grid"] is bg
        assert captured_bridge["ssm_crop_offset_ms"] == pytest.approx(-expected_delta, abs=1e-6)
        assert captured_bridge["chart"].target_sunny_sr == pytest.approx(cal.dan_median_sunny_sr["gamma"], abs=1e-6)
        assert float(captured_bridge["chart"].start_ms[0]) == pytest.approx(100.0 + expected_delta, abs=1e-6)
        assert float(captured_bridge["chart"].beat_grid.red_lines[0].time_ms) == pytest.approx(expected_delta, abs=1e-6)

        # 3) Deterministic val subset selector deduplicates audio_sha256 via TIER_RANK & stratifies cleanly
        val_pool: list[V4ChartMeta] = []
        for i in range(20):
            val_pool.append(
                V4ChartMeta(
                    chart_id=f"val_low_{i:02d}",
                    audio_sha256=f"sha_{i % 12:02d}",
                    cluster_id=f"cl_{i % 12:02d}",
                    split="val",
                    source_tier="graveyard" if i >= 12 else "dan_single",
                    note_count=300,
                    grouped_rows_1ms=250,
                    duration_sec=90.0,
                    audio_filename="v.mp3",
                    has_nontrivial_hitsounds=False,
                    chart_mode_v4="PURE_RC",
                    is_vibro_spam=False,
                    sunny_sr=4.0 + 0.4 * (i % 10),
                    sunny_sr_rates=(5.0,) * 6,
                    dan_tier="alpha",
                    tags=("tech",) if i % 2 == 0 else ("stream",),
                )
            )
        sel1 = select_deterministic_val_eval_subset(val_pool, limit=8, seed=42)
        sel2 = select_deterministic_val_eval_subset(val_pool, limit=8, seed=42)
        assert [r.chart_id for r in sel1] == [r.chart_id for r in sel2]
        assert len(sel1) == 8
        assert len({r.audio_sha256 for r in sel1}) == 8
        assert all(r.source_tier == "dan_single" for r in sel1)

        # 4) End-to-end 2-step train + --resume to 4 steps + --eval-val-metrics + --eval-only smoke test!
        fix = _build_synthetic_canonical_corpus(tmp_path / "e2e", n_train=4, n_val=2, duration_sec=4.0)
        critic_path = tmp_path / "e2e" / "critic.pt"
        cal_path = tmp_path / "e2e" / "calibration_v4.json"
        critic.save_checkpoint(critic_path)
        cal.to_json(cal_path)

        smoke_cfg = {
            "model": {
                "sample_rate": 48000,
                "trigger_variant": "A2",
                "demucs_variant": "D0",
                "d_model": 32,
                "enc_layers": 1,
                "dec_layers": 2,
                "d_ff": 64,
                "n_heads": 4,
                "d_ptr": 16,
                "q_chunk_size": 16,
                "w_look_sec": 3.0,
                "w_stride_sec": 2.5,
                "m_max": 24000,
                "m_max_a3": 42000,
                "theta_trig": 0.25,
                "theta_pitch": 0.35,
                "d_z": 8,
                "sustain_pos_weight": 4.0,
            },
            "training": {
                "seed": 42,
                "total_steps": 2,
                "warmup_steps": 1,
                "val_every": 2,
                "early_stopping_patience": 0,
                "lr": 1.0e-3,
                "min_lr": 1.0e-4,
                "weight_decay": 0.01,
                "betas": [0.9, 0.95],
                "grad_clip": 1.0,
                "eff_batch_size": 2,
                "bucket_batch_size": 2,
                "bucket_window_size": 4,
                "max_n_budget": 18000,
                "max_l_budget": 96000,
                "w_time": 1.0,
                "w_note": 1.0,
                "w_hs": 0.3,
                "ema_decay": 0.99,
                "ema_warmup_steps": 2,
                "amp_dtype": "fp32",
                "grad_checkpoint_encoder": False,
                "torch_compile": False,
                "num_workers": 0,
                "val_max_charts": 2,
                "eval_val_limit": 2,
                "eval_cfg_scale": 1.0,
                "eval_temperature": 0.85,
                "eval_top_p": 0.92,
                "eval_max_steps": 30,
            },
            "data": {
                "min_sunny_sr": 3.0,
                "max_sunny_sr": 9.5,
                "min_note_count": 100,
                "max_grouped_rows": 8000,
                "core_multiplier": 2.0,
                "max_cluster_mult": 2.5,
                "max_oversample_cap": 3.5,
                "target_zero_lag_ms": 3.0,
                "min_coverage": 0.50,
                "max_offgrid_ratio": 0.50,
                "min_sync_contrast": 3.0,
                "p_varispeed": 0.0,
                "p_mirror": 0.5,
                "p_grid_jitter": 0.0,
                "p_octave_relabel": 0.0,
                "cache_max_gb": 1.0,
            },
        }
        cfg_path = tmp_path / "e2e" / "smoke.yaml"
        cfg_path.write_text(yaml.safe_dump(smoke_cfg), encoding="utf-8")
        out_dir = tmp_path / "e2e" / "run_out"
        cache_dir = tmp_path / "e2e" / "stage1_cache"

        # Step 1-2 train
        rc1 = trainer_main(
            [
                "--config",
                str(cfg_path),
                "--audio-mode",
                "local_ref",
                "--canonical-dir",
                str(fix["canonical_dir"]),
                "--subset",
                str(fix["subset_path"]),
                "--salience-cache-dir",
                str(fix["salience_cache_dir"]),
                "--cache-dir",
                str(cache_dir),
                "--cache-max-gb",
                "1",
                "--out-dir",
                str(out_dir),
                "--device",
                "cpu",
            ]
        )
        assert rc1 == 0
        assert (out_dir / "ckpt_step_000002.pt").is_file()
        assert (out_dir / "best_val_loss.pt").is_file()
        assert (out_dir / "final.pt").is_file()
        tstate_path = out_dir / "trainer_state.pt"
        assert tstate_path.is_file()
        st2 = torch.load(tstate_path, map_location="cpu", weights_only=False)
        assert st2["step"] == 2
        assert st2["ema_state"]["num_updates"] == 2
        assert st2["elapsed_train_sec"] > 0.0

        # Resume to step 4 + run unified bridged --eval-val-metrics!
        smoke_cfg["training"]["total_steps"] = 4
        cfg_path.write_text(yaml.safe_dump(smoke_cfg), encoding="utf-8")
        rc2 = trainer_main(
            [
                "--config",
                str(cfg_path),
                "--audio-mode",
                "local_ref",
                "--canonical-dir",
                str(fix["canonical_dir"]),
                "--salience-cache-dir",
                str(fix["salience_cache_dir"]),
                "--cache-dir",
                str(cache_dir),
                "--critic-ckpt",
                str(critic_path),
                "--calibration-path",
                str(cal_path),
                "--eval-val-metrics",
                "--eval-val-limit",
                "2",
                "--resume",
                str(tstate_path),
                "--out-dir",
                str(out_dir),
                "--device",
                "cpu",
            ]
        )
        assert rc2 == 0
        assert (out_dir / "ckpt_step_000004.pt").is_file()
        st4 = torch.load(tstate_path, map_location="cpu", weights_only=False)
        assert st4["step"] == 4
        assert st4["ema_state"]["num_updates"] == 4
        assert st4["elapsed_train_sec"] >= st2["elapsed_train_sec"]

        eval_json = json.loads((out_dir / "eval_val_metrics.json").read_text(encoding="utf-8"))
        assert eval_json["n_evaluated"] == 2
        for k in (
            "LayerA_timing",
            "LayerA_composite",
            "r_craft",
            "S_val",
            "pr_corr",
            "split_jump_osc_rate",
            "quad_4k_ratio",
        ):
            assert k in eval_json and math.isfinite(float(eval_json[k])), f"Missing/non-finite {k}"

        # --eval-only smoke test on saved checkpoint
        eval_only_dir = tmp_path / "e2e" / "eval_only_out"
        rc3 = trainer_main(
            [
                "--config",
                str(cfg_path),
                "--audio-mode",
                "local_ref",
                "--canonical-dir",
                str(fix["canonical_dir"]),
                "--salience-cache-dir",
                str(fix["salience_cache_dir"]),
                "--cache-dir",
                str(cache_dir),
                "--critic-ckpt",
                str(critic_path),
                "--calibration-path",
                str(cal_path),
                "--eval-only",
                "--ckpt",
                str(out_dir / "best_val_loss.pt"),
                "--eval-val-limit",
                "2",
                "--out-dir",
                str(eval_only_dir),
                "--device",
                "cpu",
            ]
        )
        assert rc3 == 0
        assert (eval_only_dir / "eval_val_metrics.json").is_file()

    def test_phase4_edge_cases_variant_lr_trailing_note_sync_guards_and_collator(
        self, tmp_path: Path
    ) -> None:
        from liquid_mania.v4.dataset.audio_loader import AudioLoader
        from liquid_mania.v4.eval.schema import EvalChart
        from liquid_mania.v4.model.liquid_v4_net import LiquidManiaV4Net
        from liquid_mania.v4.timing.interface import BeatGrid, RedLine
        from liquid_mania.v4.training.dataset import (
            V4MicroBatchCollator,
            V4SFTDataset,
            build_or_load_sync_index,
            load_v4_rc_corpus_metadata,
        )
        from liquid_mania.v4.training.losses import compute_v4_sft_losses
        from liquid_mania.v4.training.trainer_sft import compute_cosine_lr, parse_variant_override

        # 1) --variant parser & cosine LR schedule
        assert parse_variant_override("A1_D0") == ("A1", "D0")
        assert parse_variant_override("a3_d1") == ("A3", "D1")
        with pytest.raises(ValueError):
            parse_variant_override("A4_D0")
        assert compute_cosine_lr(0, total_steps=100, warmup_steps=10, lr=1e-3, min_lr=1e-5) == pytest.approx(1e-4)
        assert compute_cosine_lr(9, total_steps=100, warmup_steps=10, lr=1e-3, min_lr=1e-5) == pytest.approx(1e-3)
        assert compute_cosine_lr(100, total_steps=100, warmup_steps=10, lr=1e-3, min_lr=1e-5) == pytest.approx(1e-5)

        # 2) build_or_load_sync_index rejects low_coverage (<0.50) & high_offgrid (>0.50)
        fix = _build_synthetic_canonical_corpus(tmp_path / "edge", n_train=2, n_val=0, duration_sec=4.0)
        meta_tr = load_v4_rc_corpus_metadata(fix["canonical_dir"], splits=("train",))
        bg = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=150.0, meter=4)])
        low_cov_chart = EvalChart(
            start_ms=np.array([100.0, 200.0, 300.0], dtype=np.float64),
            end_ms=np.array([100.0, 200.0, 300.0], dtype=np.float64),
            lane=np.array([0, 1, 2], dtype=np.uint8),
            is_ln=np.zeros(3, dtype=bool),
            hitsound=np.zeros(3, dtype=np.uint8),
            volume=np.full(3, 50, dtype=np.uint8),
            beat_grid=bg,
        )
        # Off-grid chart: every note at beat + 0.10 (+40 ms @ 150 BPM -> min(d4, d6) = 0.0667 > 0.04 -> offgrid = 1.0!)
        off_s = np.arange(0, 9, dtype=np.float64) * 400.0 + 40.0
        high_offgrid_chart = EvalChart(
            start_ms=off_s,
            end_ms=off_s.copy(),
            lane=(np.arange(off_s.size) % 4).astype(np.uint8),
            is_ln=np.zeros(off_s.size, dtype=bool),
            hitsound=np.zeros(off_s.size, dtype=np.uint8),
            volume=np.full(off_s.size, 50, dtype=np.uint8),
            beat_grid=bg,
        )
        bad_sync = build_or_load_sync_index(
            meta_tr,
            canonical_dir=fix["canonical_dir"],
            salience_cache_dir=fix["salience_cache_dir"],
            cache_dir=tmp_path / "bad_sync_cache",
            grids={meta_tr[0].chart_id: bg, meta_tr[1].chart_id: bg},
            charts={meta_tr[0].chart_id: low_cov_chart, meta_tr[1].chart_id: high_offgrid_chart},
        )
        assert bad_sync[meta_tr[0].chart_id].is_synced is False
        assert bad_sync[meta_tr[0].chart_id].sync_reason == "low_coverage"
        assert bad_sync[meta_tr[1].chart_id].is_synced is False
        assert bad_sync[meta_tr[1].chart_id].sync_reason == "high_offgrid"

        # 3) Trailing-note times_ms[-1] = max_gt_ms + 1.0 extension + V4MicroBatchCollator + metrics_dict()
        ok_sync = build_or_load_sync_index(
            meta_tr,
            canonical_dir=fix["canonical_dir"],
            salience_cache_dir=fix["salience_cache_dir"],
            cache_dir=tmp_path / "ok_sync_cache",
        )
        audio_loader = AudioLoader(mode="local_ref", canonical_dir=fix["canonical_dir"])
        mcfg = _make_small_v4_config()
        ds_trail = V4SFTDataset(
            meta_tr,
            sync_index=ok_sync,
            canonical_dir=fix["canonical_dir"],
            audio_loader=audio_loader,
            salience_cache_dir=fix["salience_cache_dir"],
            cache_dir=tmp_path / "ok_sync_cache",
            model_config=mcfg,
            is_train=False,
        )
        # Inject a trailing note past T_song (4500 ms > 4000 ms) on chart 0
        c0 = ds_trail.get_eval_chart(meta_tr[0].chart_id)
        trailing_t = 4500.0
        ds_trail._charts[meta_tr[0].chart_id] = EvalChart(
            start_ms=np.append(c0.start_ms, trailing_t),
            end_ms=np.append(c0.end_ms, trailing_t),
            lane=np.append(c0.lane, np.uint8(0)),
            is_ln=np.append(c0.is_ln, False),
            hitsound=np.append(c0.hitsound, np.uint8(0)),
            volume=np.append(c0.volume, np.uint8(50)),
            beat_grid=c0.beat_grid,
            rc_ln_mode=c0.rc_ln_mode,
        )
        it0 = ds_trail[0]
        it1 = ds_trail[1]
        expected_tail = trailing_t + ok_sync[meta_tr[0].chart_id].shift_ms + 1.0
        assert float(it0["times_ms"][-1]) == pytest.approx(expected_tail, abs=1e-6)

        # V4MicroBatchCollator forces split when max_n_budget is tiny
        collator = V4MicroBatchCollator(max_n_budget=5, max_l_budget=96000, q_chunk_size=mcfg.q_chunk_size)
        sub_batches = collator([it0, it1])
        assert len(sub_batches) == 2
        net = LiquidManiaV4Net(mcfg)
        bd = compute_v4_sft_losses(net(sub_batches[0]), sub_batches[0])
        md = bd.metrics_dict()
        assert "loss_total" in md and "offset_mae_ms" in md and all(math.isfinite(v) for v in md.values())

    def test_compile_zero_graph_breaks_and_10_variable_shapes_no_thrash(self) -> None:
        import warnings

        from liquid_mania.v4.model.liquid_decoder import (
            BarGroupedSSMRecall,
            compute_chord_legality_mask,
            compute_crossed_bar_novelty,
            precompute_ssm_recall_plan,
        )
        from liquid_mania.v4.model.liquid_scan import parallel_linear_scan
        from liquid_mania.v4.model.liquid_v4_net import LiquidManiaV4Net
        from liquid_mania.v4.training.losses import compute_v4_sft_losses

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 1) Branchless compute_chord_legality_mask: 0 graph breaks even when all lanes blocked
        end_b = torch.full((2, 16, 4), 10.0, dtype=torch.float64, device=device)
        end_b[0, :, 2] = 5.0
        cur_b = torch.full((2, 16), 2.0, dtype=torch.float64, device=device)
        torch._dynamo.reset()
        exp_leg = torch._dynamo.explain(compute_chord_legality_mask)(
            end_b, cur_b, release_buf_b=0.25
        )
        assert exp_leg.graph_break_count == 0, f"compute_chord_legality_mask breaks: {exp_leg.break_reasons}"

        # 2) Power-of-2 padded parallel_linear_scan: exact parity on prime/odd lengths & zero padding leakage
        torch.manual_seed(901)
        for seq_len in (3, 17, 129, 257):
            a_t = (torch.rand(2, seq_len, 16, dtype=torch.float32, device=device) * 0.9).requires_grad_(True)
            u_t = torch.randn(2, seq_len, 16, dtype=torch.float32, device=device, requires_grad=True)
            y_par = parallel_linear_scan(a_t, u_t)
            y_ref = _naive_linear_scan_ref(a_t.detach().cpu(), u_t.detach().cpu()).to(device=device)
            assert torch.allclose(y_par, y_ref, atol=1e-5)

        # 3) Zero-sync precomputed SSM recall plan parity vs fallback + per-query-bar dropout
        cfg = _make_small_v4_config()
        model = LiquidManiaV4Net(cfg, grad_checkpoint_encoder=(device.type == "cuda")).to(device=device)

        def _make_full_batch(seq_l: int, n_notes: int, seed_i: int) -> dict[str, Any]:
            from liquid_mania.v4.model.liquid_decoder import (
                STEP_PAD,
                chord_class_to_lane_mask,
                precompute_pointer_chunk_spans,
            )

            nt0 = [150.0 + 180.0 * j for j in range(n_notes)]
            nt1 = [200.0 + 180.0 * j for j in range(max(4, n_notes - 3))]
            b_d: dict[str, Any] = _make_synthetic_batch(
                enc_lens=[seq_l, max(16, seq_l - 7)],
                note_times_list=[nt0, nt1],
                seed=seed_i,
            )
            bsz_i, n_st_i = b_d["step_type"].shape
            b_d["is_deco_ln"] = torch.tensor([True, False], dtype=torch.bool)
            b_d["has_nontrivial_hitsounds"] = torch.tensor([True, True], dtype=torch.bool)
            b_d["target_hitsound"] = torch.zeros((bsz_i, n_st_i), dtype=torch.long)
            b_d["target_volume"] = torch.zeros((bsz_i, n_st_i), dtype=torch.long)
            b_d["active_lanes"] = chord_class_to_lane_mask(b_d["chord_class"]) & (b_d["step_type"] == 1).unsqueeze(-1)
            k_min, s_max = precompute_pointer_chunk_spans(
                b_d["times_ms"],
                b_d["enc_lengths"],
                b_d["t_before_ms"],
                b_d["step_type"] != STEP_PAD,
                q_chunk_size=cfg.q_chunk_size,
                w_look_ms=cfg.w_look_sec * 1000.0,
            )
            b_d["ptr_chunk_k_min"] = k_min
            b_d["ptr_chunk_s_max"] = s_max
            return b_d

        batch0 = _make_full_batch(seq_l=96, n_notes=36, seed_i=902)
        bar_b, v_nov_c = compute_crossed_bar_novelty(
            batch0["step_bars"],
            batch0["ssm_novelty"],
            batch0["ssm_n_bars"],
            ssm_disabled=batch0.get("ssm_disabled"),
        )
        ssm_plan = precompute_ssm_recall_plan(
            batch0["step_type"] == 1,
            batch0["step_bars"],
            batch0["ssm_matched_prior_bar"],
            batch0["ssm_matched_prior_sim"],
            batch0["ssm_n_bars"],
            ssm_disabled=batch0.get("ssm_disabled"),
            max_notes_per_chunk=model.decoder.ssm_recall.max_notes_per_chunk,
        )
        assert set(ssm_plan.keys()) >= {
            "ssm_q_idx",
            "ssm_k_idx",
            "ssm_q_mask",
            "ssm_k_mask",
            "ssm_group_sim",
            "ssm_chunk_group_id",
        }
        model.eval()
        with torch.no_grad():
            b_fallback = {
                k: (v.to(device) if (isinstance(v, torch.Tensor) and k != "ptr_chunk_k_min") else v)
                for k, v in batch0.items()
            }
            b_precomp = dict(b_fallback)
            b_precomp["bar_boundary"] = bar_b.to(device)
            b_precomp["v_nov_crossed"] = v_nov_c.to(device)
            for k, v in ssm_plan.items():
                b_precomp[k] = v.to(device)
            out_fb = model(b_fallback)
            out_pc = model(b_precomp)
            assert torch.allclose(out_fb["pointer_nll"], out_pc["pointer_nll"], atol=1e-5)
            assert torch.allclose(out_fb["logits_chord"], out_pc["logits_chord"], atol=1e-5)

        # 4) Targeted compile_training_core: 0 graph breaks on compiled cores & 10 variable shapes < 5s, 0 recompile thrash!
        model.train()
        assert hasattr(model, "compile_training_core"), "Missing LiquidManiaV4Net.compile_training_core"

        # Explain each compiled core directly (on encoder blocks when grad_checkpoint=True, else encoder)
        torch._dynamo.reset()
        if model.encoder.grad_checkpoint:
            from liquid_mania.v4.model.liquid_encoder import compute_time_and_beat_deltas

            _, _, dt_f, db_f, dt_r, db_r, _ = compute_time_and_beat_deltas(
                b_precomp["times_ms"], b_precomp["beats"], b_precomp["enc_lengths"]
            )
            x_blk0 = torch.randn(
                b_precomp["acoustic_u"].shape[0],
                b_precomp["acoustic_u"].shape[1],
                cfg.d_model,
                device=device,
            )
            exp_enc = torch._dynamo.explain(model.encoder.layers[0])(
                x_blk0, dt_f, db_f, dt_r, db_r, b_precomp["enc_lengths"]
            )
        else:
            exp_enc = torch._dynamo.explain(model.encoder)(
                b_precomp["acoustic_u"],
                b_precomp["times_ms"],
                b_precomp["beats"],
                b_precomp["enc_lengths"],
            )
        assert exp_enc.graph_break_count == 0, f"Encoder graph breaks: {exp_enc.break_reasons}"

        with torch.no_grad():
            enc_out_0 = model.encoder(
                b_precomp["acoustic_u"],
                b_precomp["times_ms"],
                b_precomp["beats"],
                b_precomp["enc_lengths"],
            )
        torch._dynamo.reset()
        exp_dec_core = torch._dynamo.explain(model.decoder._forward_pre_pointer)(enc_out_0, b_precomp)
        assert exp_dec_core.graph_break_count == 0, f"Decoder pre-pointer breaks: {exp_dec_core.break_reasons}"

        # Also explain per-chunk pointer kernel directly!
        with torch.no_grad():
            core_0 = model.decoder._forward_pre_pointer(enc_out_0, b_precomp)
            q_all_0 = model.decoder.project_pointer_query(core_0["h_prev"])
            enc_k_d0 = core_0["enc_k"].to(dtype=q_all_0.dtype)
            q_sz_0 = min(cfg.q_chunk_size, q_all_0.shape[1])
            s_max_0 = int(b_precomp["ptr_chunk_s_max"][0])
            k_min_0 = b_precomp["ptr_chunk_k_min"][0].to(device=device, dtype=torch.long)
            offsets_0 = torch.arange(s_max_0, device=device, dtype=torch.long)
            bidx_0 = torch.arange(q_all_0.shape[0], device=device, dtype=torch.long).unsqueeze(1)
        torch._dynamo.reset()
        exp_ptr_chunk = torch._dynamo.explain(model.decoder._score_pointer_chunk)(
            q_all_0[:, :q_sz_0, :],
            enc_k_d0,
            b_precomp["times_ms"].to(device=device, dtype=torch.float64),
            b_precomp["beats"].to(device=device, dtype=torch.float64),
            b_precomp["enc_lengths"].to(device=device, dtype=torch.long),
            bidx_0,
            model.decoder.ptr_k_skip.to(device=device, dtype=q_all_0.dtype),
            model.decoder.ptr_k_eos.to(device=device, dtype=q_all_0.dtype),
            b_precomp["t_before_ms"][:, :q_sz_0].to(device=device, dtype=torch.float64).unsqueeze(-1),
            b_precomp["b_before"][:, :q_sz_0].to(device=device, dtype=torch.float64).unsqueeze(-1),
            b_precomp["step_type"][:, :q_sz_0],
            b_precomp["target_k"][:, :q_sz_0],
            b_precomp["step_type"][:, :q_sz_0] != 0,
            k_min_0,
            offsets_0,
            -1e9,
        )
        assert exp_ptr_chunk.graph_break_count == 0, f"Pointer chunk breaks: {exp_ptr_chunk.break_reasons}"

        torch._dynamo.reset()
        model.compile_training_core(backend="eager")
        # state_dict keys MUST stay clean (no _orig_mod. leakage!)
        assert all("_orig_mod" not in k for k in model.state_dict().keys())

        amp_ctx = (
            torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
            if (device.type == "cuda" and torch.cuda.is_bf16_supported())
            else contextlib.nullcontext()
        )
        shape_pairs = [
            (73, 18),
            (89, 25),
            (113, 31),
            (141, 39),
            (197, 47),
            (251, 59),
            (307, 71),
            (419, 85),
            (521, 103),
            (643, 127),
        ]
        # Pre-stage the 10 variable-length batches (matching real worker-precomputed pipeline)
        staged_batches: list[dict[str, Any]] = []
        for idx, (seq_l, n_nt) in enumerate(shape_pairs):
            b_raw = _make_full_batch(seq_l=seq_l, n_notes=n_nt, seed_i=910 + idx)
            bb_i, vn_i = compute_crossed_bar_novelty(
                b_raw["step_bars"],
                b_raw["ssm_novelty"],
                b_raw["ssm_n_bars"],
                ssm_disabled=b_raw.get("ssm_disabled"),
            )
            plan_i = precompute_ssm_recall_plan(
                b_raw["step_type"] == 1,
                b_raw["step_bars"],
                b_raw["ssm_matched_prior_bar"],
                b_raw["ssm_matched_prior_sim"],
                b_raw["ssm_n_bars"],
                ssm_disabled=b_raw.get("ssm_disabled"),
                max_notes_per_chunk=model.decoder.ssm_recall.max_notes_per_chunk,
            )
            b_raw["bar_boundary"] = bb_i
            b_raw["v_nov_crossed"] = vn_i
            b_raw.update(plan_i)
            staged_batches.append(
                {
                    k: (v.to(device) if (isinstance(v, torch.Tensor) and k != "ptr_chunk_k_min") else v)
                    for k, v in b_raw.items()
                }
            )

        # One warmup step pays one-time Dynamo/AOTAutograd cold initialization;
        # then ALL 10 brand-new variable-length shapes MUST run with ~0 recompiles and < 5.0 s!
        model.zero_grad(set_to_none=True)
        with amp_ctx:
            out_w = model(b_precomp)
            bd_w = compute_v4_sft_losses(out_w, b_precomp)
        bd_w.total.backward()
        if device.type == "cuda":
            torch.cuda.synchronize()
        graphs_after_warm = int(torch._dynamo.utils.counters["stats"]["unique_graphs"])

        t0 = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for b_dev in staged_batches:
                model.zero_grad(set_to_none=True)
                with amp_ctx:
                    out_i = model(b_dev)
                    bd_i = compute_v4_sft_losses(out_i, b_dev)
                bd_i.total.backward()
                assert torch.isfinite(bd_i.total)
        if device.type == "cuda":
            torch.cuda.synchronize()
        compile_10_sec = time.perf_counter() - t0
        graphs_delta = int(torch._dynamo.utils.counters["stats"]["unique_graphs"]) - graphs_after_warm
        recompile_warns = [str(w.message) for w in caught if "recompile_limit" in str(w.message)]
        assert not recompile_warns, f"Hit dynamo recompile_limit warnings: {recompile_warns}"
        assert graphs_delta <= 1, f"Recompiled across 10 unseen variable shapes: graphs_delta={graphs_delta}"
        assert compile_10_sec < 5.0, f"10 variable-shape compiled batches took {compile_10_sec:.2f}s >= 5.0s"

    def test_nan_grad_guard_and_fp16_scaler_ema_safety(self) -> None:
        from liquid_mania.v4.model.liquid_v4_net import LiquidManiaV4Net
        from liquid_mania.v4.training.trainer_sft import (
            ModelEMA,
            make_fused_adamw,
            make_grad_scaler,
            step_optimizer_and_ema,
        )

        cfg = _make_small_v4_config()
        model = LiquidManiaV4Net(cfg)
        ema = ModelEMA(model, decay=0.99, warmup_steps=10)
        opt = make_fused_adamw(model, lr=1e-3, device_type="cpu")
        scaler = make_grad_scaler(enabled=False, device_type="cpu")

        w_before = {k: v.detach().clone() for k, v in model.state_dict().items()}
        ema_before = {k: v.detach().clone() for k, v in ema.shadow.items()}

        # 1) Inject NaN gradient -> MUST skip optimizer.step() & ema.update(), keeping weights & EMA finite/unchanged!
        for p in model.parameters():
            p.grad = torch.ones_like(p) * 0.01
        first_p = next(model.parameters())
        first_p.grad.view(-1)[0] = float("nan")

        applied, gnorm = step_optimizer_and_ema(
            raw_model=model,
            optimizer=opt,
            ema=ema,
            scaler=scaler,
            use_scaler=False,
            grad_clip=1.0,
            step=0,
        )
        assert applied is False
        assert not math.isfinite(gnorm)
        assert ema.num_updates == 0
        for k, v in model.state_dict().items():
            assert torch.isfinite(v).all()
            assert torch.equal(v, w_before[k]), f"Weight {k} mutated on NaN grad!"
        for k, v in ema.shadow.items():
            assert torch.isfinite(v).all()
            assert torch.equal(v, ema_before[k]), f"EMA {k} mutated on NaN grad!"
        assert all(p.grad is None for p in model.parameters())

        # 2) Simulated fp16 GradScaler overflow (scale drops during step) -> EMA MUST NOT update!
        class _DropScaleScaler:
            def __init__(self) -> None:
                self._scale = 65536.0
                self.updated = False

            def unscale_(self, _opt: Any) -> None:
                pass

            def get_scale(self) -> float:
                return self._scale

            def step(self, _opt: Any) -> None:
                pass  # Simulates GradScaler skipping optimizer.step() on inf

            def update(self) -> None:
                self._scale *= 0.5
                self.updated = True

        for p in model.parameters():
            p.grad = torch.ones_like(p) * 0.01
        fake_scaler = _DropScaleScaler()
        applied_fp16, gnorm_fp16 = step_optimizer_and_ema(
            raw_model=model,
            optimizer=opt,
            ema=ema,
            scaler=fake_scaler,
            use_scaler=True,
            grad_clip=1.0,
            step=0,
        )
        assert fake_scaler.updated is True
        assert applied_fp16 is False
        assert math.isfinite(gnorm_fp16)
        assert ema.num_updates == 0
        for k, v in ema.shadow.items():
            assert torch.equal(v, ema_before[k]), f"EMA {k} updated despite GradScaler skip!"

        # 3) Clean finite gradient -> optimizer & EMA update cleanly!
        for p in model.parameters():
            p.grad = torch.ones_like(p) * 0.01
        applied_ok, gnorm_ok = step_optimizer_and_ema(
            raw_model=model,
            optimizer=opt,
            ema=ema,
            scaler=scaler,
            use_scaler=False,
            grad_clip=1.0,
            step=0,
        )
        assert applied_ok is True
        assert math.isfinite(gnorm_ok) and gnorm_ok > 0.0
        assert ema.num_updates == 1

    def test_group8_m1_m2_m3_m4_logging_collator_cache_hygiene_and_nits(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        import json
        import yaml

        from liquid_mania.v4.dataset.audio_loader import AudioLoader
        from liquid_mania.v4.model.cochlear_async import CochlearFrontendConfig, extract_cochlear_events
        from liquid_mania.v4.model.liquid_v4_net import (
            LiquidManiaV4Net,
            V4GenerationRequest,
            V4ModelConfig,
        )
        from liquid_mania.v4.timing.interface import BeatGrid, RedLine
        from liquid_mania.v4.training.dataset import (
            Stage1FeatureCache,
            V4MicroBatchCollator,
            V4SFTDataset,
            build_or_load_sync_index,
            collate_v4_sft_batch,
            load_v4_rc_corpus_metadata,
        )
        from liquid_mania.v4.training.trainer_sft import (
            evaluate_val_rollouts,
            main as trainer_main,
        )

        # M1: YAML log_every: 50
        abl_cfg = yaml.safe_load(Path("configs/v4/ablation_phase1.yaml").read_text(encoding="utf-8"))
        ultra_cfg = yaml.safe_load(Path("configs/v4/train_v4_rc_ultra.yaml").read_text(encoding="utf-8"))
        assert abl_cfg["training"]["log_every"] == 50
        assert ultra_cfg["training"]["log_every"] == 50

        # Nit 1: Stage1FeatureCache.save clips extreme values before fp16 cast (zero +-inf!)
        s1_clip = Stage1FeatureCache(tmp_path / "s1_clip", max_gb=1.0)
        t_c = np.linspace(0.0, 1001.0, 16, dtype=np.float64)
        u_extreme = np.zeros((16, 216), dtype=np.float32)
        u_extreme[0, 0] = 1e6
        u_extreme[0, 1] = -1e6
        assert s1_clip.save("sha_clip", 100, "hash0", t_c, u_extreme, 1000.0) is True
        loaded_clip = s1_clip.load("sha_clip", 100, "hash0")
        assert loaded_clip is not None
        assert np.all(np.isfinite(loaded_clip[1]))
        assert float(loaded_clip[1][0, 0]) == pytest.approx(65000.0, rel=1e-2)
        assert float(loaded_clip[1][0, 1]) == pytest.approx(-65000.0, rel=1e-2)

        # Nit 4: extract_cochlear_events(max_workers=1) bit-exact vs default
        wav_n4 = _synth_broadband_clicks([200.0, 600.0, 1100.0, 1600.0], duration_sec=2.0, sr=SR)
        fcfg_n4 = CochlearFrontendConfig()
        out_def = extract_cochlear_events(wav_n4, fcfg_n4)
        out_1w = extract_cochlear_events(wav_n4, fcfg_n4, max_workers=1)
        assert np.array_equal(out_def.times_ms, out_1w.times_ms)
        assert np.array_equal(out_def.acoustic_u, out_1w.acoustic_u)

        # Nit 2 + Nit 3: float64 enc_beats in generate() & greedy temperature=0.0 sustain determinism
        mcfg = _make_small_v4_config()
        net = LiquidManiaV4Net(mcfg).eval()
        seen_beats_dtypes: list[torch.dtype] = []
        orig_encode = net.encode

        def _spy_enc(u: torch.Tensor, t: torch.Tensor, b: torch.Tensor, lens: torch.Tensor | None = None) -> torch.Tensor:
            seen_beats_dtypes.append(b.dtype)
            return orig_encode(u, t, b, lens)

        net.encode = _spy_enc  # type: ignore[method-assign]
        bg = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=150.0, meter=4)])
        # Bias sustain logits near 0 (debiased ~ 0.1) so random Bernoulli would flip across seeds,
        # while greedy temperature=0.0 MUST stay 100% deterministic!
        with torch.no_grad():
            net.decoder.sustain_head[-1].bias[:4].fill_(math.log(mcfg.sustain_pos_weight) + 0.15)
        req_g1 = V4GenerationRequest(
            waveform=wav_n4,
            beat_grid=bg,
            diff_token="dan:alpha",
            rc_ln_mode="deco_ln_only",
            temperature=0.0,
            seed=1,
        )
        req_g2 = V4GenerationRequest(
            waveform=wav_n4,
            beat_grid=bg,
            diff_token="dan:alpha",
            rc_ln_mode="deco_ln_only",
            temperature=0.0,
            seed=999,
        )
        c_g1 = net.generate(req_g1, max_steps=20)
        c_g2 = net.generate(req_g2, max_steps=20)
        assert seen_beats_dtypes and all(dt == torch.float64 for dt in seen_beats_dtypes)
        assert np.array_equal(c_g1.note_start_ms, c_g2.note_start_ms)
        assert np.array_equal(c_g1.note_end_ms, c_g2.note_end_ms)
        assert np.array_equal(c_g1.lanes, c_g2.lanes)

        # Build synthetic corpus for Dataset + Collator + M1/M2/M3/M4/Nit 2/Nit 6 checks
        fix = _build_synthetic_canonical_corpus(tmp_path / "rev", n_train=4, n_val=2, duration_sec=4.0)
        meta_all = load_v4_rc_corpus_metadata(fix["canonical_dir"], splits=("train", "val"))
        meta_tr = [m for m in meta_all if m.split == "train"]
        meta_va = [m for m in meta_all if m.split == "val"]
        cache_dir = tmp_path / "rev_cache"
        sync_idx = build_or_load_sync_index(
            meta_all,
            canonical_dir=fix["canonical_dir"],
            salience_cache_dir=fix["salience_cache_dir"],
            cache_dir=cache_dir,
        )
        audio_loader = AudioLoader(mode="local_ref", canonical_dir=fix["canonical_dir"])

        # Nit 2 + M2: dataset enc_beats float64 & V4MicroBatchCollator precomputed CPU tensors
        ds_tr = V4SFTDataset(
            meta_tr,
            sync_index=sync_idx,
            canonical_dir=fix["canonical_dir"],
            audio_loader=audio_loader,
            salience_cache_dir=fix["salience_cache_dir"],
            cache_dir=cache_dir,
            model_config=mcfg,
            is_train=False,
            stage1_max_workers=1,
        )
        it0 = ds_tr[0]
        assert it0["beats"].dtype == np.float64
        batch_c = collate_v4_sft_batch([it0, ds_tr[1]], q_chunk_size=mcfg.q_chunk_size)
        assert batch_c["beats"].dtype == torch.float64
        for req_k in ("bar_boundary", "v_nov_crossed", "ssm_q_idx", "ssm_k_idx", "ssm_q_mask", "ssm_k_mask", "ssm_group_sim", "ssm_chunk_group_id"):
            assert req_k in batch_c and isinstance(batch_c[req_k], torch.Tensor)

        # M3 Wave-2 cache hygiene: shifted aligned_grid SSM MUST NOT write into --salience-cache-dir!
        from dataclasses import replace as dc_replace

        sal_ssm_dir = fix["salience_cache_dir"] / "ssm"
        before_ssm_files = {p.name for p in sal_ssm_dir.glob("*.npz")} if sal_ssm_dir.exists() else set()
        shifted_sync = {
            cid: (dc_replace(se, shift_ms=26.122, is_synced=True) if cid in {m.chart_id for m in meta_va} else se)
            for cid, se in sync_idx.items()
        }
        val_ds_shift = V4SFTDataset(
            meta_va,
            sync_index=shifted_sync,
            canonical_dir=fix["canonical_dir"],
            audio_loader=audio_loader,
            salience_cache_dir=fix["salience_cache_dir"],
            cache_dir=cache_dir,
            model_config=mcfg,
            is_train=False,
        )
        _ = evaluate_val_rollouts(
            LiquidManiaV4Net(mcfg).eval(),
            val_ds=val_ds_shift,
            eval_val_limit=2,
            max_steps=16,
            aligned_ssm_cache_dir=cache_dir / "aligned_ssm",
        )
        after_ssm_files = {p.name for p in sal_ssm_dir.glob("*.npz")} if sal_ssm_dir.exists() else set()
        assert after_ssm_files == before_ssm_files, (
            f"Wave-2 salience_cache_dir polluted with shifted SSMs: {after_ssm_files - before_ssm_files}"
        )
        assert list((cache_dir / "aligned_ssm" / "ssm").glob("*.npz")), "Expected shifted SSM cached in cache_dir/aligned_ssm"

        # Nit 6: D1 without --demucs-dir MUST fail fast with clear ValueError!
        smoke_cfg = {
            "model": {
                "sample_rate": 48000,
                "trigger_variant": "A2",
                "demucs_variant": "D0",
                "d_model": 32,
                "enc_layers": 1,
                "dec_layers": 2,
                "d_ff": 64,
                "n_heads": 4,
                "d_ptr": 16,
                "q_chunk_size": 16,
                "w_look_sec": 3.0,
                "w_stride_sec": 2.5,
                "m_max": 24000,
                "m_max_a3": 42000,
                "theta_trig": 0.25,
                "theta_pitch": 0.35,
                "d_z": 8,
                "sustain_pos_weight": 4.0,
            },
            "training": {
                "seed": 42,
                "total_steps": 3,
                "warmup_steps": 1,
                "log_every": 1,
                "val_every": 2,
                "early_stopping_patience": 0,
                "lr": 1.0e-3,
                "min_lr": 1.0e-4,
                "weight_decay": 0.01,
                "betas": [0.9, 0.95],
                "grad_clip": 1.0,
                "eff_batch_size": 2,
                "bucket_batch_size": 2,
                "bucket_window_size": 4,
                "max_n_budget": 18000,
                "max_l_budget": 96000,
                "w_time": 1.0,
                "w_note": 1.0,
                "w_hs": 0.3,
                "ema_decay": 0.99,
                "ema_warmup_steps": 2,
                "amp_dtype": "fp32",
                "grad_checkpoint_encoder": False,
                "torch_compile": False,
                "num_workers": 0,
                "val_max_charts": 2,
                "eval_val_limit": 2,
                "eval_cfg_scale": 1.0,
                "eval_temperature": 0.85,
                "eval_top_p": 0.92,
                "eval_max_steps": 16,
            },
            "data": {
                "min_sunny_sr": 3.0,
                "max_sunny_sr": 9.5,
                "min_note_count": 100,
                "max_grouped_rows": 8000,
                "core_multiplier": 2.0,
                "max_cluster_mult": 2.5,
                "max_oversample_cap": 3.5,
                "target_zero_lag_ms": 3.0,
                "min_coverage": 0.50,
                "max_offgrid_ratio": 0.50,
                "min_sync_contrast": 3.0,
                "p_varispeed": 0.0,
                "p_mirror": 0.5,
                "p_grid_jitter": 0.0,
                "p_octave_relabel": 0.0,
                "cache_max_gb": 1.0,
            },
        }
        cfg_path = tmp_path / "rev_smoke.yaml"
        cfg_path.write_text(yaml.safe_dump(smoke_cfg), encoding="utf-8")
        with pytest.raises(ValueError, match="D1 requires --demucs-dir"):
            trainer_main(
                [
                    "--config",
                    str(cfg_path),
                    "--variant",
                    "A2_D1",
                    "--audio-mode",
                    "local_ref",
                    "--canonical-dir",
                    str(fix["canonical_dir"]),
                    "--out-dir",
                    str(tmp_path / "d1_fail"),
                    "--device",
                    "cpu",
                ]
            )

        # M1 + M4: 3-step run with log_every=1 emits running-window stdout & jsonl with elapsed_data_sec + grad_norm
        out_m1 = tmp_path / "m1_run"
        capsys.readouterr()
        rc_m1 = trainer_main(
            [
                "--config",
                str(cfg_path),
                "--audio-mode",
                "local_ref",
                "--canonical-dir",
                str(fix["canonical_dir"]),
                "--salience-cache-dir",
                str(fix["salience_cache_dir"]),
                "--cache-dir",
                str(cache_dir),
                "--eval-val-metrics",
                "--out-dir",
                str(out_m1),
                "--device",
                "cpu",
            ]
        )
        assert rc_m1 == 0
        captured_out = capsys.readouterr().out
        assert "step=1/3" in captured_out and "step=2/3" in captured_out and "step=3/3" in captured_out
        log_lines = [
            json.loads(line)
            for line in (out_m1 / "train_log.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert [r["step"] for r in log_lines] == [1, 2, 3]
        for rec in log_lines:
            assert "grad_norm" in rec and math.isfinite(float(rec["grad_norm"]))
            assert "elapsed_data_sec" in rec and float(rec["elapsed_data_sec"]) >= 0.0
            assert "elapsed_train_sec" in rec and float(rec["elapsed_train_sec"]) > 0.0
        st_m1 = torch.load(out_m1 / "trainer_state.pt", map_location="cpu", weights_only=False)
        assert "elapsed_data_sec" in st_m1 and float(st_m1["elapsed_data_sec"]) >= 0.0
        eval_m1 = json.loads((out_m1 / "eval_val_metrics.json").read_text(encoding="utf-8"))
        assert eval_m1["checkpoint_kind"] == "best_val_loss"

        # M3 --eval-only empty val_ds raises RuntimeError!
        empty_fix = _build_synthetic_canonical_corpus(tmp_path / "empty_val", n_train=2, n_val=0, duration_sec=4.0)
        with pytest.raises(RuntimeError, match="Zero synced eligible"):
            trainer_main(
                [
                    "--config",
                    str(cfg_path),
                    "--audio-mode",
                    "local_ref",
                    "--canonical-dir",
                    str(empty_fix["canonical_dir"]),
                    "--salience-cache-dir",
                    str(empty_fix["salience_cache_dir"]),
                    "--cache-dir",
                    str(tmp_path / "empty_val_cache"),
                    "--eval-only",
                    "--ckpt",
                    str(out_m1 / "best_val_loss.pt"),
                    "--out-dir",
                    str(tmp_path / "empty_eval_out"),
                    "--device",
                    "cpu",
                ]
            )

        # M3 early_stopped == True selects best_val_loss.pt (evaluated_step == 1, NOT degraded step 2)
        import liquid_mania.v4.training.trainer_sft as trainer_mod

        es_cfg = dict(smoke_cfg)
        es_cfg["training"] = dict(smoke_cfg["training"], total_steps=4, val_every=1, early_stopping_patience=1)
        es_cfg_path = tmp_path / "es_smoke.yaml"
        es_cfg_path.write_text(yaml.safe_dump(es_cfg), encoding="utf-8")
        out_es = tmp_path / "es_run"
        orig_eval_tf = trainer_mod.evaluate_val_teacher_forced
        tf_calls = {"n": 0}

        def _fake_val_degrading(*args: Any, **kwargs: Any) -> dict[str, float]:
            tf_calls["n"] += 1
            vl = 1.0 if tf_calls["n"] == 1 else 2.5
            return {
                "val_loss": vl,
                "val_l_time": vl * 0.5,
                "val_l_note": vl * 0.4,
                "val_l_hitsound": vl * 0.1,
                "val_offset_mae_ms": 5.0,
                "val_charts": 2.0,
            }

        trainer_mod.evaluate_val_teacher_forced = _fake_val_degrading  # type: ignore[assignment]
        try:
            es_res = trainer_mod.run_sft_trainer(
                trainer_mod.build_arg_parser().parse_args(
                    [
                        "--config",
                        str(es_cfg_path),
                        "--audio-mode",
                        "local_ref",
                        "--canonical-dir",
                        str(fix["canonical_dir"]),
                        "--salience-cache-dir",
                        str(fix["salience_cache_dir"]),
                        "--cache-dir",
                        str(cache_dir),
                        "--eval-val-metrics",
                        "--out-dir",
                        str(out_es),
                        "--device",
                        "cpu",
                    ]
                )
            )
        finally:
            trainer_mod.evaluate_val_teacher_forced = orig_eval_tf  # type: ignore[assignment]

        assert es_res["early_stopped"] is True
        assert es_res["step"] == 2
        assert es_res["best_val_step"] == 1
        es_eval = json.loads((out_es / "eval_val_metrics.json").read_text(encoding="utf-8"))
        assert es_eval["checkpoint_kind"] == "best_val_loss"
        assert es_eval["evaluated_step"] == 1
        assert es_eval["early_stopped"] is True

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_cuda_amp_bf16_eval_rollout_on_fp32_model_and_pinned_collator(self, tmp_path: Path) -> None:
        from torch.utils.data import DataLoader

        from liquid_mania.v4.dataset.audio_loader import AudioLoader
        from liquid_mania.v4.model.liquid_v4_net import LiquidManiaV4Net
        from liquid_mania.v4.training.dataset import (
            V4MicroBatchCollator,
            V4SFTDataset,
            build_or_load_sync_index,
            load_v4_rc_corpus_metadata,
        )
        from liquid_mania.v4.training.trainer_sft import evaluate_val_rollouts

        device = torch.device("cuda")
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        fix = _build_synthetic_canonical_corpus(tmp_path / "cuda_m3", n_train=2, n_val=2, duration_sec=4.0)
        meta_all = load_v4_rc_corpus_metadata(fix["canonical_dir"], splits=("train", "val"))
        cache_dir = tmp_path / "cuda_m3_cache"
        sync_idx = build_or_load_sync_index(
            meta_all,
            canonical_dir=fix["canonical_dir"],
            salience_cache_dir=fix["salience_cache_dir"],
            cache_dir=cache_dir,
        )
        audio_loader = AudioLoader(mode="local_ref", canonical_dir=fix["canonical_dir"])
        mcfg = _make_small_v4_config()

        # 1) Pinned memory actually pins tensors returned by V4MicroBatchCollator in DataLoader!
        tr_ds = V4SFTDataset(
            [m for m in meta_all if m.split == "train"],
            sync_index=sync_idx,
            canonical_dir=fix["canonical_dir"],
            audio_loader=audio_loader,
            salience_cache_dir=fix["salience_cache_dir"],
            cache_dir=cache_dir,
            model_config=mcfg,
            is_train=False,
        )
        collator = V4MicroBatchCollator(q_chunk_size=mcfg.q_chunk_size)
        dl = DataLoader(tr_ds, batch_size=2, collate_fn=collator, pin_memory=True)
        sub_batches = next(iter(dl))
        assert len(sub_batches) >= 1
        assert sub_batches[0]["acoustic_u"].is_pinned()
        assert sub_batches[0]["times_ms"].is_pinned()
        assert sub_batches[0]["bar_boundary"].is_pinned()
        if sub_batches[0]["ssm_q_idx"].numel() > 0:
            assert sub_batches[0]["ssm_q_idx"].is_pinned()

        # 2) fp32 training model evaluated with bf16 AMP inside evaluate_val_rollouts (CUDAGraphs active at max_steps=48!)
        va_ds = V4SFTDataset(
            [m for m in meta_all if m.split == "val"],
            sync_index=sync_idx,
            canonical_dir=fix["canonical_dir"],
            audio_loader=audio_loader,
            salience_cache_dir=fix["salience_cache_dir"],
            cache_dir=cache_dir,
            model_config=mcfg,
            is_train=False,
        )
        model_fp32 = LiquidManiaV4Net(mcfg).to(device=device, dtype=torch.float32).eval()
        rep = evaluate_val_rollouts(
            model_fp32,
            val_ds=va_ds,
            eval_val_limit=2,
            max_steps=48,
            amp_dtype=amp_dtype,
            aligned_ssm_cache_dir=cache_dir / "aligned_ssm",
        )
        assert rep["n_evaluated"] == 2
        assert math.isfinite(float(rep["LayerA_composite"]))


# ===========================================================================
# Test Group 9: Wave-3 Hardening — Triton Scan, --val-eval-ids, Dropout,
#               Legal-Only Label Smoothing & Train Pack Hygiene
# ===========================================================================


class TestGroup9Wave3HardeningAndTritonScan:
    def test_triton_scan_chunked_reference_math_and_env_killswitch(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import os

        import liquid_mania.v4.model._triton_scan as ts_mod
        import liquid_mania.v4.model.liquid_scan as ls_mod
        from liquid_mania.v4.model._triton_scan import (
            TRITON_SCAN_BLOCK_D,
            TRITON_SCAN_BLOCK_L,
            _chunked_scan_reference,
            _should_use_triton_scan,
        )
        from liquid_mania.v4.model.liquid_scan import _blelloch_scan_forward, parallel_linear_scan

        assert TRITON_SCAN_BLOCK_L >= 64 and (TRITON_SCAN_BLOCK_L & (TRITON_SCAN_BLOCK_L - 1)) == 0
        assert TRITON_SCAN_BLOCK_D >= 16 and (TRITON_SCAN_BLOCK_D & (TRITON_SCAN_BLOCK_D - 1)) == 0

        # 1) Exact parity of 3-pass chunked scan algorithm across edge & multi-chunk lengths
        torch.manual_seed(9011)
        for seq_len in (1, 2, 37, 255, 256, 257, 1024, 1025, 2500):
            a = torch.rand(2, seq_len, 19, dtype=torch.float32) * 0.92
            u = torch.randn(2, seq_len, 19, dtype=torch.float32)
            h0 = torch.randn(2, 19, dtype=torch.float32)
            for use_init in (False, True):
                hi = h0 if use_init else None
                y_chunk = _chunked_scan_reference(a, u, h_init=hi, block_l=TRITON_SCAN_BLOCK_L)
                y_blel = _blelloch_scan_forward(a, u, hi)
                assert y_chunk.shape == y_blel.shape and y_chunk.dtype == torch.float32
                assert torch.allclose(y_chunk, y_blel, atol=1e-5), (
                    f"L={seq_len}, init={use_init}: max diff={(y_chunk - y_blel).abs().max().item():.3e}"
                )

        # 2) Multi-level recursive hierarchy check (L=200 with block_l=8 -> 3 recursive levels!)
        a_rec = torch.rand(2, 200, 11, dtype=torch.float32) * 0.9
        u_rec = torch.randn(2, 200, 11, dtype=torch.float32)
        h0_rec = torch.randn(2, 11, dtype=torch.float32)
        for hi in (None, h0_rec):
            y_rec = _chunked_scan_reference(a_rec, u_rec, h_init=hi, block_l=8)
            y_ref = _blelloch_scan_forward(a_rec, u_rec, hi)
            assert torch.allclose(y_rec, y_ref, atol=1e-5)

        # 3) Dispatch predicate & LIQUID_DISABLE_TRITON_SCAN=1 kill-switch
        cpu_t = torch.randn(2, 16, 8, dtype=torch.float32)
        monkeypatch.delenv("LIQUID_DISABLE_TRITON_SCAN", raising=False)
        monkeypatch.setattr(ts_mod, "_HAS_TRITON", True)
        assert _should_use_triton_scan(cpu_t, cpu_t) is False

        class _FakeCudaTensor:
            def __init__(self, shape: tuple[int, ...], dtype: torch.dtype, is_cuda: bool = True) -> None:
                self.shape = shape
                self.dtype = dtype
                self.is_cuda = is_cuda

            def numel(self) -> int:
                n = 1
                for s in self.shape:
                    n *= s
                return n

        fake_f32 = _FakeCudaTensor((2, 16, 32), torch.float32, is_cuda=True)
        fake_f64 = _FakeCudaTensor((2, 16, 32), torch.float64, is_cuda=True)
        fake_l1 = _FakeCudaTensor((2, 1, 32), torch.float32, is_cuda=True)
        assert _should_use_triton_scan(fake_f32, fake_f32) is True  # type: ignore[arg-type]
        assert _should_use_triton_scan(fake_f64, fake_f64) is False  # type: ignore[arg-type]
        assert _should_use_triton_scan(fake_l1, fake_l1) is False  # type: ignore[arg-type]

        monkeypatch.setenv("LIQUID_DISABLE_TRITON_SCAN", "1")
        assert _should_use_triton_scan(fake_f32, fake_f32) is False  # type: ignore[arg-type]
        monkeypatch.delenv("LIQUID_DISABLE_TRITON_SCAN", raising=False)
        monkeypatch.setattr(ts_mod, "_HAS_TRITON", False)
        assert _should_use_triton_scan(fake_f32, fake_f32) is False  # type: ignore[arg-type]

        # 4) Spy verifies forward + reverse-scan backward dispatch AND kill-switch fallback
        calls: list[int] = []

        def _spy_triton_fwd(a_in: torch.Tensor, u_in: torch.Tensor, h0_in: torch.Tensor | None = None) -> torch.Tensor:
            calls.append(int(a_in.shape[1]))
            return _chunked_scan_reference(a_in, u_in, h_init=h0_in, block_l=8)

        monkeypatch.setattr(ls_mod, "_triton_linear_scan_forward", _spy_triton_fwd)
        monkeypatch.setattr(
            ls_mod,
            "_should_use_triton_scan",
            lambda a_in, u_in: os.environ.get("LIQUID_DISABLE_TRITON_SCAN", "0") != "1" and a_in.shape[1] >= 2,
        )

        a_t = (torch.rand(2, 37, 12, dtype=torch.float32) * 0.9).requires_grad_(True)
        u_t = torch.randn(2, 37, 12, dtype=torch.float32, requires_grad=True)
        h0_t = torch.randn(2, 12, dtype=torch.float32, requires_grad=True)
        a_ref = a_t.detach().clone().requires_grad_(True)
        u_ref = u_t.detach().clone().requires_grad_(True)
        h0_ref = h0_t.detach().clone().requires_grad_(True)

        y_tr = parallel_linear_scan(a_t, u_t, h_init=h0_t)
        g_out = torch.randn_like(y_tr)
        y_tr.backward(g_out)
        assert calls == [37, 37], f"Expected Triton dispatch on both fwd and bwd, got {calls}"

        y_rf = _naive_linear_scan_ref(a_ref, u_ref, h_init=h0_ref)
        y_rf.backward(g_out)
        assert torch.allclose(y_tr, y_rf, atol=1e-5)
        assert a_t.grad is not None and a_ref.grad is not None
        assert u_t.grad is not None and u_ref.grad is not None
        assert h0_t.grad is not None and h0_ref.grad is not None
        assert torch.allclose(a_t.grad, a_ref.grad, atol=1e-5)
        assert torch.allclose(u_t.grad, u_ref.grad, atol=1e-5)
        assert torch.allclose(h0_t.grad, h0_ref.grad, atol=1e-5)

        calls.clear()
        monkeypatch.setenv("LIQUID_DISABLE_TRITON_SCAN", "1")
        y_fb = parallel_linear_scan(a_t.detach(), u_t.detach(), h_init=h0_t.detach())
        assert calls == [], "Kill-switch LIQUID_DISABLE_TRITON_SCAN=1 MUST bypass Triton!"
        assert torch.allclose(y_fb, y_rf.detach(), atol=1e-5)

    def test_val_eval_ids_loader_and_deterministic_ordering(self, tmp_path: Path) -> None:
        import json
        import warnings
        import yaml

        from liquid_mania.v4.dataset.audio_loader import AudioLoader
        from liquid_mania.v4.model.liquid_v4_net import LiquidManiaV4Net
        from liquid_mania.v4.training.dataset import (
            V4SFTDataset,
            build_or_load_sync_index,
            load_v4_rc_corpus_metadata,
        )
        from liquid_mania.v4.training.trainer_sft import (
            build_arg_parser,
            evaluate_val_rollouts,
            load_val_eval_chart_ids,
        )

        # 1) Official configs/v4/val_eval_48.yaml loads all 48 IDs in exact listed order
        raw_48 = yaml.safe_load(Path("configs/v4/val_eval_48.yaml").read_text(encoding="utf-8"))
        expected_48 = [str(row["chart_id"]) for row in raw_48["charts"]]
        loaded_48 = load_val_eval_chart_ids("configs/v4/val_eval_48.yaml")
        assert len(loaded_48) == 48
        assert loaded_48 == expected_48

        # 2) Supports YAML list[str], JSON list[dict], JSON list[str], and rejects empty/invalid
        y_list = tmp_path / "ids_list.yaml"
        y_list.write_text("- c_b\n- c_a\n- c_b\n", encoding="utf-8")
        assert load_val_eval_chart_ids(y_list) == ["c_b", "c_a"]

        j_dicts = tmp_path / "ids_dicts.json"
        j_dicts.write_text(json.dumps([{"chart_id": "id_2"}, {"chart_id": "id_1"}]), encoding="utf-8")
        assert load_val_eval_chart_ids(j_dicts) == ["id_2", "id_1"]

        j_strs = tmp_path / "ids_strs.json"
        j_strs.write_text(json.dumps(["id_x", "id_y"]), encoding="utf-8")
        assert load_val_eval_chart_ids(j_strs) == ["id_x", "id_y"]

        j_empty = tmp_path / "ids_empty.json"
        j_empty.write_text("[]", encoding="utf-8")
        with pytest.raises(ValueError):
            load_val_eval_chart_ids(j_empty)

        # 3) CLI parser exposes --val-eval-ids
        parser = build_arg_parser()
        parsed = parser.parse_args(
            [
                "--config",
                "configs/v4/train_v4_rc_ultra.yaml",
                "--canonical-dir",
                str(tmp_path),
                "--out-dir",
                str(tmp_path / "out"),
                "--val-eval-ids",
                "configs/v4/val_eval_48.yaml",
            ]
        )
        assert parsed.val_eval_ids == "configs/v4/val_eval_48.yaml"

        # 4) evaluate_val_rollouts preserves explicit listed order, warns on missing, errors on zero match
        fix = _build_synthetic_canonical_corpus(tmp_path, n_train=2, n_val=2, duration_sec=4.0)
        audio_loader = AudioLoader(mode="local_ref", canonical_dir=fix["canonical_dir"])
        val_meta = load_v4_rc_corpus_metadata(fix["canonical_dir"], splits=("val",))
        cache_dir = tmp_path / "stage1_cache"
        sync_idx = build_or_load_sync_index(
            val_meta,
            canonical_dir=fix["canonical_dir"],
            salience_cache_dir=fix["salience_cache_dir"],
            cache_dir=cache_dir,
            audio_loader=audio_loader,
        )
        mcfg = _make_small_v4_config()
        val_ds = V4SFTDataset(
            val_meta,
            sync_index=sync_idx,
            canonical_dir=fix["canonical_dir"],
            audio_loader=audio_loader,
            salience_cache_dir=fix["salience_cache_dir"],
            cache_dir=cache_dir,
            model_config=mcfg,
            is_train=False,
        )
        assert len(val_ds.meta_rows) == 2
        c0, c1 = val_ds.meta_rows[0].chart_id, val_ds.meta_rows[1].chart_id
        model = LiquidManiaV4Net(mcfg).eval()

        # Reversed order strictly respected (bypassing select_deterministic_val_eval_subset sorting!)
        rep_rev = evaluate_val_rollouts(
            model,
            val_ds=val_ds,
            eval_val_limit=1,  # Must NOT truncate explicit val_eval_chart_ids!
            max_steps=16,
            val_eval_chart_ids=[c1, c0],
            aligned_ssm_cache_dir=cache_dir / "aligned_ssm",
        )
        assert [r["chart_id"] for r in rep_rev["per_chart"]] == [c1, c0]

        # Partial match emits warning & evaluates matched charts in listed order
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            rep_part = evaluate_val_rollouts(
                model,
                val_ds=val_ds,
                max_steps=16,
                val_eval_chart_ids=["nonexistent_chart_999", c1],
                aligned_ssm_cache_dir=cache_dir / "aligned_ssm",
            )
        assert [r["chart_id"] for r in rep_part["per_chart"]] == [c1]
        assert any("nonexistent_chart_999" in str(w.message) or "missing" in str(w.message).lower() for w in caught)

        # Zero match raises clear ValueError
        with pytest.raises(ValueError, match="val_eval_chart_ids"):
            evaluate_val_rollouts(
                model,
                val_ds=val_ds,
                max_steps=16,
                val_eval_chart_ids=["does_not_exist_1", "does_not_exist_2"],
                aligned_ssm_cache_dir=cache_dir / "aligned_ssm",
            )

        # 5) End-to-end --eval-only: CLI --val-eval-ids overrides YAML training.val_eval_ids
        from dataclasses import asdict
        from liquid_mania.v4.training.trainer_sft import main as trainer_main

        yaml_ids_path = tmp_path / "yaml_ids.yaml"
        yaml_ids_path.write_text(yaml.safe_dump({"charts": [{"chart_id": c0}]}), encoding="utf-8")
        cli_ids_path = tmp_path / "cli_ids.json"
        cli_ids_path.write_text(json.dumps([c1, c0]), encoding="utf-8")

        e2e_cfg = {
            "model": asdict(mcfg),
            "training": {
                "seed": 42,
                "eval_val_limit": 1,
                "val_eval_ids": str(yaml_ids_path),
                "eval_max_steps": 12,
                "amp_dtype": "fp32",
            },
            "data": {"cache_max_gb": 1.0},
        }
        e2e_cfg_path = tmp_path / "e2e_val_ids.yaml"
        e2e_cfg_path.write_text(yaml.safe_dump(e2e_cfg), encoding="utf-8")
        e2e_ckpt = tmp_path / "e2e_model.pt"
        model.save_checkpoint(e2e_ckpt)

        # Without CLI flag -> uses YAML training.val_eval_ids ([c0])
        out_yaml = tmp_path / "out_yaml_ids"
        trainer_main(
            [
                "--config",
                str(e2e_cfg_path),
                "--audio-mode",
                "local_ref",
                "--canonical-dir",
                str(fix["canonical_dir"]),
                "--salience-cache-dir",
                str(fix["salience_cache_dir"]),
                "--cache-dir",
                str(cache_dir),
                "--eval-only",
                "--ckpt",
                str(e2e_ckpt),
                "--out-dir",
                str(out_yaml),
                "--device",
                "cpu",
            ]
        )
        rep_yaml = json.loads((out_yaml / "eval_val_metrics.json").read_text(encoding="utf-8"))
        assert [r["chart_id"] for r in rep_yaml["per_chart"]] == [c0]

        # With CLI --val-eval-ids -> overrides YAML ([c1, c0] in exact order!)
        out_cli = tmp_path / "out_cli_ids"
        trainer_main(
            [
                "--config",
                str(e2e_cfg_path),
                "--audio-mode",
                "local_ref",
                "--canonical-dir",
                str(fix["canonical_dir"]),
                "--salience-cache-dir",
                str(fix["salience_cache_dir"]),
                "--cache-dir",
                str(cache_dir),
                "--eval-only",
                "--ckpt",
                str(e2e_ckpt),
                "--val-eval-ids",
                str(cli_ids_path),
                "--out-dir",
                str(out_cli),
                "--device",
                "cpu",
            ]
        )
        rep_cli = json.loads((out_cli / "eval_val_metrics.json").read_text(encoding="utf-8"))
        assert [r["chart_id"] for r in rep_cli["per_chart"]] == [c1, c0]

    def test_residual_dropout_train_eval_state_dict_parity_and_legacy_checkpoint(
        self, tmp_path: Path
    ) -> None:
        from dataclasses import asdict

        from liquid_mania.v4.model.liquid_v4_net import LiquidManiaV4Net, V4ModelConfig

        base_cfg = _make_small_v4_config()
        assert base_cfg.residual_dropout == 0.0

        drop_dict = asdict(base_cfg)
        drop_dict["residual_dropout"] = 0.10
        drop_cfg = V4ModelConfig(**drop_dict)
        assert drop_cfg.residual_dropout == pytest.approx(0.10)

        with pytest.raises(ValueError):
            V4ModelConfig(**{**drop_dict, "residual_dropout": -0.05})
        with pytest.raises(ValueError):
            V4ModelConfig(**{**drop_dict, "residual_dropout": 1.0})

        torch.manual_seed(9021)
        model_0 = LiquidManiaV4Net(base_cfg)
        model_d = LiquidManiaV4Net(drop_cfg)

        # Exact state_dict key parity (nn.Dropout adds zero params/buffers!)
        assert list(model_0.state_dict().keys()) == list(model_d.state_dict().keys())
        model_d.load_state_dict(model_0.state_dict(), strict=True)

        batch = _make_synthetic_batch(
            enc_lens=[48, 40],
            note_times_list=[[200.0 + 250.0 * i for i in range(10)], [250.0 + 250.0 * i for i in range(8)]],
            seed=9022,
        )

        # Eval mode: deterministic & bit-exact parity with residual_dropout=0.0
        model_0.eval()
        model_d.eval()
        with torch.no_grad():
            out_0 = model_0(batch)
            out_d1 = model_d(batch)
            out_d2 = model_d(batch)
        assert torch.equal(out_d1["logits_chord"], out_d2["logits_chord"])
        assert torch.equal(out_0["logits_chord"], out_d1["logits_chord"])
        assert torch.equal(out_0["pointer_nll"], out_d1["pointer_nll"])

        # Train mode: residual_dropout=0.10 injects stochasticity in BOTH encoder and decoder
        model_0.train()
        model_d.train()
        torch.manual_seed(11)
        enc_0_a = model_0.encode(batch["acoustic_u"], batch["times_ms"], batch["beats"], batch["enc_lengths"])
        torch.manual_seed(22)
        enc_0_b = model_0.encode(batch["acoustic_u"], batch["times_ms"], batch["beats"], batch["enc_lengths"])
        assert torch.equal(enc_0_a, enc_0_b)

        torch.manual_seed(11)
        enc_d_a = model_d.encode(batch["acoustic_u"], batch["times_ms"], batch["beats"], batch["enc_lengths"])
        torch.manual_seed(22)
        enc_d_b = model_d.encode(batch["acoustic_u"], batch["times_ms"], batch["beats"], batch["enc_lengths"])
        assert not torch.allclose(enc_d_a, enc_d_b, atol=1e-6), "Encoder residual_dropout had no effect in train()!"

        # Decoder dropout active independently (disable SSM dropout to isolate residual dropout)
        model_d.decoder.ssm_recall.dropout_p = 0.0
        torch.manual_seed(33)
        dec_d_a = model_d.decoder(enc_0_a.detach(), batch)["logits_chord"]
        torch.manual_seed(44)
        dec_d_b = model_d.decoder(enc_0_a.detach(), batch)["logits_chord"]
        assert not torch.allclose(dec_d_a, dec_d_b, atol=1e-6), "Decoder residual_dropout had no effect in train()!"

        # Legacy checkpoint without residual_dropout key loads cleanly with strict=True
        legacy_ckpt = tmp_path / "legacy_pre_wave3.pt"
        model_0.save_checkpoint(legacy_ckpt)
        payload = torch.load(legacy_ckpt, map_location="cpu", weights_only=True)
        payload["model_config"].pop("residual_dropout", None)
        assert "residual_dropout" not in payload["model_config"]
        torch.save(payload, legacy_ckpt)

        reloaded = LiquidManiaV4Net.from_checkpoint(legacy_ckpt, device="cpu")
        assert reloaded.config.residual_dropout == 0.0
        reloaded.eval()
        with torch.no_grad():
            assert torch.equal(reloaded(batch)["logits_chord"], out_0["logits_chord"])

    def test_legal_class_only_chord_label_smoothing_zero_nan_with_3_blocked_lanes(self) -> None:
        from liquid_mania.v4.model.liquid_decoder import (
            N_CHORD_CLASSES,
            compute_chord_legality_mask,
        )
        from liquid_mania.v4.model.prefix_cond import apply_legality_mask
        from liquid_mania.v4.training.losses import compute_v4_sft_losses

        bsz, n_steps = 2, 4
        torch.manual_seed(9031)
        raw_logits = torch.randn(bsz, n_steps, N_CHORD_CLASSES, dtype=torch.float32)

        # Build legality mask:
        #   step 0: 0 lanes blocked -> all 15 classes legal
        #   step 1: 3 lanes (0, 1, 2) blocked by held LNs -> ONLY lane 3 (class 7: 0b1000 - 1) legal!
        #   step 2: 2 lanes (0, 3) blocked -> 3 classes legal ({1}, {2}, {1,2})
        #   step 3: PAD step
        end_b = torch.full((bsz, n_steps, 4), float("-inf"), dtype=torch.float64)
        cur_b = torch.tensor([[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]], dtype=torch.float64)
        end_b[:, 1, 0:3] = 5.0  # lanes 0, 1, 2 held past cur_b=2.0 -> 3 lanes blocked!
        end_b[:, 2, 0] = 5.0
        end_b[:, 2, 3] = 5.0  # lanes 0, 3 held -> 2 lanes blocked (3 legal chords: 1, 3, 5 -> 0b0010, 0b0100, 0b0110)

        legal_mask, blocked = compute_chord_legality_mask(end_b, cur_b, release_buf_b=0.0)
        assert int(blocked[0, 1].sum().item()) == 3
        assert int(legal_mask[0, 1].sum().item()) == 1
        assert int(legal_mask[0, 2].sum().item()) == 3

        chord_tgt = torch.tensor([[0, 7, 1, 0], [4, 7, 5, 0]], dtype=torch.long)
        is_valid = torch.tensor([[True, True, True, False], [True, True, True, False]])
        is_note = is_valid.clone()

        def _make_io(mask_val_dtype: torch.dtype, include_legal_key: bool) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], torch.Tensor]:
            logits_leaf = raw_logits.clone().detach().requires_grad_(True)
            masked = apply_legality_mask(logits_leaf.to(dtype=mask_val_dtype), legal_mask).float()
            outputs: dict[str, torch.Tensor] = {
                "pointer_nll": torch.zeros((bsz, n_steps), dtype=torch.float32),
                "t_hat_ms": torch.zeros((bsz, n_steps), dtype=torch.float64),
                "logits_chord": masked,
                "logits_sustain_gate": torch.zeros((bsz, n_steps, 4), dtype=torch.float32),
                "dur_beats_pred": torch.ones((bsz, n_steps, 4), dtype=torch.float32),
                "logits_hitsound": torch.zeros((bsz, n_steps, 8), dtype=torch.float32),
                "logits_volume": torch.zeros((bsz, n_steps, 5), dtype=torch.float32),
                "is_valid_step": is_valid,
                "is_note_step": is_note,
            }
            if include_legal_key:
                outputs["legal_chord_mask"] = legal_mask
            batch = {
                "t_after_ms": torch.zeros((bsz, n_steps), dtype=torch.float64),
                "chord_class": chord_tgt,
                "sustain_gate": torch.zeros((bsz, n_steps, 4), dtype=torch.bool),
                "dur_beats": torch.zeros((bsz, n_steps, 4), dtype=torch.float32),
                "is_deco_ln": torch.zeros((bsz,), dtype=torch.bool),
                "has_nontrivial_hitsounds": torch.zeros((bsz,), dtype=torch.bool),
            }
            return outputs, batch, logits_leaf

        # 1) Exact parity when chord_label_smoothing == 0.0
        out0, b0, _ = _make_io(torch.float32, include_legal_key=True)
        bd_def = compute_v4_sft_losses(out0, b0)
        bd_zero = compute_v4_sft_losses(out0, b0, chord_label_smoothing=0.0)
        assert torch.allclose(bd_def.l_chord, bd_zero.l_chord, atol=0.0)

        # 2) Zero NaN/Inf on BOTH fp32 (-1e9) and fp16 (-1e4) masked illegal classes, with or without legal_chord_mask key
        for mask_dtype in (torch.float32, torch.float16):
            for incl_key in (True, False):
                outs, b_in, leaf = _make_io(mask_dtype, include_legal_key=incl_key)
                bd = compute_v4_sft_losses(outs, b_in, chord_label_smoothing=0.05)
                assert torch.isfinite(bd.l_chord) and torch.isfinite(bd.total)
                assert float(bd.l_chord.item()) < 50.0, f"Illegal -1e9/-1e4 leaked into smooth loss: {bd.l_chord.item()}"
                bd.total.backward()
                assert leaf.grad is not None and torch.all(torch.isfinite(leaf.grad))
                # Gradients on every illegal class MUST be strictly 0.0!
                illegal_grads = leaf.grad[~legal_mask]
                assert torch.all(illegal_grads == 0.0), f"Non-zero grad on illegal chord class: {illegal_grads.abs().max()}"

        # 3) Exact mathematical match vs F.cross_entropy(label_smoothing=0.05) when all 15 classes are legal
        all_legal_out, all_legal_b, _ = _make_io(torch.float32, include_legal_key=False)
        all_legal_out["logits_chord"] = raw_logits.clone()
        all_legal_out["is_note_step"] = torch.ones((bsz, n_steps), dtype=torch.bool)
        bd_all = compute_v4_sft_losses(all_legal_out, all_legal_b, chord_label_smoothing=0.05)
        ref_ce = torch.nn.functional.cross_entropy(
            raw_logits.reshape(-1, N_CHORD_CLASSES),
            chord_tgt.reshape(-1),
            label_smoothing=0.05,
        )
        assert torch.allclose(bd_all.l_chord, ref_ce, atol=1e-6)

        # 4) Single legal class (3 lanes blocked) yields exact 0.0 smoothed loss
        only_3blk_out, only_3blk_b, _ = _make_io(torch.float32, include_legal_key=True)
        only_3blk_mask = torch.zeros((bsz, n_steps), dtype=torch.bool)
        only_3blk_mask[:, 1] = True
        only_3blk_out["is_note_step"] = only_3blk_mask
        bd_1legal = compute_v4_sft_losses(only_3blk_out, only_3blk_b, chord_label_smoothing=0.05)
        assert float(bd_1legal.l_chord.item()) == pytest.approx(0.0, abs=1e-6)

        # 5) Invalid smoothing values rejected
        with pytest.raises(ValueError):
            compute_v4_sft_losses(out0, b0, chord_label_smoothing=-0.01)
        with pytest.raises(ValueError):
            compute_v4_sft_losses(out0, b0, chord_label_smoothing=1.0)

    def test_pack_hygiene_drop_packs_all_and_le_epsilon_train_only(self, tmp_path: Path) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        from liquid_mania.v4.dataset.schema import charts_pa_schema, sidecar_pa_schema
        from liquid_mania.v4.training.dataset import load_v4_rc_corpus_metadata

        # Build a 9-chart corpus: 7 train charts + 2 val charts
        fix = _build_synthetic_canonical_corpus(tmp_path, n_train=7, n_val=2, duration_sec=4.0)
        cdir = fix["canonical_dir"]

        ch_rows = pq.read_table(cdir / "charts.parquet").to_pylist()
        sc_rows = pq.read_table(cdir / "sidecar_v4.parquet").to_pylist()
        assert len(ch_rows) == 9 and len(sc_rows) == 9

        # Customize metadata & dan_tier across the 7 train + 2 val charts:
        #  0 (train): drop_packs_all match (mixed case in title) even at zeta -> DROP
        #  1 (train): drop_packs_le_epsilon match ("WDS0 Dan") at epsilon -> DROP
        #  2 (train): drop_packs_le_epsilon match ("Epsilon Fragmented Nexus") at delta -> DROP
        #  3 (train): drop_packs_le_epsilon match ("Beajek's Epsilon Speed Practice Pack" in creator/version) at None -> DROP
        #  4 (train): drop_packs_le_epsilon match ("WDS0 Dan") at zeta -> KEEP (> epsilon!)
        #  5 (train): drop_packs_le_epsilon match ("Epsilon Eternal Sonic Eclipse") at eta -> KEEP (> epsilon!)
        #  6 (train): normal clean chart at 10th -> KEEP
        #  7 (val):   drop_packs_all match at 10th -> KEEP (val MUST NEVER be mutated!)
        #  8 (val):   drop_packs_le_epsilon match at epsilon -> KEEP (val MUST NEVER be mutated!)
        specs = [
            ("Various", "Million Master 2024 Jack Entrance Test", "10th", "Mapper", "zeta"),
            ("Various", "WDS0 Dan Pack", "Epsilon", "WDS0", "epsilon"),
            ("Various", "Epsilon Fragmented Nexus", "V2", "Author", "delta"),
            ("Various", "Practice Song", "Speed", "Beajek's Epsilon Speed Practice Pack", None),
            ("Various", "WDS0 Dan Pack", "Zeta", "WDS0", "zeta"),
            ("Various", "Epsilon Eternal Sonic Eclipse", "Eta", "Mapper", "eta"),
            ("Camellia", "Clean Tournament Song", "Extra", "shadiaojunshi", "10th"),
            ("Various", "Anto's Neutral Pack - Dense Chordjack Edition", "CJ", "Anto", "10th"),
            ("Various", "WDS0 Dan Pack", "Epsilon", "WDS0", "epsilon"),
        ]
        for idx, (art, tit, ver, cre, d_tier) in enumerate(specs):
            ch_rows[idx]["artist"] = art
            ch_rows[idx]["title"] = tit
            ch_rows[idx]["version"] = ver
            ch_rows[idx]["creator"] = cre
            sc_rows[idx]["dan_tier"] = d_tier

        pq.write_table(pa.Table.from_pylist(ch_rows, schema=charts_pa_schema()), cdir / "charts.parquet")
        pq.write_table(pa.Table.from_pylist(sc_rows, schema=sidecar_pa_schema()), cdir / "sidecar_v4.parquet")

        drop_all = [
            "million master 2024 jack entrance test",
            "anto's neutral pack - dense chordjack edition",
        ]
        drop_le_eps = [
            "wds0 dan",
            "epsilon fragmented nexus",
            "epsilon eternal sonic eclipse",
            "beajek's epsilon speed practice pack",
        ]

        # Without pack rules: all 9 eligible charts loaded
        all_unfiltered = load_v4_rc_corpus_metadata(cdir, splits=("train", "val"))
        assert len(all_unfiltered) == 9

        # With pack rules: strictly train 0..3 dropped; train 4,5,6 + BOTH val 7,8 kept!
        filtered = load_v4_rc_corpus_metadata(
            cdir,
            splits=("train", "val"),
            drop_packs_all=drop_all,
            drop_packs_le_epsilon=drop_le_eps,
        )
        kept_ids = {m.chart_id for m in filtered}
        expected_kept = {
            ch_rows[4]["chart_id"],
            ch_rows[5]["chart_id"],
            ch_rows[6]["chart_id"],
            ch_rows[7]["chart_id"],
            ch_rows[8]["chart_id"],
        }
        assert kept_ids == expected_kept, f"Expected {sorted(expected_kept)}, got {sorted(kept_ids)}"

        # With drop_packs_lt_epsilon: train 1 (epsilon) is KEPT while delta/None (2,3) remain dropped!
        filtered_lt = load_v4_rc_corpus_metadata(
            cdir,
            splits=("train", "val"),
            drop_packs_all=drop_all,
            drop_packs_lt_epsilon=drop_le_eps,
        )
        assert {m.chart_id for m in filtered_lt} == (expected_kept | {ch_rows[1]["chart_id"]})

    def test_stage1_cache_u8z_roundtrip_compat_and_edge_cases(self, tmp_path: Path) -> None:
        """Per-channel uint8(+zstd) Stage1FeatureCache shrinks size ~2x, keeps <0.01 MAE, and stays cross-compatible."""
        from liquid_mania.v4.training.dataset import Stage1FeatureCache

        rng = np.random.default_rng(123)
        t_ms = np.arange(512, dtype=np.float64) * 10.0
        u = rng.normal(0.0, 1.0, size=(512, 344)).astype(np.float32)
        u[:, 0] = 0.0  # constant zero channel
        u[:, 1] = -2.5  # constant non-zero channel
        u[0, 2] = 1e6  # extreme positive clip
        u[1, 2] = -1e6  # extreme negative clip

        c_fp16 = Stage1FeatureCache(tmp_path / "fp16", max_gb=1.0, storage_mode="fp16")
        c_u8z = Stage1FeatureCache(tmp_path / "u8z", max_gb=1.0, storage_mode="u8z")

        assert c_fp16.save("sha_a", 100, "h0", t_ms, u, 5120.0) is True
        assert c_u8z.save("sha_a", 100, "h0", t_ms, u, 5120.0) is True

        sz_fp16 = c_fp16._entry_path("sha_a", 100, "h0").stat().st_size
        sz_u8z = c_u8z._entry_path("sha_a", 100, "h0").stat().st_size
        assert sz_u8z < 0.60 * sz_fp16, f"Expected u8z < 60% of fp16, got {sz_u8z} vs {sz_fp16}"

        # Cross-compatible reader: default fp16 cache can transparently load u8z files!
        c_reader = Stage1FeatureCache(tmp_path / "u8z", max_gb=0.0)
        loaded = c_reader.load("sha_a", 100, "h0")
        assert loaded is not None
        t_rec, u_rec, dur_rec = loaded
        assert np.array_equal(t_rec, t_ms)
        assert dur_rec == pytest.approx(5120.0)
        assert u_rec.dtype == np.float32 and u_rec.shape == u.shape and np.all(np.isfinite(u_rec))
        assert np.allclose(u_rec[:, 0], 0.0, atol=1e-6)
        assert np.allclose(u_rec[:, 1], -2.5, atol=1e-6)
        assert float(u_rec[0, 2]) == pytest.approx(65000.0, rel=1e-2)
        assert float(u_rec[1, 2]) == pytest.approx(-65000.0, rel=1e-2)
        # Normal z-scored channels keep tight quantization fidelity (<0.02 mean abs error)
        normal_err = np.abs(u_rec[:, 3:] - u[:, 3:])
        assert float(normal_err.mean()) < 0.02

        # Empty (0, 344) edge case
        t_empty = np.zeros((0,), dtype=np.float64)
        u_empty = np.zeros((0, 344), dtype=np.float32)
        assert c_u8z.save("sha_empty", 100, "h0", t_empty, u_empty, 0.0) is True
        loaded_e = c_reader.load("sha_empty", 100, "h0")
        assert loaded_e is not None and loaded_e[1].shape == (0, 344)

        with pytest.raises(ValueError, match="storage_mode"):
            Stage1FeatureCache(tmp_path / "bad", max_gb=1.0, storage_mode="invalid")  # type: ignore[arg-type]

    def test_sft_init_ckpt_and_freeze_encoder_keeps_encoder_exact_and_updates_decoder(self, tmp_path: Path) -> None:
        """--init-ckpt warm-starts EMA weights into a fresh schedule and --freeze-encoder keeps Encoder bit-exact."""
        import yaml

        import liquid_mania.v4.training.trainer_sft as trainer_mod
        from liquid_mania.v4.model.liquid_v4_net import LiquidManiaV4Net, V4ModelConfig

        fix = _build_synthetic_canonical_corpus(tmp_path / "warm", n_train=4, n_val=2, duration_sec=4.0)
        cfg_dict = {
            "model": {
                "sample_rate": 48000,
                "trigger_variant": "A2",
                "demucs_variant": "D0",
                "d_model": 32,
                "enc_layers": 1,
                "dec_layers": 2,
                "d_ff": 64,
                "n_heads": 4,
                "d_ptr": 16,
                "q_chunk_size": 16,
                "w_look_sec": 3.0,
                "w_stride_sec": 2.5,
                "m_max": 24000,
                "m_max_a3": 42000,
                "theta_trig": 0.25,
                "theta_pitch": 0.35,
                "d_z": 8,
                "sustain_pos_weight": 4.0,
                "residual_dropout": 0.1,
            },
            "training": {
                "seed": 77,
                "total_steps": 2,
                "warmup_steps": 1,
                "log_every": 1,
                "val_every": 2,
                "early_stopping_patience": 0,
                "lr": 1.0e-3,
                "min_lr": 1.0e-4,
                "weight_decay": 0.01,
                "betas": [0.9, 0.95],
                "grad_clip": 1.0,
                "eff_batch_size": 2,
                "bucket_batch_size": 2,
                "bucket_window_size": 4,
                "max_n_budget": 18000,
                "max_l_budget": 96000,
                "w_time": 1.0,
                "w_note": 1.0,
                "w_hs": 0.3,
                "ema_decay": 0.9,
                "ema_warmup_steps": 1,
                "amp_dtype": "fp32",
                "grad_checkpoint_encoder": True,
                "torch_compile": False,
                "num_workers": 0,
                "val_max_charts": 2,
            },
            "data": {"p_varispeed": 0.0, "p_mirror": 0.0, "p_grid_jitter": 0.0, "p_octave_relabel": 0.0},
        }
        cfg_path = tmp_path / "warm_cfg.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg_dict), encoding="utf-8")

        # Save an initial checkpoint with distinct EMA weights
        torch.manual_seed(999)
        init_net = LiquidManiaV4Net(V4ModelConfig(**cfg_dict["model"]))
        ema_sd = {k: (v.detach().clone() * 0.97) for k, v in init_net.state_dict().items()}
        init_ckpt = tmp_path / "init_sft.pt"
        init_net.save_checkpoint(
            init_ckpt,
            ema_state={"decay": 0.99, "warmup_steps": 1, "num_updates": 100, "shadow": ema_sd},
            ablation_meta={"step": 14000},
        )

        # Mutually exclusive with --resume
        with pytest.raises(ValueError, match="mutually exclusive"):
            trainer_mod.run_sft_trainer(
                trainer_mod.build_arg_parser().parse_args(
                    [
                        "--config", str(cfg_path),
                        "--audio-mode", "local_ref",
                        "--canonical-dir", str(fix["canonical_dir"]),
                        "--salience-cache-dir", str(fix["salience_cache_dir"]),
                        "--cache-dir", str(tmp_path / "c0"),
                        "--init-ckpt", str(init_ckpt),
                        "--resume", str(init_ckpt),
                        "--out-dir", str(tmp_path / "o0"),
                        "--device", "cpu",
                    ]
                )
            )

        out_dir = tmp_path / "warm_out"
        res = trainer_mod.run_sft_trainer(
            trainer_mod.build_arg_parser().parse_args(
                [
                    "--config", str(cfg_path),
                    "--audio-mode", "local_ref",
                    "--canonical-dir", str(fix["canonical_dir"]),
                    "--salience-cache-dir", str(fix["salience_cache_dir"]),
                    "--cache-dir", str(tmp_path / "warm_cache"),
                    "--init-ckpt", str(init_ckpt),
                    "--freeze-encoder",
                    "--out-dir", str(out_dir),
                    "--device", "cpu",
                ]
            )
        )
        assert res["step"] == 2
        fin_model = LiquidManiaV4Net.from_checkpoint(out_dir / "final.pt", device="cpu", use_ema=False)
        fin_ema = LiquidManiaV4Net.from_checkpoint(out_dir / "final.pt", device="cpu", use_ema=True)
        for name, p in fin_model.named_parameters():
            if name.startswith("encoder."):
                assert torch.equal(p.detach(), ema_sd[name]), f"Frozen encoder param {name} drifted!"
        for name, p in fin_ema.named_parameters():
            if name.startswith("encoder."):
                assert torch.equal(p.detach(), ema_sd[name]), f"Frozen encoder EMA param {name} drifted!"
        dec_delta = sum(
            float((p.detach() - ema_sd[name]).abs().sum().item())
            for name, p in fin_model.named_parameters()
            if name.startswith("decoder.")
        )
        assert dec_delta > 1e-4, "Expected decoder weights to update during warm-start fine-tune!"


def test_phase8_v42_perceptual_frontend_and_warm_start() -> None:
    """TDD Task 1 (SPEC-v4_2 §2.1): A-weighted sub-bass immunity, 10 macro/stem channels, zero-init warm-start."""
    import numpy as np
    import torch
    from liquid_mania.v4.model.cochlear_async import (
        ACOUSTIC_DIM_D0_V42,
        ACOUSTIC_DIM_D1_V42,
        CochlearFrontendConfig,
        apply_a_weighting_48k,
        compute_perceptual_loudness_gain,
        extract_cochlear_events,
        frontend_cfg_hash,
    )
    from liquid_mania.v4.model.liquid_v4_net import (
        LiquidManiaV4Net,
        V4ModelConfig,
        expand_v40_state_dict_to_v42,
    )

    assert ACOUSTIC_DIM_D0_V42 == 220
    assert ACOUSTIC_DIM_D1_V42 == 354

    # 1. Backward-compatible config defaults & collision-free v4.2 cache hash
    cfg_v40 = CochlearFrontendConfig(trigger_variant="A3", demucs_variant="D1")
    cfg_v42 = CochlearFrontendConfig(trigger_variant="A3", demucs_variant="D1", frontend_version="v4.2")
    assert cfg_v40.frontend_version == "v4.0"
    assert cfg_v40.acoustic_dim == 344
    assert cfg_v42.acoustic_dim == 354
    assert frontend_cfg_hash(cfg_v40) != frontend_cfg_hash(cfg_v42)
    assert V4ModelConfig(demucs_variant="D1", frontend_version="v4.2").acoustic_dim == 354

    # 2. A-weighting attenuates 55 Hz sub-bass heavily while preserving 1 kHz (0 dB reference)
    sr = 48000
    t = np.arange(sr * 2, dtype=np.float32) / float(sr)
    sine_1k = (0.3 * np.sin(2.0 * np.pi * 1000.0 * t)).astype(np.float32)
    sine_55 = (0.85 * np.sin(2.0 * np.pi * 55.0 * t)).astype(np.float32)
    aw_1k = apply_a_weighting_48k(sine_1k)
    aw_55 = apply_a_weighting_48k(sine_55)
    rms_ratio_1k = float(np.sqrt(np.mean(aw_1k[sr // 4 :] ** 2)) / np.sqrt(np.mean(sine_1k[sr // 4 :] ** 2)))
    rms_ratio_55 = float(np.sqrt(np.mean(aw_55[sr // 4 :] ** 2)) / np.sqrt(np.mean(sine_55[sr // 4 :] ** 2)))
    assert 0.90 <= rms_ratio_1k <= 1.10
    assert rms_ratio_55 < 0.08  # > 22 dB attenuation at 55 Hz

    # Sub-bass bomb immunity: adding -1 dBFS 55 Hz sub-bass must NOT crush Mid/High norm gain
    g_clean = compute_perceptual_loudness_gain(sine_1k)
    g_sub = compute_perceptual_loudness_gain(np.clip(sine_1k + sine_55, -1.0, 1.0))
    gain_drift_db = abs(20.0 * np.log10(max(g_sub, 1e-9) / max(g_clean, 1e-9)))
    assert gain_drift_db < 1.0

    # 3. 4s D1 synthetic signal: [0..2s] sub-bass + drums climax, [2..4s] drumless/bassless vocal interlude
    t4 = np.arange(sr * 4, dtype=np.float32) / float(sr)
    n4 = t4.size
    mid = n4 // 2
    drums = np.zeros(n4, dtype=np.float32)
    bass = np.zeros(n4, dtype=np.float32)
    vocals = np.zeros(n4, dtype=np.float32)
    other = np.zeros(n4, dtype=np.float32)
    # First 2s: loud drums (realistic 60ms kick/snare bursts every 125ms) + loud 55Hz sub-bass
    for k in range(16):
        i0 = int(k * 0.125 * sr)
        i1 = min(mid, i0 + int(0.060 * sr))
        env = np.exp(-np.arange(i1 - i0, dtype=np.float32) / (0.025 * sr))
        drums[i0:i1] = 0.75 * env * np.sin(2.0 * np.pi * 900.0 * np.arange(i1 - i0) / sr)
    bass[:mid] = 0.65 * np.sin(2.0 * np.pi * 55.0 * t4[:mid])
    vocals[:mid] = 0.08 * np.sin(2.0 * np.pi * 1200.0 * t4[:mid])
    # Second 2s: drumless/bassless loud vocal/synth interlude
    drums[mid:] = 0.005 * np.sin(2.0 * np.pi * 800.0 * t4[mid:])
    bass[mid:] = 0.002 * np.sin(2.0 * np.pi * 55.0 * t4[mid:])
    vocals[mid:] = 0.35 * np.sin(2.0 * np.pi * 1200.0 * t4[mid:])
    other[mid:] = 0.35 * np.sin(2.0 * np.pi * 2400.0 * t4[mid:])
    mix = np.clip(drums + bass + vocals + other, -1.0, 1.0)
    wav5 = np.stack([mix, drums, bass, vocals, other], axis=0).astype(np.float32)

    out_v42 = extract_cochlear_events(wav5, cfg_v42)
    assert out_v42.acoustic_u.shape[1] == 354
    assert np.all(np.isfinite(out_v42.acoustic_u))

    # Inspect macro/stem channels: [345]=mix_sub_share, [352]=drums_energy_share, [353]=percussive_gate
    m_first = (out_v42.times_ms >= 300.0) & (out_v42.times_ms <= 1700.0)
    m_second = (out_v42.times_ms >= 2300.0) & (out_v42.times_ms <= 3700.0)
    assert float(np.median(out_v42.acoustic_u[m_first, 345])) > 0.60   # sub-bass dominant in first half
    assert float(np.median(out_v42.acoustic_u[m_second, 345])) < 0.05  # no sub-bass in interlude
    assert float(np.median(out_v42.acoustic_u[m_first, 352])) > 0.04   # active drums energy share
    assert float(np.median(out_v42.acoustic_u[m_second, 352])) < 0.01  # drumless interlude
    assert float(np.median(out_v42.acoustic_u[m_first, 353])) > 0.80   # percussive_gate ON
    assert float(np.median(out_v42.acoustic_u[m_second, 353])) < 0.15  # percussive_gate OFF

    # 4. Zero-init warm-start equivalence: v4.0 -> v4.2 with zeroed extra 10 cols produces identical encode()
    torch.manual_seed(7)
    mcfg_40 = V4ModelConfig(
        d_model=64, d_ff=128, d_z=16, enc_layers=1, dec_layers=1, n_heads=2, d_ptr=32,
        trigger_variant="A3", demucs_variant="D1", frontend_version="v4.0",
    )
    mcfg_42 = V4ModelConfig(
        d_model=64, d_ff=128, d_z=16, enc_layers=1, dec_layers=1, n_heads=2, d_ptr=32,
        trigger_variant="A3", demucs_variant="D1", frontend_version="v4.2",
    )
    net_40 = LiquidManiaV4Net(mcfg_40).eval()
    net_42 = LiquidManiaV4Net(mcfg_42).eval()
    expanded_sd = expand_v40_state_dict_to_v42(net_40.state_dict(), mcfg_42)
    net_42.load_state_dict(expanded_sd, strict=True)

    u_40 = torch.randn(1, 20, 344, dtype=torch.float32)
    u_42 = torch.cat([u_40, torch.zeros(1, 20, 10, dtype=torch.float32)], dim=-1)
    t_ms = torch.arange(20, dtype=torch.float64).unsqueeze(0) * 10.0
    b_t = t_ms / 500.0
    lens = torch.tensor([20], dtype=torch.long)
    with torch.no_grad():
        e40 = net_40.encode(u_40, t_ms, b_t, lens)
        e42 = net_42.encode(u_42, t_ms, b_t, lens)
    assert torch.allclose(e40, e42, atol=1e-5)


def test_phase8_v42_high_bpm_sampling_and_sft_warm_start(tmp_path: Path) -> None:
    """TDD Task 4 (SPEC-v4_2 §2.1 & §3.2): high_bpm_chordjack_mult sampling + v4.0->v4.2 SFT warm-start diff-LR."""
    import yaml
    from liquid_mania.v4.model.liquid_v4_net import LiquidManiaV4Net, V4ModelConfig
    from liquid_mania.v4.training import trainer_sft as trainer_mod
    from liquid_mania.v4.training.dataset import V4ChartMeta, compute_v4_sampling_weights

    # 1. high_bpm_chordjack_mult=1.0 is bit-identical; 1.5 boosts >=195 BPM chordjack cleanly within cap
    rows = [
        V4ChartMeta(
            chart_id=f"c{i}",
            audio_sha256=f"{i:064x}",
            cluster_id=f"cl{i}",
            split="train",
            source_tier="dan_single",
            note_count=500,
            grouped_rows_1ms=300,
            duration_sec=120.0,
            audio_filename="a.wav",
            has_nontrivial_hitsounds=False,
            chart_mode_v4="PURE_RC",
            is_vibro_spam=False,
            sunny_sr=8.8,
            sunny_sr_rates=(8.8,) * 6,
            dan_tier="zeta",
            tags=("chordjack",) if i < 2 else ("stream",),
            dominant_bpm=210.0 if i == 0 else 170.0,
        )
        for i in range(6)
    ]
    w_base = compute_v4_sampling_weights(rows, high_bpm_chordjack_mult=1.0)
    w_boost = compute_v4_sampling_weights(rows, high_bpm_chordjack_mult=1.5)
    assert np.allclose(w_base, np.full(6, 1.0 / 6.0), atol=1e-9)
    assert w_boost[0] > w_boost[1] * 1.45  # >=195 BPM chordjack boosted by ~1.5x vs 170 BPM chordjack
    assert w_boost[1] == pytest.approx(w_boost[2], rel=1e-6)  # non-high-BPM unchanged
    assert float(w_boost.max()) <= 3.5 / len(rows) + 1e-9

    # 2. Differential LR param groups in make_fused_adamw (encoder.in_proj at full lr, encoder.layers at encoder_lr)
    mcfg_42 = V4ModelConfig(
        sample_rate=48000, trigger_variant="A2", demucs_variant="D0", frontend_version="v4.2",
        d_model=32, enc_layers=1, dec_layers=2, d_ff=64, n_heads=4, d_ptr=16, q_chunk_size=16,
        w_look_sec=3.0, w_stride_sec=2.5, m_max=24000, m_max_a3=42000,
        theta_trig=0.25, theta_pitch=0.35, d_z=8, sustain_pos_weight=4.0, residual_dropout=0.1,
    )
    net_diff = LiquidManiaV4Net(mcfg_42)
    opt_diff = trainer_mod.make_fused_adamw(net_diff, lr=1.0e-4, encoder_lr=3.0e-5, weight_decay=0.05, device_type="cpu")
    in_proj_id = id(net_diff.encoder.in_proj.weight)
    enc_layer_id = id(next(net_diff.encoder.layers.parameters()))
    in_proj_lr = next(pg["lr"] for pg in opt_diff.param_groups if any(id(p) == in_proj_id for p in pg["params"]))
    enc_layer_lr = next(pg["lr"] for pg in opt_diff.param_groups if any(id(p) == enc_layer_id for p in pg["params"]))
    assert in_proj_lr == pytest.approx(1.0e-4)
    assert enc_layer_lr == pytest.approx(3.0e-5)

    # 3. End-to-end 2-step SFT warm-start from v4.0 ckpt into v4.2 model with differential LR
    fix = _build_synthetic_canonical_corpus(tmp_path / "sft_v42", n_train=4, n_val=2, duration_sec=4.0)
    mcfg_40_dict = {
        "sample_rate": 48000, "trigger_variant": "A2", "demucs_variant": "D0", "frontend_version": "v4.0",
        "d_model": 32, "enc_layers": 1, "dec_layers": 2, "d_ff": 64, "n_heads": 4, "d_ptr": 16,
        "q_chunk_size": 16, "w_look_sec": 3.0, "w_stride_sec": 2.5, "m_max": 24000, "m_max_a3": 42000,
        "theta_trig": 0.25, "theta_pitch": 0.35, "d_z": 8, "sustain_pos_weight": 4.0, "residual_dropout": 0.1,
    }
    torch.manual_seed(123)
    init_40 = LiquidManiaV4Net(V4ModelConfig(**mcfg_40_dict))
    init_ckpt = tmp_path / "v40_init.pt"
    init_40.save_checkpoint(init_ckpt, ema_state={"decay": 0.99, "warmup_steps": 1, "num_updates": 10, "shadow": init_40.state_dict()})

    cfg_v42_dict = {
        "model": {**mcfg_40_dict, "frontend_version": "v4.2"},
        "training": {
            "seed": 88, "freeze_encoder": False, "total_steps": 2, "warmup_steps": 1,
            "log_every": 1, "val_every": 2, "early_stopping_patience": 0,
            "lr": 1.0e-3, "encoder_lr": 3.0e-4, "min_lr": 1.0e-4, "weight_decay": 0.01,
            "betas": [0.9, 0.95], "grad_clip": 1.0, "eff_batch_size": 2, "bucket_batch_size": 2,
            "bucket_window_size": 4, "max_n_budget": 18000, "max_l_budget": 96000,
            "w_time": 1.0, "w_note": 1.0, "w_hs": 0.3, "ema_decay": 0.9, "ema_warmup_steps": 1,
            "amp_dtype": "fp32", "grad_checkpoint_encoder": False, "torch_compile": False,
            "num_workers": 0, "val_max_charts": 2,
        },
        "data": {
            "max_sunny_sr": 10.5, "high_bpm_chordjack_mult": 1.5,
            "p_varispeed": 0.0, "p_mirror": 0.0, "p_grid_jitter": 0.0, "p_octave_relabel": 0.0,
        },
    }
    cfg_p = tmp_path / "v42_sft.yaml"
    cfg_p.write_text(yaml.safe_dump(cfg_v42_dict), encoding="utf-8")
    out_dir = tmp_path / "v42_sft_out"
    res = trainer_mod.run_sft_trainer(
        trainer_mod.build_arg_parser().parse_args(
            [
                "--config", str(cfg_p),
                "--audio-mode", "local_ref",
                "--canonical-dir", str(fix["canonical_dir"]),
                "--salience-cache-dir", str(fix["salience_cache_dir"]),
                "--cache-dir", str(tmp_path / "v42_sft_cache"),
                "--init-ckpt", str(init_ckpt),
                "--out-dir", str(out_dir),
                "--device", "cpu",
            ]
        )
    )
    assert res["step"] == 2
    fin_42 = LiquidManiaV4Net.from_checkpoint(out_dir / "final.pt", device="cpu", use_ema=True)
    assert fin_42.config.frontend_version == "v4.2"
    assert fin_42.config.acoustic_dim == 220


def test_active_music_skip_break_guard_stops_runaway_and_preserves_silence(monkeypatch) -> None:
    """TDD regression: active-music <SKIP_BREAK> guard stops runaway skip loops while allowing genuine silence skips."""
    from liquid_mania.v4.model.liquid_v4_net import LiquidManiaV4Net, V4GenerationRequest
    from liquid_mania.v4.timing.interface import BeatGrid, RedLine

    torch.manual_seed(77)
    model = LiquidManiaV4Net(_make_small_v4_config(trigger_variant="A3", demucs_variant="D0")).eval()
    # Force pointer queries to align strongly with ptr_k_skip so greedy decoding always wants <SKIP_BREAK>
    with torch.no_grad():
        model.decoder.ptr_k_skip.fill_(12.0)
        model.decoder.ptr_k_eos.fill_(-20.0)
        model.decoder.ptr_k.weight.zero_()
        if model.decoder.ptr_k.bias is not None:
            model.decoder.ptr_k.bias.zero_()
    monkeypatch.setattr(
        model.decoder,
        "project_pointer_query",
        lambda h: torch.ones((h.shape[0], model.decoder.d_ptr), device=h.device, dtype=h.dtype),
    )

    sr = 48000
    bg = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=180.0, meter=4)])

    # Case A: Full 15s loud active music -> guard MUST stop runaway skip cascade (<=1 active skip allowed!)
    t = np.arange(int(15.0 * sr), dtype=np.float32) / float(sr)
    loud_wav = (0.35 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    req_guarded = V4GenerationRequest(
        waveform=loud_wav,
        beat_grid=bg,
        diff_token="dan:gamma",
        rc_ln_mode="pure_rice",
        cfg_scale=1.0,
        temperature=0.0,
        seed=2026,
        max_active_skip_steps=1,
    )
    ch_guarded = model.generate(req_guarded, max_steps=40)
    assert ch_guarded.note_start_ms.size > 0, "Active-music guard must force note emission instead of skipping all 15s!"
    assert float(ch_guarded.note_start_ms.min()) < 6500.0
    assert int(ch_guarded.metadata["active_skip_guard_triggers"]) >= 1

    # Case B: Opt-out (max_active_skip_steps=None) skips straight through loud music (proving bug reproduction!)
    req_unguarded = V4GenerationRequest(
        waveform=loud_wav,
        beat_grid=bg,
        diff_token="dan:gamma",
        rc_ln_mode="pure_rice",
        cfg_scale=1.0,
        temperature=0.0,
        seed=2026,
        max_active_skip_steps=None,
    )
    ch_unguarded = model.generate(req_unguarded, max_steps=40)
    assert ch_unguarded.note_start_ms.size == 0
    assert int(ch_unguarded.metadata["skip_steps"]) >= 5

    # Case C: 10s genuine silence + 5s active music -> silence skips freely, active music emits notes
    sil_then_loud = np.zeros(int(15.0 * sr), dtype=np.float32)
    sil_then_loud[int(10.0 * sr) :] = loud_wav[: int(5.0 * sr)]
    req_sil = V4GenerationRequest(
        waveform=sil_then_loud,
        beat_grid=bg,
        diff_token="dan:gamma",
        rc_ln_mode="pure_rice",
        cfg_scale=1.0,
        temperature=0.0,
        seed=2026,
        max_active_skip_steps=1,
    )
    ch_sil = model.generate(req_sil, max_steps=40)
    assert ch_sil.note_start_ms.size > 0
    assert float(ch_sil.note_start_ms.min()) >= 8500.0


# ===========================================================================
# Test Group 10: v4.3 Pillar C — Macro-Structure, Hierarchical Prefix, Section Channel & SSM
# ===========================================================================


class TestGroup10V43ModelArchitecture:
    def test_v43_cochlear_stage1_cache_reuse_and_dims(self) -> None:
        from liquid_mania.v4.model.cochlear_async import (
            ACOUSTIC_DIM_D0_V43,
            ACOUSTIC_DIM_D1_V43,
            CochlearFrontendConfig,
            extract_cochlear_events,
        )
        from liquid_mania.v4.model.liquid_v4_net import V4ModelConfig

        cfg42 = CochlearFrontendConfig(trigger_variant="A3", demucs_variant="D0", frontend_version="v4.2")
        cfg43 = CochlearFrontendConfig(trigger_variant="A3", demucs_variant="D0", frontend_version="v4.3")
        assert cfg42.cfg_hash() == cfg43.cfg_hash(), "v4.3 MUST reuse v4.2 Stage-1 cochlear caches!"

        wav = _synth_broadband_clicks([500.0, 1000.0, 1500.0, 2000.0], duration_sec=3.0)
        ev42 = extract_cochlear_events(wav, cfg42)
        ev43 = extract_cochlear_events(wav, cfg43)
        np.testing.assert_array_equal(ev42.times_ms, ev43.times_ms)
        np.testing.assert_allclose(ev42.acoustic_u, ev43.acoustic_u, atol=0.0, rtol=0.0)

        m_d0 = V4ModelConfig(trigger_variant="A3", demucs_variant="D0", frontend_version="v4.3")
        m_d1 = V4ModelConfig(trigger_variant="A3", demucs_variant="D1", frontend_version="v4.3")
        assert m_d0.acoustic_dim == ACOUSTIC_DIM_D0_V43 == 232
        assert m_d1.acoustic_dim == ACOUSTIC_DIM_D1_V43 == 366
        assert m_d0.has_section_channel is True
        assert m_d1.has_section_channel is True

    def test_v43_hierarchical_prefix_vocab_dropout_and_cfg(self) -> None:
        from liquid_mania.v4.model.prefix_cond import PrefixVocab

        v43 = PrefixVocab.for_version("v4.3")
        v42 = PrefixVocab.for_version("v4.2")
        assert v43.is_hierarchical is True
        assert v42.is_hierarchical is False
        assert v43.vocab_size == 78
        assert v42.vocab_size == 77

        # Valid forms: Auto, standalone Tech, Major-only, Full combo
        assert v43.build_hierarchical_prefix_tokens("sunny:6.50", "pure_rice")[-1] == "style:unk"
        assert v43.build_hierarchical_prefix_tokens("sunny:6.50", "pure_rice", style_tech=True)[3:] == [
            "style:tech"
        ]
        assert v43.build_hierarchical_prefix_tokens(
            "sunny:6.50", "pure_rice", style_major="jacks"
        )[3:] == ["major:jacks"]
        assert v43.build_hierarchical_prefix_tokens(
            "sunny:6.50", "pure_rice", style_major="jacks", style_subtype="minijacks", style_tech=True
        )[3:] == ["major:jacks", "sub:minijacks", "style:tech"]

        # Invalid subtype mismatch rejected
        with pytest.raises(ValueError):
            v43.build_hierarchical_prefix_tokens(
                "sunny:6.50", "pure_rice", style_major="stream", style_subtype="minijacks"
            )
        with pytest.raises(ValueError):
            v43.build_hierarchical_prefix_tokens(
                "sunny:6.50", "pure_rice", style_major=None, style_subtype="jumpstream"
            )

        # 2,000 random hierarchical dropout trials: NEVER emit orphan sub: without major:
        rng = np.random.default_rng(12345)
        combos = [
            ("stream", "minitrills", True),
            ("jacks", "minijacks", True),
            ("chordstream", "handstream", True),
            ("jacks", "chordjacks", False),
            ("chordstream", "jumptrill", True),
        ]
        tech_only_counts: dict[str, int] = {"stream": 0, "jacks": 0}
        for i in range(2000):
            maj, sub, tech = combos[i % len(combos)]
            toks = v43.apply_hierarchical_training_dropout(
                "sunny:6.00",
                "pure_rice",
                style_major=maj,
                style_subtype=sub,
                style_tech=tech,
                rng=rng,
            )
            style_part = toks[3:]
            has_sub = any(t.startswith("sub:") for t in style_part)
            has_maj = any(t.startswith("major:") for t in style_part)
            assert (not has_sub) or has_maj, f"Orphan sub token emitted: {toks}"
            assert all(t in v43.tokens for t in toks)
            if style_part == ["style:tech"] and maj in tech_only_counts:
                tech_only_counts[maj] += 1

        # Asymmetric p_tech_only: jacks+tech (0.25) >> stream/minitrills+tech (0.08)
        assert tech_only_counts["jacks"] > tech_only_counts["stream"] * 1.8

        # CFG disjointness & neutral neg=[style:unk]
        pair = v43.build_hierarchical_cfg_prefix_pair(
            "sunny:6.50",
            "pure_rice",
            style_major="jacks",
            style_subtype="minijacks",
            style_tech=True,
        )
        assert pair.neg_tokens[3:] == ["style:unk"]
        assert not pair.is_identical
        with pytest.raises(ValueError):
            v43.build_hierarchical_cfg_prefix_pair(
                "sunny:6.50", "pure_rice", style_major="jacks", negative_style_major="jacks"
            )
        with pytest.raises(ValueError):
            v43.build_hierarchical_cfg_prefix_pair(
                "sunny:6.50", "pure_rice", style_tech=True, negative_style_tech=True
            )

    def test_v43_audio_ssm_or_fusion_and_section_weighted_recall(self) -> None:
        from liquid_mania.v4.audio_ssm import compute_audio_ssm
        from liquid_mania.v4.structure import StructureFeatures, StructureSegment
        from liquid_mania.v4.timing.interface import BeatGrid, RedLine

        sr = 48000
        bg = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=120.0, meter=4)])  # 2.0 s/bar
        # 12 bars = 24 s: identical sine pattern so spectral similarity is tied across bars
        t = np.arange(int(24.0 * sr), dtype=np.float32) / float(sr)
        wav = (0.25 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)

        res_none = compute_audio_ssm(wav, bg, sample_rate=sr, structure=None)
        fps = 8.333
        n_f = int(round(24.0 * fps))
        # Zero boundary_prob (missed EDM drop!) -> novelty must stay >= res_none.novelty everywhere!
        probs_flat = np.full((n_f, 8), 1.0 / 8.0, dtype=np.float32)
        sf_zero = StructureFeatures(
            duration_sec=24.0,
            frame_rate_hz=fps,
            section_probs=probs_flat,
            boundary_prob=np.zeros(n_f, dtype=np.float32),
            segments=(StructureSegment(0.0, 24.0, "inst"),),
        )
        res_zero = compute_audio_ssm(wav, bg, sample_rate=sr, structure=sf_zero)
        assert np.all(res_zero.novelty >= res_none.novelty - 1e-6)

        # Strong boundary spikes at 6s (bar 3), 12s (bar 6), 18s (bar 9) -> barline-snapped OR-fusion boosts novelty >= 2.2 * 0.9
        bprob = np.zeros(n_f, dtype=np.float32)
        for t_bnd in (6.0, 12.0, 18.0):
            bprob[int(round(t_bnd * fps))] = 0.90
        probs_sec = np.zeros((n_f, 8), dtype=np.float32)
        # Bars 0-2 (0-6s): verse (1); Bars 3-5 (6-12s): chorus (3); Bars 6-8 (12-18s): verse (1); Bars 9-11 (18-24s): chorus (3)
        for idx_f in range(n_f):
            ts = idx_f / fps
            if ts < 6.0 or (12.0 <= ts < 18.0):
                probs_sec[idx_f, 1] = 1.0
            else:
                probs_sec[idx_f, 3] = 1.0
        sf_rich = StructureFeatures(
            duration_sec=24.0,
            frame_rate_hz=fps,
            section_probs=probs_sec,
            boundary_prob=bprob,
            segments=(
                StructureSegment(0.0, 6.0, "verse"),
                StructureSegment(6.0, 12.0, "chorus"),
                StructureSegment(12.0, 18.0, "verse"),
                StructureSegment(18.0, 24.0, "chorus"),
            ),
        )
        res_rich = compute_audio_ssm(wav, bg, sample_rate=sr, structure=sf_rich)
        assert float(np.max(res_rich.novelty[5:8])) >= 1.90
        # Chorus-2 (bar 10, t=20s) MUST unconditionally recall a prior Chorus bar (bars 3..5), not Verse!
        assert 3 <= int(res_rich.matched_prior_bar[10]) <= 5

        # Also verify boundary_prob spike INSIDE a merged segment still boosts barline novelty!
        bprob_mid = np.zeros(n_f, dtype=np.float32)
        bprob_mid[int(round(10.0 * fps))] = 0.92
        sf_mid = StructureFeatures(
            duration_sec=24.0,
            frame_rate_hz=fps,
            section_probs=probs_flat,
            boundary_prob=bprob_mid,
            segments=(StructureSegment(0.0, 12.0, "inst"), StructureSegment(12.0, 24.0, "chorus")),
        )
        res_mid = compute_audio_ssm(wav, bg, sample_rate=sr, structure=sf_mid)
        assert float(np.max(res_mid.novelty[4:7])) >= 1.95

    def test_v43_decoder_section_channel_generate_rollout_and_checkpoint(self, tmp_path: Path) -> None:
        from liquid_mania.v4.model.liquid_decoder import (
            SECTION_STYLE_VOCAB_SIZE,
            encode_section_style_triplet,
            resolve_step_section_ids,
        )
        from liquid_mania.v4.model.liquid_v4_net import (
            LiquidManiaV4Net,
            V4GenerationRequest,
            V4ModelConfig,
        )
        from liquid_mania.v4.structure import StructureFeatures, StructureSegment
        from liquid_mania.v4.timing.interface import BeatGrid, RedLine

        torch.manual_seed(43)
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
        model = LiquidManiaV4Net(cfg)
        assert model.decoder.section_style_emb is not None
        assert model.decoder.section_style_emb.num_embeddings == SECTION_STYLE_VOCAB_SIZE == 14
        # Full d_model=384 budget check: 14 * 384 = 5376 < 6000
        assert SECTION_STYLE_VOCAB_SIZE * 384 < 6000
        # Exact zero for <SEC_AUTO>
        zero_emb = model.decoder.embed_section_style(torch.zeros((2, 5, 3), dtype=torch.long))
        assert float(zero_emb.abs().max().item()) == 0.0

        # Parallel forward parity: omitted step_section_ids == all-zero <SEC_AUTO>, non-zero shifts output & backprops
        batch = _make_synthetic_batch(
            enc_lens=[40, 40],
            note_times_list=[
                [100.0 + 120.0 * i for i in range(9)],
                [120.0 + 120.0 * i for i in range(9)],
            ],
            acoustic_dim=cfg.acoustic_dim,
            seed=11,
        )
        n_steps = int(batch["step_type"].shape[1])
        batch["prefix_ids"] = torch.tensor(
            [
                model.prefix_vocab.encode_tokens(["sunny:6.00", "rc_mode:pure_rice", "pr_pol:pos", "major:jacks", "sub:minijacks", "style:tech"]),
                model.prefix_vocab.encode_tokens(["sunny:6.00", "rc_mode:pure_rice", "pr_pol:pos", "style:unk", "<PAD>", "<PAD>"]),
            ],
            dtype=torch.long,
        )
        batch["prefix_mask"] = batch["prefix_ids"] != 0
        model.eval()
        with torch.no_grad():
            out_omit = model(batch)
            b_auto = dict(batch)
            b_auto["step_section_ids"] = torch.zeros((2, n_steps, 3), dtype=torch.long)
            out_auto = model(b_auto)
            torch.testing.assert_close(out_omit["logits_chord"], out_auto["logits_chord"], atol=0.0, rtol=0.0)

        model.train()
        b_sec = dict(batch)
        trip_rest = encode_section_style_triplet("rest")
        trip_mj = encode_section_style_triplet("style", major="jacks", subtype="minijacks", tech=True)
        sec_arr = np.zeros((2, n_steps, 3), dtype=np.int64)
        sec_arr[0, :5] = trip_rest
        sec_arr[0, 5:] = trip_mj
        b_sec["step_section_ids"] = torch.from_numpy(sec_arr)
        out_sec = model(b_sec)
        loss = out_sec["pointer_nll"].mean() + out_sec["logits_chord"].float().pow(2).mean() * 1e-3
        loss.backward()
        assert model.decoder.section_style_emb.weight.grad is not None
        assert float(model.decoder.section_style_emb.weight.grad.abs().sum().item()) > 0.0
        assert float(model.decoder.section_style_emb.weight.grad[0].abs().max().item()) == 0.0

        # End-to-end generate() with StructureFeatures, section_overrides & CFG 1x Encoder spy
        model.eval()
        sr = 48000
        wav = _synth_broadband_clicks([500.0 * i for i in range(1, 11)], duration_sec=6.0)
        bg = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=120.0, meter=4)])
        n_f = int(round(6.0 * 8.333))
        probs = np.zeros((n_f, 8), dtype=np.float32)
        probs[: n_f // 2, 0] = 1.0
        probs[n_f // 2 :, 3] = 1.0
        sf = StructureFeatures(
            duration_sec=6.0,
            frame_rate_hz=8.333,
            section_probs=probs,
            boundary_prob=np.zeros(n_f, dtype=np.float32),
            segments=(StructureSegment(0.0, 3.0, "intro"), StructureSegment(3.0, 6.0, "chorus")),
        )
        overrides = (
            {"start_sec": 0.0, "end_sec": 3.0, "mode": "rest"},
            {"start_sec": 3.0, "end_sec": 6.0, "mode": "style", "major": "jacks", "subtype": "minijacks", "tech": True},
        )
        resolved = resolve_step_section_ids(np.array([1000.0, 4500.0]), overrides)
        assert tuple(resolved[0].tolist()) == trip_rest
        assert tuple(resolved[1].tolist()) == trip_mj

        enc_calls = 0
        orig_encode = model.encode

        def _spy_encode(*args, **kwargs):
            nonlocal enc_calls
            enc_calls += 1
            return orig_encode(*args, **kwargs)

        model.encode = _spy_encode  # type: ignore[method-assign]
        req = V4GenerationRequest(
            waveform=wav,
            beat_grid=bg,
            diff_token="sunny:6.50",
            rc_ln_mode="pure_rice",
            style_major="jacks",
            style_subtype="minijacks",
            style_tech=True,
            structure=sf,
            section_overrides=overrides,
            cfg_scale=1.5,
            temperature=0.8,
            seed=99,
        )
        ch = model.generate(req, max_steps=30)
        assert enc_calls == 1, "Encoder MUST remain strictly 1x under v4.3 CFG!"
        assert ch.metadata["cfg_two_pass"] is True
        assert ch.metadata["frontend_version"] == "v4.3"
        assert ch.metadata["has_structure"] is True
        assert ch.metadata["n_section_overrides"] == 2

        # Rollout from encoded records step_section_ids accurately
        model.encode = orig_encode  # type: ignore[method-assign]
        from liquid_mania.v4.audio_ssm import compute_audio_ssm
        from liquid_mania.v4.model.cochlear_async import extract_cochlear_events
        from liquid_mania.v4.structure import evaluate_structure_at_events

        coch = extract_cochlear_events(wav, cfg.to_frontend_config())
        u_full = np.concatenate([coch.acoustic_u, evaluate_structure_at_events(sf, coch.times_ms, beat_grid=bg)], axis=1)
        beats_np = bg.ms_to_beat(coch.times_ms).astype(np.float64)
        with torch.no_grad():
            enc_out = model.encode(
                torch.from_numpy(u_full).unsqueeze(0),
                torch.from_numpy(coch.times_ms).unsqueeze(0),
                torch.from_numpy(beats_np).unsqueeze(0),
                torch.tensor([coch.times_ms.size], dtype=torch.long),
            )
        ssm = compute_audio_ssm(wav, bg, sample_rate=sr, structure=sf)
        trajs = model.rollout_from_encoded(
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
            max_steps=20,
            use_cuda_graphs=False,
        )
        assert len(trajs) == 2
        assert trajs[0].step_section_ids is not None
        assert trajs[0].step_section_ids.shape == (trajs[0].step_type.size, 3)

        # Checkpoint weights_only=True roundtrip
        ckpt_path = tmp_path / "v4_3_unit.pt"
        model.save_checkpoint(ckpt_path)
        reloaded = LiquidManiaV4Net.from_checkpoint(ckpt_path, device="cpu", use_ema=False)
        assert reloaded.config.frontend_version == "v4.3"
        assert reloaded.prefix_vocab.vocab_size == 78
        assert reloaded.decoder.section_style_emb is not None

    def test_v43_rest_section_override_disables_active_skip_guard(self, monkeypatch) -> None:
        from liquid_mania.v4.model.liquid_v4_net import (
            LiquidManiaV4Net,
            V4GenerationRequest,
            V4ModelConfig,
        )
        from liquid_mania.v4.timing.interface import BeatGrid, RedLine

        torch.manual_seed(88)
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
        model = LiquidManiaV4Net(cfg).eval()
        with torch.no_grad():
            model.decoder.ptr_k_skip.fill_(12.0)
            model.decoder.ptr_k_eos.fill_(-20.0)
            model.decoder.ptr_k.weight.zero_()
            if model.decoder.ptr_k.bias is not None:
                model.decoder.ptr_k.bias.zero_()
        monkeypatch.setattr(
            model.decoder,
            "project_pointer_query",
            lambda h: torch.ones((h.shape[0], model.decoder.d_ptr), device=h.device, dtype=h.dtype),
        )
        sr = 48000
        bg = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=180.0, meter=4)])
        t = np.arange(int(15.0 * sr), dtype=np.float32) / float(sr)
        loud_wav = (0.35 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)

        req = V4GenerationRequest(
            waveform=loud_wav,
            beat_grid=bg,
            diff_token="sunny:7.00",
            rc_ln_mode="pure_rice",
            section_overrides=({"start_sec": 0.0, "end_sec": 8.0, "mode": "rest"},),
            cfg_scale=1.0,
            temperature=0.0,
            seed=2026,
            max_active_skip_steps=1,
        )
        ch = model.generate(req, max_steps=40)
        assert ch.note_start_ms.size > 0
        # Explicit REST [0..8s] MUST NOT be forced to emit notes by active-skip guard!
        assert float(ch.note_start_ms.min()) >= 7500.0

        # Regression checks on _is_rest_or_silence_window:
        from liquid_mania.v4.model.liquid_v4_net import (
            _compile_section_override_table,
            _is_rest_or_silence_window,
        )
        from liquid_mania.v4.structure import StructureFeatures, StructureSegment

        tbl = _compile_section_override_table(
            (
                {"start_sec": 0.0, "end_sec": 8.0, "mode": "rest"},
                {"start_sec": 4.0, "end_sec": 6.0, "mode": "auto"},
            )
        )
        # 1) Near REST end (7.95..10.45s = 98% chorus) MUST NOT return True (no overshoot!)
        assert _is_rest_or_silence_window(7950.0, 10450.0, tbl, None) is False
        # 2) Inside explicit 'auto' clearing override [4.0..6.0s] MUST NOT return True
        assert _is_rest_or_silence_window(4100.0, 5900.0, tbl, None) is False
        # 3) Truncated StructureFeatures ending in silence MUST NOT latch past duration_sec!
        n_sil = 20
        p_sil = np.zeros((n_sil, 8), dtype=np.float32)
        p_sil[:, 7] = 1.0
        sf_short = StructureFeatures(
            duration_sec=2.4,
            frame_rate_hz=8.333,
            section_probs=p_sil,
            boundary_prob=np.zeros(n_sil, dtype=np.float32),
            segments=(StructureSegment(0.0, 2.4, "silence"),),
        )
        assert _is_rest_or_silence_window(10000.0, 12500.0, [], sf_short) is False

    def test_v43_bf16_cuda_graph_eager_and_replay_parity(self) -> None:
        from liquid_mania.v4.audio_ssm import compute_audio_ssm
        from liquid_mania.v4.model.cochlear_async import extract_cochlear_events
        from liquid_mania.v4.model.liquid_decoder import build_decoder_step_targets
        from liquid_mania.v4.model.liquid_v4_net import LiquidManiaV4Net, V4ModelConfig
        from liquid_mania.v4.structure import evaluate_structure_at_events
        from liquid_mania.v4.timing.interface import BeatGrid, RedLine

        torch.manual_seed(430)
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
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = LiquidManiaV4Net(cfg).to(dev).eval()
        wav = _synth_broadband_clicks([400.0 * i for i in range(1, 16)], duration_sec=7.0)
        bg = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=150.0, meter=4)])
        coch = extract_cochlear_events(wav, cfg.to_frontend_config())
        u_full = np.concatenate([coch.acoustic_u, evaluate_structure_at_events(None, coch.times_ms, bg)], axis=1)
        beats_np = bg.ms_to_beat(coch.times_ms).astype(np.float64)
        ssm = compute_audio_ssm(wav, bg, sample_rate=48000, structure=None)
        overrides = (
            {"start_sec": 0.0, "end_sec": 3.0, "mode": "rest"},
            {"start_sec": 3.0, "end_sec": 7.0, "mode": "style", "major": "jacks", "subtype": "minijacks", "tech": True},
        )
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if dev.type == "cuda"
            else torch.no_grad()
        )
        with torch.no_grad(), amp_ctx:
            enc_out = model.encode(
                torch.from_numpy(u_full).unsqueeze(0).to(dev),
                torch.from_numpy(coch.times_ms).unsqueeze(0).to(dev),
                torch.from_numpy(beats_np).unsqueeze(0).to(dev),
                torch.tensor([coch.times_ms.size], dtype=torch.long, device=dev),
            )
            tr_eager = model.rollout_from_encoded(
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
                temperature=0.85,
                seeds=[101, 102],
                max_steps=40,
                use_cuda_graphs=False,
            )
            if dev.type == "cuda":
                tr_graph = model.rollout_from_encoded(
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
                    temperature=0.85,
                    seeds=[101, 102],
                    max_steps=40,
                    use_cuda_graphs=True,
                )
                for te, tg in zip(tr_eager, tr_graph):
                    np.testing.assert_array_equal(te.step_type, tg.step_type)
                    np.testing.assert_array_equal(te.chord_class, tg.chord_class)
                    np.testing.assert_allclose(te.old_logp_chord, tg.old_logp_chord, atol=2e-3, rtol=2e-3)
                    np.testing.assert_array_equal(te.step_section_ids, tg.step_section_ids)

        # PrefixVocab v4.3 strict guards
        with pytest.raises(ValueError):
            model.prefix_vocab.build_prefix_tokens("sunny:6.00", "pure_rice", style_tags=("stream",))
        with pytest.raises(ValueError):
            model.prefix_vocab.build_cfg_prefix_pair(
                "sunny:6.00", "pure_rice", style_tags=("jacks", "minijacks", "chordjacks")
            )
        with pytest.raises(ValueError):
            model.prefix_vocab.build_cfg_prefix_pair(
                "sunny:6.00", "pure_rice", style_tags=("major:stream",), negative_style_tags=("major:jacks", "sub:chordjacks")
            )










