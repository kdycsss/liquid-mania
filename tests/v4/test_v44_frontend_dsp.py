"""Unit tests for Liquid-Mania v4.4 Pillar A/B Frontend DSP & Separator wiring."""

from __future__ import annotations

import ast
from pathlib import Path
import sys
import types

import numpy as np
import pytest

from liquid_mania.v4.model.cochlear_async import (
    ACOUSTIC_DIM_D0,
    ACOUSTIC_DIM_D0_V42,
    ACOUSTIC_DIM_D0_V44,
    ACOUSTIC_DIM_D0_V44_STAGE1,
    ACOUSTIC_DIM_D1,
    ACOUSTIC_DIM_D1_V42,
    ACOUSTIC_DIM_D1_V44,
    ACOUSTIC_DIM_D1_V44_STAGE1,
    CANONICAL_SAMPLE_RATE,
    V44_CHANNEL_SLICES,
    V44_D0_CHANNEL_SLICES,
    V44_D1_CHANNEL_SLICES,
    CochlearFrontendConfig,
    _bin_max_pool_2khz,
    extract_cochlear_events,
    frontend_cfg_hash,
    get_v44_channel_map,
)

SR = CANONICAL_SAMPLE_RATE


def _make_click(t_onset_ms: float, duration_sec: float = 2.0, width_ms: float = 2.0, amp: float = 0.8) -> np.ndarray:
    """Create a deterministic broadband 2 ms windowed click starting at ``t_onset_ms``."""
    n = int(round(duration_sec * SR))
    wav = np.zeros(n, dtype=np.float32)
    w_len = max(4, int(round(width_ms * 1e-3 * SR)))
    i0 = max(0, int(round(t_onset_ms * 1e-3 * SR)))
    i1 = min(n, i0 + w_len)
    k = i1 - i0
    if k > 0:
        rng = np.random.default_rng(12345)
        noise = rng.standard_normal(k).astype(np.float64)
        noise /= max(float(np.max(np.abs(noise))), 1e-8)
        win = np.hanning(k)
        wav[i0:i1] = (amp * noise * win).astype(np.float32)
    return wav


def _make_tone_burst(
    t_start_ms: float,
    freq_hz: float,
    *,
    duration_sec: float,
    burst_ms: float = 60.0,
    attack_ms: float = 4.0,
    decay_ms: float = 25.0,
    amp: float = 0.5,
) -> np.ndarray:
    """Create a smooth cosine-attacked exponential-decay tone burst starting at ``t_start_ms``."""
    n = int(round(duration_sec * SR))
    wav = np.zeros(n, dtype=np.float32)
    i0 = int(round(t_start_ms * 1e-3 * SR))
    length = min(n - i0, int(round(burst_ms * 1e-3 * SR)))
    if length <= 0:
        return wav
    tt = np.arange(length, dtype=np.float64) / float(SR)
    env = np.exp(-tt / max(decay_ms * 1e-3, 1e-4))
    att = min(length, max(1, int(round(attack_ms * 1e-3 * SR))))
    env[:att] *= 0.5 * (1.0 - np.cos(np.pi * np.arange(att, dtype=np.float64) / float(att)))
    rel = min(length - att, max(1, int(round(4.0 * 1e-3 * SR))))
    if rel > 1:
        env[-rel:] *= 0.5 * (1.0 + np.cos(np.pi * np.arange(rel, dtype=np.float64) / float(rel)))
    wav[i0 : i0 + length] = (amp * env * np.sin(2.0 * np.pi * freq_hz * tt)).astype(np.float32)
    return wav


def test_v44_dims_channel_slices_and_cfg_hash_isolation() -> None:
    assert ACOUSTIC_DIM_D0_V44_STAGE1 == 221
    assert ACOUSTIC_DIM_D1_V44_STAGE1 == 429
    assert ACOUSTIC_DIM_D0_V44 == 233
    assert ACOUSTIC_DIM_D1_V44 == 441

    cfg_d0 = CochlearFrontendConfig(trigger_variant="A3", demucs_variant="D0", frontend_version="v4.4")
    cfg_d1 = CochlearFrontendConfig(trigger_variant="A3", demucs_variant="D1", frontend_version="v4.4")
    assert cfg_d0.acoustic_dim == 221
    assert cfg_d1.acoustic_dim == 429

    # Channel slice contract matches SPEC-v4_4 Rev 3 exactly
    m_d1 = get_v44_channel_map("D1")
    m_d0 = get_v44_channel_map("D0")
    assert m_d1 == V44_D1_CHANNEL_SLICES == V44_CHANNEL_SLICES
    assert m_d0 == V44_D0_CHANNEL_SLICES
    assert m_d1["mix_slope"] == slice(128, 192)
    assert m_d1["drums_slope"] == slice(248, 264)
    assert m_d1["bass_slope"] == slice(296, 312)
    assert m_d1["vocals_slope"] == slice(344, 360)
    assert m_d1["other_slope"] == slice(392, 408)
    assert m_d1["macro_v42"] == slice(408, 418)
    assert m_d1["drums_3band"] == slice(418, 424)
    assert m_d1["drums_kick_env"] == slice(418, 419)
    assert m_d1["drums_kick_slope"] == slice(419, 420)
    assert m_d1["drums_snare_env"] == slice(420, 421)
    assert m_d1["drums_snare_slope"] == slice(421, 422)
    assert m_d1["drums_hat_env"] == slice(422, 423)
    assert m_d1["drums_hat_slope"] == slice(423, 424)
    assert m_d1["subframe_peak_offset"] == slice(424, 429)
    assert m_d1["peak_offset_mix"] == slice(424, 425)
    assert m_d1["peak_offset_drums"] == slice(425, 426)
    assert m_d1["peak_offset_other"] == slice(428, 429)
    assert m_d0["macro_mix"] == slice(216, 220)
    assert m_d0["peak_offset_mix"] == slice(220, 221)

    # Distinct v4.4 hash, sensitive to v4.4 DSP params, while v4.2 == v4.3 unchanged
    cfg_40 = CochlearFrontendConfig(trigger_variant="A3", demucs_variant="D1", frontend_version="v4.0")
    cfg_42 = CochlearFrontendConfig(trigger_variant="A3", demucs_variant="D1", frontend_version="v4.2")
    cfg_43 = CochlearFrontendConfig(trigger_variant="A3", demucs_variant="D1", frontend_version="v4.3")
    cfg_44_tuned = CochlearFrontendConfig(
        trigger_variant="A3", demucs_variant="D1", frontend_version="v4.4", drum_kick_hi_hz=170.0
    )
    assert frontend_cfg_hash(cfg_42) == frontend_cfg_hash(cfg_43)
    assert frontend_cfg_hash(cfg_d1) != frontend_cfg_hash(cfg_40)
    assert frontend_cfg_hash(cfg_d1) != frontend_cfg_hash(cfg_42)
    assert frontend_cfg_hash(cfg_d1) != frontend_cfg_hash(cfg_44_tuned)

    # Output shapes + finite check (including all-zero silent audio and tiny waveform)
    rng = np.random.default_rng(1)
    wav_d0 = (0.15 * rng.standard_normal(SR)).astype(np.float32)
    wav_d1 = np.stack([wav_d0, wav_d0 * 0.4, wav_d0 * 0.2, np.zeros_like(wav_d0), wav_d0 * 0.4], axis=0)
    out_d0 = extract_cochlear_events(wav_d0, cfg_d0)
    out_d1 = extract_cochlear_events(wav_d1, cfg_d1)
    assert out_d0.acoustic_u.shape == (out_d0.times_ms.size, 221)
    assert out_d1.acoustic_u.shape == (out_d1.times_ms.size, 429)
    assert out_d0.acoustic_u.dtype == np.float32 and out_d1.acoustic_u.dtype == np.float32
    assert np.all(np.isfinite(out_d0.acoustic_u)) and np.all(np.isfinite(out_d1.acoustic_u))

    # All-zero silence must stay finite and exact 0.0 on slopes & offsets
    silent_d1 = np.zeros((5, SR // 2), dtype=np.float32)
    out_zero = extract_cochlear_events(silent_d1, cfg_d1)
    assert out_zero.acoustic_u.shape[1] == 429
    assert np.all(np.isfinite(out_zero.acoustic_u))
    assert float(np.max(np.abs(out_zero.acoustic_u[:, m_d1["subframe_peak_offset"]]))) == 0.0
    assert float(np.max(out_zero.acoustic_u[:, m_d1["drums_slope"]])) == 0.0


def test_v44_midframe_2ms_click_recall_and_subframe_peak_offset() -> None:
    """Mid-frame 2 ms click at t=5.0 ms (and interior mid-frame) achieves >=95% recall and <=0.8 ms offset error."""
    cfg_v44 = CochlearFrontendConfig(trigger_variant="A3", demucs_variant="D1", frontend_version="v4.4")
    sl = V44_D1_CHANNEL_SLICES

    # Reference on-grid 2 ms click at t = 500.0 ms + mid-frame clicks at t = 5.0 ms, 755.0 ms, 1005.0 ms, 1503.5 ms
    click_ref = _make_click(500.0, duration_sec=2.0, width_ms=2.0, amp=0.8)
    click_5ms = _make_click(5.0, duration_sec=2.0, width_ms=2.0, amp=0.8)
    click_755 = _make_click(755.0, duration_sec=2.0, width_ms=2.0, amp=0.8)
    click_1005 = _make_click(1005.0, duration_sec=2.0, width_ms=2.0, amp=0.8)
    click_1503_5 = _make_click(1503.5, duration_sec=2.0, width_ms=2.0, amp=0.8)

    drums = (click_ref + click_5ms + click_755 + click_1005 + click_1503_5).astype(np.float32)
    zeros = np.zeros_like(drums)
    wav5 = np.stack([drums, drums, zeros, zeros, zeros], axis=0)

    out = extract_cochlear_events(wav5, cfg_v44)
    t = out.times_ms
    u = out.acoustic_u

    mix_s = u[:, sl["mix_slope"]].mean(axis=1)
    drm_s = u[:, sl["drums_slope"]].mean(axis=1)
    snare_s = u[:, sl["drums_snare_slope"]].squeeze(-1)
    po_mix = u[:, sl["peak_offset_mix"]].squeeze(-1)
    po_drm = u[:, sl["peak_offset_drums"]].squeeze(-1)

    def _peak_near(curve: np.ndarray, po: np.ndarray, t_target: float) -> tuple[float, float]:
        mask = np.abs(t - t_target) <= 12.0
        idxs = np.flatnonzero(mask)
        best = idxs[int(np.argmax(curve[idxs]))]
        t_pred = float(t[best] + 5.0 * po[best])
        return float(curve[best]), t_pred

    ref_mix_h, ref_mix_t = _peak_near(mix_s, po_mix, 500.0)
    ref_drm_h, ref_drm_t = _peak_near(drm_s, po_drm, 500.0)
    ref_sn_h, _ = _peak_near(snare_s, po_drm, 500.0)
    assert ref_mix_h > 1.0 and ref_drm_h > 1.0 and ref_sn_h > 1.0
    assert abs(ref_mix_t - 500.0) <= 0.8
    assert abs(ref_drm_t - 500.0) <= 0.8

    # Interior mid-frame clicks (t = 755.0, 1005.0, 1503.5 ms): >= 95% mix/3-band recall and <= 0.8 ms offset error
    for t_click in (755.0, 1005.0, 1503.5):
        h_mix, t_pred_mix = _peak_near(mix_s, po_mix, t_click)
        h_drm, t_pred_drm = _peak_near(drm_s, po_drm, t_click)
        h_sn, _ = _peak_near(snare_s, po_drm, t_click)

        assert h_mix / ref_mix_h >= 0.95, f"mix recall drop at t={t_click}ms: {h_mix/ref_mix_h:.3f}"
        min_drm_rec = 0.98 if abs(t_click % 10.0 - 5.0) > 0.5 else 0.94
        assert h_drm / ref_drm_h >= min_drm_rec, f"drums recall drop at t={t_click}ms: {h_drm/ref_drm_h:.3f}"
        assert h_sn / ref_sn_h >= 0.95, f"drums_snare_slope recall drop at t={t_click}ms: {h_sn/ref_sn_h:.3f}"
        assert abs(t_pred_mix - t_click) <= 0.8, f"mix peak offset err at {t_click}ms: pred={t_pred_mix:.2f}ms"
        assert abs(t_pred_drm - t_click) <= 0.8, f"drums peak offset err at {t_click}ms: pred={t_pred_drm:.2f}ms"

    # File-start mid-frame boundary click at t = 5.0 ms (0.005 s from sample 0):
    # 3-band snare slope achieves >= 95% recall, 64-ERB mix slope >= 92% (30 Hz Gammatone t_peak=16 ms > 5 ms),
    # and sub-frame peak offset stays within <= 0.8 ms!
    h_mix_5, t_pred_mix_5 = _peak_near(mix_s, po_mix, 5.0)
    h_sn_5, t_pred_drm_5 = _peak_near(snare_s, po_drm, 5.0)
    assert h_sn_5 / ref_sn_h >= 0.95, f"drums_snare_slope recall at t=5.0ms: {h_sn_5/ref_sn_h:.3f}"
    assert h_mix_5 / ref_mix_h >= 0.92, f"mix recall at t=5.0ms: {h_mix_5/ref_mix_h:.3f}"
    assert abs(t_pred_mix_5 - 5.0) <= 0.8, f"mix peak offset err at 5.0ms: pred={t_pred_mix_5:.2f}ms"
    assert abs(t_pred_drm_5 - 5.0) <= 0.8, f"drums peak offset err at 5.0ms: pred={t_pred_drm_5:.2f}ms"

    # Quiet non-transient bins must smoothly gate peak offsets to 0.0
    quiet_mask = (t >= 200.0) & (t <= 400.0)
    assert float(np.max(np.abs(po_mix[quiet_mask]))) == 0.0
    assert float(np.max(np.abs(po_drm[quiet_mask]))) == 0.0


def test_v44_silent_stem_noise_ceiling_and_drumless_break() -> None:
    """Silent stems and drumless breaks stay <= 0.35 with zero noise explosion."""
    rng = np.random.default_rng(42)
    dur = 4.0
    n = int(dur * SR)
    mid = n // 2
    t = np.arange(n, dtype=np.float64) / float(SR)

    drums = np.zeros(n, dtype=np.float32)
    for k in range(8):
        drums += _make_tone_burst(100.0 + k * 220.0, 900.0, duration_sec=dur, amp=0.6)
    # Add realistic -52 dBFS Demucs residual noise during drumless second half
    drums[mid:] += (10.0 ** (-52.0 / 20.0) * rng.standard_normal(n - mid)).astype(np.float32)

    bass = (0.35 * np.sin(2.0 * np.pi * 65.0 * t)).astype(np.float32)
    # Pure instrumental: vocals has ONLY -50 dBFS Demucs haze everywhere
    vocals = (10.0 ** (-50.0 / 20.0) * rng.standard_normal(n)).astype(np.float32)
    other = (0.30 * np.sin(2.0 * np.pi * 1100.0 * t)).astype(np.float32)
    mix = np.clip(drums + bass + vocals + other, -1.0, 1.0).astype(np.float32)

    cfg = CochlearFrontendConfig(trigger_variant="A3", demucs_variant="D1", frontend_version="v4.4")
    out = extract_cochlear_events(np.stack([mix, drums, bass, vocals, other], axis=0), cfg)
    u = out.acoustic_u
    sl = V44_D1_CHANNEL_SLICES

    # Pure silent vocal stem ceiling <= 0.35 across fast, harm, slope, and peak offset
    assert float(np.max(np.abs(u[:, sl["vocals_fast"]]))) <= 0.35
    assert float(np.max(np.abs(u[:, sl["vocals_harm"]]))) <= 0.35
    assert float(np.max(u[:, sl["vocals_slope"]])) <= 0.35
    assert float(np.max(np.abs(u[:, sl["peak_offset_vocals"]]))) <= 0.05

    # Drumless break [2.2s, 3.8s] ceiling <= 0.35
    brk = (out.times_ms >= 2200.0) & (out.times_ms <= 3800.0)
    assert float(np.max(np.abs(u[brk, sl["drums_fast"]]))) <= 0.35
    assert float(np.max(u[brk, sl["drums_slope"]])) <= 0.35
    assert float(np.max(u[brk, sl["drums_kick_slope"]])) <= 0.35
    assert float(np.max(u[brk, sl["drums_snare_slope"]])) <= 0.35
    assert float(np.max(u[brk, sl["drums_hat_slope"]])) <= 0.35


def test_v44_drums_3band_1khz_snare_under_10x_60hz_kick_isolation() -> None:
    """1 kHz snare stays razor-sharp and isolated even under a 10x (+20 dB) 60 Hz kick."""
    dur = 3.0
    n = int(dur * SR)
    drums = np.zeros(n, dtype=np.float32)

    # 10x amplitude (1.0) pure 60 Hz kicks every 250 ms (smooth 8 ms cosine attack -> pure <150 Hz energy)
    pure_kick_times = [250.0, 500.0, 750.0, 1000.0, 1250.0, 1750.0, 2000.0, 2250.0]
    coincide_time = 1500.0
    for tk in pure_kick_times + [coincide_time]:
        drums += _make_tone_burst(tk, 60.0, duration_sec=dur, burst_ms=110.0, attack_ms=8.0, decay_ms=40.0, amp=1.0)

    # 1x amplitude (0.10) 1 kHz snare spikes (isolated + simultaneous with 10x kick at 1500 ms!)
    snare_times = [375.0, 875.0, 1875.0, 2375.0]
    for ts in snare_times + [coincide_time]:
        drums += _make_tone_burst(ts, 1000.0, duration_sec=dur, burst_ms=50.0, attack_ms=1.5, decay_ms=20.0, amp=0.10)

    # Hi-hat spikes at 8 kHz
    hat_times = [625.0, 1125.0, 2125.0]
    for th in hat_times:
        drums += _make_tone_burst(th, 8000.0, duration_sec=dur, burst_ms=30.0, attack_ms=1.0, decay_ms=10.0, amp=0.08)

    drums = np.clip(drums, -1.0, 1.0).astype(np.float32)
    zeros = np.zeros_like(drums)
    wav5 = np.stack([drums, drums, zeros, zeros, zeros], axis=0)

    cfg = CochlearFrontendConfig(trigger_variant="A3", demucs_variant="D1", frontend_version="v4.4")
    out = extract_cochlear_events(wav5, cfg)
    t = out.times_ms
    u = out.acoustic_u
    sl = V44_D1_CHANNEL_SLICES

    kick_s = u[:, sl["drums_kick_slope"]].squeeze(-1)
    snare_e = u[:, sl["drums_snare_env"]].squeeze(-1)
    snare_s = u[:, sl["drums_snare_slope"]].squeeze(-1)
    hat_s = u[:, sl["drums_hat_slope"]].squeeze(-1)

    def _max_near(arr: np.ndarray, t_ms: float, tol: float = 15.0) -> float:
        return float(np.max(arr[np.abs(t - t_ms) <= tol]))

    snare_peaks = [_max_near(snare_s, ts) for ts in snare_times]
    snare_z_peaks = [_max_near(snare_e, ts) for ts in snare_times]
    pure_kick_leaks = [_max_near(snare_s, tk) for tk in pure_kick_times]
    coincide_snare_s = _max_near(snare_s, coincide_time)
    coincide_snare_z = _max_near(snare_e, coincide_time)
    kick_peaks = [_max_near(kick_s, tk) for tk in pure_kick_times]
    hat_peaks = [_max_near(hat_s, th) for th in hat_times]

    med_snare = float(np.median(snare_peaks))
    mean_leak = float(np.mean(pure_kick_leaks))
    leak_ratio = mean_leak / max(med_snare, 1e-6)

    assert med_snare >= 1.5, f"Expected strong 1 kHz snare slope, got {med_snare:.3f}"
    assert leak_ratio <= 0.05, f"Kick-to-snare leakage {leak_ratio:.4f} > 5% (mean_leak={mean_leak:.4f}, med_snare={med_snare:.4f})"
    assert min(snare_z_peaks) >= 1.2, f"active_snare_z_min={min(snare_z_peaks):.3f} < +1.2"
    assert coincide_snare_s >= 0.85 * med_snare, (
        f"Snare under 10x 60Hz kick suppressed: {coincide_snare_s:.3f} vs {med_snare:.3f}"
    )
    assert coincide_snare_z >= 1.2, f"Simultaneous snare Z={coincide_snare_z:.3f} < +1.2"
    assert min(kick_peaks) >= 1.0
    assert min(hat_peaks) >= 1.5
    # Hat must not leak into kick band
    assert float(np.mean([_max_near(kick_s, th) for th in hat_times])) <= 0.05 * float(np.median(kick_peaks))


def test_v44_fast_roll_separation_and_abrupt_brake_cleanliness() -> None:
    """240 BPM 1/6 (41.7 ms) snare roll separates cleanly (valley <= 0.55) and abrupt brake decays <15% in <=25 ms."""
    rng = np.random.default_rng(99)
    dur = 3.0
    n = int(dur * SR)
    drums = np.zeros(n, dtype=np.float32)

    # 6-hit 240 BPM 1/6 roll (41.67 ms apart) starting at 500 ms
    roll_times = [500.0 + k * (1000.0 / 24.0) for k in range(6)]
    for tr in roll_times:
        i0 = int(round(tr * 1e-3 * SR))
        L = int(0.022 * SR)
        env = np.exp(-np.arange(L, dtype=np.float64) / (0.007 * SR))
        env[:24] *= np.linspace(0.0, 1.0, 24)
        burst = env * rng.standard_normal(L)
        burst /= max(float(np.max(np.abs(burst))), 1e-8)
        drums[i0 : i0 + L] += (0.55 * burst).astype(np.float32)

    # Loud drum+kick block [1200 ms, 1600 ms] followed by instantaneous brake at 1600.0 ms
    i_b0, i_b1 = int(1.2 * SR), int(1.6 * SR)
    tb = np.arange(i_b1 - i_b0, dtype=np.float64) / float(SR)
    drums[i_b0:i_b1] = (
        0.45 * np.sin(2.0 * np.pi * 70.0 * tb) + 0.45 * np.sin(2.0 * np.pi * 1200.0 * tb)
    ).astype(np.float32)

    zeros = np.zeros_like(drums)
    wav5 = np.stack([drums, drums, zeros, zeros, zeros], axis=0)
    cfg = CochlearFrontendConfig(trigger_variant="A3", demucs_variant="D1", frontend_version="v4.4")
    out = extract_cochlear_events(wav5, cfg)
    t = out.times_ms
    u = out.acoustic_u
    sl = V44_D1_CHANNEL_SLICES
    snare_s = u[:, sl["drums_snare_slope"]].squeeze(-1)
    snare_e = u[:, sl["drums_snare_env"]].squeeze(-1)
    kick_e = u[:, sl["drums_kick_env"]].squeeze(-1)
    kick_s = u[:, sl["drums_kick_slope"]].squeeze(-1)

    # Roll valley separation <= 0.55 * min(p1, p2)
    peak_idx = [int(np.flatnonzero(np.abs(t - tr) <= 10.0)[np.argmax(snare_s[np.abs(t - tr) <= 10.0])]) for tr in roll_times]
    for a, b in zip(peak_idx[:-1], peak_idx[1:]):
        assert b > a + 1, "Adjacent 41.7 ms roll peaks collapsed to same/adjacent frame"
        p1, p2 = float(snare_s[a]), float(snare_s[b])
        valley = float(np.min(snare_s[a + 1 : b]))
        assert valley <= 0.55 * min(p1, p2), f"Roll smeared: p1={p1:.2f}, p2={p2:.2f}, valley={valley:.2f}"

    # Abrupt brake at 1600 ms: energy < 15% of pre-stop peak within <= 25 ms, zero ghost ringing peaks > 0.35
    pre_sn = float(np.max(snare_e[(t >= 1250.0) & (t <= 1590.0)]))
    pre_kk = float(np.max(kick_e[(t >= 1250.0) & (t <= 1590.0)]))
    post_25 = (t >= 1625.0) & (t <= 2800.0)
    assert float(np.max(np.abs(snare_e[post_25]))) < 0.15 * pre_sn
    assert float(np.max(np.abs(kick_e[post_25]))) < 0.15 * pre_kk
    assert float(np.max(snare_s[post_25])) <= 0.35
    assert float(np.max(kick_s[post_25])) <= 0.35


def test_v44_bin_max_pool_parity_and_v42_backward_compat() -> None:
    """Fast A3 bin-max-pool matches general gather bit-for-bit, and v4.0/v4.2/v4.3 remain untouched."""
    rng = np.random.default_rng(7)
    grid = rng.uniform(0.0, 3.0, size=(16, 4000)).astype(np.float32)
    times_a3 = np.concatenate([np.arange(200, dtype=np.float64) * 10.0, [2001.0]])
    fast_out = _bin_max_pool_2khz(grid, times_a3, oob_mode="zero")
    # Force general path by perturbing times_ms[0] slightly so A3 fast-path check is bypassed, then compare interior
    times_gen = times_a3.copy()
    times_gen[0] = 1e-4  # still rint(2*1e-4) == 0 -> exact same centers!
    gen_out = _bin_max_pool_2khz(grid, times_gen, oob_mode="zero")
    np.testing.assert_array_equal(fast_out, gen_out)

    # Backward compatibility of v4.0 / v4.2 / v4.3
    wav_d0 = _make_click(400.0, duration_sec=1.0)
    wav_d1 = np.stack([wav_d0, wav_d0 * 0.5, wav_d0 * 0.2, wav_d0 * 0.1, wav_d0 * 0.2], axis=0)
    out_40 = extract_cochlear_events(wav_d1, trigger_variant="A3", demucs_variant="D1", frontend_version="v4.0")
    out_42 = extract_cochlear_events(wav_d1, trigger_variant="A3", demucs_variant="D1", frontend_version="v4.2")
    out_43 = extract_cochlear_events(wav_d1, trigger_variant="A3", demucs_variant="D1", frontend_version="v4.3")
    assert out_40.acoustic_u.shape[1] == ACOUSTIC_DIM_D1 == 344
    assert out_42.acoustic_u.shape[1] == ACOUSTIC_DIM_D1_V42 == 354
    assert out_43.acoustic_u.shape[1] == ACOUSTIC_DIM_D1_V42 == 354
    np.testing.assert_array_equal(out_42.acoustic_u, out_43.acoustic_u)
    assert extract_cochlear_events(wav_d0, trigger_variant="A3", demucs_variant="D0", frontend_version="v4.0").acoustic_u.shape[1] == ACOUSTIC_DIM_D0 == 216
    assert extract_cochlear_events(wav_d0, trigger_variant="A3", demucs_variant="D0", frontend_version="v4.2").acoustic_u.shape[1] == ACOUSTIC_DIM_D0_V42 == 220


def test_v44_cochlear_ast_isolation() -> None:
    """cochlear_async.py maintains strict AST isolation (zero forbidden ML/separator imports)."""
    src_path = Path(__file__).resolve().parents[2] / "src/liquid_mania/v4/model/cochlear_async.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    forbidden = (
        "demucs",
        "transformers",
        "songformer",
        "torchaudio",
        "audio_separator",
        "liquid_mania.inference",
        "torch",
        "ncps",
        "beat_this",
    )
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                for bad in forbidden:
                    assert not alias.name.lower().startswith(bad), f"Forbidden import {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").lower()
            for bad in forbidden:
                assert not mod.startswith(bad), f"Forbidden import-from {mod}"
            for alias in node.names:
                for bad in forbidden:
                    assert bad not in alias.name.lower(), f"Forbidden symbol {alias.name} from {mod}"


def test_audio_loader_htdemucs_ft_shifts_and_model_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """audio_loader supports htdemucs + htdemucs_ft, shifts/overlap forwarding, and separate model caching."""
    import liquid_mania.v4.dataset.audio_loader as al

    al._HTDEMUCS_CACHE.clear()
    loaded_models: list[str] = []
    apply_calls: list[dict[str, object]] = []
    offload_log: list[tuple[str, str]] = []

    class _MockDemucsModel:
        sources = ["drums", "bass", "other", "vocals"]

        def __init__(self, name: str) -> None:
            self.name = name

        def to(self, dev: str) -> _MockDemucsModel:
            offload_log.append((self.name, str(dev)))
            return self

        def eval(self) -> _MockDemucsModel:
            return self

    fake_pretrained = types.ModuleType("demucs.pretrained")
    fake_pretrained.get_model = lambda name: (loaded_models.append(name) or _MockDemucsModel(name))

    fake_apply = types.ModuleType("demucs.apply")

    def _fake_apply_model(model, wav, *, shifts=1, split=True, overlap=0.25, progress=False, device="cpu"):
        import torch

        apply_calls.append({"model": model.name, "shifts": shifts, "overlap": overlap, "split": split})
        b, c, t = wav.shape
        out = torch.zeros((b, 4, c, t), dtype=torch.float32)
        scale = 2.0 if model.name == "htdemucs_ft" else 1.0
        out[:, 0] = 0.1 * scale
        out[:, 1] = 0.2 * scale
        out[:, 2] = 0.3 * scale
        out[:, 3] = 0.4 * scale
        return out

    fake_apply.apply_model = _fake_apply_model
    fake_demucs = types.ModuleType("demucs")
    fake_demucs.pretrained = fake_pretrained
    fake_demucs.apply = fake_apply

    monkeypatch.setitem(sys.modules, "demucs", fake_demucs)
    monkeypatch.setitem(sys.modules, "demucs.pretrained", fake_pretrained)
    monkeypatch.setitem(sys.modules, "demucs.apply", fake_apply)

    th_dir = tmp_path / "torch_home"
    stereo = np.zeros((2, 4410), dtype=np.float32)

    # 1. Default preserves htdemucs + shifts=0
    st_default = al.separate_stereo_44k1_to_4stems_48k(stereo, target_len_48k=4800, device="cpu", torch_home=th_dir)
    assert st_default.shape == (4, 4800)
    assert loaded_models == ["htdemucs"]
    assert apply_calls[-1] == {"model": "htdemucs", "shifts": 0, "overlap": 0.25, "split": True}

    # 2. htdemucs_ft defaults to shifts=1 and caches separately from htdemucs
    st_ft = al.separate_stereo_44k1_to_4stems_48k(
        stereo, target_len_48k=4800, device="cpu", torch_home=th_dir, model_name="htdemucs_ft"
    )
    assert st_ft.shape == (4, 4800)
    assert loaded_models == ["htdemucs", "htdemucs_ft"]
    assert apply_calls[-1] == {"model": "htdemucs_ft", "shifts": 1, "overlap": 0.25, "split": True}
    assert float(np.mean(st_ft[0, 800:4000])) == pytest.approx(0.2, abs=0.01)

    # 3. Second htdemucs_ft call with explicit shifts=2 & overlap=0.5 reuses cached model
    al.separate_stereo_44k1_to_4stems_48k(
        stereo, target_len_48k=4800, device="cpu", torch_home=th_dir, model_name="htdemucs_ft", shifts=2, overlap=0.5
    )
    assert loaded_models == ["htdemucs", "htdemucs_ft"]
    assert apply_calls[-1] == {"model": "htdemucs_ft", "shifts": 2, "overlap": 0.5, "split": True}

    # 4. Selective and full cache offload
    offload_log.clear()
    al.offload_htdemucs_cache(th_dir, model_name="htdemucs_ft")
    assert offload_log == [("htdemucs_ft", "cpu")]
    offload_log.clear()
    al.offload_htdemucs_cache(th_dir)
    assert sorted(offload_log) == [("htdemucs", "cpu"), ("htdemucs_ft", "cpu")]

    # 5. separate_file_5ch_48k forwards model_name, shifts, overlap cleanly
    monkeypatch.setattr(al, "decode_file_mono_48k", lambda path, **kw: np.zeros(4800, dtype=np.float32))
    monkeypatch.setattr(al, "decode_file_stereo_44k1", lambda path, **kw: stereo)
    out_5ch = al.separate_file_5ch_48k(
        tmp_path / "dummy.wav",
        device="cpu",
        torch_home=th_dir,
        model_name="htdemucs_ft",
        shifts=3,
        overlap=0.4,
    )
    assert out_5ch.shape == (5, 4800)
    assert apply_calls[-1] == {"model": "htdemucs_ft", "shifts": 3, "overlap": 0.4, "split": True}

    # 6. Invalid parameters rejected
    with pytest.raises(ValueError, match="shifts"):
        al.separate_stereo_44k1_to_4stems_48k(stereo, device="cpu", torch_home=th_dir, shifts=-1)
    with pytest.raises(ValueError, match="overlap"):
        al.separate_stereo_44k1_to_4stems_48k(stereo, device="cpu", torch_home=th_dir, overlap=1.0)
    al._HTDEMUCS_CACHE.clear()


def test_v44_round2_stft_43hz_silent_band_suppression_under_12db_subbass_boost() -> None:
    """DSP-1: 43.07 Hz (23.22 ms) Demucs STFT hop discontinuities stay <= 0.35 even under +12 dB norm_gain."""
    dur = 3.0
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / float(SR)

    # Heavy 55 Hz sub-bass + quiet 1 kHz snare triggers +12 dB perceptual norm_gain boost
    bass = (0.75 * np.sin(2.0 * np.pi * 55.0 * t)).astype(np.float32)
    drums = np.zeros(n, dtype=np.float32)
    for k in range(6):
        drums += _make_tone_burst(200.0 + k * 400.0, 1000.0, duration_sec=dur, amp=0.12)

    # Periodic 23.22 ms (1024/44100 s -> 1114.56 samples @ 48 kHz) high-freq STFT boundary ticks at -54 dBFS
    hop_48k = 1024.0 * (48000.0 / 44100.0)
    stft_buzz = np.zeros(n, dtype=np.float32)
    pos = 0.0
    while int(pos) + 12 < n:
        i0 = int(round(pos))
        tt = np.arange(12, dtype=np.float64) / float(SR)
        stft_buzz[i0 : i0 + 12] += (10.0 ** (-50.0 / 20.0) * np.sin(2.0 * np.pi * 12500.0 * tt)).astype(np.float32)
        pos += hop_48k

    # Silent 'other' stem with -54 dBFS 43.07 Hz STFT artifact; active 'vocals' in midrange + empty >9 kHz buzz
    other = stft_buzz.copy()
    vocals = stft_buzz.copy()
    for k in range(5):
        vocals += _make_tone_burst(300.0 + k * 500.0, 500.0, duration_sec=dur, burst_ms=250.0, attack_ms=5.0, decay_ms=150.0, amp=0.15)
    mix = np.clip(drums + bass + vocals + other, -1.0, 1.0).astype(np.float32)

    cfg = CochlearFrontendConfig(trigger_variant="A3", demucs_variant="D1", frontend_version="v4.4")
    out = extract_cochlear_events(np.stack([mix, drums, bass, vocals, other], axis=0), cfg)
    u = out.acoustic_u
    sl = V44_D1_CHANNEL_SLICES

    # Silent 'other' stem MUST stay <= 0.35 everywhere even under +12 dB perceptual boost
    assert float(np.max(np.abs(u[:, sl["other_fast"]]))) <= 0.35
    assert float(np.max(np.abs(u[:, sl["other_harm"]]))) <= 0.35
    assert float(np.max(u[:, sl["other_slope"]])) <= 0.35

    # Active midrange 'vocals' stem MUST suppress 43.07 Hz STFT buzz in empty >9 kHz ERB groups (g=13..15)
    assert float(np.max(u[:, sl["vocals_slope"]][:, 13:16])) <= 0.35
    assert float(np.max(u[:, sl["vocals_slope"]][:, 3:7])) >= 1.0


def test_v44_round2_centered_fast_lag_and_brake_prering_guard() -> None:
    """DSP-2: Centered fast-only peak_offset achieves <=0.6 ms median lag and zero pre-ring 10 ms before brake resume."""
    rng = np.random.default_rng(314)
    dur = 3.0
    n = int(dur * SR)
    drums = np.zeros(n, dtype=np.float32)

    # Loud active block [0..1000 ms], exact complete silence brake [1000..1500 ms], huge 55 Hz + broadband resume at 1500.0 ms
    t_pre = np.arange(int(1.0 * SR), dtype=np.float64) / float(SR)
    drums[: int(1.0 * SR)] = (0.5 * np.sin(2.0 * np.pi * 65.0 * t_pre) + 0.4 * np.sin(2.0 * np.pi * 1200.0 * t_pre)).astype(np.float32)

    t_resume_ms = 1500.0
    i_res = int(round(t_resume_ms * 1e-3 * SR))
    L_res = int(0.4 * SR)
    tt_r = np.arange(L_res, dtype=np.float64) / float(SR)
    env_r = np.exp(-tt_r / 0.12)
    env_r[:48] *= np.linspace(0.0, 1.0, 48)
    drums[i_res : i_res + L_res] += (
        0.7 * env_r * np.sin(2.0 * np.pi * 55.0 * tt_r) + 0.4 * env_r * rng.standard_normal(L_res)
    ).astype(np.float32)

    # Add sharp snare+crash accents at known sub-frame offsets after resume
    accent_times = [2003.5, 2255.0, 2507.5, 2751.5]
    for ta in accent_times:
        drums += _make_tone_burst(ta, 1100.0, duration_sec=dur, burst_ms=60.0, attack_ms=0.5, decay_ms=25.0, amp=0.5)
        drums += _make_tone_burst(ta, 6000.0, duration_sec=dur, burst_ms=120.0, attack_ms=1.0, decay_ms=60.0, amp=0.3)

    drums = np.clip(drums, -1.0, 1.0).astype(np.float32)
    zeros = np.zeros_like(drums)
    cfg = CochlearFrontendConfig(trigger_variant="A3", demucs_variant="D1", frontend_version="v4.4")
    out = extract_cochlear_events(np.stack([drums, drums, zeros, zeros, zeros], axis=0), cfg)
    t = out.times_ms
    u = out.acoustic_u
    sl = V44_D1_CHANNEL_SLICES

    mix_s = u[:, sl["mix_slope"]].mean(axis=1)
    drm_s = u[:, sl["drums_slope"]].mean(axis=1)
    sn_s = u[:, sl["drums_snare_slope"]].squeeze(-1)
    po_mix = u[:, sl["peak_offset_mix"]].squeeze(-1)
    po_drm = u[:, sl["peak_offset_drums"]].squeeze(-1)

    # Inside brake [1025 ms, 1490 ms] (up to 10 ms before massive 55 Hz resume!): ZERO pre-ringing > 0.35!
    brake_interior = (t >= 1025.0) & (t <= 1490.0)
    assert float(np.max(mix_s[brake_interior])) <= 0.35, f"mix pre-ring before resume: {float(np.max(mix_s[brake_interior])):.3f}"
    assert float(np.max(drm_s[brake_interior])) <= 0.35, f"drums pre-ring before resume: {float(np.max(drm_s[brake_interior])):.3f}"

    # Resume attack at 1500.0 ms fires strongly with <= 1.2 ms lag
    res_idxs = np.flatnonzero(np.abs(t - t_resume_ms) <= 10.0)
    b_res = res_idxs[int(np.argmax(mix_s[res_idxs]))]
    assert float(mix_s[b_res]) > 1.5
    assert abs(float(t[b_res] + 5.0 * po_mix[b_res]) - t_resume_ms) <= 1.2

    # Centered fast-only peak_offset on crash+snare accents achieves median |lag| <= 0.6 ms
    lags_drm = []
    for ta in accent_times:
        idxs = np.flatnonzero(np.abs(t - ta) <= 10.0)
        bd = idxs[int(np.argmax(sn_s[idxs]))]
        lags_drm.append(abs(float(t[bd] + 5.0 * po_drm[bd]) - ta))
    assert float(np.median(lags_drm)) <= 0.6, f"Centered fast lag median {np.median(lags_drm):.3f}ms > 0.6ms ({lags_drm})"


def test_v44_round2_hardstyle_kick_bleed_cancel_and_masked_fills() -> None:
    """DSP-3: Distorted Hardstyle pitch-drop kicks cancel <=5% snare bleed while -6/-9 dB fills stay sharp."""
    rng = np.random.default_rng(2026)
    dur = 3.0
    n = int(dur * SR)
    drums = np.zeros(n, dtype=np.float32)

    pure_kicks = [250.0, 550.0, 850.0, 1150.0, 1450.0, 1750.0, 2050.0, 2350.0]
    for tk in pure_kicks:
        i0 = int(round(tk * 1e-3 * SR))
        L = int(0.14 * SR)
        tt = np.arange(L, dtype=np.float64) / float(SR)
        env = np.exp(-tt / 0.045)
        env[:96] *= 0.5 * (1.0 - np.cos(np.pi * np.arange(96) / 96.0))
        freq = 55.0 + 110.0 * np.exp(-tt / 0.015)
        # Hard-clipped Hardstyle kick with rich 2nd/3rd harmonics through 185-500 Hz
        raw_k = np.tanh(2.5 * env * np.sin(2.0 * np.pi * np.cumsum(freq) / float(SR)))
        drums[i0 : i0 + L] += (0.85 * raw_k).astype(np.float32)

    # -6 dB and -9 dB masked snare fills between kicks (bandpassed snare body + crack)
    fill_times_6db = [400.0, 1000.0, 1600.0]
    fill_times_9db = [700.0, 1300.0, 1900.0]
    for tf, db in [(t0, -6.0) for t0 in fill_times_6db] + [(t0, -9.0) for t0 in fill_times_9db]:
        amp = 0.85 * (10.0 ** (db / 20.0))
        i0 = int(round(tf * 1e-3 * SR))
        L = int(0.06 * SR)
        tt = np.arange(L, dtype=np.float64) / float(SR)
        env = np.exp(-tt / 0.022)
        env[:48] *= np.linspace(0.0, 1.0, 48)
        sn = 0.45 * np.sin(2.0 * np.pi * 650.0 * tt) + 0.55 * np.sin(2.0 * np.pi * 1450.0 * tt) + 0.35 * rng.standard_normal(L)
        sn /= max(float(np.max(np.abs(sn))), 1e-8)
        drums[i0 : i0 + L] += (amp * env * sn).astype(np.float32)

    drums = np.clip(drums, -1.0, 1.0).astype(np.float32)
    zeros = np.zeros_like(drums)
    cfg = CochlearFrontendConfig(trigger_variant="A3", demucs_variant="D1", frontend_version="v4.4")
    out = extract_cochlear_events(np.stack([drums, drums, zeros, zeros, zeros], axis=0), cfg)
    t = out.times_ms
    u = out.acoustic_u
    sl = V44_D1_CHANNEL_SLICES
    sn_s = u[:, sl["drums_snare_slope"]].squeeze(-1)
    sn_e = u[:, sl["drums_snare_env"]].squeeze(-1)
    kk_s = u[:, sl["drums_kick_slope"]].squeeze(-1)

    def _mx(arr: np.ndarray, t0: float) -> float:
        return float(np.max(arr[np.abs(t - t0) <= 15.0]))

    k_leaks = [_mx(sn_s, tk) for tk in pure_kicks]
    f6_peaks = [_mx(sn_s, tf) for tf in fill_times_6db]
    f9_peaks = [_mx(sn_s, tf) for tf in fill_times_9db]
    f6_z = [_mx(sn_e, tf) for tf in fill_times_6db]

    leak_ratio = float(np.mean(k_leaks)) / max(float(np.median(f6_peaks)), 1e-6)
    assert leak_ratio <= 0.05, f"Hardstyle kick->snare leakage {leak_ratio:.4f} > 5%"
    assert min(f6_z) >= 1.2, f"-6 dB fill snare Z {min(f6_z):.3f} < +1.2"
    assert min(f9_peaks) >= 1.0, f"-9 dB fill snare slope too weak: {min(f9_peaks):.3f}"
    assert min(_mx(kk_s, tk) for tk in pure_kicks) >= 1.0


def test_v44_round2_harmonic_stem_glottal_beating_suppression() -> None:
    """DSP-4: Zero-phase 1.5 ms pre-smooth suppresses sustained glottal beating on vocals while keeping sharp onsets."""
    dur = 3.0
    n = int(dur * SR)
    vocals = np.zeros(n, dtype=np.float32)

    # 3 sustained 450 ms vowel notes with strong 200 Hz glottal pulse beating (5 ms pitch period)
    note_times = [300.0, 1200.0, 2100.0]
    for tn in note_times:
        i0 = int(round(tn * 1e-3 * SR))
        L = int(0.45 * SR)
        tt = np.arange(L, dtype=np.float64) / float(SR)
        env = np.ones(L, dtype=np.float64)
        att = int(0.005 * SR)
        env[:att] = 0.5 * (1.0 - np.cos(np.pi * np.arange(att) / float(att)))
        env[-240:] = 0.5 * (1.0 + np.cos(np.pi * np.arange(240) / 240.0))
        # Glottal-modulated multi-harmonic formant (strong 200 Hz AM beating!)
        glottal_mod = 0.65 + 0.35 * np.sin(2.0 * np.pi * 200.0 * tt)
        carrier = np.sin(2.0 * np.pi * 600.0 * tt) + 0.8 * np.sin(2.0 * np.pi * 1400.0 * tt)
        vocals[i0 : i0 + L] += (0.25 * env * glottal_mod * carrier).astype(np.float32)

    zeros = np.zeros_like(vocals)
    cfg = CochlearFrontendConfig(trigger_variant="A3", demucs_variant="D1", frontend_version="v4.4")
    out = extract_cochlear_events(np.stack([vocals, zeros, zeros, vocals, zeros], axis=0), cfg)
    t = out.times_ms
    u = out.acoustic_u
    sl = V44_D1_CHANNEL_SLICES
    voc_s = np.sort(u[:, sl["vocals_slope"]], axis=1)[:, -3:].mean(axis=1)

    for tn in note_times:
        onset_pk = float(np.max(voc_s[np.abs(t - tn) <= 15.0]))
        sustain_med = float(np.median(voc_s[(t >= tn + 80.0) & (t <= tn + 380.0)]))
        assert onset_pk >= 1.5, f"Vocal onset suppressed at {tn}ms: {onset_pk:.3f}"
        assert sustain_med <= 0.35, f"Sustained vocal glottal ripple plateau too high: {sustain_med:.3f}"
        assert onset_pk / max(sustain_med, 1e-4) >= 5.0


def test_v44_round3_superflux_tail_steal_and_31ms_roll_separation() -> None:
    """DSP-R3.1: 8 ms SuperFlux baseline kills +12 ms snare-wire tail peak steals while clearing 31.25 ms 1/8 rolls."""
    rng = np.random.default_rng(707)
    dur = 3.0
    n = int(dur * SR)
    drums = np.zeros(n, dtype=np.float32)

    # 3 snares with strong +12 ms snare-wire tail flutter (must NOT steal the onset peak!)
    snare_starts = [400.0, 900.0, 1400.0]
    for ts in snare_starts:
        drums += _make_tone_burst(ts, 1200.0, duration_sec=dur, burst_ms=45.0, attack_ms=0.8, decay_ms=18.0, amp=0.55)
        # +12 ms tail flutter inside decaying snare wire
        drums += _make_tone_burst(ts + 12.0, 1500.0, duration_sec=dur, burst_ms=25.0, attack_ms=1.5, decay_ms=10.0, amp=0.35)

    # 240 BPM 1/8 double-snare roll (31.25 ms apart) starting at 2000 ms
    roll_t = [2000.0, 2031.25, 2062.5, 2093.75]
    for tr in roll_t:
        i0 = int(round(tr * 1e-3 * SR))
        L = int(0.018 * SR)
        env = np.exp(-np.arange(L, dtype=np.float64) / (0.005 * SR))
        env[:24] *= np.linspace(0.0, 1.0, 24)
        burst = env * rng.standard_normal(L)
        burst /= max(float(np.max(np.abs(burst))), 1e-8)
        drums[i0 : i0 + L] += (0.55 * burst).astype(np.float32)

    drums = np.clip(drums, -1.0, 1.0).astype(np.float32)
    zeros = np.zeros_like(drums)
    cfg = CochlearFrontendConfig(trigger_variant="A3", demucs_variant="D1", frontend_version="v4.4")
    out = extract_cochlear_events(np.stack([drums, drums, zeros, zeros, zeros], axis=0), cfg)
    t, u = out.times_ms, out.acoustic_u
    sl = V44_D1_CHANNEL_SLICES
    sn_s = u[:, sl["drums_snare_slope"]].squeeze(-1)
    po_d = u[:, sl["peak_offset_drums"]].squeeze(-1)

    for ts in snare_starts:
        idxs = np.flatnonzero((t >= ts - 5.0) & (t <= ts + 25.0))
        b = idxs[int(np.argmax(sn_s[idxs]))]
        t_pred = float(t[b] + 5.0 * po_d[b])
        assert abs(t_pred - ts) <= 1.5, f"Snare tail stole peak at {ts}ms: pred={t_pred:.2f}ms"

    # 31.25 ms 1/8 roll: all 4 hits have distinct peaks with valley <= 0.55 * min(p1, p2)
    p_idx = [int(np.flatnonzero(np.abs(t - tr) <= 10.0)[np.argmax(sn_s[np.abs(t - tr) <= 10.0])]) for tr in roll_t]
    for a, b in zip(p_idx[:-1], p_idx[1:]):
        assert b > a + 1
        valley = float(np.min(sn_s[a + 1 : b]))
        assert valley <= 0.55 * min(float(sn_s[a]), float(sn_s[b])), f"31.25ms roll smeared: {valley:.2f}"


def test_v44_round3_simultaneous_acoustic_kick_snare_immunity_and_quiet_other() -> None:
    """DSP-R3.2/R3.3/R3.4: Acoustic kick+snare with 220 Hz shell stays intact and -20 dB active 'other' is preserved."""
    dur = 3.0
    n = int(dur * SR)
    t_s = np.arange(n, dtype=np.float64) / float(SR)
    drums = np.zeros(n, dtype=np.float32)

    # Simultaneous acoustic kick (65 Hz) + acoustic snare (220 Hz shell in 185-340 Hz bridge + 1.1 kHz crack)
    sim_times = [500.0, 1100.0, 1700.0, 2300.0]
    for ts in sim_times:
        drums += _make_tone_burst(ts, 65.0, duration_sec=dur, burst_ms=100.0, attack_ms=3.0, decay_ms=40.0, amp=0.65)
        drums += _make_tone_burst(ts, 220.0, duration_sec=dur, burst_ms=60.0, attack_ms=1.0, decay_ms=20.0, amp=0.30)
        drums += _make_tone_burst(ts, 1100.0, duration_sec=dur, burst_ms=50.0, attack_ms=0.8, decay_ms=18.0, amp=0.35)
        # Off-time bright cymbal tick +4 ms later (cymbal guard must prevent hijacking peak_offset_drums)
        drums += _make_tone_burst(ts + 4.0, 7500.0, duration_sec=dur, burst_ms=30.0, attack_ms=0.5, decay_ms=10.0, amp=0.20)

    # Loud sub-bass + quiet active 'other' synth plucks (-20 dB below mix!)
    bass = (0.65 * np.sin(2.0 * np.pi * 55.0 * t_s)).astype(np.float32)
    other = np.zeros(n, dtype=np.float32)
    mel_times = [400.0, 800.0, 1200.0, 1600.0, 2000.0, 2400.0]
    for tm in mel_times:
        other += _make_tone_burst(tm, 880.0, duration_sec=dur, burst_ms=140.0, attack_ms=2.0, decay_ms=60.0, amp=0.08)

    vocals = np.zeros(n, dtype=np.float32)
    mix = np.clip(drums + bass + other, -1.0, 1.0).astype(np.float32)

    cfg = CochlearFrontendConfig(trigger_variant="A3", demucs_variant="D1", frontend_version="v4.4")
    out = extract_cochlear_events(np.stack([mix, drums, bass, vocals, other], axis=0), cfg)
    t, u = out.times_ms, out.acoustic_u
    sl = V44_D1_CHANNEL_SLICES
    sn_e = u[:, sl["drums_snare_env"]].squeeze(-1)
    sn_s = u[:, sl["drums_snare_slope"]].squeeze(-1)
    po_d = u[:, sl["peak_offset_drums"]].squeeze(-1)
    oth_s = np.sort(u[:, sl["other_slope"]], axis=1)[:, -3:].mean(axis=1)
    po_o = u[:, sl["peak_offset_other"]].squeeze(-1)

    for ts in sim_times:
        idxs = np.flatnonzero(np.abs(t - ts) <= 12.0)
        b = idxs[int(np.argmax(sn_s[idxs]))]
        assert float(sn_e[b]) >= 1.2, f"Simultaneous acoustic snare Z suppressed at {ts}ms: {sn_e[b]:.3f}"
        assert float(sn_s[b]) >= 1.5, f"Simultaneous acoustic snare slope suppressed at {ts}ms: {sn_s[b]:.3f}"
        t_pred = float(t[b] + 5.0 * po_d[b])
        assert abs(t_pred - ts) <= 1.2, f"Cymbal wash hijacked drum timing at {ts}ms: pred={t_pred:.2f}ms"

    mel_lags = []
    for tm in mel_times:
        idxs = np.flatnonzero(np.abs(t - tm) <= 15.0)
        bo = idxs[int(np.argmax(oth_s[idxs]))]
        assert float(oth_s[bo]) >= 1.0, f"Quiet -20 dB active 'other' over-gated at {tm}ms: {oth_s[bo]:.3f}"
        mel_lags.append(abs(float(t[bo] + 5.0 * po_o[bo]) - tm))
    assert float(np.median(mel_lags)) <= 1.5, f"Quiet 'other' lag too large: {mel_lags}"


def test_v44_chunked_power_inplace_superflux_and_topk_exact_parity() -> None:
    """Vectorized chunked power, in-place SuperFlux, and contiguous top-k match naive reference formulas."""
    from liquid_mania.v4.model.cochlear_async import (
        _centered_power_rms_db_2khz,
        _local_energy_100hz,
        _raw_power_100hz,
        _raw_power_100hz_from_p2k,
        _stem_activity_gate_2khz,
        _superflux_multiscale_slope_1d,
        _topk_mean_2khz,
        _wav_power_2khz,
    )

    rng = np.random.default_rng(777)
    # Test multiple edge lengths: <24, exact 480, non-multiple-of-480 & non-multiple-of-24
    for n_s in (13, 480, 500, 9600 + 17):
        wav = (0.3 * rng.standard_normal(n_s)).astype(np.float32)
        g = 1.73
        t_2k = max(1, (n_s + 23) // 24)
        n_100 = 1 + n_s // 480

        p_2k = _wav_power_2khz(wav, t_2k, scale_sq=g * g)
        e_from_p2k = _raw_power_100hz_from_p2k(wav, p_2k, n_100, scale_sq=g * g)
        e_direct = _raw_power_100hz(wav * np.float32(g), n_100)
        assert float(np.max(np.abs(e_from_p2k - e_direct))) <= 1e-6, f"n_s={n_s}"

        rms_db, e_sm = _local_energy_100hz(wav * np.float32(g), n_100, win_frames=10)
        assert np.all(np.isfinite(rms_db)) and np.all(np.isfinite(e_sm))

        # Reusable scratch buffers in _centered_power_rms_db_2khz & _stem_activity_gate_2khz
        cs_buf = np.empty(t_2k + 81, dtype=np.float64)
        mean_buf = np.empty(t_2k, dtype=np.float64)
        for win_ms in (10.0, 20.0, 40.0):
            r_ref = _centered_power_rms_db_2khz(p_2k, win_ms=win_ms)
            r_buf = _centered_power_rms_db_2khz(p_2k, win_ms=win_ms, cs_buf=cs_buf, mean_buf=mean_buf)
            assert np.array_equal(r_ref, r_buf)
            g_ref = (1.0 / (1.0 + np.exp(-np.clip((r_ref.astype(np.float64) - (-33.0)) / 1.5, -20.0, 20.0)))).astype(np.float32)
            g_out = np.empty_like(r_ref)
            _stem_activity_gate_2khz(r_ref, -36.0, out=g_out)
            assert float(np.max(np.abs(g_ref - g_out))) <= 1e-6

    # Top-k exact parity across k=1, 2, 4, B with and without weights
    for n_b, kk in ((16, 1), (16, 2), (16, 4), (16, 16), (64, 4)):
        grid = rng.uniform(0.0, 5.0, size=(n_b, 10000)).astype(np.float32)
        w = rng.uniform(0.2, 1.0, size=(n_b,)).astype(np.float32)
        for weights in (None, w):
            got = _topk_mean_2khz(grid, kk, weights=weights)
            src = grid * weights[:, None] if weights is not None else grid
            ref = np.sort(src, axis=0)[-kk:].mean(axis=0).astype(np.float32)
            assert float(np.max(np.abs(got - ref))) <= 2e-6, f"n_b={n_b}, kk={kk}"

    # Top-k must never mutate caller grid_bm in-place (including t_2k == 1 and F-contiguous views)
    g_1col = np.array([[1.0], [2.0], [3.0], [4.0]], dtype=np.float32)
    g_1col_orig = g_1col.copy()
    w4 = np.full(4, 0.5, dtype=np.float32)
    out_1col = _topk_mean_2khz(g_1col, 3, weights=w4)
    assert np.array_equal(g_1col, g_1col_orig), "_topk_mean_2khz mutated t_2k==1 input in-place"
    assert float(np.max(np.abs(out_1col - np.array([1.5], dtype=np.float32)))) <= 1e-6

    g_f = np.asfortranarray(rng.uniform(0.0, 5.0, size=(4, 16)).astype(np.float32))
    g_f_orig = g_f.copy()
    out_f = _topk_mean_2khz(g_f, 3, weights=w4)
    assert np.array_equal(g_f, g_f_orig), "_topk_mean_2khz mutated F-contiguous input in-place"
    ref_f = np.sort(g_f_orig * w4[:, None], axis=0)[-3:].mean(axis=0).astype(np.float32)
    assert float(np.max(np.abs(out_f - ref_f))) <= 2e-6

    # SuperFlux with reusable scratch vs fresh allocation across sf_weight > 0 and sf_weight == 0 (neg + pos ahead_f)
    z = rng.standard_normal(5000).astype(np.float32)
    scratch = tuple(np.empty_like(z) for _ in range(4))
    for af, bf, ab, bb, bw, sfw in (
        (-3, 7, -3, 13, 0.85, 0.70),
        (-3, 7, -3, 13, 0.85, 0.0),
        (1, 3, 2, 8, 0.70, 0.0),
    ):
        out_a, fast_a = np.empty_like(z), np.empty_like(z)
        out_b, fast_b = np.empty_like(z), np.empty_like(z)
        _superflux_multiscale_slope_1d(z, af, bf, ab, bb, bw, sfw, out_a, out_fast=fast_a)
        _superflux_multiscale_slope_1d(z, af, bf, ab, bb, bw, sfw, out_b, out_fast=fast_b, scratch=scratch)
        assert np.array_equal(out_a, out_b) and np.array_equal(fast_a, fast_b)

    # True multi-thread vs single-thread invariance (n_chunks=5 >= 4 and t_2k=16001 >= 16000)
    # Also exercises multi-chunk loops in _raw_power_100hz (>512 rows) and _wav_power_2khz (>8192 rows)
    wav5 = (0.2 * rng.standard_normal((5, 4 * 96000 + 17))).astype(np.float32)
    cfg_d1 = CochlearFrontendConfig(trigger_variant="A3", demucs_variant="D1", frontend_version="v4.4", theta_trig=0.25)
    cfg_d0 = CochlearFrontendConfig(trigger_variant="A2", demucs_variant="D0", frontend_version="v4.4", theta_trig=0.25)
    assert frontend_cfg_hash(cfg_d1) == "4b63bc9be9a53d2b"
    assert frontend_cfg_hash(cfg_d0) == "a80e1b94eec112ff"
    o1 = extract_cochlear_events(wav5, cfg_d1, max_workers=1)
    o4 = extract_cochlear_events(wav5, cfg_d1, max_workers=4)
    assert np.array_equal(o1.times_ms, o4.times_ms)
    assert float(np.max(np.abs(o1.acoustic_u - o4.acoustic_u))) <= 1e-6



