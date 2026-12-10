"""Shared Wave-2 Audio Self-Similarity Matrix (Audio-SSM) & chunked dual-res 100 Hz spectral contract.

Owned by Wave 2 and imported read-only by Wave 3 (liquid-v4-model) with zero v4.eval,
v4.model, torch, ncps, or beat_this dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from typing import Any

import numpy as np
from scipy.fft import rfft as scipy_rfft
from scipy.signal import butter, sosfilt

from liquid_mania.v4.timing.flux import (
    compute_4band_log_features_from_power,
    compute_global_rms,
)
from liquid_mania.v4.timing.interface import BeatGrid

_TARGET_RMS_DBFS: float = -14.0
_MAX_NORM_GAIN_DB: float = 24.0
_TARGET_RMS_LIN: float = 10.0 ** (_TARGET_RMS_DBFS / 20.0)
_MAX_NORM_GAIN_LIN: float = 10.0 ** (_MAX_NORM_GAIN_DB / 20.0)
_WIN_FLUX: int = 2048
_WIN_SPEC: int = 4096
_NFFT_SPEC: int = 8192
_CHUNK_FRAMES: int = 250   # 2.5 s blocks at 100 Hz -> < 40 MB peak RAM (well under 80 MB SLA)
_INV_SQRT2: float = 1.0 / math.sqrt(2.0)
_V44_W_MEL_SQRT: float = math.sqrt(0.40)
_V44_W_CHROMA_SQRT: float = math.sqrt(0.25)
_V44_W_DRUMS_SQRT: float = math.sqrt(0.35)
_BEAT_SUBBINS: int = 16
_BAR_DRUMS_BINS: int = 16
_TRANSIENT_HP_HZ_DRUMS: float = 500.0
_TRANSIENT_HP_HZ_MIX: float = 800.0
_TRANSIENT_CHUNK_SAMPLES: int = 240_000  # 5.0 s at 48 kHz -> < 4 MB work buffer


@dataclass(frozen=True)
class SharedSpectralFeatures:
    """Single chunked (10 s blocks, < 80 MB RAM, center=True) 100 Hz dual-resolution STFT bundle.

    Shared by compute_audio_ssm() AND compute_audio_salience() so 48 kHz waveforms are
    analyzed at most once per song.
    """

    duration_ms: float
    times_ms: np.ndarray         # (T,) float64 at 100 Hz (t_n = n * 10.0 ms at 48 kHz)
    mel_64: np.ndarray           # (T, 64) float32 log1p(power_8192_mel / 1e-5)
    chroma_24: np.ndarray        # (T, 24) float32 L2-normalized semitone chroma
    band_flux_4: np.ndarray      # (T, 4) float32 RMS-normalized Parseval 4-band log-flux
    melody_pitch_hz: np.ndarray  # (T,) float32 FFT-bin power-weighted centroid over C4-B6 (65.0 Hz floor)
    frame_rms_db: np.ndarray     # (T,) float32 raw 20 * log10(max(raw_rms_2048, 1e-6)) (-120 dBFS floor)


@dataclass(frozen=True)
class AudioSSMResult:
    """Bar-level & beat-level audio self-similarity & checkerboard novelty summary."""

    matched_prior_bar: np.ndarray  # (n_bars,) int32, -1 sentinel if no prior bar matches
    matched_prior_sim: np.ndarray  # (n_bars,) float32 in [0.0, 1.0] (0.0 when matched_prior_bar == -1)
    adjacent_bar_sim: np.ndarray   # (n_bars,) float32 in [0.0, 1.0] (clamped S[b, b-1]; 0.0 at b==0)
    novelty: np.ndarray            # (n_bars,) float32 >= 0.0 (unit-std normalized checkerboard novelty)
    matched_prior_beat_sim: np.ndarray | None = None  # (n_bars, max_meter) float32 in [0.0, 1.0]


def beat_recall_gate(
    beat_sim: np.ndarray,
    *,
    low: float = 0.92,
    high: float = 0.98,
) -> np.ndarray:
    """Smooth piecewise gate in [0, 1]: strong recall on identical beats, zero on subtle fills."""
    return np.clip(
        (np.asarray(beat_sim, dtype=np.float32) - float(low)) / max(float(high) - float(low), 1e-4),
        0.0,
        1.0,
    )


@lru_cache(maxsize=8)
def _build_semitone_filterbank_cached(
    sample_rate: int,
    n_fft: int,
    n_chroma_bands: int,
) -> np.ndarray:
    if n_chroma_bands != 24:
        raise ValueError(f"Only n_chroma_bands=24 is supported, got {n_chroma_bands}")
    if sample_rate <= 0 or n_fft < 2:
        raise ValueError(f"Invalid sample_rate={sample_rate}, n_fft={n_fft}")

    n_bins = n_fft // 2 + 1
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate))
    fb = np.zeros((n_bins, 24), dtype=np.float64)

    # MIDI 36..95 (C2..B6): 60 semitone triangles, each unit-sum normalized BEFORE octave averaging
    # Bands 0..11 = mean of 2 octaves C2..B3 (MIDI 36..59); bands 12..23 = mean of 3 octaves C4..B6 (MIDI 60..95)
    for midi in range(36, 96):
        f_lo = 440.0 * (2.0 ** ((midi - 1 - 69) / 12.0))
        f_center = 440.0 * (2.0 ** ((midi - 69) / 12.0))
        f_hi = 440.0 * (2.0 ** ((midi + 1 - 69) / 12.0))

        tri = np.zeros(n_bins, dtype=np.float64)
        up = (freqs > f_lo) & (freqs <= f_center)
        down = (freqs > f_center) & (freqs < f_hi)
        if np.any(up):
            tri[up] = (freqs[up] - f_lo) / max(f_center - f_lo, 1e-12)
        if np.any(down):
            tri[down] = (f_hi - freqs[down]) / max(f_hi - f_center, 1e-12)

        s = float(np.sum(tri))
        if s <= 0.0:
            nearest = int(np.argmin(np.abs(freqs - f_center)))
            tri[nearest] = 1.0
        else:
            tri /= s

        pc = midi % 12
        if midi < 60:
            fb[:, pc] += tri * 0.5
        else:
            fb[:, 12 + pc] += tri / 3.0

    out = fb.astype(np.float32)
    out.setflags(write=False)
    return out


def build_semitone_filterbank(
    sample_rate: int = 48000,
    n_fft: int = 8192,
    n_chroma_bands: int = 24,
) -> np.ndarray:
    """Return (n_fft // 2 + 1, 24) float32 triangular semitone filterbank covering MIDI 36..95.

    Each of the 60 semitone triangles is unit-sum normalized BEFORE octave averaging
    (bands 0..11 = mean of 2 octaves C2..B3; bands 12..23 = mean of 3 octaves C4..B6)
    so low/high registers and low/high octaves have strictly equal unit gain.
    """
    return _build_semitone_filterbank_cached(int(sample_rate), int(n_fft), int(n_chroma_bands)).copy()


def _hz_to_slaney_mel(f_hz: float) -> float:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp  # 15.0
    logstep = math.log(6.4) / 27.0
    if f_hz < min_log_hz:
        return f_hz / f_sp
    return min_log_mel + math.log(f_hz / min_log_hz) / logstep


def _slaney_mel_to_hz(mel: float) -> float:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    if mel < min_log_mel:
        return mel * f_sp
    return min_log_hz * math.exp(logstep * (mel - min_log_mel))


@lru_cache(maxsize=8)
def _build_slaney_mel_filterbank_cached(
    sample_rate: int,
    n_fft: int,
    n_mels: int = 64,
    f_min: float = 30.0,
    f_max: float = 18000.0,
) -> np.ndarray:
    nyq = float(sample_rate) * 0.5
    hi = min(float(f_max), nyq)
    lo = max(0.0, min(float(f_min), hi * 0.5))
    n_bins = n_fft // 2 + 1
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate))

    mel_pts = np.linspace(_hz_to_slaney_mel(lo), _hz_to_slaney_mel(hi), n_mels + 2)
    hz_pts = np.array([_slaney_mel_to_hz(float(m)) for m in mel_pts], dtype=np.float64)

    fb = np.zeros((n_bins, n_mels), dtype=np.float64)
    for idx in range(n_mels):
        f_l = hz_pts[idx]
        f_c = hz_pts[idx + 1]
        f_r = hz_pts[idx + 2]
        tri = np.zeros(n_bins, dtype=np.float64)
        up = (freqs >= f_l) & (freqs <= f_c)
        down = (freqs > f_c) & (freqs <= f_r)
        if np.any(up):
            tri[up] = (freqs[up] - f_l) / max(f_c - f_l, 1e-12)
        if np.any(down):
            tri[down] = (f_r - freqs[down]) / max(f_r - f_c, 1e-12)
        s = float(np.sum(tri))
        if s <= 0.0:
            nearest = int(np.argmin(np.abs(freqs - f_c)))
            tri[nearest] = 1.0
        else:
            tri /= s
        fb[:, idx] = tri

    out = fb.astype(np.float32)
    out.setflags(write=False)
    return out


def _extract_centered_slice(x: np.ndarray, start_idx: int, length: int) -> np.ndarray:
    """Extract x[start_idx : start_idx + length] with exact reflect boundary padding.

    Zero-copy slice for all interior blocks; mirrors out-of-bounds indices without
    allocating a full-track padded copy.
    """
    n = x.size
    end_idx = start_idx + length
    if start_idx >= 0 and end_idx <= n:
        return x[start_idx:end_idx]
    if n == 1:
        return np.full(length, float(x[0]), dtype=np.float32)
    idx = np.arange(start_idx, end_idx, dtype=np.int64)
    period = 2 * (n - 1)
    r = np.mod(idx, period)
    reflected = np.where(r < n, r, period - r)
    return x[reflected]


def extract_shared_100hz_features(
    waveform: np.ndarray,
    sample_rate: int = 48000,
) -> SharedSpectralFeatures:
    """Compute single chunked dual-resolution 100 Hz spectral features (< 80 MB RAM)."""
    sr = int(sample_rate)
    if sr <= 0:
        raise ValueError(f"sample_rate must be > 0, got {sample_rate}")

    x = np.ascontiguousarray(waveform, dtype=np.float32).reshape(-1)
    n_samples = x.size
    if n_samples == 0:
        return SharedSpectralFeatures(
            duration_ms=0.0,
            times_ms=np.zeros(0, dtype=np.float64),
            mel_64=np.zeros((0, 64), dtype=np.float32),
            chroma_24=np.zeros((0, 24), dtype=np.float32),
            band_flux_4=np.zeros((0, 4), dtype=np.float32),
            melody_pitch_hz=np.zeros(0, dtype=np.float32),
            frame_rms_db=np.zeros(0, dtype=np.float32),
        )

    hop = max(1, int(round(0.010 * sr)))
    n_frames = 1 + n_samples // hop
    duration_ms = float(n_samples) / float(sr) * 1000.0
    times_ms = np.arange(n_frames, dtype=np.float64) * (1000.0 * float(hop) / float(sr))

    # Compute loudness gain BEFORE STFTs; raw frame_rms_db uses unnormalized x!
    global_rms = compute_global_rms(x)
    if global_rms < 1e-6:
        norm_gain = 0.0
    else:
        norm_gain = min(_TARGET_RMS_LIN / global_rms, _MAX_NORM_GAIN_LIN)

    hann_flux = np.hanning(_WIN_FLUX).astype(np.float32)
    inv_hann_flux_sum_sq = np.float32(1.0 / (float(np.sum(hann_flux.astype(np.float64))) ** 2))
    hann_flux_scaled = (hann_flux * np.float32(norm_gain)).astype(np.float32)
    freqs_flux = np.fft.rfftfreq(_WIN_FLUX, d=1.0 / float(sr))

    hann_spec = np.hanning(_WIN_SPEC).astype(np.float32)
    inv_hann_spec_sum_sq = np.float32(1.0 / (float(np.sum(hann_spec.astype(np.float64))) ** 2))
    hann_spec_scaled = (hann_spec * np.float32(norm_gain)).astype(np.float32)
    freqs_spec = np.fft.rfftfreq(_NFFT_SPEC, d=1.0 / float(sr)).astype(np.float64)

    fb_24 = _build_semitone_filterbank_cached(sr, _NFFT_SPEC, 24)
    mel_fb = _build_slaney_mel_filterbank_cached(sr, _NFFT_SPEC, 64, 30.0, 18000.0)
    fb_joint = np.ascontiguousarray(np.concatenate([mel_fb, fb_24], axis=1), dtype=np.float32)  # (4097, 88)
    hi_weights_full = fb_24[:, 12:24].sum(axis=1, dtype=np.float32)
    hi_nz = np.flatnonzero(hi_weights_full > 0.0)
    hi_weights = hi_weights_full[hi_nz].astype(np.float32, copy=True)
    hi_weighted_freqs = (hi_weights.astype(np.float64) * freqs_spec[hi_nz]).astype(np.float32)

    mel_64 = np.empty((n_frames, 64), dtype=np.float32)
    chroma_24 = np.empty((n_frames, 24), dtype=np.float32)
    band_flux_4 = np.empty((n_frames, 4), dtype=np.float32)
    melody_pitch_hz = np.empty(n_frames, dtype=np.float32)
    frame_rms_db = np.empty(n_frames, dtype=np.float32)

    pad_flux = _WIN_FLUX // 2
    pad_spec = _WIN_SPEC // 2
    carry_log_e: np.ndarray | None = None
    # Reusable chunk work buffers (zero per-chunk large alloc/GC thrash, still < 40 MB peak RAM)
    flux_work = np.empty((_CHUNK_FRAMES, _WIN_FLUX), dtype=np.float32)
    spec_work = np.zeros((_CHUNK_FRAMES, _NFFT_SPEC), dtype=np.float32)

    for start_f in range(0, n_frames, _CHUNK_FRAMES):
        end_f = min(n_frames, start_f + _CHUNK_FRAMES)
        n_c = end_f - start_f

        # --- Pass A: win=2048 centered block (raw RMS dB + RMS-normalized 4-band Parseval flux) ---
        flux_start = start_f * hop - pad_flux
        flux_len = (n_c - 1) * hop + _WIN_FLUX
        sub_flux = np.ascontiguousarray(_extract_centered_slice(x, flux_start, flux_len), dtype=np.float32)

        # Raw unwindowed RMS via float64 prefix-sum
        cs_sq = np.empty(sub_flux.size + 1, dtype=np.float64)
        cs_sq[0] = 0.0
        sub64 = sub_flux.astype(np.float64)
        np.square(sub64, out=sub64)
        np.cumsum(sub64, out=cs_sq[1:])
        rel_starts = np.arange(n_c, dtype=np.int64) * hop
        raw_sq = np.maximum(0.0, (cs_sq[rel_starts + _WIN_FLUX] - cs_sq[rel_starts]) / float(_WIN_FLUX))
        raw_rms = np.sqrt(raw_sq)
        frame_rms_db[start_f:end_f] = (20.0 * np.log10(np.maximum(raw_rms, 1e-6))).astype(np.float32)

        stride_f = sub_flux.strides[0]
        frames_flux = np.lib.stride_tricks.as_strided(
            sub_flux,
            shape=(n_c, _WIN_FLUX),
            strides=(hop * stride_f, stride_f),
        )
        fw_slice = flux_work[:n_c]
        np.multiply(frames_flux, hann_flux_scaled[None, :], out=fw_slice)
        spec_flux = scipy_rfft(fw_slice, n=_WIN_FLUX, axis=1, overwrite_x=True)
        power_flux = spec_flux.real * spec_flux.real
        power_flux += spec_flux.imag * spec_flux.imag
        del spec_flux
        power_flux *= inv_hann_flux_sum_sq
        log_e_chunk, flux_chunk = compute_4band_log_features_from_power(
            power_flux,
            freqs_flux,
            prev_log_energy=carry_log_e,
        )
        del power_flux
        band_flux_4[start_f:end_f] = flux_chunk
        carry_log_e = log_e_chunk[-1].copy()

        # --- Pass B: win=4096 zero-padded to n_fft=8192 (chroma_24, mel_64, melody_pitch_hz) ---
        spec_start = start_f * hop - pad_spec
        spec_len = (n_c - 1) * hop + _WIN_SPEC
        sub_spec = np.ascontiguousarray(_extract_centered_slice(x, spec_start, spec_len), dtype=np.float32)
        stride_s = sub_spec.strides[0]
        frames_spec = np.lib.stride_tricks.as_strided(
            sub_spec,
            shape=(n_c, _WIN_SPEC),
            strides=(hop * stride_s, stride_s),
        )
        sw_slice = spec_work[:n_c]
        np.multiply(frames_spec, hann_spec_scaled[None, :], out=sw_slice[:, :_WIN_SPEC])
        sw_slice[:, _WIN_SPEC:] = 0.0
        spec_hi = scipy_rfft(sw_slice, n=_NFFT_SPEC, axis=1, overwrite_x=True)
        power_hi = spec_hi.real * spec_hi.real
        power_hi += spec_hi.imag * spec_hi.imag
        del spec_hi
        power_hi *= inv_hann_spec_sum_sq

        # Single combined GEMM for 64-band Slaney log-mel + 24-band L2-normalized semitone chroma
        joint_pow = power_hi @ fb_joint
        np.maximum(joint_pow, 0.0, out=joint_pow)
        joint_pow *= np.float32(1e5)
        np.log1p(joint_pow, out=joint_pow)
        mel_64[start_f:end_f] = joint_pow[:, :64]

        chroma_log = joint_pow[:, 64:]
        chroma_norm = np.maximum(np.linalg.norm(chroma_log, axis=1, keepdims=True), np.float32(1e-6))
        np.divide(chroma_log, chroma_norm, out=chroma_24[start_f:end_f])

        # FFT-bin power-weighted C4-B6 centroid over non-zero support (~340 bins in float32, zero full-matrix upcast!)
        p_hi_nz = power_hi[:, hi_nz]
        den = p_hi_nz @ hi_weights
        num = p_hi_nz @ hi_weighted_freqs
        del power_hi
        pitch = np.where(den < 1e-8, 65.0, num / np.maximum(den, 1e-12))
        melody_pitch_hz[start_f:end_f] = pitch.astype(np.float32)

    return SharedSpectralFeatures(
        duration_ms=duration_ms,
        times_ms=times_ms,
        mel_64=mel_64,
        chroma_24=chroma_24,
        band_flux_4=band_flux_4,
        melody_pitch_hz=melody_pitch_hz,
        frame_rms_db=frame_rms_db,
    )


def _interp_100hz_row(times_ms: np.ndarray, arr: np.ndarray, t_ms: float) -> np.ndarray:
    """Linearly interpolate a single row of (T, D) arr at timestamp t_ms."""
    n = times_ms.size
    if n == 1 or t_ms <= float(times_ms[0]):
        return arr[0].astype(np.float64, copy=False)
    if t_ms >= float(times_ms[-1]):
        return arr[-1].astype(np.float64, copy=False)
    hi = int(np.searchsorted(times_ms, t_ms, side="right"))
    lo = hi - 1
    t0 = float(times_ms[lo])
    t1 = float(times_ms[hi])
    alpha = (t_ms - t0) / max(t1 - t0, 1e-12)
    return (1.0 - alpha) * arr[lo].astype(np.float64) + alpha * arr[hi].astype(np.float64)


@lru_cache(maxsize=2)
def _checkerboard_kernel_8x8() -> np.ndarray:
    u = np.array([-3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5], dtype=np.float64)
    uu, vv = np.meshgrid(u, u, indexing="ij")
    sigma = 1.5
    kernel = np.sign(uu) * np.sign(vv) * np.exp(-(uu * uu + vv * vv) / (2.0 * sigma * sigma))
    kernel /= float(np.sum(np.abs(kernel)))
    kernel.setflags(write=False)
    return kernel


def _extract_200hz_rms_and_hp_transient(
    waveform: np.ndarray,
    sample_rate: int,
    *,
    hp_hz: float = _TRANSIENT_HP_HZ_DRUMS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute chunked 200 Hz (5 ms hop) RMS & high-pass transient onset envelopes.

    Returns ``(times_ms, rms_env, hp_transient)`` where ``times_ms`` is float64 and both
    envelopes are float32 scaled by their song active reference (zero-safe for silent inputs).
    """
    x = np.ascontiguousarray(waveform, dtype=np.float32).reshape(-1)
    n_samples = x.size
    if n_samples == 0 or float(np.max(np.abs(x))) < 1e-6:
        return (
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.float32),
            np.zeros(0, dtype=np.float32),
        )

    sr = int(sample_rate)
    hop = max(1, int(round(0.005 * sr)))
    win = max(hop, 2 * hop)
    n_frames = 1 + n_samples // hop
    times_ms = np.arange(n_frames, dtype=np.float64) * (1000.0 * float(hop) / float(sr))

    # 2nd-order Butterworth high-pass (attenuates kick/low-mid pad, isolates snare/clap/tom/hat attacks)
    nyq = 0.5 * float(sr)
    wn = min(0.95, max(1e-4, float(hp_hz) / max(nyq, 1.0)))
    sos = butter(2, wn, btype="high", output="sos")
    zi = np.zeros((sos.shape[0], 2), dtype=np.float64)

    # Chunked streaming filter + 200 Hz sliding-window RMS (low peak RAM)
    rms_env = np.empty(n_frames, dtype=np.float32)
    hp_rms_env = np.empty(n_frames, dtype=np.float32)

    pad = win // 2
    hp_full = np.empty(n_samples, dtype=np.float32)
    for s0 in range(0, n_samples, _TRANSIENT_CHUNK_SAMPLES):
        s1 = min(n_samples, s0 + _TRANSIENT_CHUNK_SAMPLES)
        y_blk, zi = sosfilt(sos, x[s0:s1].astype(np.float64), zi=zi)
        hp_full[s0:s1] = y_blk.astype(np.float32)

    # Zero-padded boundary slice helper so t=0 downbeat attacks match interior bar downbeats cleanly
    def _zero_pad_slice(arr: np.ndarray, start_i: int, length: int) -> np.ndarray:
        end_i = start_i + length
        if start_i >= 0 and end_i <= arr.size:
            return arr[start_i:end_i]
        out_s = np.zeros(length, dtype=np.float32)
        src_lo = max(0, start_i)
        src_hi = min(arr.size, end_i)
        if src_hi > src_lo:
            dst_lo = src_lo - start_i
            out_s[dst_lo : dst_lo + (src_hi - src_lo)] = arr[src_lo:src_hi]
        return out_s

    # Prefix-sum squared energy for exact O(N) centered 10 ms RMS at 200 Hz
    chunk_f = 2000  # 10 s of 200 Hz frames
    for f0 in range(0, n_frames, chunk_f):
        f1 = min(n_frames, f0 + chunk_f)
        nc = f1 - f0
        s_start = f0 * hop - pad
        s_len = (nc - 1) * hop + win

        sub_x = _zero_pad_slice(x, s_start, s_len).astype(np.float64)
        np.square(sub_x, out=sub_x)
        cs_x = np.empty(sub_x.size + 1, dtype=np.float64)
        cs_x[0] = 0.0
        np.cumsum(sub_x, out=cs_x[1:])

        sub_hp = _zero_pad_slice(hp_full, s_start, s_len).astype(np.float64)
        np.square(sub_hp, out=sub_hp)
        cs_hp = np.empty(sub_hp.size + 1, dtype=np.float64)
        cs_hp[0] = 0.0
        np.cumsum(sub_hp, out=cs_hp[1:])

        rel = np.arange(nc, dtype=np.int64) * hop
        rms_env[f0:f1] = np.sqrt(np.maximum(0.0, (cs_x[rel + win] - cs_x[rel]) / float(win))).astype(
            np.float32
        )
        hp_rms_env[f0:f1] = np.sqrt(
            np.maximum(0.0, (cs_hp[rel + win] - cs_hp[rel]) / float(win))
        ).astype(np.float32)

    del hp_full

    # Half-wave rectified positive onset slope over 10 ms lookback + 3-tap anti-aliasing (15 ms FWHM)
    # so identical beats at non-integer-ms BPMs (e.g. 180 / 205 BPM) never suffer 5 ms bin-edge aliasing!
    hp_prev1 = np.zeros_like(hp_rms_env)
    hp_prev2 = np.zeros_like(hp_rms_env)
    if n_frames > 1:
        hp_prev1[1:] = hp_rms_env[:-1]
    if n_frames > 2:
        hp_prev2[2:] = hp_rms_env[:-2]
    raw_tr = np.maximum(0.0, hp_rms_env - 0.5 * (hp_prev1 + hp_prev2)).astype(np.float32)
    if n_frames >= 3:
        hp_transient = np.empty_like(raw_tr)
        hp_transient[0] = 0.75 * raw_tr[0] + 0.25 * raw_tr[1]
        hp_transient[1:-1] = 0.25 * raw_tr[:-2] + 0.50 * raw_tr[1:-1] + 0.25 * raw_tr[2:]
        hp_transient[-1] = 0.25 * raw_tr[-2] + 0.75 * raw_tr[-1]
    else:
        hp_transient = raw_tr

    # Normalize each channel by its song active scale so all 3 beat-sim channels are comparable
    rms_scale = max(float(np.percentile(rms_env, 95)), float(np.sqrt(np.mean(rms_env.astype(np.float64) ** 2))), 1e-6)
    tr_scale = max(
        float(np.percentile(hp_transient, 95)),
        float(np.sqrt(np.mean(hp_transient.astype(np.float64) ** 2))),
        1e-6,
    )
    rms_env = (rms_env / np.float32(rms_scale)).astype(np.float32)
    hp_transient = (hp_transient / np.float32(tr_scale)).astype(np.float32)
    return times_ms, rms_env, hp_transient


def _pool_beat_descriptor(
    times_ms: np.ndarray,
    ch0_rms: np.ndarray,
    ch1_drums_tr: np.ndarray,
    ch2_mix_tr: np.ndarray,
    t0_ms: float,
    t1_ms: float,
    n_bins: int = _BEAT_SUBBINS,
) -> np.ndarray:
    """Phase-locked fractional resampling of [drums_rms, drums_hp_transient, mix_hp_transient] into (n_bins * 3,) float64."""
    if times_ms.size == 0 or t1_ms <= t0_ms:
        return np.zeros(n_bins * 3, dtype=np.float64)
    oversample = 4
    n_pts = n_bins * oversample
    step = (t1_ms - t0_ms) / float(n_pts)
    query_t = t0_ms + (np.arange(n_pts, dtype=np.float64) + 0.5) * step
    c0 = np.interp(query_t, times_ms, ch0_rms).reshape(n_bins, oversample).mean(axis=1)
    c1 = np.interp(query_t, times_ms, ch1_drums_tr).reshape(n_bins, oversample).mean(axis=1)
    c2 = np.interp(query_t, times_ms, ch2_mix_tr).reshape(n_bins, oversample).mean(axis=1)
    return np.stack([c0, c1, c2], axis=1).reshape(-1).astype(np.float64, copy=False)


def compute_audio_ssm(
    waveform: np.ndarray | None,
    beat_grid: BeatGrid,
    sample_rate: int = 48000,
    *,
    spectral: SharedSpectralFeatures | None = None,
    structure: Any | None = None,
    drums_waveform: np.ndarray | None = None,
) -> AudioSSMResult:
    """Compute bar-level & beat-level Audio-SSM, adjacent-bar similarity, and 8x8 checkerboard novelty.

    When ``drums_waveform`` (1D mono float32 drums stem) is provided (v4.4), upgrades the bar
    matching vector with a 16-bin drums-stem transient descriptor (weight 0.35, alongside
    Mel 0.40 + Chroma 0.25) and computes per-beat 16-sub-bin cosine similarity
    ``matched_prior_beat_sim`` of ``[drums_rms, drums_hp_transient, mix_hp_transient]``.
    When ``drums_waveform`` is omitted or silent, gracefully falls back to v4.3 Mel/Chroma (0.50/0.50)
    bar matching and mix/spectral beat similarity.
    """
    if waveform is None and spectral is None:
        raise ValueError("compute_audio_ssm requires either waveform or precomputed spectral")

    spec = spectral if spectral is not None else extract_shared_100hz_features(waveform, sample_rate=sample_rate)
    duration_ms = float(spec.duration_ms)
    n_bars = beat_grid.num_bars(duration_ms)
    max_meter = max(4, max((int(rl.meter) for rl in beat_grid.red_lines), default=4))

    if waveform is not None:
        w = np.asarray(waveform)
        is_silent = w.size == 0 or float(np.max(np.abs(w))) < 1e-6
    else:
        is_silent = spec.frame_rms_db.size == 0 or float(np.max(spec.frame_rms_db)) <= -119.9

    if n_bars == 0 or is_silent or spec.times_ms.size == 0:
        return AudioSSMResult(
            matched_prior_bar=np.full(n_bars, -1, dtype=np.int32),
            matched_prior_sim=np.zeros(n_bars, dtype=np.float32),
            adjacent_bar_sim=np.zeros(n_bars, dtype=np.float32),
            novelty=np.zeros(n_bars, dtype=np.float32),
            matched_prior_beat_sim=np.zeros((n_bars, max_meter), dtype=np.float32),
        )

    times_ms = spec.times_ms
    mel = spec.mel_64
    chroma = spec.chroma_24

    # Optional v4.4 drums-stem transient features (graceful fallback when drums_waveform absent/silent)
    has_drums = False
    drm_times_ms = np.zeros(0, dtype=np.float64)
    drm_rms_200 = np.zeros(0, dtype=np.float32)
    drm_hp_tr_200 = np.zeros(0, dtype=np.float32)
    if drums_waveform is not None:
        dw = np.asarray(drums_waveform, dtype=np.float32).reshape(-1)
        if dw.size > 0 and float(np.max(np.abs(dw))) >= 1e-6:
            drm_times_ms, drm_rms_200, drm_hp_tr_200 = _extract_200hz_rms_and_hp_transient(
                dw, sample_rate=sample_rate, hp_hz=_TRANSIENT_HP_HZ_DRUMS
            )
            has_drums = drm_times_ms.size > 0

    # 8-bin tempo-aligned boxcar sub-bar pooling + optional 16-bin drums transient descriptor
    drums_dim = (2 * _BAR_DRUMS_BINS + 1) if has_drums else 0
    vecs = np.zeros((n_bars, 8 * 64 + 8 * 24 + drums_dim), dtype=np.float64)
    mel_patch = np.empty((8, 64), dtype=np.float64)
    chroma_patch = np.empty((8, 24), dtype=np.float64)
    w_mel = _V44_W_MEL_SQRT if has_drums else _INV_SQRT2
    w_chroma = _V44_W_CHROMA_SQRT if has_drums else _INV_SQRT2

    for b in range(n_bars):
        t_start, t_end = beat_grid.bar_bounds_ms(b)
        t_start_c = max(0.0, min(float(t_start), duration_ms))
        t_end_c = max(t_start_c, min(float(t_end), duration_ms))
        edges = np.linspace(t_start_c, t_end_c, 9)
        idx_edges = np.searchsorted(times_ms, edges, side="left")

        for j in range(8):
            i0 = int(idx_edges[j])
            i1 = int(idx_edges[j + 1])
            if i1 > i0:
                mel_patch[j] = np.mean(mel[i0:i1], axis=0, dtype=np.float64)
                chroma_patch[j] = np.mean(chroma[i0:i1], axis=0, dtype=np.float64)
            else:
                t_mid = 0.5 * float(edges[j] + edges[j + 1])
                mel_patch[j] = _interp_100hz_row(times_ms, mel, t_mid)
                chroma_patch[j] = _interp_100hz_row(times_ms, chroma, t_mid)

        # Feature-axis centering per sub-bar frame (eliminates positive-cone DC bias, keeps identical bars === 1.0)
        mel_c = (mel_patch - np.mean(mel_patch, axis=1, keepdims=True)).reshape(-1)
        chroma_c = (chroma_patch - np.mean(chroma_patch, axis=1, keepdims=True)).reshape(-1)

        mel_norm = float(np.linalg.norm(mel_c))
        chroma_norm = float(np.linalg.norm(chroma_c))
        vecs[b, :512] = (mel_c / max(mel_norm, 1e-6)) * w_mel
        vecs[b, 512:704] = (chroma_c / max(chroma_norm, 1e-6)) * w_chroma

        if has_drums:
            d_vec = np.zeros(2 * _BAR_DRUMS_BINS + 1, dtype=np.float64)
            if t_end_c > t_start_c:
                n_dpts = _BAR_DRUMS_BINS * 4
                d_step = (t_end_c - t_start_c) / float(n_dpts)
                dq_t = t_start_c + (np.arange(n_dpts, dtype=np.float64) + 0.5) * d_step
                d_vec[:_BAR_DRUMS_BINS] = (
                    np.interp(dq_t, drm_times_ms, drm_rms_200).reshape(_BAR_DRUMS_BINS, 4).mean(axis=1)
                )
                d_vec[_BAR_DRUMS_BINS : 2 * _BAR_DRUMS_BINS] = (
                    np.interp(dq_t, drm_times_ms, drm_hp_tr_200).reshape(_BAR_DRUMS_BINS, 4).mean(axis=1)
                )
            d_norm = float(np.linalg.norm(d_vec[: 2 * _BAR_DRUMS_BINS]))
            if d_norm >= 1e-6:
                d_vec[: 2 * _BAR_DRUMS_BINS] /= d_norm
            else:
                # Drumless-bar sentinel keeps identical drumless breakdowns at sim=1.0 while
                # orthogonal to active-drum bars (cos_drums=0.0).
                d_vec[2 * _BAR_DRUMS_BINS] = 1.0
            vecs[b, 704:] = d_vec * _V44_W_DRUMS_SQRT

    # Cosine similarity matrix S in [0, 1]
    sim = np.clip(vecs @ vecs.T, 0.0, 1.0)

    adjacent_bar_sim = np.zeros(n_bars, dtype=np.float32)
    if n_bars > 1:
        adjacent_bar_sim[1:] = np.diagonal(sim, offset=-1).astype(np.float32)

    # Even 8x8 barline-aligned checkerboard novelty
    kernel = _checkerboard_kernel_8x8()
    sim_pad = np.pad(sim, 4, mode="edge")
    raw_nov = np.zeros(n_bars, dtype=np.float64)
    for b in range(1, n_bars):
        patch = sim_pad[b : b + 8, b : b + 8]
        raw_nov[b] = float(np.sum(patch * kernel))
    raw_pos = np.maximum(0.0, raw_nov)
    nov_scale = max(float(np.std(raw_pos)), 0.05)
    novelty = (raw_pos / nov_scale).astype(np.float32)

    # Optional v4.3 SongFormer structure fusion (SPEC-v4_3 §2.3 #4: EDM Drop-Safe max() OR-fusion)
    bar_sf_probs: np.ndarray | None = None
    if (
        structure is not None
        and hasattr(structure, "section_probs")
        and hasattr(structure, "boundary_prob")
        and getattr(structure.section_probs, "shape", (0,))[0] > 0
    ):
        sf_t_ms = np.asarray(structure.frame_times_sec, dtype=np.float64) * 1000.0
        sf_probs = np.asarray(structure.section_probs, dtype=np.float64)
        sf_bnd = np.asarray(structure.boundary_prob, dtype=np.float64)
        bar_starts_ms = np.empty(n_bars, dtype=np.float64)
        bar_ends_ms = np.empty(n_bars, dtype=np.float64)
        bar_sf_probs = np.zeros((n_bars, sf_probs.shape[1]), dtype=np.float64)
        for b in range(n_bars):
            bs, be = beat_grid.bar_bounds_ms(b)
            bar_starts_ms[b] = bs
            bar_ends_ms[b] = be
            i0 = int(np.searchsorted(sf_t_ms, bs, side="left"))
            i1 = int(np.searchsorted(sf_t_ms, be, side="right"))
            if i1 > i0:
                v = np.mean(sf_probs[i0:i1], axis=0)
            else:
                idx = max(0, min(sf_t_ms.size - 1, i0))
                v = sf_probs[idx]
            vn = float(np.linalg.norm(v))
            bar_sf_probs[b] = v / max(vn, 1e-6)

        # Snap SongFormer segment & boundary_prob peaks within ±1 bar / ±1.5 s onto strongest local SSM barline
        sf_bar_peak = np.zeros(n_bars, dtype=np.float32)
        seg_bnds_ms: list[float] = [float(seg.start_sec) * 1000.0 for seg in getattr(structure, "segments", ())[1:]]
        if sf_bnd.size >= 3:
            # Always also include strong local maxima of boundary_prob >= 0.35 (e.g. drops inside merged segments!)
            for fi in range(1, sf_bnd.size - 1):
                if sf_bnd[fi] >= 0.35 and sf_bnd[fi] >= sf_bnd[fi - 1] and sf_bnd[fi] >= sf_bnd[fi + 1]:
                    seg_bnds_ms.append(float(sf_t_ms[fi]))

        med_bar_ms = float(np.median(np.maximum(1.0, bar_ends_ms - bar_starts_ms))) if n_bars > 0 else 2000.0
        snap_win_ms = min(1500.0, max(800.0, 1.05 * med_bar_ms))
        for bnd_ms in seg_bnds_ms:
            dists = np.abs(bar_starts_ms - bnd_ms)
            cands = np.flatnonzero(dists <= snap_win_ms)
            if cands.size == 0:
                continue
            # Local max of boundary_prob around bnd_ms (±0.75 s)
            j0 = int(np.searchsorted(sf_t_ms, bnd_ms - 750.0, side="left"))
            j1 = int(np.searchsorted(sf_t_ms, bnd_ms + 750.0, side="right"))
            p_peak = float(np.max(sf_bnd[j0:j1])) if j1 > j0 else 0.0
            if p_peak <= 0.0:
                continue
            # Pick candidate barline maximizing proximity + Audio-SSM novelty
            best_b = int(cands[0])
            best_sc = -1e9
            for cb in cands:
                sc = (1.0 - float(dists[int(cb)]) / snap_win_ms) + 0.6 * float(novelty[int(cb)])
                if sc > best_sc:
                    best_sc = sc
                    best_b = int(cb)
            if best_b > 0:
                sf_bar_peak[best_b] = max(sf_bar_peak[best_b], float(p_peak))

        novelty = np.maximum(novelty, np.float32(2.2) * sf_bar_peak).astype(np.float32)

    # Top-1 prior bar match (optionally weighted by 8-class functional section cosine similarity)
    matched_prior_bar = np.full(n_bars, -1, dtype=np.int32)
    matched_prior_sim = np.zeros(n_bars, dtype=np.float32)
    if n_bars >= 5:
        lower_vals = sim[np.tril_indices(n_bars, k=-1)]
        tau_85 = float(np.clip(np.percentile(lower_vals, 85), 0.70, 0.90))
        sf_sim_mat = np.clip(bar_sf_probs @ bar_sf_probs.T, 0.0, 1.0) if bar_sf_probs is not None else None
        for b in range(4, n_bars):
            intervening_4 = bool(np.max(novelty[b - 3 : b + 1]) >= 1.5)
            b_max = (b - 4) if intervening_4 else (b - 8)
            if b_max < 0:
                continue
            row = sim[b]
            rank_row = (
                row * (0.75 + 0.25 * sf_sim_mat[b]) if sf_sim_mat is not None else row
            )
            best_bp = -1
            best_rank = -1.0
            best_s = -1.0
            for bp in range(0, b_max + 1):
                s_val = float(row[bp])
                if s_val < tau_85:
                    continue
                r_val = float(rank_row[bp])
                if bp > 0 and r_val < float(rank_row[bp - 1]):
                    continue
                if bp < b_max and r_val < float(rank_row[bp + 1]):
                    continue
                if r_val > best_rank:
                    best_rank = r_val
                    best_bp = bp
                    best_s = s_val
            if best_bp >= 0:
                matched_prior_bar[b] = best_bp
                matched_prior_sim[b] = float(best_s)

    # Per-beat 16-sub-bin cosine similarity of [drums_rms, drums_hp_transient, mix_hp_transient]
    matched_prior_beat_sim = np.zeros((n_bars, max_meter), dtype=np.float32)
    if np.any(matched_prior_bar >= 0):
        # Build aligned 3-channel beat-sim tracks (200 Hz from waveforms, or 100 Hz spectral fallback)
        mix_times_ms = np.zeros(0, dtype=np.float64)
        mix_rms_200 = np.zeros(0, dtype=np.float32)
        mix_hp_tr_200 = np.zeros(0, dtype=np.float32)
        if waveform is not None:
            mw = np.asarray(waveform, dtype=np.float32).reshape(-1)
            if mw.size > 0 and float(np.max(np.abs(mw))) >= 1e-6:
                mix_times_ms, mix_rms_200, mix_hp_tr_200 = _extract_200hz_rms_and_hp_transient(
                    mw, sample_rate=sample_rate, hp_hz=_TRANSIENT_HP_HZ_MIX
                )

        if has_drums and mix_times_ms.size > 0:
            n_common = min(drm_times_ms.size, mix_times_ms.size)
            beat_times = drm_times_ms[:n_common]
            ch0_rms = drm_rms_200[:n_common]
            ch1_dtr = drm_hp_tr_200[:n_common]
            ch2_mtr = mix_hp_tr_200[:n_common]
        elif has_drums:
            beat_times = drm_times_ms
            ch0_rms = drm_rms_200
            ch1_dtr = drm_hp_tr_200
            ch2_mtr = drm_hp_tr_200
        elif mix_times_ms.size > 0:
            beat_times = mix_times_ms
            ch0_rms = mix_rms_200
            ch1_dtr = mix_hp_tr_200
            ch2_mtr = mix_hp_tr_200
        else:
            # Spectral-only fallback (100 Hz)
            beat_times = times_ms
            lin_rms = (10.0 ** (np.clip(spec.frame_rms_db, -120.0, 0.0) / 20.0)).astype(np.float32)
            r_sc = max(float(np.percentile(lin_rms, 95)), 1e-6)
            ch0_rms = (lin_rms / np.float32(r_sc)).astype(np.float32)
            hi_flux = np.maximum(0.0, spec.band_flux_4[:, 2] + spec.band_flux_4[:, 3]).astype(np.float32)
            all_flux = np.maximum(0.0, np.sum(spec.band_flux_4, axis=1)).astype(np.float32)
            hf_sc = max(float(np.percentile(hi_flux, 95)), 1e-6)
            af_sc = max(float(np.percentile(all_flux, 95)), 1e-6)
            ch1_dtr = (hi_flux / np.float32(hf_sc)).astype(np.float32)
            ch2_mtr = (all_flux / np.float32(af_sc)).astype(np.float32)

        beat_cache: dict[tuple[int, int], tuple[np.ndarray, float]] = {}

        def _get_beat_vec(bar_idx: int, beat_i: int, bs_ms: float, be_ms: float, meter_b: int) -> tuple[np.ndarray, float]:
            key = (bar_idx, beat_i)
            cached = beat_cache.get(key)
            if cached is not None:
                return cached
            b0 = float(beat_grid.ms_to_beat(bs_ms))
            t_b0 = max(0.0, min(duration_ms, max(bs_ms, float(beat_grid.beat_to_ms(b0 + beat_i)))))
            t_b1 = max(t_b0, min(duration_ms, min(be_ms, float(beat_grid.beat_to_ms(b0 + beat_i + 1)))))
            if t_b1 <= t_b0 and be_ms > bs_ms:
                span = (be_ms - bs_ms) / float(max(1, meter_b))
                t_b0 = max(0.0, min(duration_ms, bs_ms + beat_i * span))
                t_b1 = max(t_b0, min(duration_ms, bs_ms + (beat_i + 1) * span))
            v = _pool_beat_descriptor(beat_times, ch0_rms, ch1_dtr, ch2_mtr, t_b0, t_b1, _BEAT_SUBBINS)
            nrm = float(np.linalg.norm(v))
            res = (v, nrm)
            beat_cache[key] = res
            return res

        for b in range(n_bars):
            p_bar = int(matched_prior_bar[b])
            if p_bar < 0 or p_bar >= b:
                continue
            bs, be = beat_grid.bar_bounds_ms(b)
            ps, pe = beat_grid.bar_bounds_ms(p_bar)
            m_b = max(1, int(beat_grid.meter_at(0.5 * (bs + be))))
            m_p = max(1, int(beat_grid.meter_at(0.5 * (ps + pe))))
            n_common_beats = min(m_b, m_p, max_meter)
            for bi in range(n_common_beats):
                vb, nb = _get_beat_vec(b, bi, bs, be, m_b)
                vp, np_ = _get_beat_vec(p_bar, bi, ps, pe, m_p)
                if nb >= 1e-6 and np_ >= 1e-6:
                    c = float(np.dot(vb, vp) / (nb * np_))
                    matched_prior_beat_sim[b, bi] = np.float32(max(0.0, min(1.0, c)))

    return AudioSSMResult(
        matched_prior_bar=matched_prior_bar,
        matched_prior_sim=matched_prior_sim,
        adjacent_bar_sim=adjacent_bar_sim,
        novelty=novelty,
        matched_prior_beat_sim=matched_prior_beat_sim,
    )
