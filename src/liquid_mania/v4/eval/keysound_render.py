"""Deterministic 48 kHz stdlib wave PCM16 Keysound-Only & Stereo A/B audition renderer.

Zero soundfile, torch, ncps, or beat_this dependencies.
"""

from __future__ import annotations

from functools import lru_cache
import io
import math
from pathlib import Path
from typing import Literal
import wave

import numpy as np
from scipy.signal import butter, sosfilt

from liquid_mania.v4.eval._corpus_io import atomic_write_bytes
from liquid_mania.v4.eval.schema import EvalChart
from liquid_mania.v4.timing.flux import compute_global_rms

_LIMIT_MINUS1_DBFS: float = 10.0 ** (-1.0 / 20.0)  # ~0.89125 (strictly <= 0.99)
_TARGET_RMS_LIN: float = 10.0 ** (-14.0 / 20.0)
_MAX_GAIN_LIN: float = 10.0 ** (24.0 / 20.0)


@lru_cache(maxsize=4)
def _build_keysound_kernels(sample_rate: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic procedural synth kernels (Normal, Whistle, Finish, Clap) with rng(42)."""
    sr = int(sample_rate)
    if sr <= 0:
        raise ValueError(f"sample_rate must be > 0, got {sample_rate}")
    rng = np.random.default_rng(42)
    nyq = 0.5 * float(sr)

    # 1) Normal: 220 -> 90 Hz exp-pitch sine, 45 ms decay, gain 0.35
    tau_n = 0.045
    len_n = max(1, int(round(0.180 * sr)))
    t_n = np.arange(len_n, dtype=np.float64) / float(sr)
    # Instantaneous frequency f(t) = 90 + 130 * exp(-t / 0.015) -> exact analytic phase integral
    tau_p = 0.015
    phase_n = 2.0 * math.pi * (90.0 * t_n + 130.0 * tau_p * (1.0 - np.exp(-t_n / tau_p)))
    k_normal = (0.35 * np.sin(phase_n) * np.exp(-t_n / tau_n)).astype(np.float32)

    # 2) Whistle (bit 2): 1800 Hz sine, 60 ms decay, gain 0.25
    tau_w = 0.060
    len_w = max(1, int(round(0.240 * sr)))
    t_w = np.arange(len_w, dtype=np.float64) / float(sr)
    k_whistle = (0.25 * np.sin(2.0 * math.pi * 1800.0 * t_w) * np.exp(-t_w / tau_w)).astype(np.float32)

    # 3) Finish (bit 4): 90 Hz sub-sine + bandpass noise, 120 ms decay, gain 0.40
    tau_f = 0.120
    len_f = max(1, int(round(0.450 * sr)))
    t_f = np.arange(len_f, dtype=np.float64) / float(sr)
    noise_f = rng.standard_normal(len_f)
    lo_f = min(150.0 / nyq, 0.45)
    hi_f = min(2000.0 / nyq, 0.95)
    if lo_f < hi_f:
        sos_f = butter(2, [lo_f, hi_f], btype="bandpass", output="sos")
        bp_f = sosfilt(sos_f, noise_f)
    else:
        bp_f = noise_f
    bp_f = bp_f / max(float(np.max(np.abs(bp_f))), 1e-8)
    k_finish = (0.40 * (0.65 * np.sin(2.0 * math.pi * 90.0 * t_f) + 0.35 * bp_f) * np.exp(-t_f / tau_f)).astype(
        np.float32
    )

    # 4) Clap (bit 8): 1.2 - 6.0 kHz bandpass noise burst, 35 ms decay, gain 0.30
    tau_c = 0.035
    len_c = max(1, int(round(0.140 * sr)))
    t_c = np.arange(len_c, dtype=np.float64) / float(sr)
    noise_c = rng.standard_normal(len_c)
    lo_c = min(1200.0 / nyq, 0.45)
    hi_c = min(6000.0 / nyq, 0.95)
    if lo_c < hi_c:
        sos_c = butter(2, [lo_c, hi_c], btype="bandpass", output="sos")
        bp_c = sosfilt(sos_c, noise_c)
    else:
        bp_c = noise_c
    bp_c = bp_c / max(float(np.max(np.abs(bp_c))), 1e-8)
    k_clap = (0.30 * bp_c * np.exp(-t_c / tau_c)).astype(np.float32)

    for arr in (k_normal, k_whistle, k_finish, k_clap):
        arr.setflags(write=False)
    return k_normal, k_whistle, k_finish, k_clap


def _soft_limit_minus1_dbfs(x: np.ndarray) -> np.ndarray:
    """Apply smooth -1 dBFS tanh soft limiter (strictly bounded < 0.892 <= 0.99)."""
    out = np.asarray(x, dtype=np.float32) * np.float32(1.0 / _LIMIT_MINUS1_DBFS)
    np.tanh(out, out=out)
    out *= np.float32(_LIMIT_MINUS1_DBFS)
    return out


def _encode_pcm16_wav(samples: np.ndarray, sample_rate: int, n_channels: int) -> bytes:
    pcm16 = np.clip(np.round(samples * 32767.0), -32767, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(n_channels)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def render_keysound_wav(
    chart: EvalChart,
    original_waveform: np.ndarray | None = None,
    *,
    sample_rate: int = 48000,
    mix: Literal["keysound_only", "stereo_ab"] = "keysound_only",
) -> bytes:
    """Render deterministic 48 kHz 16-bit PCM WAV bytes (keysound_only mono or stereo_ab)."""
    if mix not in ("keysound_only", "stereo_ab"):
        raise ValueError(f"Unsupported mix mode {mix!r}; expected 'keysound_only' or 'stereo_ab'")
    if mix == "stereo_ab" and original_waveform is None:
        raise ValueError("mix='stereo_ab' requires original_waveform")

    sr = int(sample_rate)
    k_norm, k_whis, k_fin, k_clap = _build_keysound_kernels(sr)

    starts = np.asarray(chart.start_ms, dtype=np.float64)
    hs_arr = np.asarray(chart.hitsound, dtype=np.uint8)
    vol_arr = np.asarray(chart.volume, dtype=np.uint8)

    valid_mask = np.isfinite(starts) & (starts >= 0.0)
    starts = starts[valid_mask]
    hs_arr = hs_arr[valid_mask]
    vol_arr = vol_arr[valid_mask]

    if starts.size == 0:
        ks_buf = np.zeros(sr, dtype=np.float32)
    else:
        last_start_ms = float(np.max(starts))
        n_samples = max(1, int(round((last_start_ms + 500.0) * sr / 1000.0)))
        acc = np.zeros(n_samples, dtype=np.float32)
        sample_indices = np.rint(starts * (sr / 1000.0)).astype(np.int64)

        for idx_s, hs, vol in zip(sample_indices, hs_arr, vol_arr):
            i0 = int(idx_s)
            if i0 < 0 or i0 >= n_samples:
                continue
            # osu! volume==0 inherits active timing-point volume (100% default here)
            v_int = int(vol)
            v_scale = np.float32(1.0 if v_int <= 0 else min(1.0, float(v_int) / 100.0))
            hs_int = int(hs)

            # Additive hitsound layering: Normal always sounds + active Whistle/Finish/Clap additions
            end_n = min(n_samples, i0 + k_norm.size)
            acc[i0:end_n] += v_scale * k_norm[: end_n - i0]
            if hs_int & 2:
                end_w = min(n_samples, i0 + k_whis.size)
                acc[i0:end_w] += v_scale * k_whis[: end_w - i0]
            if hs_int & 4:
                end_f = min(n_samples, i0 + k_fin.size)
                acc[i0:end_f] += v_scale * k_fin[: end_f - i0]
            if hs_int & 8:
                end_c = min(n_samples, i0 + k_clap.size)
                acc[i0:end_c] += v_scale * k_clap[: end_c - i0]

        ks_buf = _soft_limit_minus1_dbfs(acc)

    if mix == "keysound_only":
        return _encode_pcm16_wav(ks_buf, sr, n_channels=1)

    # stereo_ab: L = original RMS-matched to -14 dBFS (+24 dB gain cap, rms < 1e-6 -> 0), R = keysound
    orig = np.asarray(original_waveform, dtype=np.float32).reshape(-1)
    orig_rms = compute_global_rms(orig)
    if orig_rms < 1e-6:
        orig_scaled = np.zeros_like(orig, dtype=np.float32)
    else:
        gain = min(_TARGET_RMS_LIN / orig_rms, _MAX_GAIN_LIN)
        orig_scaled = _soft_limit_minus1_dbfs(orig * np.float32(gain))

    n_out = max(int(orig_scaled.size), int(ks_buf.size))
    stereo = np.zeros((n_out, 2), dtype=np.float32)
    if orig_scaled.size > 0:
        stereo[: orig_scaled.size, 0] = orig_scaled
    if ks_buf.size > 0:
        stereo[: ks_buf.size, 1] = ks_buf
    return _encode_pcm16_wav(stereo.reshape(-1), sr, n_channels=2)


def render_keysound_to_file(
    chart: EvalChart,
    out_path: Path,
    original_waveform: np.ndarray | None = None,
    *,
    sample_rate: int = 48000,
    mix: Literal["keysound_only", "stereo_ab"] = "keysound_only",
) -> Path:
    """Render deterministic keysound WAV and atomically write to out_path."""
    wav_bytes = render_keysound_wav(
        chart,
        original_waveform=original_waveform,
        sample_rate=sample_rate,
        mix=mix,
    )
    return atomic_write_bytes(Path(out_path), wav_bytes)
