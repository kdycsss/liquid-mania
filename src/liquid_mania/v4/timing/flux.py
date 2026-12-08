"""Sample-rate-invariant 4-band Parseval spectral flux primitives for Liquid-Mania v4.

Pure NumPy + SciPy (zero PyTorch, torchaudio, beat_this, ncps, or v4.dataset).
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.fft import rfft as scipy_rfft
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks

FLUX_BANDS_HZ: tuple[tuple[float, float], ...] = (
    (30.0, 160.0),
    (160.0, 600.0),
    (600.0, 2500.0),
    (2500.0, 16000.0),
)

_BAND_WEIGHTS = np.array([0.35, 0.25, 0.25, 0.15], dtype=np.float32)
_WIN_MS: float = 20.0
_HOP_MS: float = 5.0
_RISING_EDGE_FRAC: float = 0.708
_LOCAL_MEAN_SEC: float = 0.150
_MACRO_RMS_SEC: float = 3.5
_REFRACTORY_SEC: float = 0.040
_CHUNK_SEC: float = 10.0


@dataclass(frozen=True)
class TimingFeatures:
    """Internal 5 ms multi-band onset & macro-energy feature bundle."""

    times_ms: np.ndarray
    fps: float
    win: int
    hop: int
    band_log_energy: np.ndarray
    band_flux: np.ndarray
    onset_env: np.ndarray
    onset_low: np.ndarray
    norm_frame_rms: np.ndarray
    macro_rms_db: np.ndarray
    peak_times_ms: np.ndarray
    peak_weights: np.ndarray


def _next_pow2(n: int) -> int:
    return 1 << (max(1, int(n)) - 1).bit_length()


def compute_4band_log_features_from_power(
    power: np.ndarray,
    freqs_hz: np.ndarray,
    *,
    prev_log_energy: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Parseval-equivalent 4-band log-energy and half-wave-rectified flux.

    Parameters
    ----------
    power:
        ``(T, F)`` float32/float64 coherent-gain Hann power
        ``|rfft(frame * win)|^2 / (sum(win) ** 2)``.
    freqs_hz:
        ``(F,)`` float64 FFT bin frequencies in Hz (``nyq = float(freqs_hz[-1])``).
    prev_log_energy:
        Optional ``(4,)`` float32 previous chunk's final ``band_log_energy`` for
        seamless chunk-boundary temporal differencing.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(band_log_energy, band_flux)``, each ``float32`` with shape ``(T, 4)``.
    """
    p = np.asarray(power)
    if p.dtype not in (np.float32, np.float64):
        p = p.astype(np.float64, copy=False)
    freqs = np.asarray(freqs_hz, dtype=np.float64)
    if p.ndim != 2 or freqs.ndim != 1 or p.shape[1] != freqs.shape[0]:
        raise ValueError(
            f"Incompatible shapes: power={p.shape}, freqs_hz={freqs.shape}"
        )

    n_frames = p.shape[0]
    if n_frames == 0:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0, 4), dtype=np.float32),
        )

    nyq = float(freqs[-1]) if freqs.size > 0 else 0.0
    is_sorted = freqs.size <= 1 or bool(np.all(freqs[1:] >= freqs[:-1]))
    e_bands = np.zeros((n_frames, 4), dtype=np.float64)
    for b_idx, (f_lo, f_hi) in enumerate(FLUX_BANDS_HZ):
        hi = min(f_hi, nyq)
        if is_sorted:
            k_lo = int(np.searchsorted(freqs, f_lo, side="left"))
            k_hi = int(np.searchsorted(freqs, hi, side="left"))
            if k_hi > k_lo:
                e_bands[:, b_idx] = (4.0 / 3.0) * np.sum(p[:, k_lo:k_hi], axis=1, dtype=np.float64)
        else:
            mask = (freqs >= f_lo) & (freqs < hi)
            if np.any(mask):
                e_bands[:, b_idx] = (4.0 / 3.0) * np.sum(p[:, mask], axis=1, dtype=np.float64)

    band_log_energy = np.log1p(100.0 * np.maximum(e_bands, 0.0)).astype(np.float32)
    band_flux = np.zeros((n_frames, 4), dtype=np.float32)
    if n_frames > 1:
        np.maximum(0.0, band_log_energy[1:] - band_log_energy[:-1], out=band_flux[1:])
    if prev_log_energy is not None:
        prev = np.asarray(prev_log_energy, dtype=np.float32).reshape(4)
        band_flux[0] = np.maximum(0.0, band_log_energy[0] - prev)

    return band_log_energy, band_flux


def _empty_timing_features(sample_rate: int) -> TimingFeatures:
    win = _next_pow2(int(round(_WIN_MS / 1000.0 * sample_rate)))
    hop = max(1, int(round(_HOP_MS / 1000.0 * sample_rate)))
    fps = float(sample_rate) / float(hop)
    return TimingFeatures(
        times_ms=np.zeros(0, dtype=np.float64),
        fps=fps,
        win=win,
        hop=hop,
        band_log_energy=np.zeros((0, 4), dtype=np.float32),
        band_flux=np.zeros((0, 4), dtype=np.float32),
        onset_env=np.zeros(0, dtype=np.float32),
        onset_low=np.zeros(0, dtype=np.float32),
        norm_frame_rms=np.zeros(0, dtype=np.float32),
        macro_rms_db=np.zeros(0, dtype=np.float32),
        peak_times_ms=np.zeros(0, dtype=np.float64),
        peak_weights=np.zeros(0, dtype=np.float32),
    )


def compute_global_rms(waveform: np.ndarray, *, block_size: int = 480_000) -> float:
    """Compute exact float64 RMS in bounded-RAM blocks (~3.8 MB peak)."""
    x = np.asarray(waveform)
    n = x.size
    if n == 0:
        return 0.0
    total_sq = 0.0
    step = max(1, int(block_size))
    for start in range(0, n, step):
        blk = np.asarray(x[start : start + step], dtype=np.float64)
        total_sq += float(np.dot(blk, blk))
    return math.sqrt(total_sq / float(n))


def extract_timing_features(
    waveform: np.ndarray,
    sample_rate: int,
    *,
    global_rms: float | None = None,
) -> TimingFeatures:
    """Run chunked 5 ms uncentered Hann STFT, 4-band flux, macro RMS, and peak picking (< 50 MB RAM)."""
    x = np.ascontiguousarray(waveform, dtype=np.float32)
    win = _next_pow2(int(round(_WIN_MS / 1000.0 * sample_rate)))
    hop = max(1, int(round(_HOP_MS / 1000.0 * sample_rate)))
    fps = float(sample_rate) / float(hop)

    if x.size < win:
        return _empty_timing_features(sample_rate)

    rms_val = compute_global_rms(x) if global_rms is None else float(global_rms)
    inv_rms = 1.0 / max(rms_val, 1e-6)

    n_frames = (x.size - win) // hop + 1
    hann = np.hanning(win).astype(np.float32)
    inv_hann_sum_sq = np.float32(1.0 / (float(np.sum(hann.astype(np.float64))) ** 2))
    # Fold 1/global_rms into Hann window so zero full-track x_norm copy is allocated!
    hann_scaled = (hann * np.float32(inv_rms)).astype(np.float32)
    freqs_hz = np.fft.rfftfreq(win, d=1.0 / float(sample_rate))

    norm_frame_rms = np.empty(n_frames, dtype=np.float32)
    band_log_energy = np.empty((n_frames, 4), dtype=np.float32)
    band_flux = np.empty((n_frames, 4), dtype=np.float32)

    chunk_frames = max(1, int(round(_CHUNK_SEC * fps)))
    carry: np.ndarray | None = None
    stride_bytes = x.strides[0]

    for start_f in range(0, n_frames, chunk_frames):
        end_f = min(n_frames, start_f + chunk_frames)
        n_c = end_f - start_f
        start_sample = start_f * hop
        end_sample = (end_f - 1) * hop + win
        sub = x[start_sample:end_sample]

        # Per-chunk float64 prefix-sum unwindowed frame RMS (~3.8 MB transient peak)
        cs_sq = np.empty(sub.size + 1, dtype=np.float64)
        cs_sq[0] = 0.0
        sub64 = sub.astype(np.float64)
        np.cumsum(sub64 * sub64, out=cs_sq[1:])
        rel_starts = np.arange(n_c, dtype=np.int64) * hop
        frame_mean_sq = np.maximum(0.0, (cs_sq[rel_starts + win] - cs_sq[rel_starts]) / float(win))
        norm_frame_rms[start_f:end_f] = (np.sqrt(frame_mean_sq) * inv_rms).astype(np.float32)

        frames = np.lib.stride_tricks.as_strided(
            sub,
            shape=(n_c, win),
            strides=(stride_bytes * hop, stride_bytes),
        )
        # Native float32 pocketfft rfft (2.5-3x faster than np.fft.rfft float64 upcast)
        spec = scipy_rfft(frames * hann_scaled[None, :], axis=1)
        power = (spec.real * spec.real + spec.imag * spec.imag) * inv_hann_sum_sq
        c_log_e, c_flux = compute_4band_log_features_from_power(
            power,
            freqs_hz,
            prev_log_energy=carry,
        )
        band_log_energy[start_f:end_f] = c_log_e
        band_flux[start_f:end_f] = c_flux
        carry = c_log_e[-1]

    # 3.5 s linear-energy macro RMS envelope (active-beat gate)
    macro_win = max(1, int(round(_MACRO_RMS_SEC * fps)))
    macro_rms_sq = uniform_filter1d(
        norm_frame_rms.astype(np.float64) ** 2,
        size=macro_win,
        mode="nearest",
    )
    macro_rms_db = (10.0 * np.log10(np.maximum(macro_rms_sq, 1e-12))).astype(np.float32)

    # Impulse-calibrated rising-edge frame timestamps
    times_ms = (
        (np.arange(n_frames, dtype=np.float64) * float(hop) + _RISING_EDGE_FRAC * float(win))
        / float(sample_rate)
        * 1000.0
    )

    onset_low = band_flux[:, 0].copy()
    # Dead-band-safe active positive-flux P95 per-band equalization (preserving mean scale,
    # never boosting sub-bass b0 above 1.0 so low-freq window smear cannot delay crisp clicks):
    # computing P95 over positive-flux frames (> 0.02) captures true per-band transient peaks
    # even for wide low-freq swells and sparse drums, preventing delayed sub-bass tails from
    # hijacking beat phase.
    active_mask = macro_rms_db > -30.0
    ref_flux = band_flux[active_mask] if np.any(active_mask) else band_flux
    band_p95 = np.zeros(4, dtype=np.float64)
    for b_idx in range(4):
        pos = ref_flux[:, b_idx]
        pos = pos[pos > 0.02]
        if pos.size >= 4:
            band_p95[b_idx] = float(np.percentile(pos, 95))
    max_p95 = float(np.max(band_p95))
    if max_p95 >= 0.05:
        scale = np.maximum(band_p95, 0.15 * max_p95)
        band_gain = (float(np.mean(scale)) / scale).astype(np.float64)
        band_gain[0] = min(band_gain[0], 1.0)
        o_raw = (band_flux.astype(np.float64) @ (band_gain * _BAND_WEIGHTS.astype(np.float64))).astype(
            np.float32
        )
    else:
        o_raw = band_flux @ _BAND_WEIGHTS
    loc_win = max(1, int(round(_LOCAL_MEAN_SEC * fps)))
    local_mean = uniform_filter1d(o_raw.astype(np.float64), size=loc_win, mode="nearest")
    onset_env = np.maximum(0.0, o_raw.astype(np.float64) - local_mean).astype(np.float32)

    raw_peaks, _ = find_peaks(onset_env)
    if raw_peaks.size == 0:
        peak_times_ms = np.zeros(0, dtype=np.float64)
        peak_weights = np.zeros(0, dtype=np.float32)
    else:
        o_local_max = onset_env[raw_peaks]
        med = float(np.median(onset_env))
        mad = float(np.median(np.abs(onset_env - med)))
        thr = max(
            med + 1.5 * 1.4826 * mad,
            0.15 * float(np.percentile(o_local_max, 95)),
            0.05,
        )
        dist_frames = max(1, int(round(_REFRACTORY_SEC * fps)))
        pk_idx, _ = find_peaks(onset_env, height=thr, distance=dist_frames)

        if pk_idx.size == 0:
            peak_times_ms = np.zeros(0, dtype=np.float64)
            peak_weights = np.zeros(0, dtype=np.float32)
        else:
            ms_per_frame = 1000.0 / fps
            peak_times = times_ms[pk_idx].copy()
            # Vectorized 3-point parabolic sub-frame refinement on interior peaks
            interior = (pk_idx > 0) & (pk_idx < n_frames - 1)
            if np.any(interior):
                idx_i = pk_idx[interior]
                y0 = onset_env[idx_i - 1].astype(np.float64)
                y1 = onset_env[idx_i].astype(np.float64)
                y2 = onset_env[idx_i + 1].astype(np.float64)
                denom = y0 - 2.0 * y1 + y2
                safe = np.abs(denom) > 1e-12
                delta = np.zeros_like(denom)
                delta[safe] = np.clip(0.5 * (y0[safe] - y2[safe]) / denom[safe], -0.5, 0.5)
                peak_times[interior] += delta * ms_per_frame
            peak_times_ms = peak_times
            peak_weights = onset_env[pk_idx].astype(np.float32, copy=True)

    return TimingFeatures(
        times_ms=times_ms,
        fps=fps,
        win=win,
        hop=hop,
        band_log_energy=band_log_energy,
        band_flux=band_flux,
        onset_env=onset_env,
        onset_low=onset_low,
        norm_frame_rms=norm_frame_rms,
        macro_rms_db=macro_rms_db,
        peak_times_ms=peak_times_ms,
        peak_weights=peak_weights,
    )
