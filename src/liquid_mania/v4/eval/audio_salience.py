"""Pure in-memory DSP onset salience, brickwall-safe activity mask, and skeleton peak extractor.

100% pure in-memory DSP: zero Parquet, disk I/O, CLI, torch, ncps, or beat_this dependencies.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import find_peaks

from liquid_mania.v4.audio_ssm import SharedSpectralFeatures, extract_shared_100hz_features
from liquid_mania.v4.eval.schema import AudioSalience

SALIENCE_BAND_WEIGHTS = np.array([0.35, 0.25, 0.25, 0.15], dtype=np.float32)
PEAK_RISING_EDGE_SHIFT_MS: float = 5.2  # Calibrated on sub-frame impulses/clicks/kicks (< 1.0 ms mean err)
_ACTIVE_MEDIAN_FRAMES: int = 51  # 500 ms odd smoothing kernel at 100 Hz
_REFRACTORY_MS: float = 30.0


def compute_stem_10hz_rms_db(waveform_1d: np.ndarray, sample_rate: int = 48000) -> np.ndarray:
    """Compute vectorized 10 Hz (100 ms hop) RMS envelope in dBFS (-120 dBFS floor)."""
    arr = np.asarray(waveform_1d, dtype=np.float32)
    hop = max(1, int(round(float(sample_rate) / 10.0)))
    n_frames = int(arr.size) // hop
    if n_frames <= 0:
        return np.zeros(0, dtype=np.float32)
    blk = arr[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(blk * blk, axis=1, dtype=np.float64) + 1e-12)
    return (20.0 * np.log10(np.maximum(rms, 1e-6))).astype(np.float32)


def attach_stem_envelopes_to_salience(
    sal: AudioSalience,
    drums_waveform: np.ndarray,
    bass_waveform: np.ndarray,
    sample_rate: int = 48000,
) -> AudioSalience:
    """Attach lightweight 10 Hz D1 drums/bass RMS dBFS envelopes to an existing AudioSalience."""
    return replace(
        sal,
        drums_rms_db_10hz=compute_stem_10hz_rms_db(drums_waveform, sample_rate=sample_rate),
        bass_rms_db_10hz=compute_stem_10hz_rms_db(bass_waveform, sample_rate=sample_rate),
    )


def compute_audio_salience(
    waveform: np.ndarray | None = None,
    sample_rate: int = 48000,
    *,
    spectral: SharedSpectralFeatures | None = None,
) -> AudioSalience:
    """Compute brickwall-safe AudioSalience from 1D mix or 5-ch D1 waveform / shared spectral bundle."""
    if waveform is None and spectral is None:
        raise ValueError("compute_audio_salience requires either waveform or precomputed spectral")

    drums_10hz: np.ndarray | None = None
    bass_10hz: np.ndarray | None = None
    mix_wav = waveform
    if waveform is not None:
        raw = np.asarray(waveform, dtype=np.float32)
        if raw.ndim == 2 and raw.shape[0] >= 3:
            mix_wav = raw[0]
            drums_10hz = compute_stem_10hz_rms_db(raw[1], sample_rate=sample_rate)
            bass_10hz = compute_stem_10hz_rms_db(raw[2], sample_rate=sample_rate)

    spec = spectral if spectral is not None else extract_shared_100hz_features(mix_wav, sample_rate=sample_rate)
    n_frames = int(spec.times_ms.size)
    if n_frames == 0:
        return AudioSalience(
            times_ms=np.zeros(0, dtype=np.float64),
            band_flux=np.zeros((0, 4), dtype=np.float32),
            salience=np.zeros(0, dtype=np.float32),
            frame_rms_db=np.zeros(0, dtype=np.float32),
            active_mask=np.zeros(0, dtype=bool),
            peak_times_ms=np.zeros(0, dtype=np.float64),
            skeleton_times_ms=np.zeros(0, dtype=np.float64),
            melody_pitch_hz=np.zeros(0, dtype=np.float32),
        )

    times_ms = spec.times_ms.astype(np.float64, copy=False)
    frame_rms_db = spec.frame_rms_db.astype(np.float32, copy=False)
    melody_pitch_hz = spec.melody_pitch_hz.astype(np.float32, copy=False)

    # 1) Brickwall-safe active_mask: P90(rms_db > -70) - 18 dB floored at -50 dBFS, 500 ms median smooth
    nonzero_rms = frame_rms_db[frame_rms_db > -70.0]
    if nonzero_rms.size == 0:
        active_mask = np.zeros(n_frames, dtype=bool)
    else:
        thresh_db = max(float(np.percentile(nonzero_rms, 90)) - 18.0, -50.0)
        raw_active = (frame_rms_db > thresh_db).astype(np.uint8)
        smooth_k = min(_ACTIVE_MEDIAN_FRAMES, n_frames if (n_frames % 2 == 1) else max(1, n_frames - 1))
        if smooth_k >= 3:
            active_mask = median_filter(raw_active, size=smooth_k, mode="nearest").astype(bool)
        else:
            active_mask = raw_active.astype(bool)

    # 2) Dead-band-safe P95 normalization per flux band
    ref_flux = spec.band_flux_4[active_mask] if np.any(active_mask) else spec.band_flux_4
    p95 = np.percentile(ref_flux, 95, axis=0).astype(np.float64)
    max_p95 = float(np.max(p95)) if p95.size > 0 else 0.0
    scale = np.maximum(np.maximum(p95, 0.15 * max_p95), 0.02)
    band_flux = (spec.band_flux_4.astype(np.float64) / scale[None, :]).astype(np.float32)
    salience = (band_flux @ SALIENCE_BAND_WEIGHTS).astype(np.float32)

    # 3) Salience peak picking (30 ms refractory) + frame_rms_db > -65 dBFS post-filter + parabolic + shift
    dt_ms = float(times_ms[1] - times_ms[0]) if n_frames > 1 else 10.0
    distance = max(1, int(round(_REFRACTORY_MS / max(dt_ms, 1e-6))))
    raw_peaks, _ = find_peaks(salience, distance=distance)
    p95_raw_max = float(np.percentile(salience[raw_peaks], 95)) if raw_peaks.size > 0 else 0.0

    med = float(np.median(salience))
    mad = float(np.median(np.abs(salience - med)))
    height_thr = max(med + 2.0 * 1.4826 * mad, 0.10 * p95_raw_max, 1e-6)

    peaks, _ = find_peaks(salience, height=height_thr, distance=distance)
    if peaks.size > 0:
        peaks = peaks[frame_rms_db[peaks] > -65.0]

    if peaks.size == 0:
        peak_times_ms = np.zeros(0, dtype=np.float64)
        skeleton_times_ms = np.zeros(0, dtype=np.float64)
    else:
        refined = np.empty(peaks.size, dtype=np.float64)
        for i, k in enumerate(peaks):
            ki = int(k)
            delta = 0.0
            if 0 < ki < n_frames - 1:
                y_l = float(salience[ki - 1])
                y_c = float(salience[ki])
                y_r = float(salience[ki + 1])
                denom = y_l - 2.0 * y_c + y_r
                if denom < -1e-12:
                    delta = float(np.clip(0.5 * (y_l - y_r) / denom, -0.5, 0.5))
            refined[i] = float(times_ms[ki]) + delta * dt_ms + PEAK_RISING_EDGE_SHIFT_MS

        peak_times_ms = refined
        active_peak_sel = active_mask[peaks]
        if np.any(active_peak_sel):
            act_peaks = peaks[active_peak_sel]
            act_times = peak_times_ms[active_peak_sel]
            act_sal = salience[act_peaks]
            skel_thr = float(np.percentile(act_sal, 75))
            skeleton_times_ms = act_times[act_sal >= skel_thr].astype(np.float64, copy=True)
        else:
            skeleton_times_ms = np.zeros(0, dtype=np.float64)

    return AudioSalience(
        times_ms=times_ms,
        band_flux=band_flux,
        salience=salience,
        frame_rms_db=frame_rms_db,
        active_mask=active_mask,
        peak_times_ms=peak_times_ms,
        skeleton_times_ms=skeleton_times_ms,
        melody_pitch_hz=melody_pitch_hz,
        drums_rms_db_10hz=drums_10hz,
        bass_rms_db_10hz=bass_10hz,
    )
