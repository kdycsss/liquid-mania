"""Stage-1 chunked strictly causal cochlear asynchronous event frontend for Liquid-Mania v4.

Frozen, deterministic, BeatGrid-independent offline CPU DSP (< 100 MB per overlap-save chunk,
< 1 GB host RAM, 0 MB VRAM, < 0.5 s per 3-minute 48 kHz mono track).

Reuses ONLY allowlisted Wave-1/Wave-2 pure-DSP primitives:
  - ``liquid_mania.v4.timing.flux.compute_global_rms``
  - ``liquid_mania.v4.audio_ssm.build_semitone_filterbank``

Zero PyTorch, ncps, beat_this, torchaudio, v4.eval, or legacy protocol/data/training imports.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import json
import math
import os
from typing import Any, Literal

import numpy as np
from scipy.fft import fftfreq, ifft, irfft, rfft, rfftfreq
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.signal import bilinear_zpk, butter, find_peaks, lfilter, sosfilt, sosfreqz, zpk2sos

from liquid_mania.v4.audio_ssm import build_semitone_filterbank
from liquid_mania.v4.timing.flux import compute_global_rms

# ---------------------------------------------------------------------------
# Locked Stage-1 DSP Contract Constants (SPEC-liquid-v4-model.md §3.1)
# ---------------------------------------------------------------------------

CANONICAL_SAMPLE_RATE: int = 48000
N_ERB_BANDS: int = 64
N_CHROMA_BANDS: int = 24
ACOUSTIC_DIM_D0: int = 216
ACOUSTIC_DIM_D1: int = 344
ACOUSTIC_DIM_D0_V42: int = 220
ACOUSTIC_DIM_D1_V42: int = 354
ACOUSTIC_DIM_D0_V43: int = 232
ACOUSTIC_DIM_D1_V43: int = 366
ACOUSTIC_DIM_D0_V44_STAGE1: int = 221
ACOUSTIC_DIM_D1_V44_STAGE1: int = 429
ACOUSTIC_DIM_D0_V44: int = 233  # 221 Stage-1 + 12 dynamic SongFormer
ACOUSTIC_DIM_D1_V44: int = 441  # 429 Stage-1 + 12 dynamic SongFormer
FRONTEND_VERSIONS: tuple[str, ...] = ("v4.0", "v4.2", "v4.3", "v4.4")

# Locked v4.4 Stage-1 channel slice map (SPEC-v4_4 Rev 3 §3.2)
V44_D1_CHANNEL_SLICES: dict[str, slice] = {
    "mix_fast": slice(0, 64),
    "mix_harm": slice(64, 128),
    "mix_slope": slice(128, 192),
    "mix_chroma": slice(192, 216),
    "drums": slice(216, 264),
    "drums_fast": slice(216, 232),
    "drums_harm": slice(232, 248),
    "drums_slope": slice(248, 264),
    "bass": slice(264, 312),
    "bass_fast": slice(264, 280),
    "bass_harm": slice(280, 296),
    "bass_slope": slice(296, 312),
    "vocals": slice(312, 360),
    "vocals_fast": slice(312, 328),
    "vocals_harm": slice(328, 344),
    "vocals_slope": slice(344, 360),
    "other": slice(360, 408),
    "other_fast": slice(360, 376),
    "other_harm": slice(376, 392),
    "other_slope": slice(392, 408),
    "macro_v42": slice(408, 418),
    "macro_mix": slice(408, 412),
    "macro_stems": slice(412, 418),
    "drums_3band": slice(418, 424),
    "drums_kick_env": slice(418, 419),
    "drums_kick_slope": slice(419, 420),
    "drums_snare_env": slice(420, 421),
    "drums_snare_slope": slice(421, 422),
    "drums_hat_env": slice(422, 423),
    "drums_hat_slope": slice(423, 424),
    "subframe_peak_offset": slice(424, 429),
    "peak_offset_mix": slice(424, 425),
    "peak_offset_drums": slice(425, 426),
    "peak_offset_bass": slice(426, 427),
    "peak_offset_vocals": slice(427, 428),
    "peak_offset_other": slice(428, 429),
}

V44_D0_CHANNEL_SLICES: dict[str, slice] = {
    "mix_fast": slice(0, 64),
    "mix_harm": slice(64, 128),
    "mix_slope": slice(128, 192),
    "mix_chroma": slice(192, 216),
    "macro_mix": slice(216, 220),
    "macro_v42": slice(216, 220),
    "subframe_peak_offset": slice(220, 221),
    "peak_offset_mix": slice(220, 221),
}

V44_CHANNEL_SLICES: dict[str, slice] = V44_D1_CHANNEL_SLICES


def get_v44_channel_map(demucs_variant: Literal["D0", "D1"] = "D1") -> dict[str, slice]:
    """Return a fresh copy of the locked v4.4 Stage-1 channel slice map for ``D0`` or ``D1``."""
    if demucs_variant == "D1":
        return dict(V44_D1_CHANNEL_SLICES)
    if demucs_variant == "D0":
        return dict(V44_D0_CHANNEL_SLICES)
    raise ValueError(f"Unsupported demucs_variant={demucs_variant!r}; expected 'D0' or 'D1'")
M_MAX_ASYNC: int = 24000
M_MAX_A3: int = 42000
TAU_MAX_HEARTBEAT_MS: float = 60.0
STEM_CHANNEL_ORDER: tuple[str, ...] = ("mix", "drums", "bass", "vocals", "other")

_FRONTEND_VERSION: str = "v4.0"
_TARGET_RMS_DBFS: float = -14.0
_MAX_NORM_GAIN_DB: float = 24.0
_RMS_EPS: float = 1e-6

# Overlap-save block geometry @ 48 kHz: 2.0 s valid hop + 250 ms discarded margins each side
_STRIDE_2KHZ: int = 24  # 48000 / 24 = 2000 Hz (0.5 ms step)
_FS_2KHZ: float = 2000.0
_CHUNK_VALID_SAMPLES: int = 96_000  # 2.0 s -> 4,000 samples @ 2 kHz
_CHUNK_PAD_SAMPLES: int = 12_000  # 250 ms left/right discarded margins
_CHUNK_TOTAL_SAMPLES: int = _CHUNK_VALID_SAMPLES + 2 * _CHUNK_PAD_SAMPLES  # 120,000 (24 * 5000)
_CHUNK_VALID_2KHZ: int = _CHUNK_VALID_SAMPLES // _STRIDE_2KHZ  # 4,000
_CHUNK_PAD_2KHZ: int = _CHUNK_PAD_SAMPLES // _STRIDE_2KHZ  # 500
_CHUNK_TOTAL_2KHZ: int = _CHUNK_TOTAL_SAMPLES // _STRIDE_2KHZ  # 5,000

# Baseband-decimated exact complex Gammatone FFT lengths dividing 120,000 and multiple of 5,000
_BASEBAND_M_OPTIONS: tuple[int, ...] = (5000, 10000, 15000, 20000)
_BASEBAND_BW_MULT: float = 6.0

# 100 Hz n_fft=8192 semitone chroma parameters (exact 4x decimated 12 kHz <-> 48 kHz df=5.859375 Hz)
_CHROMA_WIN: int = 4096
_CHROMA_NFFT: int = 8192
_CHROMA_HOP: int = 480  # 10.0 ms @ 48 kHz
_CHROMA_CHUNK_FRAMES: int = 256
_CHROMA_DECIM_4X: int = 4
_CHROMA_12K_TOT: int = _CHUNK_TOTAL_SAMPLES // _CHROMA_DECIM_4X  # 30,000
_CHROMA_12K_PAD: int = _CHUNK_PAD_SAMPLES // _CHROMA_DECIM_4X  # 3,000
_CHROMA_12K_WIN: int = _CHROMA_WIN // _CHROMA_DECIM_4X  # 1,024
_CHROMA_12K_NFFT: int = _CHROMA_NFFT // _CHROMA_DECIM_4X  # 2,048
_CHROMA_12K_HOP: int = _CHROMA_HOP // _CHROMA_DECIM_4X  # 120
_CHROMA_FRAMES_PER_CHUNK: int = _CHUNK_VALID_SAMPLES // _CHROMA_HOP  # 200

# 250 Hz (4 ms) exact decimation factor for sigma_harm=32 ms Gaussian smoothing
_HARM_DECIM: int = 8


# ---------------------------------------------------------------------------
# Public Configuration & Output Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CochlearFrontendConfig:
    """Configuration for Stage-1 frozen offline cochlear frontend."""

    sample_rate: int = CANONICAL_SAMPLE_RATE
    trigger_variant: Literal["A1", "A2", "A3"] = "A2"
    demucs_variant: Literal["D0", "D1"] = "D0"
    theta_trig: float = 0.25
    theta_pitch: float = 0.35
    m_max: int = M_MAX_ASYNC
    m_max_a3: int = M_MAX_A3
    tau_max_ms: float = TAU_MAX_HEARTBEAT_MS
    gamma: float = 100.0
    n_erb_bands: int = N_ERB_BANDS
    f_min_hz: float = 30.0
    f_max_hz: float = 18000.0
    sigma_harm_ms: float = 32.0
    tau_ref_ema_ms: float = 30.0
    tau_chroma_ema_ms: float = 50.0
    refractory_samples_2khz: int = 3
    slope_lag_ms: float = 2.0
    frontend_version: Literal["v4.0", "v4.2", "v4.3", "v4.4"] = "v4.0"
    # v4.4 Pillar B DSP parameters (ignored by v4.0/v4.2/v4.3 and excluded from their cache hashes)
    slope_body_lag_ms: float = 6.0
    slope_body_weight: float = 0.85
    stem_active_dbfs: float = -45.0
    stem_std_floor_ratio: float = 0.15
    stem_std_floor_min: float = 0.06
    drum_kick_lo_hz: float = 20.0
    drum_kick_hi_hz: float = 160.0
    drum_kick_punch_lo_hz: float = 90.0
    drum_kick_punch_hi_hz: float = 180.0
    drum_kick_punch_blend: float = 0.28
    drum_snare_lo_hz: float = 340.0
    drum_snare_hi_hz: float = 2800.0
    drum_snare_wire_lo_hz: float = 750.0
    drum_hat_hi_hz: float = 16000.0
    drum_crossover_order: int = 4
    drum_kick_gamma: float = 7.5
    drum_snare_gamma: float = 8.0
    drum_hat_gamma: float = 8.0
    drum_kick_cancel_ratio_lo: float = 2.35
    drum_kick_cancel_ratio_span: float = 0.45
    drum_kick_cancel_wire_hi: float = 1.6
    drum_kick_cancel_wire_span: float = 0.6
    drum_kick_cancel_alpha: float = 0.42
    drum_kick_cancel_bridge_mult: float = 2.1
    drum_superflux_kick_weight: float = 0.0
    drum_superflux_snare_weight: float = 0.70
    harmonic_other_smooth_ms: float = 0.5
    harmonic_vocal_smooth_ms: float = 0.9
    harmonic_superflux_weight: float = 0.20
    vocal_p95_margin_db: float = 22.0
    vocal_erb_narrowband_offset_db: float = 10.0
    peak_offset_gate_lo: float = 0.15
    peak_offset_gate_hi: float = 0.35

    def __post_init__(self) -> None:
        if int(self.sample_rate) != CANONICAL_SAMPLE_RATE:
            raise ValueError(
                f"Stage-1 cochlear frontend requires canonical {CANONICAL_SAMPLE_RATE} Hz, "
                f"got {self.sample_rate}"
            )
        if self.trigger_variant not in ("A1", "A2", "A3"):
            raise ValueError(f"Unsupported trigger_variant={self.trigger_variant!r}")
        if self.demucs_variant not in ("D0", "D1"):
            raise ValueError(f"Unsupported demucs_variant={self.demucs_variant!r}")
        if self.frontend_version not in FRONTEND_VERSIONS:
            raise ValueError(f"Unsupported frontend_version={self.frontend_version!r}")
        if self.theta_trig <= 0.0 or self.theta_pitch <= 0.0:
            raise ValueError("theta_trig and theta_pitch must be > 0")
        if self.m_max < 2 or self.m_max_a3 < 2:
            raise ValueError("m_max and m_max_a3 must be >= 2")
        if self.tau_max_ms <= 0.0:
            raise ValueError("tau_max_ms must be > 0")
        if self.n_erb_bands != N_ERB_BANDS:
            raise ValueError(f"Only n_erb_bands={N_ERB_BANDS} is supported, got {self.n_erb_bands}")
        if self.slope_body_lag_ms < 0.0 or self.slope_body_weight < 0.0:
            raise ValueError("slope_body_lag_ms and slope_body_weight must be >= 0")
        if self.stem_std_floor_ratio < 0.0 or self.stem_std_floor_min <= 0.0:
            raise ValueError("stem_std_floor_ratio must be >= 0 and stem_std_floor_min > 0")
        if not (
            0.0
            < self.drum_kick_lo_hz
            < self.drum_kick_hi_hz
            <= self.drum_snare_lo_hz
            < self.drum_snare_hi_hz
            < self.drum_hat_hi_hz
            < 0.5 * float(self.sample_rate)
        ):
            raise ValueError(
                "Drum 3-band crossover frequencies must satisfy "
                "0 < kick_lo < kick_hi <= snare_lo < snare_hi < hat_hi < Nyquist"
            )
        if int(self.drum_crossover_order) < 1:
            raise ValueError(f"drum_crossover_order must be >= 1, got {self.drum_crossover_order}")
        if self.drum_kick_gamma <= 0.0 or self.drum_snare_gamma <= 0.0 or self.drum_hat_gamma <= 0.0:
            raise ValueError("drum_kick_gamma, drum_snare_gamma, and drum_hat_gamma must be > 0")
        if self.harmonic_other_smooth_ms < 0.0 or self.harmonic_vocal_smooth_ms < 0.0:
            raise ValueError("harmonic_other_smooth_ms and harmonic_vocal_smooth_ms must be >= 0")
        if not (0.0 <= self.drum_superflux_kick_weight <= 1.0 and 0.0 <= self.drum_superflux_snare_weight <= 1.0 and 0.0 <= self.harmonic_superflux_weight <= 1.0):
            raise ValueError("SuperFlux weights must be in [0.0, 1.0]")
        if self.peak_offset_gate_lo < 0.0 or self.peak_offset_gate_hi <= self.peak_offset_gate_lo:
            raise ValueError("peak_offset_gate_lo/hi must satisfy 0 <= gate_lo < gate_hi")

    @property
    def acoustic_dim(self) -> int:
        # Stage-1 offline cochlear DSP dim: v4.3 reuses exact v4.2 Stage-1 caches (220/354);
        # v4.4 produces 221 (D0) / 429 (D1) Stage-1 dims (+12 SongFormer appended in Stage-2 = 233/441).
        if self.frontend_version == "v4.4":
            return ACOUSTIC_DIM_D0_V44_STAGE1 if self.demucs_variant == "D0" else ACOUSTIC_DIM_D1_V44_STAGE1
        if self.frontend_version in ("v4.2", "v4.3"):
            return ACOUSTIC_DIM_D0_V42 if self.demucs_variant == "D0" else ACOUSTIC_DIM_D1_V42
        return ACOUSTIC_DIM_D0 if self.demucs_variant == "D0" else ACOUSTIC_DIM_D1

    def cfg_hash(self) -> str:
        return frontend_cfg_hash(self)


_LEGACY_CFG_HASH_KEYS: tuple[str, ...] = (
    "sample_rate",
    "trigger_variant",
    "demucs_variant",
    "theta_trig",
    "theta_pitch",
    "m_max",
    "m_max_a3",
    "tau_max_ms",
    "gamma",
    "n_erb_bands",
    "f_min_hz",
    "f_max_hz",
    "sigma_harm_ms",
    "tau_ref_ema_ms",
    "tau_chroma_ema_ms",
    "refractory_samples_2khz",
    "slope_lag_ms",
    "frontend_version",
)


@dataclass(frozen=True)
class CochlearFrontendOutput:
    """Deterministic BeatGrid-independent Stage-1 acoustic event stream."""

    times_ms: np.ndarray  # (L,) float64, strictly increasing, [0.0, ..., duration_ms + 1.0]
    acoustic_u: np.ndarray  # (L, 216 | 344) float32
    duration_ms: float
    trigger_variant: Literal["A1", "A2", "A3"]
    demucs_variant: Literal["D0", "D1"]
    n_triggered_peaks: int
    n_heartbeats: int
    cfg_hash: str


def frontend_cfg_hash(
    config: CochlearFrontendConfig | Any | None = None,
    **overrides: Any,
) -> str:
    """Compute a stable 16-char SHA-256 hex digest for Stage-1 cache keying.

    Accepts either a ``CochlearFrontendConfig``, any duck-typed config object
    (such as ``V4ModelConfig``), or explicit keyword arguments.
    """
    base = CochlearFrontendConfig()
    fields = asdict(base)
    if config is not None:
        if isinstance(config, CochlearFrontendConfig):
            fields = asdict(config)
        elif isinstance(config, dict):
            for k in fields:
                if k in config and config[k] is not None:
                    fields[k] = config[k]
        else:
            for k in fields:
                if hasattr(config, k):
                    val = getattr(config, k)
                    if val is not None:
                        fields[k] = val
    for k, v in overrides.items():
        if k in fields and v is not None:
            fields[k] = v

    # Validate merged config to guarantee canonical field types and invariants
    cfg = CochlearFrontendConfig(**fields)
    full_payload = asdict(cfg)
    if cfg.frontend_version in ("v4.0", "v4.2", "v4.3"):
        # Preserve bit-identical cache keys for v4.0, v4.2, and v4.3 Stage-1 caches
        payload = {k: full_payload[k] for k in _LEGACY_CFG_HASH_KEYS}
        if cfg.frontend_version == "v4.0":
            payload["frontend_version"] = _FRONTEND_VERSION
        elif cfg.frontend_version == "v4.3":
            # v4.3 reuses exact v4.2 Stage-1 offline cochlear caches (zero rebuild!)
            payload["frontend_version"] = "v4.2"
    else:
        payload = full_payload
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Glasberg-Moore ERB & Strictly Causal 4th-Order Complex Gammatone Math
# ---------------------------------------------------------------------------


def _hz_to_erb_rate(f_hz: float | np.ndarray) -> np.ndarray:
    return 21.4 * np.log10(4.37 * np.asarray(f_hz, dtype=np.float64) / 1000.0 + 1.0)


def _erb_rate_to_hz(erb_rate: float | np.ndarray) -> np.ndarray:
    return (1000.0 / 4.37) * (np.power(10.0, np.asarray(erb_rate, dtype=np.float64) / 21.4) - 1.0)


def erb_center_frequencies(
    n_bands: int = N_ERB_BANDS,
    f_min_hz: float = 30.0,
    f_max_hz: float = 18000.0,
) -> np.ndarray:
    """Return ``(n_bands,)`` float64 Glasberg-Moore ERB-rate-spaced center frequencies in Hz."""
    if n_bands < 2:
        raise ValueError(f"n_bands must be >= 2, got {n_bands}")
    if f_min_hz <= 0.0 or f_max_hz <= f_min_hz:
        raise ValueError(f"Invalid frequency bounds: f_min_hz={f_min_hz}, f_max_hz={f_max_hz}")
    erb_pts = np.linspace(float(_hz_to_erb_rate(f_min_hz)), float(_hz_to_erb_rate(f_max_hz)), int(n_bands))
    return _erb_rate_to_hz(erb_pts).astype(np.float64, copy=False)


def gammatone_bandwidth_hz(fc_hz: np.ndarray) -> np.ndarray:
    """Return 4th-order Glasberg-Moore Gammatone bandwidth ``b(f_c)`` in Hz."""
    fc = np.asarray(fc_hz, dtype=np.float64)
    return 1.019 * 24.7 * (4.37 * fc / 1000.0 + 1.0)


def gammatone_peak_delay_sec(fc_hz: np.ndarray) -> np.ndarray:
    """Return exact closed-form 4th-order causal Gammatone peak delay ``3 / (2*pi*b(f_c))`` in seconds."""
    bw = gammatone_bandwidth_hz(fc_hz)
    return 3.0 / (2.0 * np.pi * bw)


def compute_loudness_norm_gain(
    mix_waveform: np.ndarray,
    *,
    target_dbfs: float = _TARGET_RMS_DBFS,
    max_gain_db: float = _MAX_NORM_GAIN_DB,
    eps: float = _RMS_EPS,
) -> float:
    """Compute scalar gain normalizing mix RMS to ``-14 dBFS`` with ``+24 dB`` silence gain cap."""
    rms = compute_global_rms(mix_waveform)
    if rms <= 0.0:
        return 0.0
    target_lin = 10.0 ** (float(target_dbfs) / 20.0)
    max_gain_lin = 10.0 ** (float(max_gain_db) / 20.0)
    return float(min(target_lin / max(rms, float(eps)), max_gain_lin))


@lru_cache(maxsize=4)
def _a_weighting_sos(sample_rate: int) -> np.ndarray:
    """Exact IEC 61672-1 digital A-weighting SOS filter normalized to 0.0 dB at 1 kHz."""
    f1, f2, f3, f4 = 20.598997, 107.65265, 737.86223, 12194.217
    w1, w2, w3, w4 = (2.0 * math.pi * f for f in (f1, f2, f3, f4))
    z_a = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    p_a = np.array([-w1, -w1, -w2, -w3, -w4, -w4], dtype=np.float64)
    k_a = w4 * w4
    z_d, p_d, k_d = bilinear_zpk(z_a, p_a, k_a, fs=float(sample_rate))
    sos = zpk2sos(z_d, p_d, k_d)
    _, h_1k = sosfreqz(sos, worN=[1000.0], fs=float(sample_rate))
    gain_1k = max(float(abs(h_1k[0])), 1e-12)
    sos[0, :3] /= gain_1k
    return np.ascontiguousarray(sos, dtype=np.float64)


@lru_cache(maxsize=4)
def _sub_lp_180hz_sos(sample_rate: int) -> np.ndarray:
    """4th-order Butterworth 180 Hz low-pass SOS filter for sub-bass energy share."""
    sos = butter(4, 180.0 / (0.5 * float(sample_rate)), btype="low", output="sos")
    return np.ascontiguousarray(sos, dtype=np.float64)


def apply_a_weighting_48k(
    waveform: np.ndarray,
    sample_rate: int = CANONICAL_SAMPLE_RATE,
) -> np.ndarray:
    """Apply strictly causal IEC 61672-1 A-weighting at ``sample_rate`` (float32 out)."""
    x = np.asarray(waveform, dtype=np.float64)
    if x.size == 0:
        return np.zeros(0, dtype=np.float32)
    y = sosfilt(_a_weighting_sos(int(sample_rate)), x)
    return y.astype(np.float32, copy=False)


def compute_perceptual_loudness_gain(
    mix_waveform: np.ndarray,
    *,
    sample_rate: int = CANONICAL_SAMPLE_RATE,
    target_dbfs: float = _TARGET_RMS_DBFS,
    max_gain_db: float = _MAX_NORM_GAIN_DB,
    max_boost_over_broadband_db: float = 12.0,
    eps: float = _RMS_EPS,
) -> float:
    """Compute A-weighted loudness gain preventing <180 Hz sub-bass bombs from crushing Mid/High ERB bands."""
    bb_gain = compute_loudness_norm_gain(
        mix_waveform,
        target_dbfs=target_dbfs,
        max_gain_db=max_gain_db,
        eps=eps,
    )
    if bb_gain <= 0.0:
        return 0.0
    aw = apply_a_weighting_48k(mix_waveform, sample_rate=sample_rate)
    aw_rms = compute_global_rms(aw)
    if aw_rms <= 0.0:
        return bb_gain
    target_lin = 10.0 ** (float(target_dbfs) / 20.0)
    max_gain_lin = 10.0 ** (float(max_gain_db) / 20.0)
    bb_cap_lin = bb_gain * (10.0 ** (float(max_boost_over_broadband_db) / 20.0))
    return float(min(target_lin / max(aw_rms, float(eps)), max_gain_lin, bb_cap_lin))


def _raw_power_100hz(
    sig: np.ndarray,
    n_frames_100: int,
    *,
    hop: int = _CHROMA_HOP,
    scale_sq: float = 1.0,
) -> np.ndarray:
    """Compute unsmoothed 100 Hz mean-square power in L2-cache-resident float64 chunks."""
    arr = np.asarray(sig, dtype=np.float32)
    n_s = int(arr.size)
    n_full = n_s // hop
    e_raw = np.zeros(n_frames_100, dtype=np.float64)
    sc = float(scale_sq)
    if n_full > 0:
        n_use = min(n_full, n_frames_100)
        blk = arr[: n_use * hop].reshape(n_use, hop)
        inv_hop = sc / float(hop)
        chunk_rows = 512
        for s0 in range(0, n_use, chunk_rows):
            s1 = min(n_use, s0 + chunk_rows)
            sub = blk[s0:s1].astype(np.float64, copy=False)
            e_raw[s0:s1] = np.einsum("ij,ij->i", sub, sub) * inv_hop
        if n_use < n_frames_100 and n_use * hop < n_s:
            rem = arr[n_use * hop :].astype(np.float64, copy=False)
            e_raw[n_use] = float(np.mean(rem * rem)) * sc
            if n_use + 1 < n_frames_100:
                e_raw[n_use + 1 :] = e_raw[n_use]
        elif n_use < n_frames_100:
            e_raw[n_use:] = e_raw[n_use - 1]
    elif n_s > 0:
        rem_all = arr.astype(np.float64, copy=False)
        e_raw[:] = float(np.mean(rem_all * rem_all)) * sc
    return e_raw


def _raw_power_100hz_from_p2k(
    wav: np.ndarray,
    p_2k: np.ndarray,
    n_frames_100: int,
    *,
    scale_sq: float = 1.0,
) -> np.ndarray:
    """Derive exact 100 Hz raw mean-square power from precomputed 2 kHz ``p_2k`` (20x block mean).

    ``p_2k`` must already be scaled by ``scale_sq``; ``scale_sq`` is applied only to the
    trailing partial remainder slice (or the fallback path when ``p_2k`` is shorter than expected).
    """
    ratio = _CHROMA_HOP // _STRIDE_2KHZ  # exact 20 (480 / 24)
    arr = np.asarray(wav, dtype=np.float32)
    n_s = int(arr.size)
    n_full = n_s // _CHROMA_HOP
    e_raw = np.zeros(n_frames_100, dtype=np.float64)
    sc = float(scale_sq)
    if n_full > 0:
        n_use = min(n_full, n_frames_100)
        if p_2k.size >= n_use * ratio:
            e_raw[:n_use] = p_2k[: n_use * ratio].reshape(n_use, ratio).mean(axis=1)
        else:
            return _raw_power_100hz(arr, n_frames_100, hop=_CHROMA_HOP, scale_sq=sc)
        if n_use < n_frames_100 and n_use * _CHROMA_HOP < n_s:
            rem = arr[n_use * _CHROMA_HOP :].astype(np.float64, copy=False)
            e_raw[n_use] = float(np.mean(rem * rem)) * sc
            if n_use + 1 < n_frames_100:
                e_raw[n_use + 1 :] = e_raw[n_use]
        elif n_use < n_frames_100:
            e_raw[n_use:] = e_raw[n_use - 1]
    elif n_s > 0:
        rem_all = arr.astype(np.float64, copy=False)
        e_raw[:] = float(np.mean(rem_all * rem_all)) * sc
    return e_raw


def _smooth_power_100hz(
    e_raw: np.ndarray,
    *,
    win_frames: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Smooth precomputed 100 Hz raw mean-square power over ``win_frames * 10 ms``."""
    n_frames_100 = int(e_raw.size)
    k = min(max(1, int(win_frames)), max(1, n_frames_100))
    if k > 1 and n_frames_100 >= k:
        kernel = np.ones(k, dtype=np.float64) / float(k)
        e_sm = np.convolve(e_raw, kernel, mode="same")
    else:
        e_sm = e_raw.copy()
    np.maximum(e_sm, 0.0, out=e_sm)
    rms_db = 10.0 * np.log10(np.maximum(e_sm, 1e-12))
    return rms_db.astype(np.float32), e_sm.astype(np.float64)


def _local_energy_100hz(
    sig: np.ndarray,
    n_frames_100: int,
    *,
    hop: int = _CHROMA_HOP,
    win_frames: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(rms_db_100hz, mean_square_100hz)`` smoothed over ``win_frames * 10 ms``."""
    e_raw = _raw_power_100hz(sig, n_frames_100, hop=hop, scale_sq=1.0)
    return _smooth_power_100hz(e_raw, win_frames=win_frames)


def _extract_v42_macro_features_100hz(
    mix: np.ndarray,
    stems: tuple[np.ndarray, ...],
    norm_gain: float,
    n_frames_100: int,
    *,
    sample_rate: int = CANONICAL_SAMPLE_RATE,
    precomputed_mix_e_raw: np.ndarray | None = None,
    precomputed_stem_e_raw: tuple[np.ndarray | None, ...] | None = None,
) -> np.ndarray:
    """Compute v4.2 macro-energy (4 mix dims) + optional D1 stem-dominance (6 stem dims) @ 100 Hz."""
    need_d1 = len(stems) == 4
    n_cols = 10 if need_d1 else 4
    out = np.zeros((n_frames_100, n_cols), dtype=np.float32)
    g = float(norm_gain)
    g_sq = g * g

    mix_a = apply_a_weighting_48k(mix, sample_rate=sample_rate)
    mix_sub = sosfilt(_sub_lp_180hz_sos(sample_rate), mix.astype(np.float64)).astype(np.float32)

    e_mix_a_raw = _raw_power_100hz(mix_a, n_frames_100, scale_sq=g_sq)
    e_mix_raw_unsm = (
        precomputed_mix_e_raw
        if precomputed_mix_e_raw is not None
        else _raw_power_100hz(mix, n_frames_100, scale_sq=g_sq)
    )
    e_sub_raw = _raw_power_100hz(mix_sub, n_frames_100, scale_sq=g_sq)

    mix_a_db, _ = _smooth_power_100hz(e_mix_a_raw, win_frames=10)
    _, e_mix_raw = _smooth_power_100hz(e_mix_raw_unsm, win_frames=10)
    _, e_sub = _smooth_power_100hz(e_sub_raw, win_frames=10)

    e_midhi = np.maximum(e_mix_raw - e_sub, 1e-12)
    midhi_db = (10.0 * np.log10(e_midhi)).astype(np.float32)

    # 1.0 s rolling punchiness CV of 50 ms RMS envelope (reuses e_mix_raw_unsm)
    _, e_50ms = _smooth_power_100hz(e_mix_raw_unsm, win_frames=5)
    env_50 = np.sqrt(np.maximum(e_50ms, 1e-12))
    k_cv = min(100, max(1, n_frames_100))
    if k_cv > 1 and n_frames_100 >= k_cv:
        ker_cv = np.ones(k_cv, dtype=np.float64) / float(k_cv)
        mean_1s = np.convolve(env_50, ker_cv, mode="same")
        mean_sq_1s = np.convolve(env_50 * env_50, ker_cv, mode="same")
        std_1s = np.sqrt(np.maximum(mean_sq_1s - mean_1s * mean_1s, 0.0))
        punch_cv = np.clip(std_1s / np.maximum(mean_1s, 1e-6), 0.0, 2.0)
    else:
        punch_cv = np.zeros(n_frames_100, dtype=np.float64)

    out[:, 0] = np.clip((mix_a_db + 14.0) / 18.0, -2.5, 1.5)
    out[:, 1] = np.clip(e_sub / (e_mix_raw + 1e-10), 0.0, 1.0).astype(np.float32)
    out[:, 2] = np.clip((midhi_db + 14.0) / 18.0, -2.5, 1.5)
    out[:, 3] = punch_cv.astype(np.float32)

    if need_d1:
        # stems order: ("drums", "bass", "vocals", "other")
        dr_a = apply_a_weighting_48k(stems[0], sample_rate=sample_rate)
        ba_a = apply_a_weighting_48k(stems[1], sample_rate=sample_rate)
        vo_a = apply_a_weighting_48k(stems[2], sample_rate=sample_rate)
        ot_a = apply_a_weighting_48k(stems[3], sample_rate=sample_rate)

        e_dr_a_raw = _raw_power_100hz(dr_a, n_frames_100, scale_sq=g_sq)
        e_ba_a_raw = _raw_power_100hz(ba_a, n_frames_100, scale_sq=g_sq)
        e_vo_a_raw = _raw_power_100hz(vo_a, n_frames_100, scale_sq=g_sq)
        e_ot_a_raw = _raw_power_100hz(ot_a, n_frames_100, scale_sq=g_sq)

        e_dr_raw = (
            precomputed_stem_e_raw[0]
            if (precomputed_stem_e_raw is not None and len(precomputed_stem_e_raw) > 0 and precomputed_stem_e_raw[0] is not None)
            else _raw_power_100hz(stems[0], n_frames_100, scale_sq=g_sq)
        )
        e_ba_raw = (
            precomputed_stem_e_raw[1]
            if (precomputed_stem_e_raw is not None and len(precomputed_stem_e_raw) > 1 and precomputed_stem_e_raw[1] is not None)
            else _raw_power_100hz(stems[1], n_frames_100, scale_sq=g_sq)
        )

        dr_a_db, _ = _smooth_power_100hz(e_dr_a_raw, win_frames=10)
        _, e_dr_a_500 = _smooth_power_100hz(e_dr_a_raw, win_frames=50)
        dr_1s_db, _ = _smooth_power_100hz(e_dr_raw, win_frames=100)
        ba_raw_db, _ = _smooth_power_100hz(e_ba_raw, win_frames=10)
        _, e_ba_a_500 = _smooth_power_100hz(e_ba_a_raw, win_frames=50)
        vo_a_db, _ = _smooth_power_100hz(e_vo_a_raw, win_frames=10)
        _, e_vo_a_500 = _smooth_power_100hz(e_vo_a_raw, win_frames=50)
        ot_a_db, _ = _smooth_power_100hz(e_ot_a_raw, win_frames=10)
        _, e_ot_a_500 = _smooth_power_100hz(e_ot_a_raw, win_frames=50)

        tot_stem_e_a = e_dr_a_500 + e_ba_a_500 + e_vo_a_500 + e_ot_a_500 + 1e-10
        out[:, 4] = np.clip((dr_a_db + 14.0) / 18.0, -2.5, 1.5)
        out[:, 5] = np.clip((ba_raw_db + 14.0) / 18.0, -2.5, 1.5)
        out[:, 6] = np.clip((vo_a_db + 14.0) / 18.0, -2.5, 1.5)
        out[:, 7] = np.clip((ot_a_db + 14.0) / 18.0, -2.5, 1.5)
        out[:, 8] = np.clip(e_dr_a_500 / tot_stem_e_a, 0.0, 1.0).astype(np.float32)
        out[:, 9] = (1.0 / (1.0 + np.exp(-np.clip((dr_1s_db.astype(np.float64) + 26.0) / 3.0, -20.0, 20.0)))).astype(
            np.float32
        )
    return out


@dataclass(frozen=True)
class _GammatoneGroup:
    fft_len: int
    band_indices: np.ndarray  # (nb,) int32
    b_start: int | None
    b_end: int | None
    starts: tuple[int, ...]
    h_mat: np.ndarray  # (nb, fft_len) complex64, read-only


@dataclass(frozen=True)
class _CachedGammatoneBank:
    fc_hz: np.ndarray
    bw_hz: np.ndarray
    t_peak_sec: np.ndarray
    groups: tuple[_GammatoneGroup, ...]


@lru_cache(maxsize=8)
def _build_gammatone_bank_cached(
    sample_rate: int,
    n_bands: int,
    f_min_hz: float,
    f_max_hz: float,
) -> _CachedGammatoneBank:
    """Precompute grouped baseband-decimated strictly causal 4th-order complex Gammatone responses.

    Evaluates ``H_b(f) = (1 + j * (f - f_c) / b(f_c))^-4`` over the exact full two-sided
    frequency axis ``fftfreq(N, 1/sr)`` (preserving both positive and negative frequencies
    around low bands such as 30-150 Hz). Each band is shifted into a baseband window of
    length ``M`` dividing ``N = 120,000`` (and a multiple of ``5,000``) so ``|z_b(t)|`` is
    invariant to carrier frequency shift, with exact boxcar-center phase alignment matching
    stride-24 mean pooling to 2 kHz.
    """
    n_tot = _CHUNK_TOTAL_SAMPLES
    df = float(sample_rate) / float(n_tot)
    freqs_two_sided = fftfreq(n_tot, d=1.0 / float(sample_rate)).astype(np.float64)

    fc = erb_center_frequencies(n_bands, f_min_hz, f_max_hz)
    bw = gammatone_bandwidth_hz(fc)
    t_peak = gammatone_peak_delay_sec(fc)

    grouped: dict[int, list[int]] = {}
    for b_idx in range(n_bands):
        chosen = _BASEBAND_M_OPTIONS[-1]
        for m_len in _BASEBAND_M_OPTIONS:
            if m_len * df >= _BASEBAND_BW_MULT * float(bw[b_idx]):
                chosen = m_len
                break
        grouped.setdefault(chosen, []).append(b_idx)

    groups: list[_GammatoneGroup] = []
    for m_len, b_list in sorted(grouped.items()):
        half = m_len // 2
        scale = float(m_len) / float(n_tot)
        stride_to_2k = m_len // _CHUNK_TOTAL_2KHZ
        # Align subsampled boxcar center identically to 24-sample mean pool center (sample 11.5)
        shift_samples_48k = 11.5 - (stride_to_2k - 1) * 0.5 * (float(_STRIDE_2KHZ) / float(stride_to_2k))

        h_mat = np.empty((len(b_list), m_len), dtype=np.complex64)
        starts: list[int] = []
        offsets = np.arange(m_len, dtype=np.int64)
        for gi, b_idx in enumerate(b_list):
            kc = int(round(float(fc[b_idx]) / df))
            st = kc - half
            bins = (st + offsets) % n_tot
            fb = freqs_two_sided[bins]
            # Exact causal 4th-order complex Gammatone H_b(f) + boxcar-center linear phase
            h_b = np.power(1.0 + 1j * (fb - fc[b_idx]) / bw[b_idx], -4)
            phase = np.exp(1j * 2.0 * np.pi * fb * (shift_samples_48k / float(sample_rate)))
            h_mat[gi] = (h_b * phase * scale).astype(np.complex64)
            starts.append(st)

        b_arr = np.array(b_list, dtype=np.int32)
        is_contig = b_arr.size > 0 and bool(np.array_equal(b_arr, np.arange(b_arr[0], b_arr[0] + b_arr.size)))
        b_start = int(b_arr[0]) if is_contig else None
        b_end = int(b_arr[0] + b_arr.size) if is_contig else None
        b_arr.setflags(write=False)
        h_mat.setflags(write=False)
        groups.append(
            _GammatoneGroup(
                fft_len=m_len,
                band_indices=b_arr,
                b_start=b_start,
                b_end=b_end,
                starts=tuple(starts),
                h_mat=h_mat,
            )
        )

    fc.setflags(write=False)
    bw.setflags(write=False)
    t_peak.setflags(write=False)
    return _CachedGammatoneBank(fc_hz=fc, bw_hz=bw, t_peak_sec=t_peak, groups=tuple(groups))


@dataclass(frozen=True)
class _CachedChromaResources:
    hann: np.ndarray
    inv_hann_sum_sq: np.float32
    hann_12k: np.ndarray
    inv_hann_12k_sum_sq: np.float32
    nz_lo: int
    nz_hi: int
    fb_nz: np.ndarray  # (nz_hi - nz_lo, 24) float32, contiguous, read-only


@lru_cache(maxsize=4)
def _build_chroma_resources_cached(sample_rate: int) -> _CachedChromaResources:
    fb_full = build_semitone_filterbank(int(sample_rate), _CHROMA_NFFT, N_CHROMA_BANDS)
    nz_bins = np.flatnonzero(fb_full.sum(axis=1) > 0.0)
    nz_lo = int(nz_bins[0])
    nz_hi = int(nz_bins[-1]) + 1
    fb_nz = np.ascontiguousarray(fb_full[nz_lo:nz_hi], dtype=np.float32)
    fb_nz.setflags(write=False)

    hann = np.hanning(_CHROMA_WIN).astype(np.float32)
    inv_h2 = np.float32(1.0 / (float(np.sum(hann.astype(np.float64))) ** 2))
    hann.setflags(write=False)

    hann_12k = np.hanning(_CHROMA_12K_WIN).astype(np.float32)
    inv_h2_12k = np.float32(1.0 / (float(np.sum(hann_12k.astype(np.float64))) ** 2))
    hann_12k.setflags(write=False)
    return _CachedChromaResources(
        hann=hann,
        inv_hann_sum_sq=inv_h2,
        hann_12k=hann_12k,
        inv_hann_12k_sum_sq=inv_h2_12k,
        nz_lo=nz_lo,
        nz_hi=nz_hi,
        fb_nz=fb_nz,
    )


# ---------------------------------------------------------------------------
# Internal Chunked DSP Workers (Band-Major, Bounded < 100 MB/chunk)
# ---------------------------------------------------------------------------


def _run_erb_chunks_band_major(
    wav: np.ndarray,
    norm_gain: float,
    bank: _CachedGammatoneBank,
    out_buf: np.ndarray,
    chunk_indices: range,
    *,
    chroma_res: _CachedChromaResources | None = None,
    out_chroma: np.ndarray | None = None,
    n_chunks_total: int = 0,
) -> None:
    """Process assigned 2.0 s overlap-save chunks into band-major ``out_buf`` ``(64, T_2k)``.

    When ``chroma_res`` and ``out_chroma`` are provided, fuses exact 4x brickwall-decimated
    12 kHz semitone chroma (``win=1024``, ``n_fft=2048``, ``hop=120``, identical ``df=5.859375 Hz``
    against ``build_semitone_filterbank(48000, 8192, 24)``) directly from the chunk's already-computed
    ``x_rfft[:15001]`` — eliminating redundant full-band 8192-FFT work with zero extra RAM.
    """
    n_tot = _CHUNK_TOTAL_SAMPLES
    n_half = n_tot // 2
    n_samples = wav.size
    t_2k_total = out_buf.shape[1]
    gain_f32 = np.float32(norm_gain)

    chunk = np.empty(n_tot, dtype=np.float32)
    bufs = {
        g.fft_len: np.empty((g.band_indices.size, g.fft_len), dtype=np.complex64)
        for g in bank.groups
    }
    mag_bufs = {
        g.fft_len: np.empty(
            (g.band_indices.size, _CHUNK_VALID_2KHZ * (g.fft_len // _CHUNK_TOTAL_2KHZ)),
            dtype=np.float32,
        )
        for g in bank.groups
    }

    do_chroma = chroma_res is not None and out_chroma is not None
    if do_chroma:
        assert chroma_res is not None and out_chroma is not None
        n_frames_total = out_chroma.shape[0]
        c_work = np.zeros((_CHROMA_FRAMES_PER_CHUNK + 1, _CHROMA_12K_NFFT), dtype=np.float32)
        hann_12k = chroma_res.hann_12k
        inv_h2_12k = chroma_res.inv_hann_12k_sum_sq
        nz_lo, nz_hi = chroma_res.nz_lo, chroma_res.nz_hi
        fb_nz = chroma_res.fb_nz
        pad_12k_half_win = _CHROMA_12K_WIN // 2
        n_bins_12k = _CHROMA_12K_TOT // 2 + 1  # 15,001 bins (0 .. 6,000 Hz)
        decim_scale = np.float32(1.0 / float(_CHROMA_DECIM_4X))

    for c_idx in chunk_indices:
        s_valid = c_idx * _CHUNK_VALID_SAMPLES
        win_start = s_valid - _CHUNK_PAD_SAMPLES
        win_end = s_valid + _CHUNK_VALID_SAMPLES + _CHUNK_PAD_SAMPLES

        chunk.fill(0.0)
        lo = max(0, win_start)
        hi = min(n_samples, win_end)
        if hi > lo:
            np.multiply(wav[lo:hi], gain_f32, out=chunk[lo - win_start : hi - win_start])

        x_rfft = rfft(chunk, workers=1)  # (n_half + 1,) complex64
        t0_2k = c_idx * _CHUNK_VALID_2KHZ
        t1_2k = min(t_2k_total, t0_2k + _CHUNK_VALID_2KHZ)
        valid_2k = t1_2k - t0_2k

        for grp in bank.groups:
            m_len = grp.fft_len
            nb = grp.band_indices.size
            stride = m_len // _CHUNK_TOTAL_2KHZ
            pad_m = _CHUNK_PAD_2KHZ * stride
            val_m = valid_2k * stride
            buf = bufs[m_len]

            for gi, st in enumerate(grp.starts):
                end = st + m_len
                if st >= 0 and end <= n_half + 1:
                    buf[gi] = x_rfft[st:end]
                elif st < 0:
                    k_neg = -st
                    np.conj(x_rfft[k_neg:0:-1], out=buf[gi, :k_neg])
                    buf[gi, k_neg:] = x_rfft[: m_len - k_neg]
                else:
                    k_pos = n_half + 1 - st
                    buf[gi, :k_pos] = x_rfft[st:]
                    rem = m_len - k_pos
                    np.conj(x_rfft[n_half - 1 : n_half - 1 - rem : -1], out=buf[gi, k_pos:])

            buf *= grp.h_mat
            z = ifft(buf, axis=1, overwrite_x=True, workers=1)
            mag = mag_bufs[m_len][:, :val_m]
            np.abs(z[:, pad_m : pad_m + val_m], out=mag)
            pooled = mag if stride == 1 else mag.reshape(nb, valid_2k, stride).mean(axis=2)
            if grp.b_start is not None and grp.b_end is not None:
                out_buf[grp.b_start : grp.b_end, t0_2k:t1_2k] = pooled
            else:
                out_buf[grp.band_indices, t0_2k:t1_2k] = pooled

        if do_chroma:
            assert out_chroma is not None
            sf = c_idx * _CHROMA_FRAMES_PER_CHUNK
            ef = n_frames_total if (c_idx == n_chunks_total - 1) else min(n_frames_total, sf + _CHROMA_FRAMES_PER_CHUNK)
            nc = ef - sf
            if nc > 0:
                y_12k = irfft(x_rfft[:n_bins_12k], n=_CHROMA_12K_TOT, workers=1)
                y_12k *= decim_scale
                sub_start = _CHROMA_12K_PAD - pad_12k_half_win
                sub = y_12k[sub_start : sub_start + (nc - 1) * _CHROMA_12K_HOP + _CHROMA_12K_WIN]
                sb = sub.strides[0]
                frames = np.lib.stride_tricks.as_strided(
                    sub,
                    shape=(nc, _CHROMA_12K_WIN),
                    strides=(_CHROMA_12K_HOP * sb, sb),
                )
                w_sl = c_work[:nc]
                np.multiply(frames, hann_12k[None, :], out=w_sl[:, :_CHROMA_12K_WIN])
                w_sl[:, _CHROMA_12K_WIN:] = 0.0
                sp = rfft(w_sl, n=_CHROMA_12K_NFFT, axis=1, overwrite_x=True, workers=1)
                sp_nz = sp[:, nz_lo:nz_hi]
                pw = (sp_nz.real * sp_nz.real + sp_nz.imag * sp_nz.imag) * inv_h2_12k
                cp = pw @ fb_nz
                np.maximum(cp, np.float32(0.0), out=cp)
                cp *= np.float32(1e5)
                np.log1p(cp, out=cp)
                cn = np.maximum(np.linalg.norm(cp, axis=1, keepdims=True), np.float32(1e-6))
                np.divide(cp, cn, out=out_chroma[sf:ef])


def _extract_centered_slice_reflect(x: np.ndarray, start_idx: int, length: int) -> np.ndarray:
    """Zero-copy interior slice with exact reflect boundary padding matching v4/audio_ssm.py."""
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


def _run_chroma_frames(
    wav: np.ndarray,
    norm_gain: float,
    res: _CachedChromaResources,
    out_chroma: np.ndarray,
    frame_start: int,
    frame_end: int,
) -> None:
    """Compute ``n_fft=8192`` Hann-windowed 24-band L2-normalized semitone chroma for a frame range."""
    hann_scaled = (res.hann * np.float32(norm_gain)).astype(np.float32)
    pad_c = _CHROMA_WIN // 2
    work = np.zeros((_CHROMA_CHUNK_FRAMES, _CHROMA_NFFT), dtype=np.float32)
    nz_lo, nz_hi = res.nz_lo, res.nz_hi
    fb_nz = res.fb_nz
    inv_h2 = res.inv_hann_sum_sq

    for sf in range(frame_start, frame_end, _CHROMA_CHUNK_FRAMES):
        ef = min(frame_end, sf + _CHROMA_CHUNK_FRAMES)
        nc = ef - sf
        st = sf * _CHROMA_HOP - pad_c
        ln = (nc - 1) * _CHROMA_HOP + _CHROMA_WIN
        sub = np.ascontiguousarray(_extract_centered_slice_reflect(wav, st, ln), dtype=np.float32)
        sb = sub.strides[0]
        frames = np.lib.stride_tricks.as_strided(
            sub,
            shape=(nc, _CHROMA_WIN),
            strides=(_CHROMA_HOP * sb, sb),
        )
        w_sl = work[:nc]
        np.multiply(frames, hann_scaled[None, :], out=w_sl[:, :_CHROMA_WIN])
        w_sl[:, _CHROMA_WIN:] = 0.0

        sp = rfft(w_sl, n=_CHROMA_NFFT, axis=1, overwrite_x=True, workers=1)
        sp_nz = sp[:, nz_lo:nz_hi]
        pw = (sp_nz.real * sp_nz.real + sp_nz.imag * sp_nz.imag) * inv_h2
        cp = pw @ fb_nz
        np.maximum(cp, np.float32(0.0), out=cp)
        cp *= np.float32(1e5)
        np.log1p(cp, out=cp)
        cn = np.maximum(np.linalg.norm(cp, axis=1, keepdims=True), np.float32(1e-6))
        np.divide(cp, cn, out=out_chroma[sf:ef])


def _align_single_band_2khz(eu: np.ndarray, t_peak_sec: float, out: np.ndarray) -> None:
    """Compute ``E_fast(t) = E_unshifted(t + t_peak)`` via linear fractional interpolation."""
    t_len = eu.size
    shift_bins = float(t_peak_sec) * _FS_2KHZ
    k0 = int(math.floor(shift_bins))
    frac = np.float32(shift_bins - k0)
    one_m_frac = np.float32(1.0 - float(frac))
    n_main = max(0, t_len - k0 - 1)
    if n_main > 0:
        np.multiply(eu[k0 : k0 + n_main], one_m_frac, out=out[:n_main])
        if float(frac) > 0.0:
            out[:n_main] += frac * eu[k0 + 1 : k0 + 1 + n_main]
    if n_main < t_len:
        out[n_main:] = eu[-1]


def _smooth_harm_1d(ef: np.ndarray, sigma_2khz: float, use_decim: bool) -> np.ndarray:
    """Zero-phase Gaussian smoothing of 2 kHz envelope (at 250 Hz when ``use_decim`` else 2 kHz)."""
    if not use_decim:
        eh = gaussian_filter1d(ef, sigma=sigma_2khz, mode="nearest").astype(np.float32, copy=False)
        np.maximum(eh, np.float32(0.0), out=eh)
        return eh

    d = _HARM_DECIM
    t_len = ef.size
    n_d = (t_len + d - 1) // d
    rem = n_d * d - t_len
    if rem == 0:
        ef_d = ef.reshape(n_d, d).mean(axis=1)
    else:
        ef_pad = np.empty(n_d * d, dtype=np.float32)
        ef_pad[:t_len] = ef
        ef_pad[t_len:] = ef[-1]
        ef_d = ef_pad.reshape(n_d, d).mean(axis=1)

    sigma_d = math.sqrt(max(1e-6, sigma_2khz * sigma_2khz - (d * d - 1.0) / 12.0)) / float(d)
    eh_d = gaussian_filter1d(ef_d, sigma=sigma_d, mode="nearest").astype(np.float32, copy=False)
    np.maximum(eh_d, np.float32(0.0), out=eh_d)
    return eh_d


def _znorm_inplace_get_stats(arr: np.ndarray) -> tuple[float, float]:
    """Standardize 1D float32 array in-place using float64 mean & BLAS sdot std (clamp_min 1e-4)."""
    n = arr.size
    mean_v = float(arr.mean(dtype=np.float64))
    arr -= np.float32(mean_v)
    std_v = max(math.sqrt(max(0.0, float(np.dot(arr, arr)) / float(max(n, 1)))), 1e-4)
    arr *= np.float32(1.0 / std_v)
    return mean_v, std_v


def _interp_band_major(grid: np.ndarray, pos_f64: np.ndarray) -> np.ndarray:
    """Linearly interpolate band-major ``(B, T)`` float32 grid at float64 positions -> ``(L, B)``."""
    t_len = grid.shape[1]
    if t_len == 1:
        return np.broadcast_to(grid[:, :1].T, (pos_f64.size, grid.shape[0])).astype(np.float32, copy=True)
    pos = np.clip(pos_f64, 0.0, float(t_len - 1))
    i0 = np.floor(pos).astype(np.int64)
    i1 = np.minimum(i0 + 1, t_len - 1)
    fr = (pos - i0).astype(np.float32)
    g0 = grid[:, i0]
    g1 = grid[:, i1]
    return (g0 + fr * (g1 - g0)).T.astype(np.float32, copy=False)


def _interp_time_major(grid: np.ndarray, pos_f64: np.ndarray) -> np.ndarray:
    """Linearly interpolate time-major ``(T, D)`` float32 grid at float64 positions -> ``(L, D)``."""
    t_len = grid.shape[0]
    if t_len == 1:
        return np.broadcast_to(grid[:1, :], (pos_f64.size, grid.shape[1])).astype(np.float32, copy=True)
    pos = np.clip(pos_f64, 0.0, float(t_len - 1))
    i0 = np.floor(pos).astype(np.int64)
    i1 = np.minimum(i0 + 1, t_len - 1)
    fr = (pos - i0).astype(np.float32)[:, None]
    g0 = grid[i0]
    g1 = grid[i1]
    return (g0 + fr * (g1 - g0)).astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# Public Helper Entry Points (for unit inspection & downstream tooling)
# ---------------------------------------------------------------------------


def extract_erb_envelopes_2khz(
    waveform: np.ndarray,
    *,
    sample_rate: int = CANONICAL_SAMPLE_RATE,
    norm_gain: float | None = None,
    n_bands: int = N_ERB_BANDS,
    f_min_hz: float = 30.0,
    f_max_hz: float = 18000.0,
    sigma_harm_ms: float = 32.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute ``(E_unshifted, E_fast, E_harm)`` each ``(T_2k, 64)`` float32 at 2 kHz (0.5 ms).

    If ``norm_gain`` is omitted, normalizes to ``-14 dBFS`` RMS with ``+24 dB`` silence cap.
    """
    if int(sample_rate) != CANONICAL_SAMPLE_RATE:
        raise ValueError(f"Expected canonical {CANONICAL_SAMPLE_RATE} Hz, got {sample_rate}")
    wav = np.ascontiguousarray(waveform, dtype=np.float32)
    if wav.ndim != 1 or wav.size == 0:
        raise ValueError(f"Expected non-empty 1D waveform (S,), got shape={wav.shape}")

    gain = compute_loudness_norm_gain(wav) if norm_gain is None else float(norm_gain)
    bank = _build_gammatone_bank_cached(int(sample_rate), int(n_bands), float(f_min_hz), float(f_max_hz))

    t_2k = max(1, (wav.size + _STRIDE_2KHZ - 1) // _STRIDE_2KHZ)
    n_chunks = (wav.size + _CHUNK_VALID_SAMPLES - 1) // _CHUNK_VALID_SAMPLES
    e_unshifted_bm = np.empty((n_bands, t_2k), dtype=np.float32)

    n_workers = min(6, n_chunks, max(1, os.cpu_count() or 1))
    if n_workers <= 1:
        _run_erb_chunks_band_major(wav, gain, bank, e_unshifted_bm, range(n_chunks))
    else:
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            futs = [
                ex.submit(_run_erb_chunks_band_major, wav, gain, bank, e_unshifted_bm, range(w, n_chunks, n_workers))
                for w in range(n_workers)
            ]
            for fut in futs:
                fut.result()

    e_fast_bm = np.empty_like(e_unshifted_bm)
    e_harm_bm = np.empty_like(e_unshifted_bm)
    sigma_2khz = float(sigma_harm_ms) * (_FS_2KHZ / 1000.0)
    use_decim = t_2k >= 64
    x_2k = np.arange(t_2k, dtype=np.float64) if use_decim else None

    for b in range(n_bands):
        _align_single_band_2khz(e_unshifted_bm[b], float(bank.t_peak_sec[b]), e_fast_bm[b])
        eh = _smooth_harm_1d(e_fast_bm[b], sigma_2khz, use_decim)
        if use_decim:
            xp = np.arange(eh.size, dtype=np.float64) * float(_HARM_DECIM) + 0.5 * float(_HARM_DECIM - 1)
            e_harm_bm[b] = np.interp(x_2k, xp, eh).astype(np.float32)
        else:
            e_harm_bm[b] = eh

    return (
        np.ascontiguousarray(e_unshifted_bm.T),
        np.ascontiguousarray(e_fast_bm.T),
        np.ascontiguousarray(e_harm_bm.T),
    )


def extract_chroma_100hz(
    waveform: np.ndarray,
    *,
    sample_rate: int = CANONICAL_SAMPLE_RATE,
    norm_gain: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute ``(times_ms, chroma_24)`` at 100 Hz via ``build_semitone_filterbank(48000, 8192, 24)``."""
    if int(sample_rate) != CANONICAL_SAMPLE_RATE:
        raise ValueError(f"Expected canonical {CANONICAL_SAMPLE_RATE} Hz, got {sample_rate}")
    wav = np.ascontiguousarray(waveform, dtype=np.float32)
    if wav.ndim != 1 or wav.size == 0:
        raise ValueError(f"Expected non-empty 1D waveform (S,), got shape={wav.shape}")

    gain = compute_loudness_norm_gain(wav) if norm_gain is None else float(norm_gain)
    res = _build_chroma_resources_cached(int(sample_rate))
    n_frames = 1 + wav.size // _CHROMA_HOP
    t_chroma_ms = np.arange(n_frames, dtype=np.float64) * 10.0
    chroma = np.empty((n_frames, N_CHROMA_BANDS), dtype=np.float32)
    _run_chroma_frames(wav, gain, res, chroma, 0, n_frames)
    return t_chroma_ms, chroma


# ---------------------------------------------------------------------------
# Trigger Peak Picking, Pre-Heartbeat Pruning & Vectorized Heartbeats
# ---------------------------------------------------------------------------


def _build_async_timestamps(
    s_norm: np.ndarray,
    duration_ms: float,
    *,
    m_max: int,
    tau_max_ms: float,
    refractory_samples: int,
) -> tuple[np.ndarray, int, int]:
    """Run single-pass find_peaks + 3-pt quadratic refinement + pre-heartbeat pruning + 60 ms heartbeats.

    Guarantees BOTH ``len(times_ms) <= m_max`` AND ``max(diff(times_ms)) <= tau_max_ms``
    in one deterministic pass (for any track where ``2 + n_hb_max <= m_max``).
    """
    t_end = float(duration_ms) + 1.0
    t_len = s_norm.size

    if t_len >= 3:
        peak_idx, _ = find_peaks(s_norm, height=1.0, distance=max(1, int(refractory_samples)))
    else:
        peak_idx = np.zeros(0, dtype=np.int64)

    if peak_idx.size > 0:
        y0 = s_norm[peak_idx - 1].astype(np.float64)
        y1 = s_norm[peak_idx].astype(np.float64)
        y2 = s_norm[peak_idx + 1].astype(np.float64)
        denom = y0 - 2.0 * y1 + y2
        safe = np.abs(denom) > 1e-12
        delta_sub = np.zeros_like(denom)
        delta_sub[safe] = np.clip(0.5 * (y0[safe] - y2[safe]) / denom[safe], -0.49, 0.49)
        peak_times = (peak_idx.astype(np.float64) + delta_sub) * 0.5
        peak_scores = y1

        valid = (peak_times > 0.0) & (peak_times < t_end)
        peak_idx = peak_idx[valid]
        peak_times = peak_times[valid]
        peak_scores = peak_scores[valid]
    else:
        peak_times = np.zeros(0, dtype=np.float64)
        peak_scores = np.zeros(0, dtype=np.float64)

    # Exact worst-case heartbeat upper bound across [0.0, duration_ms + 1.0]
    n_hb_max = max(0, int(math.ceil(t_end / float(tau_max_ms))) - 1)
    max_triggers = max(0, int(m_max) - 2 - n_hb_max)

    if peak_times.size > max_triggers:
        if max_triggers == 0:
            peak_times = np.zeros(0, dtype=np.float64)
        else:
            # Deterministic descending rank by S_norm with earlier-index tie-breaker
            order = np.lexsort((peak_idx, -peak_scores))[:max_triggers]
            peak_times = np.sort(peak_times[order])

    n_triggered = int(peak_times.size)

    # Anchor strictly audio-only endpoints [0.0, ..., T_song + 1.0]
    if n_triggered > 0:
        anchors = np.empty(n_triggered + 2, dtype=np.float64)
        anchors[0] = 0.0
        anchors[1:-1] = peak_times
        anchors[-1] = t_end
        # Guard against any degenerate numerical duplicates
        diffs = np.diff(anchors)
        if not np.all(diffs > 0.0):
            keep = np.concatenate([[True], diffs > 1e-9])
            keep[-1] = True
            anchors = anchors[keep]
            n_triggered = max(0, anchors.size - 2)
    else:
        anchors = np.array([0.0, t_end], dtype=np.float64)

    # Vectorized tau_max_ms heartbeat insertion across every gap > tau_max_ms
    gaps = np.diff(anchors)
    big = np.flatnonzero(gaps > float(tau_max_ms))
    if big.size == 0:
        return anchors, n_triggered, 0

    big_gaps = gaps[big]
    hb_counts = np.maximum(1, np.ceil(big_gaps / float(tau_max_ms)).astype(np.int64) - 1)
    # Guard against 1-ULP rounding where gap / (n_hb + 1) barely exceeds tau_max_ms
    steps = big_gaps / (hb_counts + 1).astype(np.float64)
    bump = steps > float(tau_max_ms)
    if np.any(bump):
        hb_counts[bump] += 1
        steps = big_gaps / (hb_counts + 1).astype(np.float64)

    total_hb = int(np.sum(hb_counts))
    # Build vectorized within-gap indices 1..hb_counts[j] for each big gap
    starts_rep = np.repeat(anchors[big], hb_counts)
    steps_rep = np.repeat(steps, hb_counts)
    cum = np.cumsum(hb_counts)
    group_offsets = np.repeat(cum - hb_counts, hb_counts)
    within_idx = (np.arange(total_hb, dtype=np.int64) - group_offsets + 1).astype(np.float64)
    hb_times = starts_rep + within_idx * steps_rep

    times_ms = np.sort(np.concatenate([anchors, hb_times]))
    return times_ms, n_triggered, total_hb


def _build_a3_uniform_timestamps(duration_ms: float, *, m_max_a3: int) -> np.ndarray:
    """Build matched-budget 100 Hz (10.0 ms) uniform timestamps appending ``T_song + 1.0 ms``."""
    t_end = float(duration_ms) + 1.0
    n_grid = int(math.floor(float(duration_ms) / 10.0)) + 1
    if n_grid + 1 <= int(m_max_a3):
        times_ms = np.empty(n_grid + 1, dtype=np.float64)
        times_ms[:-1] = np.arange(n_grid, dtype=np.float64) * 10.0
        times_ms[-1] = t_end
        return times_ms
    return np.linspace(0.0, t_end, int(m_max_a3), dtype=np.float64)


# ---------------------------------------------------------------------------
# D1 4-Stem 16-Group Extractor (Mix-Gain & Mix-Stat Standardized)
# ---------------------------------------------------------------------------


def _extract_stem_16group_features(
    stem_wav: np.ndarray,
    norm_gain: float,
    bank: _CachedGammatoneBank,
    mix_fast_mean: np.ndarray,
    mix_fast_std: np.ndarray,
    mix_harm_mean: np.ndarray,
    mix_harm_std: np.ndarray,
    pos_2k: np.ndarray,
    pos_harm: np.ndarray,
    *,
    gamma: float,
    sigma_2khz: float,
    use_harm_decim: bool,
    ex: ThreadPoolExecutor | None,
    n_erb_w: int,
) -> np.ndarray:
    """Compute ``(L, 32)`` = ``[fast_env(16), harm_env(16)]`` for one Demucs stem using mix stats."""
    n_bands = N_ERB_BANDS
    t_2k = max(1, (stem_wav.size + _STRIDE_2KHZ - 1) // _STRIDE_2KHZ)
    n_chunks = (stem_wav.size + _CHUNK_VALID_SAMPLES - 1) // _CHUNK_VALID_SAMPLES
    e_stem = np.empty((n_bands, t_2k), dtype=np.float32)

    if ex is None or n_erb_w <= 1:
        _run_erb_chunks_band_major(stem_wav, norm_gain, bank, e_stem, range(n_chunks))
    else:
        futs = [
            ex.submit(_run_erb_chunks_band_major, stem_wav, norm_gain, bank, e_stem, range(w, n_chunks, n_erb_w))
            for w in range(n_erb_w)
        ]
        for fut in futs:
            fut.result()

    n_harm = ((t_2k + _HARM_DECIM - 1) // _HARM_DECIM) if use_harm_decim else t_2k
    z_g_fast = np.empty((16, t_2k), dtype=np.float32)
    z_g_harm = np.empty((16, n_harm), dtype=np.float32)
    gamma_f32 = np.float32(gamma)

    def _proc_stem_groups(g0: int, g1: int) -> None:
        ef_tmp = np.empty(t_2k, dtype=np.float32)
        eg_acc = np.empty(t_2k, dtype=np.float32)
        for g in range(g0, g1):
            b0 = g * 4
            _align_single_band_2khz(e_stem[b0], float(bank.t_peak_sec[b0]), eg_acc)
            for off in range(1, 4):
                _align_single_band_2khz(e_stem[b0 + off], float(bank.t_peak_sec[b0 + off]), ef_tmp)
                eg_acc += ef_tmp
            eg_acc *= np.float32(0.25)

            # By linearity of Gaussian smoothing, mean_4(Gaussian(E_fast)) == Gaussian(mean_4(E_fast))
            eg_harm = _smooth_harm_1d(eg_acc, sigma_2khz, use_harm_decim)
            eg_harm *= gamma_f32
            np.log1p(eg_harm, out=eg_harm)
            eg_harm -= np.float32(mix_harm_mean[g])
            eg_harm *= np.float32(1.0 / mix_harm_std[g])
            z_g_harm[g] = eg_harm

            eg_acc *= gamma_f32
            np.log1p(eg_acc, out=eg_acc)
            eg_acc -= np.float32(mix_fast_mean[g])
            eg_acc *= np.float32(1.0 / mix_fast_std[g])
            z_g_fast[g] = eg_acc

    if ex is None or t_2k < 16_000:
        _proc_stem_groups(0, 16)
    else:
        n_gw = min(8, n_erb_w)
        step = max(1, (16 + n_gw - 1) // n_gw)
        futs_g = [ex.submit(_proc_stem_groups, g0, min(16, g0 + step)) for g0 in range(0, 16, step)]
        for fut in futs_g:
            fut.result()

    out = np.empty((pos_2k.size, 32), dtype=np.float32)
    out[:, :16] = _interp_band_major(z_g_fast, pos_2k)
    out[:, 16:] = _interp_band_major(z_g_harm, pos_harm)
    return out


# ---------------------------------------------------------------------------
# v4.4 Pillar B DSP Helpers (Bin-Max Multi-Scale Slope, Active-Gated Stems,
# Zero-Phase LR8 3-Band Drum Macro, 0.5 ms Sub-Frame Peak Offsets)
# ---------------------------------------------------------------------------


def _centered_diff_1d(z: np.ndarray, ahead: int, back: int, out: np.ndarray) -> None:
    """Compute ``max(0, z[i + ahead] - z[i - back])`` with edge clamping into ``out``."""
    t_len = z.size
    if t_len == 0:
        return
    a = max(0, int(ahead))
    b = max(0, int(back))
    lag = a + b
    if lag <= 0 or t_len == 1:
        out.fill(0.0)
        return
    if t_len <= lag:
        idx = np.arange(t_len, dtype=np.int64)
        hi = np.minimum(idx + a, t_len - 1)
        lo = np.maximum(idx - b, 0)
        np.subtract(z[hi], z[lo], out=out)
        np.maximum(out, np.float32(0.0), out=out)
        return
    if b > 0:
        np.subtract(z[a : a + b], z[0], out=out[:b])
    np.subtract(z[lag:], z[:-lag], out=out[b : t_len - a])
    if a > 0:
        np.subtract(z[-1], z[t_len - lag : t_len - lag + a], out=out[t_len - a :])
    np.maximum(out, np.float32(0.0), out=out)


def _shift_1d_clamp_into(arr: np.ndarray, shift: int, out: np.ndarray) -> None:
    """Write ``out[i] = arr[clip(i + shift, 0, N - 1)]`` in-place without allocating."""
    t_len = arr.size
    if t_len == 0:
        return
    if shift == 0:
        np.copyto(out, arr)
        return
    if shift > 0:
        k = min(int(shift), t_len)
        if k < t_len:
            out[:-k] = arr[k:]
        out[t_len - k :] = arr[-1]
    else:
        k = min(int(-shift), t_len)
        out[:k] = arr[0]
        if k < t_len:
            out[k:] = arr[:-k]


def _shift_1d_clamp(arr: np.ndarray, shift: int) -> np.ndarray:
    """Return ``out[i] = arr[clip(i + shift, 0, N - 1)]`` (positive shift looks forward, negative looks back)."""
    t_len = arr.size
    if t_len == 0 or shift == 0:
        return arr
    out = np.empty_like(arr)
    _shift_1d_clamp_into(arr, shift, out)
    return out


def _superflux_multiscale_slope_1d(
    z: np.ndarray,
    ahead_f: int,
    back_f: int,
    ahead_b: int,
    back_b: int,
    body_weight: float,
    sf_weight: float,
    out_total: np.ndarray,
    out_fast: np.ndarray | None = None,
    *,
    scratch: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> None:
    """Compute multi-scale positive onset slope with optional SuperFlux preceding-8 ms max-baseline.

    For fast slope ``(ahead_f, back_f)`` and body slope ``(ahead_b, back_b)``, when ``sf_weight > 0``:
      - ``ref_fast`` is the max over ``[t - 10 ms, t - 2 ms]`` (17 samples @ 2 kHz), suppressing
        ``+6..+15 ms`` snare-wire / glottal tail ripples while clearing ``31.25 ms`` ``1/8`` rolls!
      - ``ref_body`` is the max over ``[t - 14 ms, t - 6 ms]`` so 6 ms rising attacks stay full height.
    """
    t_len = z.size
    if t_len == 0:
        return
    if t_len == 1:
        out_total.fill(0.0)
        if out_fast is not None:
            out_fast.fill(0.0)
        return

    w_sf = float(sf_weight)
    if scratch is not None:
        buf_max, buf_a, buf_b, buf_body = scratch
    else:
        buf_max = np.empty(t_len, dtype=np.float32) if w_sf > 0.0 else None
        buf_a = np.empty(t_len, dtype=np.float32)
        buf_b = np.empty(t_len, dtype=np.float32) if w_sf > 0.0 else None
        buf_body = np.empty(t_len, dtype=np.float32) if ((ahead_b + back_b) > 0 and body_weight > 0.0) else None

    if w_sf > 0.0:
        assert buf_max is not None and buf_b is not None
        maximum_filter1d(z, size=min(17, t_len), mode="nearest", output=buf_max)
        z_max_17: np.ndarray | None = buf_max
    else:
        z_max_17 = None

    w_sf_f32 = np.float32(w_sf)
    w_lag_f32 = np.float32(1.0 - w_sf)

    if (ahead_f + back_f) > 0:
        if z_max_17 is None and ahead_f >= 0 and back_f >= 0:
            _centered_diff_1d(z, ahead_f, back_f, out_total)
        elif z_max_17 is None:
            _shift_1d_clamp_into(z, ahead_f, out_total)
            _shift_1d_clamp_into(z, -back_f, buf_a)
            np.subtract(out_total, buf_a, out=out_total)
            np.maximum(out_total, np.float32(0.0), out=out_total)
        else:
            assert buf_b is not None
            _shift_1d_clamp_into(z_max_17, -(back_f + 8), buf_a)
            buf_a *= w_sf_f32
            _shift_1d_clamp_into(z, -back_f, buf_b)
            buf_b *= w_lag_f32
            buf_a += buf_b
            _shift_1d_clamp_into(z, ahead_f, out_total)
            np.subtract(out_total, buf_a, out=out_total)
            np.maximum(out_total, np.float32(0.0), out=out_total)
    else:
        out_total.fill(0.0)

    if out_fast is not None:
        np.copyto(out_fast, out_total)

    if (ahead_b + back_b) > 0 and body_weight > 0.0:
        assert buf_body is not None
        if z_max_17 is None and ahead_b >= 0 and back_b >= 0:
            _centered_diff_1d(z, ahead_b, back_b, buf_body)
        elif z_max_17 is None:
            _shift_1d_clamp_into(z, ahead_b, buf_body)
            _shift_1d_clamp_into(z, -back_b, buf_a)
            np.subtract(buf_body, buf_a, out=buf_body)
            np.maximum(buf_body, np.float32(0.0), out=buf_body)
        else:
            assert buf_b is not None
            _shift_1d_clamp_into(z_max_17, -(back_b + 8), buf_a)
            buf_a *= w_sf_f32
            _shift_1d_clamp_into(z, -back_b, buf_b)
            buf_b *= w_lag_f32
            buf_a += buf_b
            _shift_1d_clamp_into(z, ahead_b, buf_body)
            np.subtract(buf_body, buf_a, out=buf_body)
            np.maximum(buf_body, np.float32(0.0), out=buf_body)
        if body_weight != 1.0:
            buf_body *= np.float32(body_weight)
        np.maximum(out_total, buf_body, out=out_total)


def _centered_multiscale_slope_1d(
    z: np.ndarray,
    lag_fast: int,
    lag_body: int,
    body_weight: float,
    out_total: np.ndarray,
    out_fast: np.ndarray | None = None,
    *,
    symmetric: bool = False,
    scratch: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> None:
    """Compute zero-lag centered multi-scale positive onset slope (and optional fast-only slope)."""
    lf = max(0, int(lag_fast))
    lb = max(0, int(lag_body))
    af = ((lf // 2) if symmetric else max(1, lf // 4)) if lf > 0 else 0
    bf = lf - af
    ab = ((lb // 2) if symmetric else max(1, lb // 4)) if lb > 0 else 0
    bb = lb - ab
    _superflux_multiscale_slope_1d(
        z, af, bf, ab, bb, body_weight, 0.0, out_total, out_fast=out_fast, scratch=scratch
    )


def _centered_power_rms_db_2khz(
    power_2k: np.ndarray,
    *,
    win_ms: float = 20.0,
    cs_buf: np.ndarray | None = None,
    mean_buf: np.ndarray | None = None,
) -> np.ndarray:
    """Zero-phase centered ``win_ms`` RMS in dBFS from 2 kHz instantaneous mean-square power."""
    p = np.asarray(power_2k, dtype=np.float64)
    t_len = p.size
    if t_len == 0:
        return np.zeros(0, dtype=np.float32)
    half = max(1, int(round(float(win_ms) * 1.0)))  # win_ms * 2 samples / 2 -> exact symmetric 2*half + 1
    win = 2 * half + 1
    need_cs = t_len + 2 * half + 1
    cs = (
        cs_buf[:need_cs]
        if (cs_buf is not None and cs_buf.dtype == np.float64 and cs_buf.size >= need_cs)
        else np.empty(need_cs, dtype=np.float64)
    )
    cs[0] = 0.0
    cs[1 : half + 1] = p[0]
    cs[half + 1 : half + 1 + t_len] = p
    cs[half + 1 + t_len :] = p[-1]
    np.cumsum(cs[1:], out=cs[1:])
    mean_p = (
        mean_buf[:t_len]
        if (mean_buf is not None and mean_buf.dtype == np.float64 and mean_buf.size >= t_len)
        else np.empty(t_len, dtype=np.float64)
    )
    np.subtract(cs[win:], cs[:-win], out=mean_p)
    mean_p *= 1.0 / float(win)
    np.maximum(mean_p, 1e-12, out=mean_p)
    np.log10(mean_p, out=mean_p)
    mean_p *= 10.0
    return mean_p.astype(np.float32)


def _wav_power_2khz(
    wav: np.ndarray,
    t_2k: int,
    *,
    scale_sq: float = 1.0,
) -> np.ndarray:
    """Compute exact 2 kHz instantaneous mean-square power (float64) in L2-cache-resident chunks."""
    arr = np.asarray(wav, dtype=np.float32)
    n_s = int(arr.size)
    p_2k = np.zeros(t_2k, dtype=np.float64)
    sc = float(scale_sq)
    n_full = min(n_s // _STRIDE_2KHZ, t_2k)
    if n_full > 0:
        blk = arr[: n_full * _STRIDE_2KHZ].reshape(n_full, _STRIDE_2KHZ)
        inv_stride = sc / float(_STRIDE_2KHZ)
        chunk_rows = 8192
        for s0 in range(0, n_full, chunk_rows):
            s1 = min(n_full, s0 + chunk_rows)
            sub = blk[s0:s1].astype(np.float64, copy=False)
            p_2k[s0:s1] = np.einsum("ij,ij->i", sub, sub) * inv_stride
        if n_full < t_2k and n_full * _STRIDE_2KHZ < n_s:
            rem = arr[n_full * _STRIDE_2KHZ :].astype(np.float64, copy=False)
            p_2k[n_full] = float(np.mean(rem * rem)) * sc
            if n_full + 1 < t_2k:
                p_2k[n_full + 1 :] = p_2k[n_full]
        elif n_full < t_2k:
            p_2k[n_full:] = p_2k[n_full - 1]
    elif n_s > 0:
        rem_all = arr.astype(np.float64, copy=False)
        p_2k[:] = float(np.mean(rem_all * rem_all)) * sc
    return p_2k


def _wav_centered_rms_db_2khz(wav_scaled: np.ndarray, t_2k: int, *, win_ms: float = 20.0) -> np.ndarray:
    """Zero-phase centered ``win_ms`` RMS in dBFS at 2 kHz from a 48 kHz waveform."""
    p_2k = _wav_power_2khz(wav_scaled, t_2k, scale_sq=1.0)
    return _centered_power_rms_db_2khz(p_2k, win_ms=win_ms)


def _stem_activity_gate_2khz(
    rms_db_2k: np.ndarray,
    active_dbfs: float,
    *,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Smooth zero-phase activity gate in [0, 1]: ~1.0 above -36 dBFS, <=0.12 below ``active_dbfs``."""
    center = np.float32(float(active_dbfs) + 3.0)
    z = out if (out is not None and out.shape == rms_db_2k.shape and out.dtype == np.float32) else np.empty(rms_db_2k.shape, dtype=np.float32)
    np.subtract(rms_db_2k, center, out=z)
    z *= np.float32(1.0 / 1.5)
    np.clip(z, np.float32(-20.0), np.float32(20.0), out=z)
    np.negative(z, out=z)
    np.exp(z, out=z)
    z += np.float32(1.0)
    np.reciprocal(z, out=z)
    return z


def _bin_max_pool_2khz(
    grid_bm: np.ndarray,
    times_ms: np.ndarray,
    *,
    oob_mode: Literal["zero", "ignore"] = "zero",
) -> np.ndarray:
    """Centered 10 ms bin max-pooling over ``[t_k - 5.0 ms, t_k + 4.5 ms]`` (20 samples @ 2 kHz).

    Args:
        grid_bm: ``(B, T_2k)`` float32 band-major array.
        times_ms: ``(L,)`` float64 event timestamps in ms.
        oob_mode: ``"zero"`` treats out-of-range samples as 0.0 (for non-negative slopes);
            ``"ignore"`` ignores out-of-range samples (for signed envelopes), falling back to 0.0
            if an entire bin is out of range.

    Returns:
        ``(L, B)`` float32 bin-max-pooled features.
    """
    n_bands, t_2k = grid_bm.shape
    n_events = times_ms.size
    out = np.zeros((n_events, n_bands), dtype=np.float32)
    if n_events == 0 or t_2k == 0:
        return out

    # Fast exact zero-copy path when times_ms[:-1] is uniform 10.0 ms A3 grid [0, 10, 20, ...]
    n_u = n_events - 1
    is_a3_uniform = (
        n_u >= 2
        and float(times_ms[0]) == 0.0
        and bool(np.allclose(times_ms[:n_u], np.arange(n_u, dtype=np.float64) * 10.0, atol=1e-6, rtol=0.0))
    )
    if is_a3_uniform:
        pad_val = np.float32(0.0) if oob_mode == "zero" else np.float32(-np.inf)
        total_needed = n_u * 20
        padded = np.full((n_bands, total_needed), pad_val, dtype=np.float32)
        n_copy = min(t_2k, total_needed - 10)
        if n_copy > 0:
            padded[:, 10 : 10 + n_copy] = grid_bm[:, :n_copy]
        pooled = padded.reshape(n_bands, n_u, 20).max(axis=2)
        if oob_mode == "ignore":
            pooled = np.where(np.isfinite(pooled), pooled, np.float32(0.0))
        out[:n_u] = pooled.T
        start_idx = n_u
    else:
        start_idx = 0

    # General vectorized chunked gather for remaining / non-uniform timestamps
    offsets = np.arange(-10, 10, dtype=np.int64)
    chunk_ev = 2048
    pad_val = np.float32(0.0) if oob_mode == "zero" else np.float32(-np.inf)
    for ev0 in range(start_idx, n_events, chunk_ev):
        ev1 = min(n_events, ev0 + chunk_ev)
        centers = np.rint(times_ms[ev0:ev1] * 2.0).astype(np.int64)
        idx = centers[:, None] + offsets[None, :]  # (C, 20)
        valid = (idx >= 0) & (idx < t_2k)
        idx_clamped = np.clip(idx, 0, t_2k - 1)
        gathered = grid_bm[:, idx_clamped]  # (B, C, 20)
        if not bool(np.all(valid)):
            gathered = np.where(valid[None, :, :], gathered, pad_val)
        mx = gathered.max(axis=2)  # (B, C)
        if oob_mode == "ignore":
            mx = np.where(np.isfinite(mx), mx, np.float32(0.0))
        out[ev0:ev1] = mx.T
    return out


def _topk_mean_2khz(grid_bm: np.ndarray, k: int, weights: np.ndarray | None = None) -> np.ndarray:
    """Compute per-frame mean of the top-``k`` bands across ``(B, T_2k)`` in O(B*T)."""
    n_bands, t_2k = grid_bm.shape
    kk = min(max(1, int(k)), n_bands)
    if t_2k == 0:
        return np.zeros(0, dtype=np.float32)
    out = np.empty(t_2k, dtype=np.float32)
    w = weights.astype(np.float32, copy=False) if weights is not None else None
    step = 8192
    for t0 in range(0, t_2k, step):
        t1 = min(t_2k, t0 + step)
        sl = grid_bm[:, t0:t1]
        if kk == 1:
            if w is not None:
                out[t0:t1] = (sl * w[:, None]).max(axis=0)
            else:
                out[t0:t1] = sl.max(axis=0)
        elif kk == n_bands:
            if w is not None:
                out[t0:t1] = (sl * w[:, None]).mean(axis=0)
            else:
                out[t0:t1] = sl.mean(axis=0)
        elif kk == 2:
            # Contiguous row-major 2-max scan avoids strided axis=0 np.partition cache thrashing
            v0 = sl[0] * w[0] if w is not None else sl[0]
            v1 = sl[1] * w[1] if w is not None else sl[1]
            m1 = np.maximum(v0, v1)
            m2 = np.minimum(v0, v1)
            for b in range(2, n_bands):
                vb = sl[b] * w[b] if w is not None else sl[b]
                gt1 = vb > m1
                m2 = np.where(gt1, m1, np.maximum(m2, vb))
                m1 = np.where(gt1, vb, m1)
            np.add(m1, m2, out=m1)
            m1 *= np.float32(0.5)
            out[t0:t1] = m1
        else:
            # Copy small tile to C-contiguous (tile, B) so neither in-place weighting nor partition mutates grid_bm
            sl_t = np.array(sl.T, order="C", copy=True)
            if w is not None:
                sl_t *= w[None, :]
            sl_t.partition(n_bands - kk, axis=1)
            out[t0:t1] = sl_t[:, n_bands - kk :].mean(axis=1)
    return out


def _compute_subframe_peak_offset(
    s_1d: np.ndarray,
    times_ms: np.ndarray,
    *,
    gate_lo: float,
    gate_hi: float,
) -> np.ndarray:
    """Compute gated sub-frame peak offset ``(t_argmax - t_k) / 5.0`` in ``[-1, +1]`` per event."""
    n_events = times_ms.size
    t_2k = s_1d.size
    if n_events == 0 or t_2k == 0:
        return np.zeros(n_events, dtype=np.float32)

    offsets = np.arange(-10, 10, dtype=np.int64)
    centers = np.rint(times_ms * 2.0).astype(np.int64)
    idx = centers[:, None] + offsets[None, :]  # (L, 20)
    valid = (idx >= 0) & (idx < t_2k)
    idx_clamped = np.clip(idx, 0, t_2k - 1)
    vals = np.where(valid, s_1d[idx_clamped], np.float32(-1.0))

    best_rel = np.argmax(vals, axis=1)
    row_idx = np.arange(n_events, dtype=np.int64)
    peak_val = vals[row_idx, best_rel].astype(np.float64)
    j_best = centers + (best_rel - 10)

    # 3-point quadratic sub-sample refinement on interior true local maxima
    sub = np.zeros(n_events, dtype=np.float64)
    interior = (j_best > 0) & (j_best < (t_2k - 1)) & (peak_val > 0.0)
    if np.any(interior):
        ji = j_best[interior]
        y0 = s_1d[ji - 1].astype(np.float64)
        y1 = s_1d[ji].astype(np.float64)
        y2 = s_1d[ji + 1].astype(np.float64)
        is_max = (y1 >= y0) & (y1 >= y2)
        denom = y0 - 2.0 * y1 + y2
        safe = is_max & (np.abs(denom) > 1e-12)
        sub_i = np.zeros_like(denom)
        sub_i[safe] = np.clip(0.5 * (y0[safe] - y2[safe]) / denom[safe], -0.5, 0.5)
        sub[interior] = sub_i

    t_peak_ms = (j_best.astype(np.float64) + sub) * 0.5
    raw_delta = np.clip((t_peak_ms - times_ms) / 5.0, -1.0, 1.0)
    gate = np.clip((peak_val - float(gate_lo)) / max(float(gate_hi) - float(gate_lo), 1e-6), 0.0, 1.0)
    return (raw_delta * gate).astype(np.float32)


@lru_cache(maxsize=8)
def _build_drum_3band_filters_cached(
    sample_rate: int,
    kick_lo_hz: float,
    kick_hi_hz: float,
    kick_punch_lo_hz: float,
    kick_punch_hi_hz: float,
    snare_lo_hz: float,
    snare_hi_hz: float,
    snare_wire_lo_hz: float,
    hat_hi_hz: float,
    crossover_order: int,
) -> np.ndarray:
    """Precompute exact zero-phase Linkwitz-Riley analytic filters ``(6, N//2 + 1)`` complex64.

    Row order:
      0: Kick sub+body ``[kick_lo, kick_hi]`` (``20–185 Hz``)
      1: Kick punch ``[kick_punch_lo, kick_punch_hi]`` (``90–220 Hz``, blended 0.25x for DnB kicks)
      2: Kick-harmonic bridge ``[kick_hi, snare_lo]`` (``185–340 Hz``, internal bleed cancel)
      3: Snare/Clap/Tom ``[snare_lo, snare_hi]`` (``340–2800 Hz``)
      4: Snare wire crack ``[snare_wire_lo, snare_hi]`` (``750–2800 Hz``, bright-snare immunity guard)
      5: Hi-Hat/Cymbal ``[snare_hi, hat_hi]`` (``2800–16000 Hz``)
    Uses exact boxcar-center phase alignment (``-11.5`` samples @ 48 kHz) so 2 kHz sample ``j`` is centered at ``j * 0.5000 ms``.
    """
    n_tot = _CHUNK_TOTAL_SAMPLES
    freqs = rfftfreq(n_tot, d=1.0 / float(sample_rate)).astype(np.float64)
    f_safe = np.maximum(freqs, 1e-6)
    p = 2.0 * float(crossover_order)

    br_lo = float(kick_hi_hz) if float(snare_lo_hz) > float(kick_hi_hz) * 1.05 else float(kick_hi_hz) * 0.8
    br_hi = float(snare_lo_hz) if float(snare_lo_hz) > float(kick_hi_hz) * 1.05 else float(snare_lo_hz) * 1.25

    h_kick = (1.0 / (1.0 + np.power(float(kick_lo_hz) / f_safe, 4.0))) * (
        1.0 / (1.0 + np.power(f_safe / float(kick_hi_hz), p))
    )
    h_punch = (1.0 / (1.0 + np.power(float(kick_punch_lo_hz) / f_safe, p))) * (
        1.0 / (1.0 + np.power(f_safe / float(kick_punch_hi_hz), p))
    )
    h_bridge = (1.0 / (1.0 + np.power(br_lo / f_safe, p))) * (
        1.0 / (1.0 + np.power(f_safe / br_hi, p))
    )
    h_snare = (1.0 / (1.0 + np.power(float(snare_lo_hz) / f_safe, p))) * (
        1.0 / (1.0 + np.power(f_safe / float(snare_hi_hz), p))
    )
    h_wire = (1.0 / (1.0 + np.power(float(snare_wire_lo_hz) / f_safe, p))) * (
        1.0 / (1.0 + np.power(f_safe / float(snare_hi_hz), p))
    )
    h_hat = (1.0 / (1.0 + np.power(float(snare_hi_hz) / f_safe, p))) * (
        1.0 / (1.0 + np.power(f_safe / float(hat_hi_hz), p))
    )
    phase = 2.0 * np.exp(-1j * 2.0 * np.pi * freqs * (11.5 / float(sample_rate)))

    h_bank = np.empty((6, freqs.size), dtype=np.complex64)
    for idx, h_mag in enumerate((h_kick, h_punch, h_bridge, h_snare, h_wire, h_hat)):
        h_c = h_mag * phase
        h_c[0] = 0.0
        h_c[-1] = 0.0
        h_bank[idx] = h_c.astype(np.complex64)
    h_bank.setflags(write=False)
    return h_bank


def _run_drums_3band_chunks(
    drums_wav: np.ndarray,
    norm_gain: float,
    h_bank: np.ndarray,
    out_env: np.ndarray,
    chunk_indices: range,
) -> None:
    """Compute zero-phase analytic drum band envelopes ``(B, T_2k)`` in 2.0 s overlap-save chunks."""
    n_tot = _CHUNK_TOTAL_SAMPLES
    n_half_p1 = n_tot // 2 + 1
    n_samples = drums_wav.size
    n_bands = h_bank.shape[0]
    t_2k_total = out_env.shape[1]
    gain_f32 = np.float32(norm_gain)

    chunk = np.empty(n_tot, dtype=np.float32)
    z_spec = np.zeros(n_tot, dtype=np.complex64)

    for c_idx in chunk_indices:
        s_valid = c_idx * _CHUNK_VALID_SAMPLES
        win_start = s_valid - _CHUNK_PAD_SAMPLES
        win_end = s_valid + _CHUNK_VALID_SAMPLES + _CHUNK_PAD_SAMPLES

        chunk.fill(0.0)
        lo = max(0, win_start)
        hi = min(n_samples, win_end)
        if hi > lo:
            np.multiply(drums_wav[lo:hi], gain_f32, out=chunk[lo - win_start : hi - win_start])

        x_rfft = rfft(chunk, workers=1)
        t0_2k = c_idx * _CHUNK_VALID_2KHZ
        t1_2k = min(t_2k_total, t0_2k + _CHUNK_VALID_2KHZ)
        valid_2k = t1_2k - t0_2k
        val_samples = valid_2k * _STRIDE_2KHZ

        for b in range(n_bands):
            np.multiply(x_rfft, h_bank[b], out=z_spec[:n_half_p1])
            z_spec[n_half_p1:] = 0.0
            z_t = ifft(z_spec, overwrite_x=True, workers=1)
            mag = np.abs(z_t[_CHUNK_PAD_SAMPLES : _CHUNK_PAD_SAMPLES + val_samples]).astype(np.float32, copy=False)
            out_env[b, t0_2k:t1_2k] = mag.reshape(valid_2k, _STRIDE_2KHZ).mean(axis=1)


def _extract_drums_3band_v44(
    drums_wav: np.ndarray,
    norm_gain: float,
    cfg: CochlearFrontendConfig,
    drums_active_2k: np.ndarray,
    drums_has_active: bool,
    drums_gate_10ms: np.ndarray,
    mix_scaled_rms_db: float,
    mix_fast_std: np.ndarray,
    times_ms: np.ndarray,
    *,
    ex: ThreadPoolExecutor | None,
    n_erb_w: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute v4.4 6D 3-band drum macro ``[kick_env, kick_slope, snare_env, snare_slope, hat_env, hat_slope]``.

    Implements DSP-R3.1 (per-band zero-lag alignment + SuperFlux 8 ms preceding-peak baseline killing
    ``+15 ms`` snare-wire tail steals) and DSP-R3.2 (forward-looking ``[-8,+14 ms]`` kick-dominance
    bleed cancel with ``750–2800 Hz`` upper snare-wire immunity guard, ``drum_kick_gamma=1.0`` brickwall
    headroom, and ``0.25x`` ``90–220 Hz`` DnB kick-punch blend).
    Returns ``(out_6d, fast_slope_3b_2k)`` where ``fast_slope_3b_2k`` drives ``peak_offset_drums``.
    """
    t_2k = max(1, (drums_wav.size + _STRIDE_2KHZ - 1) // _STRIDE_2KHZ)
    n_chunks = (drums_wav.size + _CHUNK_VALID_SAMPLES - 1) // _CHUNK_VALID_SAMPLES
    h_bank = _build_drum_3band_filters_cached(
        cfg.sample_rate,
        cfg.drum_kick_lo_hz,
        cfg.drum_kick_hi_hz,
        cfg.drum_kick_punch_lo_hz,
        cfg.drum_kick_punch_hi_hz,
        cfg.drum_snare_lo_hz,
        cfg.drum_snare_hi_hz,
        cfg.drum_snare_wire_lo_hz,
        cfg.drum_hat_hi_hz,
        cfg.drum_crossover_order,
    )
    env_6b = np.empty((6, t_2k), dtype=np.float32)

    if ex is None or n_erb_w <= 1:
        _run_drums_3band_chunks(drums_wav, norm_gain, h_bank, env_6b, range(n_chunks))
    else:
        futs = [
            ex.submit(_run_drums_3band_chunks, drums_wav, norm_gain, h_bank, env_6b, range(w, n_chunks, n_erb_w))
            for w in range(n_erb_w)
        ]
        for fut in futs:
            fut.result()

    # DSP-R3.2: Forward-looking [-8 ms, +14 ms] kick dominance + 750-2800 Hz snare-wire immunity guard
    eb_kick = env_6b[0]
    eb_punch = env_6b[1]
    eb_bridge = env_6b[2]
    eb_snare = env_6b[3]
    eb_wire = env_6b[4]
    eb_hat = env_6b[5]
    if t_2k >= 3 and cfg.drum_kick_cancel_alpha > 0.0:
        win_45 = min(45, t_2k)
        # Forward-looking [-8 ms, +14 ms] captures pre-kick beater click occurring 5 ms before sub-kick peak
        ek_win = _shift_1d_clamp(maximum_filter1d(eb_kick, size=win_45, mode="nearest"), 6)
        ebr_win = _shift_1d_clamp(maximum_filter1d(eb_bridge, size=win_45, mode="nearest"), 6)
        # Matched 45-sample snare window prevents an adjacent kick from erasing a real snare's leading edge
        es_win = maximum_filter1d(eb_snare, size=win_45, mode="nearest")
        ewire_win = maximum_filter1d(eb_wire, size=win_45, mode="nearest")

        r_k = ek_win / (es_win + np.float32(1e-6))
        r_wire = ewire_win / (ebr_win + np.float32(1e-6))
        mask_k = np.clip(
            (r_k - np.float32(cfg.drum_kick_cancel_ratio_lo))
            / np.float32(max(cfg.drum_kick_cancel_ratio_span, 1e-4)),
            np.float32(0.0),
            np.float32(1.0),
        )
        mask_wire = np.clip(
            (np.float32(cfg.drum_kick_cancel_wire_hi) - r_wire)
            / np.float32(max(cfg.drum_kick_cancel_wire_span, 1e-4)),
            np.float32(0.0),
            np.float32(1.0),
        )
        cancel = (
            np.minimum(
                np.float32(cfg.drum_kick_cancel_alpha) * ek_win,
                np.float32(cfg.drum_kick_cancel_bridge_mult) * ebr_win,
            )
            * (mask_k * mask_wire)
        )
        eb_snare_clean = np.maximum(np.float32(0.0), eb_snare - cancel)
    else:
        eb_snare_clean = eb_snare

    # Reference mix std floors per drum band (ERB groups: kick 0..2, snare 3..11, hat 12..15)
    mix_band_std_ref = (
        float(np.mean(mix_fast_std[:3])),
        float(np.mean(mix_fast_std[3:12])),
        float(np.mean(mix_fast_std[12:16])),
    )
    e_floor_3b = np.float32(10.0 ** ((float(mix_scaled_rms_db) - 46.0) / 20.0))
    band_thresh_db = max(-54.0, float(mix_scaled_rms_db) - 40.0)

    band_power_2k = np.empty(t_2k, dtype=np.float64)
    cs_3b = np.empty(t_2k + 41, dtype=np.float64)
    mean_3b = np.empty(t_2k, dtype=np.float64)
    gate_3b = np.empty(t_2k, dtype=np.float32)
    sf_scratch_3b = (
        np.empty(t_2k, dtype=np.float32),
        np.empty(t_2k, dtype=np.float32),
        np.empty(t_2k, dtype=np.float32),
        np.empty(t_2k, dtype=np.float32),
    )

    def _band_z_and_slope(
        eb: np.ndarray,
        gamma_val: float,
        std_ref: float,
        ahead_f: int,
        back_f: int,
        ahead_b: int,
        back_b: int,
        body_w: float,
        sf_w: float,
        *,
        min_std_override: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        np.square(eb, dtype=np.float64, out=band_power_2k)
        np.multiply(band_power_2k, 0.5, out=band_power_2k)
        band_rms_db_2k = _centered_power_rms_db_2khz(band_power_2k, win_ms=20.0, cs_buf=cs_3b, mean_buf=mean_3b)
        _stem_activity_gate_2khz(band_rms_db_2k, band_thresh_db, out=gate_3b)
        eff_gate_2k = drums_gate_10ms * gate_3b
        band_has_active = drums_has_active and bool(np.any(band_rms_db_2k > band_thresh_db))

        eb_floored = np.maximum(eb - e_floor_3b, np.float32(0.0))
        log_e = np.log1p(eb_floored * np.float32(gamma_val))
        std_floor = max(float(cfg.stem_std_floor_ratio) * std_ref, float(cfg.stem_std_floor_min), float(min_std_override))
        if band_has_active:
            act_vals = log_e[drums_active_2k]
            mean_b = float(act_vals.mean(dtype=np.float64))
            centered = act_vals - np.float32(mean_b)
            std_b = max(
                math.sqrt(max(0.0, float(np.dot(centered, centered)) / float(max(act_vals.size, 1)))),
                std_floor,
            )
            zb = ((log_e - np.float32(mean_b)) * np.float32(1.0 / std_b)).astype(np.float32, copy=False)
        else:
            std_b = max(1.0, std_floor)
            zb = (log_e * np.float32(1.0 / std_b)).astype(np.float32, copy=False)

        sl_tot = np.empty(t_2k, dtype=np.float32)
        sl_fast = np.empty(t_2k, dtype=np.float32)
        _superflux_multiscale_slope_1d(
            zb,
            ahead_f,
            back_f,
            ahead_b,
            back_b,
            body_w,
            sf_w,
            sl_tot,
            out_fast=sl_fast,
            scratch=sf_scratch_3b,
        )
        sl_tot *= eff_gate_2k
        sl_fast *= eff_gate_2k
        zb_gated = zb * eff_gate_2k
        return zb_gated, sl_tot, sl_fast, std_b

    # DSP-R6.3 & DSP-R5.1 per-band alignment:
    # Kick (20-160 Hz + 0.28x 90-180 Hz punch): excludes 180-220 Hz snare shell fundamental (locking brickwall accent >=0.9816
    #       and +11 pp real snare recall on nin_letting_you); delayed -3/-7 (-1.5/-3.5 ms) fast + -3/-13 body (0.85w) compensates
    #       narrower 160 Hz LR8 pre-ring -> <=0.34 ms drift across ALL 6 synthetic tracks on BOTH Dyn & BW+MP3!
    # Snare & Hat: +0.5/-1.5 ms fast + 4.0 ms (+0.5/-3.5 ms) body (0.45w) + 0.70 SuperFlux
    z_kick, s_kick, sf_kick, std_kick = _band_z_and_slope(
        eb_kick,
        cfg.drum_kick_gamma,
        mix_band_std_ref[0],
        -3,
        7,
        -3,
        13,
        0.85,
        cfg.drum_superflux_kick_weight,
    )
    if cfg.drum_kick_punch_blend > 0.0:
        _, s_punch, sf_punch, _ = _band_z_and_slope(
            eb_punch,
            cfg.drum_kick_gamma,
            mix_band_std_ref[0],
            -3,
            7,
            -3,
            13,
            0.85,
            cfg.drum_superflux_kick_weight,
            min_std_override=std_kick,
        )
        pb = np.float32(cfg.drum_kick_punch_blend)
        s_kick = s_kick + pb * s_punch
        sf_kick = sf_kick + pb * sf_punch

    z_snare, s_snare, sf_snare, _ = _band_z_and_slope(
        eb_snare_clean,
        cfg.drum_snare_gamma,
        mix_band_std_ref[1],
        1,
        3,
        1,
        7,
        0.45,
        cfg.drum_superflux_snare_weight,
    )
    z_hat, s_hat, sf_hat, _ = _band_z_and_slope(
        eb_hat,
        cfg.drum_hat_gamma,
        mix_band_std_ref[2],
        1,
        3,
        1,
        7,
        0.45,
        cfg.drum_superflux_snare_weight,
        min_std_override=max(0.25 * mix_band_std_ref[2], 0.12),
    )

    z_3b = np.stack([z_kick, z_snare, z_hat], axis=0)
    slope_3b = np.stack([s_kick, s_snare, s_hat], axis=0)
    fast_slope_3b = np.stack([sf_kick, sf_snare, sf_hat], axis=0)

    env_ev = _bin_max_pool_2khz(z_3b, times_ms, oob_mode="ignore")  # (L, 3)
    slope_ev = _bin_max_pool_2khz(slope_3b, times_ms, oob_mode="zero")  # (L, 3)

    out_6d = np.empty((times_ms.size, 6), dtype=np.float32)
    out_6d[:, 0] = env_ev[:, 0]
    out_6d[:, 1] = slope_ev[:, 0]
    out_6d[:, 2] = env_ev[:, 1]
    out_6d[:, 3] = slope_ev[:, 1]
    out_6d[:, 4] = env_ev[:, 2]
    out_6d[:, 5] = slope_ev[:, 2]
    return out_6d, fast_slope_3b


def _extract_stem_16group_features_v44(
    stem_wav: np.ndarray,
    norm_gain: float,
    mix_scaled_rms_db: float,
    bank: _CachedGammatoneBank,
    mix_fast_std: np.ndarray,
    mix_harm_std: np.ndarray,
    times_ms: np.ndarray,
    pos_2k: np.ndarray,
    pos_harm: np.ndarray,
    n_frames_100: int,
    cfg: CochlearFrontendConfig,
    *,
    stem_name: str,
    sigma_2khz: float,
    use_harm_decim: bool,
    ex: ThreadPoolExecutor | None,
    n_erb_w: int,
    return_peak_offset: bool = True,
) -> tuple[np.ndarray, np.ndarray, bool, np.ndarray, np.ndarray | None, np.ndarray]:
    """Compute v4.4 ``(L, 48)`` = ``[fast_self(16), harm_self(16), slope_peak_self(16)]`` for one stem.

    Implements DSP-R3.3 (relaxed quiet-stem mid/low gating + 40 ms sustained gate on vocals/other +
    strict >6 kHz 43.07 Hz STFT suppression + absent-stem global damping) and DSP-R3.4 (light 0.5/1.0 ms
    pre-smooth + causal-leaning 2 ms / 6 ms SuperFlux slopes eliminating -2.35 ms Gammatone early bias).
    Returns ``(stem_48d, active_2k, stem_has_active, stem_gate_10ms, peak_offset_or_none, e_raw_100_stem)``.
    """
    n_bands = N_ERB_BANDS
    t_2k = max(1, (stem_wav.size + _STRIDE_2KHZ - 1) // _STRIDE_2KHZ)
    n_chunks = (stem_wav.size + _CHUNK_VALID_SAMPLES - 1) // _CHUNK_VALID_SAMPLES
    e_stem = np.empty((n_bands, t_2k), dtype=np.float32)

    if ex is None or n_erb_w <= 1:
        _run_erb_chunks_band_major(stem_wav, norm_gain, bank, e_stem, range(n_chunks))
    else:
        futs = [
            ex.submit(_run_erb_chunks_band_major, stem_wav, norm_gain, bank, e_stem, range(w, n_chunks, n_erb_w))
            for w in range(n_erb_w)
        ]
        for fut in futs:
            fut.result()

    # DSP-R3.3: Mix-relative (-30 dB broadband) + stem-P95-relative (-26 dB) active floor & sustained 40 ms blip guard
    # Compute 2 kHz mean-square power ONCE per stem (reused for 10/20/40 ms RMS gates + 100 Hz macro energy)
    g_sq = float(norm_gain) * float(norm_gain)
    p_2k_stem = _wav_power_2khz(stem_wav, t_2k, scale_sq=g_sq)
    e_raw_100_stem = _raw_power_100hz_from_p2k(stem_wav, p_2k_stem, n_frames_100, scale_sq=g_sq)
    base_active_db = max(float(cfg.stem_active_dbfs), float(mix_scaled_rms_db) - 30.0)
    rms_db_100, _ = _smooth_power_100hz(e_raw_100_stem, win_frames=10)
    idx_100_for_2k = np.minimum(np.arange(t_2k, dtype=np.int64) // 20, max(0, n_frames_100 - 1))
    cs_stem = np.empty(t_2k + 81, dtype=np.float64)
    mean_stem = np.empty(t_2k, dtype=np.float64)
    rms_db_20ms_2k = _centered_power_rms_db_2khz(p_2k_stem, win_ms=20.0, cs_buf=cs_stem, mean_buf=mean_stem)
    rms_db_10ms_2k = _centered_power_rms_db_2khz(p_2k_stem, win_ms=10.0, cs_buf=cs_stem, mean_buf=mean_stem)
    pre_active_2k = rms_db_100[idx_100_for_2k] > base_active_db
    # DSP-R6.2 / DSP-R7.1: Tighter vocal broadband P95 floor (-22.0 dB vs -26.0 dB for other stems) keeps
    # heroic_remix [9760-11280] silent leak <= 0.10 while 10 dB narrower ERB offset prevents early formant clipping.
    p95_margin_db = float(cfg.vocal_p95_margin_db) if stem_name == "vocals" else 26.0
    if bool(np.any(pre_active_2k)):
        active_p95_db = float(np.percentile(rms_db_20ms_2k[pre_active_2k], 95))
        stem_active_db_eff = max(base_active_db, active_p95_db - p95_margin_db)
    else:
        active_p95_db = -120.0
        stem_active_db_eff = base_active_db
    active_2k = rms_db_100[idx_100_for_2k] > stem_active_db_eff
    stem_gate_10ms = _stem_activity_gate_2khz(rms_db_10ms_2k, stem_active_db_eff)
    stem_gate_20ms = _stem_activity_gate_2khz(rms_db_20ms_2k, stem_active_db_eff)

    if stem_name == "other":
        rms_db_40ms_2k = _centered_power_rms_db_2khz(p_2k_stem, win_ms=40.0, cs_buf=cs_stem, mean_buf=mean_stem)
        stem_gate_40ms = _stem_activity_gate_2khz(rms_db_40ms_2k, stem_active_db_eff)
        eff_stem_gate_slope = np.minimum(stem_gate_10ms, stem_gate_40ms)
        eff_stem_gate_env = np.minimum(stem_gate_20ms, stem_gate_40ms)
    elif stem_name == "vocals":
        # 20 ms gate on vocal slopes avoids delaying soft consonant-to-vowel attacks by +10..15 ms;
        # keep 40 ms sustained gate on vocal envelopes so silent vocal sections stay <= 0.10.
        rms_db_40ms_2k = _centered_power_rms_db_2khz(p_2k_stem, win_ms=40.0, cs_buf=cs_stem, mean_buf=mean_stem)
        stem_gate_40ms = _stem_activity_gate_2khz(rms_db_40ms_2k, stem_active_db_eff)
        eff_stem_gate_slope = np.minimum(stem_gate_10ms, stem_gate_20ms)
        eff_stem_gate_env = np.minimum(stem_gate_20ms, stem_gate_40ms)
    else:
        eff_stem_gate_slope = stem_gate_10ms
        eff_stem_gate_env = stem_gate_20ms

    n_harm = ((t_2k + _HARM_DECIM - 1) // _HARM_DECIM) if use_harm_decim else t_2k
    if use_harm_decim:
        idx_2k_harm = np.minimum(
            np.rint(np.arange(n_harm, dtype=np.float64) * float(_HARM_DECIM) + 0.5 * float(_HARM_DECIM - 1)).astype(
                np.int64
            ),
            t_2k - 1,
        )
        active_harm = active_2k[idx_2k_harm]
    else:
        idx_2k_harm = None
        active_harm = active_2k

    active_frac = float(np.mean(active_2k)) if t_2k > 0 else 0.0
    peak_20ms_db = float(np.max(rms_db_20ms_2k)) if t_2k > 0 else -120.0
    stem_has_active_2k = (active_frac >= 0.015) and (peak_20ms_db > stem_active_db_eff + 3.0)
    stem_has_active_harm = stem_has_active_2k and bool(np.any(active_harm))
    # Globally absent stem (e.g., silent 'other' in hardstyle or silent 'vocals' in instrumental):
    # damp residual single-blip Demucs leakage cleanly well below 0.35.
    absent_scale = np.float32(1.0) if stem_has_active_2k else np.float32(min(1.0, active_frac / 0.015) * 0.08)

    z_g_fast = np.empty((16, t_2k), dtype=np.float32)
    z_g_harm = np.empty((16, n_harm), dtype=np.float32)
    s_g_2k = np.empty((16, t_2k), dtype=np.float32)
    s_g_fast_2k = np.empty((16, t_2k), dtype=np.float32) if return_peak_offset else None

    gamma_f32 = np.float32(cfg.gamma)
    if stem_name == "drums":
        ahead_f, back_f = 1, 3
        ahead_b, back_b = 3, 9
        body_w = 0.70
        sf_w = 0.45
        smooth_sigma_2k = 0.0
    elif stem_name == "other":
        # DSP-R6.1: Zero-lag +1.0/-1.0 ms fast & +1.0/-4.0 ms (0.65w) body aligns Gammatone 'other' right onto ~+0.25 ms
        ahead_f, back_f = 2, 2
        ahead_b, back_b = 2, 8
        body_w = 0.65
        sf_w = float(cfg.harmonic_superflux_weight)
        smooth_sigma_2k = float(cfg.harmonic_other_smooth_ms) * 2.0
    elif stem_name == "vocals":
        # DSP-R7.1: Causal 0/-2 ms fast & +0.5/-5.5 ms (0.75w) body + 0.65 SuperFlux aligns vocal chops onto ~0.0 ms
        # with 26/26 recall and <=0.40 ms phase drift on both Dynamic & Brickwall+MP3 masters
        ahead_f, back_f = 0, 4
        ahead_b, back_b = 1, 11
        body_w = 0.75
        sf_w = 0.65
        smooth_sigma_2k = float(cfg.harmonic_vocal_smooth_ms) * 2.0
    else:
        # bass: +0.5/-1.5 ms fast & +1.0/-5.0 ms body slopes
        ahead_f, back_f = 1, 3
        ahead_b, back_b = 2, 10
        body_w = 0.70
        sf_w = float(cfg.harmonic_superflux_weight)
        smooth_sigma_2k = float(cfg.harmonic_other_smooth_ms) * 2.0

    floor_ratio = float(cfg.stem_std_floor_ratio)
    floor_min = float(cfg.stem_std_floor_min)
    # 2.8x calibrates 4-band mean one-sided Gammatone envelope to broadband RMS dBFS within ±1 dB
    e_floor_erb = np.float32((10.0 ** ((float(mix_scaled_rms_db) - 46.0) / 20.0)) / 2.8)
    if stem_has_active_2k:
        # DSP-R7.1: Individual <=6 kHz vocal ERB groups (1/16th spectrum) sit ~10 dB below broadband vocal RMS;
        # offsetting vocal grp_thresh_lo by vocal_erb_narrowband_offset_db prevents secondary formants from turning
        # on 18 ms late while broadband stem_active_db_eff + >6 kHz STFT hop gate keep all silent sections <= 0.10.
        nb_off = float(cfg.vocal_erb_narrowband_offset_db) if stem_name == "vocals" else 0.0
        grp_thresh_lo = max(-52.0, float(mix_scaled_rms_db) - (42.0 if stem_name == "vocals" else 40.0), active_p95_db - (p95_margin_db + nb_off))
    else:
        grp_thresh_lo = max(-48.0, float(mix_scaled_rms_db) - 32.0)
    grp_thresh_hi = max(-44.0, float(mix_scaled_rms_db) - 32.0)

    def _proc_stem_groups_v44(g0: int, g1: int) -> None:
        ef_tmp = np.empty(t_2k, dtype=np.float32)
        eg_acc = np.empty(t_2k, dtype=np.float32)
        grp_power_2k = np.empty(t_2k, dtype=np.float64)
        cs_buf = np.empty(t_2k + 41, dtype=np.float64)
        mean_buf = np.empty(t_2k, dtype=np.float64)
        grp_gate_2k = np.empty(t_2k, dtype=np.float32)
        comb_gate_slope_2k = np.empty(t_2k, dtype=np.float32)
        comb_gate_env_2k = np.empty(t_2k, dtype=np.float32)
        sf_scratch = (
            np.empty(t_2k, dtype=np.float32),
            np.empty(t_2k, dtype=np.float32),
            np.empty(t_2k, dtype=np.float32),
            np.empty(t_2k, dtype=np.float32),
        )
        for g in range(g0, g1):
            b0 = g * 4
            _align_single_band_2khz(e_stem[b0], float(bank.t_peak_sec[b0]), eg_acc)
            for off in range(1, 4):
                _align_single_band_2khz(e_stem[b0 + off], float(bank.t_peak_sec[b0 + off]), ef_tmp)
                eg_acc += ef_tmp
            eg_acc *= np.float32(0.25)

            # Per-ERB-group 20 ms activity gate (kills Demucs 43.07 Hz STFT hop blowup in empty >6 kHz bands)
            np.multiply(eg_acc, 2.8, dtype=np.float64, out=grp_power_2k)
            np.square(grp_power_2k, out=grp_power_2k)
            grp_rms_db_2k = _centered_power_rms_db_2khz(grp_power_2k, win_ms=20.0, cs_buf=cs_buf, mean_buf=mean_buf)
            fc_grp = float(np.mean(bank.fc_hz[b0 : b0 + 4]))
            is_hi_stft = fc_grp > 6000.0
            g_thresh = grp_thresh_hi if is_hi_stft else grp_thresh_lo
            grp_floor_ratio = max(floor_ratio, 0.25) if is_hi_stft else floor_ratio
            grp_floor_min = max(floor_min, 0.15) if is_hi_stft else floor_min
            _stem_activity_gate_2khz(grp_rms_db_2k, g_thresh, out=grp_gate_2k)
            np.multiply(eff_stem_gate_slope, grp_gate_2k, out=comb_gate_slope_2k)
            np.multiply(eff_stem_gate_env, grp_gate_2k, out=comb_gate_env_2k)
            if absent_scale < np.float32(1.0):
                comb_gate_slope_2k *= absent_scale
                comb_gate_env_2k *= absent_scale
            comb_gate_harm = comb_gate_env_2k[idx_2k_harm] if idx_2k_harm is not None else comb_gate_env_2k

            # Perceptual amplitude floor subtraction before log1p
            np.maximum(eg_acc - e_floor_erb, np.float32(0.0), out=eg_acc)

            eg_harm = _smooth_harm_1d(eg_acc, sigma_2khz, use_harm_decim)
            eg_harm *= gamma_f32
            np.log1p(eg_harm, out=eg_harm)
            std_floor_h = max(grp_floor_ratio * float(mix_harm_std[g]), grp_floor_min)
            if stem_has_active_harm:
                ah = eg_harm[active_harm]
                mh = float(ah.mean(dtype=np.float64))
                ch = ah - np.float32(mh)
                sh = max(math.sqrt(max(0.0, float(np.dot(ch, ch)) / float(max(ah.size, 1)))), std_floor_h)
                eg_harm -= np.float32(mh)
                eg_harm *= np.float32(1.0 / sh)
            else:
                sh = max(1.0, std_floor_h)
                eg_harm *= np.float32(1.0 / sh)
            eg_harm *= comb_gate_harm
            z_g_harm[g] = eg_harm

            # DSP-R4.3: light zero-phase harmonic-beating pre-smooth on vocals ONLY (0.5 ms; 0.0 ms on drums/other/bass)
            if smooth_sigma_2k > 0.0 and t_2k >= 4:
                eg_work = gaussian_filter1d(eg_acc, sigma=smooth_sigma_2k, mode="nearest").astype(
                    np.float32, copy=False
                )
                np.maximum(eg_work, np.float32(0.0), out=eg_work)
            else:
                eg_work = eg_acc

            eg_work *= gamma_f32
            np.log1p(eg_work, out=eg_work)
            std_floor_f = max(grp_floor_ratio * float(mix_fast_std[g]), grp_floor_min)
            if stem_has_active_2k:
                af = eg_work[active_2k]
                mf = float(af.mean(dtype=np.float64))
                cf = af - np.float32(mf)
                sf = max(math.sqrt(max(0.0, float(np.dot(cf, cf)) / float(max(af.size, 1)))), std_floor_f)
                eg_work -= np.float32(mf)
                eg_work *= np.float32(1.0 / sf)
            else:
                sf = max(1.0, std_floor_f)
                eg_work *= np.float32(1.0 / sf)

            # Compute SuperFlux multi-scale slope BEFORE noise-floor gating so silent-to-active edges stay clean
            fast_dst = s_g_fast_2k[g] if s_g_fast_2k is not None else None
            _superflux_multiscale_slope_1d(
                eg_work,
                ahead_f,
                back_f,
                ahead_b,
                back_b,
                body_w,
                sf_w,
                s_g_2k[g],
                out_fast=fast_dst,
                scratch=sf_scratch,
            )
            s_g_2k[g] *= comb_gate_slope_2k
            if fast_dst is not None:
                fast_dst *= comb_gate_slope_2k
            eg_work *= comb_gate_env_2k
            z_g_fast[g] = eg_work

    if ex is None or t_2k < 16_000:
        _proc_stem_groups_v44(0, 16)
    else:
        n_gw = min(8, n_erb_w)
        step = max(1, (16 + n_gw - 1) // n_gw)
        futs_g = [ex.submit(_proc_stem_groups_v44, g0, min(16, g0 + step)) for g0 in range(0, 16, step)]
        for fut in futs_g:
            fut.result()

    out = np.empty((times_ms.size, 48), dtype=np.float32)
    out[:, :16] = _interp_band_major(z_g_fast, pos_2k)
    out[:, 16:32] = _interp_band_major(z_g_harm, pos_harm)
    out[:, 32:48] = _bin_max_pool_2khz(s_g_2k, times_ms, oob_mode="zero")

    peak_off: np.ndarray | None = None
    if return_peak_offset and s_g_fast_2k is not None:
        t_peak_grp_ms = bank.t_peak_sec.reshape(16, 4).mean(axis=1) * 1000.0
        grp_w = (1.0 / (1.0 + t_peak_grp_ms / 8.0)).astype(np.float32)
        grp_w *= np.float32(1.0 / max(float(grp_w.max()), 1e-6))
        s_1d = _topk_mean_2khz(s_g_fast_2k, k=2, weights=grp_w)
        peak_off = _compute_subframe_peak_offset(
            s_1d,
            times_ms,
            gate_lo=cfg.peak_offset_gate_lo,
            gate_hi=cfg.peak_offset_gate_hi,
        )
    return out, active_2k, stem_has_active_2k, stem_gate_10ms, peak_off, e_raw_100_stem


# ---------------------------------------------------------------------------
# Main Stage-1 Entry Point
# ---------------------------------------------------------------------------


def extract_cochlear_events(
    waveform: np.ndarray,
    config: CochlearFrontendConfig | None = None,
    *,
    sample_rate: int | None = None,
    trigger_variant: Literal["A1", "A2", "A3"] | None = None,
    demucs_variant: Literal["D0", "D1"] | None = None,
    theta_trig: float | None = None,
    theta_pitch: float | None = None,
    m_max: int | None = None,
    m_max_a3: int | None = None,
    frontend_version: Literal["v4.0", "v4.2", "v4.3", "v4.4"] | None = None,
    max_workers: int | None = None,
) -> CochlearFrontendOutput:
    """Run frozen Stage-1 cochlear frontend producing ``(times_ms, acoustic_u)``.

    Parameters
    ----------
    waveform:
        Canonical 48 kHz ``float32`` waveform:
        - ``(S,)`` for ``D0`` (mix only);
        - ``(5, S)`` in locked order ``("mix", "drums", "bass", "vocals", "other")`` for ``D1``.
    config:
        Optional :class:`CochlearFrontendConfig`. Individual keyword arguments override
        fields on ``config`` when provided.

    Returns
    -------
    CochlearFrontendOutput
        Strictly increasing ``float64`` timestamps ``times_ms (L,)`` anchored at
        ``[0.0, ..., duration_ms + 1.0]`` and ``float32`` payload ``acoustic_u`` of shape
        ``(L, 216)`` (``D0``) or ``(L, 344)`` (``D1``).
    """
    base = config if config is not None else CochlearFrontendConfig()
    overrides = {
        "sample_rate": sample_rate,
        "trigger_variant": trigger_variant,
        "demucs_variant": demucs_variant,
        "theta_trig": theta_trig,
        "theta_pitch": theta_pitch,
        "m_max": m_max,
        "m_max_a3": m_max_a3,
        "frontend_version": frontend_version,
    }
    if any(v is not None for v in overrides.values()):
        merged = asdict(base)
        for k, v in overrides.items():
            if v is not None:
                merged[k] = v
        cfg = CochlearFrontendConfig(**merged)
    else:
        cfg = base

    raw = np.asarray(waveform, dtype=np.float32)
    if cfg.demucs_variant == "D0":
        if raw.ndim != 1:
            raise ValueError(
                f"D0 requires 1D mono waveform (S,), got shape={raw.shape} (ndim={raw.ndim})"
            )
        mix = np.ascontiguousarray(raw, dtype=np.float32)
        stems: tuple[np.ndarray, ...] = ()
    else:
        if raw.ndim != 2 or raw.shape[0] != 5:
            raise ValueError(
                f"D1 requires 5-channel waveform (5, S) in order {STEM_CHANNEL_ORDER}, "
                f"got shape={raw.shape}"
            )
        mix = np.ascontiguousarray(raw[0], dtype=np.float32)
        stems = tuple(np.ascontiguousarray(raw[idx], dtype=np.float32) for idx in range(1, 5))

    n_samples = mix.size
    if n_samples == 0:
        raise ValueError("waveform must be non-empty")

    duration_ms = float(n_samples) / float(cfg.sample_rate) * 1000.0
    if cfg.frontend_version in ("v4.2", "v4.3", "v4.4"):
        norm_gain = compute_perceptual_loudness_gain(mix, sample_rate=cfg.sample_rate)
    else:
        norm_gain = compute_loudness_norm_gain(mix)

    bank = _build_gammatone_bank_cached(cfg.sample_rate, cfg.n_erb_bands, cfg.f_min_hz, cfg.f_max_hz)
    chroma_res = _build_chroma_resources_cached(cfg.sample_rate)

    t_2k = max(1, (n_samples + _STRIDE_2KHZ - 1) // _STRIDE_2KHZ)
    n_chunks = (n_samples + _CHUNK_VALID_SAMPLES - 1) // _CHUNK_VALID_SAMPLES
    n_frames_100 = 1 + n_samples // _CHROMA_HOP

    e_buf = np.empty((cfg.n_erb_bands, t_2k), dtype=np.float32)
    chroma_100 = np.empty((n_frames_100, N_CHROMA_BANDS), dtype=np.float32)

    use_harm_decim = t_2k >= 64
    n_harm = ((t_2k + _HARM_DECIM - 1) // _HARM_DECIM) if use_harm_decim else t_2k
    z_harm = np.empty((cfg.n_erb_bands, n_harm), dtype=np.float32)

    need_d1 = cfg.demucs_variant == "D1"
    mix_fast_mean = np.zeros(16, dtype=np.float64) if need_d1 else None
    mix_fast_std = np.ones(16, dtype=np.float64) if need_d1 else None
    mix_harm_mean = np.zeros(16, dtype=np.float64) if need_d1 else None
    mix_harm_std = np.ones(16, dtype=np.float64) if need_d1 else None

    need_trigger = cfg.trigger_variant in ("A1", "A2")
    need_pitch = cfg.trigger_variant == "A2"

    gamma_f32 = np.float32(cfg.gamma)
    sigma_2khz = float(cfg.sigma_harm_ms) * (_FS_2KHZ / 1000.0)
    alpha_ref = np.float32(1.0 - math.exp(-0.5 / float(cfg.tau_ref_ema_ms)))
    b_ref = np.array([alpha_ref], dtype=np.float32)
    a_ref = np.array([1.0, -(1.0 - float(alpha_ref))], dtype=np.float32)

    if max_workers is not None and int(max_workers) <= 0:
        raise ValueError(f"max_workers must be positive when provided, got {max_workers}")
    cpu_n = max(1, os.cpu_count() or 1)
    cap_w = cpu_n if max_workers is None else min(cpu_n, int(max_workers))
    use_threads = n_chunks >= 4 and cap_w >= 2
    n_erb_w = min(8, n_chunks, cap_w) if use_threads else 1
    n_band_w = min(8, cap_w) if (use_threads and t_2k >= 16_000) else 1

    s_trig_parts: list[np.ndarray | None] = [None] * n_band_w

    def _process_group_slice(wi: int, g0: int, g1: int) -> None:
        s_acc = np.zeros(t_2k, dtype=np.float32) if need_trigger else None
        if not need_d1:
            # Fast L2-cache-resident single-band path for D0 (1.44 MB/worker instead of 11.5 MB)
            ef = np.empty(t_2k, dtype=np.float32)
            for b in range(g0 * 4, g1 * 4):
                eu = e_buf[b]
                ep = lfilter(b_ref, a_ref, eu).astype(np.float32, copy=False) if need_trigger else None
                _align_single_band_2khz(eu, float(bank.t_peak_sec[b]), ef)

                eh = _smooth_harm_1d(ef, sigma_2khz, use_harm_decim)
                eh *= gamma_f32
                np.log1p(eh, out=eh)
                _znorm_inplace_get_stats(eh)
                z_harm[b] = eh

                ef *= gamma_f32
                np.log1p(ef, out=ef)

                if need_trigger:
                    assert ep is not None and s_acc is not None
                    ep *= gamma_f32
                    np.log1p(ep, out=ep)
                    np.subtract(ef, ep, out=ep)
                    np.maximum(ep, np.float32(0.0), out=ep)
                    s_acc += ep

                mf = float(ef.mean(dtype=np.float64))
                np.subtract(ef, np.float32(mf), out=eu)
                sf_std = max(math.sqrt(max(0.0, float(np.dot(eu, eu)) / float(t_2k))), 1e-4)
                eu *= np.float32(1.0 / sf_std)
            s_trig_parts[wi] = s_acc
            return

        # D1 path: compute 4-band mix group stats BEFORE log1p while keeping bit-exact mix features
        ef_grp = [np.empty(t_2k, dtype=np.float32) for _ in range(4)]
        for g in range(g0, g1):
            b0 = g * 4
            ep_grp: list[np.ndarray | None] = [None, None, None, None]
            for off in range(4):
                b = b0 + off
                eu = e_buf[b]
                if need_trigger:
                    ep_grp[off] = lfilter(b_ref, a_ref, eu).astype(np.float32, copy=False)
                _align_single_band_2khz(eu, float(bank.t_peak_sec[b]), ef_grp[off])

            assert mix_fast_mean is not None and mix_fast_std is not None
            assert mix_harm_mean is not None and mix_harm_std is not None
            eg_fast = (ef_grp[0] + ef_grp[1] + ef_grp[2] + ef_grp[3]) * np.float32(0.25)
            eg_harm = _smooth_harm_1d(eg_fast, sigma_2khz, use_harm_decim)
            eg_harm *= gamma_f32
            np.log1p(eg_harm, out=eg_harm)
            mix_harm_mean[g], mix_harm_std[g] = _znorm_inplace_get_stats(eg_harm)

            eg_fast *= gamma_f32
            np.log1p(eg_fast, out=eg_fast)
            mix_fast_mean[g], mix_fast_std[g] = _znorm_inplace_get_stats(eg_fast)

            for off in range(4):
                b = b0 + off
                ef = ef_grp[off]
                eu = e_buf[b]

                eh = _smooth_harm_1d(ef, sigma_2khz, use_harm_decim)
                eh *= gamma_f32
                np.log1p(eh, out=eh)
                _znorm_inplace_get_stats(eh)
                z_harm[b] = eh

                ef *= gamma_f32
                np.log1p(ef, out=ef)

                if need_trigger:
                    ep = ep_grp[off]
                    assert ep is not None and s_acc is not None
                    ep *= gamma_f32
                    np.log1p(ep, out=ep)
                    np.subtract(ef, ep, out=ep)
                    np.maximum(ep, np.float32(0.0), out=ep)
                    s_acc += ep

                mf = float(ef.mean(dtype=np.float64))
                np.subtract(ef, np.float32(mf), out=eu)
                sf_std = max(math.sqrt(max(0.0, float(np.dot(eu, eu)) / float(t_2k))), 1e-4)
                eu *= np.float32(1.0 / sf_std)

        s_trig_parts[wi] = s_acc

    def _compute_pitch_salience_2k() -> np.ndarray:
        if n_frames_100 < 2:
            return np.zeros(t_2k, dtype=np.float32)
        alpha_c = np.float32(1.0 - math.exp(-10.0 / float(cfg.tau_chroma_ema_ms)))
        c_past = lfilter(
            np.array([alpha_c], dtype=np.float32),
            np.array([1.0, -(1.0 - float(alpha_c))], dtype=np.float32),
            chroma_100,
            axis=0,
        ).astype(np.float32, copy=False)
        s_pitch_100 = np.linalg.norm(chroma_100 - c_past, axis=1).astype(np.float64)
        t_c = np.arange(n_frames_100, dtype=np.float64) * 10.0
        cs = CubicSpline(t_c, s_pitch_100, extrapolate=False)
        t_2k_ms = np.arange(t_2k, dtype=np.float64) * 0.5
        vals = cs(t_2k_ms)
        np.nan_to_num(vals, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        np.maximum(vals, 0.0, out=vals)
        return vals.astype(np.float32, copy=False)

    max_pool_workers = max(n_erb_w, n_band_w)
    ex: ThreadPoolExecutor | None = (
        ThreadPoolExecutor(max_workers=max_pool_workers) if use_threads else None
    )
    try:
        # Step 1: Fused overlap-save ERB filterbank + 100 Hz n_fft=8192-equivalent 12 kHz Chroma
        if ex is None:
            _run_erb_chunks_band_major(
                mix,
                norm_gain,
                bank,
                e_buf,
                range(n_chunks),
                chroma_res=chroma_res,
                out_chroma=chroma_100,
                n_chunks_total=n_chunks,
            )
        else:
            futs = [
                ex.submit(
                    _run_erb_chunks_band_major,
                    mix,
                    norm_gain,
                    bank,
                    e_buf,
                    range(w, n_chunks, n_erb_w),
                    chroma_res=chroma_res,
                    out_chroma=chroma_100,
                    n_chunks_total=n_chunks,
                )
                for w in range(n_erb_w)
            ]
            for fut in futs:
                fut.result()

        # Step 2: Causal EMA, group-delay alignment, E_harm smoothing, Z-norm + parallel S_pitch
        s_pitch_2k: np.ndarray | None = None
        if ex is None or n_band_w <= 1:
            _process_group_slice(0, 0, 16)
            if need_pitch:
                s_pitch_2k = _compute_pitch_salience_2k()
        else:
            g_step = max(1, (16 + n_band_w - 1) // n_band_w)
            futs2 = []
            for wi in range(n_band_w):
                g0 = wi * g_step
                g1 = min(16, g0 + g_step)
                if g0 < g1:
                    futs2.append(ex.submit(_process_group_slice, wi, g0, g1))
            if need_pitch:
                s_pitch_2k = _compute_pitch_salience_2k()
            for fut in futs2:
                fut.result()

        # Step 3: Event timestamp emission (A1 / A2 async trigger or A3 uniform 100 Hz control)
        if cfg.trigger_variant == "A3":
            times_ms = _build_a3_uniform_timestamps(duration_ms, m_max_a3=cfg.m_max_a3)
            n_triggered = 0
            n_heartbeats = 0
        else:
            s_trig_f64 = np.zeros(t_2k, dtype=np.float64)
            for part in s_trig_parts:
                if part is not None:
                    s_trig_f64 += part
            s_trig = (s_trig_f64 * (1.0 / float(cfg.n_erb_bands))).astype(np.float32)

            s_norm = s_trig * np.float32(1.0 / float(cfg.theta_trig))
            if need_pitch and s_pitch_2k is not None:
                np.maximum(s_norm, s_pitch_2k * np.float32(1.0 / float(cfg.theta_pitch)), out=s_norm)

            times_ms, n_triggered, n_heartbeats = _build_async_timestamps(
                s_norm,
                duration_ms,
                m_max=cfg.m_max,
                tau_max_ms=cfg.tau_max_ms,
                refractory_samples=cfg.refractory_samples_2khz,
            )

        # Step 4: Assemble exact BeatGrid-independent acoustic_u payload
        n_events = times_ms.size
        acoustic_u = np.empty((n_events, cfg.acoustic_dim), dtype=np.float32)

        pos_2k = times_ms * 2.0  # 2 kHz -> 0.5 ms per sample
        if use_harm_decim:
            pos_harm = (pos_2k - 0.5 * float(_HARM_DECIM - 1)) / float(_HARM_DECIM)
        else:
            pos_harm = pos_2k
        pos_chroma = times_ms * 0.1  # 100 Hz -> 10.0 ms per frame

        fast_ev = _interp_band_major(e_buf, pos_2k)
        acoustic_u[:, :64] = fast_ev
        acoustic_u[:, 64:128] = _interp_band_major(z_harm, pos_harm)
        acoustic_u[:, 192:216] = _interp_time_major(chroma_100, pos_chroma)

        if cfg.frontend_version == "v4.4":
            lag_fast = int(round(float(cfg.slope_lag_ms) * 2.0))
            lag_body = int(round(float(cfg.slope_body_lag_ms) * 2.0))
            body_w = float(cfg.slope_body_weight)

            g_sq = float(norm_gain) * float(norm_gain)
            p_2k_mix = _wav_power_2khz(mix, t_2k, scale_sq=g_sq)
            n_full_2k_mix = min(n_samples // _STRIDE_2KHZ, t_2k)
            mix_ss = float(np.sum(p_2k_mix[:n_full_2k_mix])) * float(_STRIDE_2KHZ)
            if n_full_2k_mix * _STRIDE_2KHZ < n_samples:
                rem_m = mix[n_full_2k_mix * _STRIDE_2KHZ :].astype(np.float64, copy=False)
                mix_ss += float(np.dot(rem_m, rem_m)) * g_sq
            mix_scaled_rms = math.sqrt(max(0.0, mix_ss / float(n_samples)))
            mix_scaled_rms_db = (
                20.0 * math.log10(max(mix_scaled_rms, 1e-6)) if mix_scaled_rms > 0.0 else -120.0
            )
            mix_e_raw_100 = _raw_power_100hz_from_p2k(mix, p_2k_mix, n_frames_100, scale_sq=g_sq)
            # Zero-phase 10 ms (±5 ms) raw-waveform brake gate prevents low-ERB Gammatone -19 ms pre-ringing
            mix_10ms_db = _centered_power_rms_db_2khz(p_2k_mix, win_ms=10.0)
            mix_brake_gate = _stem_activity_gate_2khz(mix_10ms_db, mix_scaled_rms_db - 42.0)

            mix_slope_2k = np.empty((cfg.n_erb_bands, t_2k), dtype=np.float32)
            mix_fast_slope_2k = np.empty((cfg.n_erb_bands, t_2k), dtype=np.float32)
            mix_sf_scratch = (
                np.empty(t_2k, dtype=np.float32),
                np.empty(t_2k, dtype=np.float32),
                np.empty(t_2k, dtype=np.float32),
                np.empty(t_2k, dtype=np.float32),
            )
            for b in range(cfg.n_erb_bands):
                _centered_multiscale_slope_1d(
                    e_buf[b],
                    lag_fast,
                    lag_body,
                    body_w,
                    mix_slope_2k[b],
                    out_fast=mix_fast_slope_2k[b],
                    symmetric=False,
                    scratch=mix_sf_scratch,
                )
            mix_slope_2k *= mix_brake_gate[None, :]
            mix_fast_slope_2k *= mix_brake_gate[None, :]
            acoustic_u[:, 128:192] = _bin_max_pool_2khz(mix_slope_2k, times_ms, oob_mode="zero")

            mix_band_w = (1.0 / (1.0 + (bank.t_peak_sec * 1000.0) / 8.0)).astype(np.float32)
            mix_band_w *= np.float32(1.0 / max(float(mix_band_w.max()), 1e-6))
            s_1d_mix = _topk_mean_2khz(mix_fast_slope_2k, k=4, weights=mix_band_w)
            peak_offset_mix = _compute_subframe_peak_offset(
                s_1d_mix,
                times_ms,
                gate_lo=cfg.peak_offset_gate_lo,
                gate_hi=cfg.peak_offset_gate_hi,
            )

            if need_d1:
                assert mix_fast_std is not None and mix_harm_std is not None
                drums_active_2k: np.ndarray | None = None
                drums_has_active: bool = False
                drums_gate_10ms: np.ndarray | None = None
                stem_peak_offsets: list[np.ndarray] = [peak_offset_mix]
                stem_e_raw_100: list[np.ndarray | None] = [None, None, None, None]
                for s_idx, stem_wav in enumerate(stems):
                    col0 = ACOUSTIC_DIM_D0 + s_idx * 48
                    stem_feat, active_2k_s, has_act_s, gate_10ms_s, stem_po, s_e_raw_100 = _extract_stem_16group_features_v44(
                        stem_wav,
                        norm_gain,
                        mix_scaled_rms_db,
                        bank,
                        mix_fast_std,
                        mix_harm_std,
                        times_ms,
                        pos_2k,
                        pos_harm,
                        n_frames_100,
                        cfg,
                        stem_name=STEM_CHANNEL_ORDER[s_idx + 1],
                        sigma_2khz=sigma_2khz,
                        use_harm_decim=use_harm_decim,
                        ex=ex,
                        n_erb_w=n_erb_w,
                        return_peak_offset=(s_idx != 0),
                    )
                    acoustic_u[:, col0 : col0 + 48] = stem_feat
                    stem_e_raw_100[s_idx] = s_e_raw_100
                    if s_idx == 0:
                        drums_active_2k = active_2k_s
                        drums_has_active = has_act_s
                        drums_gate_10ms = gate_10ms_s
                        stem_peak_offsets.append(np.zeros(n_events, dtype=np.float32))
                    else:
                        assert stem_po is not None
                        stem_peak_offsets.append(stem_po)

                macro_100 = _extract_v42_macro_features_100hz(
                    mix,
                    stems,
                    norm_gain,
                    n_frames_100,
                    sample_rate=cfg.sample_rate,
                    precomputed_mix_e_raw=mix_e_raw_100,
                    precomputed_stem_e_raw=tuple(stem_e_raw_100),
                )

                # 408:418 v4.2 macro (10D)
                acoustic_u[:, 408:418] = _interp_time_major(macro_100, pos_chroma)

                # 418:424 Drums 3-subband zero-phase macro (6D) + cymbal-guarded peak_offset_drums
                assert drums_active_2k is not None and drums_gate_10ms is not None
                drums_3b_6d, drums_3b_fast_slope_2k = _extract_drums_3band_v44(
                    stems[0],
                    norm_gain,
                    cfg,
                    drums_active_2k,
                    drums_has_active,
                    drums_gate_10ms,
                    mix_scaled_rms_db,
                    mix_fast_std,
                    times_ms,
                    ex=ex,
                    n_erb_w=n_erb_w,
                )
                acoustic_u[:, 418:424] = drums_3b_6d

                # DSP-R3.1 Cymbal guard: prevent cymbal wash (hat) from hijacking kick/snare timing
                s_1d_drums = np.maximum(
                    drums_3b_fast_slope_2k[0] * np.float32(1.15),
                    np.maximum(
                        drums_3b_fast_slope_2k[1],
                        drums_3b_fast_slope_2k[2] * np.float32(0.35),
                    ),
                )
                stem_peak_offsets[1] = _compute_subframe_peak_offset(
                    s_1d_drums,
                    times_ms,
                    gate_lo=cfg.peak_offset_gate_lo,
                    gate_hi=cfg.peak_offset_gate_hi,
                )

                # 424:429 Sub-frame 0.5 ms peak offsets (mix, drums, bass, vocals, other)
                for p_idx, p_arr in enumerate(stem_peak_offsets):
                    acoustic_u[:, 424 + p_idx] = p_arr
            else:
                # D0 v4.4 (221D): 216 mix + 4 macro_mix + 1 peak_offset_mix
                macro_100 = _extract_v42_macro_features_100hz(
                    mix,
                    stems,
                    norm_gain,
                    n_frames_100,
                    sample_rate=cfg.sample_rate,
                    precomputed_mix_e_raw=mix_e_raw_100,
                )
                acoustic_u[:, 216:220] = _interp_time_major(macro_100, pos_chroma)
                acoustic_u[:, 220] = peak_offset_mix
        else:
            pos_2k_lag = np.maximum(0.0, times_ms - float(cfg.slope_lag_ms)) * 2.0
            fast_lag = _interp_band_major(e_buf, pos_2k_lag)
            np.subtract(fast_ev, fast_lag, out=acoustic_u[:, 128:192])
            np.maximum(acoustic_u[:, 128:192], np.float32(0.0), out=acoustic_u[:, 128:192])

            # Step 5: Optional D1 4-stem 16-group [fast_env(16) + harm_env(16)] x 4 standardized with mix stats
            if need_d1:
                assert mix_fast_mean is not None and mix_fast_std is not None
                assert mix_harm_mean is not None and mix_harm_std is not None
                for s_idx, stem_wav in enumerate(stems):
                    col0 = ACOUSTIC_DIM_D0 + s_idx * 32
                    acoustic_u[:, col0 : col0 + 32] = _extract_stem_16group_features(
                        stem_wav,
                        norm_gain,
                        bank,
                        mix_fast_mean,
                        mix_fast_std,
                        mix_harm_mean,
                        mix_harm_std,
                        pos_2k,
                        pos_harm,
                        gamma=cfg.gamma,
                        sigma_2khz=sigma_2khz,
                        use_harm_decim=use_harm_decim,
                        ex=ex,
                        n_erb_w=n_erb_w,
                    )

            # Step 6: Optional v4.2/v4.3 macro-energy (4 mix dims) + D1 stem-dominance (6 stem dims)
            if cfg.frontend_version in ("v4.2", "v4.3"):
                macro_100 = _extract_v42_macro_features_100hz(
                    mix,
                    stems,
                    norm_gain,
                    n_frames_100,
                    sample_rate=cfg.sample_rate,
                )
                base_dim = ACOUSTIC_DIM_D1 if need_d1 else ACOUSTIC_DIM_D0
                acoustic_u[:, base_dim:] = _interp_time_major(macro_100, pos_chroma)
    finally:
        if ex is not None:
            ex.shutdown(wait=True)

    return CochlearFrontendOutput(
        times_ms=times_ms,
        acoustic_u=acoustic_u,
        duration_ms=duration_ms,
        trigger_variant=cfg.trigger_variant,
        demucs_variant=cfg.demucs_variant,
        n_triggered_peaks=n_triggered,
        n_heartbeats=n_heartbeats,
        cfg_hash=cfg.cfg_hash(),
    )


__all__ = [
    "ACOUSTIC_DIM_D0",
    "ACOUSTIC_DIM_D0_V42",
    "ACOUSTIC_DIM_D0_V43",
    "ACOUSTIC_DIM_D0_V44",
    "ACOUSTIC_DIM_D0_V44_STAGE1",
    "ACOUSTIC_DIM_D1",
    "ACOUSTIC_DIM_D1_V42",
    "ACOUSTIC_DIM_D1_V43",
    "ACOUSTIC_DIM_D1_V44",
    "ACOUSTIC_DIM_D1_V44_STAGE1",
    "CANONICAL_SAMPLE_RATE",
    "FRONTEND_VERSIONS",
    "M_MAX_A3",
    "M_MAX_ASYNC",
    "N_CHROMA_BANDS",
    "N_ERB_BANDS",
    "STEM_CHANNEL_ORDER",
    "TAU_MAX_HEARTBEAT_MS",
    "V44_CHANNEL_SLICES",
    "V44_D0_CHANNEL_SLICES",
    "V44_D1_CHANNEL_SLICES",
    "CochlearFrontendConfig",
    "CochlearFrontendOutput",
    "apply_a_weighting_48k",
    "compute_loudness_norm_gain",
    "compute_perceptual_loudness_gain",
    "erb_center_frequencies",
    "extract_chroma_100hz",
    "extract_cochlear_events",
    "extract_erb_envelopes_2khz",
    "frontend_cfg_hash",
    "gammatone_bandwidth_hz",
    "gammatone_peak_delay_sec",
    "get_v44_channel_map",
]
