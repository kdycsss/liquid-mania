"""Gate G0.5 DAW Ground-Truth Frontend Audit Bench & Synthetic Stress Suite (Liquid-Mania v4.4).

Glass-box evaluation harness that feeds ONLY rendered stereo mix audio (dynamic -14 LUFS and
brickwalled -5 LUFS + 192 kbps MP3 round-trip) through Pillar A (htdemucs_ft) -> Pillar B
(cochlear_v4_4 429D/441D acoustic_u) and quantitatively scores the exact final acoustic tensor
against 100% ground-truth isolated dry stems & MIDI/synthetic onset timestamps.

Strict isolation invariants:
- ZERO ground-truth stem leakage into the model frontend path (mix only enters Demucs + Cochlear).
- ZERO module-level torch, demucs, torchaudio, huggingface_hub, ncps, or beat_this imports.
- All temp files and report outputs stay off C: (use E:\\liquid_mania_v4\\tmp and reports).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import time
from typing import Any, Callable, Literal

import numpy as np
from scipy.signal import butter, find_peaks, resample_poly, sosfilt, sosfiltfilt
from scipy.stats import spearmanr

from liquid_mania.v4.dataset import audio_loader
from liquid_mania.v4.dataset.schema import STEM_ORDER
from liquid_mania.v4.model import cochlear_async

CANONICAL_SR: int = 48000
DEMUCS_SR: int = 44100

# Locked Gate G0.5 ultra-strict metric thresholds (SPEC-v4_4 Rev 3, board #45)
GATE_G05_THRESHOLDS: dict[str, tuple[Literal["le", "ge"], float]] = {
    # Category 1: Timing & Phase
    "onset_lag_median_ms": ("le", 1.5),
    "onset_lag_p90_ms": ("le", 3.5),
    "onset_lag_p99_ms": ("le", 6.0),
    "subframe_peak_offset_mae_ms": ("le", 0.8),
    "phase_drift_across_song_ms": ("le", 0.5),
    # Category 2: Critical Onset / Accent ("踩音")
    "primary_kick_recall_10ms": ("ge", 0.995),
    "primary_snare_clap_recall_10ms": ("ge", 0.990),
    "masked_fill_recall_15ms": ("ge", 0.980),
    "masked_fill_snr": ("ge", 3.5),
    "fast_roll_separation_rate": ("ge", 0.980),
    "accent_tier_pairwise_acc": ("ge", 0.980),
    "accent_tier_spearman": ("ge", 0.90),
    "brake_stop_clean_rate": ("ge", 0.990),
    "melody_lead_attack_recall_15ms": ("ge", 0.950),
    "melody_lead_foreground_recall_15ms": ("ge", 0.980),
    "vocal_attack_recall_15ms": ("ge", 0.950),
    # Category 3: Isolation & Contrast
    "stem_bleed_false_alarm": ("le", 0.020),
    "kick_to_snare_leakage": ("le", 0.050),
    "active_snare_z_min": ("ge", 1.2),
    "silent_stem_noise_ceiling": ("le", 0.35),
}

# Locked detection thresholds (shared identically between recall and bleed false-alarm — zero gaming!)
ONSET_PEAK_THRESH_DRUM: float = 0.40
ONSET_PEAK_PROM_DRUM: float = 0.18
ONSET_PEAK_THRESH_MELODY: float = 0.38
ONSET_PEAK_PROM_MELODY: float = 0.15
ONSET_PEAK_THRESH_VOCAL: float = 0.38
ONSET_PEAK_PROM_VOCAL: float = 0.15

# Canonical inoqx - JUNE 11-fill probe coordinates (0-indexed m*4 + b, verified on stems_5ch.npy)
JUNE_BPM: float = 205.0007
JUNE_OFFSET_MS: float = 76.0
JUNE_11_FILLS: tuple[tuple[int, int], ...] = (
    (19, 3),
    (27, 3),
    (31, 2),
    (33, 3),
    (37, 3),
    (39, 2),
    (39, 3),
    (43, 3),
    (55, 3),
    (57, 3),
    (79, 3),
)

# Locked fallback channel map matching SPEC-v4_4 Rev 3 §3.2 (used if cochlear_async map helper unavailable)
_LOCKED_V44_D1_SLICES: dict[str, slice] = {
    "mix_fast": slice(0, 64),
    "mix_harm": slice(64, 128),
    "mix_slope": slice(128, 192),
    "mix_chroma": slice(192, 216),
    "drums_fast": slice(216, 232),
    "drums_harm": slice(232, 248),
    "drums_slope": slice(248, 264),
    "bass_fast": slice(264, 280),
    "bass_harm": slice(280, 296),
    "bass_slope": slice(296, 312),
    "vocals_fast": slice(312, 328),
    "vocals_harm": slice(328, 344),
    "vocals_slope": slice(344, 360),
    "other_fast": slice(360, 376),
    "other_harm": slice(376, 392),
    "other_slope": slice(392, 408),
    "macro_v42": slice(408, 418),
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

_LOCKED_V42_D1_SLICES: dict[str, slice] = {
    "mix_fast": slice(0, 64),
    "mix_harm": slice(64, 128),
    "mix_slope": slice(128, 192),
    "mix_chroma": slice(192, 216),
    "drums_fast": slice(216, 232),
    "drums_harm": slice(232, 248),
    "bass_fast": slice(248, 264),
    "bass_harm": slice(264, 280),
    "vocals_fast": slice(280, 296),
    "vocals_harm": slice(296, 312),
    "other_fast": slice(312, 328),
    "other_harm": slice(328, 344),
    "macro_v42": slice(344, 354),
}


# ---------------------------------------------------------------------------
# Dataclasses for Ground-Truth Benchmarks & Forensic Records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GroundTruthEvent:
    """Single sample-accurate ground-truth musical onset."""

    time_ms: float
    stem: Literal["drums", "bass", "vocals", "other"]
    sub_role: str  # kick, snare, tom, hat, crash, bass, lead, piano, vocal_chop, other
    tags: tuple[str, ...] = ()
    db_rel: float = 0.0
    accent_tier: int | None = None
    velocity: float = 1.0


@dataclass(frozen=True)
class RollPairGT:
    """Ground-truth rapid double-hit pair for fast roll valley-separation evaluation."""

    t1_ms: float
    t2_ms: float
    sub_role: Literal["snare", "kick"]
    subdivision_label: str  # e.g. "1/4_62.5ms", "1/6_41.7ms", "1/8_31.25ms"


@dataclass(frozen=True)
class BrakeWindowGT:
    """Ground-truth abrupt silence brake/stop window."""

    t_stop_ms: float
    t_resume_ms: float
    label: str = "brake"


@dataclass(frozen=True)
class SilentSectionGT:
    """Ground-truth mid-track silent stem section (e.g., drumless break or vocal-free instrumental)."""

    stem: Literal["drums", "bass", "vocals", "other"]
    t_start_ms: float
    t_end_ms: float
    label: str = "silent_section"


@dataclass
class AuditTrack:
    """Container for one ground-truth track (synthetic or real DAW multitrack)."""

    track_id: str
    suite: Literal["synthetic_suite", "real_daw_multitracks"]
    bpm: float | None
    duration_ms: float
    gt_stems_mono_48k: dict[str, np.ndarray]  # keys: drums, bass, vocals, other (+ optional kick/snare/hat)
    mix_stereo_48k: np.ndarray  # (2, S) raw unmastered stereo sum (for dynamic/brickwall rendering)
    events: list[GroundTruthEvent]
    roll_pairs: list[RollPairGT] = field(default_factory=list)
    brake_windows: list[BrakeWindowGT] = field(default_factory=list)
    silent_sections: list[SilentSectionGT] = field(default_factory=list)
    kick_only_times_ms: list[float] = field(default_factory=list)
    canonical_slice_ms: tuple[float, float] = (1000.0, 1600.0)
    mix_dynamic_path: Path | None = None
    mix_brickwall_mp3_path: Path | None = None
    source_meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class EventDiagnostic:
    """Per-event diagnostic record retained for Top-5 failure forensic slice dumping."""

    track_id: str
    suite: str
    master_type: str
    kind: Literal["miss", "lag_outlier", "bleed", "brake_fail", "silent_noise"]
    severity: float
    time_ms: float
    stem: str
    sub_role: str
    detail: str
    t_pred_ms: float | None = None
    lag_ms: float | None = None
    peak_val: float | None = None


@dataclass
class TrackRunArtifacts:
    """Cached raw/separated/acoustic arrays for rendering high-res forensic Markdown slices."""

    track: AuditTrack
    master_type: str
    mix_mono_48k: np.ndarray
    separated_5ch_48k: np.ndarray  # (5, S): mix, drums, bass, vocals, other
    times_ms: np.ndarray
    acoustic_u: np.ndarray
    channel_map: dict[str, slice]
    metrics: dict[str, Any]
    diagnostics: list[EventDiagnostic]


SeparatorFn = Callable[[np.ndarray, int], np.ndarray]


# ---------------------------------------------------------------------------
# Channel Map Resolution (Zero Hardcoded Magic Indices)
# ---------------------------------------------------------------------------


def _normalize_slice(val: Any) -> slice:
    if isinstance(val, slice):
        return val
    if isinstance(val, int):
        return slice(val, val + 1)
    if isinstance(val, (tuple, list)) and len(val) == 2:
        return slice(int(val[0]), int(val[1]))
    raise ValueError(f"Unsupported channel slice descriptor: {val!r}")


def resolve_channel_map(
    frontend_version: str = "v4.4",
    demucs_variant: Literal["D0", "D1"] = "D1",
) -> dict[str, slice]:
    """Resolve named acoustic_u slices directly from cochlear_async when exported."""
    if frontend_version in ("v4.2", "v4.3"):
        if demucs_variant == "D1":
            return dict(_LOCKED_V42_D1_SLICES)
        return {
            "mix_fast": slice(0, 64),
            "mix_harm": slice(64, 128),
            "mix_slope": slice(128, 192),
            "mix_chroma": slice(192, 216),
            "macro_v42": slice(216, 220),
        }

    # Prefer authoritative channel map exported by cochlear_async (owned by @frontend-dsp)
    raw_map: dict[str, Any] | None = None
    getter = getattr(cochlear_async, "get_v44_channel_map", None)
    if callable(getter):
        try:
            raw_map = getter(demucs_variant)
        except TypeError:
            raw_map = getter(demucs_variant=demucs_variant)
    elif hasattr(cochlear_async, "V44_CHANNEL_SLICES"):
        candidate = getattr(cochlear_async, "V44_CHANNEL_SLICES")
        if isinstance(candidate, dict):
            if demucs_variant in candidate and isinstance(candidate[demucs_variant], dict):
                raw_map = candidate[demucs_variant]
            else:
                raw_map = candidate

    out = dict(_LOCKED_V44_D1_SLICES) if demucs_variant == "D1" else {
        "mix_fast": slice(0, 64),
        "mix_harm": slice(64, 128),
        "mix_slope": slice(128, 192),
        "mix_chroma": slice(192, 216),
        "macro_mix": slice(216, 220),
        "peak_offset_mix": slice(220, 221),
    }
    if raw_map is not None:
        for k, v in raw_map.items():
            if isinstance(v, (slice, int, tuple, list)):
                out[str(k)] = _normalize_slice(v)
    return out


# ---------------------------------------------------------------------------
# ITU-R BS.1770-4 Loudness & Dual-Master Stress Pipeline
# ---------------------------------------------------------------------------


def _k_weighting_48k(wav: np.ndarray) -> np.ndarray:
    """Apply exact ITU-R BS.1770-4 K-weighting pre-filter + RLB high-pass at 48 kHz."""
    # Exact BS.1770-4 coefficients for fs = 48000 Hz
    sos = np.array(
        [
            [1.53512485958697, -2.69169618940638, 1.19839281085285, 1.0, -1.69065929318241, 0.73248077421585],
            [1.0, -2.0, 1.0, 1.0, -1.99004745483398, 0.99007225036621],
        ],
        dtype=np.float64,
    )
    arr = np.asarray(wav, dtype=np.float64)
    if arr.ndim == 1:
        return sosfilt(sos, arr)
    return sosfilt(sos, arr, axis=-1)


def measure_lufs(wav: np.ndarray, sr: int = CANONICAL_SR) -> float:
    """Measure ITU-R BS.1770-4 gated integrated loudness in LUFS (48 kHz mono or stereo)."""
    arr = np.asarray(wav, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.shape[1] == 0:
        return -120.0
    if sr != CANONICAL_SR:
        arr = np.stack([resample_poly(ch, CANONICAL_SR, sr) for ch in arr], axis=0)

    kw = _k_weighting_48k(arr)
    win = int(round(0.400 * CANONICAL_SR))  # 400 ms block
    hop = int(round(0.100 * CANONICAL_SR))  # 100 ms hop (75% overlap)
    n = kw.shape[1]
    if n < win:
        ms = float(np.sum(np.mean(kw**2, axis=1)))
        return -120.0 if ms <= 1e-18 else float(-0.691 + 10.0 * math.log10(ms))

    # Vectorized 400 ms block mean square across channels
    sq = np.sum(kw**2, axis=0)
    csum = np.concatenate([[0.0], np.cumsum(sq)])
    starts = np.arange(0, n - win + 1, hop, dtype=np.int64)
    block_ms = (csum[starts + win] - csum[starts]) / float(win)
    block_lufs = np.where(block_ms > 1e-18, -0.691 + 10.0 * np.log10(np.maximum(block_ms, 1e-18)), -120.0)

    abs_mask = block_lufs > -70.0
    if not np.any(abs_mask):
        return -120.0
    ungated_ms = float(np.mean(block_ms[abs_mask]))
    rel_thresh = -0.691 + 10.0 * math.log10(max(ungated_ms, 1e-18)) - 10.0
    rel_mask = abs_mask & (block_lufs > rel_thresh)
    final_ms = float(np.mean(block_ms[rel_mask])) if np.any(rel_mask) else ungated_ms
    return float(-0.691 + 10.0 * math.log10(max(final_ms, 1e-18)))


def _rms_dbfs(wav: np.ndarray) -> float:
    arr = np.asarray(wav, dtype=np.float64)
    if arr.size == 0:
        return -120.0
    rms = math.sqrt(float(np.mean(arr * arr)))
    if rms <= 1e-12:
        return -120.0
    return float(20.0 * math.log10(rms))


def _compute_zero_phase_peak_env(stereo_48k: np.ndarray) -> np.ndarray:
    """Compute base symmetric 3 ms lookahead peak envelope (0.000 ms group delay)."""
    from scipy.ndimage import maximum_filter1d, uniform_filter1d

    peak = np.max(np.abs(np.asarray(stereo_48k, dtype=np.float64)), axis=0)
    env = maximum_filter1d(peak, size=145, mode="nearest")  # ~3.02 ms @ 48 kHz
    return uniform_filter1d(env, size=97, mode="nearest")  # ~2.02 ms symmetric smoothing


def _zero_phase_brickwall_limit(
    stereo_48k: np.ndarray,
    drive_db: float,
    ceiling: float = 0.966,
    *,
    base_env: np.ndarray | None = None,
) -> np.ndarray:
    """Zero-phase lookahead peak limiter + soft-knee ceiling (0.000 ms group delay!)."""
    gain = 10.0 ** (drive_db / 20.0)
    x = np.asarray(stereo_48k, dtype=np.float64) * gain
    env = (_compute_zero_phase_peak_env(stereo_48k) if base_env is None else base_env) * gain

    # Blend peak-envelope limiting with soft-knee saturation so full-scale reaches true ceiling (-0.3 dBFS)
    gr = np.where(env > ceiling, (ceiling / np.maximum(env, 1e-9)) ** 0.65, 1.0)
    y = x * gr[None, :]
    knee = 0.82 * ceiling
    headroom = max(ceiling - knee, 1e-6)
    ay = np.abs(y)
    over = ay > knee
    y_out = np.where(
        over,
        np.sign(y) * (knee + headroom * np.tanh((ay - knee) / headroom)),
        y,
    )
    return y_out.astype(np.float32, copy=False)


def render_dynamic_master(
    stereo_48k: np.ndarray,
    *,
    target_lufs: float = -14.0,
    ceiling_dbfs: float = -1.0,
) -> np.ndarray:
    """Normalize stereo 48 kHz audio to clean -14 LUFS dynamic master (zero time shift)."""
    x = np.asarray(stereo_48k, dtype=np.float64)
    cur = measure_lufs(x)
    if cur <= -100.0:
        return x.astype(np.float32)
    gain = 10.0 ** ((target_lufs - cur) / 20.0)
    y = x * gain
    ceiling = 10.0 ** (ceiling_dbfs / 20.0)
    pk = float(np.max(np.abs(y)))
    if pk > ceiling:
        y = _zero_phase_brickwall_limit(y, drive_db=0.0, ceiling=ceiling).astype(np.float64)
    return y.astype(np.float32, copy=False)


def render_brickwall_master(
    stereo_48k: np.ndarray,
    *,
    target_lufs: float = -5.0,
    ceiling_dbfs: float = -0.6,
) -> np.ndarray:
    """Drive stereo 48 kHz mix through zero-phase brickwall limiter to -5.0 LUFS."""
    x = np.asarray(stereo_48k, dtype=np.float64)
    cur = measure_lufs(x)
    if cur <= -100.0:
        return x.astype(np.float32)
    ceiling = 10.0 ** (ceiling_dbfs / 20.0)
    base_env = _compute_zero_phase_peak_env(x)
    lo, hi = (target_lufs - cur) - 4.0, (target_lufs - cur) + 36.0
    best_y = _zero_phase_brickwall_limit(x, drive_db=target_lufs - cur, ceiling=ceiling, base_env=base_env)
    for _ in range(10):
        mid = 0.5 * (lo + hi)
        cand = _zero_phase_brickwall_limit(x, drive_db=mid, ceiling=ceiling, base_env=base_env)
        lufs = measure_lufs(cand)
        best_y = cand
        if abs(lufs - target_lufs) <= 0.15:
            break
        if lufs < target_lufs:
            lo = mid
        else:
            hi = mid
    return best_y.astype(np.float32, copy=False)


def _write_wav_float32(path: Path, stereo_48k: np.ndarray, sr: int = CANONICAL_SR) -> None:
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(stereo_48k, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[0] == 2:
        arr = arr.T
    sf.write(str(path), arr, sr, subtype="FLOAT")


def mp3_roundtrip_stereo_44k1_and_mono_48k(
    stereo_48k: np.ndarray,
    *,
    tmp_dir: Path,
    tag: str,
    bitrate: str = "192k",
) -> tuple[np.ndarray, np.ndarray]:
    """Encode 48 kHz stereo -> 192 kbps MP3 (libmp3lame) and decode via production ffmpeg path."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    wav_path = tmp_dir / f"{tag}_in.wav"
    mp3_path = tmp_dir / f"{tag}_192k.mp3"
    n_target = stereo_48k.shape[1]
    try:
        _write_wav_float32(wav_path, stereo_48k, sr=CANONICAL_SR)
        proc = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(wav_path),
                "-c:a",
                "libmp3lame",
                "-b:a",
                bitrate,
                str(mp3_path),
            ],
            capture_output=True,
            timeout=60.0,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg mp3 encode failed: {proc.stderr.decode('utf-8', errors='replace')}")
        mono_48k = audio_loader.decode_file_mono_48k(mp3_path)
        stereo_44k1 = audio_loader.decode_file_stereo_44k1(mp3_path)
    finally:
        for p in (wav_path, mp3_path):
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass

    # Match exact sample count
    if mono_48k.shape[0] > n_target:
        mono_48k = mono_48k[:n_target].copy()
    elif mono_48k.shape[0] < n_target:
        mono_48k = np.pad(mono_48k, (0, n_target - mono_48k.shape[0]))
    return stereo_44k1.astype(np.float32, copy=False), mono_48k.astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# Pure-Python Standard MIDI File (.mid) Onset Parser (Zero Extra Deps)
# ---------------------------------------------------------------------------


_GM_KICK_NOTES: frozenset[int] = frozenset({35, 36})
_GM_SNARE_NOTES: frozenset[int] = frozenset({37, 38, 39, 40})
_GM_TOM_NOTES: frozenset[int] = frozenset({41, 43, 45, 47, 48, 50})
_GM_HAT_NOTES: frozenset[int] = frozenset({42, 44, 46, 49, 51, 52, 55, 57, 59})


def _read_vlq(data: bytes, pos: int) -> tuple[int, int]:
    val = 0
    while pos < len(data):
        b = data[pos]
        pos += 1
        val = (val << 7) | (b & 0x7F)
        if not (b & 0x80):
            break
    return val, pos


def _classify_midi_track_stem(track_name: str, note_pitch_median: float) -> tuple[Literal["drums", "bass", "vocals", "other"], str]:
    nm = track_name.lower()
    if any(k in nm for k in ("drum", "kick", "snare", "perc", "kit", "hat", "cymbal")):
        if "kick" in nm:
            return "drums", "kick"
        if "snare" in nm or "clap" in nm:
            return "drums", "snare"
        return "drums", "drums"
    if any(k in nm for k in ("vox", "vocal", "voice", "sing", "choir")):
        return "vocals", "vocal"
    if any(k in nm for k in ("bass", "sub", "808")):
        return "bass", "bass"
    if any(k in nm for k in ("piano", "keys", "epiano", "rhodes")):
        return "other", "piano"
    if any(k in nm for k in ("lead", "synth", "arp", "guitar", "melody", "pluck", "bell")):
        return "other", "lead"
    if note_pitch_median < 46.0:
        return "bass", "bass"
    return "other", "lead"


def parse_midi_onsets(mid_path: Path) -> list[GroundTruthEvent]:
    """Parse Standard MIDI File (Format 0/1) into sample-exact GroundTruthEvent list."""
    raw = Path(mid_path).read_bytes()
    if len(raw) < 14 or raw[:4] != b"MThd":
        raise ValueError(f"Invalid MIDI header in {mid_path}")
    hdr_len = struct.unpack(">I", raw[4:8])[0]
    _fmt, n_tracks, division = struct.unpack(">HHH", raw[8:14])
    if division & 0x8000:
        raise ValueError(f"SMPTE MIDI time division unsupported in {mid_path}")
    tpq = max(1, int(division))

    pos = 8 + hdr_len
    tempo_changes: list[tuple[int, int]] = [(0, 500_000)]  # (tick, us_per_quarter)
    raw_notes: list[tuple[int, int, int, int, str]] = []  # (tick, ch, pitch, vel, trk_name)

    for _ in range(n_tracks):
        if pos + 8 > len(raw) or raw[pos : pos + 4] != b"MTrk":
            break
        trk_len = struct.unpack(">I", raw[pos + 4 : pos + 8])[0]
        trk_end = min(len(raw), pos + 8 + trk_len)
        p = pos + 8
        tick = 0
        running_status = 0
        trk_name = ""
        while p < trk_end:
            delta, p = _read_vlq(raw, p)
            tick += delta
            if p >= trk_end:
                break
            status = raw[p]
            if status < 0x80:
                status = running_status
            else:
                p += 1
                if status < 0xF0:
                    running_status = status

            if status == 0xFF:  # Meta event
                if p >= trk_end:
                    break
                meta_type = raw[p]
                p += 1
                mlen, p = _read_vlq(raw, p)
                mdata = raw[p : p + mlen]
                p += mlen
                if meta_type == 0x51 and len(mdata) == 3:
                    us_per_q = (mdata[0] << 16) | (mdata[1] << 8) | mdata[2]
                    tempo_changes.append((tick, max(1, us_per_q)))
                elif meta_type == 0x03:
                    trk_name = mdata.decode("utf-8", errors="ignore").strip()
            elif status in (0xF0, 0xF7):  # SysEx
                slen, p = _read_vlq(raw, p)
                p += slen
            else:
                ev_type = status & 0xF0
                ch = status & 0x0F
                if ev_type in (0xC0, 0xD0):
                    p += 1
                elif ev_type in (0x80, 0x90, 0xA0, 0xB0, 0xE0):
                    if p + 1 >= trk_end:
                        break
                    d1 = raw[p]
                    d2 = raw[p + 1]
                    p += 2
                    if ev_type == 0x90 and d2 > 0:
                        raw_notes.append((tick, ch, d1, d2, trk_name))
                else:
                    break
        pos = trk_end

    # Build piecewise-linear tick -> milliseconds tempo map
    tempo_changes.sort(key=lambda x: x[0])
    dedup_tempo: list[tuple[int, int]] = []
    for tk, us in tempo_changes:
        if dedup_tempo and dedup_tempo[-1][0] == tk:
            dedup_tempo[-1] = (tk, us)
        else:
            dedup_tempo.append((tk, us))

    seg_ticks: list[int] = [dedup_tempo[0][0]]
    seg_ms: list[float] = [0.0]
    seg_us: list[int] = [dedup_tempo[0][1]]
    for tk, us in dedup_tempo[1:]:
        dt_ticks = tk - seg_ticks[-1]
        cur_ms = seg_ms[-1] + (dt_ticks * seg_us[-1]) / (tpq * 1000.0)
        seg_ticks.append(tk)
        seg_ms.append(cur_ms)
        seg_us.append(us)

    def _tick_to_ms(tk: int) -> float:
        idx = 0
        for i in range(len(seg_ticks) - 1, -1, -1):
            if tk >= seg_ticks[i]:
                idx = i
                break
        return seg_ms[idx] + ((tk - seg_ticks[idx]) * seg_us[idx]) / (tpq * 1000.0)

    # Group median pitch per track name to assist classification
    pitches_by_trk: dict[str, list[int]] = {}
    for _, ch, pitch, _, tname in raw_notes:
        if ch != 9:
            pitches_by_trk.setdefault(tname, []).append(pitch)

    events: list[GroundTruthEvent] = []
    for tk, ch, pitch, vel, tname in raw_notes:
        t_ms = _tick_to_ms(tk)
        v_norm = float(vel) / 127.0
        if ch == 9:
            if pitch in _GM_KICK_NOTES:
                events.append(GroundTruthEvent(t_ms, "drums", "kick", ("primary_kick",), 0.0, None, v_norm))
            elif pitch in _GM_SNARE_NOTES:
                events.append(GroundTruthEvent(t_ms, "drums", "snare", ("primary_snare",), 0.0, None, v_norm))
            elif pitch in _GM_TOM_NOTES:
                events.append(GroundTruthEvent(t_ms, "drums", "tom", ("primary_snare",), 0.0, None, v_norm))
            elif pitch in _GM_HAT_NOTES:
                events.append(GroundTruthEvent(t_ms, "drums", "hat", ("hat",), 0.0, None, v_norm))
            else:
                events.append(GroundTruthEvent(t_ms, "drums", "drums", (), 0.0, None, v_norm))
        else:
            med_p = float(np.median(pitches_by_trk.get(tname, [60])))
            stem, role = _classify_midi_track_stem(tname, med_p)
            tags: tuple[str, ...] = ()
            if stem == "other":
                tags = ("melody_attack", "foreground_melody") if v_norm >= 0.55 else ("melody_attack",)
            elif stem == "vocals":
                tags = ("vocal_attack",)
            events.append(GroundTruthEvent(t_ms, stem, role, tags, 0.0, None, v_norm))

    events.sort(key=lambda e: e.time_ms)
    return events


# ---------------------------------------------------------------------------
# Deterministic 48 kHz Synthetic Rhythm-Game Stress Suite (6 Brutal Fixtures)
# ---------------------------------------------------------------------------


def _place_stereo(buf: np.ndarray, sig: np.ndarray, start_sample: int, gain: float = 1.0) -> None:
    """Add stereo (2, N) signal into buffer (2, S) at exact sample offset."""
    if start_sample >= buf.shape[1] or gain == 0.0:
        return
    s0 = max(0, start_sample)
    src0 = max(0, -start_sample)
    n = min(buf.shape[1] - s0, sig.shape[1] - src0)
    if n <= 0:
        return
    buf[:, s0 : s0 + n] += (sig[:, src0 : src0 + n] * np.float32(gain))


def _synth_kick(
    duration_s: float = 0.24,
    *,
    f_start: float = 132.0,
    f_end: float = 47.0,
    pitch_tau_s: float = 0.022,
    decay_tau_s: float = 0.075,
    sat: float = 1.35,
    sr: int = CANONICAL_SR,
) -> np.ndarray:
    """Zero-latency punchy EDM/Hardstyle kick cleanly confined below 145 Hz (zero pre-ringing)."""
    n = int(round(duration_s * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    inst_freq = f_end + (f_start - f_end) * np.exp(-t / pitch_tau_s)
    phase = 2.0 * math.pi * np.cumsum(inst_freq) / float(sr)
    # 0.4 ms linear ramp at sample 0 prevents >150 Hz click while preserving 0.0 ms attack alignment
    ramp = np.minimum(1.0, t / 0.0004)
    env = ramp * np.exp(-t / decay_tau_s)
    # Pure sub/low body + gentle 2nd harmonic strictly kept below 150 Hz crossover
    body = np.sin(phase) + 0.12 * np.sin(2.0 * phase) * np.exp(-t / 0.020)
    wav = np.tanh(sat * body * env) / math.tanh(sat)
    # Hard fade last 5 ms
    fade = min(n, int(0.005 * sr))
    wav[-fade:] *= np.linspace(1.0, 0.0, fade)
    out = np.stack([wav, wav], axis=0).astype(np.float32)
    return out


def _synth_snare(
    rng: np.random.Generator,
    duration_s: float = 0.16,
    *,
    body_f0: float = 225.0,
    body_f1: float = 175.0,
    decay_tau_s: float = 0.042,
    sr: int = CANONICAL_SR,
) -> np.ndarray:
    """Zero-latency crisp snare (150-2400 Hz) with pre-filtered stereo wires + sample-0 envelope."""
    n = int(round(duration_s * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    ramp = np.minimum(1.0, t / 0.0004)
    # Pre-filter longer noise buffer and slice middle so envelope starts at EXACT sample 0 (0.0 ms delay!)
    pad = 1024
    raw_noise = rng.standard_normal((2, n + 2 * pad))
    sos_bp = butter(4, [420.0, 2350.0], btype="bandpass", fs=sr, output="sos")
    wires = sosfiltfilt(sos_bp, raw_noise, axis=1)[:, pad : pad + n]
    wires /= max(float(np.std(wires)), 1e-6)

    # Tonal shell body (225 -> 175 Hz)
    f_body = body_f1 + (body_f0 - body_f1) * np.exp(-t / 0.015)
    ph = 2.0 * math.pi * np.cumsum(f_body) / float(sr)
    body = np.sin(ph) * np.exp(-t / 0.032)

    wire_env = np.exp(-t / decay_tau_s)
    # Slight stereo correlation so Demucs recognizes natural studio snare
    w_mono = 0.65 * wires[0] + 0.35 * wires[1]
    w_l = 0.72 * w_mono + 0.28 * wires[0]
    w_r = 0.72 * w_mono + 0.28 * wires[1]
    sig_l = ramp * (0.58 * body + 0.52 * w_l * wire_env)
    sig_r = ramp * (0.58 * body + 0.52 * w_r * wire_env)
    out = np.stack([sig_l, sig_r], axis=0)
    pk = float(np.max(np.abs(out)))
    if pk > 1e-9:
        out = out / pk
    fade = min(n, int(0.005 * sr))
    out[:, -fade:] *= np.linspace(1.0, 0.0, fade)[None, :]
    return out.astype(np.float32)


def _synth_tom(
    rng: np.random.Generator,
    duration_s: float = 0.18,
    *,
    f0: float = 340.0,
    f1: float = 195.0,
    decay_tau_s: float = 0.055,
    sr: int = CANONICAL_SR,
) -> np.ndarray:
    """Zero-latency punchy rack tom (195-1800 Hz) for rhythm-game double-1/4th fills."""
    n = int(round(duration_s * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    ramp = np.minimum(1.0, t / 0.0004)
    freq = f1 + (f0 - f1) * np.exp(-t / 0.025)
    ph = 2.0 * math.pi * np.cumsum(freq) / float(sr)
    body = (np.sin(ph) + 0.32 * np.sin(2.0 * ph) * np.exp(-t / 0.025)) * np.exp(-t / decay_tau_s)

    pad = 1024
    raw_n = rng.standard_normal((2, n + 2 * pad))
    sos = butter(4, [550.0, 2100.0], btype="bandpass", fs=sr, output="sos")
    stick = sosfiltfilt(sos, raw_n, axis=1)[:, pad : pad + n]
    stick /= max(float(np.std(stick)), 1e-6)
    stick_env = np.exp(-t / 0.014)

    out = ramp[None, :] * (0.78 * body[None, :] + 0.32 * stick * stick_env[None, :])
    pk = float(np.max(np.abs(out)))
    if pk > 1e-9:
        out /= pk
    fade = min(n, int(0.005 * sr))
    out[:, -fade:] *= np.linspace(1.0, 0.0, fade)[None, :]
    return out.astype(np.float32)


def _synth_hat(
    rng: np.random.Generator,
    duration_s: float = 0.09,
    *,
    decay_tau_s: float = 0.018,
    is_crash: bool = False,
    sr: int = CANONICAL_SR,
) -> np.ndarray:
    """Zero-latency crisp hi-hat or crash cymbal (> 4.5 kHz)."""
    n = int(round(duration_s * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    ramp = np.minimum(1.0, t / 0.0003)
    pad = 1024
    raw_n = rng.standard_normal((2, n + 2 * pad))
    hp_hz = 3800.0 if is_crash else 5200.0
    sos = butter(4, [hp_hz, 15500.0], btype="bandpass", fs=sr, output="sos")
    hp = sosfiltfilt(sos, raw_n, axis=1)[:, pad : pad + n]
    hp /= max(float(np.std(hp)), 1e-6)

    # Metallic inharmonic partials
    metal = np.zeros(n, dtype=np.float64)
    for pf in (5420.0, 6810.0, 8190.0, 10240.0):
        metal += 0.25 * np.sin(2.0 * math.pi * pf * t)
    env = ramp * np.exp(-t / decay_tau_s)
    out = (0.78 * hp + 0.22 * metal[None, :]) * env[None, :]
    pk = float(np.max(np.abs(out)))
    if pk > 1e-9:
        out /= pk
    fade = min(n, int(0.005 * sr))
    out[:, -fade:] *= np.linspace(1.0, 0.0, fade)[None, :]
    return out.astype(np.float32)


def _synth_saw_bass(
    freq_hz: float,
    duration_s: float,
    *,
    attack_ms: float = 3.0,
    release_ms: float = 12.0,
    bright: bool = True,
    sr: int = CANONICAL_SR,
) -> np.ndarray:
    """Additive saw/sub EDM bass with clean sample-0 onset and controlled upper harmonics."""
    n = int(round(duration_s * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    max_h = 8 if bright else 3
    sig_l = np.zeros(n, dtype=np.float64)
    sig_r = np.zeros(n, dtype=np.float64)
    for h in range(1, max_h + 1):
        fh = freq_hz * h
        if fh > 950.0:
            break
        amp = 1.0 / (h**1.15)
        sig_l += amp * np.sin(2.0 * math.pi * fh * t)
        # Subtle stereo detune only on upper harmonics
        det = 1.0 + (0.0025 if h >= 2 else 0.0)
        sig_r += amp * np.sin(2.0 * math.pi * (fh * det) * t + (0.2 if h >= 2 else 0.0))

    att = max(1, int(round(attack_ms * sr / 1000.0)))
    rel = max(1, int(round(release_ms * sr / 1000.0)))
    env = np.ones(n, dtype=np.float64)
    env[: min(att, n)] = np.linspace(0.0, 1.0, min(att, n))
    env[-min(rel, n) :] *= np.linspace(1.0, 0.0, min(rel, n))
    out = np.stack([sig_l * env, sig_r * env], axis=0)
    pk = float(np.max(np.abs(out)))
    if pk > 1e-9:
        out /= pk
    return out.astype(np.float32)


def _synth_lead_arp(
    freq_hz: float,
    duration_s: float,
    *,
    attack_ms: float = 1.5,
    decay_tau_s: float = 0.095,
    pan: float = 0.0,
    sr: int = CANONICAL_SR,
) -> np.ndarray:
    """Bright detuned dual-saw EDM lead synth arp note (zero-latency attack -> other stem)."""
    n = int(round(duration_s * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    sig_l = np.zeros(n, dtype=np.float64)
    sig_r = np.zeros(n, dtype=np.float64)
    for h in range(1, 9):
        fh = freq_hz * h
        if fh > 9000.0:
            break
        # Dynamic brightness envelope (brighter on attack, warmer in tail)
        h_env = np.exp(-t / max(0.025, decay_tau_s / (0.6 + 0.4 * h)))
        amp = (1.0 / (h**0.95)) * h_env
        sig_l += amp * (0.55 * np.sin(2.0 * math.pi * (fh * 0.996) * t) + 0.45 * np.sin(2.0 * math.pi * (fh * 1.004) * t + 0.4))
        sig_r += amp * (0.55 * np.sin(2.0 * math.pi * (fh * 1.005) * t + 0.2) + 0.45 * np.sin(2.0 * math.pi * (fh * 0.995) * t + 0.9))

    att = max(1, int(round(attack_ms * sr / 1000.0)))
    env = np.ones(n, dtype=np.float64)
    env[: min(att, n)] = np.linspace(0.0, 1.0, min(att, n))
    fade = min(n, int(0.008 * sr))
    env[-fade:] *= np.linspace(1.0, 0.0, fade)

    l_gain = math.cos((pan + 1.0) * math.pi * 0.25)
    r_gain = math.sin((pan + 1.0) * math.pi * 0.25)
    out = np.stack([sig_l * env * l_gain, sig_r * env * r_gain], axis=0)
    pk = float(np.max(np.abs(out)))
    if pk > 1e-9:
        out /= pk
    return out.astype(np.float32)


def _synth_piano_chord(
    freqs_hz: tuple[float, ...],
    duration_s: float,
    *,
    attack_ms: float = 2.0,
    decay_tau_s: float = 0.20,
    sr: int = CANONICAL_SR,
) -> np.ndarray:
    """Rich harmonic piano chord with crisp hammer onset (other stem)."""
    n = int(round(duration_s * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    sig_l = np.zeros(n, dtype=np.float64)
    sig_r = np.zeros(n, dtype=np.float64)
    for idx, f0 in enumerate(freqs_hz):
        pan = -0.35 + 0.70 * (idx / max(1, len(freqs_hz) - 1))
        lg = math.cos((pan + 1.0) * math.pi * 0.25)
        rg = math.sin((pan + 1.0) * math.pi * 0.25)
        note = np.zeros(n, dtype=np.float64)
        for h in range(1, 7):
            fh = f0 * h * (1.0 + 0.00018 * h * h)  # subtle piano string inharmonicity
            if fh > 8000.0:
                break
            note += (1.0 / (h**1.15)) * np.sin(2.0 * math.pi * fh * t) * np.exp(-t / (decay_tau_s / (0.65 + 0.35 * h)))
        sig_l += note * lg
        sig_r += note * rg

    att = max(1, int(round(attack_ms * sr / 1000.0)))
    env = np.ones(n, dtype=np.float64)
    env[: min(att, n)] = np.linspace(0.0, 1.0, min(att, n))
    fade = min(n, int(0.010 * sr))
    env[-fade:] *= np.linspace(1.0, 0.0, fade)
    out = np.stack([sig_l * env, sig_r * env], axis=0)
    pk = float(np.max(np.abs(out)))
    if pk > 1e-9:
        out /= pk
    return out.astype(np.float32)


_VOWEL_FORMANTS: dict[str, tuple[tuple[float, float, float], ...]] = {
    # (center_hz, bandwidth_hz, gain)
    "a": ((730.0, 110.0, 1.0), (1090.0, 130.0, 0.75), (2440.0, 180.0, 0.42)),
    "e": ((530.0, 95.0, 1.0), (1840.0, 140.0, 0.72), (2480.0, 180.0, 0.45)),
    "i": ((300.0, 80.0, 0.90), (2290.0, 150.0, 0.85), (3010.0, 200.0, 0.48)),
    "o": ((570.0, 100.0, 1.0), (840.0, 120.0, 0.72), (2410.0, 180.0, 0.35)),
    "u": ((350.0, 85.0, 1.0), (870.0, 120.0, 0.55), (2240.0, 170.0, 0.30)),
}


def _synth_vocal_chop(
    f0_hz: float,
    duration_s: float,
    vowel: str,
    rng: np.random.Generator,
    *,
    attack_ms: float = 2.0,
    release_ms: float = 14.0,
    sr: int = CANONICAL_SR,
) -> np.ndarray:
    """Realistic formant-filtered vocal chop with 5.5 Hz vibrato and exact 0.0 ms chop gate."""
    n = int(round(duration_s * sr))
    pad = 2048
    n_tot = n + 2 * pad
    t_tot = np.arange(n_tot, dtype=np.float64) / float(sr)
    # Vibrato F0 + glottal-like harmonic pulse train (harmonics 1..18 with natural -12 dB/oct rolloff)
    f_inst = f0_hz * (1.0 + 0.014 * np.sin(2.0 * math.pi * 5.5 * t_tot))
    ph = 2.0 * math.pi * np.cumsum(f_inst) / float(sr)
    glottal = np.zeros(n_tot, dtype=np.float64)
    for h in range(1, 18):
        if f0_hz * h > 4200.0:
            break
        glottal += (1.0 / (h**1.15)) * np.sin(h * ph)
    # Gentle breath aspiration noise
    glottal += 0.06 * rng.standard_normal(n_tot)

    # 3 parallel vocal-tract bandpass formants (filtered BEFORE slicing -> 0.000 ms chop delay!)
    formants = _VOWEL_FORMANTS.get(vowel, _VOWEL_FORMANTS["a"])
    vox_tot = np.zeros(n_tot, dtype=np.float64)
    for fc, bw, g in formants:
        lo = max(80.0, fc - bw)
        hi = min(sr * 0.45, fc + bw)
        sos = butter(2, [lo, hi], btype="bandpass", fs=sr, output="sos")
        vox_tot += g * sosfiltfilt(sos, glottal)

    vox = vox_tot[pad : pad + n]
    t = np.arange(n, dtype=np.float64) / float(sr)
    att = max(1, int(round(attack_ms * sr / 1000.0)))
    rel = max(1, int(round(release_ms * sr / 1000.0)))
    env = np.exp(-t / max(0.18, duration_s * 1.4))
    env[: min(att, n)] *= np.linspace(0.0, 1.0, min(att, n))
    env[-min(rel, n) :] *= np.linspace(1.0, 0.0, min(rel, n))

    # Centered studio vocal with slight stereo doubling
    vox_l = vox * env
    shift = min(n - 1, 18)  # 0.375 ms gentle stereo sheen
    vox_r = np.roll(vox, shift) * env
    out = np.stack([vox_l, vox_r], axis=0)
    pk = float(np.max(np.abs(out)))
    if pk > 1e-9:
        out /= pk
    return out.astype(np.float32)


def _finalize_synthetic_track(
    track_id: str,
    bpm: float,
    n_samples: int,
    kick_buf: np.ndarray,
    snare_buf: np.ndarray,
    hat_buf: np.ndarray,
    bass_buf: np.ndarray,
    vocals_buf: np.ndarray,
    other_buf: np.ndarray,
    events: list[GroundTruthEvent],
    *,
    roll_pairs: list[RollPairGT] | None = None,
    brake_windows: list[BrakeWindowGT] | None = None,
    silent_sections: list[SilentSectionGT] | None = None,
    kick_only_times_ms: list[float] | None = None,
    canonical_slice_ms: tuple[float, float] = (1000.0, 1600.0),
) -> AuditTrack:
    drums_buf = (kick_buf + snare_buf + hat_buf).astype(np.float32)
    mix_stereo = (drums_buf + bass_buf + vocals_buf + other_buf).astype(np.float32)
    gt_mono = {
        "drums": drums_buf.mean(axis=0).astype(np.float32),
        "kick": kick_buf.mean(axis=0).astype(np.float32),
        "snare": snare_buf.mean(axis=0).astype(np.float32),
        "hat": hat_buf.mean(axis=0).astype(np.float32),
        "bass": bass_buf.mean(axis=0).astype(np.float32),
        "vocals": vocals_buf.mean(axis=0).astype(np.float32),
        "other": other_buf.mean(axis=0).astype(np.float32),
    }
    events.sort(key=lambda e: e.time_ms)
    return AuditTrack(
        track_id=track_id,
        suite="synthetic_suite",
        bpm=bpm,
        duration_ms=float(n_samples) / float(CANONICAL_SR) * 1000.0,
        gt_stems_mono_48k=gt_mono,
        mix_stereo_48k=mix_stereo,
        events=events,
        roll_pairs=list(roll_pairs or ()),
        brake_windows=list(brake_windows or ()),
        silent_sections=list(silent_sections or ()),
        kick_only_times_ms=list(kick_only_times_ms or ()),
        canonical_slice_ms=canonical_slice_ms,
        source_meta={"synthetic": True, "bpm": bpm},
    )


def _synth_warm_pad(
    freqs_hz: tuple[float, ...],
    duration_s: float,
    *,
    attack_ms: float = 35.0,
    release_ms: float = 40.0,
    sr: int = CANONICAL_SR,
) -> np.ndarray:
    """Smooth continuous stereo EDM pad bed (no sharp drum-band transients)."""
    n = int(round(duration_s * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    sig_l = np.zeros(n, dtype=np.float64)
    sig_r = np.zeros(n, dtype=np.float64)
    for f0 in freqs_hz:
        for h in (1, 2, 3):
            amp = 1.0 / (h**1.5)
            sig_l += amp * np.sin(2.0 * math.pi * (f0 * h * 0.998) * t)
            sig_r += amp * np.sin(2.0 * math.pi * (f0 * h * 1.002) * t + 0.5)
    att = max(1, int(round(attack_ms * sr / 1000.0)))
    rel = max(1, int(round(release_ms * sr / 1000.0)))
    env = np.ones(n, dtype=np.float64)
    env[: min(att, n)] = np.linspace(0.0, 1.0, min(att, n))
    env[-min(rel, n) :] *= np.linspace(1.0, 0.0, min(rel, n))
    out = np.stack([sig_l * env, sig_r * env], axis=0)
    pk = float(np.max(np.abs(out)))
    if pk > 1e-9:
        out /= pk
    return out.astype(np.float32)


def _load_real_dry_vocal_chops(
    bench_dir: Path | None,
    *,
    chop_s: float = 0.34,
    n_chops: int = 10,
    attack_ms: float = 2.0,
    release_ms: float = 18.0,
) -> list[np.ndarray]:
    """BENCH-R5.1: Deterministically slice 0.33 s dry lead human vocal phrases (0.0 ms voiced vowel onset)."""
    if bench_dir is None:
        return []
    vox_path = bench_dir / "real_cosmoose_heroic_remix" / "vocals.wav"
    if not vox_path.is_file():
        return []
    win = int(round(chop_s * CANONICAL_SR))
    hop = int(round(0.05 * CANONICAL_SR))
    min_gap = int(round(0.50 * CANONICAL_SR))
    att = max(1, int(round(attack_ms * CANONICAL_SR / 1000.0)))
    rel = max(1, int(round(release_ms * CANONICAL_SR / 1000.0)))
    env = np.ones(win, dtype=np.float32)
    env[: min(att, win)] = np.linspace(0.0, 1.0, min(att, win), dtype=np.float32)
    env[-min(rel, win) :] *= np.linspace(1.0, 0.0, min(rel, win), dtype=np.float32)
    sos_v = butter(4, [250.0, 2500.0], btype="bandpass", fs=CANONICAL_SR, output="sos")

    mono, stereo = _load_wav_mono_and_stereo_48k(vox_path)
    if stereo.shape[1] < win:
        return []
    voiced = sosfiltfilt(sos_v, mono.astype(np.float64)).astype(np.float32)
    scored: list[tuple[float, int]] = []
    blk_len = int(0.05 * CANONICAL_SR)
    n_blks = max(1, win // blk_len)
    for s0 in range(0, stereo.shape[1] - win, hop):
        pk = float(np.max(np.abs(stereo[:, s0 : s0 + win])))
        if pk < 0.05:
            continue
        vseg = voiced[s0 : s0 + win] / np.float32(pk)
        mseg = mono[s0 : s0 + win] / np.float32(pk)
        h15 = _rms_dbfs(vseg[: int(0.015 * CANONICAL_SR)])
        full_v = _rms_dbfs(vseg)
        full_all = _rms_dbfs(mseg)
        voiced_ratio = 10.0 ** ((full_v - full_all) / 20.0)
        min_blk = min(_rms_dbfs(vseg[b * blk_len : (b + 1) * blk_len]) for b in range(n_blks))
        # Instant 0.0 ms voiced vowel onset (zero breath lead-in) + continuous sung tone
        if h15 > -15.0 and full_v > -16.0 and voiced_ratio >= 0.72 and min_blk > -20.0:
            scored.append((min_blk + h15, s0))
    scored.sort(key=lambda x: (-x[0], x[1]))

    picked_starts: list[int] = []
    for _, s0 in scored:
        if all(abs(s0 - p) >= min_gap for p in picked_starts):
            picked_starts.append(s0)
            if len(picked_starts) >= n_chops:
                break
    picked_starts.sort()

    chops: list[np.ndarray] = []
    for s0 in picked_starts:
        seg = stereo[:, s0 : s0 + win].astype(np.float32, copy=True) * env[None, :]
        pk = float(np.max(np.abs(seg)))
        if pk > 1e-6:
            seg /= np.float32(pk)
        chops.append(seg)
    return chops


def build_synthetic_stress_suite(*, seed: int = 4405, bench_dir: Path | None = None) -> list[AuditTrack]:
    """Build all 6 deterministic 48 kHz rhythm-game torture fixtures (zero copyright)."""
    rng = np.random.default_rng(seed)
    tracks: list[AuditTrack] = []

    # ------------------------------------------------------------------
    # Fixture 1: syn_hardstyle_masked_fills (205 BPM, 0 dB Kick + -6/-9 dB 42334 Snare/Tom fills)
    # ------------------------------------------------------------------
    bpm1 = 205.0
    beat1_ms = 60000.0 / bpm1  # 292.6829 ms (naturally sweeps entire [-5,+5] ms subframe bin!)
    dur1_s = 16.0
    n1 = int(round(dur1_s * CANONICAL_SR))
    kick1, snare1, hat1, bass1, vox1, oth1 = [np.zeros((2, n1), dtype=np.float32) for _ in range(6)]
    ev1: list[GroundTruthEvent] = []
    kick_only_1: list[float] = []

    k_samp = _synth_kick(0.22, f_start=130.0, f_end=46.0, decay_tau_s=0.072)
    s_samp = _synth_snare(rng, 0.14, decay_tau_s=0.036)
    t_samp = _synth_tom(rng, 0.15, decay_tau_s=0.044)
    h_samp = _synth_hat(rng, 0.06, decay_tau_s=0.014)

    t0_1 = 420.0  # non-integer 10ms phase offset
    n_beats1 = int((dur1_s * 1000.0 - t0_1 - 400.0) // beat1_ms)
    canon1_ms = (t0_1 + 3 * beat1_ms - 40.0, t0_1 + 4.35 * beat1_ms)
    bass_notes1 = (55.0, 55.0, 65.41, 61.74)

    for b in range(n_beats1):
        tb = t0_1 + b * beat1_ms
        bar = b // 4
        beat_in_bar = b % 4
        # 0 dB brickwall kick on every beat (.00)
        _place_stereo(kick1, k_samp, int(round(tb * 48.0)), gain=1.0)
        ev1.append(GroundTruthEvent(tb, "drums", "kick", ("primary_kick",), 0.0, None, 1.0))

        # Bars 0, 4, 8, 12 beats 0..1 are pure kick-only beats (clean kick_to_snare_leakage probe!)
        is_kick_only = (bar % 4 == 0) and (beat_in_bar in (0, 1))
        if is_kick_only:
            kick_only_1.append(tb)
            continue

        # Heavy offbeat saw bass at .50
        t_off = tb + 0.50 * beat1_ms
        bf = bass_notes1[bar % len(bass_notes1)]
        bsig = _synth_saw_bass(bf, 0.115, attack_ms=4.0, bright=True)
        _place_stereo(bass1, bsig, int(round(t_off * 48.0)), gain=0.68)

        # Phrase-ending double-1/4th Snare/Tom fills (42334 pattern: .50 & .75!)
        if beat_in_bar == 3:
            is_brutal_9db = (bar % 3 == 2)
            fill_db = -9.0 if is_brutal_9db else -6.0
            fill_gain = 10.0 ** (fill_db / 20.0)
            fill_tag = "masked_fill_9db" if is_brutal_9db else "masked_fill"
            tags_fill = ("primary_snare", fill_tag) if not is_brutal_9db else (fill_tag,)
            t50 = tb + 0.50 * beat1_ms
            t75 = tb + 0.75 * beat1_ms
            _place_stereo(snare1, s_samp, int(round(t50 * 48.0)), gain=fill_gain)
            _place_stereo(snare1, t_samp, int(round(t75 * 48.0)), gain=fill_gain)
            ev1.append(GroundTruthEvent(t50, "drums", "snare", tags_fill, fill_db, None, fill_gain))
            ev1.append(GroundTruthEvent(t75, "drums", "tom", tags_fill, fill_db, None, fill_gain))
        elif beat_in_bar == 1:
            # Primary 0 dB backbeat snare (at beat .00 + 0.50) to anchor primary snare
            _place_stereo(hat1, h_samp, int(round(t_off * 48.0)), gain=0.35)
        else:
            _place_stereo(hat1, h_samp, int(round(t_off * 48.0)), gain=0.35)

    tracks.append(
        _finalize_synthetic_track(
            "syn_hardstyle_masked_fills",
            bpm1,
            n1,
            kick1,
            snare1,
            hat1,
            bass1,
            vox1,
            oth1,
            ev1,
            kick_only_times_ms=kick_only_1,
            canonical_slice_ms=canon1_ms,
        )
    )

    # ------------------------------------------------------------------
    # Fixture 2: syn_speedcore_triplet_rolls (240 BPM 1/4 62.5ms, 1/6 41.7ms, 1/8 31.25ms rolls)
    # ------------------------------------------------------------------
    bpm2 = 240.0
    beat2_ms = 60000.0 / bpm2  # 250.0 ms
    dur2_s = 12.0
    n2 = int(round(dur2_s * CANONICAL_SR))
    kick2, snare2, hat2, bass2, vox2, oth2 = [np.zeros((2, n2), dtype=np.float32) for _ in range(6)]
    ev2: list[GroundTruthEvent] = []
    rolls2: list[RollPairGT] = []

    k_fast = _synth_kick(0.085, f_start=135.0, f_end=50.0, pitch_tau_s=0.012, decay_tau_s=0.024)
    s_fast = _synth_snare(rng, 0.060, decay_tau_s=0.014)
    # BENCH-3: Realistic -10 dB continuous EDM bass + warm pad bed (prevents +25 dB sparse brickwall overdrive)
    _place_stereo(bass2, _synth_saw_bass(55.0, dur2_s - 0.8, attack_ms=20.0, bright=False), int(0.4 * CANONICAL_SR), gain=0.40)
    _place_stereo(oth2, _synth_warm_pad((220.0, 329.63, 440.0), dur2_s - 0.8), int(0.4 * CANONICAL_SR), gain=0.22)

    t_cur = 503.0  # off-grid start
    # Schedule alternating 1/4 (62.5ms), 1/6 (41.667ms), 1/8 (31.25ms) snare & kick roll bursts
    patterns_2 = [
        ("snare", 62.5, "1/4_62.5ms", 4),
        ("kick", 62.5, "1/4_62.5ms", 4),
        ("snare", 250.0 / 6.0, "1/6_41.7ms", 4),
        ("kick", 250.0 / 6.0, "1/6_41.7ms", 3),
        ("snare", 31.25, "1/8_31.25ms", 3),
        ("kick", 31.25, "1/8_31.25ms", 2),
    ]
    canon2_ms = (1500.0, 2100.0)
    for rep in range(4):
        for role, ioi_ms, label, count in patterns_2:
            if t_cur + count * ioi_ms > (dur2_s * 1000.0 - 400.0):
                break
            if rep == 1 and role == "snare" and label == "1/6_41.7ms":
                canon2_ms = (t_cur - 60.0, t_cur + count * ioi_ms + 140.0)
            hit_times: list[float] = []
            for i in range(count):
                th = t_cur + i * ioi_ms
                hit_times.append(th)
                if role == "snare":
                    _place_stereo(snare2, s_fast, int(round(th * 48.0)), gain=0.92)
                    ev2.append(GroundTruthEvent(th, "drums", "snare", ("primary_snare", "roll_hit"), 0.0, None, 0.92))
                else:
                    _place_stereo(kick2, k_fast, int(round(th * 48.0)), gain=0.95)
                    ev2.append(GroundTruthEvent(th, "drums", "kick", ("primary_kick", "roll_hit"), 0.0, None, 0.95))
            for i in range(len(hit_times) - 1):
                rolls2.append(RollPairGT(hit_times[i], hit_times[i + 1], role, label))
            t_cur += count * ioi_ms + 240.0  # clean gap between roll bursts

    tracks.append(
        _finalize_synthetic_track(
            "syn_speedcore_triplet_rolls",
            bpm2,
            n2,
            kick2,
            snare2,
            hat2,
            bass2,
            vox2,
            oth2,
            ev2,
            roll_pairs=rolls2,
            canonical_slice_ms=canon2_ms,
        )
    )

    # ------------------------------------------------------------------
    # Fixture 3: syn_dense_arp_under_bass (180 BPM dense 16th arps + piano over sidechained bass)
    # ------------------------------------------------------------------
    bpm3 = 180.0
    beat3_ms = 60000.0 / bpm3  # 333.3333 ms
    step16_ms = beat3_ms / 4.0  # 83.3333 ms
    dur3_s = 14.0
    n3 = int(round(dur3_s * CANONICAL_SR))
    kick3, snare3, hat3, bass3, vox3, oth3 = [np.zeros((2, n3), dtype=np.float32) for _ in range(6)]
    ev3: list[GroundTruthEvent] = []
    silent3: list[SilentSectionGT] = []

    arp_scale = (523.25, 659.25, 783.99, 1046.50, 987.77, 783.99, 659.25, 587.33)  # C5-E5-G5-C6-B5-G5-E5-D5
    chords3 = (
        (261.63, 329.63, 392.00),
        (220.00, 261.63, 329.63),
        (174.61, 220.00, 261.63),
        (196.00, 246.94, 293.66),
    )
    bass_roots3 = (65.41, 55.00, 43.65, 49.00)
    t0_3 = 407.0
    n_bars3 = int((dur3_s * 1000.0 - t0_3 - 300.0) // (4.0 * beat3_ms))
    k3 = _synth_kick(0.18, f_start=125.0, f_end=48.0, decay_tau_s=0.065)
    h3 = _synth_hat(rng, 0.05, decay_tau_s=0.012)

    # First 2 bars have ZERO drums -> strict pure non-drum bleed probe!
    silent3.append(SilentSectionGT("drums", t0_3, t0_3 + 2 * 4 * beat3_ms - 20.0, "drumless_arp_intro"))

    for bar in range(n_bars3):
        t_bar = t0_3 + bar * 4.0 * beat3_ms
        has_drums = bar >= 2
        # Heavy sidechained sub-bass on every beat (slightly ducked around kick if drums present)
        for bt in range(4):
            t_bt = t_bar + bt * beat3_ms
            if has_drums:
                _place_stereo(kick3, k3, int(round(t_bt * 48.0)), gain=0.72)
                ev3.append(GroundTruthEvent(t_bt, "drums", "kick", ("primary_kick",), 0.0, None, 0.72))
                _place_stereo(hat3, h3, int(round((t_bt + 0.5 * beat3_ms) * 48.0)), gain=0.25)
            else:
                # Non-drum bass onset during drumless bars -> bleed probe!
                bs = _synth_saw_bass(bass_roots3[bar % 4], 0.28, attack_ms=4.0, bright=False)
                _place_stereo(bass3, bs, int(round(t_bt * 48.0)), gain=0.75)
                ev3.append(GroundTruthEvent(t_bt, "bass", "bass", ("non_drum_bleed_probe",), 0.0, None, 0.75))
            if has_drums:
                bs = _synth_saw_bass(bass_roots3[bar % 4], 0.24, attack_ms=12.0, bright=False)
                _place_stereo(bass3, bs, int(round((t_bt + 45.0) * 48.0)), gain=0.68)

        # Piano chord on beats 0 & 2
        for bt in (0, 2):
            t_ch = t_bar + bt * beat3_ms
            psig = _synth_piano_chord(chords3[bar % 4], 0.52, attack_ms=2.0, decay_tau_s=0.22)
            _place_stereo(oth3, psig, int(round(t_ch * 48.0)), gain=0.52)

        # Dense 16th-note bright lead synth arps (all 16 slots -> crisp other_slope attacks!)
        for s16 in range(16):
            ts = t_bar + s16 * step16_ms
            f_arp = arp_scale[(bar * 4 + s16) % len(arp_scale)]
            is_fg = (s16 % 2 == 0)
            g_arp = 0.72 if is_fg else 0.54
            asig = _synth_lead_arp(f_arp, 0.072, attack_ms=1.2, decay_tau_s=0.055, pan=(-0.3 if s16 % 2 == 0 else 0.3))
            _place_stereo(oth3, asig, int(round(ts * 48.0)), gain=g_arp)
            tags3: list[str] = ["melody_attack"]
            if is_fg:
                tags3.append("foreground_melody")
            if not has_drums:
                tags3.append("non_drum_bleed_probe")
            ev3.append(GroundTruthEvent(ts, "other", "lead", tuple(tags3), 0.0, None, g_arp))

    tracks.append(
        _finalize_synthetic_track(
            "syn_dense_arp_under_bass",
            bpm3,
            n3,
            kick3,
            snare3,
            hat3,
            bass3,
            vox3,
            oth3,
            ev3,
            silent_sections=silent3,
            canonical_slice_ms=(t0_3 + 2 * 4 * beat3_ms, t0_3 + 2 * 4 * beat3_ms + 700.0),
        )
    )

    # ------------------------------------------------------------------
    # Fixture 4: syn_abrupt_brakes (190 BPM loud full-band -> instant 1-beat & 1/2-beat silence stops)
    # ------------------------------------------------------------------
    bpm4 = 190.0
    beat4_ms = 60000.0 / bpm4  # 315.7895 ms
    dur4_s = 14.0
    n4 = int(round(dur4_s * CANONICAL_SR))
    kick4, snare4, hat4, bass4, vox4, oth4 = [np.zeros((2, n4), dtype=np.float32) for _ in range(6)]
    ev4: list[GroundTruthEvent] = []
    brakes4: list[BrakeWindowGT] = []

    k4 = _synth_kick(0.20, decay_tau_s=0.068)
    s4 = _synth_snare(rng, 0.14, decay_tau_s=0.036)
    c4 = _synth_hat(rng, 0.25, decay_tau_s=0.09, is_crash=True)
    t0_4 = 400.0
    n_bars4 = 10
    canon4_ms = (t0_4 + 3 * beat4_ms - 80.0, t0_4 + 4.3 * beat4_ms)

    for bar in range(n_bars4):
        t_bar = t0_4 + bar * 4.0 * beat4_ms
        if t_bar + 4.0 * beat4_ms > dur4_s * 1000.0 - 200.0:
            break
        # Beats 0, 1, 2: loud full-band slam; Beat 3: abrupt silence brake (1-beat or half-beat)!
        for bt in range(3):
            tb = t_bar + bt * beat4_ms
            _place_stereo(kick4, k4, int(round(tb * 48.0)), gain=0.95)
            ev4.append(GroundTruthEvent(tb, "drums", "kick", ("primary_kick",), 0.0, None, 0.95))
            if bt in (1, 2):
                _place_stereo(snare4, s4, int(round((tb + 0.5 * beat4_ms) * 48.0)), gain=0.85)
                ev4.append(GroundTruthEvent(tb + 0.5 * beat4_ms, "drums", "snare", ("primary_snare",), 0.0, None, 0.85))
            if bt == 0:
                _place_stereo(hat4, c4, int(round(tb * 48.0)), gain=0.45)
            _place_stereo(bass4, _synth_saw_bass(55.0, 0.28, attack_ms=3.0), int(round(tb * 48.0)), gain=0.60)
            _place_stereo(oth4, _synth_piano_chord((220.0, 329.63, 440.0), 0.28), int(round(tb * 48.0)), gain=0.50)

        # Hard-gate all stems to exact digital zero at t_stop (1 ms smooth taper ending AT t_stop)
        is_half = (bar % 2 == 1)
        t_stop = t_bar + 3.0 * beat4_ms
        t_resume = t_stop + (0.5 * beat4_ms if is_half else 1.0 * beat4_ms)
        s_stop = int(round(t_stop * 48.0))
        s_res = int(round(t_resume * 48.0))
        taper = 48  # 1.0 ms fade ending strictly at s_stop
        for buf in (kick4, snare4, hat4, bass4, vox4, oth4):
            buf[:, max(0, s_stop - taper) : s_stop] *= np.linspace(1.0, 0.0, min(taper, s_stop), dtype=np.float32)[None, :]
            buf[:, s_stop:s_res] = 0.0
        brakes4.append(BrakeWindowGT(t_stop, t_resume, "half_beat_brake" if is_half else "full_beat_brake"))
        if is_half:
            # Explosive half-beat re-entry before next bar
            _place_stereo(snare4, s4, s_res, gain=0.92)
            ev4.append(GroundTruthEvent(t_resume, "drums", "snare", ("primary_snare",), 0.0, None, 0.92))

    tracks.append(
        _finalize_synthetic_track(
            "syn_abrupt_brakes",
            bpm4,
            n4,
            kick4,
            snare4,
            hat4,
            bass4,
            vox4,
            oth4,
            ev4,
            brake_windows=brakes4,
            canonical_slice_ms=canon4_ms,
        )
    )

    # ------------------------------------------------------------------
    # Fixture 5: syn_vocal_chops_and_silent_guard (175 BPM vocal chops + pure instrumental + drumless break)
    # ------------------------------------------------------------------
    bpm5 = 175.0
    beat5_ms = 60000.0 / bpm5  # 342.8571 ms
    dur5_s = 16.0
    n5 = int(round(dur5_s * CANONICAL_SR))
    kick5, snare5, hat5, bass5, vox5, oth5 = [np.zeros((2, n5), dtype=np.float32) for _ in range(6)]
    ev5: list[GroundTruthEvent] = []
    silent5: list[SilentSectionGT] = []

    k5 = _synth_kick(0.18, decay_tau_s=0.065)
    s5 = _synth_snare(rng, 0.14, decay_tau_s=0.036)
    vowels = ("a", "e", "i", "o", "u")
    vox_pitches = (293.66, 329.63, 392.00, 440.00, 349.23, 329.63)
    real_vox_chops = _load_real_dry_vocal_chops(bench_dir, chop_s=0.33, n_chops=10)

    # Section A (0.4 - 8.2 s): Syncopated 0.33 s vocal phrases over drums + bass (zero self-overlap)
    t0_5 = 412.0
    tv = t0_5
    idx = 0
    while tv <= 7700.0:
        if real_vox_chops:
            v_sig = real_vox_chops[idx % len(real_vox_chops)]
        else:
            v_sig = _synth_vocal_chop(
                vox_pitches[idx % len(vox_pitches)],
                0.28,
                vowels[idx % len(vowels)],
                rng,
                attack_ms=2.0,
            )
        _place_stereo(vox5, v_sig, int(round(tv * 48.0)), gain=0.90)
        ev5.append(GroundTruthEvent(tv, "vocals", "vocal_chop", ("vocal_attack",), 0.0, None, 0.90))
        tv += beat5_ms * (1.0 if idx % 3 != 0 else 1.5)
        idx += 1

    # Drums + bass across Sections A & B (0.4 - 11.8 s), ZERO drums in Section C (12.0 - 15.6 s)!
    t_b = t0_5
    b_idx = 0
    while t_b < 11600.0:
        _place_stereo(kick5, k5, int(round(t_b * 48.0)), gain=0.75)
        ev5.append(GroundTruthEvent(t_b, "drums", "kick", ("primary_kick",), 0.0, None, 0.75))
        if b_idx % 2 == 1:
            _place_stereo(snare5, s5, int(round((t_b + 0.5 * beat5_ms) * 48.0)), gain=0.72)
            ev5.append(GroundTruthEvent(t_b + 0.5 * beat5_ms, "drums", "snare", ("primary_snare",), 0.0, None, 0.72))
        _place_stereo(bass5, _synth_saw_bass(55.0, 0.22, attack_ms=6.0, bright=False), int(round((t_b + 50.0) * 48.0)), gain=0.42)
        t_b += beat5_ms
        b_idx += 1

    # Section B (8.2 - 11.8 s): Pure instrumental (ZERO vocals!) with lead synth + drums
    silent5.append(SilentSectionGT("vocals", 8300.0, 11700.0, "pure_instrumental_no_vocals"))
    for k_arp in range(16):
        ta = 8400.0 + k_arp * (beat5_ms * 0.5)
        if ta > 11400.0:
            break
        _place_stereo(oth5, _synth_lead_arp(arp_scale[k_arp % len(arp_scale)], 0.14), int(round(ta * 48.0)), gain=0.65)
        ev5.append(GroundTruthEvent(ta, "other", "lead", ("melody_attack", "foreground_melody"), 0.0, None, 0.65))

    # Section C (12.0 - 15.6 s): Drumless vocal + pad breakdown (ZERO drums -> bleed & silent-section guard!)
    silent5.append(SilentSectionGT("drums", 12100.0, 15500.0, "drumless_vocal_breakdown"))
    for k_v in range(7):
        tv = 12300.0 + k_v * (beat5_ms * 1.25)
        if tv > 15150.0:
            break
        if real_vox_chops:
            v_sig = real_vox_chops[(k_v + 3) % len(real_vox_chops)]
        else:
            v_sig = _synth_vocal_chop(vox_pitches[k_v % len(vox_pitches)], 0.30, vowels[k_v % len(vowels)], rng, attack_ms=2.0)
        _place_stereo(vox5, v_sig, int(round(tv * 48.0)), gain=0.88)
        ev5.append(GroundTruthEvent(tv, "vocals", "vocal_chop", ("vocal_attack", "non_drum_bleed_probe"), 0.0, None, 0.88))
        _place_stereo(bass5, _synth_saw_bass(65.41, 0.28, attack_ms=8.0, bright=False), int(round(tv * 48.0)), gain=0.45)

    tracks.append(
        _finalize_synthetic_track(
            "syn_vocal_chops_and_silent_guard",
            bpm5,
            n5,
            kick5,
            snare5,
            hat5,
            bass5,
            vox5,
            oth5,
            ev5,
            silent_sections=silent5,
            canonical_slice_ms=(t0_5 - 40.0, t0_5 + 760.0),
        )
    )

    # ------------------------------------------------------------------
    # Fixture 6: syn_accent_velocity_ladder (4-tier: ghost -12dB < normal -6dB < accent -2dB < crash+kick 0dB)
    # ------------------------------------------------------------------
    bpm6 = 180.0
    beat6_ms = 60000.0 / bpm6  # 333.3333 ms
    step8_ms = beat6_ms * 0.5  # 166.6667 ms
    dur6_s = 14.0
    n6 = int(round(dur6_s * CANONICAL_SR))
    kick6, snare6, hat6, bass6, vox6, oth6 = [np.zeros((2, n6), dtype=np.float32) for _ in range(6)]
    ev6: list[GroundTruthEvent] = []

    k6 = _synth_kick(0.16, decay_tau_s=0.055)
    s6 = _synth_snare(rng, 0.12, decay_tau_s=0.032)
    c6 = _synth_hat(rng, 0.22, decay_tau_s=0.070, is_crash=True)
    # BENCH-3: Realistic -10 dB continuous EDM bass + warm pad bed (prevents +25 dB sparse brickwall overdrive)
    _place_stereo(bass6, _synth_saw_bass(55.0, dur6_s - 0.8, attack_ms=20.0, bright=False), int(0.4 * CANONICAL_SR), gain=0.42)
    _place_stereo(oth6, _synth_warm_pad((220.0, 261.63, 329.63), dur6_s - 0.8), int(0.4 * CANONICAL_SR), gain=0.22)

    tier_defs = {
        0: (-12.0, "ghost"),
        1: (-6.0, "normal"),
        2: (-2.0, "accent"),
        3: (0.0, "crash_kick"),
    }
    tier_sequences = [
        (0, 1, 2, 3),
        (3, 2, 1, 0),
        (3, 0, 2, 1),
        (3, 1, 2, 2),
        (0, 2, 1, 3),
        (3, 1, 0, 2),
        (1, 3, 0, 2),
        (2, 0, 3, 1),
        (0, 1, 2, 3),
        (3, 0, 1, 2),
    ]
    t_cur6 = 455.0
    for phrase in tier_sequences:
        for tier in phrase:
            if t_cur6 > dur6_s * 1000.0 - 400.0:
                break
            db_rel, _ = tier_defs[tier]
            g = 10.0 ** (db_rel / 20.0)
            s_idx = int(round(t_cur6 * 48.0))
            if tier == 0:  # ghost -12 dB snare
                _place_stereo(snare6, s6, s_idx, gain=g)
                ev6.append(GroundTruthEvent(t_cur6, "drums", "snare", ("accent_tier",), db_rel, tier, g))
            elif tier == 1:  # normal -6 dB snare
                _place_stereo(snare6, s6, s_idx, gain=g)
                ev6.append(GroundTruthEvent(t_cur6, "drums", "snare", ("accent_tier", "primary_snare"), db_rel, tier, g))
            elif tier == 2:  # accent -2 dB snare + punch kick
                _place_stereo(snare6, s6, s_idx, gain=g)
                _place_stereo(kick6, k6, s_idx, gain=g * 0.75)
                ev6.append(GroundTruthEvent(t_cur6, "drums", "snare", ("accent_tier", "primary_snare"), db_rel, tier, g))
            else:  # crash + kick + snare 0 dB slam
                _place_stereo(kick6, k6, s_idx, gain=1.0)
                _place_stereo(snare6, s6, s_idx, gain=1.0)
                _place_stereo(hat6, c6, s_idx, gain=0.85)
                ev6.append(GroundTruthEvent(t_cur6, "drums", "snare", ("accent_tier", "primary_snare", "primary_kick"), 0.0, tier, 1.0))
            t_cur6 += step8_ms * 1.8  # ~300 ms clean spacing between ladder hits

    tracks.append(
        _finalize_synthetic_track(
            "syn_accent_velocity_ladder",
            bpm6,
            n6,
            kick6,
            snare6,
            hat6,
            bass6,
            vox6,
            oth6,
            ev6,
            canonical_slice_ms=(420.0, 1750.0),
        )
    )
    return tracks


# ---------------------------------------------------------------------------
# Dry-Stem Ground-Truth Onset Extraction (Real DAW Multitracks)
# ---------------------------------------------------------------------------


def extract_dry_stem_onsets(
    stem_mono_48k: np.ndarray,
    *,
    stem: Literal["drums", "bass", "vocals", "other"],
    sub_role: str,
    tags: tuple[str, ...] = (),
    min_spacing_ms: float = 55.0,
    min_peak_dbfs: float = -34.0,
    rel_prominence_db: float = 6.0,
) -> list[GroundTruthEvent]:
    """Extract 0.5 ms accurate attack onsets directly from an ISOLATED DRY ground-truth stem.

    Uses the zero-phase Hilbert analytic envelope (zero 50 Hz carrier zero-crossing ripple!)
    so low-frequency kick tails never produce phantom double-onsets.
    """
    from scipy.fft import next_fast_len
    from scipy.ndimage import uniform_filter1d
    from scipy.signal import hilbert

    x = np.asarray(stem_mono_48k, dtype=np.float64)
    if x.size < 480 or _rms_dbfs(x) < -50.0:
        return []

    # Exact zero-phase analytic amplitude envelope (0.000 ms shift, zero low-freq carrier ripple)
    n_fft = next_fast_len(x.size)
    env_48k = np.abs(hilbert(x, N=n_fft)[: x.size])
    # Symmetric 2.5 ms smoothing (121 samples odd -> exact 0.000 ms shift) then sample @ 2 kHz
    env_sm = uniform_filter1d(env_48k, size=121, mode="nearest")
    rms_2k = env_sm[::24] * (1.0 / math.sqrt(2.0))
    n_2k = rms_2k.size

    # Log-energy dB curve & positive attack derivative (over 3.0 ms = 6 steps @ 2 kHz)
    db_2k = 20.0 * np.log10(np.maximum(rms_2k, 1e-6))
    lag = 6
    flux = np.zeros(n_2k, dtype=np.float64)
    if n_2k > lag:
        flux[lag:] = np.maximum(0.0, db_2k[lag:] - db_2k[:-lag])

    # Only allow attacks reaching above absolute peak floor
    peak_floor_lin = 10.0 ** (min_peak_dbfs / 20.0)
    active_rms = rms_2k[rms_2k > peak_floor_lin]
    if active_rms.size < 10:
        return []
    p95_rms = float(np.percentile(active_rms, 95))
    min_lin = max(peak_floor_lin, 0.14 * p95_rms)

    dist = max(4, int(round(min_spacing_ms * 2.0)))
    cand_idx, _ = find_peaks(flux, height=rel_prominence_db, prominence=rel_prominence_db * 0.65, distance=dist)

    events: list[GroundTruthEvent] = []
    for idx in cand_idx:
        # Look forward up to 15 ms for the actual envelope peak
        hi = min(n_2k, int(idx) + 30)
        lo = max(0, int(idx) - 6)
        local_pk = float(np.max(rms_2k[lo:hi]))
        if local_pk < min_lin:
            continue
        # Require a genuine linear rise (>= 1.8x = +5.1 dB) over preceding 15 ms baseline
        base = float(np.min(rms_2k[max(0, int(idx) - 30) : int(idx) + 1]))
        if local_pk < 1.8 * max(base, 1e-6):
            continue
        # BENCH-4: Refine onset to steepest rising slope inflection (argmax(d_env/dt)) between 20% foot and peak
        pk_rel = int(np.argmax(rms_2k[lo:hi])) + lo
        foot_thresh = base + 0.20 * (local_pk - base)
        foot_i = max(0, int(idx) - 8)
        for j in range(foot_i, pk_rel + 1):
            if rms_2k[j] >= foot_thresh:
                foot_i = j
                break
        if pk_rel > foot_i:
            d_env = np.diff(rms_2k[foot_i : pk_rel + 1])
            onset_i = foot_i + int(np.argmax(d_env))
        else:
            onset_i = foot_i
        t_ms = float(onset_i) * 0.5
        db_rel = float(20.0 * math.log10(max(local_pk, 1e-9) / max(p95_rms, 1e-9)))
        vel = float(np.clip(local_pk / max(p95_rms, 1e-9), 0.05, 1.0))
        events.append(GroundTruthEvent(t_ms, stem, sub_role, tags, db_rel, None, vel))
    return events


def _load_wav_mono_and_stereo_48k(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load audio file via soundfile or ffmpeg to exact 48 kHz mono (S,) and stereo (2, S)."""
    import soundfile as sf

    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        # data shape (S, C)
        if data.shape[1] == 1:
            stereo = np.stack([data[:, 0], data[:, 0]], axis=0)
        else:
            stereo = data[:, :2].T.copy()
        if sr != CANONICAL_SR:
            g = math.gcd(CANONICAL_SR, int(sr))
            stereo = np.stack(
                [resample_poly(stereo[c], CANONICAL_SR // g, int(sr) // g).astype(np.float32) for c in range(2)],
                axis=0,
            )
        mono = stereo.mean(axis=0).astype(np.float32)
        return mono, stereo.astype(np.float32, copy=False)
    except Exception:
        mono = audio_loader.decode_file_mono_48k(path)
        st44 = audio_loader.decode_file_stereo_44k1(path)
        st48 = np.stack([resample_poly(st44[c], 160, 147).astype(np.float32) for c in range(2)], axis=0)
        n = mono.shape[0]
        if st48.shape[1] > n:
            st48 = st48[:, :n]
        elif st48.shape[1] < n:
            st48 = np.pad(st48, ((0, 0), (0, n - st48.shape[1])))
        return mono, st48


def _align_len(arr: np.ndarray, n: int) -> np.ndarray:
    if arr.ndim == 1:
        if arr.shape[0] == n:
            return arr.astype(np.float32, copy=False)
        if arr.shape[0] > n:
            return arr[:n].astype(np.float32, copy=True)
        return np.pad(arr, (0, n - arr.shape[0])).astype(np.float32, copy=False)
    if arr.shape[1] == n:
        return arr.astype(np.float32, copy=False)
    if arr.shape[1] > n:
        return arr[:, :n].astype(np.float32, copy=True)
    return np.pad(arr, ((0, 0), (0, n - arr.shape[1]))).astype(np.float32, copy=False)


def _resolve_manifest_path(base_dir: Path, raw_p: str | None) -> Path | None:
    if not raw_p:
        return None
    p = Path(raw_p)
    if p.is_absolute():
        return p if p.exists() else None
    cand = base_dir / p
    return cand if cand.exists() else None


def _parse_manifest_events(raw_events: Any) -> list[GroundTruthEvent]:
    """Parse optional pre-extracted onset events from @daw-scout manifest.json."""
    out: list[GroundTruthEvent] = []
    if isinstance(raw_events, dict):
        # Could be {stem_or_role: [t_ms, ...]} or {stem_or_role: [{time_ms: ...}, ...]}
        for key, vals in raw_events.items():
            if isinstance(vals, dict):
                out.extend(_parse_manifest_events(vals))
                continue
            if not isinstance(vals, list):
                continue
            kl = str(key).lower()
            stem: Literal["drums", "bass", "vocals", "other"] = "other"
            role = kl
            tags: tuple[str, ...] = ()
            if kl in ("kick", "bd"):
                stem, role, tags = "drums", "kick", ("primary_kick",)
            elif kl in ("snare", "sd", "clap", "tom"):
                stem, role, tags = "drums", kl, ("primary_snare",)
            elif kl in ("hat", "hihat", "cymbal"):
                stem, role, tags = "drums", "hat", ("hat",)
            elif kl == "drums":
                stem, role = "drums", "drums"
            elif kl == "bass":
                stem, role = "bass", "bass"
            elif kl in ("vocals", "vocal"):
                stem, role, tags = "vocals", "vocal", ("vocal_attack",)
            else:
                stem, role, tags = "other", kl, ("melody_attack", "foreground_melody")
            for item in vals:
                if isinstance(item, (int, float)):
                    out.append(GroundTruthEvent(float(item), stem, role, tags))
                elif isinstance(item, dict) and ("time_ms" in item or "t_ms" in item):
                    t_ms = float(item.get("time_ms", item.get("t_ms", 0.0)))
                    raw_tags = item.get("tags")
                    it_tags = tuple(str(x) for x in (raw_tags if raw_tags else tags))
                    out.append(
                        GroundTruthEvent(
                            t_ms,
                            stem,
                            str(item.get("sub_role", role)),
                            it_tags,
                            float(item.get("db_rel", 0.0)),
                            item.get("accent_tier"),
                            float(item.get("velocity", 1.0)),
                        )
                    )
    elif isinstance(raw_events, list):
        for item in raw_events:
            if not isinstance(item, dict):
                continue
            t_ms = float(item.get("time_ms", item.get("t_ms", 0.0)))
            stem_raw = str(item.get("stem", "other")).lower()
            stem_v: Literal["drums", "bass", "vocals", "other"] = (
                stem_raw if stem_raw in ("drums", "bass", "vocals", "other") else "other"  # type: ignore[assignment]
            )
            role_v = str(item.get("sub_role", item.get("role", stem_v)))
            tags_v = tuple(str(x) for x in item.get("tags", ()))
            out.append(
                GroundTruthEvent(
                    t_ms,
                    stem_v,
                    role_v,
                    tags_v,
                    float(item.get("db_rel", 0.0)),
                    item.get("accent_tier"),
                    float(item.get("velocity", 1.0)),
                )
            )
    out.sort(key=lambda e: e.time_ms)
    return out


def discover_daw_bench_tracks(bench_dir: Path | None) -> list[AuditTrack]:
    """Auto-discover real DAW multitracks from manifest.json and any subfolder in bench_dir."""
    if bench_dir is None or not bench_dir.exists():
        return []

    entries: list[dict[str, Any]] = []
    seen_dirs: set[Path] = set()
    manifest_path = bench_dir / "manifest.json"
    if manifest_path.is_file():
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        raw_list = data.get("tracks", data) if isinstance(data, dict) else data
        if isinstance(raw_list, list):
            for item in raw_list:
                if isinstance(item, dict):
                    entries.append(item)

    # Also auto-discover any unlisted user DAW project subfolder
    for sub in sorted(bench_dir.iterdir()):
        if not sub.is_dir():
            continue
        entries.append({"_auto_dir": str(sub), "track_id": sub.name})

    tracks: list[AuditTrack] = []
    seen_ids: set[str] = set()

    for entry in entries:
        tdir_raw = entry.get("dir") or entry.get("track_dir") or entry.get("path") or entry.get("_auto_dir")
        if tdir_raw:
            tdir = Path(tdir_raw)
            if not tdir.is_absolute():
                tdir = bench_dir / tdir
        else:
            tdir = bench_dir

        if not tdir.is_dir():
            continue
        tdir_res = tdir.resolve()
        tid = str(entry.get("track_id") or entry.get("id") or entry.get("slug") or tdir.name)
        if tid in seen_ids or (entry.get("_auto_dir") and tdir_res in seen_dirs):
            continue

        # Locate mix files
        mix_dyn = _resolve_manifest_path(tdir, entry.get("mix_dynamic") or entry.get("mix_dynamic_wav"))
        if mix_dyn is None:
            mix_dyn = _resolve_manifest_path(bench_dir, entry.get("mix_dynamic") or entry.get("mix_dynamic_wav"))
        if mix_dyn is None:
            for cand_name in ("mix_dynamic.wav", "mix.wav", "mix.flac", "mix.mp3"):
                if (tdir / cand_name).is_file():
                    mix_dyn = tdir / cand_name
                    break

        mix_bw = _resolve_manifest_path(tdir, entry.get("mix_brickwall_mp3") or entry.get("mix_brickwall"))
        if mix_bw is None:
            mix_bw = _resolve_manifest_path(bench_dir, entry.get("mix_brickwall_mp3") or entry.get("mix_brickwall"))
        if mix_bw is None and (tdir / "mix_brickwall_mp3.mp3").is_file():
            mix_bw = tdir / "mix_brickwall_mp3.mp3"

        # Locate isolated ground-truth stems
        stem_paths: dict[str, Path] = {}
        manifest_stems = entry.get("stems") if isinstance(entry.get("stems"), dict) else {}
        for s_key in ("drums", "kick", "snare", "hat", "bass", "vocals", "other", "lead"):
            p = _resolve_manifest_path(tdir, manifest_stems.get(s_key)) or _resolve_manifest_path(
                bench_dir, manifest_stems.get(s_key)
            )
            if p is None:
                for ext in (".wav", ".flac"):
                    if (tdir / f"{s_key}{ext}").is_file():
                        p = tdir / f"{s_key}{ext}"
                        break
            if p is not None:
                stem_paths[s_key] = p

        if "other" not in stem_paths and "lead" in stem_paths:
            stem_paths["other"] = stem_paths["lead"]

        if mix_dyn is None and not stem_paths:
            continue

        # Load stems & mix at canonical 48 kHz
        loaded_mono: dict[str, np.ndarray] = {}
        loaded_stereo: dict[str, np.ndarray] = {}
        for sk, sp in stem_paths.items():
            m, st = _load_wav_mono_and_stereo_48k(sp)
            loaded_mono[sk] = m
            loaded_stereo[sk] = st

        if mix_dyn is not None:
            mix_m, mix_st = _load_wav_mono_and_stereo_48k(mix_dyn)
            n_target = mix_m.shape[0]
        else:
            n_target = max(a.shape[0] for a in loaded_mono.values())
            mix_st = np.zeros((2, n_target), dtype=np.float32)
            for sk in ("drums", "bass", "vocals", "other"):
                if sk in loaded_stereo:
                    mix_st += _align_len(loaded_stereo[sk], n_target)

        gt_mono: dict[str, np.ndarray] = {}
        for sk, arr in loaded_mono.items():
            gt_mono[sk] = _align_len(arr, n_target)

        # Construct composite drums stem if only kick/snare/hat provided
        if "drums" not in gt_mono:
            parts = [gt_mono[k] for k in ("kick", "snare", "hat") if k in gt_mono]
            gt_mono["drums"] = np.sum(parts, axis=0).astype(np.float32) if parts else np.zeros(n_target, dtype=np.float32)
        for req_s in ("drums", "bass", "vocals", "other"):
            gt_mono.setdefault(req_s, np.zeros(n_target, dtype=np.float32))

        # Ground-truth events: MIDI + manifest pre-extracted + dry-stem onset extraction
        events: list[GroundTruthEvent] = []
        midi_path = _resolve_manifest_path(tdir, entry.get("midi") or entry.get("midi_path")) or _resolve_manifest_path(
            bench_dir, entry.get("midi") or entry.get("midi_path")
        )
        if midi_path is None:
            for mf in sorted(tdir.glob("*.mid")):
                midi_path = mf
                break
        if midi_path is not None:
            try:
                events.extend(parse_midi_onsets(midi_path))
            except Exception:
                pass

        for ev_key in ("events", "onsets", "gt_onsets", "onsets_ms", "gt_onsets_ms", "gt_events"):
            if ev_key in entry:
                events.extend(_parse_manifest_events(entry[ev_key]))
                break

        # Supplement with dry-stem extraction for any active stem lacking explicit or complete events
        existing_roles = {(e.stem, e.sub_role) for e in events}
        if "kick" in gt_mono and ("drums", "kick") not in existing_roles:
            events.extend(extract_dry_stem_onsets(gt_mono["kick"], stem="drums", sub_role="kick", tags=("primary_kick",)))
        if "snare" in gt_mono and ("drums", "snare") not in existing_roles:
            events.extend(extract_dry_stem_onsets(gt_mono["snare"], stem="drums", sub_role="snare", tags=("primary_snare",)))

        # Supplement kicks/snares from drums.wav:
        # - Everywhere when isolated kick.wav/snare.wav is absent (e.g. sparse MIDI on Party Planet)
        # - On segments where partial kick.wav/snare.wav is silent (< -50 dBFS in +-25 ms), e.g. heroic_remix 12-32 s drop!
        d_dry_f64 = gt_mono["drums"].astype(np.float64)
        d_kick_band: np.ndarray | None = None
        d_snare_band: np.ndarray | None = None
        snare_filter_stats = {"kept_primary_snare": 0, "rejected_kick_dom": 0, "rejected_below_18db": 0}
        if "drums" in gt_mono and _rms_dbfs(d_dry_f64) > -45.0:
            sos_k = butter(4, [25.0, 150.0], btype="bandpass", fs=CANONICAL_SR, output="sos")
            sos_s = butter(4, [280.0, 2800.0], btype="bandpass", fs=CANONICAL_SR, output="sos")
            d_kick_band = sosfiltfilt(sos_k, d_dry_f64).astype(np.float32)
            d_snare_band = sosfiltfilt(sos_s, d_dry_f64).astype(np.float32)

            dry_kicks = extract_dry_stem_onsets(
                d_kick_band, stem="drums", sub_role="kick", tags=("primary_kick",), min_spacing_ms=90.0
            )
            cur_k_times = [e.time_ms for e in events if e.stem == "drums" and e.sub_role == "kick"]
            iso_kick = gt_mono.get("kick")
            for ek in dry_kicks:
                if iso_kick is not None:
                    ks0 = max(0, int((ek.time_ms - 25.0) * 48.0))
                    ks1 = min(n_target, int((ek.time_ms + 25.0) * 48.0))
                    if _rms_dbfs(iso_kick[ks0:ks1]) >= -50.0:
                        continue
                if not any(abs(ek.time_ms - kt) <= 25.0 for kt in cur_k_times):
                    events.append(ek)
                    cur_k_times.append(ek.time_ms)

            # BENCH-4 / BENCH-R3.2: Use [280, 2800 Hz] and reject kick-dominated hits (rms(20-150) > rms(280-2800) + 10 dB)
            dry_snares = extract_dry_stem_onsets(
                d_snare_band, stem="drums", sub_role="snare", tags=("primary_snare",), min_spacing_ms=90.0
            )
            cur_s_times = [e.time_ms for e in events if e.stem == "drums" and e.sub_role in ("snare", "tom")]
            iso_snare = gt_mono.get("snare")
            for es in dry_snares:
                if iso_snare is not None:
                    ss0 = max(0, int((es.time_ms - 25.0) * 48.0))
                    ss1 = min(n_target, int((es.time_ms + 25.0) * 48.0))
                    if _rms_dbfs(iso_snare[ss0:ss1]) >= -50.0:
                        continue
                w0 = max(0, int((es.time_ms - 10.0) * 48.0))
                w1 = min(n_target, int((es.time_ms + 20.0) * 48.0))
                if _rms_dbfs(d_kick_band[w0:w1]) > _rms_dbfs(d_snare_band[w0:w1]) + 10.0:
                    snare_filter_stats["rejected_kick_dom"] += 1
                    continue
                if not any(abs(es.time_ms - st) <= 25.0 for st in cur_s_times):
                    events.append(es)
                    cur_s_times.append(es.time_ms)

        # BENCH-R3.2: Filter real DAW primary_snare on 280-2800 Hz drums snare band (>= -18 dB vs active drums P95)
        if _rms_dbfs(d_dry_f64) > -45.0:
            win_20 = 960
            n_b = max(1, n_target // win_20)
            blk_rms = np.sqrt(np.mean(d_dry_f64[: n_b * win_20].reshape(n_b, win_20) ** 2, axis=1))
            act_blk = blk_rms[blk_rms > 10.0 ** (-45.0 / 20.0)]
            drums_p95_db = float(20.0 * math.log10(max(float(np.percentile(act_blk, 95)), 1e-9))) if act_blk.size > 0 else -20.0
            snare_ref_wav = d_snare_band if d_snare_band is not None else gt_mono["drums"]
            filtered_events: list[GroundTruthEvent] = []
            for ev in events:
                if "primary_snare" in ev.tags:
                    w0 = max(0, int((ev.time_ms - 10.0) * 48.0))
                    w1 = min(n_target, int((ev.time_ms + 25.0) * 48.0))
                    local_sn_db = _rms_dbfs(snare_ref_wav[w0:w1])
                    if local_sn_db < drums_p95_db - 18.0:
                        snare_filter_stats["rejected_below_18db"] += 1
                        new_tags = tuple(t for t in ev.tags if t != "primary_snare")
                        ev = GroundTruthEvent(ev.time_ms, ev.stem, ev.sub_role, new_tags, ev.db_rel, ev.accent_tier, ev.velocity)
                    else:
                        snare_filter_stats["kept_primary_snare"] += 1
                filtered_events.append(ev)
            events = filtered_events

        if _rms_dbfs(gt_mono["other"]) > -42.0 and not any(e.stem == "other" for e in events):
            o_ev = extract_dry_stem_onsets(
                gt_mono["other"], stem="other", sub_role="lead", tags=("melody_attack",), min_spacing_ms=70.0
            )
            # Tag upper-half velocity attacks as foreground melody
            for e in o_ev:
                tags = ("melody_attack", "foreground_melody") if e.velocity >= 0.55 else ("melody_attack",)
                events.append(GroundTruthEvent(e.time_ms, e.stem, e.sub_role, tags, e.db_rel, None, e.velocity))

        if _rms_dbfs(gt_mono["vocals"]) > -42.0 and not any(e.stem == "vocals" for e in events):
            events.extend(
                extract_dry_stem_onsets(
                    gt_mono["vocals"], stem="vocals", sub_role="vocal", tags=("vocal_attack",), min_spacing_ms=95.0
                )
            )

        # Auto-tag non-drum bleed probes (active bass/other/vocal onsets when dry drums is silent +-25 ms)
        drum_mono = gt_mono["drums"]
        tagged_events: list[GroundTruthEvent] = []
        drum_times = sorted(e.time_ms for e in events if e.stem == "drums")
        for e in events:
            if e.stem != "drums" and "non_drum_bleed_probe" not in e.tags:
                near_drum = any(abs(e.time_ms - dt) <= 25.0 for dt in drum_times)
                s0 = max(0, int((e.time_ms - 25.0) * 48.0))
                s1 = min(n_target, int((e.time_ms + 25.0) * 48.0))
                if not near_drum and _rms_dbfs(drum_mono[s0:s1]) < -48.0:
                    e = GroundTruthEvent(
                        e.time_ms, e.stem, e.sub_role, e.tags + ("non_drum_bleed_probe",), e.db_rel, e.accent_tier, e.velocity
                    )
            tagged_events.append(e)

        # Incorporate explicit manifest pure_nondrum_onsets_ms with defense-in-depth drums-silence check (B2)
        raw_pure_nd = entry.get("pure_nondrum_onsets_ms")
        if isinstance(raw_pure_nd, list):
            existing_nd = [e.time_ms for e in tagged_events if "non_drum_bleed_probe" in e.tags]
            for t_nd in raw_pure_nd:
                t_val = float(t_nd["t_ms"] if isinstance(t_nd, dict) else t_nd)
                near_drum = any(abs(t_val - dt) <= 25.0 for dt in drum_times)
                s0 = max(0, int((t_val - 25.0) * 48.0))
                s1 = min(n_target, int((t_val + 25.0) * 48.0))
                if (
                    not near_drum
                    and _rms_dbfs(drum_mono[s0:s1]) < -48.0
                    and not any(abs(t_val - x) <= 10.0 for x in existing_nd)
                ):
                    tagged_events.append(GroundTruthEvent(t_val, "other", "nondrum", ("non_drum_bleed_probe",), 0.0, None, 0.8))
                    existing_nd.append(t_val)

        # Incorporate explicit manifest silent_intervals_ms -> SilentSectionGT
        silent_secs: list[SilentSectionGT] = []
        raw_sil = entry.get("silent_intervals_ms")
        if isinstance(raw_sil, dict):
            for s_nm, ivs in raw_sil.items():
                if s_nm in ("drums", "bass", "vocals", "other") and isinstance(ivs, list):
                    for iv in ivs:
                        if isinstance(iv, (list, tuple)) and len(iv) == 2 and float(iv[1]) - float(iv[0]) >= 200.0:
                            silent_secs.append(
                                SilentSectionGT(s_nm, float(iv[0]), float(iv[1]), f"manifest_silent_{s_nm}")  # type: ignore[arg-type]
                            )

        # Identify isolated kick-only beats (no snare/hat within +-25 ms & dry snare silent if available)
        snare_times = [e.time_ms for e in tagged_events if e.sub_role in ("snare", "tom", "hat", "crash")]
        kick_only: list[float] = []
        for e in tagged_events:
            if e.sub_role == "kick" and not any(abs(e.time_ms - st) <= 25.0 for st in snare_times):
                if "snare" in gt_mono:
                    s0 = max(0, int((e.time_ms - 15.0) * 48.0))
                    s1 = min(n_target, int((e.time_ms + 20.0) * 48.0))
                    if _rms_dbfs(gt_mono["snare"][s0:s1]) > -42.0:
                        continue
                kick_only.append(e.time_ms)

        # Pick highest-action 1-second canonical slice for LLM forensic inspection
        dur_ms = float(n_target) / float(CANONICAL_SR) * 1000.0
        best_c0 = min(max(500.0, dur_ms * 0.35), max(0.0, dur_ms - 800.0))
        if tagged_events:
            # Find dense drum/snare fill area
            sn_ev = [e.time_ms for e in tagged_events if e.sub_role == "snare" and 500.0 <= e.time_ms <= dur_ms - 800.0]
            if sn_ev:
                best_c0 = max(0.0, sn_ev[len(sn_ev) // 2] - 250.0)

        seen_ids.add(tid)
        seen_dirs.add(tdir_res)
        tracks.append(
            AuditTrack(
                track_id=tid,
                suite="real_daw_multitracks",
                bpm=float(entry["bpm"]) if entry.get("bpm") else None,
                duration_ms=dur_ms,
                gt_stems_mono_48k=gt_mono,
                mix_stereo_48k=mix_st,
                events=tagged_events,
                silent_sections=silent_secs,
                kick_only_times_ms=kick_only,
                canonical_slice_ms=(best_c0, min(dur_ms, best_c0 + 700.0)),
                mix_dynamic_path=mix_dyn,
                mix_brickwall_mp3_path=mix_bw,
                source_meta={
                    "dir": str(tdir),
                    "genre": entry.get("genre", ""),
                    "license": entry.get("license", ""),
                    "source_url": entry.get("source_url", entry.get("url", "")),
                    "has_midi": midi_path is not None,
                    "stem_files": sorted(stem_paths.keys()),
                    "snare_gt_filter_counts": snare_filter_stats,
                },
            )
        )
    return tracks


# ---------------------------------------------------------------------------
# Strict Zero-Leakage Model Frontend Runner (Mix -> Demucs -> Cochlear v4.4)
# ---------------------------------------------------------------------------


def _call_separator(
    stereo_44k1: np.ndarray,
    target_len_48k: int,
    *,
    model_name: str,
    shifts: int,
    overlap: float,
    device: str,
    torch_home: Path | None,
    separator_fn: SeparatorFn | None = None,
    sep_cache_dir: Path | None = None,
) -> np.ndarray:
    """Separate stereo 44.1 kHz mix into (4, S) 48 kHz stems using production audio_loader."""
    if separator_fn is not None:
        return separator_fn(stereo_44k1, target_len_48k)

    cache_flac: Path | None = None
    cache_meta: Path | None = None
    if sep_cache_dir is not None:
        h = hashlib.sha256()
        h.update(f"{model_name}|{shifts}|{overlap:.3f}|{target_len_48k}|".encode("utf-8"))
        # Sample deterministic bytes across audio for fast collision-free content key
        flat = np.ascontiguousarray(stereo_44k1, dtype=np.float32).view(np.uint8)
        step = max(1, flat.size // 65536)
        h.update(flat[::step].tobytes())
        h.update(str(flat.size).encode("utf-8"))
        sep_cache_dir.mkdir(parents=True, exist_ok=True)
        key = h.hexdigest()[:20]
        cache_flac = sep_cache_dir / f"sep_{key}.flac"
        cache_meta = sep_cache_dir / f"sep_{key}.json"
        if cache_flac.is_file() and cache_meta.is_file():
            import soundfile as sf

            meta = json.loads(cache_meta.read_text(encoding="utf-8"))
            cached_t, _ = sf.read(str(cache_flac), dtype="float32", always_2d=True)
            cached = (cached_t.T * np.float32(meta["scale"])).astype(np.float32, copy=False)
            if cached.shape == (4, target_len_48k):
                return cached

    # Call production audio_loader with forward-compatible kwargs (supports both pre- and post-v4.4 signatures)
    import inspect

    fn = audio_loader.separate_stereo_44k1_to_4stems_48k
    sig = inspect.signature(fn)
    kwargs: dict[str, Any] = {
        "target_len_48k": target_len_48k,
        "device": device,
        "torch_home": torch_home,
        "offload_to_cpu": False,
    }
    if "model_name" in sig.parameters:
        kwargs["model_name"] = model_name
    elif "demucs_model" in sig.parameters:
        kwargs["demucs_model"] = model_name
    if "shifts" in sig.parameters:
        kwargs["shifts"] = shifts
    if "overlap" in sig.parameters:
        kwargs["overlap"] = overlap

    stems = fn(stereo_44k1, **kwargs)
    if cache_flac is not None and cache_meta is not None:
        import soundfile as sf

        scale = max(float(np.max(np.abs(stems))), 1e-6)
        sf.write(str(cache_flac), (stems / np.float32(scale)).T, CANONICAL_SR, subtype="PCM_24")
        cache_meta.write_text(json.dumps({"scale": scale, "model": model_name, "shifts": shifts}), encoding="utf-8")
    return stems.astype(np.float32, copy=False)


def run_frontend_on_mix_only(
    mix_stereo_44k1: np.ndarray,
    mix_mono_48k: np.ndarray,
    *,
    frontend_version: str = "v4.4",
    model_name: str = "htdemucs_ft",
    shifts: int = 1,
    overlap: float = 0.25,
    device: str = "auto",
    torch_home: Path | None = None,
    separator_fn: SeparatorFn | None = None,
    sep_cache_dir: Path | None = None,
    cochlear_overrides: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """STRICT ZERO-LEAKAGE PATH: ONLY mix audio enters Demucs -> cochlear_async.

    Returns ``(times_ms, acoustic_u, separated_5ch_48k)``.
    """
    n_48k = mix_mono_48k.shape[0]
    stems_48k = _call_separator(
        mix_stereo_44k1,
        n_48k,
        model_name=model_name,
        shifts=shifts,
        overlap=overlap,
        device=device,
        torch_home=torch_home,
        separator_fn=separator_fn,
        sep_cache_dir=sep_cache_dir,
    )
    wav_5ch = np.vstack([mix_mono_48k[None, :], stems_48k]).astype(np.float32, copy=False)

    cfg_kwargs: dict[str, Any] = {
        "trigger_variant": "A3",
        "demucs_variant": "D1",
        "frontend_version": frontend_version,
    }
    if cochlear_overrides:
        cfg_kwargs.update(cochlear_overrides)

    cfg = cochlear_async.CochlearFrontendConfig(**cfg_kwargs)
    out = cochlear_async.extract_cochlear_events(wav_5ch, config=cfg)
    return out.times_ms, out.acoustic_u, wav_5ch


# ---------------------------------------------------------------------------
# Acoustic Curve Extraction & Gate G0.5 Metrics Engine (All 18 Metrics)
# ---------------------------------------------------------------------------


def _top_k_mean(mat: np.ndarray, k: int = 4) -> np.ndarray:
    """Mean of top-k bands at each frame (sharp for narrowband melody/vocal onsets, bounded by max)."""
    if mat.ndim == 1:
        return mat
    n_cols = mat.shape[1]
    kk = min(max(1, k), n_cols)
    if kk == n_cols:
        return mat.mean(axis=1)
    part = np.partition(mat, n_cols - kk, axis=1)[:, -kk:]
    return part.mean(axis=1)


def _extract_audit_curves(
    acoustic_u: np.ndarray,
    cmap: dict[str, slice],
) -> dict[str, np.ndarray]:
    """Extract clean scalar curves directly from final acoustic_u tensor."""
    l_len = acoustic_u.shape[0]
    zeros = np.zeros(l_len, dtype=np.float32)

    mix_slope_mat = acoustic_u[:, cmap["mix_slope"]]
    mix_fast_mat = acoustic_u[:, cmap["mix_fast"]]
    drums_fast_mat = acoustic_u[:, cmap["drums_fast"]]

    has_v44 = "drums_snare_slope" in cmap and cmap["drums_snare_slope"].stop <= acoustic_u.shape[1]
    if has_v44:
        drums_slope_mat = acoustic_u[:, cmap["drums_slope"]]
        bass_slope_mat = acoustic_u[:, cmap["bass_slope"]]
        vocals_slope_mat = acoustic_u[:, cmap["vocals_slope"]]
        other_slope_mat = acoustic_u[:, cmap["other_slope"]]
        kick_env = acoustic_u[:, cmap["drums_kick_env"]].reshape(-1)
        kick_slope = acoustic_u[:, cmap["drums_kick_slope"]].reshape(-1)
        snare_env = acoustic_u[:, cmap["drums_snare_env"]].reshape(-1)
        snare_slope = acoustic_u[:, cmap["drums_snare_slope"]].reshape(-1)
        hat_env = acoustic_u[:, cmap["drums_hat_env"]].reshape(-1)
        hat_slope = acoustic_u[:, cmap["drums_hat_slope"]].reshape(-1)
        off_mix = acoustic_u[:, cmap["peak_offset_mix"]].reshape(-1)
        off_drums = acoustic_u[:, cmap["peak_offset_drums"]].reshape(-1)
        off_bass = acoustic_u[:, cmap["peak_offset_bass"]].reshape(-1)
        off_vocals = acoustic_u[:, cmap["peak_offset_vocals"]].reshape(-1)
        off_other = acoustic_u[:, cmap["peak_offset_other"]].reshape(-1)
    else:
        # Baseline v4.2 fallback: positive diff on fast envelopes (no explicit stem slopes / 3-band / subframe offsets)
        def _pos_diff(m: np.ndarray) -> np.ndarray:
            d = np.zeros_like(m)
            if m.shape[0] > 1:
                d[1:] = np.maximum(0.0, m[1:] - m[:-1])
            return d

        drums_slope_mat = _pos_diff(drums_fast_mat)
        bass_slope_mat = _pos_diff(acoustic_u[:, cmap["bass_fast"]])
        vocals_slope_mat = _pos_diff(acoustic_u[:, cmap["vocals_fast"]])
        other_slope_mat = _pos_diff(acoustic_u[:, cmap["other_fast"]])
        kick_env = drums_fast_mat[:, :4].mean(axis=1)
        kick_slope = drums_slope_mat[:, :4].mean(axis=1)
        snare_env = drums_fast_mat[:, 4:12].mean(axis=1)
        snare_slope = drums_slope_mat[:, 4:12].mean(axis=1)
        hat_env = drums_fast_mat[:, 12:].mean(axis=1)
        hat_slope = drums_slope_mat[:, 12:].mean(axis=1)
        off_mix = zeros
        off_drums = zeros
        off_bass = zeros
        off_vocals = zeros
        off_other = zeros

    return {
        "mix_fast_energy": np.maximum(0.0, mix_fast_mat).mean(axis=1),
        "mix_slope": _top_k_mean(mix_slope_mat, 12),
        "mix_slope_mean": mix_slope_mat.mean(axis=1),
        "drums_slope": _top_k_mean(drums_slope_mat, 4),
        "drums_slope_mean": drums_slope_mat.mean(axis=1),
        "bass_slope": _top_k_mean(bass_slope_mat, 4),
        "vocals_slope": _top_k_mean(vocals_slope_mat, 3),
        "other_slope": _top_k_mean(other_slope_mat, 3),
        "kick_env": kick_env,
        "kick_slope": kick_slope,
        "snare_env": snare_env,
        "snare_slope": snare_slope,
        "hat_env": hat_env,
        "hat_slope": hat_slope,
        "peak_offset_mix": off_mix,
        "peak_offset_drums": off_drums,
        "peak_offset_bass": off_bass,
        "peak_offset_vocals": off_vocals,
        "peak_offset_other": off_other,
    }


def _detect_curve_peaks(
    curve: np.ndarray,
    *,
    height: float,
    prominence: float,
    min_dist_frames: int = 2,
) -> np.ndarray:
    """Detect local transient peaks on a 100 Hz (10 ms) acoustic_u slope curve."""
    if curve.size < 3:
        return np.zeros(0, dtype=np.int64)
    # Pad boundaries with 0 so edge peaks are detectable cleanly
    padded = np.pad(curve.astype(np.float64), (1, 1), mode="constant", constant_values=0.0)
    idx, _ = find_peaks(padded, height=height, prominence=prominence, distance=max(1, int(min_dist_frames)))
    return (idx - 1).astype(np.int64)


def _match_event_peak(
    t_gt: float,
    peak_frames: np.ndarray,
    times_ms: np.ndarray,
    curve: np.ndarray,
    offset_curve: np.ndarray,
    tol_ms: float,
) -> tuple[bool, int | None, float | None, float | None, float]:
    """Match a GT onset time against detected acoustic_u peaks within +-tol_ms.

    Returns ``(matched, k_peak, t_pred_ms, lag_ms, local_max_val)``.
    """
    # Compute local curve max inside +-tol_ms regardless of match (for diagnostic severity)
    win_mask = np.abs(times_ms - t_gt) <= tol_ms
    local_max = float(np.max(curve[win_mask])) if np.any(win_mask) else 0.0

    if peak_frames.size == 0:
        return False, None, None, None, local_max

    # Reconstruct continuous t_pred = t_k + 5.0 * delta_peak[k]
    t_preds = times_ms[peak_frames] + 5.0 * offset_curve[peak_frames].astype(np.float64)
    lags = t_preds - t_gt
    abs_lags = np.abs(lags)
    # Consider all peaks whose reconstructed t_pred OR grid center t_k falls inside tol_ms
    cands = np.flatnonzero(abs_lags <= tol_ms)
    if cands.size == 0:
        return False, None, None, None, local_max

    best_c = int(cands[int(np.argmin(abs_lags[cands]))])
    k_pk = int(peak_frames[best_c])
    t_p = float(t_preds[best_c])
    return True, k_pk, t_p, float(t_p - t_gt), float(curve[k_pk])


def evaluate_track_metrics(
    track: AuditTrack,
    times_ms: np.ndarray,
    acoustic_u: np.ndarray,
    *,
    master_type: str,
    cmap: dict[str, slice],
    separated_5ch_48k: np.ndarray | None = None,
) -> tuple[dict[str, Any], dict[str, Any], list[EventDiagnostic]]:
    """Evaluate all 18 Gate G0.5 metrics on one track's exact final acoustic_u tensor.

    Returns ``(per_track_summary, raw_accumulators, event_diagnostics)``.
    """
    curves = _extract_audit_curves(acoustic_u, cmap)
    diagnostics: list[EventDiagnostic] = []

    # Detect peaks with locked, shared thresholds (same threshold used for recall AND false-alarm!)
    pk_kick = _detect_curve_peaks(curves["kick_slope"], height=ONSET_PEAK_THRESH_DRUM, prominence=ONSET_PEAK_PROM_DRUM, min_dist_frames=2)
    pk_snare = _detect_curve_peaks(curves["snare_slope"], height=ONSET_PEAK_THRESH_DRUM, prominence=ONSET_PEAK_PROM_DRUM, min_dist_frames=2)
    pk_drums = _detect_curve_peaks(curves["drums_slope"], height=ONSET_PEAK_THRESH_DRUM, prominence=ONSET_PEAK_PROM_DRUM, min_dist_frames=2)
    pk_other = _detect_curve_peaks(curves["other_slope"], height=ONSET_PEAK_THRESH_MELODY, prominence=ONSET_PEAK_PROM_MELODY, min_dist_frames=2)
    pk_vocal = _detect_curve_peaks(curves["vocals_slope"], height=ONSET_PEAK_THRESH_VOCAL, prominence=ONSET_PEAK_PROM_VOCAL, min_dist_frames=2)

    acc: dict[str, list[Any]] = {
        "primary_lags_ms": [],
        "primary_time_lag_pairs": [],
        "subframe_abs_errs_ms": [],
        "kick_hits": [],
        "snare_hits": [],
        "masked_fill_hits": [],
        "masked_fill_snrs": [],
        "masked_fill_9db_hits": [],
        "masked_fill_9db_snrs": [],
        "roll_sep_hits": [],
        "accent_tier_pairs": [],  # (tier, salience)
        "brake_clean_hits": [],
        "melody_hits": [],
        "melody_fg_hits": [],
        "vocal_hits": [],
        "bleed_fa_flags": [],
        "kick_only_snare_slopes": [],
        "active_snare_slopes": [],
        "active_snare_zs": [],
        "silent_stem_ceilings": [],
        "silent_section_slopes": [],
        "demucs_cross_stem_bleed_db": [],
        "real_daw_unfiltered_silent_ceilings": [],
    }

    # --- 1. Evaluate all GroundTruthEvents ---
    for ev in track.events:
        t_gt = ev.time_ms
        tags = set(ev.tags)

        # Primary Kick
        if "primary_kick" in tags:
            ok, k_pk, t_p, lag, pk_val = _match_event_peak(
                t_gt, pk_kick, times_ms, curves["kick_slope"], curves["peak_offset_drums"], tol_ms=10.0
            )
            acc["kick_hits"].append(1.0 if ok else 0.0)
            if ok and lag is not None and k_pk is not None and t_p is not None:
                acc["primary_lags_ms"].append(lag)
                acc["primary_time_lag_pairs"].append((t_gt, lag))
                if abs(t_gt - float(times_ms[k_pk])) <= 5.0:
                    acc["subframe_abs_errs_ms"].append(abs(lag))
                if abs(lag) > 2.5:
                    diagnostics.append(
                        EventDiagnostic(
                            track.track_id, track.suite, master_type, "lag_outlier", abs(lag),
                            t_gt, "drums", "kick", f"kick lag={lag:+.2f}ms", t_p, lag, pk_val,
                        )
                    )
            else:
                diagnostics.append(
                    EventDiagnostic(
                        track.track_id, track.suite, master_type, "miss", max(0.0, ONSET_PEAK_THRESH_DRUM - pk_val) + 1.0,
                        t_gt, "drums", "kick", f"primary_kick missed (local max={pk_val:.3f})", None, None, pk_val,
                    )
                )

        # Primary Snare / Clap / Tom
        if "primary_snare" in tags:
            ok, k_pk, t_p, lag, pk_val = _match_event_peak(
                t_gt, pk_snare, times_ms, curves["snare_slope"], curves["peak_offset_drums"], tol_ms=10.0
            )
            acc["snare_hits"].append(1.0 if ok else 0.0)
            # Active snare slope & Z-score in +-10 ms window
            w10 = np.abs(times_ms - t_gt) <= 10.0
            if np.any(w10):
                acc["active_snare_slopes"].append(float(np.max(curves["snare_slope"][w10])))
                acc["active_snare_zs"].append(float(np.max(curves["snare_env"][w10])))
            if ok and lag is not None and k_pk is not None and t_p is not None:
                acc["primary_lags_ms"].append(lag)
                acc["primary_time_lag_pairs"].append((t_gt, lag))
                if abs(t_gt - float(times_ms[k_pk])) <= 5.0:
                    acc["subframe_abs_errs_ms"].append(abs(lag))
                if abs(lag) > 2.5:
                    diagnostics.append(
                        EventDiagnostic(
                            track.track_id, track.suite, master_type, "lag_outlier", abs(lag),
                            t_gt, "drums", ev.sub_role, f"{ev.sub_role} lag={lag:+.2f}ms", t_p, lag, pk_val,
                        )
                    )
            else:
                diagnostics.append(
                    EventDiagnostic(
                        track.track_id, track.suite, master_type, "miss", max(0.0, ONSET_PEAK_THRESH_DRUM - pk_val) + 1.2,
                        t_gt, "drums", ev.sub_role, f"primary_snare missed (local max={pk_val:.3f})", None, None, pk_val,
                    )
                )

        # Masked Snare/Tom Fills (-6 dB gate + -9 dB diagnostic)
        if "masked_fill" in tags or "masked_fill_9db" in tags:
            is_9db = "masked_fill_9db" in tags
            ok, k_pk, t_p, lag, pk_val = _match_event_peak(
                t_gt, pk_snare, times_ms, curves["snare_slope"], curves["peak_offset_drums"], tol_ms=15.0
            )
            # Local decay baseline in [t_gt - 40 ms, t_gt - 15 ms]
            base_mask = (times_ms >= t_gt - 40.0) & (times_ms <= t_gt - 15.0)
            base_val = float(np.median(curves["snare_slope"][base_mask])) if np.any(base_mask) else 0.05
            snr = float(pk_val / max(base_val, 0.05))
            if is_9db:
                acc["masked_fill_9db_hits"].append(1.0 if ok else 0.0)
                acc["masked_fill_9db_snrs"].append(snr)
            else:
                acc["masked_fill_hits"].append(1.0 if ok else 0.0)
                acc["masked_fill_snrs"].append(snr)
                if not ok:
                    diagnostics.append(
                        EventDiagnostic(
                            track.track_id, track.suite, master_type, "miss", 2.0 + max(0.0, 1.0 - pk_val),
                            t_gt, "drums", ev.sub_role, f"-6dB masked fill missed (pk={pk_val:.3f}, snr={snr:.2f}x)",
                            None, None, pk_val,
                        )
                    )

        # Accent Velocity Ladder (BENCH-3: broadband fullness + 3-band envs & slopes)
        if ev.accent_tier is not None:
            w15 = np.abs(times_ms - t_gt) <= 15.0
            if np.any(w15):
                sal = (
                    0.30 * float(np.max(curves["mix_slope_mean"][w15]))
                    + 0.15 * float(np.max(curves["mix_slope"][w15]))
                    + 0.15 * float(np.max(curves["snare_slope"][w15]))
                    + 0.10 * float(np.max(curves["kick_slope"][w15]))
                    + 0.10 * float(np.max(curves["hat_slope"][w15]))
                    + 0.10 * max(0.0, float(np.max(curves["snare_env"][w15])))
                    + 0.05 * max(0.0, float(np.max(curves["kick_env"][w15])))
                    + 0.05 * max(0.0, float(np.max(curves["hat_env"][w15])))
                )
                acc["accent_tier_pairs"].append((int(ev.accent_tier), float(sal)))

        # Melody / Lead / Piano Attacks
        if "melody_attack" in tags:
            ok, k_pk, t_p, lag, pk_val = _match_event_peak(
                t_gt, pk_other, times_ms, curves["other_slope"], curves["peak_offset_other"], tol_ms=15.0
            )
            acc["melody_hits"].append(1.0 if ok else 0.0)
            if "foreground_melody" in tags:
                acc["melody_fg_hits"].append(1.0 if ok else 0.0)
            if ok and lag is not None and k_pk is not None and t_p is not None and "foreground_melody" in tags:
                acc["primary_lags_ms"].append(lag)
                acc["primary_time_lag_pairs"].append((t_gt, lag))
                if abs(t_gt - float(times_ms[k_pk])) <= 5.0:
                    acc["subframe_abs_errs_ms"].append(abs(lag))
            elif not ok:
                diagnostics.append(
                    EventDiagnostic(
                        track.track_id, track.suite, master_type, "miss", 0.9 + max(0.0, ONSET_PEAK_THRESH_MELODY - pk_val),
                        t_gt, "other", ev.sub_role, f"melody attack missed (pk={pk_val:.3f})", None, None, pk_val,
                    )
                )

        # Vocal Chop / Phrase Attacks
        if "vocal_attack" in tags:
            ok, k_pk, t_p, lag, pk_val = _match_event_peak(
                t_gt, pk_vocal, times_ms, curves["vocals_slope"], curves["peak_offset_vocals"], tol_ms=15.0
            )
            acc["vocal_hits"].append(1.0 if ok else 0.0)
            if ok and lag is not None and k_pk is not None and t_p is not None:
                acc["primary_lags_ms"].append(lag)
                acc["primary_time_lag_pairs"].append((t_gt, lag))
                if abs(t_gt - float(times_ms[k_pk])) <= 5.0:
                    acc["subframe_abs_errs_ms"].append(abs(lag))
            elif not ok:
                diagnostics.append(
                    EventDiagnostic(
                        track.track_id, track.suite, master_type, "miss", 1.1 + max(0.0, ONSET_PEAK_THRESH_VOCAL - pk_val),
                        t_gt, "vocals", ev.sub_role, f"vocal attack missed (pk={pk_val:.3f})", None, None, pk_val,
                    )
                )

        # Non-Drum Stem Bleed False-Alarm Probe (uses IDENTICAL drum peak detector!)
        if "non_drum_bleed_probe" in tags:
            fa_d, _, _, _, val_d = _match_event_peak(
                t_gt, pk_drums, times_ms, curves["drums_slope"], curves["peak_offset_drums"], tol_ms=15.0
            )
            fa_s, _, _, _, val_s = _match_event_peak(
                t_gt, pk_snare, times_ms, curves["snare_slope"], curves["peak_offset_drums"], tol_ms=15.0
            )
            is_fa = bool(fa_d or fa_s)
            acc["bleed_fa_flags"].append(1.0 if is_fa else 0.0)
            if is_fa:
                bleed_pk = max(val_d, val_s)
                diagnostics.append(
                    EventDiagnostic(
                        track.track_id, track.suite, master_type, "bleed", bleed_pk,
                        t_gt, ev.stem, ev.sub_role,
                        f"non-drum {ev.stem}/{ev.sub_role} bled into drums_s={val_d:.3f}/snare_s={val_s:.3f}",
                        None, None, bleed_pk,
                    )
                )

    # --- 2. Fast Roll Separation (valley <= 0.55 * min(p1, p2)) ---
    for rp in track.roll_pairs:
        c_roll = curves["snare_slope"] if rp.sub_role == "snare" else curves["kick_slope"]
        pks_roll = pk_snare if rp.sub_role == "snare" else pk_kick
        ok1, k1, _, _, v1 = _match_event_peak(rp.t1_ms, pks_roll, times_ms, c_roll, curves["peak_offset_drums"], tol_ms=10.0)
        ok2, k2, _, _, v2 = _match_event_peak(rp.t2_ms, pks_roll, times_ms, c_roll, curves["peak_offset_drums"], tol_ms=10.0)
        separated = False
        valley_ratio = 1.0
        if ok1 and ok2 and k1 is not None and k2 is not None and k2 >= k1 + 2:
            valley = float(np.min(c_roll[k1 + 1 : k2]))
            valley_ratio = valley / max(min(v1, v2), 1e-6)
            separated = valley_ratio <= 0.55
        acc["roll_sep_hits"].append(1.0 if separated else 0.0)
        if not separated:
            diagnostics.append(
                EventDiagnostic(
                    track.track_id, track.suite, master_type, "miss", 1.5 + valley_ratio,
                    0.5 * (rp.t1_ms + rp.t2_ms), "drums", rp.sub_role,
                    f"roll {rp.subdivision_label} smeared (ok1={ok1}, ok2={ok2}, valley_ratio={valley_ratio:.2f})",
                    None, None, valley_ratio,
                )
            )

    # --- 3. Abrupt Brake / Stop Cleanliness (<15% within <=25 ms, zero ghost ringing) ---
    brake_energy = np.maximum.reduce([curves["mix_slope"], curves["drums_slope"], curves["kick_slope"], curves["snare_slope"]])
    for bw in track.brake_windows:
        # BENCH-2: pre_mask covers the full preceding half-beat (captures Beat 2.5 snare; <15% & <=0.35 unchanged)
        pre_mask = (times_ms >= bw.t_stop_ms - 220.0) & (times_ms <= bw.t_stop_ms + 5.0)
        pre_peak = float(np.max(brake_energy[pre_mask])) if np.any(pre_mask) else 1.0
        pre_peak = max(pre_peak, 0.5)
        quiet_mask = (times_ms >= bw.t_stop_ms + 25.0) & (times_ms <= bw.t_resume_ms - 10.0)
        if not np.any(quiet_mask):
            continue
        q_vals = brake_energy[quiet_mask]
        q_max = float(np.max(q_vals))
        clean = (q_max < 0.15 * pre_peak) and (q_max <= 0.35)
        acc["brake_clean_hits"].append(1.0 if clean else 0.0)
        if not clean:
            diagnostics.append(
                EventDiagnostic(
                    track.track_id, track.suite, master_type, "brake_fail", q_max / max(pre_peak, 1e-3),
                    bw.t_stop_ms, "drums", "brake",
                    f"{bw.label} dirty tail/ghost peak={q_max:.3f} ({q_max / pre_peak * 100:.1f}% of pre={pre_peak:.2f})",
                    None, None, q_max,
                )
            )

    # --- 4. Kick-to-Snare Leakage on Isolated Kick-Only Beats ---
    for tk in track.kick_only_times_ms:
        w10 = np.abs(times_ms - tk) <= 10.0
        if np.any(w10):
            s_leak = float(np.max(curves["snare_slope"][w10]))
            acc["kick_only_snare_slopes"].append(s_leak)
            if s_leak > 0.25:
                diagnostics.append(
                    EventDiagnostic(
                        track.track_id, track.suite, master_type, "bleed", s_leak,
                        tk, "drums", "kick_to_snare", f"kick->snare leakage snare_slope={s_leak:.3f}",
                        None, None, s_leak,
                    )
                )

    # --- 5. Silent-Stem Noise Ceiling (GT stem global RMS < -45 dBFS) ---
    for s_name in ("drums", "bass", "vocals", "other"):
        gt_wav = track.gt_stems_mono_48k.get(s_name)
        if gt_wav is None:
            continue
        if _rms_dbfs(gt_wav) < -45.0:
            sf_key = f"{s_name}_fast"
            ss_key = f"{s_name}_slope"
            max_fast = float(np.max(np.abs(acoustic_u[:, cmap[sf_key]]))) if sf_key in cmap else 0.0
            max_slope = float(np.max(acoustic_u[:, cmap[ss_key]])) if (ss_key in cmap and cmap[ss_key].stop <= acoustic_u.shape[1]) else 0.0
            ceil_val = max(max_fast, max_slope)
            acc["silent_stem_ceilings"].append(ceil_val)
            if ceil_val > 0.35:
                # Find worst frame timestamp
                worst_k = int(np.argmax(np.max(np.abs(acoustic_u[:, cmap[sf_key]]), axis=1))) if max_fast >= max_slope else int(np.argmax(np.max(acoustic_u[:, cmap[ss_key]], axis=1)))
                diagnostics.append(
                    EventDiagnostic(
                        track.track_id, track.suite, master_type, "silent_noise", ceil_val,
                        float(times_ms[worst_k]), s_name, "silent_stem",
                        f"silent {s_name} ceiling={ceil_val:.3f} (max|fast|={max_fast:.3f}, max_slope={max_slope:.3f})",
                        None, None, ceil_val,
                    )
                )

    # Mid-track silent sections (Fix B1 + BENCH-4: strictly gate ALL synthetic & all real DAW sections with sep_rms < -42 dBFS;
    # log Demucs cross-stem leakage >= -42 dBFS separately as demucs_cross_stem_bleed_db)
    _stem_to_5ch_idx = {"drums": 1, "bass": 2, "vocals": 3, "other": 4}
    for sec in track.silent_sections:
        smask = (times_ms >= sec.t_start_ms + 30.0) & (times_ms <= sec.t_end_ms - 30.0)
        sf_key = f"{sec.stem}_fast"
        ss_key = f"{sec.stem}_slope"
        if np.any(smask) and sf_key in cmap:
            sub_fast = np.abs(acoustic_u[smask, cmap[sf_key]])
            sec_max_fast = float(np.max(sub_fast))
            has_slope = ss_key in cmap and cmap[ss_key].stop <= acoustic_u.shape[1]
            sub_slope = acoustic_u[smask, cmap[ss_key]] if has_slope else np.zeros((sub_fast.shape[0], 1), dtype=np.float32)
            sec_max_slope = float(np.max(sub_slope))
            sec_ceil = max(sec_max_fast, sec_max_slope)
            acc["silent_section_slopes"].append(sec_max_slope)

            sep_sec_db: float | None = None
            sep_sec_max100_db: float | None = None
            sep_stem_global_db: float | None = None
            if track.suite == "real_daw_multitracks" and separated_5ch_48k is not None:
                s_idx = _stem_to_5ch_idx.get(sec.stem)
                if s_idx is not None and s_idx < separated_5ch_48k.shape[0]:
                    sep_stem_global_db = _rms_dbfs(separated_5ch_48k[s_idx])
                    s0 = max(0, int(round((sec.t_start_ms + 30.0) * 48.0)))
                    s1 = min(separated_5ch_48k.shape[1], int(round((sec.t_end_ms - 30.0) * 48.0)))
                    if s1 > s0:
                        sep_seg = separated_5ch_48k[s_idx, s0:s1].astype(np.float64)
                        sep_sec_db = _rms_dbfs(sep_seg)
                        # BENCH-R4.2 / R5.2: Check max 100 ms local Demucs cross-stem burst alongside section mean
                        blk100 = 4800
                        hop25 = 1200
                        if sep_seg.size >= blk100:
                            sq_s = np.concatenate([[0.0], np.cumsum(sep_seg * sep_seg)])
                            st_i = np.arange(0, sep_seg.size - blk100 + 1, hop25, dtype=np.int64)
                            max_ms = float(np.max((sq_s[st_i + blk100] - sq_s[st_i]) / float(blk100)))
                            sep_sec_max100_db = -120.0 if max_ms <= 1e-24 else float(10.0 * math.log10(max_ms))
                        else:
                            sep_sec_max100_db = sep_sec_db

            if track.suite == "real_daw_multitracks":
                acc["real_daw_unfiltered_silent_ceilings"].append(sec_ceil)

            is_demucs_xbleed = (
                track.suite == "real_daw_multitracks"
                and sep_sec_db is not None
                and (
                    sep_sec_db >= -42.0
                    or (sep_sec_max100_db is not None and sep_sec_max100_db >= -35.0)
                    or (
                        sep_sec_max100_db is not None
                        and sep_stem_global_db is not None
                        and sep_sec_max100_db >= -45.0
                        and sep_sec_max100_db >= sep_stem_global_db
                    )
                )
            )
            if is_demucs_xbleed:
                assert sep_sec_db is not None
                bleed_peak_db = max(sep_sec_db, sep_sec_max100_db if sep_sec_max100_db is not None else sep_sec_db)
                acc["demucs_cross_stem_bleed_db"].append(bleed_peak_db)
            else:
                acc["silent_stem_ceilings"].append(sec_ceil)
                if sec_ceil > 0.35:
                    sub_idx = np.flatnonzero(smask)
                    if sec_max_fast >= sec_max_slope:
                        wk = int(sub_idx[int(np.argmax(np.max(sub_fast, axis=1)))])
                    else:
                        wk = int(sub_idx[int(np.argmax(np.max(sub_slope, axis=1)))])
                    diagnostics.append(
                        EventDiagnostic(
                            track.track_id, track.suite, master_type, "silent_noise", sec_ceil,
                            float(times_ms[wk]), sec.stem, sec.label,
                            f"silent section {sec.label} ({sec.stem}) ceil={sec_ceil:.3f} (max|fast|={sec_max_fast:.3f}, max_slope={sec_max_slope:.3f})",
                            None, None, sec_ceil,
                        )
                    )

    # Track-level phase drift (|median(last 25%) - median(first 25%)|)
    phase_drift_ms: float | None = None
    if len(acc["primary_time_lag_pairs"]) >= 8:
        pairs = sorted(acc["primary_time_lag_pairs"], key=lambda x: x[0])
        q = max(2, len(pairs) // 4)
        first_lags = [p[1] for p in pairs[:q]]
        last_lags = [p[1] for p in pairs[-q:]]
        phase_drift_ms = float(abs(float(np.median(last_lags)) - float(np.median(first_lags))))

    summary = _summarize_accumulators(acc, phase_drifts=[phase_drift_ms] if phase_drift_ms is not None else [], is_real_daw=(track.suite == "real_daw_multitracks"))
    summary["track_id"] = track.track_id
    summary["n_events"] = len(track.events)
    if "snare_gt_filter_counts" in track.source_meta:
        summary["snare_gt_filter_counts"] = dict(track.source_meta["snare_gt_filter_counts"])
    return summary, {"acc": acc, "phase_drift_ms": phase_drift_ms}, diagnostics


def _summarize_accumulators(
    acc: dict[str, list[Any]],
    *,
    phase_drifts: list[float],
    is_real_daw: bool = False,
) -> dict[str, Any]:
    """Compute all 18 Gate G0.5 metrics + diagnostics from pooled accumulators."""
    m: dict[str, Any] = {}
    lags = np.asarray(acc["primary_lags_ms"], dtype=np.float64)
    if lags.size > 0:
        abs_lags = np.abs(lags)
        m["onset_lag_median_ms"] = float(np.median(abs_lags))
        m["onset_lag_signed_median_ms"] = float(np.median(lags))
        m["onset_lag_p90_ms"] = float(np.percentile(abs_lags, 90))
        m["onset_lag_p99_ms"] = float(np.percentile(abs_lags, 99))
    else:
        m["onset_lag_median_ms"] = None
        m["onset_lag_signed_median_ms"] = None
        m["onset_lag_p90_ms"] = None
        m["onset_lag_p99_ms"] = None

    sf_errs = np.asarray(acc["subframe_abs_errs_ms"], dtype=np.float64)
    m["subframe_peak_offset_mae_ms"] = float(np.mean(sf_errs)) if sf_errs.size > 0 else None
    m["phase_drift_across_song_ms"] = float(max(phase_drifts)) if phase_drifts else None

    m["primary_kick_recall_10ms"] = float(np.mean(acc["kick_hits"])) if acc["kick_hits"] else None
    m["primary_snare_clap_recall_10ms"] = float(np.mean(acc["snare_hits"])) if acc["snare_hits"] else None
    m["masked_fill_recall_15ms"] = float(np.mean(acc["masked_fill_hits"])) if acc["masked_fill_hits"] else None
    m["masked_fill_snr"] = float(np.median(acc["masked_fill_snrs"])) if acc["masked_fill_snrs"] else None
    m["masked_fill_9db_recall_15ms"] = float(np.mean(acc["masked_fill_9db_hits"])) if acc["masked_fill_9db_hits"] else None
    m["masked_fill_9db_snr"] = float(np.median(acc["masked_fill_9db_snrs"])) if acc["masked_fill_9db_snrs"] else None
    m["fast_roll_separation_rate"] = float(np.mean(acc["roll_sep_hits"])) if acc["roll_sep_hits"] else None

    # Accent velocity ladder pairwise ranking accuracy + Spearman rho
    if len(acc["accent_tier_pairs"]) >= 4:
        tiers = np.array([p[0] for p in acc["accent_tier_pairs"]], dtype=np.float64)
        sals = np.array([p[1] for p in acc["accent_tier_pairs"]], dtype=np.float64)
        n_ok = 0
        n_tot = 0
        for i in range(len(tiers)):
            for j in range(i + 1, len(tiers)):
                if tiers[i] == tiers[j]:
                    continue
                n_tot += 1
                if (tiers[i] < tiers[j] and sals[i] < sals[j]) or (tiers[i] > tiers[j] and sals[i] > sals[j]):
                    n_ok += 1
        m["accent_tier_pairwise_acc"] = float(n_ok / n_tot) if n_tot > 0 else None
        rho = float(spearmanr(tiers, sals).statistic)
        m["accent_tier_spearman"] = rho if math.isfinite(rho) else 0.0
    else:
        m["accent_tier_pairwise_acc"] = None
        m["accent_tier_spearman"] = None

    m["brake_stop_clean_rate"] = float(np.mean(acc["brake_clean_hits"])) if acc["brake_clean_hits"] else None
    m["melody_lead_attack_recall_15ms"] = float(np.mean(acc["melody_hits"])) if acc["melody_hits"] else None
    m["melody_lead_foreground_recall_15ms"] = float(np.mean(acc["melody_fg_hits"])) if acc["melody_fg_hits"] else None
    m["vocal_attack_recall_15ms"] = float(np.mean(acc["vocal_hits"])) if acc["vocal_hits"] else None
    m["stem_bleed_false_alarm"] = float(np.mean(acc["bleed_fa_flags"])) if acc["bleed_fa_flags"] else None

    if acc["kick_only_snare_slopes"] and acc["active_snare_slopes"]:
        denom = max(float(np.median(acc["active_snare_slopes"])), 1e-4)
        m["kick_to_snare_leakage"] = float(np.mean(acc["kick_only_snare_slopes"]) / denom)
    else:
        m["kick_to_snare_leakage"] = None

    if acc["active_snare_zs"]:
        zs = np.asarray(acc["active_snare_zs"], dtype=np.float64)
        m["active_snare_z_strict_min"] = float(np.min(zs))
        # Per SPEC-v4_4 Rev 3 #16: strict min on synthetic -6dB+ fills; P05 on real DAW prominent snares
        m["active_snare_z_min"] = float(np.percentile(zs, 5)) if is_real_daw else float(np.min(zs))
    else:
        m["active_snare_z_strict_min"] = None
        m["active_snare_z_min"] = None

    m["silent_stem_noise_ceiling"] = float(max(acc["silent_stem_ceilings"])) if acc["silent_stem_ceilings"] else None
    m["silent_section_slope_ceiling"] = float(max(acc["silent_section_slopes"])) if acc["silent_section_slopes"] else None
    m["demucs_cross_stem_bleed_db"] = (
        round(float(max(acc["demucs_cross_stem_bleed_db"])), 2) if acc.get("demucs_cross_stem_bleed_db") else None
    )
    m["real_daw_unfiltered_silent_section_ceiling"] = (
        round(float(max(acc["real_daw_unfiltered_silent_ceilings"])), 4)
        if acc.get("real_daw_unfiltered_silent_ceilings")
        else None
    )
    return m


def evaluate_gate_thresholds(metrics: dict[str, Any]) -> tuple[bool, list[str]]:
    """Evaluate all non-None metrics against locked ultra-strict GATE_G05_THRESHOLDS."""
    failures: list[str] = []
    for key, (op, thresh) in GATE_G05_THRESHOLDS.items():
        val = metrics.get(key)
        if val is None:
            continue
        fval = float(val)
        ok = (fval <= thresh) if op == "le" else (fval >= thresh)
        if not ok:
            cmp_s = "<=" if op == "le" else ">="
            failures.append(f"{key}={fval:.4f} (need {cmp_s} {thresh})")
    return len(failures) == 0, failures


# ---------------------------------------------------------------------------
# Head-to-Head Baseline (v4.3.1) vs v4.4: inoqx - JUNE 11-Fill Probe
# ---------------------------------------------------------------------------


def run_june_11_fill_probe(
    june_audio_path: Path,
    *,
    device: str = "auto",
    torch_home: Path | None = None,
    sep_cache_dir: Path | None = None,
    v44_model: str = "htdemucs_ft",
    v44_shifts: int = 1,
    separator_fn: SeparatorFn | None = None,
    cochlear_overrides: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compare v4.3.1 (htdemucs shifts=0 + v4.2) vs v4.4 (htdemucs_ft shifts=1 + v4.4) on JUNE 11 fills."""
    mono_48k = audio_loader.decode_file_mono_48k(june_audio_path)
    stereo_44k1 = audio_loader.decode_file_stereo_44k1(june_audio_path)

    t42, u42, sep42 = run_frontend_on_mix_only(
        stereo_44k1,
        mono_48k,
        frontend_version="v4.2",
        model_name="htdemucs",
        shifts=0,
        device=device,
        torch_home=torch_home,
        separator_fn=separator_fn,
        sep_cache_dir=sep_cache_dir,
    )
    t44, u44, sep44 = run_frontend_on_mix_only(
        stereo_44k1,
        mono_48k,
        frontend_version="v4.4",
        model_name=v44_model,
        shifts=v44_shifts,
        device=device,
        torch_home=torch_home,
        separator_fn=separator_fn,
        sep_cache_dir=sep_cache_dir,
        cochlear_overrides=cochlear_overrides,
    )

    cmap42 = resolve_channel_map("v4.2", "D1")
    cmap44 = resolve_channel_map("v4.4", "D1")
    c42 = _extract_audit_curves(u42, cmap42)
    c44 = _extract_audit_curves(u44, cmap44)

    beat_ms = 60000.0 / JUNE_BPM  # 292.6819 ms
    per_fill: list[dict[str, Any]] = []

    def _slot_val(times: np.ndarray, arr: np.ndarray, t_ms: float, half_win: float = 15.0) -> float:
        mask = np.abs(times - t_ms) <= half_win
        return float(np.max(arr[mask])) if np.any(mask) else 0.0

    for m_bar, b_idx in JUNE_11_FILLS:
        t0 = JUNE_OFFSET_MS + (m_bar * 4 + b_idx) * beat_ms
        t25 = t0 + 0.25 * beat_ms
        t50 = t0 + 0.50 * beat_ms
        t75 = t0 + 0.75 * beat_ms

        # v4.3.1 baseline: drums_fast Z-score + mix_slope
        v42_z50 = _slot_val(t42, c42["snare_env"], t50)
        v42_z75 = _slot_val(t42, c42["snare_env"], t75)
        v42_ms50 = _slot_val(t42, c42["mix_slope"], t50)
        v42_ms75 = _slot_val(t42, c42["mix_slope"], t75)
        v42_ds25 = _slot_val(t42, c42["snare_slope"], t25)
        v42_ds50 = _slot_val(t42, c42["snare_slope"], t50)
        v42_ds75 = _slot_val(t42, c42["snare_slope"], t75)

        # v4.4 candidate: dedicated drums_snare_env Z-score + drums_snare_slope + fill contrast vs .25
        v44_z50 = _slot_val(t44, c44["snare_env"], t50)
        v44_z75 = _slot_val(t44, c44["snare_env"], t75)
        v44_ss25 = _slot_val(t44, c44["snare_slope"], t25)
        v44_ss50 = _slot_val(t44, c44["snare_slope"], t50)
        v44_ss75 = _slot_val(t44, c44["snare_slope"], t75)
        v44_ds50 = _slot_val(t44, c44["drums_slope"], t50)
        v44_ds75 = _slot_val(t44, c44["drums_slope"], t75)

        per_fill.append(
            {
                "fill_id": f"m={m_bar}.{b_idx}",
                "t_beat_ms": round(t0, 2),
                "v4_3_1": {
                    "drums_snare_z_50": round(v42_z50, 3),
                    "drums_snare_z_75": round(v42_z75, 3),
                    "mix_slope_50": round(v42_ms50, 3),
                    "mix_slope_75": round(v42_ms75, 3),
                    "fill_vs_25_ratio": round(min(v42_ds50, v42_ds75) / max(v42_ds25, 0.05), 2),
                },
                "v4_4": {
                    "drums_snare_z_50": round(v44_z50, 3),
                    "drums_snare_z_75": round(v44_z75, 3),
                    "drums_snare_slope_25": round(v44_ss25, 3),
                    "drums_snare_slope_50": round(v44_ss50, 3),
                    "drums_snare_slope_75": round(v44_ss75, 3),
                    "drums_slope_50": round(v44_ds50, 3),
                    "drums_slope_75": round(v44_ds75, 3),
                    "fill_vs_25_ratio": round(min(v44_ss50, v44_ss75) / max(v44_ss25, 0.05), 2),
                    "both_slots_active": bool(v44_ss50 >= ONSET_PEAK_THRESH_DRUM and v44_ss75 >= ONSET_PEAK_THRESH_DRUM),
                },
            }
        )

    probe_json = {
        "audio_path": str(june_audio_path),
        "bpm": JUNE_BPM,
        "offset_ms": JUNE_OFFSET_MS,
        "v4_3_1": {
            "mean_snare_z_50": round(float(np.mean([f["v4_3_1"]["drums_snare_z_50"] for f in per_fill])), 3),
            "mean_snare_z_75": round(float(np.mean([f["v4_3_1"]["drums_snare_z_75"] for f in per_fill])), 3),
            "min_snare_z_50_75": round(float(min(min(f["v4_3_1"]["drums_snare_z_50"], f["v4_3_1"]["drums_snare_z_75"]) for f in per_fill)), 3),
        },
        "v4_4": {
            "mean_snare_z_50": round(float(np.mean([f["v4_4"]["drums_snare_z_50"] for f in per_fill])), 3),
            "mean_snare_z_75": round(float(np.mean([f["v4_4"]["drums_snare_z_75"] for f in per_fill])), 3),
            "min_snare_z_50_75": round(float(min(min(f["v4_4"]["drums_snare_z_50"], f["v4_4"]["drums_snare_z_75"]) for f in per_fill)), 3),
            "mean_snare_slope_50": round(float(np.mean([f["v4_4"]["drums_snare_slope_50"] for f in per_fill])), 3),
            "mean_snare_slope_75": round(float(np.mean([f["v4_4"]["drums_snare_slope_75"] for f in per_fill])), 3),
            "fills_both_slots_detected": int(sum(1 for f in per_fill if f["v4_4"]["both_slots_active"])),
            "total_fills": len(per_fill),
        },
        "per_fill": per_fill,
    }
    raw_bundle = {
        "mono_48k": mono_48k,
        "t42": t42,
        "u42": u42,
        "sep42": sep42,
        "c42": c42,
        "t44": t44,
        "u44": u44,
        "sep44": sep44,
        "c44": c44,
    }
    return probe_json, raw_bundle


# ---------------------------------------------------------------------------
# LLM Raw-Signal Forensic Slice Dumper (~20-40 KB Compact Markdown + Sparklines)
# ---------------------------------------------------------------------------


_SPARK_CHARS = " ▁▂▃▄▅▆▇█"


def _spark(val: float, vmax: float = 3.0) -> str:
    if vmax <= 1e-9 or not math.isfinite(val):
        return _SPARK_CHARS[0]
    frac = max(0.0, min(1.0, val / vmax))
    return _SPARK_CHARS[int(round(frac * (len(_SPARK_CHARS) - 1)))]


def _spark_line(vals: np.ndarray, vmax: float | None = None) -> str:
    if vals.size == 0:
        return ""
    mx = float(np.max(vals)) if vmax is None else vmax
    mx = max(mx, 1e-6)
    return "".join(_spark(float(v), mx) for v in vals)


def _rms_2ms_profile(wav_48k: np.ndarray, t_start_ms: float, t_end_ms: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute 2 ms resolution RMS profile (96 samples per step @ 48 kHz)."""
    times = np.arange(t_start_ms, t_end_ms + 0.01, 2.0, dtype=np.float64)
    vals = np.zeros(times.size, dtype=np.float32)
    n = wav_48k.shape[0]
    for i, tm in enumerate(times):
        s0 = max(0, int(round((tm - 1.0) * 48.0)))
        s1 = min(n, int(round((tm + 1.0) * 48.0)))
        if s1 > s0:
            seg = wav_48k[s0:s1].astype(np.float64)
            vals[i] = float(math.sqrt(float(np.mean(seg * seg))))
    return times, vals


def _format_2ms_attack_strip(
    art: TrackRunArtifacts,
    t_center_ms: float,
    target_stem: str,
    half_win_ms: float = 20.0,
) -> list[str]:
    """Compact 2 ms raw-mix, dry-GT stem, and Demucs-separated stem envelope strip around t_gt +- 20 ms."""
    t0, t1 = max(0.0, t_center_ms - half_win_ms), min(art.track.duration_ms, t_center_ms + half_win_ms)
    ts, mix_2ms = _rms_2ms_profile(art.mix_mono_48k, t0, t1)
    gt_wav = art.track.gt_stems_mono_48k.get(target_stem, art.track.gt_stems_mono_48k.get("drums", art.mix_mono_48k))
    _, gt_2ms = _rms_2ms_profile(gt_wav, t0, t1)
    disp_target = target_stem
    # #70 #5: Fall back to drums.wav when a partial sub-stem (e.g. heroic_remix kick.wav/snare.wav after 12 s) is silent
    if target_stem in ("kick", "snare", "hat") and (gt_2ms.size == 0 or float(np.max(gt_2ms)) < 1e-3):
        if "drums" in art.track.gt_stems_mono_48k:
            _, gt_2ms = _rms_2ms_profile(art.track.gt_stems_mono_48k["drums"], t0, t1)
            disp_target = f"drums (fallback from silent {target_stem})"

    stem_idx_map = {"drums": 1, "kick": 1, "snare": 1, "hat": 1, "bass": 2, "vocals": 3, "other": 4}
    s_idx = stem_idx_map.get(target_stem, 1)
    _, sep_2ms = _rms_2ms_profile(art.separated_5ch_48k[s_idx], t0, t1)

    rel_hdr = " ".join(f"{(t - t_center_ms):+3.0f}" for t in ts[::2])
    gt_pk_t = float(ts[int(np.argmax(gt_2ms))]) if gt_2ms.size else t_center_ms
    sep_pk_t = float(ts[int(np.argmax(sep_2ms))]) if sep_2ms.size else t_center_ms
    return [
        f"- **2 ms Envelope Strip (`t_gt={t_center_ms:.1f} ms`, target=`{disp_target}`)**:",
        f"  - `dt_ms (every 4ms)`: `{rel_hdr}`",
        f"  - `raw_mix_2ms  ` (pk={float(np.max(mix_2ms)) if mix_2ms.size else 0.0:.3f}): `{_spark_line(mix_2ms)}`",
        f"  - `gt_dry_2ms   ` (pk={float(np.max(gt_2ms)) if gt_2ms.size else 0.0:.3f} @ {gt_pk_t - t_center_ms:+.1f}ms): `{_spark_line(gt_2ms)}`",
        f"  - `demucs_2ms   ` (pk={float(np.max(sep_2ms)) if sep_2ms.size else 0.0:.3f} @ {sep_pk_t - t_center_ms:+.1f}ms): `{_spark_line(sep_2ms)}`",
    ]


def _format_10ms_frame_table(
    art: TrackRunArtifacts,
    t_start_ms: float,
    t_end_ms: float,
    *,
    t_gt_ref: float | None = None,
    max_rows: int = 38,
) -> list[str]:
    """Render compact 10 ms acoustic_u table matching board #45 columns."""
    curves = _extract_audit_curves(art.acoustic_u, art.channel_map)
    mask = (art.times_ms >= t_start_ms) & (art.times_ms <= t_end_ms)
    idxs = np.flatnonzero(mask)
    if idxs.size > max_rows:
        step = max(1, int(math.ceil(idxs.size / max_rows)))
        idxs = idxs[::step]

    lines = [
        "| t_k | mix_s | drm_s | kck_e/s | snr_e/s | hat_e/s | oth_s | voc_s | d_mix | d_drm | t_pred | lag | bar |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|",
    ]
    for k in idxs:
        tk = float(art.times_ms[k])
        ms = float(curves["mix_slope"][k])
        ds = float(curves["drums_slope"][k])
        ke, ks = float(curves["kick_env"][k]), float(curves["kick_slope"][k])
        se, ss = float(curves["snare_env"][k]), float(curves["snare_slope"][k])
        he, hs = float(curves["hat_env"][k]), float(curves["hat_slope"][k])
        os_ = float(curves["other_slope"][k])
        vs = float(curves["vocals_slope"][k])
        dm = float(curves["peak_offset_mix"][k]) * 5.0
        dd = float(curves["peak_offset_drums"][k]) * 5.0
        tp = tk + dd
        lag_s = f"{tp - t_gt_ref:+.1f}" if (t_gt_ref is not None and abs(tk - t_gt_ref) <= 25.0) else "-"
        bar = f"M{_spark(ms, 2.5)}K{_spark(ks, 2.5)}S{_spark(ss, 2.5)}O{_spark(os_, 2.0)}V{_spark(vs, 2.0)}"
        lines.append(
            f"| {tk:7.1f} | {ms:4.2f} | {ds:4.2f} | {ke:+4.1f}/{ks:4.2f} | {se:+4.1f}/{ss:4.2f} | "
            f"{he:+4.1f}/{hs:4.2f} | {os_:4.2f} | {vs:4.2f} | {dm:+4.1f} | {dd:+4.1f} | {tp:7.1f} | {lag_s} | `{bar}` |"
        )
    return lines


def write_raw_slices_markdown(
    out_path: Path,
    *,
    round_num: int,
    report_json: dict[str, Any],
    artifacts_by_key: dict[tuple[str, str], TrackRunArtifacts],
    all_diagnostics: list[EventDiagnostic],
    june_raw_bundle: dict[str, Any] | None = None,
) -> Path:
    """Write compact (~20-40 KB) LLM-readable raw-signal forensic slice report."""
    dsp_p = report_json.get("dsp_params", {})
    ccfg = dsp_p.get("cochlear_config", {})
    compact_dsp = {
        "model": dsp_p.get("model_name"),
        "shifts": dsp_p.get("shifts"),
        "fv": dsp_p.get("frontend_version"),
        "hash": dsp_p.get("cfg_hash"),
        "slope_ms": [ccfg.get("slope_lag_ms"), ccfg.get("slope_body_lag_ms"), ccfg.get("slope_body_weight")],
        "drum_hz": [ccfg.get("drum_kick_hi_hz"), ccfg.get("drum_snare_lo_hz"), ccfg.get("drum_snare_hi_hz")],
        "drum_gamma": ccfg.get("drum_macro_gamma"),
        "stem_gate_dbfs": ccfg.get("stem_active_dbfs"),
        "std_floor": [ccfg.get("stem_std_floor_ratio"), ccfg.get("stem_std_floor_min")],
    }
    lines: list[str] = [
        f"# Gate G0.5 Raw-Signal Forensic Slices — Round {round_num}",
        "",
        f"- **Gate Passed (Numeric)**: `{report_json['gate_passed']}`",
        f"- **DSP Config**: `{json.dumps(compact_dsp, sort_keys=True)}`",
        "",
        "## 1. Gate G0.5 Metric Summary (Dynamic `-14 LUFS` vs Brickwall `-5 LUFS + 192k MP3`)",
        "",
        "| Metric | Gate | Syn Dyn | Syn BW+MP3 | Real Dyn | Real BW+MP3 |",
        "|:---|:---:|---:|---:|---:|---:|",
    ]

    suites = report_json.get("suites", {})
    syn_d = suites.get("synthetic_suite", {}).get("dynamic", {}).get("metrics", {})
    syn_b = suites.get("synthetic_suite", {}).get("brickwall_mp3", {}).get("metrics", {})
    real_d = suites.get("real_daw_multitracks", {}).get("dynamic", {}).get("metrics", {})
    real_b = suites.get("real_daw_multitracks", {}).get("brickwall_mp3", {}).get("metrics", {})

    def _fmt_m(d: dict[str, Any], key: str) -> str:
        v = d.get(key)
        if v is None:
            return "—"
        op, th = GATE_G05_THRESHOLDS.get(key, ("ge", 0.0))
        ok = (float(v) <= th) if op == "le" else (float(v) >= th)
        mark = "OK" if ok else "**FAIL**"
        if key in GATE_G05_THRESHOLDS:
            return f"{float(v):.3f} ({mark})"
        return f"{float(v):.3f}"

    for key, (op, th) in GATE_G05_THRESHOLDS.items():
        cmp_s = "<=" if op == "le" else ">="
        lines.append(
            f"| `{key}` | `{cmp_s} {th}` | {_fmt_m(syn_d, key)} | {_fmt_m(syn_b, key)} | {_fmt_m(real_d, key)} | {_fmt_m(real_b, key)} |"
        )
    lines.append(
        f"| `onset_lag_signed_median_ms` (diag) | `|<= 1.0|` | {_fmt_m(syn_d, 'onset_lag_signed_median_ms')} | "
        f"{_fmt_m(syn_b, 'onset_lag_signed_median_ms')} | {_fmt_m(real_d, 'onset_lag_signed_median_ms')} | {_fmt_m(real_b, 'onset_lag_signed_median_ms')} |"
    )

    # Compact Demucs Separation Diagnostic Summary (post-hoc GT vs Demucs RMS/corr)
    lines.extend([
        "",
        "### Demucs Stem Separation Telemetry (Dynamic Master: `gt_dB / sep_dB / corr`)",
        "",
        "| Track | drums | bass | vocals | other |",
        "|:---|:---:|:---:|:---:|:---:|",
    ])
    for sname in ("synthetic_suite", "real_daw_multitracks"):
        for pt in suites.get(sname, {}).get("dynamic", {}).get("per_track", []):
            sd = pt.get("demucs_stem_diagnostics", {})
            if not sd:
                continue
            cols = []
            for st in ("drums", "bass", "vocals", "other"):
                d = sd.get(st)
                cols.append(f"{d['gt_rms_dbfs']:+.0f}/{d['sep_rms_dbfs']:+.0f}/{d['corr']:.2f}" if d else "—")
            lines.append(f"| `{pt['track_id']}` | {' | '.join(cols)} |")

    # Helper to dump Top-K diagnostic slices
    def _dump_top_diags(title: str, kinds: tuple[str, ...], limit: int = 5) -> None:
        cands = sorted([d for d in all_diagnostics if d.kind in kinds], key=lambda x: -x.severity)
        lines.extend(["", f"## {title}", ""])
        if not cands:
            lines.append("_Zero failures recorded in this category._")
            return
        # Deduplicate near-identical timestamps on the same track+master
        picked: list[EventDiagnostic] = []
        for c in cands:
            if any(p.track_id == c.track_id and p.master_type == c.master_type and abs(p.time_ms - c.time_ms) < 40.0 for p in picked):
                continue
            picked.append(c)
            if len(picked) >= limit:
                break
        for idx, d in enumerate(picked, 1):
            lines.append(f"### {idx}. `{d.track_id}` [{d.master_type}] @ `t={d.time_ms:.1f} ms` ({d.stem}/{d.sub_role}) — {d.detail}")
            art = artifacts_by_key.get((d.track_id, d.master_type))
            if art is not None:
                tgt = d.sub_role if d.sub_role in art.track.gt_stems_mono_48k else d.stem
                lines.extend(_format_2ms_attack_strip(art, d.time_ms, tgt, half_win_ms=20.0))
                lines.append("")
                lines.extend(_format_10ms_frame_table(art, d.time_ms - 30.0, d.time_ms + 40.0, t_gt_ref=d.time_ms, max_rows=9))
                lines.append("")

    _dump_top_diags("2. Top-5 Worst Misses / Smears", ("miss",), limit=5)
    _dump_top_diags("3. Top-5 Worst Lag Outliers", ("lag_outlier",), limit=5)
    _dump_top_diags("4. Top-5 Worst Bleed / Brake / Silent-Noise Failures", ("bleed", "brake_fail", "silent_noise"), limit=5)

    # --- 5. Canonical Fixed Forensic Windows ---
    lines.extend(["", "## 5. Canonical Fixed Forensic Windows", ""])
    canon_targets = [
        ("syn_hardstyle_masked_fills", "dynamic", "snare"),
        ("syn_hardstyle_masked_fills", "brickwall_mp3", "snare"),
        ("syn_speedcore_triplet_rolls", "brickwall_mp3", "snare"),
        ("syn_abrupt_brakes", "brickwall_mp3", "drums"),
    ]
    # Add up to 2 real DAW tracks automatically
    real_ids = sorted({tid for (tid, mtype), a in artifacts_by_key.items() if a.track.suite == "real_daw_multitracks" and mtype == "dynamic"})
    for rid in real_ids[:2]:
        canon_targets.append((rid, "dynamic", "drums"))

    for tid, mtype, tgt_stem in canon_targets:
        art = artifacts_by_key.get((tid, mtype))
        if art is None:
            continue
        c0, c1 = art.track.canonical_slice_ms
        # Keep window tight (~200 ms) for crisp ~30-40 KB LLM inspection
        c1 = min(c1, c0 + 210.0)
        lines.append(f"### Canonical: `{tid}` [{mtype}] (`{c0:.1f}–{c1:.1f} ms`)")
        # Pick representative GT event near center for 2 ms strip
        mid_ev = [e for e in art.track.events if c0 <= e.time_ms <= c1]
        t_ref = mid_ev[len(mid_ev) // 2].time_ms if mid_ev else 0.5 * (c0 + c1)
        lines.extend(_format_2ms_attack_strip(art, t_ref, tgt_stem, half_win_ms=20.0))
        lines.append("")
        lines.extend(_format_10ms_frame_table(art, c0, c1, t_gt_ref=t_ref, max_rows=22))
        lines.append("")

    # --- 6. inoqx - JUNE m=39.2-39.3 Exact 42244 Bug Window (v4.3.1 vs v4.4 Side-by-Side) ---
    if june_raw_bundle is not None:
        beat_ms = 60000.0 / JUNE_BPM
        t39_2 = JUNE_OFFSET_MS + (39 * 4 + 2) * beat_ms  # 46319.7 ms
        t39_3 = JUNE_OFFSET_MS + (39 * 4 + 3) * beat_ms  # 46612.4 ms
        w0, w1 = t39_2 - 20.0, t39_3 + beat_ms + 20.0
        t42, c42 = june_raw_bundle["t42"], june_raw_bundle["c42"]
        t44, c44 = june_raw_bundle["t44"], june_raw_bundle["c44"]

        lines.extend(
            [
                f"## 6. `inoqx - JUNE` `m=39.2–39.3` Exact `42244` Bug Window (`{w0:.1f}–{w1:.1f} ms`)",
                "",
                f"- **Grid**: `m=39.2` = `{t39_2:.1f} ms` (`.50={t39_2 + 0.5*beat_ms:.1f}`, `.75={t39_2 + 0.75*beat_ms:.1f}`); "
                f"`m=39.3` = `{t39_3:.1f} ms` (`.50={t39_3 + 0.5*beat_ms:.1f}`, `.75={t39_3 + 0.75*beat_ms:.1f}`)",
                "",
                "| t_k | slot | v4.3.1 snr_z | v4.3.1 mix_s | v4.4 snr_z | v4.4 snr_s | v4.4 kck_s | v4.4 drm_s | d_drm | bar(v4.4) |",
                "|---:|:---|---:|---:|---:|---:|---:|---:|---:|:---|",
            ]
        )
        idxs = np.flatnonzero((t44 >= w0) & (t44 <= w1))
        for k in idxs:
            tk = float(t44[k])
            # Label closest quarter-beat slot
            rel_b = (tk - t39_2) / beat_ms
            b_off = int(math.floor(rel_b + 0.06))
            frac = rel_b - b_off
            slot = ""
            for name, target_f in ((".00", 0.0), (".25", 0.25), (".50", 0.50), (".75", 0.75)):
                if abs(frac - target_f) < 0.035:
                    slot = f"39.{2 + b_off}{name}"
                    break
            k42 = int(np.argmin(np.abs(t42 - tk)))
            z42 = float(c42["snare_env"][k42])
            ms42 = float(c42["mix_slope"][k42])
            z44 = float(c44["snare_env"][k])
            ss44 = float(c44["snare_slope"][k])
            ks44 = float(c44["kick_slope"][k])
            ds44 = float(c44["drums_slope"][k])
            dd = float(c44["peak_offset_drums"][k]) * 5.0
            bar = f"K{_spark(ks44, 2.5)}S{_spark(ss44, 2.5)}D{_spark(ds44, 2.5)}"
            lines.append(
                f"| {tk:7.1f} | {slot:7s} | {z42:+6.2f} | {ms42:5.2f} | {z44:+6.2f} | {ss44:5.2f} | {ks44:5.2f} | {ds44:5.2f} | {dd:+4.1f} | `{bar}` |"
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


# ---------------------------------------------------------------------------
# Full Gate G0.5 Audit Orchestrator & CLI
# ---------------------------------------------------------------------------


def _prepare_master_mix(
    track: AuditTrack,
    master_type: Literal["dynamic", "brickwall_mp3"],
    *,
    tmp_dir: Path,
    skip_mp3_codec: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Produce (stereo_44k1, mono_48k) for ONLY the mix audio (strict zero-leakage input)."""
    if master_type == "dynamic":
        if track.mix_dynamic_path is not None and track.mix_dynamic_path.is_file():
            mono_48k = audio_loader.decode_file_mono_48k(track.mix_dynamic_path)
            stereo_44k1 = audio_loader.decode_file_stereo_44k1(track.mix_dynamic_path)
            return stereo_44k1, mono_48k
        dyn_48k = render_dynamic_master(track.mix_stereo_48k, target_lufs=-14.0)
        mono_48k = dyn_48k.mean(axis=0).astype(np.float32)
        stereo_44k1 = np.stack([resample_poly(dyn_48k[c], 147, 160).astype(np.float32) for c in range(2)], axis=0)
        return stereo_44k1, mono_48k

    # brickwall_mp3 (-5 LUFS + 192 kbps MP3 round-trip)
    if track.mix_brickwall_mp3_path is not None and track.mix_brickwall_mp3_path.is_file():
        mono_48k = audio_loader.decode_file_mono_48k(track.mix_brickwall_mp3_path)
        stereo_44k1 = audio_loader.decode_file_stereo_44k1(track.mix_brickwall_mp3_path)
        return stereo_44k1, mono_48k

    bw_48k = render_brickwall_master(track.mix_stereo_48k, target_lufs=-5.0)
    if skip_mp3_codec:
        mono_48k = bw_48k.mean(axis=0).astype(np.float32)
        stereo_44k1 = np.stack([resample_poly(bw_48k[c], 147, 160).astype(np.float32) for c in range(2)], axis=0)
        return stereo_44k1, mono_48k
    return mp3_roundtrip_stereo_44k1_and_mono_48k(bw_48k, tmp_dir=tmp_dir, tag=f"{track.track_id}_bw")


def run_gate_g05_audit(
    *,
    round_num: int = 1,
    bench_dir: Path | None = None,
    june_audio_path: Path | None = None,
    out_report: Path | None = None,
    out_raw_slices: Path | None = None,
    tmp_dir: Path | None = None,
    sep_cache_dir: Path | None = None,
    model_name: str = "htdemucs_ft",
    shifts: int = 1,
    overlap: float = 0.25,
    frontend_version: str = "v4.4",
    device: str = "auto",
    torch_home: Path | None = None,
    include_synthetic: bool = True,
    include_baseline_synthetic: bool = False,
    skip_mp3_codec: bool = False,
    separator_fn: SeparatorFn | None = None,
    cochlear_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run full Gate G0.5 Glass-Box Frontend Audit and write JSON + raw-slice Markdown reports."""
    t_start = time.perf_counter()
    resolved_tmp = tmp_dir if tmp_dir is not None else Path(os.environ.get("TEMP", r"E:\liquid_mania_v4\tmp")) / "g05_audit"
    resolved_tmp.mkdir(parents=True, exist_ok=True)

    cmap = resolve_channel_map(frontend_version, "D1")
    tracks_by_suite: dict[str, list[AuditTrack]] = {}
    if include_synthetic:
        tracks_by_suite["synthetic_suite"] = build_synthetic_stress_suite(bench_dir=bench_dir)
    real_tracks = discover_daw_bench_tracks(bench_dir)
    if real_tracks:
        tracks_by_suite["real_daw_multitracks"] = real_tracks

    suites_out: dict[str, Any] = {}
    artifacts_by_key: dict[tuple[str, str], TrackRunArtifacts] = {}
    all_diagnostics: list[EventDiagnostic] = []
    overall_pass = True

    for suite_name, suite_tracks in tracks_by_suite.items():
        suites_out[suite_name] = {}
        is_real = suite_name == "real_daw_multitracks"
        for master_type in ("dynamic", "brickwall_mp3"):
            pooled_acc: dict[str, list[Any]] = {}
            phase_drifts: list[float] = []
            per_track_list: list[dict[str, Any]] = []

            for trk in suite_tracks:
                st44, mono48 = _prepare_master_mix(
                    trk,
                    master_type,  # type: ignore[arg-type]
                    tmp_dir=resolved_tmp,
                    skip_mp3_codec=skip_mp3_codec,
                )
                times_ms, acoustic_u, sep_5ch = run_frontend_on_mix_only(
                    st44,
                    mono48,
                    frontend_version=frontend_version,
                    model_name=model_name,
                    shifts=shifts,
                    overlap=overlap,
                    device=device,
                    torch_home=torch_home,
                    separator_fn=separator_fn,
                    sep_cache_dir=sep_cache_dir,
                    cochlear_overrides=cochlear_overrides,
                )
                trk_summary, raw_bundle, trk_diags = evaluate_track_metrics(
                    trk, times_ms, acoustic_u, master_type=master_type, cmap=cmap, separated_5ch_48k=sep_5ch
                )
                # Post-hoc read-only Demucs separation diagnostic (never fed to frontend!)
                sep_diag: dict[str, dict[str, float]] = {}
                for s_i, s_nm in enumerate(STEM_ORDER[1:], start=1):
                    gt_s = trk.gt_stems_mono_48k.get(s_nm)
                    if gt_s is not None:
                        sep_s = sep_5ch[s_i]
                        n_cmp = min(gt_s.shape[0], sep_s.shape[0])
                        g_arr = gt_s[:n_cmp].astype(np.float64)
                        s_arr = sep_s[:n_cmp].astype(np.float64)
                        g_rms = _rms_dbfs(g_arr)
                        s_rms = _rms_dbfs(s_arr)
                        denom = float(np.linalg.norm(g_arr) * np.linalg.norm(s_arr))
                        corr = float(np.dot(g_arr, s_arr) / denom) if denom > 1e-9 else 0.0
                        sep_diag[s_nm] = {
                            "gt_rms_dbfs": round(g_rms, 2),
                            "sep_rms_dbfs": round(s_rms, 2),
                            "corr": round(corr, 3),
                        }
                trk_summary["demucs_stem_diagnostics"] = sep_diag
                per_track_list.append(trk_summary)
                all_diagnostics.extend(trk_diags)
                for k_acc, vals in raw_bundle["acc"].items():
                    pooled_acc.setdefault(k_acc, []).extend(vals)
                if raw_bundle["phase_drift_ms"] is not None:
                    phase_drifts.append(raw_bundle["phase_drift_ms"])

                artifacts_by_key[(trk.track_id, master_type)] = TrackRunArtifacts(
                    track=trk,
                    master_type=master_type,
                    mix_mono_48k=mono48,
                    separated_5ch_48k=sep_5ch,
                    times_ms=times_ms,
                    acoustic_u=acoustic_u,
                    channel_map=cmap,
                    metrics=trk_summary,
                    diagnostics=trk_diags,
                )

            suite_metrics = _summarize_accumulators(pooled_acc, phase_drifts=phase_drifts, is_real_daw=is_real)
            m_passed, m_failures = evaluate_gate_thresholds(suite_metrics)
            if not m_passed:
                overall_pass = False
            suites_out[suite_name][master_type] = {
                "gate_passed": m_passed,
                "metrics": suite_metrics,
                "failures": m_failures,
                "per_track": per_track_list,
            }

    # Optional v4.2 baseline comparison on synthetic dynamic suite
    baseline_syn: dict[str, Any] | None = None
    if include_baseline_synthetic and "synthetic_suite" in tracks_by_suite:
        cmap42 = resolve_channel_map("v4.2", "D1")
        b_acc: dict[str, list[Any]] = {}
        b_drifts: list[float] = []
        for trk in tracks_by_suite["synthetic_suite"]:
            st44, mono48 = _prepare_master_mix(trk, "dynamic", tmp_dir=resolved_tmp, skip_mp3_codec=skip_mp3_codec)
            t42, u42, _ = run_frontend_on_mix_only(
                st44,
                mono48,
                frontend_version="v4.2",
                model_name="htdemucs",
                shifts=0,
                device=device,
                torch_home=torch_home,
                separator_fn=separator_fn,
                sep_cache_dir=sep_cache_dir,
            )
            _, rb, _ = evaluate_track_metrics(trk, t42, u42, master_type="dynamic", cmap=cmap42)
            for k_acc, vals in rb["acc"].items():
                b_acc.setdefault(k_acc, []).extend(vals)
            if rb["phase_drift_ms"] is not None:
                b_drifts.append(rb["phase_drift_ms"])
        bm = _summarize_accumulators(b_acc, phase_drifts=b_drifts, is_real_daw=False)
        bp, bf = evaluate_gate_thresholds(bm)
        baseline_syn = {"gate_passed": bp, "metrics": bm, "failures": bf}

    # Optional inoqx - JUNE 11-Fill Head-to-Head Probe
    june_probe_json: dict[str, Any] | None = None
    june_raw_bundle: dict[str, Any] | None = None
    if june_audio_path is not None and june_audio_path.is_file():
        june_probe_json, june_raw_bundle = run_june_11_fill_probe(
            june_audio_path,
            device=device,
            torch_home=torch_home,
            sep_cache_dir=sep_cache_dir,
            v44_model=model_name,
            v44_shifts=shifts,
            separator_fn=separator_fn,
            cochlear_overrides=cochlear_overrides,
        )

    # Offload cached Demucs weights cleanly after run
    if separator_fn is None:
        audio_loader.offload_htdemucs_cache(torch_home)

    cfg_for_log = cochlear_async.CochlearFrontendConfig(
        trigger_variant="A3",
        demucs_variant="D1",
        frontend_version=frontend_version,  # type: ignore[arg-type]
        **dict(cochlear_overrides or {}),
    )
    report: dict[str, Any] = {
        "round": int(round_num),
        "wall_time_sec": round(time.perf_counter() - t_start, 2),
        "dsp_params": {
            "model_name": model_name,
            "shifts": int(shifts),
            "overlap": float(overlap),
            "frontend_version": frontend_version,
            "cfg_hash": cfg_for_log.cfg_hash(),
            "cochlear_config": asdict(cfg_for_log),
            "cochlear_overrides": dict(cochlear_overrides or {}),
        },
        "thresholds": {k: {"op": op, "value": th} for k, (op, th) in GATE_G05_THRESHOLDS.items()},
        "gate_passed": bool(overall_pass),
        "llm_forensic_signoff": "PENDING_LLM_REVIEW",
        "suites": suites_out,
        "baseline_v4_3_1_synthetic_dynamic": baseline_syn,
        "june_11fill_probe": june_probe_json,
    }

    if out_report is not None:
        out_report.parent.mkdir(parents=True, exist_ok=True)
        out_report.write_text(json.dumps(report, indent=2, sort_keys=False) + "\n", encoding="utf-8")

    if out_raw_slices is not None:
        write_raw_slices_markdown(
            out_raw_slices,
            round_num=round_num,
            report_json=report,
            artifacts_by_key=artifacts_by_key,
            all_diagnostics=all_diagnostics,
            june_raw_bundle=june_raw_bundle,
        )

    return report


def _build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Liquid-Mania v4.4 Gate G0.5 DAW Ground-Truth Frontend Audit")
    p.add_argument("--round", type=int, default=1, help="Calibration round number (default: 1)")
    p.add_argument("--bench-dir", type=Path, default=Path(r"E:\liquid_mania_v4\daw_bench"), help="Real DAW multitrack directory")
    p.add_argument("--june-audio", type=Path, default=Path(r"E:\liquid_mania_v4\tmp\june_audit\audio.mp3"), help="inoqx - JUNE audio path")
    p.add_argument("--no-june", action="store_true", help="Skip JUNE 11-fill probe")
    p.add_argument("--no-synthetic", action="store_true", help="Skip synthetic stress suite")
    p.add_argument("--baseline-synthetic", action="store_true", help="Also run v4.3.1 baseline on synthetic suite")
    p.add_argument("--model", type=str, default="htdemucs_ft", help="Demucs model name (default: htdemucs_ft)")
    p.add_argument("--shifts", type=int, default=1, help="Demucs shifts parameter (default: 1)")
    p.add_argument("--overlap", type=float, default=0.25, help="Demucs overlap parameter (default: 0.25)")
    p.add_argument("--frontend-version", type=str, default="v4.4", help="Cochlear frontend version (default: v4.4)")
    p.add_argument("--device", type=str, default="auto", help="Execution device (auto/cuda/cpu)")
    p.add_argument("--torch-home", type=Path, default=Path(r"E:\liquid_mania_v4\cache\torch"), help="TORCH_HOME on E:")
    p.add_argument("--sep-cache-dir", type=Path, default=Path(r"E:\liquid_mania_v4\tmp\g05_sep_cache"), help="Separated stem cache dir on E:")
    p.add_argument("--no-sep-cache", action="store_true", help="Disable separated stem cache")
    p.add_argument("--out-report", type=Path, default=None, help="Output JSON report path")
    p.add_argument("--out-raw-slices", type=Path, default=None, help="Output raw-slice Markdown path")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_cli().parse_args(argv)
    out_report = args.out_report or Path(rf"E:\liquid_mania_v4\reports\daw_frontend_audit_round{args.round}.json")
    out_slices = args.out_raw_slices or Path(rf"E:\liquid_mania_v4\reports\daw_g05_raw_slices_round{args.round}.md")
    report = run_gate_g05_audit(
        round_num=args.round,
        bench_dir=args.bench_dir,
        june_audio_path=None if args.no_june else args.june_audio,
        out_report=out_report,
        out_raw_slices=out_slices,
        sep_cache_dir=None if args.no_sep_cache else args.sep_cache_dir,
        model_name=args.model,
        shifts=args.shifts,
        overlap=args.overlap,
        frontend_version=args.frontend_version,
        device=args.device,
        torch_home=args.torch_home,
        include_synthetic=not args.no_synthetic,
        include_baseline_synthetic=args.baseline_synthetic,
    )
    print(f"[Gate G0.5 Round {args.round}] gate_passed={report['gate_passed']} wall={report['wall_time_sec']}s")
    print(f"  JSON report : {out_report}")
    print(f"  Raw slices  : {out_slices}")
    for sname, masters in report["suites"].items():
        for mname, res in masters.items():
            print(f"  {sname}/{mname}: passed={res['gate_passed']} failures={len(res['failures'])}")
            for f in res["failures"]:
                print(f"    - FAIL: {f}")
    return 0


__all__ = [
    "AuditTrack",
    "BrakeWindowGT",
    "EventDiagnostic",
    "GATE_G05_THRESHOLDS",
    "GroundTruthEvent",
    "JUNE_11_FILLS",
    "JUNE_BPM",
    "JUNE_OFFSET_MS",
    "RollPairGT",
    "SilentSectionGT",
    "TrackRunArtifacts",
    "build_synthetic_stress_suite",
    "discover_daw_bench_tracks",
    "evaluate_gate_thresholds",
    "evaluate_track_metrics",
    "extract_dry_stem_onsets",
    "measure_lufs",
    "mp3_roundtrip_stereo_44k1_and_mono_48k",
    "parse_midi_onsets",
    "render_brickwall_master",
    "render_dynamic_master",
    "resolve_channel_map",
    "run_frontend_on_mix_only",
    "run_gate_g05_audit",
    "run_june_11_fill_probe",
    "write_raw_slices_markdown",
]

if __name__ == "__main__":
    raise SystemExit(main())
