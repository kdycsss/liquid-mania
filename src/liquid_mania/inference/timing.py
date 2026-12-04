"""Automatic timing (BPM/offset/redline) estimation and beat-grid snapping for osu!mania inference."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..protocol.schema import TimingPoint
from ..protocol.timing import (
    apply_constant_scroll_compensation,
    beats_to_smart_multi_timing_points,
    beats_to_timing_points,
    compute_dt_beats,
    estimate_timing_from_logits,
    snap_timestamps_to_timing_points,
    strip_model_sv_points,
    verify_timing_with_acoustic_comb,
)


def extract_raw_beats_beat_this(
    audio_path: str | Path,
    device: str = "cpu",
    checkpoint_path: str = "final0",
) -> tuple[np.ndarray, np.ndarray]:
    """Run Beat This! once and return raw (beats_sec, downbeats_sec) arrays for flexible redline conversion."""
    try:
        from beat_this.inference import File2Beats  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "beat_this is not installed. Install with `pip install git+https://github.com/CPJKU/beat_this` "
            "or use --timing-mode native / --bpm."
        ) from exc

    predictor = File2Beats(checkpoint_path=checkpoint_path, device=device)
    beats, downbeats = predictor(str(audio_path))
    return np.asarray(beats, dtype=np.float64), np.asarray(downbeats, dtype=np.float64)


def estimate_timing_beat_this(
    audio_path: str | Path,
    device: str = "cpu",
    checkpoint_path: str = "final0",
    constant_bpm: bool = True,
) -> list[TimingPoint]:
    """Estimate high-precision timing redlines via Beat This! (`beat_this.inference.File2Beats`)."""
    beats, downbeats = extract_raw_beats_beat_this(audio_path, device=device, checkpoint_path=checkpoint_path)
    return beats_to_timing_points(
        beat_times_sec=beats,
        downbeat_times_sec=downbeats,
        bpm_change_threshold=4.0,
        constant_bpm=constant_bpm,
    )


def resolve_timing_points(
    audio_path: str | Path,
    timing_mode: str = "auto",
    bpm: float | None = None,
    offset_ms: float = 0.0,
    device: str = "cpu",
    constant_bpm: bool = True,
) -> list[TimingPoint] | None:
    """Resolve explicit or Beat-This! timing points before generation; returns None for native inference."""
    mode = timing_mode.strip().lower()
    if bpm is not None and bpm > 0:
        return [TimingPoint(time_ms=float(offset_ms), beat_length=60000.0 / float(bpm), meter=4, uninherited=True)]
    if mode == "manual":
        return [TimingPoint(time_ms=float(offset_ms), beat_length=60000.0 / 140.0, meter=4, uninherited=True)]
    if mode == "native":
        return None
    if mode == "smart_multi":
        try:
            beats, dbs = extract_raw_beats_beat_this(audio_path, device=device)
            tps, _ = beats_to_smart_multi_timing_points(beats, downbeat_times_sec=dbs)
            return tps
        except Exception:
            return None
    if mode == "beat_this":
        return estimate_timing_beat_this(audio_path, device=device, constant_bpm=constant_bpm)
    if mode == "auto":
        try:
            return estimate_timing_beat_this(audio_path, device=device, constant_bpm=constant_bpm)
        except Exception:
            return None
    raise ValueError(f"Unsupported timing_mode: {timing_mode!r}")


__all__ = [
    "apply_constant_scroll_compensation",
    "beats_to_smart_multi_timing_points",
    "beats_to_timing_points",
    "compute_dt_beats",
    "estimate_timing_beat_this",
    "estimate_timing_from_logits",
    "extract_raw_beats_beat_this",
    "resolve_timing_points",
    "snap_timestamps_to_timing_points",
    "strip_model_sv_points",
    "verify_timing_with_acoustic_comb",
]
