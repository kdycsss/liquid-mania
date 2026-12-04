"""Liquid-Mania v4 pure-CPU timing engine package (zero PyTorch / beat_this)."""

from __future__ import annotations

from liquid_mania.v4.timing.arrowvortex import ArrowVortexTimingEngine
from liquid_mania.v4.timing.flux import (
    FLUX_BANDS_HZ,
    compute_4band_log_features_from_power,
)
from liquid_mania.v4.timing.interface import (
    BeatGrid,
    RedLine,
    TimingCandidate,
    TimingResult,
)

__all__ = [
    "ArrowVortexTimingEngine",
    "BeatGrid",
    "FLUX_BANDS_HZ",
    "RedLine",
    "TimingCandidate",
    "TimingResult",
    "compute_4band_log_features_from_power",
]
