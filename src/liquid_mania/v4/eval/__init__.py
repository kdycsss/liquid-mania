"""Liquid-Mania v4 Evaluation & GRPO package (Wave 2)."""

from __future__ import annotations

from liquid_mania.v4.eval.audio_salience import compute_audio_salience
from liquid_mania.v4.eval.schema import (
    AudioSalience,
    CalibrationConfig,
    EvalChart,
    GrpoRewardOutput,
    OfflineDiagnostics,
)

__all__ = [
    "AudioSalience",
    "CalibrationConfig",
    "EvalChart",
    "GrpoRewardOutput",
    "OfflineDiagnostics",
    "compute_audio_salience",
]
