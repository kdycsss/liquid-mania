"""Liquid-Mania v4 Evaluation & GRPO package (Wave 2)."""

from __future__ import annotations

from liquid_mania.v4.eval.audio_salience import compute_audio_salience
from liquid_mania.v4.eval.critic import CORRUPTION_FAMILIES, CraftCriticV4
from liquid_mania.v4.eval.diagnostics import compute_offline_diagnostics, is_rosu_pp_available
from liquid_mania.v4.eval.grpo_reward import (
    GrpoRewardEngine,
    compute_grpo_reward,
    compute_hard_vetoes,
    min_soft,
)
from liquid_mania.v4.eval.keysound_render import render_keysound_to_file, render_keysound_wav
from liquid_mania.v4.eval.schema import (
    AudioSalience,
    CalibrationConfig,
    EvalChart,
    GrpoRewardOutput,
    OfflineDiagnostics,
)

__all__ = [
    "AudioSalience",
    "CORRUPTION_FAMILIES",
    "CalibrationConfig",
    "CraftCriticV4",
    "EvalChart",
    "GrpoRewardEngine",
    "GrpoRewardOutput",
    "OfflineDiagnostics",
    "compute_audio_salience",
    "compute_grpo_reward",
    "compute_hard_vetoes",
    "compute_offline_diagnostics",
    "is_rosu_pp_available",
    "min_soft",
    "render_keysound_to_file",
    "render_keysound_wav",
]
