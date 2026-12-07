"""Liquid-Mania v4 Studio Inference & WebUI package.

Strict isolation: zero liquid_mania.inference, ncps, beat_this, or torchaudio imports.
"""

from __future__ import annotations

from liquid_mania.v4.inference.long_mix import (
    LongMixConfig,
    generate_long_mix,
    heal_active_gaps_in_osu,
)
from liquid_mania.v4.inference.service import (
    APIError,
    V4InferenceEngine,
    configure_runtime_dirs,
    is_demucs_available,
)
from liquid_mania.v4.inference.web_app import create_app

__all__ = [
    "APIError",
    "LongMixConfig",
    "V4InferenceEngine",
    "configure_runtime_dirs",
    "create_app",
    "generate_long_mix",
    "heal_active_gaps_in_osu",
    "is_demucs_available",
]
