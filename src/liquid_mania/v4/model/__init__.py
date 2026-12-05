"""Liquid-Mania v4 Continuous-Time LNN model package (`src/liquid_mania/v4/model/`).

Strictly isolated from ``ncps``, ``beat_this``, ``torchaudio``, ``v4.eval``, and legacy
``liquid_mania.{protocol,data,training}`` modules.
"""

from __future__ import annotations

from liquid_mania.v4.model.cochlear_async import (
    ACOUSTIC_DIM_D0,
    ACOUSTIC_DIM_D1,
    CANONICAL_SAMPLE_RATE,
    M_MAX_A3,
    M_MAX_ASYNC,
    N_CHROMA_BANDS,
    N_ERB_BANDS,
    STEM_CHANNEL_ORDER,
    TAU_MAX_HEARTBEAT_MS,
    CochlearFrontendConfig,
    CochlearFrontendOutput,
    compute_loudness_norm_gain,
    erb_center_frequencies,
    extract_chroma_100hz,
    extract_cochlear_events,
    extract_erb_envelopes_2khz,
    frontend_cfg_hash,
    gammatone_bandwidth_hz,
    gammatone_peak_delay_sec,
)

__all__ = [
    "ACOUSTIC_DIM_D0",
    "ACOUSTIC_DIM_D1",
    "CANONICAL_SAMPLE_RATE",
    "M_MAX_A3",
    "M_MAX_ASYNC",
    "N_CHROMA_BANDS",
    "N_ERB_BANDS",
    "STEM_CHANNEL_ORDER",
    "TAU_MAX_HEARTBEAT_MS",
    "CochlearFrontendConfig",
    "CochlearFrontendOutput",
    "compute_loudness_norm_gain",
    "erb_center_frequencies",
    "extract_chroma_100hz",
    "extract_cochlear_events",
    "extract_erb_envelopes_2khz",
    "frontend_cfg_hash",
    "gammatone_bandwidth_hz",
    "gammatone_peak_delay_sec",
]
