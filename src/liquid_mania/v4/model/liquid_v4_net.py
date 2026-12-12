"""Public Liquid-Mania v4-RC Model Contract, Autoregressive Inference & Checkpoint I/O.

Implements ``SPEC-liquid-v4-model.md §3.5`` (~19.0M params total: ~10.7M unconditional
Stage-2 Bi-Liquid Encoder + ~8.5M Stage-4 Causal Liquid Decoder):
- Typed frozen dataclasses: ``V4ModelConfig``, ``V4GenerationRequest``, ``V4GeneratedChart``.
- ``LiquidManiaV4Net``: ``encode()``, ``score_pointer_step()``, ``forward(batch)``,
  ``generate(req, max_steps=8000)``, ``save_checkpoint()``, and
  ``from_checkpoint(..., weights_only=True)``.
- Strict waveform validation (``(S,)`` for ``D0``, ``(5, S)`` for ``D1``) slicing
  ``mix = waveform[0]`` before calling Wave-2 ``compute_audio_ssm``.

Zero ``ncps``, ``beat_this``, ``torchaudio``, ``v4.eval``, ``flex_attention``, or legacy imports.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
import math
import os
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from liquid_mania.v4.audio_ssm import AudioSSMResult, beat_recall_gate, compute_audio_ssm
from liquid_mania.v4.model.cochlear_async import (
    ACOUSTIC_DIM_D0,
    ACOUSTIC_DIM_D0_V42,
    ACOUSTIC_DIM_D0_V43,
    ACOUSTIC_DIM_D0_V44,
    ACOUSTIC_DIM_D1,
    ACOUSTIC_DIM_D1_V42,
    ACOUSTIC_DIM_D1_V43,
    ACOUSTIC_DIM_D1_V44,
    CANONICAL_SAMPLE_RATE,
    FRONTEND_VERSIONS,
    M_MAX_A3,
    M_MAX_ASYNC,
    STEM_CHANNEL_ORDER,
    CochlearFrontendConfig,
    extract_cochlear_events,
)
from liquid_mania.v4.model.liquid_decoder import (
    CHORD_BOS_ID,
    CHORD_SKIP_ID,
    DEFAULT_EMIT_DROP_PROB_V44,
    EPS_MIN_MS,
    INFERENCE_RELEASE_BUF_BEATS,
    LN_DUR_MAX_BEATS,
    LN_DUR_MIN_BEATS,
    N_LANES,
    PTR_BIAS_B_MAX,
    PTR_BIAS_T_MAX,
    SAME_LANE_REFRACTORY_MS,
    SEC_AUTO_ID,
    SEC_REST_ID,
    SSM_DROPOUT_P,
    SSM_DROPOUT_P_V44,
    SSM_MAX_NOTES_PER_CHUNK,
    STEP_EOS,
    STEP_NOTE,
    STEP_SKIP,
    VOLUME_BUCKET_VALUES,
    LiquidDecoder,
    _CHORD_CLASS_TO_LANES_NP,
    _match_linear_dtype,
    decode_hitsound_class,
    encode_section_style_triplet,
    enforce_deco_ln_inference_constraints,
    mirror_chord_class,
    sanitize_deco_ln_targets,
)
from liquid_mania.v4.model.liquid_encoder import LiquidEncoder
from liquid_mania.v4.model.prefix_cond import (
    PR_POL_POS,
    DualAxisCFGPrefixes,
    PrefixVocab,
    apply_legality_mask,
    blend_cfg_logits,
    blend_dual_axis_cfg_logits,
)
from liquid_mania.v4.structure import (
    STRUCTURE_LABEL_TO_IDX,
    StructureFeatures,
    evaluate_structure_at_events,
)
from liquid_mania.v4.timing.interface import BeatGrid

CHECKPOINT_SCHEMA_VERSION: str = "v4.0"


# ---------------------------------------------------------------------------
# Public Dataclasses (SPEC-liquid-v4-model.md §3.5)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class V4ModelConfig:
    """Persisted model configuration for Liquid-Mania v4-RC."""

    sample_rate: int = CANONICAL_SAMPLE_RATE
    trigger_variant: Literal["A1", "A2", "A3"] = "A2"
    demucs_variant: Literal["D0", "D1"] = "D0"
    d_model: int = 384
    enc_layers: int = 6
    dec_layers: int = 3
    d_ff: int = 1024
    n_heads: int = 6
    d_ptr: int = 128
    q_chunk_size: int = 128
    w_look_sec: float = 3.0
    w_stride_sec: float = 2.5
    m_max: int = M_MAX_ASYNC
    m_max_a3: int = M_MAX_A3
    theta_trig: float = 0.25
    theta_pitch: float = 0.35
    d_z: int = 64
    sustain_pos_weight: float = 4.0
    residual_dropout: float = 0.0
    frontend_version: Literal["v4.0", "v4.2", "v4.3", "v4.4"] = "v4.0"
    use_section_channel: bool | None = None
    # v4.4 optional fields (None -> auto-resolved from frontend_version for strict v4.0-v4.3 ckpt compat)
    ssm_version: Literal["v4.2", "v4.3", "v4.4"] | None = None
    use_subframe_anchor_lerp: bool | None = None
    use_aux_future_size_head: bool | None = None
    emit_drop_prob: float | None = None
    ssm_bar_drop_prob: float | None = None

    def __post_init__(self) -> None:
        if int(self.sample_rate) != CANONICAL_SAMPLE_RATE:
            raise ValueError(f"Expected sample_rate={CANONICAL_SAMPLE_RATE}, got {self.sample_rate}")
        if self.trigger_variant not in ("A1", "A2", "A3"):
            raise ValueError(f"Unsupported trigger_variant={self.trigger_variant!r}")
        if self.demucs_variant not in ("D0", "D1"):
            raise ValueError(f"Unsupported demucs_variant={self.demucs_variant!r}")
        if self.frontend_version not in FRONTEND_VERSIONS:
            raise ValueError(f"Unsupported frontend_version={self.frontend_version!r}")
        if self.ssm_version is not None and self.ssm_version not in ("v4.2", "v4.3", "v4.4"):
            raise ValueError(f"Unsupported ssm_version={self.ssm_version!r}")
        if self.d_model <= 0 or self.d_model % 2 != 0 or self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be positive, even, and divisible by n_heads ({self.n_heads})"
            )
        if self.enc_layers <= 0 or self.dec_layers <= 0:
            raise ValueError("enc_layers and dec_layers must be positive")
        if self.d_z < 0 or self.d_z > self.d_model:
            raise ValueError(f"d_z ({self.d_z}) must be in [0, d_model={self.d_model}]")
        if self.sustain_pos_weight <= 0.0:
            raise ValueError(f"sustain_pos_weight must be > 0, got {self.sustain_pos_weight}")
        if not (0.0 <= float(self.residual_dropout) < 1.0):
            raise ValueError(f"residual_dropout must be in [0, 1), got {self.residual_dropout}")
        if self.emit_drop_prob is not None and not (0.0 <= float(self.emit_drop_prob) < 1.0):
            raise ValueError(f"emit_drop_prob must be in [0, 1), got {self.emit_drop_prob}")
        if self.ssm_bar_drop_prob is not None and not (0.0 <= float(self.ssm_bar_drop_prob) < 1.0):
            raise ValueError(f"ssm_bar_drop_prob must be in [0, 1), got {self.ssm_bar_drop_prob}")

    @classmethod
    def v44_m2(cls, **overrides: Any) -> V4ModelConfig:
        """Construct the locked v4.4 M2 (~23.2M) config (d_model=384, enc_layers=8, dec_layers=3)."""
        defaults: dict[str, Any] = {
            "trigger_variant": "A3",
            "demucs_variant": "D1",
            "frontend_version": "v4.4",
            "d_model": 384,
            "enc_layers": 8,
            "dec_layers": 3,
            "d_ff": 1024,
            "n_heads": 6,
            "d_ptr": 128,
            "use_section_channel": True,
            "ssm_version": "v4.4",
            "use_subframe_anchor_lerp": True,
            "use_aux_future_size_head": True,
            "emit_drop_prob": DEFAULT_EMIT_DROP_PROB_V44,
            "ssm_bar_drop_prob": SSM_DROPOUT_P_V44,
        }
        defaults.update(overrides)
        return cls(**defaults)

    @property
    def has_section_channel(self) -> bool:
        if self.use_section_channel is not None:
            return bool(self.use_section_channel)
        return self.frontend_version in ("v4.3", "v4.4")

    @property
    def resolved_ssm_version(self) -> Literal["v4.2", "v4.3", "v4.4"]:
        if self.ssm_version is not None:
            return self.ssm_version
        return "v4.4" if self.frontend_version == "v4.4" else "v4.3"

    @property
    def has_subframe_anchor_lerp(self) -> bool:
        if self.use_subframe_anchor_lerp is not None:
            return bool(self.use_subframe_anchor_lerp)
        return self.frontend_version == "v4.4"

    @property
    def has_aux_future_size_head(self) -> bool:
        if self.use_aux_future_size_head is not None:
            return bool(self.use_aux_future_size_head)
        return self.frontend_version == "v4.4"

    @property
    def resolved_emit_drop_prob(self) -> float:
        if self.emit_drop_prob is not None:
            return float(self.emit_drop_prob)
        return DEFAULT_EMIT_DROP_PROB_V44 if self.frontend_version == "v4.4" else 0.0

    @property
    def has_chord_drop_emb(self) -> bool:
        return (self.frontend_version == "v4.4") or (self.resolved_emit_drop_prob > 0.0)

    @property
    def resolved_ssm_bar_drop_prob(self) -> float:
        if self.ssm_bar_drop_prob is not None:
            return float(self.ssm_bar_drop_prob)
        return SSM_DROPOUT_P_V44 if self.frontend_version == "v4.4" else SSM_DROPOUT_P

    @property
    def acoustic_dim(self) -> int:
        if self.frontend_version == "v4.4":
            return ACOUSTIC_DIM_D0_V44 if self.demucs_variant == "D0" else ACOUSTIC_DIM_D1_V44
        if self.frontend_version == "v4.3":
            return ACOUSTIC_DIM_D0_V43 if self.demucs_variant == "D0" else ACOUSTIC_DIM_D1_V43
        if self.frontend_version == "v4.2":
            return ACOUSTIC_DIM_D0_V42 if self.demucs_variant == "D0" else ACOUSTIC_DIM_D1_V42
        return ACOUSTIC_DIM_D0 if self.demucs_variant == "D0" else ACOUSTIC_DIM_D1

    def to_frontend_config(self) -> CochlearFrontendConfig:
        return CochlearFrontendConfig(
            sample_rate=self.sample_rate,
            trigger_variant=self.trigger_variant,
            demucs_variant=self.demucs_variant,
            frontend_version=self.frontend_version,
            theta_trig=self.theta_trig,
            theta_pitch=self.theta_pitch,
            m_max=self.m_max,
            m_max_a3=self.m_max_a3,
        )


# Public alias for callers referencing LiquidManiaV4Config
LiquidManiaV4Config = V4ModelConfig


@dataclass(frozen=True)
class EncodedSongContext:
    """Cached 1x Stage-1 DSP + Audio-SSM + Stage-2 Bi-Liquid Encoder + Stage-3 Prefix K/V bundle.

    Returned by ``LiquidManiaV4Net.encode_song()`` and reused across ``N`` fast decodes via
    ``LiquidManiaV4Net.decode_from_encoded(ctx, ...)`` (e.g. Studio Best-of-N & SR compensation).
    """

    enc_out: Tensor
    enc_seq: Tensor
    enc_k_2d: Tensor
    times_ms_np: np.ndarray
    beats_np: np.ndarray
    duration_ms: float
    beat_grid: BeatGrid
    audio_ssm: AudioSSMResult
    structure: StructureFeatures | None
    rms_10hz_db: np.ndarray
    active_skip_thresh_db: float
    base_req: V4GenerationRequest | None = None
    prefix_key: tuple[Any, ...] | None = None
    use_cfg: bool = False
    prefix_ids: Tensor | None = None
    prefix_mask: Tensor | None = None
    cached_prefix_kv: tuple[tuple[Tensor, Tensor], ...] | None = None
    h_init: Tensor | None = None
    q_init_1d: Tensor | None = None
    q_init_all: Tensor | None = None
    use_dual_tech_cfg: bool = False
    sec_table: tuple[tuple[float, float, tuple[int, int, int], bool], ...] = ()
    _cuda_graph_cache: dict[tuple[Any, ...], Any] = field(default_factory=dict, repr=False, compare=False)


@dataclass(frozen=True)
class V4GenerationRequest:
    """Typed inference request consumed by ``LiquidManiaV4Net.generate()``."""

    waveform: np.ndarray
    beat_grid: BeatGrid
    diff_token: str
    rc_ln_mode: Literal["pure_rice", "deco_ln_only"]
    style_tags: tuple[str, ...] = ()
    negative_style_tags: tuple[str, ...] = ()
    style_major: str | None = None
    style_subtype: str | None = None
    style_tech: bool = False
    negative_style_major: str | None = None
    negative_style_tech: bool = False
    structure: StructureFeatures | None = None
    section_overrides: tuple[dict[str, Any], ...] = ()
    cfg_scale: float = 1.5
    tech_cfg_scale: float = 1.6
    temperature: float = 0.85
    top_p: float = 0.92
    seed: int | None = None
    audio_ssm: AudioSSMResult | None = None
    max_fast_jack_streak: int | None = None
    fast_jack_dt_ms: float = 95.0
    max_active_skip_steps: int | None = 1
    precomputed_stage1: Mapping[str, Any] | None = None


def _compute_mix_rms_10hz_db(mix: np.ndarray, sample_rate: int) -> tuple[np.ndarray, float]:
    """Compute 10 Hz loudness envelope (dBFS) and active-music skip threshold for ``encode_song``."""
    hop_10hz = max(1, int(sample_rate) // 10)
    n_10hz = max(1, int(mix.size) // hop_10hz)
    if int(mix.size) >= hop_10hz:
        mix_blk = mix[: n_10hz * hop_10hz].reshape(n_10hz, hop_10hz)
        rms_10hz_db = (10.0 * np.log10(np.mean(mix_blk.astype(np.float64) ** 2, axis=1) + 1e-12)).astype(
            np.float32
        )
    else:
        rms_10hz_db = np.array(
            [10.0 * math.log10(float(np.mean(mix.astype(np.float64) ** 2)) + 1e-12)],
            dtype=np.float32,
        )
    song_p90_db = float(np.percentile(rms_10hz_db, 90))
    active_skip_thresh_db = float(min(-16.0, max(-26.0, song_p90_db - 14.0)))
    return rms_10hz_db, active_skip_thresh_db


@dataclass(frozen=True)
class V4GeneratedChart:
    """Typed generated 4K chart returned by ``LiquidManiaV4Net.generate()``."""

    note_start_ms: np.ndarray  # (N_notes,) float64 sorted non-decreasing by (note_start_ms, lanes)
    note_end_ms: np.ndarray  # (N_notes,) float64 (== start for Rice; >= start + 1 beat for DECO_LN)
    lanes: np.ndarray  # (N_notes,) uint8 in 0..3
    hitsound: np.ndarray  # (N_notes,) uint8 bitmask (0, 2, 4, 8 combinations)
    volume: np.ndarray  # (N_notes,) uint8 in [15, 35, 55, 75, 95]
    metadata: dict[str, Any]


@dataclass(frozen=True)
class V4RolloutTrajectory:
    """Complete on-policy discrete rollout trajectory & behavior log-probs for Phase-5 GRPO."""

    chart: V4GeneratedChart
    step_type: np.ndarray  # (N,) int64 in {STEP_NOTE, STEP_SKIP, STEP_EOS}
    target_k: np.ndarray  # (N,) int64 chosen interval k* on note steps (0 otherwise)
    anchor_k: np.ndarray  # (N,) int64 encoder anchor k fed into Phase B
    t_before_ms: np.ndarray  # (N,) float64
    b_before: np.ndarray  # (N,) float64
    t_after_ms: np.ndarray  # (N,) float64
    b_after: np.ndarray  # (N,) float64
    chord_class: np.ndarray  # (N,) int64 in 0..14
    sampled_sustain_gate: np.ndarray  # (N, 4) bool (raw Bernoulli sample before post-cap clamp)
    final_sustain_gate: np.ndarray  # (N, 4) bool (post-cap/clamp state fed to Phase B)
    final_dur_beats: np.ndarray  # (N, 4) float32
    final_end_beats: np.ndarray  # (N, 4) float64
    target_hitsound: np.ndarray  # (N,) int64 in 0..7
    target_volume: np.ndarray  # (N,) int64 in 0..4
    old_logp_ptr: np.ndarray  # (N,) float32
    old_logp_chord: np.ndarray  # (N,) float32
    old_logp_sg: np.ndarray  # (N, 4) float32
    old_logp_hs: np.ndarray  # (N,) float32
    old_logp_vol: np.ndarray  # (N,) float32
    step_section_ids: np.ndarray | None = None  # (N, 3) int64 Decoder per-section style IDs


def _compile_section_override_table(
    section_overrides: Sequence[dict[str, Any]] | None,
) -> list[tuple[float, float, tuple[int, int, int], bool]]:
    """Pre-validate and compile per-section overrides into (start_sec, end_sec, triplet, is_rest).

    Preserves explicit ``mode='auto'`` entries so overlapping later spans properly clear earlier overrides.
    """
    table: list[tuple[float, float, tuple[int, int, int], bool]] = []
    if not section_overrides:
        return table
    for sec in section_overrides:
        s0 = float(sec.get("start_sec", 0.0))
        s1 = float(sec.get("end_sec", 0.0))
        if not (math.isfinite(s0) and math.isfinite(s1) and s1 > s0):
            continue
        trip = encode_section_style_triplet(
            mode=str(sec.get("mode", "auto")),
            major=sec.get("major"),
            subtype=sec.get("subtype"),
            tech=bool(sec.get("tech", False)),
        )
        is_rest = trip[0] == SEC_REST_ID
        table.append((s0, s1, trip, is_rest))
    return table


def _lookup_section_triplet(
    t_ms: float,
    table: list[tuple[float, float, tuple[int, int, int], bool]],
) -> tuple[tuple[int, int, int], bool]:
    """Return active (triplet, is_rest) at timestamp t_ms (last matching span wins; last span closed)."""
    if not table:
        return (SEC_AUTO_ID, SEC_AUTO_ID, SEC_AUTO_ID), False
    t_sec = float(t_ms) / 1000.0
    out_trip = (SEC_AUTO_ID, SEC_AUTO_ID, SEC_AUTO_ID)
    out_rest = False
    last_idx = len(table) - 1
    for idx_s, (s0, s1, trip, is_rest) in enumerate(table):
        if s0 <= t_sec and (t_sec <= s1 if idx_s == last_idx else t_sec < s1):
            out_trip = trip
            out_rest = is_rest
    return out_trip, out_rest


def _is_rest_or_silence_window(
    t0_ms: float,
    t1_ms: float,
    table: list[tuple[float, float, tuple[int, int, int], bool]],
    structure: StructureFeatures | None,
) -> bool:
    """Return True if >=50% of [t0_ms, t1_ms] is effective REST (last-match-wins) or SongFormer silence."""
    t0_s = float(t0_ms) / 1000.0
    t1_s = max(t0_s + 1e-3, float(t1_ms) / 1000.0)
    win_dur = t1_s - t0_s
    if table and any(is_rest for _, _, _, is_rest in table):
        # Exact piecewise integration under last-match-wins semantics (prevents REST boundary overshoot!)
        pts = {t0_s, t1_s}
        for s0, s1, _, _ in table:
            if t0_s < s0 < t1_s:
                pts.add(s0)
            if t0_s < s1 < t1_s:
                pts.add(s1)
        s_pts = sorted(pts)
        rest_dur = 0.0
        for a, b in zip(s_pts[:-1], s_pts[1:]):
            if b <= a:
                continue
            _, mid_is_rest = _lookup_section_triplet(0.5 * (a + b) * 1000.0, table)
            if mid_is_rest:
                rest_dur += b - a
        if rest_dur / win_dur >= 0.50:
            return True
    if structure is not None and structure.section_probs.shape[0] > 0:
        n_frames = int(structure.section_probs.shape[0])
        fps = float(structure.frame_rate_hz)
        if t0_s < float(structure.duration_sec):
            raw_f0 = int(math.floor(t0_s * fps))
            raw_f1 = int(math.ceil(t1_s * fps))
            if raw_f0 < n_frames and raw_f1 > 0:
                f0 = max(0, raw_f0)
                f1 = min(n_frames, max(f0 + 1, raw_f1))
                sil_idx = STRUCTURE_LABEL_TO_IDX["silence"]
                if float(np.mean(structure.section_probs[f0:f1, sil_idx])) >= 0.50:
                    return True
    return False


def _sample_categorical_with_logp_np(
    logits: np.ndarray,
    temperature: float,
    rng: np.random.Generator,
) -> tuple[int, float]:
    """Sample from full categorical distribution at ``temperature`` and return exact ``(idx, log_prob)``."""
    arr = np.asarray(logits, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Cannot sample from empty logits")
    temp = float(temperature)
    if temp <= 0.0:
        idx = int(np.argmax(arr))
        return idx, 0.0
    scaled = arr / temp
    max_v = float(np.max(scaled))
    if not math.isfinite(max_v):
        idx = int(np.argmax(arr))
        return idx, 0.0
    shifted = scaled - max_v
    lse = max_v + math.log(float(np.sum(np.exp(shifted))))
    log_probs = scaled - lse
    probs = np.exp(log_probs)
    total = float(np.sum(probs))
    if not math.isfinite(total) or total <= 0.0:
        idx = int(np.argmax(arr))
        return idx, float(log_probs[idx]) if math.isfinite(float(log_probs[idx])) else 0.0
    probs /= total
    u = float(rng.random())
    pick = min(int(np.searchsorted(np.cumsum(probs), u, side="right")), probs.size - 1)
    return pick, float(log_probs[pick])


# ---------------------------------------------------------------------------
# Internal Sampling & Checkpoint Helpers
# ---------------------------------------------------------------------------


def _sample_categorical_np(
    logits: np.ndarray,
    temperature: float,
    top_p: float,
    rng: np.random.Generator,
) -> int:
    arr = np.asarray(logits, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Cannot sample from empty logits")
    if float(temperature) <= 0.0:
        return int(np.argmax(arr))
    scaled = arr / float(temperature)
    max_v = float(np.max(scaled))
    if not math.isfinite(max_v):
        return int(np.argmax(arr))
    probs = np.exp(scaled - max_v)
    total = float(np.sum(probs))
    if not math.isfinite(total) or total <= 0.0:
        return int(np.argmax(arr))
    probs /= total

    if float(top_p) < 1.0:
        order = np.argsort(-probs, kind="mergesort")
        sorted_p = probs[order]
        cum = np.cumsum(sorted_p)
        cutoff = int(np.searchsorted(cum, float(top_p), side="left")) + 1
        cutoff = max(1, min(sorted_p.size, cutoff))
        keep_idx = order[:cutoff]
        keep_p = sorted_p[:cutoff]
        keep_p = keep_p / float(np.sum(keep_p))
        u = float(rng.random())
        pick = int(np.searchsorted(np.cumsum(keep_p), u, side="right"))
        pick = min(pick, keep_p.size - 1)
        return int(keep_idx[pick])

    u = float(rng.random())
    pick = int(np.searchsorted(np.cumsum(probs), u, side="right"))
    return min(pick, probs.size - 1)


def _interp_1d_table_np(table: np.ndarray, x: np.ndarray, x_max: float) -> np.ndarray:
    """Exact NumPy mirror of ``_interp_1d_table`` for zero-launch local pointer scoring."""
    n_segs = table.shape[0] - 1
    pos = (np.clip(x, 0.0, float(x_max)) / float(x_max)) * float(n_segs)
    i0 = np.clip(np.floor(pos).astype(np.int64), 0, n_segs - 1)
    frac = (pos - i0).astype(np.float32)
    return table[i0] + frac * (table[i0 + 1] - table[i0])


def _compute_blocked_and_legal_np(
    lane_hold_end_b: np.ndarray,
    b_cur: float,
    release_buf_b: float,
    *,
    lane_last_hit_ms: np.ndarray | None = None,
    t_cur_ms: float | None = None,
    min_same_lane_ms: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    ln_hard = b_cur < lane_hold_end_b
    ln_blocked = (b_cur < (lane_hold_end_b + float(release_buf_b))) if release_buf_b > 0.0 else ln_hard

    if float(min_same_lane_ms) > 0.0 and lane_last_hit_ms is not None and t_cur_ms is not None:
        tap_blocked = (float(t_cur_ms) - lane_last_hit_ms) < float(min_same_lane_ms)
        blocked = ln_blocked | tap_blocked
        if bool(np.all(blocked)) and release_buf_b > 0.0:
            blocked = ln_hard | tap_blocked
        if bool(np.all(blocked)):
            if bool(np.all(ln_hard)):
                ln_safe = np.ones(N_LANES, dtype=bool)
                ln_safe[int(np.argmin(lane_hold_end_b))] = False
            else:
                ln_safe = ln_hard
            tap_rank = np.where(ln_safe, math.inf, lane_last_hit_ms)
            blocked = np.ones(N_LANES, dtype=bool)
            blocked[int(np.argmin(tap_rank))] = False
    else:
        blocked = ln_blocked
        if bool(np.all(blocked)) and release_buf_b > 0.0:
            blocked = ln_hard
        if bool(np.all(blocked)):
            blocked = np.ones(N_LANES, dtype=bool)
            blocked[int(np.argmin(lane_hold_end_b))] = False

    # _CHORD_CLASS_TO_LANES_NP: (15, 4)
    legal_15 = ~np.any(_CHORD_CLASS_TO_LANES_NP & blocked[None, :], axis=1)
    return blocked, legal_15


def _apply_anti_vibro_mask_np(
    legal_15: np.ndarray,
    t_cur_ms: float,
    lane_last_hit_ms: np.ndarray,
    lane_fast_streak: np.ndarray,
    *,
    max_fast_jack_streak: int | None,
    fast_jack_dt_ms: float = 95.0,
    ultra_fast_dt_ms: float = 75.0,
) -> np.ndarray:
    """Speed-aware decoding mask capping consecutive fast single-lane hits (anti-vibro guard).

    - Ultra-fast single-lane repeats (``dt <= ultra_fast_dt_ms``, e.g. >= 200 BPM 1/4) cap at ``min(cap, 2)``.
    - Fast single-lane repeats (``ultra_fast_dt_ms < dt <= fast_jack_dt_ms``) cap at ``cap``.
    - Slower intervals (``dt > fast_jack_dt_ms``, e.g. <= 158 BPM 1/4) are untouched.
    - Safe fallback: if every LN-legal chord touches >= 1 capped lane (e.g. after consecutive 4K quads
      at 240 BPM), keep the LN-legal chords touching the fewest capped lanes so legality is never empty.
    """
    if max_fast_jack_streak is None:
        return legal_15
    cap = max(1, int(max_fast_jack_streak))
    ultra_cap = min(cap, 2)
    dt_ms = float(t_cur_ms) - lane_last_hit_ms
    is_fast = (dt_ms > 0.0) & (dt_ms <= float(fast_jack_dt_ms))
    is_ultra = (dt_ms > 0.0) & (dt_ms <= float(ultra_fast_dt_ms))
    capped_lanes = (is_fast & (lane_fast_streak >= cap)) | (is_ultra & (lane_fast_streak >= ultra_cap))
    if not bool(np.any(capped_lanes)):
        return legal_15
    touches_capped = np.sum(_CHORD_CLASS_TO_LANES_NP & capped_lanes[None, :], axis=1)
    refined = legal_15 & (touches_capped == 0)
    if bool(np.any(refined)):
        return refined
    legal_indices = np.flatnonzero(legal_15)
    if legal_indices.size == 0:
        return legal_15
    min_hits = int(np.min(touches_capped[legal_indices]))
    return legal_15 & (touches_capped == min_hits)


def _update_fast_jack_state_np(
    active_lanes: np.ndarray,
    t_cur_ms: float,
    lane_last_hit_ms: np.ndarray,
    lane_fast_streak: np.ndarray,
    fast_jack_dt_ms: float,
) -> None:
    """Update per-lane fast-jack timestamp & consecutive streak counters in-place."""
    t_val = float(t_cur_ms)
    dt_lim = float(fast_jack_dt_ms)
    for lane in range(N_LANES):
        if not bool(active_lanes[lane]):
            continue
        dt_l = t_val - float(lane_last_hit_ms[lane])
        if 0.0 < dt_l <= dt_lim:
            lane_fast_streak[lane] = int(lane_fast_streak[lane]) + 1
        else:
            lane_fast_streak[lane] = 1
        lane_last_hit_ms[lane] = t_val


class _CudaDecodeStepGraphs:
    """Static-shape CUDA Graphs eliminating Windows WDDM kernel-launch overhead per decode step.

    Captures:
    1. ``g_blocks``: ``in_proj`` + all ``dec_layers`` of ``LiquidDecoderBlock.step()`` (with
       branchless Layer-3 ``r_nov = bb * softplus(v_nov * w_nov + b_nov)``) + in-place state update.
    2. ``g_heads``: ``sustain_head`` + ``hitsound_head`` + CFG blending + ``dur_beats`` clamp -> 21 floats.
    3. ``g_fold``: ``build_emit_embedding`` + ``fold_readout`` + ``ptr_q(h_prev[0:1])``.
    """

    def __init__(
        self,
        dec: LiquidDecoder,
        bsz_dec: int,
        cached_prefix_kv: list[tuple[Tensor, Tensor]],
        prefix_mask: Tensor,
        cfg_scale: float,
        use_cfg: bool,
        device: torch.device,
        act_dtype: torch.dtype,
        *,
        use_dual_tech_cfg: bool = False,
        tech_cfg_scale: float = 0.0,
    ) -> None:
        self.device = device
        self.bsz_dec = bsz_dec
        self.use_cfg = use_cfg
        self.use_dual_tech_cfg = bool(use_dual_tech_cfg)
        self.tech_cfg_scale = float(tech_cfg_scale)
        self.n_layers = dec.n_layers
        self._has_section_channel = dec.section_style_emb is not None
        self._sec_emb_nonzero = False
        # Retain strong references to all external tensors captured by CUDA Graphs so cached
        # graphs (e.g. diff_token overrides in decode_from_encoded) never replay freed GPU memory.
        self._cached_prefix_kv: tuple[tuple[Tensor, Tensor], ...] = tuple(
            (k, v) for k, v in cached_prefix_kv
        )
        self._prefix_mask: Tensor = prefix_mask

        sustain_first = dec.sustain_head[0]
        hitsound_first = dec.hitsound_head[0]
        assert isinstance(sustain_first, nn.Linear)
        assert isinstance(hitsound_first, nn.Linear)

        # Reusable pinned CPU staging buffers for async H2D scalar copies
        self.host_scalars = torch.zeros(8, dtype=torch.float32, pin_memory=True)
        self.host_sustain_dur = torch.zeros((2, N_LANES), dtype=torch.float32, pin_memory=True)
        self.host_chord_cls = torch.zeros(1, dtype=torch.long, pin_memory=True)

        # Static GPU buffers for Graph 1 (3-layer liquid decoder step)
        self.g_e_anc = torch.zeros((1, dec.d_model), dtype=act_dtype, device=device)
        self.g_emit_prev = torch.zeros((bsz_dec, 144), dtype=act_dtype, device=device)
        self.g_sec_emb = torch.zeros((bsz_dec, dec.d_model), dtype=act_dtype, device=device)
        self.g_scalars = torch.zeros(8, dtype=torch.float32, device=device)
        self.g_states: list[Tensor] = [
            torch.zeros((bsz_dec, dec.d_model), dtype=torch.float32, device=device)
            for _ in range(dec.n_layers)
        ]
        self.g_h_pre = torch.zeros((bsz_dec, dec.d_model), dtype=act_dtype, device=device)
        self.g_chord_raw_no_ssm = torch.zeros((bsz_dec, 15), dtype=act_dtype, device=device)

        # Static GPU buffers for Graph 2 (sustain + hitsound/volume heads -> 21 fp32 floats)
        self.g_x_post_ssm = torch.zeros((bsz_dec, dec.d_model), dtype=act_dtype, device=device)
        self.g_chord_cls = torch.zeros(1, dtype=torch.long, device=device)
        self.g_head_out = torch.zeros(21, dtype=torch.float32, device=device)

        # Static GPU buffers for Graph 3 (emit_emb + readout fold + next pointer query)
        self.g_sustain_dur = torch.zeros((2, N_LANES), dtype=torch.float32, device=device)
        self.g_emit_cur = torch.zeros((bsz_dec, 144), dtype=act_dtype, device=device)
        self.g_emit_single = torch.zeros(144, dtype=act_dtype, device=device)
        self.g_h_next = torch.zeros((bsz_dec, dec.d_model), dtype=act_dtype, device=device)
        self.g_q_next = (
            torch.zeros((bsz_dec, dec.d_ptr), dtype=act_dtype, device=device)
            if self.use_dual_tech_cfg
            else torch.zeros(dec.d_ptr, dtype=act_dtype, device=device)
        )

        def _run_blocks() -> None:
            dt_s = self.g_scalars[0]
            dt_b = self.g_scalars[1]
            rem = self.g_scalars[2:6].to(dtype=act_dtype).unsqueeze(0).expand(bsz_dec, -1)
            bb = self.g_scalars[6]
            v_nov = self.g_scalars[7]
            e_exp = self.g_e_anc.expand(bsz_dec, -1)
            dec_in = torch.cat([e_exp, self.g_emit_prev, rem], dim=-1)
            x = dec.in_proj(_match_linear_dtype(dec_in, dec.in_proj))
            if dec.section_style_emb is not None:
                x = x + self.g_sec_emb.to(dtype=x.dtype)
            for l_idx, blk in enumerate(dec.layers):
                if l_idx == dec.n_layers - 1 and blk.d_z > 0:
                    assert blk.w_nov is not None and blk.b_nov is not None
                    r_nov_1d = bb * F.softplus(
                        v_nov * blk.w_nov.to(dtype=torch.float32) + blk.b_nov.to(dtype=torch.float32)
                    )
                    extra_t: Tensor | None = r_nov_1d.unsqueeze(0).expand(bsz_dec, -1)
                else:
                    extra_t = None
                x, nxt = blk.step(
                    x,
                    dt_s,
                    dt_b,
                    self.g_states[l_idx],
                    self._cached_prefix_kv[l_idx],
                    self._prefix_mask,
                    is_first_step=False,
                    extra_rate_t=extra_t,
                )
                self.g_states[l_idx].copy_(nxt)
            self.g_h_pre.copy_(x)
            self.g_chord_raw_no_ssm.copy_(dec.chord_head(dec.head_norm(x)))

        def _run_heads() -> None:
            c_tok = self.g_chord_cls.expand(bsz_dec)
            c_emb = dec.chord_emb(c_tok)
            e_exp = self.g_e_anc.expand(bsz_dec, -1)
            cond = torch.cat([self.g_x_post_ssm, e_exp, c_emb.to(dtype=act_dtype)], dim=-1)
            s_out = dec.sustain_head(_match_linear_dtype(cond, sustain_first))
            hs_out = dec.hitsound_head(_match_linear_dtype(cond, hitsound_first))
            if self.use_dual_tech_cfg:
                gate_cfg = blend_dual_axis_cfg_logits(
                    s_out[0, :N_LANES],
                    s_out[1, :N_LANES],
                    s_out[2, :N_LANES],
                    cfg_scale,
                    self.tech_cfg_scale,
                ).float()
                hs_cfg = blend_dual_axis_cfg_logits(
                    hs_out[0, :8],
                    hs_out[1, :8],
                    hs_out[2, :8],
                    cfg_scale,
                    self.tech_cfg_scale,
                ).float()
                vol_cfg = blend_dual_axis_cfg_logits(
                    hs_out[0, 8:],
                    hs_out[1, 8:],
                    hs_out[2, 8:],
                    cfg_scale,
                    self.tech_cfg_scale,
                ).float()
            else:
                gate_cfg = blend_cfg_logits(
                    s_out[0, :N_LANES], s_out[1, :N_LANES] if use_cfg else None, cfg_scale
                ).float()
                hs_cfg = blend_cfg_logits(
                    hs_out[0, :8], hs_out[1, :8] if use_cfg else None, cfg_scale
                ).float()
                vol_cfg = blend_cfg_logits(
                    hs_out[0, 8:], hs_out[1, 8:] if use_cfg else None, cfg_scale
                ).float()
            dur_pos = torch.clamp(
                LN_DUR_MIN_BEATS + F.softplus(s_out[0, N_LANES:].float()),
                min=LN_DUR_MIN_BEATS,
                max=LN_DUR_MAX_BEATS,
            )
            self.g_head_out.copy_(torch.cat([gate_cfg, dur_pos, hs_cfg, vol_cfg], dim=0))

        def _run_fold() -> None:
            em1 = dec.build_emit_embedding(
                self.g_chord_cls,
                self.g_sustain_dur[0:1],
                self.g_sustain_dur[1:2],
            ).to(dtype=act_dtype)
            self.g_emit_single.copy_(em1[0])
            em_b = em1.expand(bsz_dec, -1)
            self.g_emit_cur.copy_(em_b)
            h_nxt = dec.fold_readout(self.g_x_post_ssm, em_b)
            self.g_h_next.copy_(h_nxt)
            if self.use_dual_tech_cfg:
                self.g_q_next.copy_(dec.project_pointer_query(h_nxt))
            else:
                self.g_q_next.copy_(dec.project_pointer_query(h_nxt[0:1])[0])

        # Warmup & capture on a dedicated side stream
        cap_stream = torch.cuda.Stream(device=device)
        cap_stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(cap_stream):
            for _ in range(2):
                _run_blocks()
                _run_heads()
                _run_fold()
        torch.cuda.current_stream(device).wait_stream(cap_stream)

        self.graph_blocks = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph_blocks, stream=cap_stream):
            _run_blocks()

        self.graph_heads = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph_heads, stream=cap_stream):
            _run_heads()

        self.graph_fold = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph_fold, stream=cap_stream):
            _run_fold()

        torch.cuda.current_stream(device).wait_stream(cap_stream)

    def sync_states_from(self, states: list[Tensor | None]) -> None:
        for l_idx, st in enumerate(states):
            assert st is not None
            self.g_states[l_idx].copy_(st)

    def reset_episode(self) -> None:
        """Clear transient episode flags/buffers so captured CUDA Graphs are bit-exact on reuse."""
        if self._has_section_channel and self._sec_emb_nonzero:
            self.g_sec_emb.zero_()
            self._sec_emb_nonzero = False

    def run_blocks(
        self,
        e_anc_1: Tensor,
        emit_prev: Tensor,
        dt_sec: float,
        dt_beat: float,
        rem_np: np.ndarray,
        bb_val: float,
        v_nov_val: float,
        sec_emb: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        self.g_e_anc.copy_(e_anc_1)
        self.g_emit_prev.copy_(emit_prev)
        if self._has_section_channel:
            if sec_emb is not None:
                self.g_sec_emb.copy_(sec_emb)
                self._sec_emb_nonzero = True
            elif self._sec_emb_nonzero:
                self.g_sec_emb.zero_()
                self._sec_emb_nonzero = False
        self.host_scalars[0] = dt_sec
        self.host_scalars[1] = dt_beat
        self.host_scalars[2] = float(rem_np[0])
        self.host_scalars[3] = float(rem_np[1])
        self.host_scalars[4] = float(rem_np[2])
        self.host_scalars[5] = float(rem_np[3])
        self.host_scalars[6] = bb_val
        self.host_scalars[7] = v_nov_val
        self.g_scalars.copy_(self.host_scalars, non_blocking=True)
        self.graph_blocks.replay()
        return self.g_h_pre, self.g_chord_raw_no_ssm

    def run_heads(self, x_post_ssm: Tensor, chord_cls: int) -> Tensor:
        self.g_x_post_ssm.copy_(x_post_ssm)
        self.host_chord_cls[0] = chord_cls
        self.g_chord_cls.copy_(self.host_chord_cls, non_blocking=True)
        self.graph_heads.replay()
        return self.g_head_out

    def run_fold(
        self,
        x_post_ssm: Tensor,
        chord_cls: int,
        sustain_np: np.ndarray,
        dur_np: np.ndarray,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        self.g_x_post_ssm.copy_(x_post_ssm)
        self.host_chord_cls[0] = chord_cls
        self.g_chord_cls.copy_(self.host_chord_cls, non_blocking=True)
        for lane in range(N_LANES):
            self.host_sustain_dur[0, lane] = 1.0 if bool(sustain_np[lane]) else 0.0
            self.host_sustain_dur[1, lane] = float(dur_np[lane])
        self.g_sustain_dur.copy_(self.host_sustain_dur, non_blocking=True)
        self.graph_fold.replay()
        return self.g_h_next, self.g_emit_cur, self.g_emit_single, self.g_q_next


def _compute_step_anchor(
    enc_seq: Tensor,
    times_ms_np: np.ndarray,
    k_anchor: int,
    t_cur_ms: float,
    *,
    use_lerp: bool,
) -> Tensor:
    """Return ``(1, d_model)`` encoder anchor (exact bit parity with ``interpolate_encoder_anchor``)."""
    n_enc = int(times_ms_np.size)
    k0 = max(0, min(n_enc - 1, int(k_anchor)))
    e0 = enc_seq[k0 : k0 + 1]
    if not use_lerp:
        return e0
    k1 = min(k0 + 1, n_enc - 1)
    if k1 == k0:
        return e0
    t0 = float(times_ms_np[k0])
    t1 = float(times_ms_np[k1])
    alpha = max(0.0, min(1.0, (float(t_cur_ms) - t0) / max(t1 - t0, 1e-3)))
    e1 = enc_seq[k1 : k1 + 1]
    a_t = torch.tensor(alpha, device=e0.device, dtype=e0.dtype)
    return e0 + a_t * (e1 - e0)


def _lookup_step_g_beat(
    matched_prior_beat_sim_np: np.ndarray | None,
    cur_bar: int,
    beat_in_bar: float,
    sim_bar: float,
) -> float:
    """Lookup per-beat recall gate g_beat in [0, 1] for v4.4 incremental decoding/rollout."""
    if matched_prior_beat_sim_np is None or matched_prior_beat_sim_np.ndim != 2:
        return float(sim_bar)
    if cur_bar < 0 or cur_bar >= matched_prior_beat_sim_np.shape[0]:
        return 0.0
    beat_idx = int(math.floor(float(beat_in_bar)))
    if beat_idx < 0 or beat_idx >= matched_prior_beat_sim_np.shape[1]:
        return 0.0
    raw_bs = float(matched_prior_beat_sim_np[cur_bar, beat_idx])
    return float(beat_recall_gate(np.asarray(raw_bs, dtype=np.float32)))


def _strip_orig_mod_prefix(state_dict: dict[str, Tensor]) -> dict[str, Tensor]:
    return {
        k.replace("._orig_mod.", ".").removeprefix("_orig_mod."): v
        for k, v in state_dict.items()
    }


def _extract_ema_weights(ema_state: dict[str, Any] | None) -> dict[str, Tensor] | None:
    if ema_state is None:
        return None
    raw = ema_state["shadow"] if ("shadow" in ema_state and isinstance(ema_state["shadow"], dict)) else ema_state
    cleaned = _strip_orig_mod_prefix(raw)
    return {k: v.detach().cpu() for k, v in cleaned.items()}


def expand_v40_state_dict_to_v42(
    src_state: Mapping[str, Tensor],
    target_cfg: V4ModelConfig,
) -> dict[str, Tensor]:
    """Expand ``encoder.in_proj.weight`` from v4.0 (224/352) to v4.2 (228/362) via zero-init.

    Preserves exact acoustic slots ``[:old_ac]`` and tail 8-dim ``beat_phase_sin_cos`` slots
    ``[-8:]``, zero-initializing the newly appended macro-energy / stem-dominance columns.
    """
    out = {k: v.detach().clone() for k, v in _strip_orig_mod_prefix(dict(src_state)).items()}
    w_key = "encoder.in_proj.weight"
    if w_key not in out:
        return out
    w_old = out[w_key]
    old_du = int(w_old.shape[1])
    new_du = int(target_cfg.acoustic_dim) + 8
    if old_du == new_du:
        return out
    if new_du < old_du or old_du < 8:
        raise ValueError(f"Cannot expand encoder.in_proj.weight from D_u={old_du} to {new_du}")
    old_ac = old_du - 8
    new_ac = int(target_cfg.acoustic_dim)
    w_new = w_old.new_zeros((w_old.shape[0], new_du))
    w_new[:, :old_ac] = w_old[:, :old_ac]
    w_new[:, new_ac:] = w_old[:, old_ac:]
    out[w_key] = w_new
    return out


# ---------------------------------------------------------------------------
# Full LiquidManiaV4Net Module
# ---------------------------------------------------------------------------


class LiquidManiaV4Net(nn.Module):
    """End-to-end Continuous-Time LNN for 4K Rice-dominant beatmap generation (~19.0M params).

    ``forward(batch)`` Input Contract (consumed by Phase-4 ``dataset.py``, ``losses.py``, ``trainer_sft.py``):
        - ``acoustic_u``: ``(B, L, 216|220|232 | 344|354|366)`` ``float32/bf16`` Stage-1 (+v4.3 structure) features
        - ``times_ms``: ``(B, L)`` ``float64`` event timestamps (padded tails replicated)
        - ``beats``: ``(B, L)`` ``float32/float64`` event beats from final jittered ``BeatGrid``
        - ``enc_lengths``: ``(B,)`` ``int64`` valid encoder lengths ``L_b``
        - ``prefix_ids``: ``(B, P)`` ``int64`` ``PrefixVocab`` token IDs (``0 = <PAD>``)
        - ``prefix_mask``: ``(B, P)`` ``bool`` non-pad prefix mask
        - ``step_type``: ``(B, N)`` ``int64`` (``0=PAD, 1=NOTE, 2=SKIP_BREAK, 3=EOS``)
        - ``dec_lengths`` (optional): ``(B,)`` ``int64`` valid decoder lengths ``N_b``
        - ``target_k``: ``(B, N)`` ``int64`` target interval ``k_i* in [0, L_b - 2]`` on NOTE steps
        - ``k_anchor`` (optional): ``(B, N)`` ``int64`` encoder anchor index for Phase B
        - ``t_before_ms``, ``t_after_ms``: ``(B, N)`` ``float64`` step timestamps (step 0 before = ``-1.0``)
        - ``b_before``, ``b_after``: ``(B, N)`` ``float32/float64`` step beats
        - ``chord_class``: ``(B, N)`` ``int64`` LSB-first chord class ``0..14``
        - ``sustain_gate``: ``(B, N, 4)`` ``bool`` sanitized DECO_LN gate targets
        - ``dur_beats``: ``(B, N, 4)`` ``float32`` sanitized DECO_LN durations (``0.0`` on Rice)
        - ``step_bars``: ``(B, N)`` ``int64`` unshifted ``raw_grid`` bar indices
        - ``step_beat_in_bar``: ``(B, N)`` ``float32`` unshifted ``raw_grid`` ``beat_in_bar``
        - ``step_meter`` (optional): ``(B, N)`` ``float32`` unshifted ``raw_grid`` meter (default ``4.0``)
        - ``ssm_matched_prior_bar``: ``(B, M_bars)`` ``int32/int64`` (``-1`` sentinel)
        - ``ssm_matched_prior_sim``: ``(B, M_bars)`` ``float32`` in ``[0, 1]``
        - ``ssm_novelty``: ``(B, M_bars)`` ``float32`` >= 0
        - ``ssm_n_bars``: ``(B,)`` ``int64`` valid SSM bar count per item
        - ``ssm_disabled`` (optional): ``(B,)`` ``bool`` (``True`` on ``0.5x/2x`` octave relabel)
        - ``ptr_chunk_k_min``, ``ptr_chunk_s_max`` (optional): CPU precomputed pointer chunk spans
        - ``ln_end_beats`` (optional): ``(B, N, 4)`` ``float64`` exact GT LN end beats

    ``forward(batch)`` Output Dict Keys:
        - ``pointer_nll``: ``(B, N)`` ``float32`` chunk-local NLL (``0.0`` on PAD)
        - ``alpha_pred``: ``(B, N)`` ``float32`` in ``(0, 1)``
        - ``t_hat_ms``, ``t_lo_ms``: ``(B, N)`` ``float64`` bijective sub-interval prediction
        - ``logits_chord``: ``(B, N, 15)`` legality-masked (``release_buf_b=0.0``)
        - ``logits_sustain_gate``: ``(B, N, 4)`` raw BCE logits
        - ``dur_beats_pred``: ``(B, N, 4)`` ``float32`` in ``[1.0, 16.0]``
        - ``logits_hitsound``: ``(B, N, 8)`` raw CE logits
        - ``logits_volume``: ``(B, N, 5)`` raw CE logits
        - ``is_valid_step``, ``is_note_step``: ``(B, N)`` ``bool``
        - ``remaining_ln_hold_b``: ``(B, N, 4)`` ``float32``
        - ``lane_hold_end_b_prev``: ``(B, N, 4)`` ``float64``
        - ``legal_chord_mask``: ``(B, N, 15)`` ``bool``
    """

    def __init__(
        self,
        config: V4ModelConfig | None = None,
        *,
        grad_checkpoint_encoder: bool = False,
    ) -> None:
        super().__init__()
        self.config: V4ModelConfig = V4ModelConfig() if config is None else config
        vocab_ver = (
            "v4.3"
            if self.config.frontend_version in ("v4.3", "v4.4")
            else self.config.frontend_version
        )
        self.prefix_vocab: PrefixVocab = PrefixVocab.for_version(vocab_ver)

        self.encoder = LiquidEncoder(
            acoustic_dim=self.config.acoustic_dim,
            d_model=self.config.d_model,
            n_layers=self.config.enc_layers,
            d_ff=self.config.d_ff,
            grad_checkpoint=grad_checkpoint_encoder,
            residual_dropout=self.config.residual_dropout,
        )
        self.decoder = LiquidDecoder(
            prefix_vocab_size=self.prefix_vocab.vocab_size,
            d_model=self.config.d_model,
            n_layers=self.config.dec_layers,
            d_ff=self.config.d_ff,
            n_heads=self.config.n_heads,
            d_ptr=self.config.d_ptr,
            q_chunk_size=self.config.q_chunk_size,
            w_look_sec=self.config.w_look_sec,
            d_z=self.config.d_z,
            ssm_dropout_p=self.config.resolved_ssm_bar_drop_prob,
            ssm_version=self.config.resolved_ssm_version,
            use_subframe_anchor_lerp=self.config.has_subframe_anchor_lerp,
            use_aux_future_size_head=self.config.has_aux_future_size_head,
            emit_drop_prob=self.config.resolved_emit_drop_prob,
            has_chord_drop_emb=self.config.has_chord_drop_emb,
            residual_dropout=self.config.residual_dropout,
            use_section_channel=self.config.has_section_channel,
        )
        self._compiled_encoder_fn: Any = None

    def compile_training_core(
        self,
        *,
        backend: str = "inductor",
        dynamic: bool = True,
        **kwargs: Any,
    ) -> LiquidManiaV4Net:
        """Compile only the pure-tensor training cores (encoder, decoder pre-pointer, pointer chunk kernel).

        Keeps the dynamic-chunk outer Python orchestrator outside Dynamo (eliminating per-chunk
        ``s_max`` unrolling & recompile thrashing) and leaves ``state_dict()`` keys & ``generate()``
        completely untouched.
        """
        if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
            cur_limit = int(getattr(torch._dynamo.config, "cache_size_limit", 8))
            if cur_limit < 32:
                torch._dynamo.config.cache_size_limit = 32
        if self.encoder.grad_checkpoint:
            # Compile each LiquidEncoderBlock individually so torch.utils.checkpoint stays
            # outside Dynamo (avoids Dynamo SubgraphTracer parameter-lifting crash under AC!).
            self._compiled_encoder_fn = None
            self.encoder._compiled_blocks = [
                torch.compile(blk, backend=backend, dynamic=dynamic, **kwargs)
                for blk in self.encoder.layers
            ]
        else:
            self.encoder._compiled_blocks = None
            self._compiled_encoder_fn = torch.compile(
                self.encoder.forward, backend=backend, dynamic=dynamic, **kwargs
            )
        self.decoder._compiled_pre_pointer_fn = torch.compile(
            self.decoder._forward_pre_pointer, backend=backend, dynamic=dynamic, **kwargs
        )
        self.decoder._compiled_score_pointer_chunk_fn = torch.compile(
            self.decoder._score_pointer_chunk, backend=backend, dynamic=dynamic, **kwargs
        )
        return self

    def encode(
        self,
        acoustic_u: Tensor,
        times_ms: Tensor,
        beats: Tensor,
        lengths: Tensor | None = None,
    ) -> Tensor:
        """Strictly unconditional Stage-2 Bi-Liquid Encoder forward pass."""
        if self.training and self._compiled_encoder_fn is not None:
            return self._compiled_encoder_fn(acoustic_u, times_ms, beats, lengths)
        return self.encoder(acoustic_u, times_ms, beats, lengths)

    def score_pointer_step(
        self,
        q_step: Tensor,
        enc_k: Tensor,
        times_ms: Tensor,
        beats: Tensor,
        t_cur: Tensor,
        b_cur: Tensor,
        lengths: Tensor | None = None,
    ) -> Tensor:
        """Score raw ``(B, L + 1)`` pointer logits for a single step (``q_step: (B, d_ptr)``)."""
        return self.decoder.score_pointer_step(
            q_step, enc_k, times_ms, beats, t_cur, b_cur, lengths=lengths
        )

    def forward(
        self,
        batch: dict[str, Tensor],
        *,
        matched_prior_beat_sim: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Run Stage-2 Encoder + Stage-4 Two-Phase Causal Decoder in parallel SFT mode."""
        enc_frozen = not any(p.requires_grad for p in self.encoder.parameters())
        if enc_frozen:
            with torch.no_grad():
                enc_out = self.encode(
                    batch["acoustic_u"],
                    batch["times_ms"],
                    batch["beats"],
                    batch.get("enc_lengths"),
                )
        else:
            enc_out = self.encode(
                batch["acoustic_u"],
                batch["times_ms"],
                batch["beats"],
                batch.get("enc_lengths"),
            )
        dec_batch = batch
        if matched_prior_beat_sim is not None:
            dec_batch = dict(batch)
            dec_batch["ssm_matched_prior_beat_sim"] = matched_prior_beat_sim
        return self.decoder(enc_out, dec_batch)

    def _validate_and_extract_mix(self, waveform: np.ndarray) -> np.ndarray:
        raw = np.asarray(waveform, dtype=np.float32)
        if self.config.demucs_variant == "D0":
            if raw.ndim != 1 or raw.size == 0:
                raise ValueError(
                    f"D0 requires non-empty 1D mono waveform (S,), got shape={raw.shape}"
                )
            return raw
        if raw.ndim != 2 or raw.shape[0] != 5 or raw.shape[1] == 0:
            raise ValueError(
                f"D1 requires non-empty 5-channel waveform (5, S) in order {STEM_CHANNEL_ORDER}, "
                f"got shape={raw.shape}"
            )
        # Slice mix = waveform[0] strictly before compute_audio_ssm (audio_ssm.py:212 flattens via reshape(-1))!
        return np.ascontiguousarray(raw[0], dtype=np.float32)

    def _build_prefix_spec(
        self,
        req: V4GenerationRequest,
    ) -> tuple[
        tuple[tuple[float, float, tuple[int, int, int], bool], ...],
        bool,
        Any,
        tuple[Any, ...],
    ]:
        """Validate section overrides, hierarchical/legacy prefix tokens, and CFG setup."""
        sec_table = tuple(_compile_section_override_table(req.section_overrides))
        has_active_sec_overrides = any(
            trip != (SEC_AUTO_ID, SEC_AUTO_ID, SEC_AUTO_ID) for _, _, trip, _ in sec_table
        )
        if has_active_sec_overrides and self.decoder.section_style_emb is None:
            raise ValueError(
                "section_overrides with non-auto modes require a model with section channel enabled (v4.3/v4.4)"
            )
        has_hier_fields = (
            req.style_major is not None
            or req.style_subtype is not None
            or req.style_tech
            or req.negative_style_major is not None
            or req.negative_style_tech
        )
        if has_hier_fields and not self.prefix_vocab.is_hierarchical:
            raise ValueError(
                "Hierarchical style fields (style_major/style_subtype/style_tech) require a v4.3/v4.4 checkpoint"
            )
        use_dual_tech_cfg = (
            self.prefix_vocab.is_hierarchical
            and bool(req.style_tech)
            and (req.style_major is not None)
            and float(req.tech_cfg_scale) > 0.0
            and float(req.cfg_scale) >= 1.0
        )
        if use_dual_tech_cfg:
            dual_cfg = self.prefix_vocab.build_dual_axis_tech_cfg_prefixes(
                req.diff_token,
                req.rc_ln_mode,
                style_major=req.style_major,
                style_subtype=req.style_subtype,
                style_tech=req.style_tech,
                negative_style_major=req.negative_style_major,
                negative_style_tech=req.negative_style_tech,
                pr_polarity=PR_POL_POS,
            )
            use_cfg = True
            prefix_key = (
                tuple(dual_cfg.pos_ids),
                tuple(dual_cfg.mid_ids),
                tuple(dual_cfg.uncond_ids),
                True,
                True,
                sec_table,
            )
            return sec_table, use_cfg, dual_cfg, prefix_key

        if self.prefix_vocab.is_hierarchical and (
            has_hier_fields or (not req.style_tags and not req.negative_style_tags)
        ):
            cfg_pair = self.prefix_vocab.build_hierarchical_cfg_prefix_pair(
                req.diff_token,
                req.rc_ln_mode,
                style_major=req.style_major,
                style_subtype=req.style_subtype,
                style_tech=req.style_tech,
                negative_style_major=req.negative_style_major,
                negative_style_tech=req.negative_style_tech,
                pr_polarity=PR_POL_POS,
            )
        else:
            cfg_pair = self.prefix_vocab.build_cfg_prefix_pair(
                req.diff_token,
                req.rc_ln_mode,
                req.style_tags,
                req.negative_style_tags,
                pr_polarity=PR_POL_POS,
            )
        use_cfg = (
            not self.prefix_vocab.should_short_circuit_cfg(
                cfg_pair.pos_ids, cfg_pair.neg_ids, req.cfg_scale
            )
        ) or (has_active_sec_overrides and float(req.cfg_scale) != 1.0)
        prefix_key = (
            tuple(cfg_pair.pos_ids),
            tuple(cfg_pair.neg_ids),
            bool(use_cfg),
            sec_table,
        )
        return sec_table, use_cfg, cfg_pair, prefix_key

    def _compute_prefix_kv_bundle(
        self,
        cfg_pair: Any,
        use_cfg: bool,
        device: torch.device,
    ) -> tuple[Tensor, Tensor, tuple[tuple[Tensor, Tensor], ...], Tensor, Tensor, Tensor | None, bool]:
        if isinstance(cfg_pair, DualAxisCFGPrefixes) and cfg_pair.is_dual_axis and use_cfg:
            p_seqs = [cfg_pair.pos_ids, cfg_pair.mid_ids, cfg_pair.uncond_ids]
            prefix_ids, prefix_mask = self.prefix_vocab.pad_prefix_batch(p_seqs, device=device)
            prefix_emb = self.decoder.embed_prefix(prefix_ids)
            cached_prefix_kv = tuple(self.decoder.precompute_prefix_kv(prefix_emb))
            h_init = self.decoder.init_hidden(prefix_ids, prefix_mask, prefix_emb=prefix_emb)
            q_init_all = self.decoder.project_pointer_query(h_init)
            return prefix_ids, prefix_mask, cached_prefix_kv, h_init, q_init_all[0], q_init_all, True
        p_seqs = [cfg_pair.pos_ids, cfg_pair.neg_ids] if use_cfg else [cfg_pair.pos_ids]
        prefix_ids, prefix_mask = self.prefix_vocab.pad_prefix_batch(p_seqs, device=device)
        prefix_emb = self.decoder.embed_prefix(prefix_ids)
        cached_prefix_kv = tuple(self.decoder.precompute_prefix_kv(prefix_emb))
        h_init = self.decoder.init_hidden(prefix_ids, prefix_mask, prefix_emb=prefix_emb)
        q_init_1d = self.decoder.project_pointer_query(h_init[0:1])[0]
        return prefix_ids, prefix_mask, cached_prefix_kv, h_init, q_init_1d, None, False

    @torch.inference_mode()
    def encode_song(
        self,
        req: V4GenerationRequest,
    ) -> EncodedSongContext:
        """Run Stage-1 Cochlear DSP + Audio-SSM + Stage-2 Bi-Liquid Encoder + Stage-3 Prefix K/V ONCE.

        Returns an immutable ``EncodedSongContext`` reusable across N fast ``decode_from_encoded()``
        rollouts (e.g. Studio Best-of-N & closed-loop SR compensation) with zero re-encoding.
        """
        if float(req.cfg_scale) < 0.0:
            raise ValueError(f"cfg_scale must be >= 0, got {req.cfg_scale}")
        if (not math.isfinite(float(req.tech_cfg_scale))) or float(req.tech_cfg_scale) < 0.0:
            raise ValueError(f"tech_cfg_scale must be finite and >= 0, got {req.tech_cfg_scale}")

        # Validate prefix tokens, per-section overrides & CFG disjointness upfront (always pr_pol:pos)
        sec_table, use_cfg, cfg_pair, prefix_key = self._build_prefix_spec(req)

        pre_s1 = req.precomputed_stage1
        if pre_s1 is not None:
            raw_times = pre_s1.get("times_ms_np")
            if raw_times is None:
                raw_times = pre_s1.get("times_ms")
            raw_u_in = pre_s1.get("acoustic_u_np")
            if raw_u_in is None:
                raw_u_in = pre_s1.get("acoustic_u")
            dur_raw = pre_s1.get("duration_ms")
            if raw_times is None or raw_u_in is None or dur_raw is None:
                raise ValueError(
                    "precomputed_stage1 must provide 'times_ms_np' (or 'times_ms'), "
                    "'acoustic_u_np' (or 'acoustic_u'), and 'duration_ms'"
                )
            times_ms_np = np.ascontiguousarray(raw_times, dtype=np.float64)
            raw_u = np.ascontiguousarray(raw_u_in, dtype=np.float32)
            t_song_ms = float(dur_raw)

            if times_ms_np.ndim != 1 or times_ms_np.size == 0:
                raise ValueError(
                    f"precomputed_stage1 times_ms must be non-empty 1D, got shape={times_ms_np.shape}"
                )
            if raw_u.ndim != 2:
                raise ValueError(f"precomputed_stage1 acoustic_u must be 2D, got shape={raw_u.shape}")
            if raw_u.shape[0] != times_ms_np.shape[0]:
                raise ValueError(
                    f"precomputed_stage1 length mismatch: acoustic_u.shape[0]={raw_u.shape[0]} "
                    f"!= times_ms.shape[0]={times_ms_np.shape[0]}"
                )
            if not math.isfinite(t_song_ms):
                raise ValueError(f"precomputed_stage1 duration_ms must be finite, got {t_song_ms!r}")

            expected_dim = int(self.config.acoustic_dim)
            if raw_u.shape[1] == expected_dim:
                acoustic_u_np = raw_u
            elif self.config.frontend_version in ("v4.3", "v4.4") and raw_u.shape[1] == expected_dim - 12:
                struct_12 = evaluate_structure_at_events(
                    req.structure, times_ms_np, beat_grid=req.beat_grid
                )
                acoustic_u_np = np.ascontiguousarray(
                    np.concatenate([raw_u, struct_12], axis=1), dtype=np.float32
                )
            else:
                raise ValueError(
                    f"precomputed_stage1 acoustic_u dim={raw_u.shape[1]} does not match "
                    f"expected model acoustic_dim={expected_dim}"
                )

            cached_rms = pre_s1.get("rms_10hz_db")
            cached_thresh = pre_s1.get("active_skip_thresh_db")
            mix_opt: np.ndarray | None = None
            if cached_rms is not None:
                rms_10hz_db = np.ascontiguousarray(cached_rms, dtype=np.float32)
                if rms_10hz_db.ndim != 1 or rms_10hz_db.size == 0:
                    raise ValueError(
                        f"precomputed_stage1 rms_10hz_db must be non-empty 1D, got shape={rms_10hz_db.shape}"
                    )
                if cached_thresh is not None:
                    active_skip_thresh_db = float(cached_thresh)
                else:
                    song_p90_db = float(np.percentile(rms_10hz_db, 90))
                    active_skip_thresh_db = float(min(-16.0, max(-26.0, song_p90_db - 14.0)))
                if not math.isfinite(active_skip_thresh_db):
                    raise ValueError(
                        f"precomputed_stage1 active_skip_thresh_db must be finite, got {active_skip_thresh_db!r}"
                    )
            else:
                mix_opt = self._validate_and_extract_mix(req.waveform)
                rms_10hz_db, active_skip_thresh_db = _compute_mix_rms_10hz_db(
                    mix_opt, self.config.sample_rate
                )

            if req.audio_ssm is not None:
                audio_ssm = req.audio_ssm
            else:
                if mix_opt is None:
                    mix_opt = self._validate_and_extract_mix(req.waveform)
                drums_wav_p: np.ndarray | None = None
                if self.config.demucs_variant == "D1" and self.config.resolved_ssm_version == "v4.4":
                    drums_wav_p = np.ascontiguousarray(
                        np.asarray(req.waveform, dtype=np.float32)[1], dtype=np.float32
                    )
                if drums_wav_p is not None:
                    audio_ssm = compute_audio_ssm(
                        mix_opt,
                        req.beat_grid,
                        sample_rate=self.config.sample_rate,
                        structure=req.structure,
                        drums_waveform=drums_wav_p,
                    )
                else:
                    audio_ssm = compute_audio_ssm(
                        mix_opt,
                        req.beat_grid,
                        sample_rate=self.config.sample_rate,
                        structure=req.structure,
                    )
        else:
            mix = self._validate_and_extract_mix(req.waveform)
            rms_10hz_db, active_skip_thresh_db = _compute_mix_rms_10hz_db(
                mix, self.config.sample_rate
            )

            # Stage 1: Frozen deterministic CPU DSP (+ dynamic 12-dim v4.3/v4.4 StructureFeatures) + Audio-SSM
            cochlear = extract_cochlear_events(req.waveform, self.config.to_frontend_config())
            if self.config.frontend_version in ("v4.3", "v4.4"):
                struct_12 = evaluate_structure_at_events(
                    req.structure, cochlear.times_ms, beat_grid=req.beat_grid
                )
                acoustic_u_np = np.concatenate([cochlear.acoustic_u, struct_12], axis=1)
            else:
                acoustic_u_np = cochlear.acoustic_u

            drums_wav: np.ndarray | None = None
            if self.config.demucs_variant == "D1" and self.config.resolved_ssm_version == "v4.4":
                drums_wav = np.ascontiguousarray(np.asarray(req.waveform, dtype=np.float32)[1], dtype=np.float32)
            if req.audio_ssm is not None:
                audio_ssm = req.audio_ssm
            elif drums_wav is not None:
                audio_ssm = compute_audio_ssm(
                    mix,
                    req.beat_grid,
                    sample_rate=self.config.sample_rate,
                    structure=req.structure,
                    drums_waveform=drums_wav,
                )
            else:
                audio_ssm = compute_audio_ssm(
                    mix,
                    req.beat_grid,
                    sample_rate=self.config.sample_rate,
                    structure=req.structure,
                )

            times_ms_np = cochlear.times_ms  # (L,) float64
            t_song_ms = float(cochlear.duration_ms)

        n_enc = int(times_ms_np.size)
        beats_np = req.beat_grid.ms_to_beat(times_ms_np).astype(np.float64)

        first_param = next(self.parameters())
        device = first_param.device
        model_dtype = first_param.dtype

        # Stage 2: Strictly UNCONDITIONAL Encoder (1x pass ONLY even under CFG!)
        u_t = torch.from_numpy(acoustic_u_np).unsqueeze(0).to(device=device, dtype=model_dtype)
        times_t = torch.from_numpy(times_ms_np).unsqueeze(0).to(device=device, dtype=torch.float64)
        beats_t = torch.from_numpy(beats_np).unsqueeze(0).to(device=device, dtype=torch.float64)
        lengths_t = torch.tensor([n_enc], dtype=torch.long, device=device)

        enc_out = self.encode(u_t, times_t, beats_t, lengths_t)  # (1, L, d_model)
        enc_seq = enc_out[0]  # (L, d_model)
        enc_k_2d = self.decoder.project_encoder_keys(enc_out)[0].contiguous()  # (L - 1, d_ptr)

        # Stage 3: Cached Prefix K/V across all Decoder layers (computed ONCE per song!)
        (
            prefix_ids,
            prefix_mask,
            cached_prefix_kv,
            h_init,
            q_init_1d,
            q_init_all,
            use_dual_tech_cfg,
        ) = self._compute_prefix_kv_bundle(cfg_pair, use_cfg, device)

        return EncodedSongContext(
            enc_out=enc_out,
            enc_seq=enc_seq,
            enc_k_2d=enc_k_2d,
            times_ms_np=times_ms_np,
            beats_np=beats_np,
            duration_ms=t_song_ms,
            beat_grid=req.beat_grid,
            audio_ssm=audio_ssm,
            structure=req.structure,
            rms_10hz_db=rms_10hz_db,
            active_skip_thresh_db=active_skip_thresh_db,
            base_req=req,
            prefix_key=prefix_key,
            use_cfg=use_cfg,
            prefix_ids=prefix_ids,
            prefix_mask=prefix_mask,
            cached_prefix_kv=cached_prefix_kv,
            h_init=h_init,
            q_init_1d=q_init_1d,
            q_init_all=q_init_all,
            use_dual_tech_cfg=use_dual_tech_cfg,
            sec_table=sec_table,
        )

    @torch.inference_mode()
    def decode_from_encoded(
        self,
        ctx: EncodedSongContext,
        req: V4GenerationRequest | None = None,
        *,
        seed: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        cfg_scale: float | None = None,
        tech_cfg_scale: float | None = None,
        diff_token: str | None = None,
        max_steps: int = 8000,
        use_cuda_graphs: bool = True,
    ) -> V4GeneratedChart:
        """Decode a complete 4K chart from a cached ``EncodedSongContext`` (zero Stage-1/2 re-encoding)."""
        eff_req = req if req is not None else ctx.base_req
        if eff_req is None:
            raise ValueError("decode_from_encoded requires req when ctx.base_req is None")

        overrides: dict[str, Any] = {}
        if seed is not None:
            overrides["seed"] = int(seed)
        if temperature is not None:
            overrides["temperature"] = float(temperature)
        if top_p is not None:
            overrides["top_p"] = float(top_p)
        if cfg_scale is not None:
            overrides["cfg_scale"] = float(cfg_scale)
        if tech_cfg_scale is not None:
            overrides["tech_cfg_scale"] = float(tech_cfg_scale)
        if diff_token is not None:
            overrides["diff_token"] = str(diff_token)
        if overrides:
            eff_req = replace(eff_req, **overrides)

        if int(max_steps) <= 0:
            raise ValueError(f"max_steps must be positive, got {max_steps}")
        if float(eff_req.cfg_scale) < 0.0:
            raise ValueError(f"cfg_scale must be >= 0, got {eff_req.cfg_scale}")
        if (not math.isfinite(float(eff_req.tech_cfg_scale))) or float(eff_req.tech_cfg_scale) < 0.0:
            raise ValueError(f"tech_cfg_scale must be finite and >= 0, got {eff_req.tech_cfg_scale}")
        if float(eff_req.temperature) < 0.0:
            raise ValueError(f"temperature must be >= 0, got {eff_req.temperature}")
        if not (0.0 < float(eff_req.top_p) <= 1.0):
            raise ValueError(f"top_p must be in (0, 1], got {eff_req.top_p}")
        if eff_req.max_fast_jack_streak is not None and int(eff_req.max_fast_jack_streak) < 1:
            raise ValueError(
                f"max_fast_jack_streak must be >= 1 or None, got {eff_req.max_fast_jack_streak}"
            )
        if float(eff_req.fast_jack_dt_ms) <= 0.0:
            raise ValueError(f"fast_jack_dt_ms must be > 0, got {eff_req.fast_jack_dt_ms}")
        if eff_req.max_active_skip_steps is not None and int(eff_req.max_active_skip_steps) < 0:
            raise ValueError(
                f"max_active_skip_steps must be >= 0 or None, got {eff_req.max_active_skip_steps}"
            )

        enc_seq = ctx.enc_seq
        enc_k_2d = ctx.enc_k_2d
        times_ms_np = ctx.times_ms_np
        beats_np = ctx.beats_np
        n_enc = int(times_ms_np.size)
        t_song_ms = float(ctx.duration_ms)
        beat_grid = ctx.beat_grid
        audio_ssm = eff_req.audio_ssm if eff_req.audio_ssm is not None else ctx.audio_ssm
        structure = eff_req.structure if eff_req.structure is not None else ctx.structure
        rms_10hz_db = ctx.rms_10hz_db
        n_10hz = int(rms_10hz_db.size)
        active_skip_thresh_db = float(ctx.active_skip_thresh_db)

        device = enc_seq.device
        dec = self.decoder
        act_dtype = enc_seq.dtype

        # Reuse cached Stage-3 Prefix K/V when conditioning matches; recompute only Prefix K/V if e.g. diff_token changed
        sec_table_tuple, use_cfg, cfg_pair, eff_prefix_key = self._build_prefix_spec(eff_req)
        sec_table = list(sec_table_tuple)
        use_dual_tech_cfg = bool(
            isinstance(cfg_pair, DualAxisCFGPrefixes) and cfg_pair.is_dual_axis and use_cfg
        )
        if (
            eff_prefix_key == ctx.prefix_key
            and ctx.cached_prefix_kv is not None
            and ctx.prefix_mask is not None
            and ctx.h_init is not None
            and (ctx.q_init_all is not None if use_dual_tech_cfg else ctx.q_init_1d is not None)
        ):
            prefix_mask = ctx.prefix_mask
            cached_prefix_kv = list(ctx.cached_prefix_kv)
            h_prev = ctx.h_init
            q_cur = ctx.q_init_all if use_dual_tech_cfg else ctx.q_init_1d
            assert q_cur is not None
        else:
            _, prefix_mask, cached_kv_t, h_prev, q_1d_new, q_all_new, _ = self._compute_prefix_kv_bundle(
                cfg_pair, use_cfg, device
            )
            cached_prefix_kv = list(cached_kv_t)
            q_cur = q_all_new if use_dual_tech_cfg else q_1d_new
            assert q_cur is not None

        bsz_dec = 3 if use_dual_tech_cfg else (2 if use_cfg else 1)

        # Stage 4: Incremental Autoregressive Loop (O(1) per-step liquid scan + fast local pointer)
        rng = np.random.default_rng(eff_req.seed)
        emit_emb_prev = dec.build_special_emit_embedding(CHORD_BOS_ID, bsz_dec, device).to(dtype=act_dtype)
        skip_emit_emb = dec.build_special_emit_embedding(CHORD_SKIP_ID, bsz_dec, device).to(dtype=act_dtype)
        scan_states: list[Tensor | None] = [None] * dec.n_layers
        sec_emb_cache: dict[tuple[int, int, int], Tensor] = {}

        def _get_sec_emb(trip: tuple[int, int, int]) -> Tensor | None:
            if dec.section_style_emb is None or trip == (SEC_AUTO_ID, SEC_AUTO_ID, SEC_AUTO_ID):
                return None
            cached = sec_emb_cache.get(trip)
            if cached is None:
                t_ids = torch.tensor(trip, dtype=torch.long, device=device)
                pos_e = dec.embed_section_style(t_ids).to(dtype=act_dtype).unsqueeze(0)
                if bsz_dec == 3:
                    mid_trip = (trip[0], trip[1], SEC_AUTO_ID)
                    if mid_trip == (SEC_AUTO_ID, SEC_AUTO_ID, SEC_AUTO_ID):
                        mid_e = torch.zeros_like(pos_e)
                    elif mid_trip == trip:
                        mid_e = pos_e
                    else:
                        mid_ids = torch.tensor(mid_trip, dtype=torch.long, device=device)
                        mid_e = dec.embed_section_style(mid_ids).to(dtype=act_dtype).unsqueeze(0)
                    cached = torch.cat([pos_e, mid_e, torch.zeros_like(pos_e)], dim=0)
                elif bsz_dec == 2:
                    cached = torch.cat([pos_e, torch.zeros_like(pos_e)], dim=0)
                else:
                    cached = pos_e
                sec_emb_cache[trip] = cached
            return cached

        matched_prior_bar_np = np.asarray(audio_ssm.matched_prior_bar, dtype=np.int64)
        matched_prior_sim_np = np.asarray(audio_ssm.matched_prior_sim, dtype=np.float32)
        matched_prior_beat_sim_np = (
            np.asarray(audio_ssm.matched_prior_beat_sim, dtype=np.float32)
            if audio_ssm.matched_prior_beat_sim is not None
            else None
        )
        novelty_np = np.asarray(audio_ssm.novelty, dtype=np.float32)
        n_bars = int(matched_prior_bar_np.size)

        bar_note_kv_src: dict[int, list[Tensor]] = {}
        bar_kv_proj_cache: dict[int, tuple[Tensor, ...]] = {}
        lane_hold_end_b = np.full(N_LANES, -math.inf, dtype=np.float64)
        lane_last_hit_ms = np.full(N_LANES, -math.inf, dtype=np.float64)
        lane_fast_streak = np.zeros(N_LANES, dtype=np.int32)

        w_look_ms = self.config.w_look_sec * 1000.0
        w_stride_ms = self.config.w_stride_sec * 1000.0
        log_pos_weight = math.log(float(self.config.sustain_pos_weight))
        ptr_scale = dec._ptr_scale
        ptr_mask_val = -1e4 if act_dtype == torch.float16 else -1e9
        use_lerp = dec.use_subframe_anchor_lerp

        # Pre-extract 1D pointer bias tables + special keys for zero-overhead local window scoring
        bias_t_np = dec.bias_t_table.detach().float().cpu().numpy()
        bias_b_np = dec.bias_b_table.detach().float().cpu().numpy()
        k_special = torch.stack(
            [
                dec.ptr_k_skip.to(device=device, dtype=enc_k_2d.dtype),
                dec.ptr_k_eos.to(device=device, dtype=enc_k_2d.dtype),
            ],
            dim=0,
        )  # (2, d_ptr)

        t_cur = -EPS_MIN_MS
        b_cur = float(beat_grid.ms_to_beat(t_cur))
        prev_bar = 0

        note_starts: list[float] = []
        note_ends: list[float] = []
        note_lanes: list[int] = []
        note_hs: list[int] = []
        note_vols: list[int] = []

        steps_executed = 0
        skip_steps = 0
        consec_active_skips = 0
        active_skip_guard_triggers = 0
        eos_reason = "max_steps"

        t_enc_left = times_ms_np[:-1]
        t_enc_right = times_ms_np[1:]
        b_enc_left = beats_np[:-1]
        mlp_alpha_first = dec.mlp_alpha[0]
        sustain_first = dec.sustain_head[0]
        hitsound_first = dec.hitsound_head[0]
        assert isinstance(mlp_alpha_first, nn.Linear)
        assert isinstance(sustain_first, nn.Linear)
        assert isinstance(hitsound_first, nn.Linear)

        # Optional static CUDA Graphs for step_idx >= 1 (reused cleanly across Best-of-N decodes!)
        cuda_graphs: _CudaDecodeStepGraphs | None = None
        if use_cuda_graphs and device.type == "cuda" and int(max_steps) >= 32:
            eff_tech_cfg = float(eff_req.tech_cfg_scale) if use_dual_tech_cfg else 0.0
            cg_key = (
                eff_prefix_key,
                int(bsz_dec),
                float(eff_req.cfg_scale),
                bool(use_cfg),
                bool(use_dual_tech_cfg),
                eff_tech_cfg,
            )
            cuda_graphs = ctx._cuda_graph_cache.get(cg_key)
            if cuda_graphs is None:
                cuda_graphs = _CudaDecodeStepGraphs(
                    dec=dec,
                    bsz_dec=bsz_dec,
                    cached_prefix_kv=cached_prefix_kv,
                    prefix_mask=prefix_mask,
                    cfg_scale=float(eff_req.cfg_scale),
                    use_cfg=use_cfg,
                    device=device,
                    act_dtype=act_dtype,
                    use_dual_tech_cfg=use_dual_tech_cfg,
                    tech_cfg_scale=eff_tech_cfg,
                )
                ctx._cuda_graph_cache[cg_key] = cuda_graphs
            else:
                cuda_graphs.reset_episode()

        for step_idx in range(int(max_steps)):
            if t_cur >= t_song_ms:
                eos_reason = "t_song_reached"
                break

            # --- Phase A (strictly pos branch, w_cfg = 1.0) ---
            k_lo = int(np.searchsorted(t_enc_right, t_cur + EPS_MIN_MS, side="right"))
            k_hi = int(np.searchsorted(t_enc_left, t_cur + w_look_ms, side="right"))
            if k_lo >= k_hi or k_lo >= (n_enc - 1):
                eos_reason = "empty_window"
                break

            # 1 GPU matvec (or B=3 matmul for Dual-Axis Tech CFG) for local window + 2 special keys
            s_win = k_hi - k_lo
            if use_dual_tech_cfg:
                q_mat = q_cur.to(dtype=enc_k_2d.dtype)  # (3, d_ptr)
                dot_win_3 = torch.matmul(enc_k_2d[k_lo:k_hi], q_mat.T)  # (s_win, 3)
                dot_spec_3 = torch.matmul(k_special, q_mat.T)  # (2, 3)
                dots_3_np = (
                    torch.cat([dot_win_3, dot_spec_3], dim=0).float() * ptr_scale
                ).cpu().numpy()
                w_cfg = float(eff_req.cfg_scale)
                w_tech = float(eff_req.tech_cfg_scale)
                dots_np = (
                    dots_3_np[:, 2]
                    + w_cfg * (dots_3_np[:, 1] - dots_3_np[:, 2])
                    + w_tech * (dots_3_np[:, 0] - dots_3_np[:, 1])
                )
            else:
                q_d = q_cur.to(dtype=enc_k_2d.dtype)
                dot_win = torch.mv(enc_k_2d[k_lo:k_hi], q_d)
                dot_spec = torch.mv(k_special, q_d)
                dots_np = (torch.cat([dot_win, dot_spec], dim=0).float() * ptr_scale).cpu().numpy()

            t_l_win = t_enc_left[k_lo:k_hi]
            t_r_win = t_enc_right[k_lo:k_hi]
            b_l_win = b_enc_left[k_lo:k_hi]
            dt_win = np.maximum(0.0, t_l_win - t_cur).astype(np.float32)
            db_win = np.maximum(0.0, b_l_win - b_cur).astype(np.float32)
            scores_win = (
                dots_np[:s_win]
                + _interp_1d_table_np(bias_t_np, np.log1p(dt_win), PTR_BIAS_T_MAX)
                + _interp_1d_table_np(bias_b_np, db_win, PTR_BIAS_B_MAX)
            )
            in_win = (
                (t_r_win > t_l_win)
                & (t_r_win > (t_cur + EPS_MIN_MS))
                & (t_l_win <= (t_cur + w_look_ms))
            )
            scores_win = np.where(in_win, scores_win, ptr_mask_val)
            has_in_win = bool(np.any(in_win))
            s_skip_val = float(dots_np[s_win]) if has_in_win else ptr_mask_val
            is_active_skip_win = False
            if eff_req.max_active_skip_steps is not None and has_in_win:
                t_a0 = max(0.0, float(t_cur))
                t_a1 = min(t_song_ms, t_a0 + w_stride_ms)
                f0 = max(0, min(n_10hz - 1, int(t_a0 / 100.0)))
                f1 = max(f0 + 1, min(n_10hz, int(math.ceil(t_a1 / 100.0))))
                win_db = rms_10hz_db[f0:f1]
                in_rest_or_sil = _is_rest_or_silence_window(t_a0, t_a1, sec_table, structure)
                is_active_skip_win = (not in_rest_or_sil) and bool(
                    float(np.mean(win_db >= active_skip_thresh_db)) >= 0.65
                )
                if is_active_skip_win and consec_active_skips >= int(eff_req.max_active_skip_steps):
                    s_skip_val = ptr_mask_val
                    active_skip_guard_triggers += 1
            s_eos_val = float(dots_np[s_win + 1])
            if has_in_win and len(note_starts) == 0 and t_cur < (0.75 * t_song_ms):
                s_eos_val = ptr_mask_val

            ptr_logits_np = np.empty(s_win + 2, dtype=np.float32)
            ptr_logits_np[:s_win] = scores_win
            ptr_logits_np[s_win] = s_skip_val
            ptr_logits_np[s_win + 1] = s_eos_val

            action = _sample_categorical_np(ptr_logits_np, eff_req.temperature, eff_req.top_p, rng)

            if action == s_win + 1:
                eos_reason = "eos_sampled"
                break

            t_prev = t_cur
            b_prev = b_cur
            if action == s_win:
                # <SKIP_BREAK>
                t_cur = t_cur + w_stride_ms
                b_cur = float(beat_grid.ms_to_beat(t_cur))
                k_anchor = max(0, min(n_enc - 1, int(np.searchsorted(times_ms_np, t_cur, side="right")) - 1))
                is_note = False
                skip_steps += 1
                consec_active_skips = (consec_active_skips + 1) if is_active_skip_win else 0
            else:
                consec_active_skips = 0
                k_star = k_lo + action
                t_k_val = float(times_ms_np[k_star])
                t_kn_val = float(times_ms_np[k_star + 1])
                t_lo_val = max(t_k_val, t_cur + EPS_MIN_MS)
                dw_val = max(t_kn_val - t_lo_val, 1e-3)

                log_dw_t = torch.tensor([[math.log1p(dw_val)]], device=device, dtype=h_prev.dtype)
                alpha_in = torch.cat(
                    [
                        h_prev[0:1],
                        enc_seq[k_star : k_star + 1].to(dtype=h_prev.dtype),
                        enc_seq[k_star + 1 : k_star + 2].to(dtype=h_prev.dtype),
                        log_dw_t,
                    ],
                    dim=-1,
                )
                raw_alpha = dec.mlp_alpha(_match_linear_dtype(alpha_in, mlp_alpha_first)).squeeze()
                alpha_val = float(torch.sigmoid(raw_alpha.float()).item())
                t_cur = t_lo_val + alpha_val * (t_kn_val - t_lo_val)
                b_cur = float(beat_grid.ms_to_beat(t_cur))
                k_anchor = k_star
                is_note = True

            # --- Phase B (synchronous pos/neg step!) ---
            dt_sec_val = max(0.0, (t_cur - t_prev) / 1000.0)
            dt_beat_val = max(0.0, b_cur - b_prev)

            finite_hold = np.isfinite(lane_hold_end_b)
            rem_np = np.clip(np.where(finite_hold, lane_hold_end_b - b_cur, 0.0), 0.0, 8.0) / 8.0

            cur_bar = int(beat_grid.bar_index(t_cur))
            if step_idx > 0 and cur_bar > prev_bar and n_bars > 0:
                lo_b = max(0, prev_bar + 1)
                hi_b = min(cur_bar, n_bars - 1)
                if lo_b <= hi_b:
                    bb_val = 1.0
                    v_nov_val = float(np.max(novelty_np[lo_b : hi_b + 1]))
                else:
                    bb_val = 0.0
                    v_nov_val = 0.0
            else:
                bb_val = 0.0
                v_nov_val = 0.0

            e_anc_1 = _compute_step_anchor(enc_seq, times_ms_np, k_anchor, t_cur, use_lerp=use_lerp)
            sec_trip, _ = _lookup_section_triplet(t_cur, sec_table)
            sec_emb_t = _get_sec_emb(sec_trip)
            use_graph_step = cuda_graphs is not None and step_idx > 0

            if use_graph_step:
                assert cuda_graphs is not None
                x_t, chord_raw_no_ssm = cuda_graphs.run_blocks(
                    e_anc_1,
                    emit_emb_prev,
                    dt_sec_val,
                    dt_beat_val,
                    rem_np,
                    bb_val,
                    v_nov_val,
                    sec_emb=sec_emb_t,
                )
            else:
                step_scalars = torch.tensor(
                    [dt_sec_val, dt_beat_val, rem_np[0], rem_np[1], rem_np[2], rem_np[3]],
                    device=device,
                    dtype=torch.float32,
                )
                dt_sec_t = step_scalars[0]
                dt_beat_t = step_scalars[1]
                rem_t = step_scalars[2:].to(dtype=act_dtype).unsqueeze(0).expand(bsz_dec, -1)

                e_anc = e_anc_1.expand(bsz_dec, -1)
                dec_in = torch.cat([e_anc, emit_emb_prev.to(dtype=act_dtype), rem_t], dim=-1)
                x_t = dec.in_proj(_match_linear_dtype(dec_in, dec.in_proj))
                if sec_emb_t is not None:
                    x_t = x_t + sec_emb_t.to(dtype=x_t.dtype)

                is_first = step_idx == 0
                for l_idx, blk in enumerate(dec.layers):
                    extra_rate_t = (
                        blk.compute_r_nov_step(bb_val, v_nov_val, bsz_dec, device)
                        if (l_idx == dec.n_layers - 1 and blk.d_z > 0)
                        else None
                    )
                    x_t, scan_states[l_idx] = blk.step(
                        x_t,
                        dt_sec_t,
                        dt_beat_t,
                        scan_states[l_idx],
                        cached_prefix_kv[l_idx],
                        prefix_mask,
                        is_first_step=is_first,
                        extra_rate_t=extra_rate_t,
                    )
                if cuda_graphs is not None and step_idx == 0:
                    cuda_graphs.sync_states_from(scan_states)
                chord_raw_no_ssm = None

            if is_note:
                # K=1 Bar-Grouped SSM Recall (cached K/V per matched prior bar b'*; v4.4 beat-gated!)
                bib_val = float(beat_grid.beat_in_bar(t_cur))
                did_ssm = False
                if 0 <= cur_bar < n_bars:
                    p_bar = int(matched_prior_bar_np[cur_bar])
                    sim_w = float(matched_prior_sim_np[cur_bar])
                    if 0 <= p_bar < cur_bar and sim_w > 0.0 and p_bar in bar_note_kv_src:
                        if dec.ssm_recall.is_v44:
                            g_beat_val = _lookup_step_g_beat(
                                matched_prior_beat_sim_np, cur_bar, bib_val, sim_w
                            )
                            if g_beat_val > 0.0:
                                if p_bar not in bar_kv_proj_cache:
                                    kv_stack = torch.stack(bar_note_kv_src[p_bar], dim=0).unsqueeze(0)
                                    bar_kv_proj_cache[p_bar] = dec.ssm_recall.project_kv(kv_stack)
                                x_t = dec.ssm_recall.recall_step(
                                    x_t, bar_kv_proj_cache[p_bar], sim_w, g_beat=g_beat_val
                                )
                                did_ssm = True
                        else:
                            if p_bar not in bar_kv_proj_cache:
                                kv_stack = torch.stack(bar_note_kv_src[p_bar], dim=0).unsqueeze(0)
                                bar_kv_proj_cache[p_bar] = dec.ssm_recall.project_kv(kv_stack)
                            x_t = dec.ssm_recall.recall_step(x_t, bar_kv_proj_cache[p_bar], sim_w)
                            did_ssm = True

                # Chord Head: blend RAW logits first, apply inference legality mask AFTER CFG!
                blocked_np, legal_15_np = _compute_blocked_and_legal_np(
                    lane_hold_end_b,
                    b_cur,
                    INFERENCE_RELEASE_BUF_BEATS,
                    lane_last_hit_ms=lane_last_hit_ms,
                    t_cur_ms=t_cur,
                    min_same_lane_ms=SAME_LANE_REFRACTORY_MS,
                )
                if eff_req.max_fast_jack_streak is not None:
                    legal_15_np = _apply_anti_vibro_mask_np(
                        legal_15_np,
                        t_cur,
                        lane_last_hit_ms,
                        lane_fast_streak,
                        max_fast_jack_streak=eff_req.max_fast_jack_streak,
                        fast_jack_dt_ms=eff_req.fast_jack_dt_ms,
                    )
                chord_raw = (
                    chord_raw_no_ssm
                    if (chord_raw_no_ssm is not None and not did_ssm)
                    else dec.chord_head(dec.head_norm(x_t))
                )
                chord_raw_np = chord_raw.float().cpu().numpy()
                if use_dual_tech_cfg:
                    chord_cfg_np = (
                        chord_raw_np[2]
                        + float(eff_req.cfg_scale) * (chord_raw_np[1] - chord_raw_np[2])
                        + float(eff_req.tech_cfg_scale) * (chord_raw_np[0] - chord_raw_np[1])
                    )
                elif use_cfg:
                    chord_cfg_np = chord_raw_np[1] + float(eff_req.cfg_scale) * (
                        chord_raw_np[0] - chord_raw_np[1]
                    )
                else:
                    chord_cfg_np = chord_raw_np[0]
                chord_masked_np = np.where(legal_15_np, chord_cfg_np, ptr_mask_val)
                chord_cls = _sample_categorical_np(
                    chord_masked_np, eff_req.temperature, eff_req.top_p, rng
                )

                # Sustain & Hitsound/Volume Heads conditioned on [h_pre, E_anchor, chord_emb(c_i)]
                if use_graph_step:
                    assert cuda_graphs is not None
                    head_vec = cuda_graphs.run_heads(x_t, chord_cls).cpu().numpy()
                else:
                    c_tok_t = torch.full((bsz_dec,), chord_cls, dtype=torch.long, device=device)
                    c_emb = dec.chord_emb(c_tok_t)
                    e_anc = e_anc_1.expand(bsz_dec, -1)
                    cond = torch.cat([x_t, e_anc.to(dtype=x_t.dtype), c_emb.to(dtype=x_t.dtype)], dim=-1)
                    s_out = dec.sustain_head(_match_linear_dtype(cond, sustain_first))
                    hs_out = dec.hitsound_head(_match_linear_dtype(cond, hitsound_first))

                    if use_dual_tech_cfg:
                        gate_cfg = blend_dual_axis_cfg_logits(
                            s_out[0, :N_LANES],
                            s_out[1, :N_LANES],
                            s_out[2, :N_LANES],
                            eff_req.cfg_scale,
                            eff_req.tech_cfg_scale,
                        ).float()
                        hs_cfg = blend_dual_axis_cfg_logits(
                            hs_out[0, :8],
                            hs_out[1, :8],
                            hs_out[2, :8],
                            eff_req.cfg_scale,
                            eff_req.tech_cfg_scale,
                        ).float()
                        vol_cfg = blend_dual_axis_cfg_logits(
                            hs_out[0, 8:],
                            hs_out[1, 8:],
                            hs_out[2, 8:],
                            eff_req.cfg_scale,
                            eff_req.tech_cfg_scale,
                        ).float()
                    else:
                        gate_cfg = blend_cfg_logits(
                            s_out[0, :N_LANES], s_out[1, :N_LANES] if use_cfg else None, eff_req.cfg_scale
                        ).float()
                        hs_cfg = blend_cfg_logits(
                            hs_out[0, :8], hs_out[1, :8] if use_cfg else None, eff_req.cfg_scale
                        ).float()
                        vol_cfg = blend_cfg_logits(
                            hs_out[0, 8:], hs_out[1, 8:] if use_cfg else None, eff_req.cfg_scale
                        ).float()
                    dur_pos = torch.clamp(
                        LN_DUR_MIN_BEATS + F.softplus(s_out[0, N_LANES:].float()),
                        min=LN_DUR_MIN_BEATS,
                        max=LN_DUR_MAX_BEATS,
                    )
                    head_vec = torch.cat([gate_cfg, dur_pos, hs_cfg, vol_cfg], dim=0).cpu().numpy()

                gate_logits_np = head_vec[0:4]
                dur_pred_np = head_vec[4:8]
                hs_logits_np = head_vec[8:16]
                vol_logits_np = head_vec[16:21]

                hs_cls = _sample_categorical_np(hs_logits_np, eff_req.temperature, eff_req.top_p, rng)
                vol_cls = _sample_categorical_np(vol_logits_np, eff_req.temperature, eff_req.top_p, rng)
                hs_val = int(decode_hitsound_class(hs_cls))
                vol_val = int(VOLUME_BUCKET_VALUES[vol_cls])

                active_lanes_np = _CHORD_CLASS_TO_LANES_NP[chord_cls]
                if eff_req.max_fast_jack_streak is not None:
                    _update_fast_jack_state_np(
                        active_lanes_np,
                        t_cur,
                        lane_last_hit_ms,
                        lane_fast_streak,
                        eff_req.fast_jack_dt_ms,
                    )
                else:
                    for lane in range(N_LANES):
                        if bool(active_lanes_np[lane]):
                            lane_last_hit_ms[lane] = float(t_cur)
                # Unscaled debiased Bernoulli sampling for DECO_LN sustain gate (deterministic if temperature == 0)
                debiased_logits_np = gate_logits_np - float(log_pos_weight)
                if float(eff_req.temperature) <= 0.0:
                    sampled_sustain_np = (debiased_logits_np > 0.0) & active_lanes_np
                else:
                    probs_s = 1.0 / (1.0 + np.exp(-np.clip(debiased_logits_np.astype(np.float64), -40.0, 40.0)))
                    sampled_sustain_np = (rng.random(N_LANES) < probs_s) & active_lanes_np

                # Pass LN-only hold mask to DECO_LN simultaneous-hold cap (transient 25 ms Rice taps must not cancel LNs!)
                ln_blocked_cap = b_cur < (lane_hold_end_b + INFERENCE_RELEASE_BUF_BEATS)
                if bool(np.all(ln_blocked_cap)):
                    ln_blocked_cap = b_cur < lane_hold_end_b

                final_sustain_np, final_end_ms_np, final_dur_np = enforce_deco_ln_inference_constraints(
                    rc_ln_mode=eff_req.rc_ln_mode,
                    active_lanes=active_lanes_np,
                    currently_blocked=ln_blocked_cap,
                    sampled_sustain=sampled_sustain_np,
                    debiased_logits=debiased_logits_np,
                    dur_beats_pred=dur_pred_np,
                    t_cur_ms=t_cur,
                    b_cur=b_cur,
                    t_song_ms=t_song_ms,
                    beat_grid=beat_grid,
                )

                # Update lane_hold_end_b & record emitted notes (sorted ascending by lane 0..3)
                for lane in range(N_LANES):
                    if not bool(active_lanes_np[lane]):
                        continue
                    end_ms_l = float(final_end_ms_np[lane])
                    note_starts.append(t_cur)
                    note_ends.append(end_ms_l)
                    note_lanes.append(lane)
                    note_hs.append(hs_val)
                    note_vols.append(vol_val)
                    if bool(final_sustain_np[lane]):
                        end_b_l = float(beat_grid.ms_to_beat(end_ms_l))
                        if end_b_l > lane_hold_end_b[lane]:
                            lane_hold_end_b[lane] = end_b_l

                # Build post-cap, post-clamp emit_emb_cur (144) & Readout Fold
                if use_graph_step:
                    assert cuda_graphs is not None
                    h_prev, emit_emb_cur, emit_single_0, q_cur = cuda_graphs.run_fold(
                        x_t, chord_cls, final_sustain_np, final_dur_np
                    )
                else:
                    c_tok_1 = torch.tensor([chord_cls], dtype=torch.long, device=device)
                    s_g_t = torch.from_numpy(final_sustain_np.astype(np.float32)).to(device=device).unsqueeze(0)
                    s_d_t = torch.from_numpy(final_dur_np.astype(np.float32)).to(device=device).unsqueeze(0)
                    emit_single = dec.build_emit_embedding(c_tok_1, s_g_t, s_d_t).to(dtype=act_dtype)
                    emit_single_0 = emit_single[0]
                    emit_emb_cur = emit_single.expand(bsz_dec, -1)
                    h_prev = dec.fold_readout(x_t, emit_emb_cur)
                    q_cur = (
                        dec.project_pointer_query(h_prev)
                        if use_dual_tech_cfg
                        else dec.project_pointer_query(h_prev[0:1])[0]
                    )

                # Cache <= 64 note kv_src vectors per bar for future K=1 SSM recall
                bar_list = bar_note_kv_src.setdefault(cur_bar, [])
                if len(bar_list) < SSM_MAX_NOTES_PER_CHUNK:
                    meter_val = float(beat_grid.meter_at(t_cur))
                    em_save = emit_single_0.clone() if use_graph_step else emit_single_0
                    if dec.ssm_recall.is_v44:
                        mir_cls = int(mirror_chord_class(chord_cls))
                        mir_tok_1 = torch.tensor([mir_cls], dtype=torch.long, device=device)
                        mir_sg_t = (
                            torch.from_numpy(final_sustain_np[::-1].astype(np.float32).copy())
                            .to(device=device)
                            .unsqueeze(0)
                        )
                        mir_sd_t = (
                            torch.from_numpy(final_dur_np[::-1].astype(np.float32).copy())
                            .to(device=device)
                            .unsqueeze(0)
                        )
                        emit_mir_0 = dec.build_emit_embedding(mir_tok_1, mir_sg_t, mir_sd_t).to(
                            dtype=act_dtype
                        )[0]
                        kv_src_1 = dec.ssm_recall.build_kv_source(
                            em_save,
                            torch.tensor(bib_val, device=device, dtype=torch.float32),
                            torch.tensor(meter_val, device=device, dtype=torch.float32),
                            e_anc_prior=e_anc_1[0],
                            emit_emb_mirror=emit_mir_0,
                        )
                    else:
                        kv_src_1 = dec.ssm_recall.build_kv_source(
                            em_save,
                            torch.tensor(bib_val, device=device, dtype=torch.float32),
                            torch.tensor(meter_val, device=device, dtype=torch.float32),
                        )
                    bar_list.append(kv_src_1)
            else:
                emit_emb_cur = skip_emit_emb
                h_prev = dec.fold_readout(x_t, emit_emb_cur)
                q_cur = (
                    dec.project_pointer_query(h_prev)
                    if use_dual_tech_cfg
                    else dec.project_pointer_query(h_prev[0:1])[0]
                )

            emit_emb_prev = emit_emb_cur
            prev_bar = cur_bar
            steps_executed += 1

        return V4GeneratedChart(
            note_start_ms=np.asarray(note_starts, dtype=np.float64),
            note_end_ms=np.asarray(note_ends, dtype=np.float64),
            lanes=np.asarray(note_lanes, dtype=np.uint8),
            hitsound=np.asarray(note_hs, dtype=np.uint8),
            volume=np.asarray(note_vols, dtype=np.uint8),
            metadata={
                "steps_executed": steps_executed,
                "skip_steps": skip_steps,
                "active_skip_guard_triggers": active_skip_guard_triggers,
                "eos_reason": eos_reason,
                "cfg_two_pass": use_cfg,
                "dual_axis_tech_cfg": use_dual_tech_cfg,
                "cfg_scale": float(eff_req.cfg_scale),
                "tech_cfg_scale": float(eff_req.tech_cfg_scale),
                "temperature": float(eff_req.temperature),
                "top_p": float(eff_req.top_p),
                "duration_ms": t_song_ms,
                "n_encoder_events": n_enc,
                "trigger_variant": self.config.trigger_variant,
                "demucs_variant": self.config.demucs_variant,
                "frontend_version": self.config.frontend_version,
                "rc_ln_mode": eff_req.rc_ln_mode,
                "diff_token": eff_req.diff_token,
                "style_tags": list(eff_req.style_tags),
                "negative_style_tags": list(eff_req.negative_style_tags),
                "style_major": eff_req.style_major,
                "style_subtype": eff_req.style_subtype,
                "style_tech": bool(eff_req.style_tech),
                "has_structure": structure is not None,
                "n_section_overrides": len(sec_table),
                "max_fast_jack_streak": eff_req.max_fast_jack_streak,
                "fast_jack_dt_ms": float(eff_req.fast_jack_dt_ms),
            },
        )

    @torch.inference_mode()
    def generate(
        self,
        req: V4GenerationRequest,
        *,
        max_steps: int = 8000,
    ) -> V4GeneratedChart:
        """Generate a complete 4K chart via 1x Encoder + cached incremental Causal Liquid Decoder."""
        if int(max_steps) <= 0:
            raise ValueError(f"max_steps must be positive, got {max_steps}")
        if float(req.cfg_scale) < 0.0:
            raise ValueError(f"cfg_scale must be >= 0, got {req.cfg_scale}")
        if (not math.isfinite(float(req.tech_cfg_scale))) or float(req.tech_cfg_scale) < 0.0:
            raise ValueError(f"tech_cfg_scale must be finite and >= 0, got {req.tech_cfg_scale}")
        if float(req.temperature) < 0.0:
            raise ValueError(f"temperature must be >= 0, got {req.temperature}")
        if not (0.0 < float(req.top_p) <= 1.0):
            raise ValueError(f"top_p must be in (0, 1], got {req.top_p}")
        if req.max_fast_jack_streak is not None and int(req.max_fast_jack_streak) < 1:
            raise ValueError(
                f"max_fast_jack_streak must be >= 1 or None, got {req.max_fast_jack_streak}"
            )
        if float(req.fast_jack_dt_ms) <= 0.0:
            raise ValueError(f"fast_jack_dt_ms must be > 0, got {req.fast_jack_dt_ms}")
        if req.max_active_skip_steps is not None and int(req.max_active_skip_steps) < 0:
            raise ValueError(
                f"max_active_skip_steps must be >= 0 or None, got {req.max_active_skip_steps}"
            )
        ctx = self.encode_song(req)
        return self.decode_from_encoded(ctx, req, max_steps=max_steps)

    @torch.no_grad()
    def rollout_from_encoded(
        self,
        *,
        enc_out: Tensor,
        times_ms_np: np.ndarray,
        beats_np: np.ndarray,
        t_song_ms: float,
        beat_grid: BeatGrid,
        audio_ssm: AudioSSMResult,
        diff_token: str,
        rc_ln_mode: Literal["pure_rice", "deco_ln_only"],
        style_tags: tuple[str, ...] = (),
        style_major: str | None = None,
        style_subtype: str | None = None,
        style_tech: bool = False,
        section_overrides: Sequence[dict[str, Any]] | None = None,
        num_rollouts: int = 6,
        temperature: float = 0.9,
        seeds: Sequence[int] | None = None,
        max_steps: int = 8000,
        use_cuda_graphs: bool = True,
        matched_prior_beat_sim: np.ndarray | None = None,
    ) -> list[V4RolloutTrajectory]:
        """Generate ``num_rollouts`` on-policy trajectories (strictly ``cfg_scale=1.0, top_p=1.0``) reusing 1x ``enc_out``."""
        if int(num_rollouts) <= 0:
            raise ValueError(f"num_rollouts must be positive, got {num_rollouts}")
        if int(max_steps) <= 0:
            raise ValueError(f"max_steps must be positive, got {max_steps}")
        if float(temperature) <= 0.0:
            raise ValueError(f"GRPO rollout temperature must be > 0, got {temperature}")

        times_ms_np = np.asarray(times_ms_np, dtype=np.float64)
        beats_np = np.asarray(beats_np, dtype=np.float64)
        n_enc = int(times_ms_np.size)

        sec_table = _compile_section_override_table(section_overrides)
        if self.prefix_vocab.is_hierarchical and (
            style_major is not None
            or style_subtype is not None
            or style_tech
            or not style_tags
        ):
            cfg_pair = self.prefix_vocab.build_hierarchical_cfg_prefix_pair(
                diff_token,
                rc_ln_mode,
                style_major=style_major,
                style_subtype=style_subtype,
                style_tech=style_tech,
                pr_polarity=PR_POL_POS,
            )
        else:
            cfg_pair = self.prefix_vocab.build_cfg_prefix_pair(
                diff_token,
                rc_ln_mode,
                style_tags,
                negative_style_tags=(),
                pr_polarity=PR_POL_POS,
            )
        device = enc_out.device
        dec = self.decoder
        enc_seq = enc_out[0]
        act_dtype = enc_seq.dtype
        enc_k_2d = dec.project_encoder_keys(enc_out)[0].contiguous()
        sec_emb_cache: dict[tuple[int, int, int], Tensor] = {}

        def _get_sec_emb(trip: tuple[int, int, int]) -> Tensor | None:
            if dec.section_style_emb is None or trip == (SEC_AUTO_ID, SEC_AUTO_ID, SEC_AUTO_ID):
                return None
            cached = sec_emb_cache.get(trip)
            if cached is None:
                t_ids = torch.tensor(trip, dtype=torch.long, device=device)
                cached = dec.embed_section_style(t_ids).to(dtype=act_dtype).unsqueeze(0)
                sec_emb_cache[trip] = cached
            return cached

        prefix_ids, prefix_mask = self.prefix_vocab.pad_prefix_batch([cfg_pair.pos_ids], device=device)
        prefix_emb = dec.embed_prefix(prefix_ids)
        cached_prefix_kv = dec.precompute_prefix_kv(prefix_emb)
        h_init = dec.init_hidden(prefix_ids, prefix_mask, prefix_emb=prefix_emb)

        bos_emit_emb = dec.build_special_emit_embedding(CHORD_BOS_ID, 1, device).to(dtype=act_dtype)
        skip_emit_emb = dec.build_special_emit_embedding(CHORD_SKIP_ID, 1, device).to(dtype=act_dtype)

        matched_prior_bar_np = np.asarray(audio_ssm.matched_prior_bar, dtype=np.int64)
        matched_prior_sim_np = np.asarray(audio_ssm.matched_prior_sim, dtype=np.float32)
        raw_beat_sim = (
            matched_prior_beat_sim
            if matched_prior_beat_sim is not None
            else audio_ssm.matched_prior_beat_sim
        )
        matched_prior_beat_sim_np = (
            np.asarray(raw_beat_sim, dtype=np.float32) if raw_beat_sim is not None else None
        )
        novelty_np = np.asarray(audio_ssm.novelty, dtype=np.float32)
        n_bars = int(matched_prior_bar_np.size)
        use_lerp = dec.use_subframe_anchor_lerp

        w_look_ms = self.config.w_look_sec * 1000.0
        w_stride_ms = self.config.w_stride_sec * 1000.0
        log_pos_weight = math.log(float(self.config.sustain_pos_weight))
        ptr_scale = dec._ptr_scale
        ptr_mask_val = -1e4 if act_dtype == torch.float16 else -1e9

        bias_t_np = dec.bias_t_table.detach().float().cpu().numpy()
        bias_b_np = dec.bias_b_table.detach().float().cpu().numpy()
        k_special = torch.stack(
            [
                dec.ptr_k_skip.to(device=device, dtype=enc_k_2d.dtype),
                dec.ptr_k_eos.to(device=device, dtype=enc_k_2d.dtype),
            ],
            dim=0,
        )

        t_enc_left = times_ms_np[:-1]
        t_enc_right = times_ms_np[1:]
        b_enc_left = beats_np[:-1]
        mlp_alpha_first = dec.mlp_alpha[0]
        sustain_first = dec.sustain_head[0]
        hitsound_first = dec.hitsound_head[0]
        assert isinstance(mlp_alpha_first, nn.Linear)
        assert isinstance(sustain_first, nn.Linear)
        assert isinstance(hitsound_first, nn.Linear)

        cuda_graphs: _CudaDecodeStepGraphs | None = None
        if use_cuda_graphs and device.type == "cuda" and int(max_steps) >= 32:
            cuda_graphs = _CudaDecodeStepGraphs(
                dec=dec,
                bsz_dec=1,
                cached_prefix_kv=cached_prefix_kv,
                prefix_mask=prefix_mask,
                cfg_scale=1.0,
                use_cfg=False,
                device=device,
                act_dtype=act_dtype,
            )

        q_init_1d = dec.project_pointer_query(h_init[0:1])[0]
        seed_list = (
            [int(s) for s in seeds]
            if seeds is not None
            else [int(i) for i in range(int(num_rollouts))]
        )
        if len(seed_list) != int(num_rollouts):
            raise ValueError(f"Expected {num_rollouts} seeds, got {len(seed_list)}")

        trajectories: list[V4RolloutTrajectory] = []
        temp_f = float(temperature)

        for r_idx in range(int(num_rollouts)):
            if cuda_graphs is not None:
                cuda_graphs.reset_episode()
            rng = np.random.default_rng(seed_list[r_idx])
            h_prev = h_init
            q_pos_1d = q_init_1d
            emit_emb_prev = bos_emit_emb
            scan_states: list[Tensor | None] = [None] * dec.n_layers
            bar_note_kv_src: dict[int, list[Tensor]] = {}
            bar_kv_proj_cache: dict[int, tuple[Tensor, ...]] = {}
            lane_hold_end_b = np.full(N_LANES, -math.inf, dtype=np.float64)
            lane_last_hit_ms = np.full(N_LANES, -math.inf, dtype=np.float64)

            t_cur = -EPS_MIN_MS
            b_cur = float(beat_grid.ms_to_beat(t_cur))
            prev_bar = 0

            note_starts: list[float] = []
            note_ends: list[float] = []
            note_lanes: list[int] = []
            note_hs: list[int] = []
            note_vols: list[int] = []

            tr_step_type: list[int] = []
            tr_target_k: list[int] = []
            tr_anchor_k: list[int] = []
            tr_t_before: list[float] = []
            tr_b_before: list[float] = []
            tr_t_after: list[float] = []
            tr_b_after: list[float] = []
            tr_chord: list[int] = []
            tr_samp_sg: list[np.ndarray] = []
            tr_final_sg: list[np.ndarray] = []
            tr_final_dur: list[np.ndarray] = []
            tr_final_end_b: list[np.ndarray] = []
            tr_hs: list[int] = []
            tr_vol: list[int] = []
            tr_lp_ptr: list[float] = []
            tr_lp_chord: list[float] = []
            tr_lp_sg: list[np.ndarray] = []
            tr_lp_hs: list[float] = []
            tr_lp_vol: list[float] = []
            tr_sec_ids: list[tuple[int, int, int]] = []

            steps_executed = 0
            skip_steps = 0
            eos_reason = "max_steps"

            for step_idx in range(int(max_steps)):
                if t_cur >= float(t_song_ms):
                    eos_reason = "t_song_reached"
                    break

                k_lo = int(np.searchsorted(t_enc_right, t_cur + EPS_MIN_MS, side="right"))
                k_hi = int(np.searchsorted(t_enc_left, t_cur + w_look_ms, side="right"))
                if k_lo >= k_hi or k_lo >= (n_enc - 1):
                    eos_reason = "empty_window"
                    break

                s_win = k_hi - k_lo
                q_d = q_pos_1d.to(dtype=enc_k_2d.dtype)
                dot_win = torch.mv(enc_k_2d[k_lo:k_hi], q_d)
                dot_spec = torch.mv(k_special, q_d)
                dots_np = (torch.cat([dot_win, dot_spec], dim=0).float() * ptr_scale).cpu().numpy()

                t_l_win = t_enc_left[k_lo:k_hi]
                t_r_win = t_enc_right[k_lo:k_hi]
                b_l_win = b_enc_left[k_lo:k_hi]
                dt_win = np.maximum(0.0, t_l_win - t_cur).astype(np.float32)
                db_win = np.maximum(0.0, b_l_win - b_cur).astype(np.float32)
                scores_win = (
                    dots_np[:s_win]
                    + _interp_1d_table_np(bias_t_np, np.log1p(dt_win), PTR_BIAS_T_MAX)
                    + _interp_1d_table_np(bias_b_np, db_win, PTR_BIAS_B_MAX)
                )
                in_win = (
                    (t_r_win > t_l_win)
                    & (t_r_win > (t_cur + EPS_MIN_MS))
                    & (t_l_win <= (t_cur + w_look_ms))
                )
                scores_win = np.where(in_win, scores_win, ptr_mask_val)
                s_skip_val = float(dots_np[s_win]) if bool(np.any(in_win)) else ptr_mask_val
                s_eos_val = float(dots_np[s_win + 1])

                ptr_logits_np = np.empty(s_win + 2, dtype=np.float32)
                ptr_logits_np[:s_win] = scores_win
                ptr_logits_np[s_win] = s_skip_val
                ptr_logits_np[s_win + 1] = s_eos_val

                action, lp_ptr = _sample_categorical_with_logp_np(ptr_logits_np, temp_f, rng)

                if action == s_win + 1:
                    eos_reason = "eos_sampled"
                    tr_step_type.append(STEP_EOS)
                    tr_target_k.append(0)
                    tr_anchor_k.append(0)
                    tr_t_before.append(t_cur)
                    tr_b_before.append(b_cur)
                    tr_t_after.append(t_cur)
                    tr_b_after.append(b_cur)
                    tr_chord.append(0)
                    tr_samp_sg.append(np.zeros(N_LANES, dtype=bool))
                    tr_final_sg.append(np.zeros(N_LANES, dtype=bool))
                    tr_final_dur.append(np.zeros(N_LANES, dtype=np.float32))
                    tr_final_end_b.append(np.full(N_LANES, b_cur, dtype=np.float64))
                    tr_hs.append(0)
                    tr_vol.append(0)
                    tr_lp_ptr.append(lp_ptr)
                    tr_lp_chord.append(0.0)
                    tr_lp_sg.append(np.zeros(N_LANES, dtype=np.float32))
                    tr_lp_hs.append(0.0)
                    tr_lp_vol.append(0.0)
                    tr_sec_ids.append(_lookup_section_triplet(t_cur, sec_table)[0])
                    break

                t_prev = t_cur
                b_prev = b_cur
                if action == s_win:
                    t_cur = t_cur + w_stride_ms
                    b_cur = float(beat_grid.ms_to_beat(t_cur))
                    k_anchor = max(0, min(n_enc - 1, int(np.searchsorted(times_ms_np, t_cur, side="right")) - 1))
                    k_target = 0
                    is_note = False
                    skip_steps += 1
                else:
                    k_star = k_lo + action
                    t_k_val = float(times_ms_np[k_star])
                    t_kn_val = float(times_ms_np[k_star + 1])
                    t_lo_val = max(t_k_val, t_cur + EPS_MIN_MS)
                    dw_val = max(t_kn_val - t_lo_val, 1e-3)

                    log_dw_t = torch.tensor([[math.log1p(dw_val)]], device=device, dtype=h_prev.dtype)
                    alpha_in = torch.cat(
                        [
                            h_prev[0:1],
                            enc_seq[k_star : k_star + 1].to(dtype=h_prev.dtype),
                            enc_seq[k_star + 1 : k_star + 2].to(dtype=h_prev.dtype),
                            log_dw_t,
                        ],
                        dim=-1,
                    )
                    raw_alpha = dec.mlp_alpha(_match_linear_dtype(alpha_in, mlp_alpha_first)).squeeze()
                    alpha_val = float(torch.sigmoid(raw_alpha.float()).item())
                    t_cur = t_lo_val + alpha_val * (t_kn_val - t_lo_val)
                    b_cur = float(beat_grid.ms_to_beat(t_cur))
                    k_anchor = k_star
                    k_target = k_star
                    is_note = True

                dt_sec_val = max(0.0, (t_cur - t_prev) / 1000.0)
                dt_beat_val = max(0.0, b_cur - b_prev)
                finite_hold = np.isfinite(lane_hold_end_b)
                rem_np = np.clip(np.where(finite_hold, lane_hold_end_b - b_cur, 0.0), 0.0, 8.0) / 8.0

                cur_bar = int(beat_grid.bar_index(t_cur))
                if step_idx > 0 and cur_bar > prev_bar and n_bars > 0:
                    lo_b = max(0, prev_bar + 1)
                    hi_b = min(cur_bar, n_bars - 1)
                    if lo_b <= hi_b:
                        bb_val = 1.0
                        v_nov_val = float(np.max(novelty_np[lo_b : hi_b + 1]))
                    else:
                        bb_val = 0.0
                        v_nov_val = 0.0
                else:
                    bb_val = 0.0
                    v_nov_val = 0.0

                e_anc_1 = _compute_step_anchor(enc_seq, times_ms_np, k_anchor, t_cur, use_lerp=use_lerp)
                sec_trip, _ = _lookup_section_triplet(t_cur, sec_table)
                sec_emb_t = _get_sec_emb(sec_trip)
                use_graph_step = cuda_graphs is not None and step_idx > 0

                if use_graph_step:
                    assert cuda_graphs is not None
                    x_t, chord_raw_no_ssm = cuda_graphs.run_blocks(
                        e_anc_1,
                        emit_emb_prev,
                        dt_sec_val,
                        dt_beat_val,
                        rem_np,
                        bb_val,
                        v_nov_val,
                        sec_emb=sec_emb_t,
                    )
                else:
                    step_scalars = torch.tensor(
                        [dt_sec_val, dt_beat_val, rem_np[0], rem_np[1], rem_np[2], rem_np[3]],
                        device=device,
                        dtype=torch.float32,
                    )
                    dt_sec_t = step_scalars[0]
                    dt_beat_t = step_scalars[1]
                    rem_t = step_scalars[2:].to(dtype=act_dtype).unsqueeze(0)
                    dec_in = torch.cat([e_anc_1, emit_emb_prev.to(dtype=act_dtype), rem_t], dim=-1)
                    x_t = dec.in_proj(_match_linear_dtype(dec_in, dec.in_proj))
                    if sec_emb_t is not None:
                        x_t = x_t + sec_emb_t.to(dtype=x_t.dtype)

                    is_first = step_idx == 0
                    for l_idx, blk in enumerate(dec.layers):
                        extra_rate_t = (
                            blk.compute_r_nov_step(bb_val, v_nov_val, 1, device)
                            if (l_idx == dec.n_layers - 1 and blk.d_z > 0)
                            else None
                        )
                        x_t, scan_states[l_idx] = blk.step(
                            x_t,
                            dt_sec_t,
                            dt_beat_t,
                            scan_states[l_idx],
                            cached_prefix_kv[l_idx],
                            prefix_mask,
                            is_first_step=is_first,
                            extra_rate_t=extra_rate_t,
                        )
                    if cuda_graphs is not None and step_idx == 0:
                        cuda_graphs.sync_states_from(scan_states)
                    chord_raw_no_ssm = None

                if is_note:
                    bib_val = float(beat_grid.beat_in_bar(t_cur))
                    did_ssm = False
                    if 0 <= cur_bar < n_bars:
                        p_bar = int(matched_prior_bar_np[cur_bar])
                        sim_w = float(matched_prior_sim_np[cur_bar])
                        if 0 <= p_bar < cur_bar and sim_w > 0.0 and p_bar in bar_note_kv_src:
                            if dec.ssm_recall.is_v44:
                                g_beat_val = _lookup_step_g_beat(
                                    matched_prior_beat_sim_np, cur_bar, bib_val, sim_w
                                )
                                if g_beat_val > 0.0:
                                    if p_bar not in bar_kv_proj_cache:
                                        kv_stack = torch.stack(bar_note_kv_src[p_bar], dim=0).unsqueeze(0)
                                        bar_kv_proj_cache[p_bar] = dec.ssm_recall.project_kv(kv_stack)
                                    x_t = dec.ssm_recall.recall_step(
                                        x_t, bar_kv_proj_cache[p_bar], sim_w, g_beat=g_beat_val
                                    )
                                    did_ssm = True
                            else:
                                if p_bar not in bar_kv_proj_cache:
                                    kv_stack = torch.stack(bar_note_kv_src[p_bar], dim=0).unsqueeze(0)
                                    bar_kv_proj_cache[p_bar] = dec.ssm_recall.project_kv(kv_stack)
                                x_t = dec.ssm_recall.recall_step(x_t, bar_kv_proj_cache[p_bar], sim_w)
                                did_ssm = True

                    blocked_np, legal_15_np = _compute_blocked_and_legal_np(
                        lane_hold_end_b,
                        b_cur,
                        INFERENCE_RELEASE_BUF_BEATS,
                        lane_last_hit_ms=lane_last_hit_ms,
                        t_cur_ms=t_cur,
                        min_same_lane_ms=SAME_LANE_REFRACTORY_MS,
                    )
                    chord_raw = (
                        chord_raw_no_ssm
                        if (chord_raw_no_ssm is not None and not did_ssm)
                        else dec.chord_head(dec.head_norm(x_t))
                    )
                    chord_raw_np = chord_raw[0].float().cpu().numpy()
                    chord_masked_np = np.where(legal_15_np, chord_raw_np, ptr_mask_val)
                    chord_cls, lp_chord = _sample_categorical_with_logp_np(chord_masked_np, temp_f, rng)

                    if use_graph_step:
                        assert cuda_graphs is not None
                        head_vec = cuda_graphs.run_heads(x_t, chord_cls).cpu().numpy()
                    else:
                        c_tok_t = torch.tensor([chord_cls], dtype=torch.long, device=device)
                        c_emb = dec.chord_emb(c_tok_t)
                        cond = torch.cat([x_t, e_anc_1.to(dtype=x_t.dtype), c_emb.to(dtype=x_t.dtype)], dim=-1)
                        s_out = dec.sustain_head(_match_linear_dtype(cond, sustain_first))
                        hs_out = dec.hitsound_head(_match_linear_dtype(cond, hitsound_first))
                        gate_pos = s_out[0, :N_LANES].float()
                        dur_pos = torch.clamp(
                            LN_DUR_MIN_BEATS + F.softplus(s_out[0, N_LANES:].float()),
                            min=LN_DUR_MIN_BEATS,
                            max=LN_DUR_MAX_BEATS,
                        )
                        head_vec = torch.cat([gate_pos, dur_pos, hs_out[0, :8].float(), hs_out[0, 8:].float()], dim=0).cpu().numpy()

                    gate_logits_np = head_vec[0:4]
                    dur_pred_np = head_vec[4:8]
                    hs_logits_np = head_vec[8:16]
                    vol_logits_np = head_vec[16:21]

                    hs_cls, lp_hs = _sample_categorical_with_logp_np(hs_logits_np, temp_f, rng)
                    vol_cls, lp_vol = _sample_categorical_with_logp_np(vol_logits_np, temp_f, rng)
                    hs_val = int(decode_hitsound_class(hs_cls))
                    vol_val = int(VOLUME_BUCKET_VALUES[vol_cls])

                    active_lanes_np = _CHORD_CLASS_TO_LANES_NP[chord_cls]
                    for lane in range(N_LANES):
                        if bool(active_lanes_np[lane]):
                            lane_last_hit_ms[lane] = float(t_cur)
                    debiased_logits_np = gate_logits_np.astype(np.float64) - float(log_pos_weight)
                    probs_s = 1.0 / (1.0 + np.exp(-np.clip(debiased_logits_np, -40.0, 40.0)))
                    sampled_sustain_np = (rng.random(N_LANES) < probs_s) & active_lanes_np
                    # Exact unscaled debiased Bernoulli log-prob of sampled_sustain_np
                    lp_sg_1 = -np.logaddexp(0.0, -debiased_logits_np)
                    lp_sg_0 = -np.logaddexp(0.0, debiased_logits_np)
                    lp_sg_np = np.where(
                        active_lanes_np & (rc_ln_mode == "deco_ln_only"),
                        np.where(sampled_sustain_np, lp_sg_1, lp_sg_0),
                        0.0,
                    ).astype(np.float32)

                    # Pass LN-only hold mask to DECO_LN simultaneous-hold cap (transient 25 ms Rice taps must not cancel LNs!)
                    ln_blocked_cap = b_cur < (lane_hold_end_b + INFERENCE_RELEASE_BUF_BEATS)
                    if bool(np.all(ln_blocked_cap)):
                        ln_blocked_cap = b_cur < lane_hold_end_b

                    final_sustain_np, final_end_ms_np, final_dur_np = enforce_deco_ln_inference_constraints(
                        rc_ln_mode=rc_ln_mode,
                        active_lanes=active_lanes_np,
                        currently_blocked=ln_blocked_cap,
                        sampled_sustain=sampled_sustain_np,
                        debiased_logits=debiased_logits_np,
                        dur_beats_pred=dur_pred_np,
                        t_cur_ms=t_cur,
                        b_cur=b_cur,
                        t_song_ms=float(t_song_ms),
                        beat_grid=beat_grid,
                    )

                    end_b_row = np.full(N_LANES, b_cur, dtype=np.float64)
                    for lane in range(N_LANES):
                        if not bool(active_lanes_np[lane]):
                            continue
                        end_ms_l = float(final_end_ms_np[lane])
                        note_starts.append(t_cur)
                        note_ends.append(end_ms_l)
                        note_lanes.append(lane)
                        note_hs.append(hs_val)
                        note_vols.append(vol_val)
                        if bool(final_sustain_np[lane]):
                            end_b_l = float(beat_grid.ms_to_beat(end_ms_l))
                            end_b_row[lane] = end_b_l
                            if end_b_l > lane_hold_end_b[lane]:
                                lane_hold_end_b[lane] = end_b_l

                    tr_step_type.append(STEP_NOTE)
                    tr_target_k.append(k_target)
                    tr_anchor_k.append(k_anchor)
                    tr_t_before.append(t_prev)
                    tr_b_before.append(b_prev)
                    tr_t_after.append(t_cur)
                    tr_b_after.append(b_cur)
                    tr_chord.append(chord_cls)
                    tr_samp_sg.append(sampled_sustain_np.copy())
                    tr_final_sg.append(final_sustain_np.copy())
                    tr_final_dur.append(final_dur_np.astype(np.float32, copy=True))
                    tr_final_end_b.append(end_b_row)
                    tr_hs.append(hs_cls)
                    tr_vol.append(vol_cls)
                    tr_lp_ptr.append(lp_ptr)
                    tr_lp_chord.append(lp_chord)
                    tr_lp_sg.append(lp_sg_np)
                    tr_lp_hs.append(lp_hs)
                    tr_lp_vol.append(lp_vol)
                    tr_sec_ids.append(sec_trip)

                    if use_graph_step:
                        assert cuda_graphs is not None
                        h_prev, emit_emb_cur, emit_single_0, q_pos_1d = cuda_graphs.run_fold(
                            x_t, chord_cls, final_sustain_np, final_dur_np
                        )
                    else:
                        c_tok_1 = torch.tensor([chord_cls], dtype=torch.long, device=device)
                        s_g_t = torch.from_numpy(final_sustain_np.astype(np.float32)).to(device=device).unsqueeze(0)
                        s_d_t = torch.from_numpy(final_dur_np.astype(np.float32)).to(device=device).unsqueeze(0)
                        emit_single = dec.build_emit_embedding(c_tok_1, s_g_t, s_d_t).to(dtype=act_dtype)
                        emit_single_0 = emit_single[0]
                        emit_emb_cur = emit_single
                        h_prev = dec.fold_readout(x_t, emit_emb_cur)
                        q_pos_1d = dec.project_pointer_query(h_prev[0:1])[0]

                    bar_list = bar_note_kv_src.setdefault(cur_bar, [])
                    if len(bar_list) < SSM_MAX_NOTES_PER_CHUNK:
                        meter_val = float(beat_grid.meter_at(t_cur))
                        em_save = emit_single_0.clone() if use_graph_step else emit_single_0
                        if dec.ssm_recall.is_v44:
                            mir_cls = int(mirror_chord_class(chord_cls))
                            mir_tok_1 = torch.tensor([mir_cls], dtype=torch.long, device=device)
                            mir_sg_t = (
                                torch.from_numpy(final_sustain_np[::-1].astype(np.float32).copy())
                                .to(device=device)
                                .unsqueeze(0)
                            )
                            mir_sd_t = (
                                torch.from_numpy(final_dur_np[::-1].astype(np.float32).copy())
                                .to(device=device)
                                .unsqueeze(0)
                            )
                            emit_mir_0 = dec.build_emit_embedding(mir_tok_1, mir_sg_t, mir_sd_t).to(
                                dtype=act_dtype
                            )[0]
                            kv_src_1 = dec.ssm_recall.build_kv_source(
                                em_save,
                                torch.tensor(bib_val, device=device, dtype=torch.float32),
                                torch.tensor(meter_val, device=device, dtype=torch.float32),
                                e_anc_prior=e_anc_1[0],
                                emit_emb_mirror=emit_mir_0,
                            )
                        else:
                            kv_src_1 = dec.ssm_recall.build_kv_source(
                                em_save,
                                torch.tensor(bib_val, device=device, dtype=torch.float32),
                                torch.tensor(meter_val, device=device, dtype=torch.float32),
                            )
                        bar_list.append(kv_src_1)
                else:
                    tr_step_type.append(STEP_SKIP)
                    tr_target_k.append(0)
                    tr_anchor_k.append(k_anchor)
                    tr_t_before.append(t_prev)
                    tr_b_before.append(b_prev)
                    tr_t_after.append(t_cur)
                    tr_b_after.append(b_cur)
                    tr_chord.append(0)
                    tr_samp_sg.append(np.zeros(N_LANES, dtype=bool))
                    tr_final_sg.append(np.zeros(N_LANES, dtype=bool))
                    tr_final_dur.append(np.zeros(N_LANES, dtype=np.float32))
                    tr_final_end_b.append(np.full(N_LANES, b_cur, dtype=np.float64))
                    tr_hs.append(0)
                    tr_vol.append(0)
                    tr_lp_ptr.append(lp_ptr)
                    tr_lp_chord.append(0.0)
                    tr_lp_sg.append(np.zeros(N_LANES, dtype=np.float32))
                    tr_lp_hs.append(0.0)
                    tr_lp_vol.append(0.0)
                    tr_sec_ids.append(sec_trip)

                    emit_emb_cur = skip_emit_emb
                    h_prev = dec.fold_readout(x_t, emit_emb_cur)
                    q_pos_1d = dec.project_pointer_query(h_prev[0:1])[0]

                emit_emb_prev = emit_emb_cur
                prev_bar = cur_bar
                steps_executed += 1

            n_tr = len(tr_step_type)
            chart = V4GeneratedChart(
                note_start_ms=np.asarray(note_starts, dtype=np.float64),
                note_end_ms=np.asarray(note_ends, dtype=np.float64),
                lanes=np.asarray(note_lanes, dtype=np.uint8),
                hitsound=np.asarray(note_hs, dtype=np.uint8),
                volume=np.asarray(note_vols, dtype=np.uint8),
                metadata={
                    "steps_executed": steps_executed,
                    "skip_steps": skip_steps,
                    "eos_reason": eos_reason,
                    "cfg_two_pass": False,
                    "cfg_scale": 1.0,
                    "temperature": temp_f,
                    "top_p": 1.0,
                    "duration_ms": float(t_song_ms),
                    "n_encoder_events": n_enc,
                    "trigger_variant": self.config.trigger_variant,
                    "demucs_variant": self.config.demucs_variant,
                    "rc_ln_mode": rc_ln_mode,
                    "diff_token": diff_token,
                    "style_tags": list(style_tags),
                    "negative_style_tags": [],
                    "style_major": style_major,
                    "style_subtype": style_subtype,
                    "style_tech": bool(style_tech),
                    "frontend_version": self.config.frontend_version,
                },
            )
            trajectories.append(
                V4RolloutTrajectory(
                    chart=chart,
                    step_type=np.asarray(tr_step_type, dtype=np.int64),
                    target_k=np.asarray(tr_target_k, dtype=np.int64),
                    anchor_k=np.asarray(tr_anchor_k, dtype=np.int64),
                    t_before_ms=np.asarray(tr_t_before, dtype=np.float64),
                    b_before=np.asarray(tr_b_before, dtype=np.float64),
                    t_after_ms=np.asarray(tr_t_after, dtype=np.float64),
                    b_after=np.asarray(tr_b_after, dtype=np.float64),
                    chord_class=np.asarray(tr_chord, dtype=np.int64),
                    sampled_sustain_gate=(
                        np.stack(tr_samp_sg, axis=0) if n_tr > 0 else np.zeros((0, N_LANES), dtype=bool)
                    ),
                    final_sustain_gate=(
                        np.stack(tr_final_sg, axis=0) if n_tr > 0 else np.zeros((0, N_LANES), dtype=bool)
                    ),
                    final_dur_beats=(
                        np.stack(tr_final_dur, axis=0) if n_tr > 0 else np.zeros((0, N_LANES), dtype=np.float32)
                    ),
                    final_end_beats=(
                        np.stack(tr_final_end_b, axis=0) if n_tr > 0 else np.zeros((0, N_LANES), dtype=np.float64)
                    ),
                    target_hitsound=np.asarray(tr_hs, dtype=np.int64),
                    target_volume=np.asarray(tr_vol, dtype=np.int64),
                    old_logp_ptr=np.asarray(tr_lp_ptr, dtype=np.float32),
                    old_logp_chord=np.asarray(tr_lp_chord, dtype=np.float32),
                    old_logp_sg=(
                        np.stack(tr_lp_sg, axis=0) if n_tr > 0 else np.zeros((0, N_LANES), dtype=np.float32)
                    ),
                    old_logp_hs=np.asarray(tr_lp_hs, dtype=np.float32),
                    old_logp_vol=np.asarray(tr_lp_vol, dtype=np.float32),
                    step_section_ids=(
                        np.asarray(tr_sec_ids, dtype=np.int64)
                        if n_tr > 0
                        else np.zeros((0, 3), dtype=np.int64)
                    ),
                )
            )

        return trajectories

    # -----------------------------------------------------------------------
    # weights_only=True Safe Checkpoint I/O (§3.5)
    # -----------------------------------------------------------------------

    def save_checkpoint(
        self,
        path: Path | str,
        ema_state: dict[str, Any] | None = None,
        ablation_meta: dict[str, Any] | None = None,
    ) -> None:
        """Save plain JSON-safe checkpoint compatible with ``torch.load(..., weights_only=True)``."""
        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        weights = {k: v.detach().cpu() for k, v in _strip_orig_mod_prefix(self.state_dict()).items()}
        payload: dict[str, Any] = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "model_config": asdict(self.config),
            "prefix_vocab": self.prefix_vocab.to_list(),
            "weights": weights,
            "ema_weights": _extract_ema_weights(ema_state),
            "ablation_meta": dict(ablation_meta) if ablation_meta is not None else {},
        }
        tmp_path = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
        try:
            torch.save(payload, tmp_path)
            os.replace(tmp_path, dst)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    @classmethod
    def from_checkpoint(
        cls,
        path: Path | str,
        device: str | torch.device = "cpu",
        use_ema: bool = True,
    ) -> LiquidManiaV4Net:
        """Load checkpoint strictly via ``torch.load(..., weights_only=True)`` (EMA fallback safe)."""
        ckpt = torch.load(Path(path), map_location="cpu", weights_only=True)
        if not isinstance(ckpt, dict):
            raise ValueError(f"Invalid checkpoint object type: {type(ckpt).__name__}")
        schema_ver = ckpt.get("schema_version")
        if schema_ver != CHECKPOINT_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported checkpoint schema_version={schema_ver!r}; expected {CHECKPOINT_SCHEMA_VERSION!r}"
            )
        config = V4ModelConfig(**ckpt["model_config"])
        model = cls(config)

        ckpt_vocab = ckpt.get("prefix_vocab")
        if ckpt_vocab is not None and list(ckpt_vocab) != model.prefix_vocab.to_list():
            raise ValueError("Checkpoint prefix_vocab does not match canonical PrefixVocab")

        ema_weights = ckpt.get("ema_weights")
        raw_state = ema_weights if (use_ema and ema_weights is not None) else ckpt["weights"]
        model.load_state_dict(_strip_orig_mod_prefix(raw_state), strict=True)
        model.to(device=device)
        return model


__all__ = [
    "CHECKPOINT_SCHEMA_VERSION",
    "EncodedSongContext",
    "LiquidManiaV4Config",
    "LiquidManiaV4Net",
    "V4GeneratedChart",
    "V4GenerationRequest",
    "V4ModelConfig",
    "V4RolloutTrajectory",
    "expand_v40_state_dict_to_v42",
    "sanitize_deco_ln_targets",
]
