"""Uniform snake_case Pydantic v2 API & engine contracts for Liquid-Mania v4.4 Studio.

Strict isolation: zero liquid_mania.inference, ncps, beat_this, or torchaudio imports.
Single-source vocabularies DAN_TIERS, STYLE_MAJORS, STYLE_SUBTYPES, and STYLE_SUBTYPES_BY_MAJOR
imported verbatim from v4.dataset.schema.
"""

from __future__ import annotations

from datetime import datetime
import re
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, UUID4, field_validator, model_validator

from liquid_mania.v4.dataset.schema import (
    DAN_TIERS,
    STYLE_MAJORS,
    STYLE_SUBTYPES,
    STYLE_SUBTYPES_BY_MAJOR,
)

# Dynamic single-source Literal aliases (Python 3.10+ compatible, native Pydantic v2 literal_error + OpenAPI enum)
DanTier = Literal.__getitem__(DAN_TIERS)
StyleMajor = Literal.__getitem__(STYLE_MAJORS)
StyleSubtype = Literal.__getitem__(STYLE_SUBTYPES)
SectionOverrideMode = Literal["auto", "rest", "style"]

ErrorCode = Literal[
    "BAD_REQUEST",
    "VALIDATION_ERROR",
    "AUDIO_INVALID",
    "FORBIDDEN",
    "PAYLOAD_TOO_LARGE",
    "NOT_FOUND",
    "METHOD_NOT_ALLOWED",
    "UNSUPPORTED_MEDIA_TYPE",
    "IDEMPOTENCY_CONFLICT",
    "IDEMPOTENCY_PAYLOAD_MISMATCH",
    "JOB_NOT_READY",
    "SERVICE_BUSY",
    "MODEL_NOT_LOADED",
    "INTERNAL_ERROR",
]

RcLnMode = Literal["deco_ln_only", "pure_rice"]
StemQuality = Literal["auto", "high", "fast"]
RepeatCoherence = Literal["natural", "consistent_mirror"]
TimingBackend = Literal["arrowvortex", "user_override", "degenerate_fallback"]
KeysoundMix = Literal["keysound_only", "stereo_ab"]
JobStatus = Literal["QUEUED", "RUNNING", "COMPLETED", "FAILED"]
JobStage = Literal[
    "queued",
    "timing",
    "demucs",
    "generating",
    "evaluating",
    "packaging",
    "done",
    "failed",
]

IDEMPOTENCY_KEY_RE = re.compile(r"^[\x21-\x7E]{1,128}$")
_NEWLINE_RE = re.compile(r"[\r\n]+")
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")


def validate_idempotency_key(key: str | None) -> str | None:
    """Validate optional Idempotency-Key header against ^[\x21-\x7E]{1,128}$."""
    if key is None:
        return None
    if not IDEMPOTENCY_KEY_RE.match(key):
        raise ValueError(
            "Idempotency-Key must be 1..128 visible ASCII characters without whitespace."
        )
    return key


# ---------------------------------------------------------------------------
# Request Models (strict extra="forbid" on all request payloads)
# ---------------------------------------------------------------------------


class DanTarget(BaseModel):
    """Mutually exclusive difficulty target selecting a canonical Dan tier."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["dan"] = "dan"
    tier: DanTier  # type: ignore[valid-type]


class SunnySrTarget(BaseModel):
    """Mutually exclusive difficulty target selecting a Sunny Star Rating in [2.0, 12.0]."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["sunny"] = "sunny"
    value: float = Field(ge=2.0, le=12.0, allow_inf_nan=False)


DifficultyTarget = Annotated[DanTarget | SunnySrTarget, Field(discriminator="type")]


class SectionStyleOverride(BaseModel):
    """Per-section Decoder style/rest override anchored to a SongFormer section."""

    model_config = ConfigDict(extra="forbid")

    section_index: int = Field(ge=0, le=512)
    start_sec: float = Field(ge=0.0, allow_inf_nan=False)
    end_sec: float = Field(gt=0.0, allow_inf_nan=False)
    mode: SectionOverrideMode = "auto"
    major: StyleMajor | None = None  # type: ignore[valid-type]
    subtype: StyleSubtype | None = None  # type: ignore[valid-type]
    tech: bool = False

    @model_validator(mode="after")
    def _validate_section_override(self) -> SectionStyleOverride:
        if self.end_sec <= self.start_sec:
            raise ValueError("section_override end_sec must be strictly greater than start_sec.")
        if self.mode != "style":
            if self.major is not None or self.subtype is not None or self.tech:
                raise ValueError(
                    f"section_override with mode={self.mode!r} cannot specify major, subtype, or tech."
                )
            return self
        if self.major is None and not self.tech:
            raise ValueError(
                "section_override with mode='style' must specify major and/or tech=True."
            )
        if self.subtype is not None:
            if self.major is None:
                raise ValueError("section_override subtype requires major to be set.")
            allowed = STYLE_SUBTYPES_BY_MAJOR[self.major]
            if self.subtype not in allowed:
                raise ValueError(
                    f"Subtype {self.subtype!r} is invalid for major {self.major!r}; "
                    f"expected one of {allowed}."
                )
        return self


class CreateGenerationJobInput(BaseModel):
    """Request payload for POST /api/v4/jobs (clean v4.3 hierarchical style + section overrides, extra='forbid')."""

    model_config = ConfigDict(extra="forbid")

    audio_token: UUID4
    rc_ln_mode: RcLnMode = "deco_ln_only"
    difficulty: DifficultyTarget
    style_major: StyleMajor | None = None  # type: ignore[valid-type]
    style_subtype: StyleSubtype | None = None  # type: ignore[valid-type]
    style_tech: bool = False
    section_overrides: list[SectionStyleOverride] = Field(default_factory=list, max_length=64)
    cfg_scale: float = Field(default=1.2, ge=1.0, le=4.0, allow_inf_nan=False)
    tech_cfg_scale: float = Field(default=1.6, ge=0.0, le=3.0, allow_inf_nan=False)
    temperature: float = Field(default=0.70, ge=0.2, le=1.5, allow_inf_nan=False)
    best_of_n: int = Field(default=3, ge=1, le=4)
    stem_quality: StemQuality = "auto"
    repeat_coherence: RepeatCoherence = "natural"
    bpm_override: float | None = Field(default=None, ge=40.0, le=400.0, allow_inf_nan=False)
    offset_ms_override: float | None = Field(
        default=None, ge=-10000.0, le=30000.0, allow_inf_nan=False
    )
    title: str | None = Field(default=None, max_length=120)
    artist: str | None = Field(default=None, max_length=120)
    seed: int | None = Field(default=None, ge=0, le=2**32 - 1)

    @field_validator("title", "artist", mode="after")
    @classmethod
    def _sanitize_meta_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = _NEWLINE_RE.sub(" ", value)
        cleaned = _CTRL_RE.sub("", cleaned).strip()
        return cleaned if cleaned else None

    @model_validator(mode="after")
    def _validate_hierarchical_style_and_sections(self) -> CreateGenerationJobInput:
        if self.style_subtype is not None:
            if self.style_major is None:
                raise ValueError("style_subtype requires style_major to be set.")
            allowed = STYLE_SUBTYPES_BY_MAJOR[self.style_major]
            if self.style_subtype not in allowed:
                raise ValueError(
                    f"Subtype {self.style_subtype!r} is invalid for major {self.style_major!r}; "
                    f"expected one of {allowed}."
                )
        seen_idx: set[int] = set()
        for ov in self.section_overrides:
            if ov.section_index in seen_idx:
                raise ValueError(
                    f"section_overrides contains duplicate section_index={ov.section_index}."
                )
            seen_idx.add(ov.section_index)
        return self


class ModelSwitchRequest(BaseModel):
    """Request payload for POST /api/v4/model/switch."""

    model_config = ConfigDict(extra="forbid")

    checkpoint_name: str = Field(min_length=1, max_length=255)


# ---------------------------------------------------------------------------
# Response Models (uniform snake_case)
# ---------------------------------------------------------------------------


class SectionPreviewItem(BaseModel):
    """SongFormer musical section item rendered on the Studio Section Timeline Ribbon."""

    index: int
    start_sec: float
    end_sec: float
    label: str
    is_rest_suggested: bool = False
    override_mode: SectionOverrideMode = "auto"
    override_major: StyleMajor | None = None  # type: ignore[valid-type]
    override_subtype: StyleSubtype | None = None  # type: ignore[valid-type]
    override_tech: bool = False


class SystemInfoResponse(BaseModel):
    """Runtime capability & checkpoint inventory readout for GET /api/v4/info."""

    model_loaded: bool
    model_variant: Literal["v4-RC", "v4.3-RC", "v4.4-RC"] | None
    demucs_variant: Literal["D0", "D1"] | None
    demucs_available: bool
    calibration_loaded: bool
    device: str
    rosu_pp_available: bool
    max_upload_mb: int
    max_duration_sec: int
    dan_tiers: list[str]
    style_majors: list[str] = Field(default_factory=lambda: list(STYLE_MAJORS))
    style_subtypes_by_major: dict[str, list[str]] = Field(
        default_factory=lambda: {k: list(v) for k, v in STYLE_SUBTYPES_BY_MAJOR.items()}
    )
    supports_v43: bool = False
    supports_v44: bool = False
    critic_loaded: bool = False
    default_stem_quality: Literal["high", "fast"] = "fast"
    songformer_available: bool = False
    checkpoint_name: str | None = None
    available_checkpoints: list[str] = Field(default_factory=list)
    checkpoint_switching_enabled: bool = False


class TimingCandidateResponse(BaseModel):
    """Ranked ArrowVortex downbeat-anchored BPM/offset candidate."""

    bpm: float
    offset_ms: float
    score: float


class TimingResponse(BaseModel):
    """Response payload for POST /api/v4/timing/analyze."""

    audio_token: str
    filename: str
    duration_sec: float
    primary_bpm: float
    primary_offset_ms: float
    confidence: float
    is_variable_bpm: bool
    backend: TimingBackend
    candidates: list[TimingCandidateResponse]
    audio_format: str | None = None
    mp3_priming_ms: float | None = None
    sections: list[SectionPreviewItem] = Field(default_factory=list)
    waveform_peaks: list[float] = Field(default_factory=list)


class OsuTimingImportResponse(BaseModel):
    """Response payload for POST /api/v4/timing/import-osu (zero silent mutation)."""

    filename: str
    primary_bpm: float
    primary_offset_ms: float
    red_line_count: int
    title: str
    artist: str
    mp3_delay_warning: str | None = None
    phase_delta_ms: float | None = None
    suggested_aligned_offset_ms: float | None = None


class PreviewRedLine(BaseModel):
    """Compact uninherited redline entry for the 60fps 4K previewer."""

    time_ms: float
    beat_length_ms: float
    meter: int


class PreviewDataResponse(BaseModel):
    """Compact chart, waveform peak, NPS heatmap, and SongFormer section payload for preview-data."""

    duration_sec: float
    primary_bpm: float
    primary_offset_ms: float
    waveform_peaks: list[float]
    density_heatmap: list[float]
    red_lines: list[PreviewRedLine]
    notes: list[list[int]]
    sections: list[SectionPreviewItem] = Field(default_factory=list)


class EvalSummary(BaseModel):
    """8-dim Layer-A craft diagnostic summary (strict extra='forbid')."""

    model_config = ConfigDict(extra="forbid")

    prec_no_air: float
    recall_skeleton: float
    max_active_gap_beats: float
    accent_corr: float
    layer_consistency: float
    section_consistency: float
    pr_corr: float
    mechanical_loop_bars: int


class PostGenerationMetrics(BaseModel):
    """Measured post-generation chart metrics & optional calibrated badges."""

    measured_sunny_sr: float
    measured_osu_mania_sr: float | None
    note_count: int
    ln_count: int
    stub_ln_count: int
    primary_bpm: float
    primary_offset_ms: float
    eval_summary: EvalSummary
    eval_badges: dict[str, Literal["ok", "warn"]] | None
    note_vs_grid_median_ms: float | None = None
    note_vs_drum_attack_median_ms: float | None = None
    best_of_n_selected_idx: int | None = None
    best_of_n_scores: list[float] | None = None
    subbeat_accent_fidelity: float | None = None
    beat_gated_motif_consistency: float | None = None


class ErrorBody(BaseModel):
    """Structured error body inside ErrorEnvelope."""

    code: ErrorCode
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class ErrorEnvelope(BaseModel):
    """Consistent error JSON envelope emitted by all Studio API endpoints."""

    error: ErrorBody


class JobRecord(BaseModel):
    """Immutable snapshot of a generation job's lifecycle and measured results."""

    job_id: str
    audio_token: str
    filename: str
    difficulty: DanTarget | SunnySrTarget
    rc_ln_mode: RcLnMode
    status: JobStatus
    stage: JobStage
    created_at: datetime
    completed_at: datetime | None
    elapsed_sec: float | None
    measured_metrics: PostGenerationMetrics | None
    osz_url: str | None
    keysound_preview_url: str | None
    preview_data_url: str | None = None
    error: ErrorBody | None


class PaginationMeta(BaseModel):
    """Pagination metadata for GET /api/v4/jobs."""

    page: int
    page_size: int
    total_items: int
    total_pages: int


class JobListResponse(BaseModel):
    """Paginated session job list response."""

    items: list[JobRecord]
    pagination: PaginationMeta


__all__ = [
    "CreateGenerationJobInput",
    "DanTarget",
    "DanTier",
    "DifficultyTarget",
    "ErrorBody",
    "ErrorCode",
    "ErrorEnvelope",
    "EvalSummary",
    "IDEMPOTENCY_KEY_RE",
    "JobListResponse",
    "JobRecord",
    "JobStage",
    "JobStatus",
    "KeysoundMix",
    "ModelSwitchRequest",
    "OsuTimingImportResponse",
    "PaginationMeta",
    "PostGenerationMetrics",
    "PreviewDataResponse",
    "PreviewRedLine",
    "RcLnMode",
    "RepeatCoherence",
    "SectionOverrideMode",
    "SectionPreviewItem",
    "SectionStyleOverride",
    "StemQuality",
    "StyleMajor",
    "StyleSubtype",
    "SunnySrTarget",
    "SystemInfoResponse",
    "TimingBackend",
    "TimingCandidateResponse",
    "TimingResponse",
    "validate_idempotency_key",
]
