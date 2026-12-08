"""Canonical Parquet schemas, shared vocabularies, and metadata dataclasses for Liquid-Mania v4.

Pure stdlib at module import time (PyArrow schemas constructed lazily in helper functions);
zero torch, beat_this, ncps, liquid_mania.data, or liquid_mania.protocol imports.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

# Single Source of Truth consumed verbatim by eval-and-grpo, liquid-v4-model, and studio-inference:
DAN_TIERS: tuple[str, ...] = (
    "1st",
    "2nd",
    "3rd",
    "4th",
    "5th",
    "6th",
    "7th",
    "8th",
    "9th",
    "10th",
    "alpha",
    "beta",
    "gamma",
    "delta",
    "epsilon",
    "zeta",
    "eta",
    "tachyon",
)

STYLE_TAGS: tuple[str, ...] = (
    "tech",
    "stream",
    "jumpstream",
    "handstream",
    "chordjack",
    "speed",
    "stamina",
    "broken",
    "minijack",
    "polystream",
    "pitch_relevant",
)

# Liquid-Mania v4.3 MMA-native hierarchical style taxonomy (SPEC-v4_3 §2.1):
# 3 strictly mutually exclusive majors, 8 valid child subtypes, 1 independent tech flag,
# plus section-only special modes ("auto", "rest").
STYLE_MAJORS: tuple[str, ...] = ("stream", "chordstream", "jacks")

STYLE_SUBTYPES_BY_MAJOR: dict[str, tuple[str, ...]] = {
    "stream": ("rolls", "minitrills"),
    "chordstream": ("jumpstream", "handstream", "jumptrill"),
    "jacks": ("chordjacks", "minijacks", "longjacks"),
}

STYLE_SUBTYPES: tuple[str, ...] = (
    "rolls",
    "minitrills",
    "jumpstream",
    "handstream",
    "jumptrill",
    "chordjacks",
    "minijacks",
    "longjacks",
)

SECTION_SPECIAL_MODES: tuple[str, ...] = ("auto", "rest")

StyleMajor = Literal["stream", "chordstream", "jacks"]
StyleSubtype = Literal[
    "rolls",
    "minitrills",
    "jumpstream",
    "handstream",
    "jumptrill",
    "chordjacks",
    "minijacks",
    "longjacks",
]
SectionMode = Literal["auto", "rest", "style"]


@dataclass(frozen=True)
class StyleCondition:
    """Validated v4.3 hierarchical style selection: optional major, optional child subtype, independent tech."""

    major: StyleMajor | None = None
    subtype: StyleSubtype | None = None
    tech: bool = False

    def __post_init__(self) -> None:
        if self.major is not None and self.major not in STYLE_MAJORS:
            raise ValueError(f"Invalid style_major {self.major!r}; expected one of {STYLE_MAJORS} or None")
        if self.subtype is not None:
            if self.major is None:
                raise ValueError(f"style_subtype {self.subtype!r} requires a non-None style_major")
            allowed = STYLE_SUBTYPES_BY_MAJOR[self.major]
            if self.subtype not in allowed:
                raise ValueError(
                    f"style_subtype {self.subtype!r} is not valid for style_major {self.major!r}; expected one of {allowed}"
                )
        if not isinstance(self.tech, bool):
            raise ValueError(f"style_tech must be bool, got {type(self.tech).__name__}")

    @property
    def is_auto(self) -> bool:
        return self.major is None and self.subtype is None and not self.tech

    def to_label_str(self) -> str:
        if self.is_auto:
            return "auto"
        parts: list[str] = []
        if self.major is not None:
            parts.append(f"{self.major}/{self.subtype}" if self.subtype is not None else self.major)
        if self.tech:
            parts.append("tech")
        return " + ".join(parts)


def validate_style_condition(
    major: str | None = None,
    subtype: str | None = None,
    tech: bool = False,
) -> StyleCondition:
    """Normalize and strictly validate a v4.3 hierarchical style condition."""
    norm_major = major.strip().lower() if isinstance(major, str) and major.strip() else None
    norm_sub = subtype.strip().lower() if isinstance(subtype, str) and subtype.strip() else None
    return StyleCondition(
        major=norm_major,  # type: ignore[arg-type]
        subtype=norm_sub,  # type: ignore[arg-type]
        tech=bool(tech),
    )

STEM_ORDER: tuple[str, ...] = ("mix", "drums", "bass", "vocals", "other")

# Single Source of Truth for tier priority across intra-Realm dedup, Step-3 rate collapse, and ablation_subset_2k:
SOURCE_TIER_PRIORITY: tuple[str, ...] = (
    "dan_single",
    "tech_pack",
    "tournament",
    "ranked",
    "loved",
    "approved",
    "qualified",
    "graveyard",
    "unsubmitted",
)

SPLITS: tuple[str, ...] = ("train", "val", "benchmark_holdout")

CHART_MODES_V4: tuple[str, ...] = ("PURE_RC", "DECO_LN", "HYBRID", "FULL_LN")

SourceTier = Literal[
    "dan_single",
    "tech_pack",
    "tournament",
    "ranked",
    "loved",
    "approved",
    "qualified",
    "graveyard",
    "unsubmitted",
]
SplitName = Literal["train", "val", "benchmark_holdout"]
ChartModeV4 = Literal["PURE_RC", "DECO_LN", "HYBRID", "FULL_LN"]


@dataclass(frozen=True)
class CanonicalSongMeta:
    """1:1 song record in songs.parquet (sole owner of local audio path resolution)."""

    audio_sha256: str
    source_root: Literal["lazer", "extra_blobs"]
    local_blob_relpath: str
    duration_sec: float


@dataclass(frozen=True)
class CanonicalChartMeta:
    """100% Colab-portable chart metadata record in charts.parquet (zero local file paths)."""

    chart_id: str
    audio_sha256: str
    cluster_id: str
    pattern_fp: str
    split: SplitName
    source_tier: SourceTier
    keycount: int
    duration_sec: float
    note_count: int
    grouped_rows_1ms: int
    ln_ratio: float
    overall_difficulty: float
    hp_drain_rate: float
    preview_time_ms: int
    audio_filename: str
    general_sample_set: str
    has_nontrivial_hitsounds: bool
    title: str
    title_unicode: str
    artist: str
    artist_unicode: str
    creator: str
    version: str
    beatmap_id: int | None
    beatmapset_id: int | None
    source_origin: Literal["lazer", "exports_osz"]


def songs_pa_schema() -> Any:
    """Return exact PyArrow schema for songs.parquet."""
    import pyarrow as pa

    return pa.schema(
        [
            pa.field("audio_sha256", pa.string(), nullable=False),
            pa.field("source_root", pa.string(), nullable=False),
            pa.field("local_blob_relpath", pa.string(), nullable=False),
            pa.field("duration_sec", pa.float64(), nullable=False),
        ]
    )


def charts_pa_schema() -> Any:
    """Return exact PyArrow schema for charts.parquet."""
    import pyarrow as pa

    return pa.schema(
        [
            pa.field("chart_id", pa.string(), nullable=False),
            pa.field("audio_sha256", pa.string(), nullable=False),
            pa.field("cluster_id", pa.string(), nullable=False),
            pa.field("pattern_fp", pa.string(), nullable=False),
            pa.field("split", pa.string(), nullable=False),
            pa.field("source_tier", pa.string(), nullable=False),
            pa.field("keycount", pa.uint8(), nullable=False),
            pa.field("duration_sec", pa.float64(), nullable=False),
            pa.field("note_count", pa.int32(), nullable=False),
            pa.field("grouped_rows_1ms", pa.int32(), nullable=False),
            pa.field("ln_ratio", pa.float32(), nullable=False),
            pa.field("overall_difficulty", pa.float32(), nullable=False),
            pa.field("hp_drain_rate", pa.float32(), nullable=False),
            pa.field("preview_time_ms", pa.int32(), nullable=False),
            pa.field("audio_filename", pa.string(), nullable=False),
            pa.field("general_sample_set", pa.string(), nullable=False),
            pa.field("has_nontrivial_hitsounds", pa.bool_(), nullable=False),
            pa.field("title", pa.string(), nullable=False),
            pa.field("title_unicode", pa.string(), nullable=False),
            pa.field("artist", pa.string(), nullable=False),
            pa.field("artist_unicode", pa.string(), nullable=False),
            pa.field("creator", pa.string(), nullable=False),
            pa.field("version", pa.string(), nullable=False),
            pa.field("beatmap_id", pa.int64(), nullable=True),
            pa.field("beatmapset_id", pa.int64(), nullable=True),
            pa.field("source_origin", pa.string(), nullable=False),
        ]
    )


def events_pa_schema() -> Any:
    """Return exact PyArrow schema for split-partitioned events_{split}.parquet."""
    import pyarrow as pa

    return pa.schema(
        [
            pa.field("chart_id", pa.string(), nullable=False),
            pa.field("start_time_ms", pa.float64(), nullable=False),
            pa.field("end_time_ms", pa.float64(), nullable=False),
            pa.field("lane", pa.uint8(), nullable=False),
            pa.field("is_ln", pa.bool_(), nullable=False),
            pa.field("hitsound", pa.uint8(), nullable=False),
            pa.field("normal_set", pa.uint8(), nullable=False),
            pa.field("addition_set", pa.uint8(), nullable=False),
            pa.field("sample_index", pa.uint16(), nullable=False),
            pa.field("volume", pa.uint8(), nullable=False),
            pa.field("filename", pa.string(), nullable=True),
        ]
    )


def timing_points_pa_schema() -> Any:
    """Return exact PyArrow schema for timing_points.parquet."""
    import pyarrow as pa

    return pa.schema(
        [
            pa.field("chart_id", pa.string(), nullable=False),
            pa.field("tp_order", pa.uint32(), nullable=False),
            pa.field("time_ms", pa.float64(), nullable=False),
            pa.field("beat_length_ms", pa.float64(), nullable=False),
            pa.field("meter", pa.uint8(), nullable=False),
            pa.field("sample_set", pa.uint8(), nullable=False),
            pa.field("sample_index", pa.uint16(), nullable=False),
            pa.field("volume", pa.uint8(), nullable=False),
            pa.field("uninherited", pa.bool_(), nullable=False),
            pa.field("effects", pa.uint8(), nullable=False),
        ]
    )


def sidecar_pa_schema() -> Any:
    """Return exact PyArrow schema for sidecar_v4.parquet."""
    import pyarrow as pa

    return pa.schema(
        [
            pa.field("chart_id", pa.string(), nullable=False),
            pa.field("sunny_sr", pa.float32(), nullable=False),
            pa.field("sunny_sr_rates", pa.list_(pa.float32()), nullable=False),
            pa.field("dan_tier", pa.string(), nullable=True),
            pa.field("is_vibro_spam", pa.bool_(), nullable=False),
            pa.field("ln_median_beats", pa.float32(), nullable=False),
            pa.field("ln_stub_frac_095", pa.float32(), nullable=False),
            pa.field("chart_mode_v4", pa.string(), nullable=False),
            pa.field("tags", pa.list_(pa.string()), nullable=False),
        ]
    )


def audio_index_pa_schema() -> Any:
    """Return exact PyArrow schema for audio_index.parquet."""
    import pyarrow as pa

    return pa.schema(
        [
            pa.field("audio_sha256", pa.string(), nullable=False),
            pa.field("shard_name", pa.string(), nullable=False),
            pa.field("offset_bytes", pa.int64(), nullable=False),
            pa.field("size_bytes", pa.int64(), nullable=False),
            pa.field("codec", pa.string(), nullable=False),
        ]
    )


def demucs_index_pa_schema() -> Any:
    """Return exact PyArrow schema for demucs_index.parquet."""
    import pyarrow as pa

    return pa.schema(
        [
            pa.field("audio_sha256", pa.string(), nullable=False),
            pa.field("stem_name", pa.string(), nullable=False),
            pa.field("shard_name", pa.string(), nullable=False),
            pa.field("offset_bytes", pa.int64(), nullable=False),
            pa.field("size_bytes", pa.int64(), nullable=False),
            pa.field("codec", pa.string(), nullable=False),
        ]
    )


def ablation_subset_pa_schema() -> Any:
    """Return exact PyArrow schema for ablation_subset_2k.parquet."""
    import pyarrow as pa

    return pa.schema(
        [
            pa.field("chart_id", pa.string(), nullable=False),
            pa.field("audio_sha256", pa.string(), nullable=False),
            pa.field("cluster_id", pa.string(), nullable=False),
            pa.field("source_tier", pa.string(), nullable=False),
            pa.field("primary_stratum", pa.string(), nullable=False),
        ]
    )


def mma_patterns_v43_pa_schema() -> Any:
    """Return exact PyArrow schema for mma_patterns_v4_3.parquet (rice-equivalent MMA native patterns)."""
    import pyarrow as pa

    return pa.schema(
        [
            pa.field("chart_id", pa.string(), nullable=False),
            pa.field("ok", pa.bool_(), nullable=False),
            pa.field("raw_category", pa.string(), nullable=True),
            pa.field("rc_category", pa.string(), nullable=True),
            pa.field("rc_major", pa.string(), nullable=True),
            pa.field("rc_subtype", pa.string(), nullable=True),
            pa.field("rc_mixed", pa.bool_(), nullable=False),
            pa.field("rc_important_clusters_json", pa.string(), nullable=True),
            pa.field("had_ln", pa.bool_(), nullable=False),
            pa.field("deduped_notes", pa.int32(), nullable=False),
            pa.field("error", pa.string(), nullable=True),
        ]
    )
