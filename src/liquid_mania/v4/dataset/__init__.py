"""Wave 1B Canonical Dataset package — Step-1 torch-free public exports."""

from __future__ import annotations

from liquid_mania.v4.dataset.dedup import (
    HoldoutEntry,
    HoldoutManifest,
    assign_splits_and_collapse_rates,
    audit_zero_leak,
    compute_rate_invariant_pattern_fps,
    detect_tournament_trait,
    extract_rate_factor,
    load_holdout_manifest,
    strip_rate_and_normalize,
)
from liquid_mania.v4.dataset.osu_lossless import (
    LosslessNote,
    LosslessOsuChart,
    LosslessTimingPoint,
    OsuParseError,
    compute_grouped_rows_1ms,
    compute_has_nontrivial_hitsounds,
    parse_osu_lossless,
    sanitize_notes_for_sunny,
    serialize_osu_lossless,
)
from liquid_mania.v4.dataset.schema import (
    CHART_MODES_V4,
    DAN_TIERS,
    SOURCE_TIER_PRIORITY,
    SPLITS,
    STEM_ORDER,
    STYLE_TAGS,
    CanonicalChartMeta,
    CanonicalSongMeta,
)

__all__ = [
    "CHART_MODES_V4",
    "CanonicalChartMeta",
    "CanonicalSongMeta",
    "DAN_TIERS",
    "HoldoutEntry",
    "HoldoutManifest",
    "LosslessNote",
    "LosslessOsuChart",
    "LosslessTimingPoint",
    "OsuParseError",
    "SOURCE_TIER_PRIORITY",
    "SPLITS",
    "STEM_ORDER",
    "STYLE_TAGS",
    "assign_splits_and_collapse_rates",
    "audit_zero_leak",
    "compute_grouped_rows_1ms",
    "compute_has_nontrivial_hitsounds",
    "compute_rate_invariant_pattern_fps",
    "detect_tournament_trait",
    "extract_rate_factor",
    "load_holdout_manifest",
    "parse_osu_lossless",
    "sanitize_notes_for_sunny",
    "serialize_osu_lossless",
    "strip_rate_and_normalize",
]
