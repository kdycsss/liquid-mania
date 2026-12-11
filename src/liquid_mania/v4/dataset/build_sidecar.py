"""Audio-free Sidecar v4 & stratified ablation_subset_2k.parquet builder for Liquid-Mania v4.

Streams canonical events_{split}.parquet in <=1,000-chart batches, computes pinned od=8.0
Sunny Rebirth 6-rate curves, unified _RedlineGrid DECO_LN/dominant_bpm/polystream geometry,
headless Node.js MMA/Etterna metrics (with proportional timeout & binary-split fallback),
4-layer Vibro clearing, priority-outer Dan-Title override, all 10 audio-free STYLE_TAGS,
and deterministic 1-row-per-cluster stratified ablation_subset_2k.parquet.
"""

from __future__ import annotations

import argparse
import bisect
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Iterator, Mapping, Sequence
import uuid

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from liquid_mania.v4.dataset.dedup import extract_rate_factor
from liquid_mania.v4.dataset.osu_lossless import (
    LosslessNote,
    LosslessOsuChart,
    LosslessTimingPoint,
    sanitize_notes_for_sunny,
    serialize_osu_lossless,
)
from liquid_mania.v4.dataset.schema import (
    DAN_TIERS,
    SOURCE_TIER_PRIORITY,
    SPLITS,
    STYLE_MAJORS,
    STYLE_SUBTYPES_BY_MAJOR,
    STYLE_TAGS,
    StyleCondition,
    ablation_subset_pa_schema,
    sidecar_pa_schema,
)

SUNNY_RATE_ANCHORS: tuple[float, ...] = (0.88, 0.94, 1.00, 1.06, 1.12, 1.18)
_STUB_HIST_EDGES: tuple[float, ...] = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 1.01)
_TIER_RANK: dict[str, int] = {t: idx for idx, t in enumerate(SOURCE_TIER_PRIORITY)}

# Dynamically construct Dan-Title priority-outer regexes strictly from schema.DAN_TIERS
_ORDINAL_TIERS: tuple[str, ...] = tuple(t for t in DAN_TIERS if t[0].isdigit())
_NAMED_TIERS: tuple[str, ...] = tuple(t for t in DAN_TIERS if not t[0].isdigit())
_ORD_ALT = "|".join(re.escape(t) for t in _ORDINAL_TIERS)
_NAMED_ALT = "|".join(re.escape(t) for t in _NAMED_TIERS)

_DAN_PASS1_NAMED_RE = re.compile(rf"(?i)\b({_NAMED_ALT})\b")
_DAN_PASS1_ORD_EXPLICIT_RE = re.compile(
    rf"(?i)(?:\b({_ORD_ALT})\s*dan\b|\breform\s*[~:\-]+\s*(?:extra[\s\-]*)?({_ORD_ALT})\b)"
)
_DAN_PASS2_BARE_ORD_RE = re.compile(
    rf"(?i)\b({_ORD_ALT})\b(?!(?:\s*(?:song|track|map|stage|part|section|chart|mix|ver|edition)))"
)

# Precomputed beat-fraction grids for "polystream" non-duple detection
_DUPLE_8 = tuple(k / 8.0 for k in range(9))
_DUPLE_16 = tuple(k / 16.0 for k in range(17))
_NON_DUPLE = tuple(sorted({k / float(d) for d in (3, 5, 6, 7, 12) for k in range(1, d)}))

_DEFAULT_MMA_BRIDGE = Path(__file__).resolve().parents[4] / "tools" / "mma_bridge" / "analyze_batch.mjs"


class _RedlineGrid:
    """Unified uninherited redline grid matching BeatGrid.from_timing_points (bl >= 30.0 ms)."""

    def __init__(self, timing_points: Sequence[LosslessTimingPoint]) -> None:
        valid = [
            (tp.time_ms, tp.tp_order, tp.beat_length_ms)
            for tp in timing_points
            if tp.uninherited
            and math.isfinite(tp.time_ms)
            and math.isfinite(tp.beat_length_ms)
            and tp.beat_length_ms >= 30.0
        ]
        if not valid:
            self.times = [0.0]
            self.bls = [500.0]
            self.cum_beats = [0.0]
            return

        valid.sort(key=lambda x: (x[0], x[1]))
        dedup: list[tuple[float, float]] = []
        for t, _order, bl in valid:
            if dedup and dedup[-1][0] == t:
                dedup[-1] = (t, bl)
            else:
                dedup.append((t, bl))

        self.times = [t for t, _ in dedup]
        self.bls = [bl for _, bl in dedup]
        cum = [0.0]
        for i in range(1, len(dedup)):
            cum.append(cum[-1] + (self.times[i] - self.times[i - 1]) / self.bls[i - 1])
        self.cum_beats = cum

    def ms_to_beat(self, t_ms: float) -> float:
        if t_ms < self.times[0]:
            return (t_ms - self.times[0]) / self.bls[0]
        idx = bisect.bisect_right(self.times, t_ms) - 1
        return self.cum_beats[idx] + (t_ms - self.times[idx]) / self.bls[idx]

    def beat_length_at(self, t_ms: float) -> float:
        if t_ms < self.times[0]:
            return self.bls[0]
        idx = bisect.bisect_right(self.times, t_ms) - 1
        return self.bls[idx]

    def dominant_bpm(self, first_note_ms: float | None, last_note_ms: float | None, duration_sec: float) -> float:
        if len(self.times) == 1:
            return 60000.0 / self.bls[0]
        if first_note_ms is None or last_note_ms is None:
            return 60000.0 / self.bls[0]

        span_lo = max(0.0, float(first_note_ms))
        span_hi = min(float(duration_sec) * 1000.0, float(last_note_ms))
        if span_hi <= span_lo:
            return 60000.0 / self.bls[0]

        weights: dict[float, float] = {}
        n_seg = len(self.times)
        for i in range(n_seg):
            seg_lo = -math.inf if i == 0 else self.times[i]
            seg_hi = math.inf if i == n_seg - 1 else self.times[i + 1]
            ov = min(seg_hi, span_hi) - max(seg_lo, span_lo)
            if ov > 0.0:
                bpm_key = round(60000.0 / self.bls[i], 2)
                weights[bpm_key] = weights.get(bpm_key, 0.0) + ov

        if not weights:
            return 60000.0 / self.bls[0]
        return float(max(weights.items(), key=lambda kv: (kv[1], kv[0]))[0])


def discretize_rc_dan_numeric(rc_dan_numeric: float | None) -> str | None:
    """Half-up integer discretization of MMA rc_dan_numeric into DAN_TIERS."""
    if rc_dan_numeric is None:
        return None
    try:
        val = float(rc_dan_numeric)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val):
        return None
    tier_int = int(math.floor(val + 0.5))
    if tier_int < 1:
        return None
    if tier_int >= 18:
        return "tachyon"
    return DAN_TIERS[tier_int - 1]


def extract_dan_title_override(source_tier: str, title: str, version: str) -> str | None:
    """Strict priority-outer Dan-Title override gated to source_tier == 'dan_single' at ~1.0x rate."""
    if source_tier != "dan_single":
        return None
    rate, has_rate_tag = extract_rate_factor(title, version)
    if has_rate_tag and abs(rate - 1.0) > 0.02:
        return None

    # Pass 1: High-priority named tiers (alpha..tachyon) or explicit "<ord> dan" / "reform ~ <ord>"
    for text in (version or "", title or ""):
        m_named = _DAN_PASS1_NAMED_RE.search(text)
        if m_named:
            return m_named.group(1).lower()
        m_exp = _DAN_PASS1_ORD_EXPLICIT_RE.search(text)
        if m_exp:
            return (m_exp.group(1) or m_exp.group(2)).lower()

    # Pass 2: Bare ordinals ONLY if Pass 1 found nothing (excluding track-slot nouns like "1st Song")
    for text in (version or "", title or ""):
        m_ord = _DAN_PASS2_BARE_ORD_RE.search(text)
        if m_ord:
            return m_ord.group(1).lower()

    return None


def compute_ln_geometry_and_mode(
    notes: Sequence[LosslessNote],
    grid: _RedlineGrid,
    *,
    deco_ln_max_stub_frac: float = 0.20,
) -> tuple[float, float, str]:
    """Compute `(ln_median_beats, ln_stub_frac_095, chart_mode_v4)` via unified _RedlineGrid."""
    total_notes = len(notes)
    ln_durs = [
        grid.ms_to_beat(n.end_time_ms) - grid.ms_to_beat(n.start_time_ms)
        for n in notes
        if n.is_ln and n.end_time_ms > n.start_time_ms
    ]
    ln_count = len(ln_durs)
    ln_ratio = float(ln_count) / float(max(1, total_notes))
    if ln_count == 0:
        return 0.0, 0.0, "PURE_RC"

    arr = np.asarray(ln_durs, dtype=np.float64)
    ln_median_beats = float(np.median(arr))
    ln_stub_frac_095 = float(np.sum(arr < 0.95)) / float(ln_count)

    if ln_ratio <= 0.10:
        mode = "DECO_LN"
    elif ln_ratio >= 0.45:
        mode = "FULL_LN"
    else:
        mode = "HYBRID"
    return ln_median_beats, ln_stub_frac_095, mode


def compute_non_duple_row_fraction(notes: Sequence[LosslessNote], grid: _RedlineGrid) -> float:
    """Anchor-grouped <= 1.0 ms non-duple (1/3, 1/5, 1/6, 1/7, 1/12) beat-row fraction."""
    if not notes:
        return 0.0
    times = sorted(n.start_time_ms for n in notes)
    anchors = [times[0]]
    cur = times[0]
    for t in times[1:]:
        if (t - cur) > 1.0:
            anchors.append(t)
            cur = t

    non_duple = 0
    for t in anchors:
        bl = grid.beat_length_at(t)
        frac = grid.ms_to_beat(t) % 1.0
        tol_beats = min(0.015, 6.0 / bl)
        d8 = min(abs(frac - g) for g in _DUPLE_8)
        if d8 <= tol_beats:
            continue
        d_nd = min(abs(frac - g) for g in _NON_DUPLE)
        if d_nd > tol_beats:
            continue
        d16 = min(abs(frac - g) for g in _DUPLE_16)
        if d_nd < d16 and d16 > min(0.008, tol_beats):
            non_duple += 1

    return float(non_duple) / float(max(1, len(anchors)))


def _safe_float_map(mapping: Any, key: str) -> float:
    if not isinstance(mapping, Mapping):
        return 0.0
    v = mapping.get(key)
    if v is None:
        return 0.0
    try:
        f = float(v)
    except (TypeError, ValueError):
        return 0.0
    return f if math.isfinite(f) else 0.0


_ETT_REL_PATTERN_SKILLS: tuple[str, ...] = (
    "Stream",
    "Jumpstream",
    "Handstream",
    "JackSpeed",
    "Chordjack",
    "Technical",
)
# Train-split RC corpus baselines (mean, std) for Etterna relative (skill - Overall) and MMA subtype_20d.
# Centering by corpus baseline before exponential softmax prevents high-baseline buckets
# (e.g. Jumpstream mean=0.319) from drowning sharp minority styles (e.g. Minijacks mean=0.084, JackSpeed rel=-10.63).
_ETT_REL_BASELINE: dict[str, tuple[float, float]] = {
    "Stream": (-6.539, 4.789),
    "Jumpstream": (-4.865, 4.015),
    "Handstream": (-7.640, 4.878),
    "JackSpeed": (-10.629, 3.329),
    "Chordjack": (-5.150, 4.179),
    "Technical": (-4.216, 3.997),
    "Stamina": (-1.401, 0.897),
}
_MMA_SUBTYPE_BASELINE: dict[str, tuple[float, float]] = {
    "Jumpstream": (0.3189, 0.2987),
    "Handstream": (0.0662, 0.1298),
    "Chordjacks": (0.2220, 0.2440),
    "Minijacks": (0.0840, 0.1057),
    "Minitrills": (0.0518, 0.1057),
    "Rolls": (0.0330, 0.0867),
    "Trills": (0.0099, 0.0240),
    "Split Trill": (0.0209, 0.0467),
    "Jumptrill": (0.0447, 0.0799),
}
_MMA_SUBTYPE_Z_KEYS: tuple[str, ...] = tuple(_MMA_SUBTYPE_BASELINE.keys())


def _z_exp_softmax(
    raw: Mapping[str, float],
    keys: Sequence[str],
    baselines: Mapping[str, tuple[float, float]],
    *,
    tau: float,
) -> tuple[dict[str, float], dict[str, float]]:
    """Baseline Z-score standardization followed by temperature Softmax ``softmax((z - max(z)) / tau)``."""
    if not raw:
        return {}, {}
    zs: dict[str, float] = {}
    for k in keys:
        mu, sd = baselines[k]
        zs[k] = (float(raw.get(k, 0.0)) - mu) / max(sd, 1e-6)
    mx = max(zs.values())
    inv_tau = 1.0 / max(float(tau), 1e-6)
    exps = {k: math.exp(max(-60.0, (zs[k] - mx) * inv_tau)) for k in keys}
    denom = sum(exps.values())
    if denom <= 0.0 or not math.isfinite(denom):
        return zs, {k: 0.0 for k in keys}
    return zs, {k: exps[k] / denom for k in keys}


def derive_audio_free_style_tags(
    *,
    source_tier: str,
    duration_sec: float,
    dominant_bpm: float,
    non_duple_frac: float,
    mma_rec: Mapping[str, Any] | None,
    tau_ett: float = 0.65,
    tau_sub: float = 0.75,
) -> list[str]:
    """Deterministic Z-score + exponential-normalized derivation of all 10 audio-free STYLE_TAGS.

    1. Etterna skills are expressed relative to ``Overall`` (strictly shift-invariant across 1st..Tachyon),
       standardized by train-RC corpus baselines, and sharpened with temperature Softmax.
    2. MMA ``subtype_20d`` is similarly baseline Z-scored before exponential Softmax so high-baseline
       buckets (``Jumpstream``) never suppress genuine ``Minijacks``, ``Handstream``, or ``broken`` tech.
    """
    ok = bool(mma_rec and mma_rec.get("ok"))
    core_6d = (mma_rec.get("core_6d") if ok else None) if mma_rec else None
    sub_20d = (mma_rec.get("subtype_20d") if ok else None) if mma_rec else None
    ett_8d = (mma_rec.get("etterna_8d") if ok else None) if mma_rec else None

    has_ett = isinstance(ett_8d, Mapping) and _safe_float_map(ett_8d, "Overall") > 0.0
    ett_rel: dict[str, float] = {}
    if has_ett and isinstance(ett_8d, Mapping):
        ov = _safe_float_map(ett_8d, "Overall")
        ett_rel = {k: _safe_float_map(ett_8d, k) - ov for k in (*_ETT_REL_PATTERN_SKILLS, "Stamina")}

    z_ett, p_ett = _z_exp_softmax(ett_rel, _ETT_REL_PATTERN_SKILLS, _ETT_REL_BASELINE, tau=tau_ett) if has_ett else ({}, {})

    has_sub = isinstance(sub_20d, Mapping) and any(_safe_float_map(sub_20d, k) > 0.0 for k in _MMA_SUBTYPE_Z_KEYS)
    sub_vals = {k: _safe_float_map(sub_20d, k) for k in _MMA_SUBTYPE_Z_KEYS} if has_sub else {}
    z_sub, p_sub = _z_exp_softmax(sub_vals, _MMA_SUBTYPE_Z_KEYS, _MMA_SUBTYPE_BASELINE, tau=tau_sub) if has_sub else ({}, {})

    active: set[str] = set()

    # 1) tech: Etterna Technical at peak (>= Overall - 0.5) OR exponentially dominant OR tech subtypes / tech_pack
    tech_sub_p = (
        p_sub.get("Minitrills", 0.0)
        + p_sub.get("Rolls", 0.0)
        + p_sub.get("Split Trill", 0.0)
        + p_sub.get("Trills", 0.0)
    )
    z_tech = z_ett.get("Technical", -9.0)
    if (
        (has_ett and ett_rel.get("Technical", -99.0) >= -0.50)
        or (p_ett.get("Technical", 0.0) >= 0.24 and z_tech >= 0.35)
        or (tech_sub_p >= 0.32 and z_tech >= 0.10)
        or (source_tier == "tech_pack" and ((not has_ett) or z_tech >= 0.0))
    ):
        active.add("tech")

    # 2) Core 4K pattern families (Z-score + exponential Softmax sharpened)
    if (p_ett.get("Stream", 0.0) >= 0.26 and z_ett.get("Stream", -9.0) >= 0.45) or _safe_float_map(core_6d, "Stream") >= 0.40:
        active.add("stream")
    if (p_ett.get("Jumpstream", 0.0) >= 0.28 and z_ett.get("Jumpstream", -9.0) >= 0.55) or (
        p_sub.get("Jumpstream", 0.0) >= 0.30 and z_sub.get("Jumpstream", -9.0) >= 0.65
    ) or ((not has_ett) and _safe_float_map(sub_20d, "Jumpstream") >= 0.25):
        active.add("jumpstream")
    if (p_ett.get("Handstream", 0.0) >= 0.26 and z_ett.get("Handstream", -9.0) >= 0.55) or (
        p_sub.get("Handstream", 0.0) >= 0.24 and z_sub.get("Handstream", -9.0) >= 0.65
    ):
        active.add("handstream")
    if (p_ett.get("Chordjack", 0.0) >= 0.28 and z_ett.get("Chordjack", -9.0) >= 0.50) or (
        p_sub.get("Chordjacks", 0.0) >= 0.28 and z_sub.get("Chordjacks", -9.0) >= 0.60
    ):
        active.add("chordjack")

    # 3) minijack: baseline-centered Minijacks / JackSpeed (never crushed by Jumpstream!)
    raw_mj = _safe_float_map(sub_20d, "Minijacks")
    if (p_sub.get("Minijacks", 0.0) >= 0.20 and z_sub.get("Minijacks", -9.0) >= 0.50) or (
        raw_mj >= 0.135 and (z_ett.get("JackSpeed", -9.0) >= 0.25 or raw_mj >= 0.18)
    ):
        active.add("minijack")

    # 4) broken: exponentially dominant Split Trill / Jumptrill coordination
    if (p_sub.get("Split Trill", 0.0) + p_sub.get("Jumptrill", 0.0) >= 0.32) and (
        max(z_sub.get("Split Trill", -9.0), z_sub.get("Jumptrill", -9.0)) >= 0.90
    ):
        active.add("broken")

    # 5) speed: genuinely fast BPM (>= 205) AND stream/JS/HS-dominant (non-chordjack)
    if (
        dominant_bpm >= 205.0
        and max(z_ett.get("Stream", -9.0), z_ett.get("Jumpstream", -9.0), z_ett.get("Handstream", -9.0)) >= 0.40
        and "chordjack" not in active
    ):
        active.add("speed")

    # 6) stamina: genuinely long endurance charts (>= 180s AND above-average relative stamina)
    if has_ett and duration_sec >= 180.0:
        mu_st, sd_st = _ETT_REL_BASELINE["Stamina"]
        z_stam = (ett_rel["Stamina"] - mu_st) / sd_st
        if z_stam >= 0.35:
            active.add("stamina")

    # 7) polystream: genuine non-duple (1/3, 1/6, 1/5, 1/12) rhythm prominence
    if non_duple_frac >= 0.15:
        active.add("polystream")

    # Fallback: guarantee balanced charts still receive their single strongest Z-score pattern tag
    if not active and z_ett:
        best_ett = max(_ETT_REL_PATTERN_SKILLS, key=lambda k: z_ett[k])
        fallback_map = {
            "Stream": "stream",
            "Jumpstream": "jumpstream",
            "Handstream": "handstream",
            "JackSpeed": "minijack",
            "Chordjack": "chordjack",
            "Technical": "tech",
        }
        active.add(fallback_map[best_ett])

    return [t for t in STYLE_TAGS if t in active]


_MMA_CATEGORY_TO_V43: dict[str, tuple[str, str | None]] = {
    "stream": ("stream", None),
    "trills": ("stream", None),
    "rolls": ("stream", "rolls"),
    "minitrills": ("stream", "minitrills"),
    "chordstream": ("chordstream", None),
    "jumpstream/handstream": ("chordstream", None),
    "jumpstream": ("chordstream", "jumpstream"),
    "handstream": ("chordstream", "handstream"),
    "jumptrill": ("chordstream", "jumptrill"),
    "split trill": ("chordstream", "jumptrill"),
    "jacks": ("jacks", None),
    "chordjacks": ("jacks", "chordjacks"),
    "gluts": ("jacks", "chordjacks"),
    "quadstream": ("jacks", "chordjacks"),
    "minijacks": ("jacks", "minijacks"),
    "longjacks": ("jacks", "longjacks"),
}

_MMA_SUBTYPE_BY_MAJOR_V43: dict[str, dict[str, str | None]] = {
    "stream": {
        "rolls": "rolls",
        "minitrills": "minitrills",
        "trills": None,
        "stream": None,
    },
    "chordstream": {
        "jumpstream": "jumpstream",
        "handstream": "handstream",
        "jumptrill": "jumptrill",
        "split trill": "jumptrill",
        "chordstream": None,
        "jumpstream/handstream": None,
    },
    "jacks": {
        "chordjacks": "chordjacks",
        "gluts": "chordjacks",
        "quadstream": "chordjacks",
        "minijacks": "minijacks",
        "longjacks": "longjacks",
        "jacks": None,
    },
}


def compute_etterna_z_tech(etterna_8d: Mapping[str, Any] | None) -> float | None:
    """Compute shift-invariant Etterna Technical relative Z-score (or None if Etterna unavailable)."""
    if not isinstance(etterna_8d, Mapping):
        return None
    ov = _safe_float_map(etterna_8d, "Overall")
    if ov <= 0.0:
        return None
    tech_rel = _safe_float_map(etterna_8d, "Technical") - ov
    mu, sd = _ETT_REL_BASELINE["Technical"]
    return (tech_rel - mu) / max(sd, 1e-6)


_V43_TECH_KW_RE = re.compile(
    r"(?:\btech\b|stream\s*tech|jack\s*tech|minijack\s*tech|burst\s*tech|dan[- ]?tech|\[tech\]|\(tech\))",
    re.IGNORECASE,
)
_V43_TECH_FP_RE = re.compile(
    r"techno|technorch|hitech|hi-tech|biotech|pyrotech|cybrotech",
    re.IGNORECASE,
)
_V43_MJ_KW_RE = re.compile(r"mini\s*[- ]?jack|light\s+jack", re.IGNORECASE)


def derive_v43_hierarchical_style_with_reason(
    *,
    rc_major: str | None = None,
    rc_subtype: str | None = None,
    rc_mixed: bool = False,
    rc_important_clusters: Sequence[Mapping[str, Any]] | None = None,
    rc_category: str | None = None,
    source_tier: str = "",
    etterna_8d: Mapping[str, Any] | None = None,
    subtype_20d: Mapping[str, Any] | None = None,
    title: str = "",
    version: str = "",
) -> tuple[StyleCondition, str]:
    """Derive v4.3 MMA-native hierarchical StyleCondition + provenance tag (SPEC-v4_3 §2.1, Gate G0 finalized).

    Returns ``(StyleCondition, tech_source)`` where ``tech_source`` is one of:
    ``"none"``, ``"mma_mixed"``, ``"jack_tech_pack_zett"``, or ``"kw_tech_zett"``.
    """
    cat_clean = str(rc_category or "").strip()
    cat_has_tech = False
    cat_base = ""
    if cat_clean and cat_clean.lower() != "uncategorised":
        tmp = cat_clean
        if tmp.lower().endswith(" tech"):
            cat_has_tech = True
            tmp = tmp[:-5].strip()
        if tmp.lower().endswith(" hybrid"):
            tmp = tmp[:-7].strip()
        cat_base = tmp.lower()

    major: str | None = None
    subtype: str | None = None

    raw_major = str(rc_major or "").strip().lower()
    raw_sub = str(rc_subtype or "").strip().lower()

    if raw_major in STYLE_MAJORS:
        major = raw_major
        sub_table = _MMA_SUBTYPE_BY_MAJOR_V43[major]
        if raw_sub:
            subtype = sub_table.get(raw_sub)
        elif cat_base in sub_table:
            subtype = sub_table[cat_base]
    elif cat_base in _MMA_CATEGORY_TO_V43:
        major, subtype = _MMA_CATEGORY_TO_V43[cat_base]
    else:
        return StyleCondition(), "none"

    # Minijack rescue (Gate G0 finalized): MMA's CORE_JACKS requires >=2-lane simultaneous jacks,
    # so 1K minijack-tech charts get drowned by background JS/Minitrills. Rescue explicit minijack
    # keyword charts (or non-jack charts with P90+ raw subtype_20d["Minijacks"] >= 0.22).
    tv = f"{title or ''} {version or ''}"
    raw_mj = _safe_float_map(subtype_20d, "Minijacks")
    if subtype != "minijacks":
        if tv.strip() and _V43_MJ_KW_RE.search(tv) and (major != "jacks" or raw_mj >= 0.12):
            major, subtype = "jacks", "minijacks"
        elif major != "jacks" and raw_mj >= 0.22:
            major, subtype = "jacks", "minijacks"

    # Primary tech anchor: MMA native primary-cluster Mixed (interval spread >= 5 ms)
    tech = bool(rc_mixed) or cat_has_tech
    tech_source = "mma_mixed" if tech else "none"

    # Supplement 1: jacks + tech_pack + z_tech >= 0.45
    z_tech = compute_etterna_z_tech(etterna_8d)
    if major == "jacks" and not tech and str(source_tier or "").strip().lower() == "tech_pack":
        if z_tech is not None and z_tech >= 0.45:
            tech = True
            tech_source = "jack_tech_pack_zett"

    # Supplement 2 (Gate G0 finalized): explicit mapper/contest Tech keyword + z_tech >= 0.45
    # Recovers 1/4-grid coordination Tech charts missed by MMA's interval-spread-only Mixed check.
    if not tech and tv.strip() and z_tech is not None and z_tech >= 0.45:
        tv_clean = _V43_TECH_FP_RE.sub(" ", tv)
        if _V43_TECH_KW_RE.search(tv_clean):
            tech = True
            tech_source = "kw_tech_zett"

    # Defensive guard against any unexpected subtype mismatch
    if subtype is not None and subtype not in STYLE_SUBTYPES_BY_MAJOR[major]:
        subtype = None

    return (
        StyleCondition(
            major=major,  # type: ignore[arg-type]
            subtype=subtype,  # type: ignore[arg-type]
            tech=tech,
        ),
        tech_source,
    )


def derive_v43_hierarchical_style(
    *,
    rc_major: str | None = None,
    rc_subtype: str | None = None,
    rc_mixed: bool = False,
    rc_important_clusters: Sequence[Mapping[str, Any]] | None = None,
    rc_category: str | None = None,
    source_tier: str = "",
    etterna_8d: Mapping[str, Any] | None = None,
    subtype_20d: Mapping[str, Any] | None = None,
    title: str = "",
    version: str = "",
) -> StyleCondition:
    """Derive v4.3 MMA-native hierarchical StyleCondition (SPEC-v4_3 §2.1)."""
    cond, _ = derive_v43_hierarchical_style_with_reason(
        rc_major=rc_major,
        rc_subtype=rc_subtype,
        rc_mixed=rc_mixed,
        rc_important_clusters=rc_important_clusters,
        rc_category=rc_category,
        source_tier=source_tier,
        etterna_8d=etterna_8d,
        subtype_20d=subtype_20d,
        title=title,
        version=version,
    )
    return cond


def _resolve_v44_tech_flag(
    *,
    major: str,
    has_mma_mixed: bool,
    source_tier: str = "",
    etterna_8d: Mapping[str, Any] | None = None,
    title: str = "",
    version: str = "",
    sunny_sr: float | None = None,
) -> tuple[bool, str]:
    """Purified v4.4 Tech derivation (SPEC-v4_4 Rev 5): rejects loose 3.0-5.0* Ranked non-tech maps.

    Returns ``(tech_bool, tech_source)`` while leaving ``major`` and ``subtype`` 100% untouched.
    """
    tier_l = str(source_tier or "").strip().lower()
    z_tech = compute_etterna_z_tech(etterna_8d)
    tv = f"{title or ''} {version or ''}"
    has_kw_tech = bool(tv.strip() and _V43_TECH_KW_RE.search(_V43_TECH_FP_RE.sub(" ", tv)))
    sr_val: float | None = None
    if sunny_sr is not None:
        try:
            f_sr = float(sunny_sr)
            if math.isfinite(f_sr):
                sr_val = f_sr
        except (TypeError, ValueError):
            sr_val = None

    tech = False
    tech_source = "none"

    if has_mma_mixed:
        sr_ok = (sr_val is None) or (sr_val >= 4.5) or (tier_l != "ranked")
        if tier_l in ("tech_pack", "tournament"):
            tech = True
            tech_source = "mma_mixed_tier"
        elif has_kw_tech:
            tech = True
            tech_source = "mma_mixed_kw"
        elif z_tech is not None and z_tech >= 0.35 and sr_ok:
            tech = True
            tech_source = "mma_mixed_zett"

    # Supplement 1: curated tech_pack + z_tech >= 0.45
    if not tech and tier_l == "tech_pack" and z_tech is not None and z_tech >= 0.45:
        tech = True
        tech_source = "jack_tech_pack_zett" if major == "jacks" else "tech_pack_zett"

    # Supplement 2: explicit mapper/contest Tech keyword (post FP-filter) + z_tech >= 0.45
    if not tech and has_kw_tech and z_tech is not None and z_tech >= 0.45:
        tech = True
        tech_source = "kw_tech_zett"

    return tech, tech_source


def derive_v44_hierarchical_style_with_reason(
    *,
    rc_major: str | None = None,
    rc_subtype: str | None = None,
    rc_mixed: bool = False,
    rc_important_clusters: Sequence[Mapping[str, Any]] | None = None,
    rc_category: str | None = None,
    source_tier: str = "",
    etterna_8d: Mapping[str, Any] | None = None,
    subtype_20d: Mapping[str, Any] | None = None,
    title: str = "",
    version: str = "",
    sunny_sr: float | None = None,
) -> tuple[StyleCondition, str]:
    """Derive v4.4 purified-Tech hierarchical StyleCondition (100% identical major/subtype to v4.3)."""
    cond_v43, _ = derive_v43_hierarchical_style_with_reason(
        rc_major=rc_major,
        rc_subtype=rc_subtype,
        rc_mixed=rc_mixed,
        rc_important_clusters=rc_important_clusters,
        rc_category=rc_category,
        source_tier=source_tier,
        etterna_8d=etterna_8d,
        subtype_20d=subtype_20d,
        title=title,
        version=version,
    )
    if cond_v43.major is None:
        return StyleCondition(), "none"

    cat_clean = str(rc_category or "").strip()
    cat_has_tech = bool(
        cat_clean and cat_clean.lower() != "uncategorised" and cat_clean.lower().endswith(" tech")
    )
    tech, tech_source = _resolve_v44_tech_flag(
        major=cond_v43.major,
        has_mma_mixed=(bool(rc_mixed) or cat_has_tech),
        source_tier=source_tier,
        etterna_8d=etterna_8d,
        title=title,
        version=version,
        sunny_sr=sunny_sr,
    )
    return (
        StyleCondition(
            major=cond_v43.major,
            subtype=cond_v43.subtype,
            tech=tech,
        ),
        tech_source,
    )


def derive_v44_hierarchical_style(
    *,
    rc_major: str | None = None,
    rc_subtype: str | None = None,
    rc_mixed: bool = False,
    rc_important_clusters: Sequence[Mapping[str, Any]] | None = None,
    rc_category: str | None = None,
    source_tier: str = "",
    etterna_8d: Mapping[str, Any] | None = None,
    subtype_20d: Mapping[str, Any] | None = None,
    title: str = "",
    version: str = "",
    sunny_sr: float | None = None,
) -> StyleCondition:
    """Derive v4.4 purified-Tech hierarchical StyleCondition (SPEC-v4_4 Rev 5)."""
    cond, _ = derive_v44_hierarchical_style_with_reason(
        rc_major=rc_major,
        rc_subtype=rc_subtype,
        rc_mixed=rc_mixed,
        rc_important_clusters=rc_important_clusters,
        rc_category=rc_category,
        source_tier=source_tier,
        etterna_8d=etterna_8d,
        subtype_20d=subtype_20d,
        title=title,
        version=version,
        sunny_sr=sunny_sr,
    )
    return cond


def _sidecar_v44_pa_schema() -> pa.Schema:
    """PyArrow schema for sidecar_v4_4.parquet (identical columns to sidecar_v4_3.parquet)."""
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
            pa.field("style_major", pa.string(), nullable=True),
            pa.field("style_subtype", pa.string(), nullable=True),
            pa.field("style_tech", pa.bool_(), nullable=False),
            pa.field("tech_source", pa.string(), nullable=False),
            pa.field("tags", pa.list_(pa.string()), nullable=False),
        ]
    )


def rebuild_v44_tech_sidecar(
    canonical_dir: Path | str,
    *,
    source_sidecar: str = "sidecar_v4_3.parquet",
    out_sidecar: str = "sidecar_v4_4.parquet",
) -> dict[str, Any]:
    """Fast (< 5s, zero Node/MMA) regeneration of purified sidecar_v4_4.parquet from existing canonical tables.

    Preserves ``style_major``, ``style_subtype``, SR, Dan, LN, and mode columns 100% identically
    while purifying ``style_tech`` using ``mma_raw_v4.parquet`` + ``charts.parquet`` (+ optional
    ``mma_patterns_v4_3.parquet`` when present).
    """
    cdir = Path(canonical_dir)
    src_path = cdir / source_sidecar
    charts_path = cdir / "charts.parquet"
    mma_raw_path = cdir / "mma_raw_v4.parquet"
    pat_path = cdir / "mma_patterns_v4_3.parquet"

    if not src_path.is_file():
        raise FileNotFoundError(f"Missing source sidecar parquet: {src_path}")
    if not charts_path.is_file():
        raise FileNotFoundError(f"Missing charts.parquet: {charts_path}")

    sc_tbl = pq.read_table(src_path)
    ch_names = set(pq.read_schema(charts_path).names)
    ch_cols = ["chart_id", *[c for c in ("source_tier", "title", "version") if c in ch_names]]
    ch_tbl = pq.read_table(charts_path, columns=ch_cols)
    charts_by_id: dict[str, dict[str, Any]] = {str(r["chart_id"]): r for r in ch_tbl.to_pylist()}

    ett_by_id: dict[str, dict[str, Any]] = {}
    if mma_raw_path.is_file():
        mr_names = set(pq.read_schema(mma_raw_path).names)
        if "chart_id" in mr_names and "etterna_8d_json" in mr_names:
            mr_tbl = pq.read_table(mma_raw_path, columns=["chart_id", "etterna_8d_json"])
            for row in mr_tbl.to_pylist():
                raw_j = row.get("etterna_8d_json")
                if isinstance(raw_j, str) and raw_j.strip():
                    try:
                        parsed = json.loads(raw_j)
                        if isinstance(parsed, dict):
                            ett_by_id[str(row["chart_id"])] = parsed
                    except json.JSONDecodeError:
                        pass

    pat_by_id: dict[str, dict[str, Any]] = {}
    if pat_path.is_file():
        pt_tbl = pq.read_table(pat_path)
        for row in pt_tbl.to_pylist():
            if row.get("ok"):
                pat_by_id[str(row["chart_id"])] = row

    out_rows: list[dict[str, Any]] = []
    v43_tech_count = 0
    v44_tech_count = 0
    removed_count = 0
    added_count = 0
    by_major: Counter[str] = Counter()
    by_tier: Counter[str] = Counter()

    for sc in sc_tbl.to_pylist():
        cid = str(sc["chart_id"])
        ch = charts_by_id.get(cid) or {}
        maj = sc.get("style_major")
        sub = sc.get("style_subtype")
        old_tech = bool(sc.get("style_tech", False))
        old_tsrc = str(sc.get("tech_source") or "none")
        raw_sr = sc.get("sunny_sr")
        sr_opt: float | None = None
        if raw_sr is not None:
            try:
                f_sr = float(raw_sr)
                if math.isfinite(f_sr):
                    sr_opt = f_sr
            except (TypeError, ValueError):
                sr_opt = None
        sr_val = sr_opt if sr_opt is not None else 0.0

        if old_tech:
            v43_tech_count += 1

        if maj is None:
            new_tech = False
            new_tsrc = "none"
        else:
            pt = pat_by_id.get(cid)
            if pt is not None:
                cat_c = str(pt.get("rc_category") or "").strip()
                cat_has_tech = bool(
                    cat_c and cat_c.lower() != "uncategorised" and cat_c.lower().endswith(" tech")
                )
                has_mma_mixed = bool(pt.get("rc_mixed")) or cat_has_tech
            else:
                has_mma_mixed = old_tsrc.startswith("mma_mixed")

            new_tech, new_tsrc = _resolve_v44_tech_flag(
                major=str(maj),
                has_mma_mixed=has_mma_mixed,
                source_tier=str(ch.get("source_tier") or ""),
                etterna_8d=ett_by_id.get(cid),
                title=str(ch.get("title") or ""),
                version=str(ch.get("version") or ""),
                sunny_sr=sr_opt,
            )

        if new_tech:
            v44_tech_count += 1
            by_major[str(maj or "auto")] += 1
            by_tier[str(ch.get("source_tier") or "unknown")] += 1
        if old_tech and not new_tech:
            removed_count += 1
        elif (not old_tech) and new_tech:
            added_count += 1

        toks: list[str] = []
        if maj is not None:
            toks.append(f"major:{maj}")
        if sub is not None:
            toks.append(f"sub:{sub}")
        if new_tech:
            toks.append("style:tech")

        ln_med_raw = sc.get("ln_median_beats")
        ln_stub_raw = sc.get("ln_stub_frac_095")
        out_rows.append(
            {
                "chart_id": cid,
                "sunny_sr": sr_val,
                "sunny_sr_rates": [float(v) for v in (sc.get("sunny_sr_rates") or [])],
                "dan_tier": sc.get("dan_tier"),
                "is_vibro_spam": bool(sc.get("is_vibro_spam", False)),
                "ln_median_beats": float(ln_med_raw) if ln_med_raw is not None else 0.0,
                "ln_stub_frac_095": float(ln_stub_raw) if ln_stub_raw is not None else 0.0,
                "chart_mode_v4": str(sc["chart_mode_v4"]),
                "style_major": str(maj) if maj is not None else None,
                "style_subtype": str(sub) if sub is not None else None,
                "style_tech": bool(new_tech),
                "tech_source": new_tsrc,
                "tags": toks,
            }
        )

    out_path = cdir / out_sidecar
    _write_table_atomic(
        pa.Table.from_pylist(out_rows, schema=_sidecar_v44_pa_schema()),
        out_path,
    )
    return {
        "total_rows": len(out_rows),
        "v43_tech_count": v43_tech_count,
        "v44_tech_count": v44_tech_count,
        "purified_removed_count": removed_count,
        "purified_added_count": added_count,
        "v44_tech_by_major": dict(sorted(by_major.items())),
        "v44_tech_by_source_tier": dict(sorted(by_tier.items())),
        "out_path": str(out_path),
    }


def _run_mma_batch_recursive(
    items: list[dict[str, Any]],
    *,
    mma_dir: Path,
    mma_bridge: Path,
    work_dir: Path,
    mma_workers: int,
    depth: int = 0,
) -> dict[str, dict[str, Any]]:
    """Run analyze_batch.mjs with proportional timeout and binary-split fallback on error/timeout."""
    if not items:
        return {}

    sub_dir = work_dir / f"run_{depth}_{len(items)}_{items[0]['osu_hash'][:8]}"
    sub_dir.mkdir(parents=True, exist_ok=True)
    in_jsonl = sub_dir / "in.jsonl"
    out_jsonl = sub_dir / "out.jsonl"
    timeout_sec = max(15.0, min(180.0, 15.0 + 0.35 * len(items)))

    try:
        with open(in_jsonl, "w", encoding="utf-8") as fh:
            for it in items:
                fh.write(json.dumps(it, ensure_ascii=False) + "\n")

        cmd = [
            "node",
            str(mma_bridge),
            "--mma-dir",
            str(mma_dir),
            "--input-jsonl",
            str(in_jsonl),
            "--output-jsonl",
            str(out_jsonl),
            "--workers",
            str(max(1, min(mma_workers, len(items)))),
        ]
        failed = False
        err_reason = ""
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=timeout_sec, check=False)
            if proc.returncode != 0 or not out_jsonl.is_file():
                failed = True
                err_reason = f"mma_exit_{proc.returncode}"
        except subprocess.TimeoutExpired:
            failed = True
            err_reason = "mma_timeout"
        except FileNotFoundError:
            raise
        except OSError as exc:
            failed = True
            err_reason = f"mma_oserror_{exc}"

        if not failed:
            results: dict[str, dict[str, Any]] = {}
            with open(out_jsonl, "r", encoding="utf-8") as fh:
                for line in fh:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        rec = json.loads(s)
                    except json.JSONDecodeError:
                        continue
                    cid = str(rec.get("osu_hash") or "")
                    if cid:
                        results[cid] = rec
            if len(results) == len(items):
                return results
            # Partial output -> fill missing items via binary split or single-item failure
            missing = [it for it in items if str(it["osu_hash"]) not in results]
            if len(items) == 1:
                cid = str(items[0]["osu_hash"])
                results[cid] = {"osu_hash": cid, "ok": False, "error": "mma_missing_output"}
                return results
            for m_it in missing:
                results.update(
                    _run_mma_batch_recursive(
                        [m_it],
                        mma_dir=mma_dir,
                        mma_bridge=mma_bridge,
                        work_dir=work_dir,
                        mma_workers=1,
                        depth=depth + 1,
                    )
                )
            return results

        if len(items) == 1:
            cid = str(items[0]["osu_hash"])
            return {cid: {"osu_hash": cid, "ok": False, "error": err_reason}}

        mid = len(items) // 2
        left = _run_mma_batch_recursive(
            items[:mid],
            mma_dir=mma_dir,
            mma_bridge=mma_bridge,
            work_dir=work_dir,
            mma_workers=max(1, mma_workers // 2),
            depth=depth + 1,
        )
        right = _run_mma_batch_recursive(
            items[mid:],
            mma_dir=mma_dir,
            mma_bridge=mma_bridge,
            work_dir=work_dir,
            mma_workers=max(1, mma_workers // 2),
            depth=depth + 1,
        )
        left.update(right)
        return left
    finally:
        shutil.rmtree(sub_dir, ignore_errors=True)


def _score_chart_worker(payload: dict[str, Any]) -> dict[str, Any]:
    """Bounded worker computing Sunny 6-rate curve (od=8.0), 4-layer Vibro, Dan tier, mode & tags."""
    # Lazy protocol imports (parent protocol/__init__.py pulls torch; bounded to max_workers=4!)
    from liquid_mania.protocol.pattern_taxonomy_v3 import detect_vibro_4layer
    from liquid_mania.protocol.schema import ManiaNote
    from liquid_mania.protocol.sunny_rebirth import analyze_sunny_rebirth

    cid = str(payload["chart_id"])
    meta = payload["meta"]
    raw_notes: list[LosslessNote] = payload["notes"]
    tps: list[LosslessTimingPoint] = payload["tps"]
    mma_rec: dict[str, Any] | None = payload["mma_rec"]
    deco_ln_max_stub_frac = float(payload["deco_ln_max_stub_frac"])

    # 1. Shared sanitize_notes_for_sunny -> pinned od=8.0 6-rate Sunny Rebirth curve
    sanitized = sanitize_notes_for_sunny(
        [(n.start_time_ms, n.end_time_ms, n.lane, n.is_ln) for n in raw_notes]
    )
    mania_notes = [
        ManiaNote(lane=lane, start_time_ms=s, end_time_ms=e, is_ln=is_ln)
        for s, e, lane, is_ln in sanitized
    ]
    sr_rates = [
        float(
            analyze_sunny_rebirth(
                mania_notes,
                keycount=4,
                od=8.0,
                speed_rate=rate,
                with_interlude=False,
            ).star_rating
        )
        for rate in SUNNY_RATE_ANCHORS
    ]
    sunny_sr = sr_rates[2]  # 1.00x

    # 2. Unified _RedlineGrid geometry (DECO_LN / dominant_bpm / polystream)
    grid = _RedlineGrid(tps)
    ln_med_beats, ln_stub_frac, chart_mode_v4 = compute_ln_geometry_and_mode(
        raw_notes,
        grid,
        deco_ln_max_stub_frac=deco_ln_max_stub_frac,
    )
    first_ms = min((n.start_time_ms for n in raw_notes), default=None)
    last_ms = max((n.end_time_ms for n in raw_notes), default=None)
    dom_bpm = grid.dominant_bpm(first_ms, last_ms, float(meta["duration_sec"]))
    non_duple_frac = compute_non_duple_row_fraction(raw_notes, grid)

    # 3. 4-layer Vibro clearing (ALWAYS invoked even when MMA ok==False so Layers 3–4 run!)
    mma_ok = bool(mma_rec and mma_rec.get("ok"))
    is_vibro, _ = detect_vibro_4layer(
        title=str(meta["title"]),
        version=str(meta["version"]),
        creator=str(meta["creator"]),
        mma_metrics=mma_rec if mma_ok else None,
        notes=mania_notes,
        keycount=4,
    )

    # 4. dan_tier: priority-outer dan_single Dan-Title override strictly precedes MMA!
    override_tier = extract_dan_title_override(
        str(meta["source_tier"]),
        str(meta["title"]),
        str(meta["version"]),
    )
    if override_tier is not None:
        dan_tier: str | None = override_tier
    elif mma_ok and mma_rec is not None:
        dan_tier = discretize_rc_dan_numeric(mma_rec.get("rc_dan_numeric"))
    else:
        dan_tier = None

    # 5. All 10 audio-free STYLE_TAGS
    tags = derive_audio_free_style_tags(
        source_tier=str(meta["source_tier"]),
        duration_sec=float(meta["duration_sec"]),
        dominant_bpm=dom_bpm,
        non_duple_frac=non_duple_frac,
        mma_rec=mma_rec,
    )

    return {
        "chart_id": cid,
        "sunny_sr": float(sunny_sr),
        "sunny_sr_rates": [float(v) for v in sr_rates],
        "dan_tier": dan_tier,
        "is_vibro_spam": bool(is_vibro),
        "ln_median_beats": float(ln_med_beats),
        "ln_stub_frac_095": float(ln_stub_frac),
        "chart_mode_v4": chart_mode_v4,
        "tags": tags,
        "_mma_ok": mma_ok,
        "_mma_etterna_null": bool(mma_ok and mma_rec is not None and mma_rec.get("etterna_8d") is None),
        "_ln_ratio": float(meta["ln_ratio"]),
    }


def _primary_style_for_ablation(tags: Sequence[str]) -> str:
    tag_set = set(tags)
    for st in ("tech", "chordjack", "handstream", "jumpstream", "stream"):
        if st in tag_set:
            return st
    return "other"


def _source_tier_group(source_tier: str) -> str:
    if source_tier in ("dan_single", "tech_pack", "tournament"):
        return source_tier
    if source_tier in ("ranked", "loved", "approved", "qualified"):
        return "ranked_loved"
    return "unranked"


def build_ablation_subset_2k(
    charts_by_id: Mapping[str, Mapping[str, Any]],
    sidecar_rows: Sequence[Mapping[str, Any]],
    *,
    subset_size: int = 2000,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build deterministic 1-row-per-cluster/song stratified ablation_subset_2k rows."""
    # Filter eligible train RC/DECO_LN non-vibro charts with grouped_rows_1ms <= 8000
    # On real corpora (>= 20 charts), also enforce 3.0*..9.5* (3*..Theta-) and exclude tachyon outliers!
    apply_sr_window = len(sidecar_rows) >= 20
    eligible_by_cluster: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for srow in sidecar_rows:
        cid = str(srow["chart_id"])
        meta = charts_by_id.get(cid)
        if meta is None:
            continue
        if str(meta["split"]) != "train":
            continue
        if str(srow["chart_mode_v4"]) not in ("PURE_RC", "DECO_LN"):
            continue
        if bool(srow["is_vibro_spam"]):
            continue
        if int(meta["grouped_rows_1ms"]) > 8000:
            continue
        sr_f = float(srow["sunny_sr"])
        if apply_sr_window and (sr_f < 3.0 or sr_f > 9.5 or srow.get("dan_tier") == "tachyon"):
            continue
        eligible_by_cluster[str(meta["cluster_id"])].append(
            {
                "chart_id": cid,
                "audio_sha256": str(meta["audio_sha256"]),
                "cluster_id": str(meta["cluster_id"]),
                "source_tier": str(meta["source_tier"]),
                "sunny_sr": float(srow["sunny_sr"]),
                "primary_stratum": f"{_source_tier_group(str(meta['source_tier']))}:{_primary_style_for_ablation(srow['tags'])}",
            }
        )

    def _rep_key(rec: dict[str, Any]) -> tuple[Any, ...]:
        return (
            _TIER_RANK.get(rec["source_tier"], len(SOURCE_TIER_PRIORITY)),
            -round(rec["sunny_sr"], 6),
            rec["chart_id"],
        )

    # 1 primary chart per cluster_id, and defensively 1 per unique audio_sha256
    cluster_reps = [min(rows, key=_rep_key) for rows in eligible_by_cluster.values()]
    by_audio: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rep in cluster_reps:
        by_audio[rep["audio_sha256"]].append(rep)
    unique_reps = [min(rows, key=_rep_key) for rows in by_audio.values()]

    n_avail = len(unique_reps)
    target_n = min(max(0, int(subset_size)), n_avail)
    if target_n == 0:
        return []

    by_stratum: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rep in unique_reps:
        by_stratum[rep["primary_stratum"]].append(rep)
    for rows in by_stratum.values():
        rows.sort(key=lambda r: r["chart_id"])

    strata_keys = sorted(by_stratum.keys())
    quotas: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []
    allocated = 0
    for sk in strata_keys:
        exact = float(target_n) * float(len(by_stratum[sk])) / float(n_avail)
        base = int(math.floor(exact))
        quotas[sk] = base
        allocated += base
        remainders.append((-(exact - base), sk))

    remainders.sort()
    rem_slots = target_n - allocated
    for _, sk in remainders:
        if rem_slots <= 0:
            break
        if quotas[sk] < len(by_stratum[sk]):
            quotas[sk] += 1
            rem_slots -= 1

    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    for sk in strata_keys:
        q = quotas[sk]
        if q <= 0:
            continue
        chosen = rng.sample(by_stratum[sk], q) if q < len(by_stratum[sk]) else list(by_stratum[sk])
        for rec in chosen:
            selected.append(
                {
                    "chart_id": rec["chart_id"],
                    "audio_sha256": rec["audio_sha256"],
                    "cluster_id": rec["cluster_id"],
                    "source_tier": rec["source_tier"],
                    "primary_stratum": rec["primary_stratum"],
                }
            )

    selected.sort(key=lambda r: r["chart_id"])
    return selected


def _iter_chart_events_batches(
    canonical_dir: Path,
    *,
    batch_size: int = 1000,
) -> Iterator[list[tuple[str, list[LosslessNote]]]]:
    """Stream events_{split}.parquet in <=batch_size chart groups without loading full corpus."""
    batch: list[tuple[str, list[LosslessNote]]] = []
    for sp in SPLITS:
        ev_path = canonical_dir / f"events_{sp}.parquet"
        if not ev_path.is_file():
            continue
        pf = pq.ParquetFile(ev_path)
        cur_cid: str | None = None
        cur_notes: list[LosslessNote] = []

        for rec_batch in pf.iter_batches(batch_size=131_072):
            cids = rec_batch["chart_id"].to_pylist()
            starts = rec_batch["start_time_ms"].to_pylist()
            ends = rec_batch["end_time_ms"].to_pylist()
            lanes = rec_batch["lane"].to_pylist()
            is_lns = rec_batch["is_ln"].to_pylist()
            hss = rec_batch["hitsound"].to_pylist()
            nsets = rec_batch["normal_set"].to_pylist()
            asets = rec_batch["addition_set"].to_pylist()
            sidxs = rec_batch["sample_index"].to_pylist()
            vols = rec_batch["volume"].to_pylist()
            fnames = rec_batch["filename"].to_pylist()

            for cid, st, et, ln, iln, hs, ns, as_, si, vol, fn in zip(
                cids, starts, ends, lanes, is_lns, hss, nsets, asets, sidxs, vols, fnames
            ):
                if cid != cur_cid:
                    if cur_cid is not None:
                        batch.append((cur_cid, cur_notes))
                        if len(batch) >= batch_size:
                            yield batch
                            batch = []
                    cur_cid = cid
                    cur_notes = []
                cur_notes.append(
                    LosslessNote(
                        start_time_ms=float(st),
                        end_time_ms=float(et),
                        lane=int(ln),
                        is_ln=bool(iln),
                        hitsound=int(hs),
                        normal_set=int(ns),
                        addition_set=int(as_),
                        sample_index=int(si),
                        volume=int(vol),
                        filename=str(fn) if fn is not None else None,
                    )
                )

        if cur_cid is not None:
            batch.append((cur_cid, cur_notes))
            if len(batch) >= batch_size:
                yield batch
                batch = []

    if batch:
        yield batch


def _write_table_atomic(table: pa.Table, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    pq.write_table(table, tmp_path, compression="zstd")
    os.replace(tmp_path, out_path)


def _compute_stub_frac_histogram(results: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    labels = [
        f"[{_STUB_HIST_EDGES[i]:.2f},{_STUB_HIST_EDGES[i + 1]:.2f})"
        for i in range(len(_STUB_HIST_EDGES) - 1)
    ]
    hist = {lbl: 0 for lbl in labels}
    for r in results:
        if float(r["_ln_ratio"]) <= 0.0:
            continue
        val = float(r["ln_stub_frac_095"])
        for i in range(len(_STUB_HIST_EDGES) - 1):
            if _STUB_HIST_EDGES[i] <= val < _STUB_HIST_EDGES[i + 1]:
                hist[labels[i]] += 1
                break
    return hist


def _load_batch_timing_points(
    tp_path: Path,
    batch_cids: list[str],
) -> dict[str, list[LosslessTimingPoint]]:
    """Load timing_points for a <=1,000-chart batch via predicate pushdown (zero full-corpus RAM load)."""
    out: dict[str, list[LosslessTimingPoint]] = defaultdict(list)
    if not batch_cids or not tp_path.is_file():
        return out
    tbl = pq.read_table(tp_path, filters=[("chart_id", "in", batch_cids)])
    if tbl.num_rows == 0:
        return out
    for cid, order, t_ms, bl_ms, meter, ss, sidx, vol, uninh, eff in zip(
        tbl["chart_id"].to_pylist(),
        tbl["tp_order"].to_pylist(),
        tbl["time_ms"].to_pylist(),
        tbl["beat_length_ms"].to_pylist(),
        tbl["meter"].to_pylist(),
        tbl["sample_set"].to_pylist(),
        tbl["sample_index"].to_pylist(),
        tbl["volume"].to_pylist(),
        tbl["uninherited"].to_pylist(),
        tbl["effects"].to_pylist(),
    ):
        out[str(cid)].append(
            LosslessTimingPoint(
                tp_order=int(order),
                time_ms=float(t_ms),
                beat_length_ms=float(bl_ms),
                meter=int(meter),
                sample_set=int(ss),
                sample_index=int(sidx),
                volume=int(vol),
                uninherited=bool(uninh),
                effects=int(eff),
            )
        )
    return out


def build_sidecar_v4(
    *,
    canonical_dir: Path,
    mma_dir: Path = Path(r"E:\liquid_mania_v4\_deps\osumania_map_analyser"),
    mma_bridge: Path = _DEFAULT_MMA_BRIDGE,
    deco_ln_max_stub_frac: float = 0.20,
    ablation_subset_size: int = 2000,
    workers: int = 4,
    mma_workers: int | None = None,
    batch_size: int = 1000,
    seed: int = 42,
    scratch_dir: Path | None = None,
) -> dict[str, Any]:
    """Compute audio-free sidecar_v4.parquet, sidecar_report.json, and ablation_subset_2k.parquet."""
    canonical_dir = Path(canonical_dir)
    mma_dir = Path(mma_dir)
    mma_bridge = Path(mma_bridge)
    if not mma_bridge.is_file():
        raise FileNotFoundError(f"MMA bridge script not found: {mma_bridge}")
    if not mma_dir.is_dir():
        raise FileNotFoundError(f"MMA package directory not found: {mma_dir}")
    if shutil.which("node") is None:
        raise FileNotFoundError("Node.js ('node') executable not found on PATH; required for Sidecar v4 MMA analysis")

    # Isolate caller-supplied scratch_dir in a run-scoped subdir so shared directories are NEVER wiped!
    eff_scratch = (
        Path(scratch_dir) / f"_lm_sidecar_{os.getpid()}_{uuid.uuid4().hex[:8]}"
        if scratch_dir is not None
        else (canonical_dir / "_tmp")
    )
    eff_mma_workers = int(mma_workers) if mma_workers is not None else min(8, max(2, int(workers) * 2))
    eff_batch_size = max(1, min(1000, int(batch_size)))

    old_tmp = {k: os.environ.get(k) for k in ("TMP", "TEMP", "TMPDIR")}
    old_tempdir = tempfile.tempdir

    try:
        if os.name == "nt" or scratch_dir is not None:
            eff_scratch.mkdir(parents=True, exist_ok=True)
            s_dir = str(eff_scratch)
            os.environ["TMP"] = s_dir
            os.environ["TEMP"] = s_dir
            os.environ["TMPDIR"] = s_dir
            tempfile.tempdir = s_dir
        else:
            eff_scratch.mkdir(parents=True, exist_ok=True)

        # Load lightweight charts.parquet metadata; timing_points.parquet is streamed per <=1,000-chart batch!
        charts_tbl = pq.read_table(canonical_dir / "charts.parquet")
        charts_by_id: dict[str, dict[str, Any]] = {}
        for row in charts_tbl.to_pylist():
            charts_by_id[str(row["chart_id"])] = row
        tp_path = canonical_dir / "timing_points.parquet"

        all_results: list[dict[str, Any]] = []
        seen_cids: set[str] = set()
        t_start = time.perf_counter()
        total_charts = len(charts_by_id)

        def _process_batch(
            chart_batch: list[tuple[str, list[LosslessNote]]],
            pool: ProcessPoolExecutor | None,
        ) -> None:
            mma_dir_batch = eff_scratch / "mma_batch"
            shutil.rmtree(mma_dir_batch, ignore_errors=True)
            mma_dir_batch.mkdir(parents=True, exist_ok=True)
            try:
                batch_cids = [cid for cid, _ in chart_batch if cid in charts_by_id]
                batch_tps_by_id = _load_batch_timing_points(tp_path, batch_cids)
                mma_items: list[dict[str, Any]] = []
                batch_meta_notes: list[tuple[str, dict[str, Any], list[LosslessNote], list[LosslessTimingPoint]]] = []

                for cid, notes in chart_batch:
                    meta = charts_by_id.get(cid)
                    if meta is None:
                        continue
                    seen_cids.add(cid)
                    tps = batch_tps_by_id.get(cid, [])
                    chart_obj = LosslessOsuChart(
                        title=str(meta["title"]),
                        title_unicode=str(meta["title_unicode"]),
                        artist=str(meta["artist"]),
                        artist_unicode=str(meta["artist_unicode"]),
                        creator=str(meta["creator"]),
                        version=str(meta["version"]),
                        tags="",
                        beatmap_id=meta["beatmap_id"],
                        beatmapset_id=meta["beatmapset_id"],
                        audio_filename=str(meta["audio_filename"]),
                        preview_time_ms=int(meta["preview_time_ms"]),
                        general_sample_set=str(meta["general_sample_set"]),
                        overall_difficulty=float(meta["overall_difficulty"]),
                        hp_drain_rate=float(meta["hp_drain_rate"]),
                        keycount=4,
                        timing_points=tuple(tps),
                        notes=tuple(notes),
                    )
                    osu_path = mma_dir_batch / f"{cid}.osu"
                    osu_path.write_text(serialize_osu_lossless(chart_obj, include_green_sv=True), encoding="utf-8")
                    mma_items.append(
                        {
                            "beatmap_id": str(meta["beatmap_id"] or ""),
                            "osu_hash": cid,
                            "osu_path": str(osu_path),
                            "title": str(meta["title"]),
                            "version": str(meta["version"]),
                        }
                    )
                    # Pass ONLY valid uninherited redlines to worker IPC (avoid pickling millions of green SVs!)
                    redlines_only = [
                        tp
                        for tp in tps
                        if tp.uninherited
                        and math.isfinite(tp.time_ms)
                        and math.isfinite(tp.beat_length_ms)
                        and tp.beat_length_ms >= 30.0
                    ]
                    batch_meta_notes.append((cid, meta, notes, redlines_only))

                mma_results = _run_mma_batch_recursive(
                    mma_items,
                    mma_dir=mma_dir,
                    mma_bridge=mma_bridge,
                    work_dir=mma_dir_batch,
                    mma_workers=eff_mma_workers,
                )

                payloads = [
                    {
                        "chart_id": cid,
                        "meta": meta,
                        "notes": notes,
                        "tps": tps,
                        "mma_rec": mma_results.get(cid),
                        "deco_ln_max_stub_frac": deco_ln_max_stub_frac,
                    }
                    for cid, meta, notes, tps in batch_meta_notes
                ]

                if pool is not None and len(payloads) >= 16:
                    scored = list(pool.map(_score_chart_worker, payloads, chunksize=8))
                else:
                    scored = [_score_chart_worker(p) for p in payloads]
                all_results.extend(scored)
            finally:
                shutil.rmtree(mma_dir_batch, ignore_errors=True)

        use_pool = int(workers) > 1 and total_charts >= 32
        if use_pool:
            with ProcessPoolExecutor(max_workers=int(workers)) as pool:
                for chart_batch in _iter_chart_events_batches(canonical_dir, batch_size=eff_batch_size):
                    _process_batch(chart_batch, pool)
                    print(
                        f"[build_sidecar] Processed {len(all_results)}/{total_charts} charts in {time.perf_counter() - t_start:.1f}s",
                        file=sys.stderr,
                        flush=True,
                    )
        else:
            for chart_batch in _iter_chart_events_batches(canonical_dir, batch_size=eff_batch_size):
                _process_batch(chart_batch, None)

        # Handle any degenerate 0-note charts present in charts.parquet (defensive)
        missing_cids = [cid for cid in sorted(charts_by_id.keys()) if cid not in seen_cids]
        if missing_cids:
            _process_batch([(cid, []) for cid in missing_cids], None)

        all_results.sort(key=lambda r: str(r["chart_id"]))

        # Write sidecar_v4.parquet atomically
        sidecar_clean = [
            {
                "chart_id": r["chart_id"],
                "sunny_sr": r["sunny_sr"],
                "sunny_sr_rates": r["sunny_sr_rates"],
                "dan_tier": r["dan_tier"],
                "is_vibro_spam": r["is_vibro_spam"],
                "ln_median_beats": r["ln_median_beats"],
                "ln_stub_frac_095": r["ln_stub_frac_095"],
                "chart_mode_v4": r["chart_mode_v4"],
                "tags": r["tags"],
            }
            for r in all_results
        ]
        _write_table_atomic(
            pa.Table.from_pylist(sidecar_clean, schema=sidecar_pa_schema()),
            canonical_dir / "sidecar_v4.parquet",
        )

        # Build and write ablation_subset_2k.parquet atomically
        ablation_rows = build_ablation_subset_2k(
            charts_by_id,
            sidecar_clean,
            subset_size=ablation_subset_size,
            seed=seed,
        )
        _write_table_atomic(
            pa.Table.from_pylist(ablation_rows, schema=ablation_subset_pa_schema()),
            canonical_dir / "ablation_subset_2k.parquet",
        )

        # Build sidecar_report.json
        counts_by_mode = Counter(str(r["chart_mode_v4"]) for r in all_results)
        counts_by_dan = Counter(str(r["dan_tier"]) for r in all_results if r["dan_tier"] is not None)
        counts_by_tag: Counter[str] = Counter()
        for r in all_results:
            for t in r["tags"]:
                counts_by_tag[str(t)] += 1

        report = {
            "total_charts": len(all_results),
            "mma_ok_count": sum(1 for r in all_results if r["_mma_ok"]),
            "mma_error_count": sum(1 for r in all_results if not r["_mma_ok"]),
            "mma_etterna_null_count": sum(1 for r in all_results if r["_mma_etterna_null"]),
            "vibro_spam_count": sum(1 for r in all_results if r["is_vibro_spam"]),
            "counts_by_chart_mode": dict(sorted(counts_by_mode.items())),
            "counts_by_dan_tier": dict(sorted(counts_by_dan.items())),
            "counts_by_tag": dict(sorted(counts_by_tag.items())),
            "ablation_subset_count": len(ablation_rows),
            "stub_frac_histogram": _compute_stub_frac_histogram(all_results),
        }
        rep_tmp = canonical_dir / "sidecar_report.json.tmp"
        rep_tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(rep_tmp, canonical_dir / "sidecar_report.json")
        return report
    finally:
        for k, prev_v in old_tmp.items():
            if prev_v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev_v
        tempfile.tempdir = old_tempdir
        shutil.rmtree(eff_scratch, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build audio-free Sidecar v4 or fast v4.4 purified Tech sidecar.")
    parser.add_argument("--canonical-dir", type=Path, required=True)
    parser.add_argument(
        "--rebuild-v44-tech",
        action="store_true",
        help="Fast (<5s, zero MMA) rebuild of purified sidecar_v4_4.parquet from sidecar_v4_3 + mma_raw_v4 + charts.",
    )
    parser.add_argument("--source-sidecar", type=str, default="sidecar_v4_3.parquet")
    parser.add_argument("--out-sidecar", type=str, default="sidecar_v4_4.parquet")
    parser.add_argument(
        "--mma-dir",
        type=Path,
        default=Path(r"E:\liquid_mania_v4\_deps\osumania_map_analyser"),
    )
    parser.add_argument("--mma-bridge", type=Path, default=_DEFAULT_MMA_BRIDGE)
    parser.add_argument("--deco-ln-max-stub-frac", type=float, default=0.20)
    parser.add_argument("--ablation-subset-size", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--mma-workers", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scratch-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.rebuild_v44_tech:
        rep = rebuild_v44_tech_sidecar(
            canonical_dir=args.canonical_dir,
            source_sidecar=args.source_sidecar,
            out_sidecar=args.out_sidecar,
        )
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        return 0

    rep = build_sidecar_v4(
        canonical_dir=args.canonical_dir,
        mma_dir=args.mma_dir,
        mma_bridge=args.mma_bridge,
        deco_ln_max_stub_frac=args.deco_ln_max_stub_frac,
        ablation_subset_size=args.ablation_subset_size,
        workers=args.workers,
        mma_workers=args.mma_workers,
        batch_size=args.batch_size,
        seed=args.seed,
        scratch_dir=args.scratch_dir,
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
