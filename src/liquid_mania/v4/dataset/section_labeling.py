"""Per-section rice-equivalent MMA pattern labeling for Liquid-Mania v4.3 (SPEC-v4_3 §2.1).

Slices each non-rest RefinedSection into an inline minimal 4K .osu payload, runs
``tools/mma_bridge/analyze_batch.mjs --patterns-only`` in a single batched Node.js call
(zero per-section .osu files written to disk!), and maps every section through the finalized
Gate G0 ``derive_v43_hierarchical_style_with_reason`` rules.
"""

from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping, Sequence
import uuid

from liquid_mania.v4.dataset.audit_v43_tags import (
    _run_patterns_only_batch_recursive,
    _serialize_minimal_osu_for_mma,
)
from liquid_mania.v4.dataset.build_sidecar import (
    _DEFAULT_MMA_BRIDGE,
    derive_v43_hierarchical_style_with_reason,
    derive_v44_hierarchical_style_with_reason,
)
from liquid_mania.v4.structure import RefinedSection

DEFAULT_MIN_TECH_SECTION_NPS: float = 5.0
DEFAULT_MIN_TECH_SECTION_NOTES: int = 24


def gate_v44_section_tech(
    *,
    cond_tech: bool,
    section_note_count: int,
    section_duration_sec: float,
    min_tech_section_nps: float = DEFAULT_MIN_TECH_SECTION_NPS,
    min_tech_section_notes: int = DEFAULT_MIN_TECH_SECTION_NOTES,
) -> bool:
    """High-precision section-level Tech gate preventing flat low-density sections from being stamped sec_tech=True."""
    if not bool(cond_tech):
        return False
    dur = max(float(section_duration_sec), 1e-6)
    n_notes = int(section_note_count)
    if n_notes < int(min_tech_section_notes):
        return False
    if (float(n_notes) / dur) < float(min_tech_section_nps):
        return False
    return True


def _slice_timing_points_for_section(
    timing_points: Sequence[tuple[float, float, int, int, int, int, bool, int]],
    start_ms: float,
    end_ms: float,
) -> list[tuple[float, float, int, int, int, int, bool, int]]:
    """Keep active preceding uninherited redline + all timing points inside [start_ms, end_ms]."""
    if not timing_points:
        return [(0.0, 500.0, 4, 2, 1, 70, True, 0)]
    active_red: tuple[float, float, int, int, int, int, bool, int] | None = None
    in_range: list[tuple[float, float, int, int, int, int, bool, int]] = []
    for tp in timing_points:
        t_ms = float(tp[0])
        is_red = bool(tp[6])
        if t_ms <= start_ms:
            if is_red:
                active_red = tp
        elif t_ms <= end_ms:
            in_range.append(tp)

    out: list[tuple[float, float, int, int, int, int, bool, int]] = []
    if active_red is not None:
        out.append(active_red)
    elif not any(bool(tp[6]) for tp in in_range):
        # Fallback to first uninherited redline in chart
        for tp in timing_points:
            if bool(tp[6]):
                out.append(tp)
                break
    out.extend(in_range)
    if not out:
        out.append((0.0, 500.0, 4, 2, 1, 70, True, 0))
    return out


def label_refined_sections_with_mma(
    sections: Sequence[RefinedSection],
    *,
    meta: Mapping[str, Any],
    timing_points: Sequence[tuple[float, float, int, int, int, int, bool, int]],
    notes: Sequence[tuple[float, float, int, bool]],
    mma_dir: Path = Path(r"E:\liquid_mania_v4\_deps\osumania_map_analyser"),
    mma_bridge: Path = _DEFAULT_MMA_BRIDGE,
    source_tier: str = "",
    etterna_8d: Mapping[str, Any] | None = None,
    min_section_sec: float = 4.0,
    min_section_notes: int = 16,
    mma_workers: int = 4,
    scratch_dir: Path | None = None,
    purified_tech: bool = True,
    sunny_sr: float | None = None,
    title: str = "",
    version: str = "",
    min_tech_section_nps: float = DEFAULT_MIN_TECH_SECTION_NPS,
    min_tech_section_notes: int = DEFAULT_MIN_TECH_SECTION_NOTES,
) -> list[RefinedSection]:
    """Run batched inline rice-equiv MMA classification on all active RefinedSections of a chart."""
    if not sections:
        return []

    sorted_notes = sorted(notes, key=lambda n: (n[0], n[2]))
    items: list[dict[str, Any]] = []
    idx_by_key: dict[str, int] = {}
    note_count_by_idx: dict[int, int] = {}

    for sec in sections:
        if sec.is_rest or sec.sec_mode == "rest":
            continue
        if sec.duration_sec < min_section_sec:
            continue
        s_ms = sec.start_sec * 1000.0
        e_ms = sec.end_sec * 1000.0
        sec_notes = [n for n in sorted_notes if s_ms <= n[0] < e_ms]
        note_count_by_idx[sec.index] = len(sec_notes)
        if len(sec_notes) < min_section_notes:
            continue
        sec_tps = _slice_timing_points_for_section(timing_points, s_ms, e_ms)
        osu_text = _serialize_minimal_osu_for_mma(meta, sec_tps, sec_notes)
        key = f"sec_{sec.index}"
        items.append(
            {
                "chart_id": key,
                "osu_hash": key,
                "beatmap_id": "",
                "osu_text": osu_text,
            }
        )
        idx_by_key[key] = sec.index

    if not items:
        return list(sections)

    base_tmp = Path(scratch_dir) if scratch_dir is not None else Path(os.environ.get("TEMP") or tempfile.gettempdir())
    work_dir = base_tmp / f"_lm_sec_mma_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    work_dir.mkdir(parents=True, exist_ok=True)
    try:
        res_map = _run_patterns_only_batch_recursive(
            items,
            mma_dir=Path(mma_dir),
            mma_bridge=Path(mma_bridge),
            work_dir=work_dir,
            mma_workers=max(1, min(int(mma_workers), len(items))),
        )
    finally:
        import shutil

        shutil.rmtree(work_dir, ignore_errors=True)

    eff_title = title if title else str(meta.get("title") or "")
    eff_version = version if version else str(meta.get("version") or "")
    out: list[RefinedSection] = []
    for sec in sections:
        key = f"sec_{sec.index}"
        rec = res_map.get(key)
        if sec.is_rest or sec.sec_mode == "rest" or not rec or not rec.get("ok"):
            out.append(sec)
            continue

        if purified_tech:
            cond, _ = derive_v44_hierarchical_style_with_reason(
                rc_major=rec.get("rc_major"),
                rc_subtype=rec.get("rc_subtype"),
                rc_mixed=bool(rec.get("rc_mixed")),
                rc_important_clusters=rec.get("rc_important_clusters"),
                rc_category=rec.get("rc_category"),
                source_tier=source_tier,
                etterna_8d=etterna_8d,
                subtype_20d=rec.get("rc_subtype_20d"),
                title=eff_title,
                version=eff_version,
                sunny_sr=sunny_sr,
            )
            eff_tech = gate_v44_section_tech(
                cond_tech=cond.tech,
                section_note_count=note_count_by_idx.get(sec.index, 0),
                section_duration_sec=sec.duration_sec,
                min_tech_section_nps=min_tech_section_nps,
                min_tech_section_notes=min_tech_section_notes,
            )
        else:
            cond, _ = derive_v43_hierarchical_style_with_reason(
                rc_major=rec.get("rc_major"),
                rc_subtype=rec.get("rc_subtype"),
                rc_mixed=bool(rec.get("rc_mixed")),
                rc_important_clusters=rec.get("rc_important_clusters"),
                rc_category=rec.get("rc_category"),
                source_tier=source_tier,
                etterna_8d=etterna_8d,
            )
            eff_tech = cond.tech

        if cond.is_auto:
            out.append(replace(sec, sec_mode="auto", mma_rc_category=str(rec.get("rc_category") or "Uncategorised")))
        else:
            out.append(
                replace(
                    sec,
                    sec_mode="style",
                    sec_major=cond.major,
                    sec_subtype=cond.subtype,
                    sec_tech=eff_tech,
                    mma_rc_category=str(rec.get("rc_category") or ""),
                )
            )
    return out
