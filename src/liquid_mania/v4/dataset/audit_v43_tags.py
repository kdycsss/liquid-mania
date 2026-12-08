"""Pillar A / Gate G0: Rice-equivalent MMA pattern extraction and 100-chart human tag audit.

Extracts MMA native ``rc_category``, ``rc_major``, ``rc_subtype``, ``rc_mixed``, and
``rc_important_clusters`` across the canonical corpus into ``mma_patterns_v4_3.parquet``
(without modifying ``sidecar_v4.parquet``), computes global & per-tier v4.3 hierarchical
style prevalence tables, and generates a deterministic 100-chart audit report
(70 uniform-random + 30 targeted edge-case valid RC charts) for Gate G0 human sign-off.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
from typing import Any, Iterator, Mapping, Sequence
import uuid

import pyarrow as pa
import pyarrow.parquet as pq

from liquid_mania.v4.dataset.build_sidecar import (
    _DEFAULT_MMA_BRIDGE,
    _write_table_atomic,
    derive_v43_hierarchical_style_with_reason,
)
from liquid_mania.v4.dataset.schema import (
    SPLITS,
    STYLE_MAJORS,
    STYLE_SUBTYPES,
    STYLE_SUBTYPES_BY_MAJOR,
    StyleCondition,
    mma_patterns_v43_pa_schema,
)

_LANE_X_4K: tuple[int, int, int, int] = (64, 192, 320, 448)
_RC_MODES: frozenset[str] = frozenset({"PURE_RC", "DECO_LN"})


def _serialize_minimal_osu_for_mma(
    meta: Mapping[str, Any],
    tps: Sequence[tuple[float, float, int, int, int, int, bool, int]],
    notes: Sequence[tuple[float, float, int, bool]],
) -> str:
    """Build a minimal valid v14 4K .osu payload containing everything MMA pattern analysis reads."""
    title = str(meta.get("title") or "").replace("\r", " ").replace("\n", " ")
    artist = str(meta.get("artist") or "").replace("\r", " ").replace("\n", " ")
    creator = str(meta.get("creator") or "").replace("\r", " ").replace("\n", " ")
    version = str(meta.get("version") or "").replace("\r", " ").replace("\n", " ")
    od = float(meta.get("overall_difficulty", 8.0))
    hp = float(meta.get("hp_drain_rate", 8.0))

    lines: list[str] = [
        "osu file format v14",
        "",
        "[General]",
        "AudioFilename: audio.mp3",
        "Mode: 3",
        "",
        "[Metadata]",
        f"Title:{title}",
        f"Artist:{artist}",
        f"Creator:{creator}",
        f"Version:{version}",
        "",
        "[Difficulty]",
        f"HPDrainRate:{hp:g}",
        "CircleSize:4",
        f"OverallDifficulty:{od:g}",
        "ApproachRate:5",
        "SliderMultiplier:1.4",
        "SliderTickRate:1",
        "",
        "[TimingPoints]",
    ]
    if tps:
        for t_ms, bl_ms, meter, ss, sidx, vol, uninh, eff in tps:
            lines.append(
                f"{t_ms:.6g},{bl_ms:.9g},{meter},{ss},{sidx},{vol},{1 if uninh else 0},{eff}"
            )
    else:
        lines.append("0,500,4,2,1,70,1,0")

    lines.extend(["", "[HitObjects]"])
    for st_ms, et_ms, lane, is_ln in notes:
        ln_clamped = max(0, min(3, int(lane)))
        x = _LANE_X_4K[ln_clamped]
        st_i = int(round(st_ms))
        if is_ln and et_ms > st_ms:
            et_i = int(round(et_ms))
            lines.append(f"{x},192,{st_i},128,0,{et_i}:0:0:0:0:")
        else:
            lines.append(f"{x},192,{st_i},1,0,0:0:0:0:")
    return "\n".join(lines) + "\n"


def _iter_lightweight_chart_notes_batches(
    canonical_dir: Path,
    *,
    batch_size: int = 1000,
    only_chart_ids: set[str] | None = None,
) -> Iterator[list[tuple[str, list[tuple[float, float, int, bool]]]]]:
    """Stream (start_time_ms, end_time_ms, lane, is_ln) grouped by chart_id in <=batch_size chunks."""
    batch: list[tuple[str, list[tuple[float, float, int, bool]]]] = []
    cols = ["chart_id", "start_time_ms", "end_time_ms", "lane", "is_ln"]

    for sp in SPLITS:
        ev_path = canonical_dir / f"events_{sp}.parquet"
        if not ev_path.is_file():
            continue
        pf = pq.ParquetFile(ev_path)
        cur_cid: str | None = None
        cur_notes: list[tuple[float, float, int, bool]] = []
        keep_cur = False

        for rec_batch in pf.iter_batches(batch_size=262_144, columns=cols):
            cids = rec_batch["chart_id"].to_pylist()
            starts = rec_batch["start_time_ms"].to_pylist()
            ends = rec_batch["end_time_ms"].to_pylist()
            lanes = rec_batch["lane"].to_pylist()
            is_lns = rec_batch["is_ln"].to_pylist()

            for cid, st, et, ln, iln in zip(cids, starts, ends, lanes, is_lns):
                if cid != cur_cid:
                    if cur_cid is not None and keep_cur:
                        batch.append((cur_cid, cur_notes))
                        if len(batch) >= batch_size:
                            yield batch
                            batch = []
                    cur_cid = cid
                    keep_cur = (only_chart_ids is None) or (cid in only_chart_ids)
                    cur_notes = []
                if keep_cur:
                    cur_notes.append((float(st), float(et), int(ln), bool(iln)))

        if cur_cid is not None and keep_cur:
            batch.append((cur_cid, cur_notes))
            if len(batch) >= batch_size:
                yield batch
                batch = []

    if batch:
        yield batch


def _load_batch_tp_tuples(
    tp_path: Path,
    batch_cids: list[str],
) -> dict[str, list[tuple[float, float, int, int, int, int, bool, int]]]:
    out: dict[str, list[tuple[float, float, int, int, int, int, bool, int]]] = defaultdict(list)
    if not batch_cids or not tp_path.is_file():
        return out
    tbl = pq.read_table(tp_path, filters=[("chart_id", "in", batch_cids)])
    if tbl.num_rows == 0:
        return out
    grouped: dict[str, list[tuple[int, float, float, int, int, int, int, bool, int]]] = defaultdict(list)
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
        grouped[str(cid)].append(
            (int(order), float(t_ms), float(bl_ms), int(meter), int(ss), int(sidx), int(vol), bool(uninh), int(eff))
        )
    for cid, rows in grouped.items():
        rows.sort(key=lambda r: r[0])
        out[cid] = [r[1:] for r in rows]
    return out


def _run_patterns_only_batch_recursive(
    items: list[dict[str, Any]],
    *,
    mma_dir: Path,
    mma_bridge: Path,
    work_dir: Path,
    mma_workers: int,
    depth: int = 0,
) -> dict[str, dict[str, Any]]:
    """Run analyze_batch.mjs --patterns-only with timeout & binary-split fallback."""
    if not items:
        return {}
    sub_dir = work_dir / f"pat_{depth}_{len(items)}_{str(items[0]['chart_id'])[:8]}"
    sub_dir.mkdir(parents=True, exist_ok=True)
    in_jsonl = sub_dir / "in.jsonl"
    out_jsonl = sub_dir / "out.jsonl"
    timeout_sec = max(20.0, min(180.0, 15.0 + 0.15 * len(items)))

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
            "--patterns-only",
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
                    cid = str(rec.get("chart_id") or rec.get("osu_hash") or "")
                    if cid:
                        results[cid] = rec
            if len(results) == len(items):
                return results
            if len(items) == 1:
                cid = str(items[0]["chart_id"])
                return {cid: {"chart_id": cid, "ok": False, "error": "mma_missing_output"}}
            missing = [it for it in items if str(it["chart_id"]) not in results]
            for m_it in missing:
                results.update(
                    _run_patterns_only_batch_recursive(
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
            cid = str(items[0]["chart_id"])
            return {cid: {"chart_id": cid, "ok": False, "error": err_reason}}

        mid = len(items) // 2
        left = _run_patterns_only_batch_recursive(
            items[:mid],
            mma_dir=mma_dir,
            mma_bridge=mma_bridge,
            work_dir=work_dir,
            mma_workers=max(1, mma_workers // 2),
            depth=depth + 1,
        )
        right = _run_patterns_only_batch_recursive(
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


def extract_mma_patterns_v43(
    *,
    canonical_dir: Path,
    mma_dir: Path = Path(r"E:\liquid_mania_v4\_deps\osumania_map_analyser"),
    mma_bridge: Path = _DEFAULT_MMA_BRIDGE,
    out_parquet: Path | None = None,
    mma_workers: int = 12,
    batch_size: int = 1000,
    scratch_dir: Path | None = None,
    force: bool = False,
) -> Path:
    """Extract rice-equivalent MMA native pattern classifications for all canonical charts."""
    canonical_dir = Path(canonical_dir)
    out_path = Path(out_parquet) if out_parquet is not None else (canonical_dir / "mma_patterns_v4_3.parquet")

    charts_tbl = pq.read_table(
        canonical_dir / "charts.parquet",
        columns=["chart_id", "title", "artist", "creator", "version", "overall_difficulty", "hp_drain_rate", "beatmap_id"],
    )
    charts_by_id: dict[str, dict[str, Any]] = {str(r["chart_id"]): r for r in charts_tbl.to_pylist()}

    existing_by_id: dict[str, dict[str, Any]] = {}
    if out_path.is_file() and not force:
        prev_tbl = pq.read_table(out_path)
        for r in prev_tbl.to_pylist():
            cid = str(r["chart_id"])
            if cid in charts_by_id:
                existing_by_id[cid] = r
        if len(existing_by_id) == len(charts_by_id):
            return out_path

    missing_cids = {cid for cid in charts_by_id if cid not in existing_by_id}
    if not missing_cids:
        return out_path

    if not mma_bridge.is_file():
        raise FileNotFoundError(f"MMA bridge script not found: {mma_bridge}")
    if not mma_dir.is_dir():
        raise FileNotFoundError(f"MMA package directory not found: {mma_dir}")
    if shutil.which("node") is None:
        raise FileNotFoundError("Node.js ('node') executable not found on PATH")

    base_scratch = (
        Path(scratch_dir)
        if scratch_dir is not None
        else Path(os.environ.get("TEMP") or str(canonical_dir / "_tmp"))
    )
    run_scratch = base_scratch / f"_lm_mma_pat_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    run_scratch.mkdir(parents=True, exist_ok=True)
    tp_path = canonical_dir / "timing_points.parquet"
    t0 = time.perf_counter()

    def _to_row(cid: str, rec: Mapping[str, Any] | None) -> dict[str, Any]:
        if not rec or not rec.get("ok"):
            return {
                "chart_id": cid,
                "ok": False,
                "raw_category": None,
                "rc_category": None,
                "rc_major": None,
                "rc_subtype": None,
                "rc_mixed": False,
                "rc_important_clusters_json": "[]",
                "had_ln": False,
                "deduped_notes": 0,
                "error": str((rec or {}).get("error") or "missing_result"),
            }
        clusters = rec.get("rc_important_clusters")
        return {
            "chart_id": cid,
            "ok": True,
            "raw_category": str(rec["raw_category"]) if rec.get("raw_category") is not None else None,
            "rc_category": str(rec["rc_category"]) if rec.get("rc_category") is not None else None,
            "rc_major": str(rec["rc_major"]) if rec.get("rc_major") is not None else None,
            "rc_subtype": str(rec["rc_subtype"]) if rec.get("rc_subtype") is not None else None,
            "rc_mixed": bool(rec.get("rc_mixed")),
            "rc_important_clusters_json": json.dumps(clusters if isinstance(clusters, list) else [], ensure_ascii=False),
            "had_ln": bool(rec.get("had_ln")),
            "deduped_notes": int(rec.get("deduped_notes") or 0),
            "error": None,
        }

    try:
        processed = 0
        seen_new: set[str] = set()
        for chart_batch in _iter_lightweight_chart_notes_batches(
            canonical_dir,
            batch_size=max(1, int(batch_size)),
            only_chart_ids=missing_cids,
        ):
            batch_dir = run_scratch / f"b_{processed}"
            batch_dir.mkdir(parents=True, exist_ok=True)
            try:
                batch_cids = [cid for cid, _ in chart_batch if cid in charts_by_id]
                batch_tps = _load_batch_tp_tuples(tp_path, batch_cids)
                items: list[dict[str, Any]] = []
                for cid, notes in chart_batch:
                    meta = charts_by_id.get(cid)
                    if meta is None:
                        continue
                    seen_new.add(cid)
                    osu_text = _serialize_minimal_osu_for_mma(meta, batch_tps.get(cid, []), notes)
                    osu_path = batch_dir / f"{cid}.osu"
                    osu_path.write_text(osu_text, encoding="utf-8")
                    items.append(
                        {
                            "chart_id": cid,
                            "osu_hash": cid,
                            "beatmap_id": str(meta.get("beatmap_id") or ""),
                            "osu_path": str(osu_path),
                        }
                    )
                res_map = _run_patterns_only_batch_recursive(
                    items,
                    mma_dir=mma_dir,
                    mma_bridge=mma_bridge,
                    work_dir=batch_dir,
                    mma_workers=max(1, int(mma_workers)),
                )
                for cid in batch_cids:
                    existing_by_id[cid] = _to_row(cid, res_map.get(cid))
                processed += len(batch_cids)
                print(
                    f"[audit_v43_tags] Extracted MMA patterns {processed}/{len(missing_cids)} in {time.perf_counter() - t0:.1f}s",
                    file=sys.stderr,
                    flush=True,
                )
            finally:
                shutil.rmtree(batch_dir, ignore_errors=True)

        # Any 0-note charts not present in events_{split}.parquet
        for cid in sorted(missing_cids - seen_new):
            existing_by_id[cid] = _to_row(cid, {"ok": False, "error": "no_events"})

        ordered_rows = [existing_by_id[cid] for cid in sorted(charts_by_id.keys())]
        _write_table_atomic(
            pa.Table.from_pylist(ordered_rows, schema=mma_patterns_v43_pa_schema()),
            out_path,
        )
        return out_path
    finally:
        shutil.rmtree(run_scratch, ignore_errors=True)


def _select_audit_charts_70_30(
    records: Sequence[dict[str, Any]],
    *,
    random_n: int = 70,
    targeted_n: int = 30,
    seed: int = 43,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically select `random_n` pure-random + `targeted_n` edge-case RC charts (strictly disjoint)."""
    ordered = sorted(records, key=lambda r: str(r["chart_id"]))
    rng = random.Random(int(seed))

    eff_random_n = min(max(0, int(random_n)), len(ordered))
    random_sample = rng.sample(ordered, eff_random_n)
    random_sample.sort(key=lambda r: str(r["chart_id"]))
    random_ids = {str(r["chart_id"]) for r in random_sample}

    remaining = [r for r in ordered if str(r["chart_id"]) not in random_ids]
    eff_targeted_n = min(max(0, int(targeted_n)), len(remaining))
    if eff_targeted_n == 0:
        return [dict(r, sample_group="random", sample_reason="uniform_random") for r in random_sample], []

    # 7 targeted edge-case strata covering all critical SPEC-v4_3 §2.1 inspection categories
    strata: list[tuple[str, list[dict[str, Any]]]] = [
        ("minijacks", [r for r in remaining if r["v43_subtype"] == "minijacks"]),
        ("longjacks", [r for r in remaining if r["v43_subtype"] == "longjacks"]),
        ("jumptrill", [r for r in remaining if r["v43_subtype"] == "jumptrill"]),
        ("jacks+tech", [r for r in remaining if r["v43_major"] == "jacks" and r["v43_tech"]]),
        (
            "deco_ln_edge",
            sorted(
                [r for r in remaining if r["chart_mode_v4"] == "DECO_LN" and (r["deco_ln_hijack_prevented"] or r["ln_ratio"] >= 0.05)],
                key=lambda r: (not bool(r["deco_ln_hijack_prevented"]), -float(r["ln_ratio"]), str(r["chart_id"])),
            ),
        ),
        ("tech_pack", [r for r in remaining if r["source_tier"] == "tech_pack"]),
        ("ranked", [r for r in remaining if r["source_tier"] == "ranked"]),
    ]
    # Shuffle each non-ranked-by-priority stratum deterministically so draws are representative
    for idx, (name, bucket) in enumerate(strata):
        if name != "deco_ln_edge":
            rng.shuffle(bucket)
        else:
            # Keep hijack-prevented DECO_LN charts first, shuffle within equal priority tiers
            hijacked = [r for r in bucket if r["deco_ln_hijack_prevented"]]
            high_ln = [r for r in bucket if not r["deco_ln_hijack_prevented"]]
            rng.shuffle(hijacked)
            rng.shuffle(high_ln)
            strata[idx] = (name, hijacked + high_ln)

    chosen_targeted: list[dict[str, Any]] = []
    chosen_ids: set[str] = set()
    cursors = [0] * len(strata)

    # Round-robin across the 7 strata until eff_targeted_n is filled
    while len(chosen_targeted) < eff_targeted_n:
        progressed = False
        for i, (name, bucket) in enumerate(strata):
            if len(chosen_targeted) >= eff_targeted_n:
                break
            while cursors[i] < len(bucket) and str(bucket[cursors[i]]["chart_id"]) in chosen_ids:
                cursors[i] += 1
            if cursors[i] < len(bucket):
                rec = bucket[cursors[i]]
                cursors[i] += 1
                cid = str(rec["chart_id"])
                chosen_ids.add(cid)
                reason = name
                if name == "deco_ln_edge":
                    if rec["deco_ln_hijack_prevented"]:
                        reason = f"deco_ln_hijack({rec['raw_category']}->{rec['rc_category']})"
                    else:
                        reason = f"deco_ln(ln={rec['ln_ratio'] * 100:.1f}%)"
                elif name == "jacks+tech":
                    reason = f"jacks+tech({rec['tech_source']})"
                chosen_targeted.append(dict(rec, sample_group="targeted", sample_reason=reason))
                progressed = True
        if not progressed:
            break

    # Fallback fill if targeted strata had fewer than eff_targeted_n unique items
    if len(chosen_targeted) < eff_targeted_n:
        leftover = [r for r in remaining if str(r["chart_id"]) not in chosen_ids]
        rng.shuffle(leftover)
        for rec in leftover[: eff_targeted_n - len(chosen_targeted)]:
            chosen_ids.add(str(rec["chart_id"]))
            chosen_targeted.append(dict(rec, sample_group="targeted", sample_reason="targeted_fill"))

    random_out = [dict(r, sample_group="random", sample_reason="uniform_random") for r in random_sample]
    return random_out, chosen_targeted


def _md_escape(text: str) -> str:
    return str(text or "").replace("|", r"\|").replace("\r", " ").replace("\n", " ").strip()


def _pct(num: int, den: int) -> str:
    return f"{(100.0 * num / max(1, den)):.1f}%"


def _render_audit_markdown(
    *,
    summary: Mapping[str, Any],
    random_rows: Sequence[Mapping[str, Any]],
    targeted_rows: Sequence[Mapping[str, Any]],
) -> str:
    n_rc = int(summary["valid_rc_total"])
    lines: list[str] = [
        "# Liquid-Mania v4.3 Gate G0 — MMA-Native Hierarchical Tag Audit (100 Real RC Charts)",
        "",
        "> **Gate G0 Status**: Dry-run audit ONLY (`sidecar_v4.parquet` untouched).  ",
        f"> **Valid Non-Vibro RC Corpus (`PURE_RC` + `DECO_LN`)**: `{n_rc:,}` charts (out of `{summary['total_charts']:,}` canonical charts; MMA ok: `{summary['mma_patterns_ok_rc']:,}` / `{n_rc:,}`).  ",
        f"> **Audit Sample**: `{len(random_rows)}` Uniform Random + `{len(targeted_rows)}` Targeted Edge Cases = `{len(random_rows) + len(targeted_rows)}` charts (`seed={summary['seed']}`).",
        "",
        "---",
        "",
        "## 1. Global Corpus Distribution (Valid Non-Vibro RC)",
        "",
        "### 1.1 Major Classes (Strictly Mutually Exclusive)",
        "",
        "| Major | Count | Share | Tech Count | Tech Rate within Major |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    major_counts = summary["major_counts"]
    major_tech_counts = summary["major_tech_counts"]
    for maj in (*STYLE_MAJORS, "auto"):
        cnt = int(major_counts.get(maj, 0))
        t_cnt = int(major_tech_counts.get(maj, 0))
        lines.append(f"| `{maj}` | {cnt:,} | {_pct(cnt, n_rc)} | {t_cnt:,} | {_pct(t_cnt, cnt) if cnt else '0.0%'} |")

    lines.extend(
        [
            "",
            "### 1.2 Hierarchical Cross-Tab (`Major × Subtype × Tech`)",
            "",
            "| Major | Subtype | Total | Corpus Share | Non-Tech | + Tech | Tech Share |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    combo = summary["major_subtype_tech_counts"]
    for maj in STYLE_MAJORS:
        for sub in (*STYLE_SUBTYPES_BY_MAJOR[maj], "(major-only)"):
            sub_key = None if sub == "(major-only)" else sub
            c_no = int(combo.get(f"{maj}|{sub_key or 'none'}|False", 0))
            c_yes = int(combo.get(f"{maj}|{sub_key or 'none'}|True", 0))
            tot = c_no + c_yes
            lines.append(
                f"| `{maj}` | `{sub}` | {tot:,} | {_pct(tot, n_rc)} | {c_no:,} | {c_yes:,} | {_pct(c_yes, tot) if tot else '0.0%'} |"
            )
    auto_cnt = int(major_counts.get("auto", 0))
    if auto_cnt > 0:
        lines.append(f"| `auto` | `(uncategorised)` | {auto_cnt:,} | {_pct(auto_cnt, n_rc)} | {auto_cnt:,} | 0 | 0.0% |")

    lines.extend(
        [
            "",
            "### 1.3 Tech Provenance & Legacy v4.1 Comparison",
            "",
            f"- **v4.3 Overall `tech` rate**: `{summary['tech_total']:,} / {n_rc:,}` (**{_pct(int(summary['tech_total']), n_rc)}**) vs legacy v4.1 flat `tech`: `{summary['old_v41_tech_total']:,} / {n_rc:,}` (**{_pct(int(summary['old_v41_tech_total']), n_rc)}**).",
            f"- **v4.3 `tech` provenance**: MMA native `rc_mixed` = `{summary['tech_source_counts'].get('mma_mixed', 0):,}`, Jack `tech_pack` (`z_tech >= 0.45`) = `{summary['tech_source_counts'].get('jack_tech_pack_zett', 0):,}`.",
            f"- **v4.3 `stream ∩ jacks` overlap**: **`0`** (`0.0%`, strictly mutually exclusive!) vs legacy v4.1 `stream ∩ (chordjack ∪ minijack)`: `{summary['old_v41_stream_jack_overlap']:,}` (**{_pct(int(summary['old_v41_stream_jack_overlap']), n_rc)}**).",
            f"- **`DECO_LN` LN-hijack protection**: `{summary['deco_ln_total']:,}` `DECO_LN` charts analyzed rice-equivalent; `{summary['deco_ln_hijack_prevented']:,}` charts had `raw_category != rc_category` (e.g., LN-only `JS Density` / `Jacky WC` / `Release` prevented from hijacking RC classification!).",
            "",
            "### 1.4 Breakdown by `source_tier`",
            "",
            "| Source Tier | RC Charts | `stream` | `chordstream` | `jacks` | `tech` (v4.3) | `tech` (old v4.1) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for tier, stats in sorted(summary["by_source_tier"].items(), key=lambda kv: (-int(kv[1]["total"]), kv[0])):
        t_tot = int(stats["total"])
        lines.append(
            f"| `{tier}` | {t_tot:,} | {_pct(int(stats['stream']), t_tot)} | {_pct(int(stats['chordstream']), t_tot)} | "
            f"{_pct(int(stats['jacks']), t_tot)} | {_pct(int(stats['tech']), t_tot)} | {_pct(int(stats['old_v41_tech']), t_tot)} |"
        )

    def _append_table(title: str, rows: Sequence[Mapping[str, Any]], start_idx: int) -> None:
        lines.extend(
            [
                "",
                "---",
                "",
                f"## {title}",
                "",
                "| # | Artist - Title [Version] | Tier | Dan / SR | BPM | Mode (LN%) | MMA `rc_category` | Old v4.1 Tags | **New v4.3 (`major / subtype / tech`)** | Note / Stratum |",
                "| ---: | :--- | :--- | :--- | ---: | :--- | :--- | :--- | :--- | :--- |",
            ]
        )
        for offset, r in enumerate(rows):
            idx = start_idx + offset
            song_label = _md_escape(f"{r['artist']} - {r['title']} [{r['version']}]")
            if len(song_label) > 68:
                song_label = song_label[:65] + "..."
            dan_sr = f"{r['dan_tier'] or '-'} / {float(r['sunny_sr']):.2f}★"
            bpm_s = f"{float(r['dominant_bpm']):.0f}" if r["dominant_bpm"] else "-"
            mode_s = f"{r['chart_mode_v4']} ({float(r['ln_ratio']) * 100:.1f}%)" if r["ln_ratio"] > 0 else str(r["chart_mode_v4"])
            mma_cat = _md_escape(str(r["rc_category"] or "Uncategorised"))
            if r["deco_ln_hijack_prevented"] and r["raw_category"]:
                mma_cat = f"{mma_cat} *(raw: {_md_escape(str(r['raw_category']))})*"
            old_tags = ", ".join(r["old_v41_tags"]) if r["old_v41_tags"] else "-"
            new_v43 = f"**{r['v43_label']}**"
            note = _md_escape(str(r["sample_reason"]))
            if r["tech_source"] not in ("none", "mma_mixed"):
                note = f"{note}; {r['tech_source']}" if note else str(r["tech_source"])
            lines.append(
                f"| {idx} | {song_label} | `{r['source_tier']}` | {dan_sr} | {bpm_s} | {mode_s} | `{mma_cat}` | `{old_tags}` | {new_v43} | {note} |"
            )

    _append_table(f"2. Part A — {len(random_rows)} Pure Uniform-Random RC Charts", random_rows, 1)
    _append_table(f"3. Part B — {len(targeted_rows)} Targeted Edge-Case RC Charts", targeted_rows, len(random_rows) + 1)
    lines.append("")
    return "\n".join(lines)


def run_v43_tag_audit(
    *,
    canonical_dir: Path,
    out_md: Path,
    out_json: Path | None = None,
    mma_dir: Path = Path(r"E:\liquid_mania_v4\_deps\osumania_map_analyser"),
    mma_bridge: Path = _DEFAULT_MMA_BRIDGE,
    random_n: int = 70,
    targeted_n: int = 30,
    seed: int = 43,
    mma_workers: int = 12,
    batch_size: int = 1000,
    scratch_dir: Path | None = None,
    extract_if_missing: bool = True,
    force_extract: bool = False,
) -> dict[str, Any]:
    """Run dry-run v4.3 MMA hierarchical style labeling & write the 100-chart Gate G0 audit."""
    canonical_dir = Path(canonical_dir)
    patterns_path = canonical_dir / "mma_patterns_v4_3.parquet"
    if extract_if_missing or force_extract:
        extract_mma_patterns_v43(
            canonical_dir=canonical_dir,
            mma_dir=mma_dir,
            mma_bridge=mma_bridge,
            out_parquet=patterns_path,
            mma_workers=mma_workers,
            batch_size=batch_size,
            scratch_dir=scratch_dir,
            force=force_extract,
        )
    if not patterns_path.is_file():
        raise FileNotFoundError(f"Missing {patterns_path}; run with extract_if_missing=True")

    charts_tbl = pq.read_table(
        canonical_dir / "charts.parquet",
        columns=["chart_id", "split", "source_tier", "duration_sec", "ln_ratio", "title", "artist", "version"],
    )
    sidecar_tbl = pq.read_table(
        canonical_dir / "sidecar_v4.parquet",
        columns=["chart_id", "sunny_sr", "dan_tier", "is_vibro_spam", "chart_mode_v4", "tags"],
    )
    mma_raw_tbl = pq.read_table(
        canonical_dir / "mma_raw_v4.parquet",
        columns=["chart_id", "dominant_bpm", "subtype_20d_json", "etterna_8d_json"],
    )
    pat_tbl = pq.read_table(patterns_path)

    charts_by_id = {str(r["chart_id"]): r for r in charts_tbl.to_pylist()}
    sidecar_by_id = {str(r["chart_id"]): r for r in sidecar_tbl.to_pylist()}
    mma_raw_by_id = {str(r["chart_id"]): r for r in mma_raw_tbl.to_pylist()}
    pat_by_id = {str(r["chart_id"]): r for r in pat_tbl.to_pylist()}

    rc_records: list[dict[str, Any]] = []
    major_counts: Counter[str] = Counter()
    major_tech_counts: Counter[str] = Counter()
    combo_counts: Counter[str] = Counter()
    tech_source_counts: Counter[str] = Counter()
    by_tier: dict[str, Counter[str]] = defaultdict(Counter)

    mma_patterns_ok_rc = 0
    old_v41_tech_total = 0
    old_v41_stream_jack_overlap = 0
    deco_ln_total = 0
    deco_ln_hijack_prevented = 0

    for cid in sorted(charts_by_id.keys()):
        ch = charts_by_id[cid]
        sc = sidecar_by_id.get(cid)
        if sc is None:
            continue
        mode = str(sc["chart_mode_v4"])
        if mode not in _RC_MODES or bool(sc["is_vibro_spam"]):
            continue

        mr = mma_raw_by_id.get(cid) or {}
        pt = pat_by_id.get(cid) or {}
        pat_ok = bool(pt.get("ok"))
        if pat_ok:
            mma_patterns_ok_rc += 1

        ett_8d: Mapping[str, Any] | None = None
        raw_ett_s = mr.get("etterna_8d_json")
        if isinstance(raw_ett_s, str) and raw_ett_s.strip():
            try:
                parsed = json.loads(raw_ett_s)
                if isinstance(parsed, Mapping):
                    ett_8d = parsed
            except json.JSONDecodeError:
                ett_8d = None

        imp_clusters: list[dict[str, Any]] = []
        raw_cl_s = pt.get("rc_important_clusters_json")
        if isinstance(raw_cl_s, str) and raw_cl_s.strip():
            try:
                parsed_cl = json.loads(raw_cl_s)
                if isinstance(parsed_cl, list):
                    imp_clusters = parsed_cl
            except json.JSONDecodeError:
                imp_clusters = []

        sub_20d: Mapping[str, Any] | None = None
        raw_sub_s = mr.get("subtype_20d_json")
        if isinstance(raw_sub_s, str) and raw_sub_s.strip():
            try:
                parsed_sub = json.loads(raw_sub_s)
                if isinstance(parsed_sub, Mapping):
                    sub_20d = parsed_sub
            except json.JSONDecodeError:
                sub_20d = None

        if pat_ok:
            cond, tech_src = derive_v43_hierarchical_style_with_reason(
                rc_major=pt.get("rc_major"),
                rc_subtype=pt.get("rc_subtype"),
                rc_mixed=bool(pt.get("rc_mixed")),
                rc_important_clusters=imp_clusters,
                rc_category=pt.get("rc_category"),
                source_tier=str(ch["source_tier"]),
                etterna_8d=ett_8d,
                subtype_20d=sub_20d,
                title=str(ch["title"]),
                version=str(ch["version"]),
            )
        else:
            cond, tech_src = StyleCondition(), "none"

        maj_key = cond.major or "auto"
        major_counts[maj_key] += 1
        if cond.tech:
            major_tech_counts[maj_key] += 1
            tech_source_counts[tech_src] += 1
        combo_counts[f"{maj_key}|{cond.subtype or 'none'}|{cond.tech}"] += 1

        old_tags = [str(t) for t in (sc.get("tags") or [])]
        old_tag_set = set(old_tags)
        if "tech" in old_tag_set:
            old_v41_tech_total += 1
        if "stream" in old_tag_set and ("chordjack" in old_tag_set or "minijack" in old_tag_set):
            old_v41_stream_jack_overlap += 1

        tier = str(ch["source_tier"])
        by_tier[tier]["total"] += 1
        by_tier[tier][maj_key] += 1
        if cond.tech:
            by_tier[tier]["tech"] += 1
        if "tech" in old_tag_set:
            by_tier[tier]["old_v41_tech"] += 1

        raw_cat = pt.get("raw_category")
        rc_cat = pt.get("rc_category")
        hijack_prevented = False
        if mode == "DECO_LN":
            deco_ln_total += 1
            if pat_ok and raw_cat and rc_cat and str(raw_cat).strip() != str(rc_cat).strip():
                deco_ln_hijack_prevented += 1
                hijack_prevented = True

        rc_records.append(
            {
                "chart_id": cid,
                "split": str(ch["split"]),
                "source_tier": tier,
                "artist": str(ch["artist"]),
                "title": str(ch["title"]),
                "version": str(ch["version"]),
                "sunny_sr": float(sc["sunny_sr"]),
                "dan_tier": sc["dan_tier"],
                "dominant_bpm": float(mr.get("dominant_bpm") or 0.0),
                "chart_mode_v4": mode,
                "ln_ratio": float(ch["ln_ratio"]),
                "raw_category": raw_cat,
                "rc_category": rc_cat,
                "deco_ln_hijack_prevented": hijack_prevented,
                "old_v41_tags": old_tags,
                "v43_major": cond.major,
                "v43_subtype": cond.subtype,
                "v43_tech": cond.tech,
                "v43_label": cond.to_label_str(),
                "tech_source": tech_src,
            }
        )

    random_rows, targeted_rows = _select_audit_charts_70_30(
        rc_records,
        random_n=random_n,
        targeted_n=targeted_n,
        seed=seed,
    )

    summary: dict[str, Any] = {
        "total_charts": len(charts_by_id),
        "valid_rc_total": len(rc_records),
        "mma_patterns_ok_rc": mma_patterns_ok_rc,
        "seed": int(seed),
        "random_n": len(random_rows),
        "targeted_n": len(targeted_rows),
        "major_counts": {k: int(major_counts.get(k, 0)) for k in (*STYLE_MAJORS, "auto")},
        "major_tech_counts": {k: int(major_tech_counts.get(k, 0)) for k in (*STYLE_MAJORS, "auto")},
        "subtype_counts": {
            sub: sum(
                int(combo_counts.get(f"{maj}|{sub}|{t}", 0))
                for maj in STYLE_MAJORS
                for t in (False, True)
            )
            for sub in STYLE_SUBTYPES
        },
        "major_subtype_tech_counts": dict(sorted(combo_counts.items())),
        "tech_total": int(sum(major_tech_counts.values())),
        "tech_source_counts": dict(sorted(tech_source_counts.items())),
        "old_v41_tech_total": old_v41_tech_total,
        "old_v41_stream_jack_overlap": old_v41_stream_jack_overlap,
        "deco_ln_total": deco_ln_total,
        "deco_ln_hijack_prevented": deco_ln_hijack_prevented,
        "by_source_tier": {
            tier: {
                "total": int(c["total"]),
                "stream": int(c["stream"]),
                "chordstream": int(c["chordstream"]),
                "jacks": int(c["jacks"]),
                "auto": int(c["auto"]),
                "tech": int(c["tech"]),
                "old_v41_tech": int(c["old_v41_tech"]),
            }
            for tier, c in sorted(by_tier.items())
        },
        "audit_random_ids": [str(r["chart_id"]) for r in random_rows],
        "audit_targeted_ids": [str(r["chart_id"]) for r in targeted_rows],
    }

    md_text = _render_audit_markdown(
        summary=summary,
        random_rows=random_rows,
        targeted_rows=targeted_rows,
    )
    out_md = Path(out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md_text, encoding="utf-8")

    if out_json is not None:
        out_json = Path(out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Liquid-Mania v4.3 Pillar A / Gate G0 100-chart tag audit.")
    parser.add_argument("--canonical-dir", type=Path, required=True)
    parser.add_argument(
        "--mma-dir",
        type=Path,
        default=Path(r"E:\liquid_mania_v4\_deps\osumania_map_analyser"),
    )
    parser.add_argument("--mma-bridge", type=Path, default=_DEFAULT_MMA_BRIDGE)
    parser.add_argument("--random-n", type=int, default=70)
    parser.add_argument("--targeted-n", type=int, default=30)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--mma-workers", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument("--scratch-dir", type=Path, default=None)
    parser.add_argument("--force-extract", action="store_true")
    parser.add_argument("--out-md", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args(argv)

    summary = run_v43_tag_audit(
        canonical_dir=args.canonical_dir,
        out_md=args.out_md,
        out_json=args.out_json,
        mma_dir=args.mma_dir,
        mma_bridge=args.mma_bridge,
        random_n=args.random_n,
        targeted_n=args.targeted_n,
        seed=args.seed,
        mma_workers=args.mma_workers,
        batch_size=args.batch_size,
        scratch_dir=args.scratch_dir,
        extract_if_missing=True,
        force_extract=bool(args.force_extract),
    )
    print(json.dumps({k: v for k, v in summary.items() if not k.startswith("audit_")}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
