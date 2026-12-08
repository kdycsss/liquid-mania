"""Resumable batch SongFormer structure extractor (Blackwell G4 multi-GPU-worker) and v4.3 sidecar/section builder.

Usage (Colab Blackwell G4 — extracts all 9,478 webdataset songs in ~40 min with 4 GPU workers):
  python -m liquid_mania.v4.dataset.build_structure_cache extract \\
    --webdataset-dir /content/data/webdataset \\
    --songformer-dir /content/songformer_hf \\
    --out-dir /content/data/structure_v4_3 \\
    --gpu-workers 4

Usage (Build production sidecar_v4_3.parquet + section_labels_v4_3.parquet after extraction):
  python -m liquid_mania.v4.dataset.build_structure_cache build-tables \\
    --canonical-dir /content/data/canonical \\
    --structure-dir /content/data/structure_v4_3 \\
    --mma-dir /content/osumania_map_analyser
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Any
import uuid

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from liquid_mania.v4.dataset.audio_loader import decode_bytes_mono_48k
from liquid_mania.v4.dataset.audit_v43_tags import (
    _iter_lightweight_chart_notes_batches,
    _load_batch_tp_tuples,
    _run_patterns_only_batch_recursive,
    _serialize_minimal_osu_for_mma,
)
from liquid_mania.v4.dataset.build_sidecar import (
    _DEFAULT_MMA_BRIDGE,
    _write_table_atomic,
    derive_v43_hierarchical_style_with_reason,
)
from liquid_mania.v4.dataset.section_labeling import _slice_timing_points_for_section
from liquid_mania.v4.structure import (
    StructureFeatures,
    refine_sections_edm_safe,
)
from liquid_mania.v4.timing.interface import BeatGrid, RedLine


def _extract_worker(
    worker_id: int,
    rows: list[dict[str, Any]],
    webdataset_dir: str,
    songformer_dir: str,
    out_dir: str,
    device: str,
) -> dict[str, Any]:
    """Independent process holding one SongFormer instance (~2.5 GiB VRAM on Blackwell G4)."""
    from liquid_mania.v4.structure_songformer import SongFormerExtractor

    wd_path = Path(webdataset_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    extractor = SongFormerExtractor(songformer_dir, device=device)
    t0 = time.perf_counter()
    ok = 0
    failed = 0
    open_shards: dict[str, Any] = {}

    try:
        for i, row in enumerate(rows, 1):
            sha = str(row["audio_sha256"])
            dest = out_path / f"{sha}.npz"
            if dest.is_file():
                ok += 1
                continue
            shard_name = str(row["shard_name"])
            fh = open_shards.get(shard_name)
            if fh is None:
                fh = open(wd_path / shard_name, "rb")
                open_shards[shard_name] = fh
            try:
                fh.seek(int(row["offset_bytes"]))
                raw_bytes = fh.read(int(row["size_bytes"]))
                wav_48k = decode_bytes_mono_48k(raw_bytes)
                sf = extractor.extract_from_waveform_48k(wav_48k)
                sf.save_npz(dest)
                ok += 1
            except Exception as exc:
                failed += 1
                if failed <= 10:
                    print(f"[sf-w{worker_id}] FAIL {sha[:10]}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)

            if i % 50 == 0 or i == len(rows):
                dt = max(time.perf_counter() - t0, 1e-3)
                rate = ok / dt
                eta_min = (len(rows) - i) / max(rate, 1e-3) / 60.0
                print(
                    f"[sf-w{worker_id}] {i}/{len(rows)} ok={ok} fail={failed} ({rate:.2f} song/s, ETA {eta_min:.1f}m)",
                    file=sys.stderr,
                    flush=True,
                )
    finally:
        for fh in open_shards.values():
            try:
                fh.close()
            except Exception:
                pass
    return {"worker_id": worker_id, "ok": ok, "failed": failed}


def extract_structure_cache(
    *,
    webdataset_dir: Path,
    songformer_dir: Path,
    out_dir: Path,
    gpu_workers: int = 4,
    device: str = "cuda",
    max_songs: int = 0,
) -> dict[str, Any]:
    """Resumable multi-worker extraction of SongFormer StructureFeatures (.npz) across all songs."""
    webdataset_dir = Path(webdataset_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    idx_tbl = pq.read_table(webdataset_dir / "audio_index.parquet")
    all_rows = idx_tbl.to_pylist()
    all_rows.sort(key=lambda r: (str(r["shard_name"]), int(r["offset_bytes"])))

    existing = {p.stem for p in out_dir.glob("*.npz")}
    pending = [r for r in all_rows if str(r["audio_sha256"]) not in existing]
    if max_songs > 0:
        pending = pending[: int(max_songs)]

    print(
        f"[build_structure_cache] total_index={len(all_rows)} existing={len(existing)} pending={len(pending)} workers={gpu_workers}",
        file=sys.stderr,
        flush=True,
    )
    if not pending:
        return {"total_index": len(all_rows), "existing": len(existing), "extracted": 0, "failed": 0}

    t0 = time.perf_counter()
    eff_workers = max(1, min(int(gpu_workers), len(pending)))

    if eff_workers == 1:
        res_list = [_extract_worker(0, pending, str(webdataset_dir), str(songformer_dir), str(out_dir), device)]
    else:
        ctx = mp.get_context("spawn")
        # Interleave shards cleanly so each worker reads sequential disk blocks
        chunks = [pending[w::eff_workers] for w in range(eff_workers)]
        with ctx.Pool(processes=eff_workers) as pool:
            async_res = [
                pool.apply_async(
                    _extract_worker,
                    args=(w, chunks[w], str(webdataset_dir), str(songformer_dir), str(out_dir), device),
                )
                for w in range(eff_workers)
            ]
            res_list = [ar.get() for ar in async_res]

    ok_tot = sum(r["ok"] for r in res_list)
    fail_tot = sum(r["failed"] for r in res_list)
    elapsed = time.perf_counter() - t0
    summary = {
        "total_index": len(all_rows),
        "existing_before": len(existing),
        "extracted_ok": ok_tot,
        "failed": fail_tot,
        "total_cached_now": len(list(out_dir.glob("*.npz"))),
        "elapsed_sec": round(elapsed, 1),
    }
    print(f"[build_structure_cache] DONE: {json.dumps(summary)}", file=sys.stderr, flush=True)
    return summary


def sidecar_v43_pa_schema() -> pa.Schema:
    """PyArrow schema for sidecar_v4_3.parquet (extends sidecar_v4 with hierarchical style columns)."""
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


def section_labels_v43_pa_schema() -> pa.Schema:
    """PyArrow schema for section_labels_v4_3.parquet (per-section REST + MMA labels per chart)."""
    return pa.schema(
        [
            pa.field("chart_id", pa.string(), nullable=False),
            pa.field("audio_sha256", pa.string(), nullable=False),
            pa.field("n_sections", pa.int32(), nullable=False),
            pa.field("n_rest", pa.int32(), nullable=False),
            pa.field("n_edm_subsplit", pa.int32(), nullable=False),
            pa.field("sections_json", pa.string(), nullable=False),
        ]
    )


def build_v43_sidecar_and_section_tables(
    *,
    canonical_dir: Path,
    structure_dir: Path,
    mma_dir: Path = Path(r"E:\liquid_mania_v4\_deps\osumania_map_analyser"),
    mma_bridge: Path = _DEFAULT_MMA_BRIDGE,
    mma_workers: int = 12,
    batch_size: int = 500,
    scratch_dir: Path | None = None,
) -> dict[str, Any]:
    """Build production sidecar_v4_3.parquet and section_labels_v4_3.parquet without touching sidecar_v4.parquet."""
    canonical_dir = Path(canonical_dir)
    structure_dir = Path(structure_dir)

    charts_tbl = pq.read_table(canonical_dir / "charts.parquet")
    sidecar_tbl = pq.read_table(canonical_dir / "sidecar_v4.parquet")
    mma_raw_tbl = pq.read_table(canonical_dir / "mma_raw_v4.parquet")
    pat_tbl = pq.read_table(canonical_dir / "mma_patterns_v4_3.parquet")

    charts_by_id = {str(r["chart_id"]): r for r in charts_tbl.to_pylist()}
    sidecar_by_id = {str(r["chart_id"]): r for r in sidecar_tbl.to_pylist()}
    mma_raw_by_id = {str(r["chart_id"]): r for r in mma_raw_tbl.to_pylist()}
    pat_by_id = {str(r["chart_id"]): r for r in pat_tbl.to_pylist()}

    # 1. Build sidecar_v4_3.parquet across ALL canonical charts
    sc43_rows: list[dict[str, Any]] = []
    rc_eligible_ids: set[str] = set()
    major_ctr: Counter[str] = Counter()
    tech_ctr = 0

    for cid in sorted(charts_by_id.keys()):
        ch = charts_by_id[cid]
        sc = sidecar_by_id[cid]
        mr = mma_raw_by_id.get(cid) or {}
        pt = pat_by_id.get(cid) or {}

        ett_8d = None
        if isinstance(mr.get("etterna_8d_json"), str) and mr["etterna_8d_json"].strip():
            try:
                ett_8d = json.loads(mr["etterna_8d_json"])
            except json.JSONDecodeError:
                ett_8d = None
        sub_20d = None
        if isinstance(mr.get("subtype_20d_json"), str) and mr["subtype_20d_json"].strip():
            try:
                sub_20d = json.loads(mr["subtype_20d_json"])
            except json.JSONDecodeError:
                sub_20d = None

        if pt.get("ok"):
            cond, tsrc = derive_v43_hierarchical_style_with_reason(
                rc_major=pt.get("rc_major"),
                rc_subtype=pt.get("rc_subtype"),
                rc_mixed=bool(pt.get("rc_mixed")),
                rc_category=pt.get("rc_category"),
                source_tier=str(ch["source_tier"]),
                etterna_8d=ett_8d,
                subtype_20d=sub_20d,
                title=str(ch["title"]),
                version=str(ch["version"]),
            )
        else:
            from liquid_mania.v4.dataset.schema import StyleCondition

            cond, tsrc = StyleCondition(), "none"

        # Structured tag tokens stored in `tags` list for easy downstream inspection
        toks: list[str] = []
        if cond.major:
            toks.append(f"major:{cond.major}")
        if cond.subtype:
            toks.append(f"sub:{cond.subtype}")
        if cond.tech:
            toks.append("style:tech")

        mode = str(sc["chart_mode_v4"])
        if mode in ("PURE_RC", "DECO_LN") and not bool(sc["is_vibro_spam"]):
            rc_eligible_ids.add(cid)
            major_ctr[cond.major or "auto"] += 1
            if cond.tech:
                tech_ctr += 1

        sc43_rows.append(
            {
                "chart_id": cid,
                "sunny_sr": float(sc["sunny_sr"]),
                "sunny_sr_rates": [float(v) for v in sc["sunny_sr_rates"]],
                "dan_tier": sc["dan_tier"],
                "is_vibro_spam": bool(sc["is_vibro_spam"]),
                "ln_median_beats": float(sc["ln_median_beats"]),
                "ln_stub_frac_095": float(sc["ln_stub_frac_095"]),
                "chart_mode_v4": mode,
                "style_major": cond.major,
                "style_subtype": cond.subtype,
                "style_tech": bool(cond.tech),
                "tech_source": tsrc,
                "tags": toks,
            }
        )

    _write_table_atomic(
        pa.Table.from_pylist(sc43_rows, schema=sidecar_v43_pa_schema()),
        canonical_dir / "sidecar_v4_3.parquet",
    )

    # 2. Build section_labels_v4_3.parquet for all RC charts whose audio has cached SongFormer .npz
    avail_shas = {p.stem for p in structure_dir.glob("*.npz")} if structure_dir.is_dir() else set()
    target_cids = {cid for cid in rc_eligible_ids if str(charts_by_id[cid]["audio_sha256"]) in avail_shas}

    tp_path = canonical_dir / "timing_points.parquet"
    base_tmp = Path(scratch_dir) if scratch_dir is not None else Path(os.environ.get("TEMP") or tempfile.gettempdir())
    work_dir = base_tmp / f"_lm_sec_build_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    work_dir.mkdir(parents=True, exist_ok=True)

    sec_rows: list[dict[str, Any]] = []
    sf_cache: dict[str, StructureFeatures] = {}
    t0 = time.perf_counter()
    total_sections = 0
    total_rest = 0
    total_subsplit = 0

    try:
        processed = 0
        for chart_batch in _iter_lightweight_chart_notes_batches(
            canonical_dir,
            batch_size=max(1, int(batch_size)),
            only_chart_ids=target_cids,
        ):
            batch_cids = [cid for cid, _ in chart_batch if cid in charts_by_id]
            batch_tps = _load_batch_tp_tuples(tp_path, batch_cids)

            # Refine sections for entire batch & collect inline MMA items across ALL charts in batch!
            refined_by_cid: dict[str, list[Any]] = {}
            mma_items: list[dict[str, Any]] = []

            for cid, notes in chart_batch:
                ch = charts_by_id[cid]
                sha = str(ch["audio_sha256"])
                sf = sf_cache.get(sha)
                if sf is None:
                    sf = StructureFeatures.load_npz(structure_dir / f"{sha}.npz")
                    if len(sf_cache) > 1000:
                        sf_cache.clear()
                    sf_cache[sha] = sf

                tps = batch_tps.get(cid, [])
                redlines: list[RedLine] = []
                last_t = -1e18
                for tp in tps:
                    if not bool(tp[6]):
                        continue
                    t_ms, bl = float(tp[0]), float(tp[1])
                    if not (math.isfinite(bl) and math.isfinite(t_ms) and bl >= 30.0):
                        continue
                    meter = max(1, int(tp[2] or 4))
                    if t_ms <= last_t:
                        if redlines:
                            redlines[-1] = RedLine(time_ms=last_t, bpm=60000.0 / bl, meter=meter)
                        continue
                    redlines.append(RedLine(time_ms=t_ms, bpm=60000.0 / bl, meter=meter))
                    last_t = t_ms
                if not redlines:
                    redlines = [RedLine(time_ms=0.0, bpm=120.0, meter=4)]
                bg = BeatGrid(redlines)
                dur_s = max(float(sf.duration_sec), float(ch["duration_sec"]))
                n_bars = bg.num_bars(dur_s * 1000.0)
                bar_times = np.asarray([bg.bar_bounds_ms(b)[0] / 1000.0 for b in range(n_bars)], dtype=np.float64)
                note_times = np.asarray([n[0] / 1000.0 for n in notes], dtype=np.float64)

                refined = refine_sections_edm_safe(
                    sf,
                    note_times_sec=note_times,
                    bar_times_sec=bar_times,
                    min_section_sec=4.0,
                )
                refined_by_cid[cid] = refined

                sorted_notes = sorted(notes, key=lambda n: (n[0], n[2]))
                for sec in refined:
                    if sec.is_rest or sec.duration_sec < 4.0:
                        continue
                    s_ms, e_ms = sec.start_sec * 1000.0, sec.end_sec * 1000.0
                    s_notes = [n for n in sorted_notes if s_ms <= n[0] < e_ms]
                    if len(s_notes) < 16:
                        continue
                    s_tps = _slice_timing_points_for_section(tps, s_ms, e_ms)
                    key = f"{cid}:{sec.index}"
                    mma_items.append(
                        {
                            "chart_id": key,
                            "osu_hash": key,
                            "beatmap_id": "",
                            "osu_text": _serialize_minimal_osu_for_mma(ch, s_tps, s_notes),
                        }
                    )

            res_map = (
                _run_patterns_only_batch_recursive(
                    mma_items,
                    mma_dir=Path(mma_dir),
                    mma_bridge=Path(mma_bridge),
                    work_dir=work_dir,
                    mma_workers=max(1, int(mma_workers)),
                )
                if mma_items
                else {}
            )

            for cid in batch_cids:
                ch = charts_by_id[cid]
                mr = mma_raw_by_id.get(cid) or {}
                ett_8d = None
                if isinstance(mr.get("etterna_8d_json"), str) and mr["etterna_8d_json"].strip():
                    try:
                        ett_8d = json.loads(mr["etterna_8d_json"])
                    except json.JSONDecodeError:
                        ett_8d = None

                sec_dicts: list[dict[str, Any]] = []
                n_rest_c = 0
                n_sub_c = 0
                for sec in refined_by_cid[cid]:
                    if sec.was_edm_subsplit:
                        n_sub_c += 1
                    if sec.is_rest:
                        n_rest_c += 1
                        sec_dicts.append(
                            {
                                "start_sec": round(sec.start_sec, 3),
                                "end_sec": round(sec.end_sec, 3),
                                "sf_label": sec.sf_label,
                                "mode": "rest",
                                "major": None,
                                "subtype": None,
                                "tech": False,
                            }
                        )
                        continue
                    rec = res_map.get(f"{cid}:{sec.index}")
                    if rec and rec.get("ok"):
                        cond, _ = derive_v43_hierarchical_style_with_reason(
                            rc_major=rec.get("rc_major"),
                            rc_subtype=rec.get("rc_subtype"),
                            rc_mixed=bool(rec.get("rc_mixed")),
                            rc_category=rec.get("rc_category"),
                            source_tier=str(ch["source_tier"]),
                            etterna_8d=ett_8d,
                            subtype_20d=rec.get("rc_subtype_20d"),
                        )
                        mode_s = "auto" if cond.is_auto else "style"
                        sec_dicts.append(
                            {
                                "start_sec": round(sec.start_sec, 3),
                                "end_sec": round(sec.end_sec, 3),
                                "sf_label": sec.sf_label,
                                "mode": mode_s,
                                "major": cond.major,
                                "subtype": cond.subtype,
                                "tech": bool(cond.tech),
                            }
                        )
                    else:
                        sec_dicts.append(
                            {
                                "start_sec": round(sec.start_sec, 3),
                                "end_sec": round(sec.end_sec, 3),
                                "sf_label": sec.sf_label,
                                "mode": "auto",
                                "major": None,
                                "subtype": None,
                                "tech": False,
                            }
                        )

                total_sections += len(sec_dicts)
                total_rest += n_rest_c
                total_subsplit += n_sub_c
                sec_rows.append(
                    {
                        "chart_id": cid,
                        "audio_sha256": str(ch["audio_sha256"]),
                        "n_sections": len(sec_dicts),
                        "n_rest": n_rest_c,
                        "n_edm_subsplit": n_sub_c,
                        "sections_json": json.dumps(sec_dicts, separators=(",", ":")),
                    }
                )

            processed += len(batch_cids)
            print(
                f"[build_tables] Section-labeled {processed}/{len(target_cids)} RC charts in {time.perf_counter() - t0:.1f}s",
                file=sys.stderr,
                flush=True,
            )

        sec_rows.sort(key=lambda r: r["chart_id"])
        _write_table_atomic(
            pa.Table.from_pylist(sec_rows, schema=section_labels_v43_pa_schema()),
            canonical_dir / "section_labels_v4_3.parquet",
        )
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    return {
        "sidecar_v4_3_rows": len(sc43_rows),
        "rc_major_counts": dict(major_ctr),
        "rc_tech_count": tech_ctr,
        "section_labeled_charts": len(sec_rows),
        "total_sections": total_sections,
        "total_rest_sections": total_rest,
        "total_edm_subsplits": total_subsplit,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Liquid-Mania v4.3 SongFormer cache & v4.3 table builder.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ext = sub.add_parser("extract", help="Extract SongFormer StructureFeatures .npz across webdataset")
    p_ext.add_argument("--webdataset-dir", type=Path, required=True)
    p_ext.add_argument("--songformer-dir", type=Path, required=True)
    p_ext.add_argument("--out-dir", type=Path, required=True)
    p_ext.add_argument("--gpu-workers", type=int, default=4)
    p_ext.add_argument("--device", type=str, default="cuda")
    p_ext.add_argument("--max-songs", type=int, default=0)

    p_tbl = sub.add_parser("build-tables", help="Build sidecar_v4_3.parquet and section_labels_v4_3.parquet")
    p_tbl.add_argument("--canonical-dir", type=Path, required=True)
    p_tbl.add_argument("--structure-dir", type=Path, required=True)
    p_tbl.add_argument("--mma-dir", type=Path, default=Path(r"E:\liquid_mania_v4\_deps\osumania_map_analyser"))
    p_tbl.add_argument("--mma-bridge", type=Path, default=_DEFAULT_MMA_BRIDGE)
    p_tbl.add_argument("--mma-workers", type=int, default=12)
    p_tbl.add_argument("--batch-size", type=int, default=500)
    p_tbl.add_argument("--scratch-dir", type=Path, default=None)

    args = parser.parse_args(argv)
    if args.cmd == "extract":
        rep = extract_structure_cache(
            webdataset_dir=args.webdataset_dir,
            songformer_dir=args.songformer_dir,
            out_dir=args.out_dir,
            gpu_workers=args.gpu_workers,
            device=args.device,
            max_songs=args.max_songs,
        )
    else:
        rep = build_v43_sidecar_and_section_tables(
            canonical_dir=args.canonical_dir,
            structure_dir=args.structure_dir,
            mma_dir=args.mma_dir,
            mma_bridge=args.mma_bridge,
            mma_workers=args.mma_workers,
            batch_size=args.batch_size,
            scratch_dir=args.scratch_dir,
        )
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
