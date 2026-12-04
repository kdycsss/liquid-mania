"""Two-pass streaming canonical dataset builder for Liquid-Mania v4.

Ingests read-only osu!lazer library (F:\\osufile via LazerIndex.exe) and standalone
exports\\*.osz archives with strict Zip Slip / Zip Bomb / AI quarantine / bounded
streamed ffmpeg verification / leak-proof Stage A–D clustering & rate-clone collapse.

Zero torch, beat_this, ncps, liquid_mania.data, or liquid_mania.protocol imports.
"""

from __future__ import annotations

import argparse
from collections import Counter, OrderedDict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
import uuid
import zipfile
import zlib

import pyarrow as pa
import pyarrow.parquet as pq

from liquid_mania.v4.dataset.dedup import (
    assign_splits_and_collapse_rates,
    compute_rate_invariant_pattern_fps,
    detect_tournament_trait,
    load_holdout_manifest,
)
from liquid_mania.v4.dataset.osu_lossless import (
    LosslessOsuChart,
    OsuParseError,
    compute_grouped_rows_1ms,
    compute_has_nontrivial_hitsounds,
    parse_osu_lossless,
)
from liquid_mania.v4.dataset.schema import (
    DAN_TIERS,
    SOURCE_TIER_PRIORITY,
    SPLITS,
    charts_pa_schema,
    events_pa_schema,
    songs_pa_schema,
    timing_points_pa_schema,
)

_MAX_MEMBER_BYTES = 200 * 1024 * 1024  # 200 MB per archive member
_MAX_ARCHIVE_BYTES = 2 * 1024 * 1024 * 1024  # 2 GB compressed or cumulative streamed uncompressed
_STREAM_CHUNK_BYTES = 65536
_ROW_GROUP_SIZE = 131_072
_MAX_INT64 = (1 << 63) - 1

_AI_GENERAL_RE = re.compile(
    r"(?i)(mapperatorinator|liquid[-_ ]mania|\(ai\)|\bai[-_ ]generated\b)"
)
_AI_TITLE_RE = re.compile(
    r"(?i)(mapperatorinator|liquid[-_ ]mania|\bai[-_ ]generated\b)"
)
_TAG_SPLIT_RE = re.compile(r"[\s,;:|/\\()\[\]{}]+")
_DELETE_DIFF_RE = re.compile(r"(?i)\[delete.*\]")
_MARATHON_COURSE_GT300_RE = re.compile(r"(?i)\b(4[- ]?song|full\s+course|dan\s+course)\b")

_ORDINAL_TIERS = "|".join(re.escape(t) for t in DAN_TIERS if t[0].isdigit())
_NAMED_TIERS = "|".join(re.escape(t) for t in DAN_TIERS if not t[0].isdigit())
_DAN_SINGLE_RE = re.compile(
    rf"(?i)(\bdan\s*[~:-]?\s*reform\b|\bextra\s*dan\b|\b({_ORDINAL_TIERS})\s*dan\b|\b({_NAMED_TIERS})\s+(dan|training|practice)\b)"
)
_TECH_PACK_RE = re.compile(
    r"(?i)(\btech\s*map\b|\btechnical\s+complexes\b|\btech\s+pack\b|\bburst\s+tech\b|\bjack\s+complexes\b)"
)
_VALID_REALM_STATUSES = frozenset({"ranked", "loved", "approved", "qualified", "graveyard"})
_TIER_RANK: dict[str, int] = {t: idx for idx, t in enumerate(SOURCE_TIER_PRIORITY)}


def is_ai_quarantined(
    chart: LosslessOsuChart,
    *,
    archive_name: str = "",
    source_origin: str = "lazer",
) -> bool:
    """Post-parse AI-chart quarantine (catches Mapperatorinator/Liquid-Mania without false-flagging 'Ai')."""
    for field in (chart.creator, chart.tags, chart.version, archive_name):
        if field and _AI_GENERAL_RE.search(field):
            return True
    for title_field in (chart.title, chart.title_unicode):
        if title_field and _AI_TITLE_RE.search(title_field):
            return True
    if chart.creator.strip().lower() == "ai":
        tag_tokens = {tok.lower() for tok in _TAG_SPLIT_RE.split(chart.tags) if tok}
        if "ai" in tag_tokens or source_origin == "exports_osz":
            return True
    return False


def classify_source_tier(
    title: str,
    version: str,
    creator: str,
    archive_name: str,
    realm_status: str,
) -> str:
    """Deterministic source_tier precedence matching SPEC-canonical-dataset.md §3.5."""
    hay = f"{title} {version} {archive_name.replace('_', ' ')}"
    if _DAN_SINGLE_RE.search(hay):
        return "dan_single"
    if _TECH_PACK_RE.search(hay):
        return "tech_pack"
    if detect_tournament_trait(title, version, creator, archive_name):
        return "tournament"
    st = (realm_status or "").strip().lower()
    if st in _VALID_REALM_STATUSES:
        return st
    return "unsubmitted"


def _has_valid_redline(chart: LosslessOsuChart) -> bool:
    return any(
        tp.uninherited
        and math.isfinite(tp.time_ms)
        and math.isfinite(tp.beat_length_ms)
        and tp.beat_length_ms >= 30.0
        for tp in chart.timing_points
    )


def _is_safe_zip_member(name: str) -> bool:
    if not name or name.startswith("/") or name.startswith("\\") or ":" in name:
        return False
    norm = name.replace("\\", "/")
    parts = norm.split("/")
    if any(p == ".." for p in parts):
        return False
    return True


def _normalize_zip_key(name: str) -> str:
    return PurePosixPath(name.replace("\\", "/")).as_posix().lstrip("/").lower()


def _probe_audio_duration_ffmpeg(path: Path, timeout_sec: float = 30.0) -> tuple[float | None, str | None]:
    """Bounded streamed ffmpeg 48 kHz mono decode returning (duration_sec, error_reason)."""
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-vn",
        "-v",
        "error",
        "-i",
        str(path),
        "-ac",
        "1",
        "-ar",
        "48000",
        "-f",
        "f32le",
        "-t",
        "361.5",
        "-",
    ]
    timed_out = False
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    except FileNotFoundError:
        raise
    except OSError:
        return None, "corrupt_audio"

    def _on_timeout() -> None:
        nonlocal timed_out
        timed_out = True
        try:
            proc.kill()
        except OSError:
            pass

    timer = threading.Timer(timeout_sec, _on_timeout)
    timer.start()
    total_bytes = 0
    try:
        assert proc.stdout is not None
        while True:
            chunk = proc.stdout.read(_STREAM_CHUNK_BYTES)
            if not chunk:
                break
            total_bytes += len(chunk)
        rc = proc.wait()
    finally:
        timer.cancel()
        if proc.poll() is None:
            try:
                proc.kill()
                proc.wait()
            except OSError:
                pass
        if proc.stdout is not None:
            proc.stdout.close()

    if timed_out or rc != 0 or total_bytes < 4:
        return None, "corrupt_audio"

    dur_sec = float(total_bytes // 4) / 48000.0
    if dur_sec < 30.0:
        return None, "too_short"
    if dur_sec > 360.0:
        return None, "marathon_gt_360s"
    return dur_sec, None


def _coerce_pos_int(val: Any) -> int | None:
    if val is None:
        return None
    try:
        v = int(str(val).strip())
    except ValueError:
        return None
    return v if 0 < v <= _MAX_INT64 else None


def _hash_relpath(prefix: str, sha_hex: str) -> str:
    h = sha_hex.lower()
    return f"{prefix}/{h[0]}/{h[:2]}/{h}"


def _redirect_temp_env(scratch_dir: Path) -> None:
    scratch_dir.mkdir(parents=True, exist_ok=True)
    s = str(scratch_dir)
    os.environ["TMP"] = s
    os.environ["TEMP"] = s
    os.environ["TMPDIR"] = s
    tempfile.tempdir = s


@dataclass
class _AudioSourceInfo:
    audio_sha256: str
    source_root: str  # "lazer" | "extra_blobs"
    local_blob_relpath: str
    probe_path: Path


@dataclass
class _ChartLocator:
    source_origin: str  # "lazer" | "exports_osz"
    file_path: Path  # .osu path (lazer) or .osz archive path (exports_osz)
    member_name: str  # "" for lazer, zip member name for exports_osz
    archive_name: str  # "" for lazer, .osz filename for exports_osz
    member_header_offset: int = -1  # exact ZipInfo.header_offset for exports_osz


def _read_zip_member_streamed(
    zf: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    *,
    max_member_bytes: int,
    archive_bytes_used: int,
    max_archive_bytes: int,
) -> tuple[bytes | None, str | None, int]:
    """Read a zip member in 64 KB chunks enforcing both per-member and cumulative archive caps."""
    buf = bytearray()
    used = archive_bytes_used
    try:
        with zf.open(info, "r") as src:
            while True:
                chunk = src.read(_STREAM_CHUNK_BYTES)
                if not chunk:
                    break
                buf.extend(chunk)
                used += len(chunk)
                if len(buf) > max_member_bytes:
                    return None, "member_too_large", used
                if used > max_archive_bytes:
                    return None, "archive_invalid", used
    except (zipfile.BadZipFile, zlib.error, EOFError, RuntimeError, OSError):
        return None, "archive_invalid", used
    return bytes(buf), None, used


def _extract_audio_member_to_scratch(
    zf: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    probe_root: Path,
    lazer_files_dir: Path | None,
    *,
    max_member_bytes: int,
    archive_bytes_used: int,
    max_archive_bytes: int,
) -> tuple[_AudioSourceInfo | None, str | None, int]:
    """Stream an audio member to compute sha256 & materialize into scratch probe dir only if absent from lazer."""
    tmp_path = probe_root / f"_stream_{threading.get_ident()}.tmp"
    probe_root.mkdir(parents=True, exist_ok=True)
    hasher = hashlib.sha256()
    member_bytes = 0
    used = archive_bytes_used
    moved_or_cleaned = False
    try:
        try:
            with zf.open(info, "r") as src, open(tmp_path, "wb") as dst:
                while True:
                    chunk = src.read(_STREAM_CHUNK_BYTES)
                    if not chunk:
                        break
                    member_bytes += len(chunk)
                    used += len(chunk)
                    if member_bytes > max_member_bytes:
                        return None, "member_too_large", used
                    if used > max_archive_bytes:
                        return None, "archive_invalid", used
                    hasher.update(chunk)
                    dst.write(chunk)
        except (zipfile.BadZipFile, zlib.error, EOFError, RuntimeError, OSError):
            return None, "archive_invalid", used

        sha = hasher.hexdigest().lower()
        if lazer_files_dir is not None:
            lazer_blob = lazer_files_dir / sha[0] / sha[:2] / sha
            if lazer_blob.is_file():
                tmp_path.unlink(missing_ok=True)
                moved_or_cleaned = True
                return (
                    _AudioSourceInfo(
                        audio_sha256=sha,
                        source_root="lazer",
                        local_blob_relpath=_hash_relpath("files", sha),
                        probe_path=lazer_blob,
                    ),
                    None,
                    used,
                )

        dest_probe = probe_root / sha[0] / sha[:2] / sha
        dest_probe.parent.mkdir(parents=True, exist_ok=True)
        if dest_probe.exists():
            tmp_path.unlink(missing_ok=True)
        else:
            os.replace(tmp_path, dest_probe)
        moved_or_cleaned = True

        return (
            _AudioSourceInfo(
                audio_sha256=sha,
                source_root="extra_blobs",
                local_blob_relpath=_hash_relpath("extra_blobs", sha),
                probe_path=dest_probe,
            ),
            None,
            used,
        )
    finally:
        if not moved_or_cleaned:
            tmp_path.unlink(missing_ok=True)


def _run_lazer_indexer(lazer_dir: Path, lazer_index_bin: Path, scratch_dir: Path) -> list[dict[str, Any]]:
    realm_path = lazer_dir / "client.realm"
    if not realm_path.is_file():
        raise FileNotFoundError(f"client.realm not found at: {realm_path}")
    # Pre-flight read-open check to fail fast with actionable error if osu!lazer holds an exclusive lock
    try:
        with open(realm_path, "rb") as fh:
            fh.read(16)
    except OSError as exc:
        raise RuntimeError(
            f"Cannot read {realm_path} (is osu!lazer running and holding an exclusive lock?): {exc}"
        ) from exc

    if not lazer_index_bin.is_file():
        raise FileNotFoundError(
            f"LazerIndex.exe not found at {lazer_index_bin}. Stage it from E:\\liquid_mania_4k_shards\\_bin\\ first (never dotnet run)."
        )

    out_json = scratch_dir / "catalog_4k.json"
    cmd = [
        str(lazer_index_bin),
        "--lazer-dir",
        str(lazer_dir),
        "--out-json",
        str(out_json),
        "--keycount",
        "4",
        "--temp-dir",
        str(scratch_dir),
    ]
    subprocess.run(cmd, check=True)
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    return list(payload.get("charts") or [])


def _extract_candidate_meta(
    chart: LosslessOsuChart,
    *,
    chart_id: str,
    audio_sha256: str,
    source_origin: str,
    archive_name: str,
    realm_status: str,
    fallback_meta: dict[str, Any] | None,
    repaired_lns: int,
    locator: _ChartLocator,
) -> tuple[dict[str, Any] | None, str | None]:
    if is_ai_quarantined(chart, archive_name=archive_name, source_origin=source_origin):
        return None, "ai_quarantine"

    if len(chart.notes) < 50:
        return None, "too_few_notes"

    if not _has_valid_redline(chart):
        return None, "no_valid_redline"

    fb = fallback_meta or {}
    title = chart.title or str(fb.get("title") or "")
    title_u = chart.title_unicode or title
    artist = chart.artist or str(fb.get("artist") or "")
    artist_u = chart.artist_unicode or artist
    creator = chart.creator or str(fb.get("creator") or "")
    version = chart.version or str(fb.get("version") or "")
    audio_filename = chart.audio_filename or str(fb.get("audio_filename") or "")

    bid = chart.beatmap_id if chart.beatmap_id is not None else _coerce_pos_int(fb.get("beatmap_id"))
    bset_id = (
        chart.beatmapset_id
        if chart.beatmapset_id is not None
        else _coerce_pos_int(fb.get("beatmapset_id"))
    )

    source_tier = classify_source_tier(title, version, creator, archive_name, realm_status)
    fps = compute_rate_invariant_pattern_fps(chart.notes, keycount=4)
    n_notes = len(chart.notes)
    n_ln = sum(1 for n in chart.notes if n.is_ln)

    rec = {
        "chart_id": chart_id,
        "audio_sha256": audio_sha256,
        "pattern_fp": fps["pattern_fp"],
        "pattern_mid80_fp": fps["pattern_mid80_fp"],
        "pattern_anchors": fps["pattern_anchors"],
        "source_tier": source_tier,
        "keycount": 4,
        "note_count": n_notes,
        "grouped_rows_1ms": compute_grouped_rows_1ms(chart.notes),
        "ln_ratio": float(n_ln) / float(max(1, n_notes)),
        "overall_difficulty": float(chart.overall_difficulty),
        "hp_drain_rate": float(chart.hp_drain_rate),
        "preview_time_ms": int(chart.preview_time_ms),
        "audio_filename": audio_filename,
        "general_sample_set": chart.general_sample_set,
        "has_nontrivial_hitsounds": compute_has_nontrivial_hitsounds(chart.notes),
        "title": title,
        "title_unicode": title_u,
        "artist": artist,
        "artist_unicode": artist_u,
        "creator": creator,
        "version": version,
        "beatmap_id": bid,
        "beatmapset_id": bset_id,
        "source_origin": source_origin,
        "_repaired_lns": repaired_lns,
        "_locator": locator,
    }
    return rec, None


def _parse_lazer_chunk(
    args: tuple[str, list[dict[str, Any]]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Pure-stdlib parallel worker for Pass 1A lazer .osu parsing (zero torch imports)."""
    lazer_root_s, rows = args
    lazer_root = Path(lazer_root_s)
    local_candidates: list[dict[str, Any]] = []
    local_skips: Counter[str] = Counter()

    for row in rows:
        if not row.get("files_exist"):
            local_skips["missing_files"] += 1
            continue
        osu_hash = str(row.get("osu_hash") or "").strip().lower()
        aud_hash = str(row.get("audio_hash") or "").strip().lower()
        if len(osu_hash) < 2 or len(aud_hash) < 2:
            local_skips["missing_files"] += 1
            continue
        osu_path = lazer_root / "files" / osu_hash[0] / osu_hash[:2] / osu_hash
        aud_path = lazer_root / "files" / aud_hash[0] / aud_hash[:2] / aud_hash
        if not osu_path.is_file() or not aud_path.is_file():
            local_skips["missing_files"] += 1
            continue

        raw_osu = osu_path.read_bytes()
        chart_id = hashlib.sha256(raw_osu).hexdigest().lower()
        parse_stats: dict[str, int] = {}
        try:
            chart = parse_osu_lossless(raw_osu, stats=parse_stats)
        except OsuParseError as exc:
            local_skips[f"parse_{exc.reason}"] += 1
            continue

        loc = _ChartLocator(
            source_origin="lazer",
            file_path=osu_path,
            member_name="",
            archive_name="",
        )
        rec, skip = _extract_candidate_meta(
            chart,
            chart_id=chart_id,
            audio_sha256=aud_hash,
            source_origin="lazer",
            archive_name="",
            realm_status=str(row.get("status") or "unsubmitted"),
            fallback_meta=row,
            repaired_lns=parse_stats.get("repaired_degenerate_lns", 0),
            locator=loc,
        )
        if skip is not None:
            local_skips[skip] += 1
            continue
        assert rec is not None
        local_candidates.append(rec)

    return local_candidates, dict(local_skips)


def _write_table_atomic(table: pa.Table, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    pq.write_table(table, tmp_path, compression="zstd")
    os.replace(tmp_path, out_path)


def build_canonical_dataset(
    *,
    lazer_dir: Path | None,
    exports_dir: Path | None,
    holdout_manifest_path: Path,
    out_dir: Path,
    lazer_index_bin: Path = Path(r"E:\liquid_mania_v4\_bin\LazerIndex.exe"),
    scratch_dir: Path | None = None,
    dry_run: bool = False,
    seed: int = 42,
    val_ratio: float = 0.05,
    probe_workers: int = 8,
    allow_unmatched_holdout: bool = False,
) -> dict[str, Any]:
    """Run two-pass streaming canonical dataset build and return build_report dict."""
    if lazer_dir is None and exports_dir is None:
        raise ValueError("At least one of lazer_dir or exports_dir must be provided")

    out_dir = Path(out_dir)
    if scratch_dir is not None:
        # Isolate inside a run-scoped subdir so caller-owned shared scratch_dir is NEVER wiped!
        eff_scratch = Path(scratch_dir) / f"_lm_scratch_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    elif dry_run:
        eff_scratch = out_dir.parent / f"{out_dir.name}.dryrun_tmp"
    else:
        eff_scratch = out_dir / "_tmp"

    manifest = load_holdout_manifest(holdout_manifest_path)
    lazer_files_dir = (Path(lazer_dir) / "files") if lazer_dir is not None else None

    old_tmp = {k: os.environ.get(k) for k in ("TMP", "TEMP", "TMPDIR")}
    old_tempdir = tempfile.tempdir
    skip_reasons: Counter[str] = Counter()

    try:
        if os.name == "nt" or scratch_dir is not None or dry_run:
            _redirect_temp_env(eff_scratch)
        else:
            eff_scratch.mkdir(parents=True, exist_ok=True)

        candidates: list[dict[str, Any]] = []
        audio_sources: dict[str, _AudioSourceInfo] = {}

        # ---------------- PASS 1A: osu!lazer Realm catalog ----------------
        if lazer_dir is not None:
            t_p1a = time.perf_counter()
            lazer_root = Path(lazer_dir)
            catalog_rows = _run_lazer_indexer(lazer_root, Path(lazer_index_bin), eff_scratch)
            print(
                f"[build_canonical] Pass 1A: indexed {len(catalog_rows)} lazer 4K rows in {time.perf_counter() - t_p1a:.1f}s",
                file=sys.stderr,
                flush=True,
            )
            t_parse = time.perf_counter()
            if len(catalog_rows) >= 200:
                n_proc = min(8, max(2, os.cpu_count() or 4))
                chunk_sz = max(64, (len(catalog_rows) + n_proc * 4 - 1) // (n_proc * 4))
                chunks = [
                    (str(lazer_root), catalog_rows[i : i + chunk_sz])
                    for i in range(0, len(catalog_rows), chunk_sz)
                ]
                with ProcessPoolExecutor(max_workers=n_proc) as ppool:
                    for sub_cands, sub_skips in ppool.map(_parse_lazer_chunk, chunks):
                        candidates.extend(sub_cands)
                        skip_reasons.update(sub_skips)
            else:
                sub_cands, sub_skips = _parse_lazer_chunk((str(lazer_root), catalog_rows))
                candidates.extend(sub_cands)
                skip_reasons.update(sub_skips)

            for rec in candidates:
                aud_hash = str(rec["audio_sha256"])
                if aud_hash not in audio_sources:
                    audio_sources[aud_hash] = _AudioSourceInfo(
                        audio_sha256=aud_hash,
                        source_root="lazer",
                        local_blob_relpath=_hash_relpath("files", aud_hash),
                        probe_path=lazer_root / "files" / aud_hash[0] / aud_hash[:2] / aud_hash,
                    )
            print(
                f"[build_canonical] Pass 1A: parsed {len(candidates)} valid lazer candidates in {time.perf_counter() - t_parse:.1f}s",
                file=sys.stderr,
                flush=True,
            )

        # ---------------- PASS 1B: exports\*.osz standalone packs ----------------
        if exports_dir is not None:
            t_p1b = time.perf_counter()
            before_exp = len(candidates)
            exp_root = Path(exports_dir)
            probe_root = eff_scratch / "osz_probe"
            osz_files = sorted(
                p for p in exp_root.iterdir() if p.is_file() and p.suffix.lower() == ".osz"
            )
            for osz_path in osz_files:
                archive_name = osz_path.name
                try:
                    disk_size = osz_path.stat().st_size
                except OSError:
                    skip_reasons["archive_invalid"] += 1
                    continue
                if disk_size > _MAX_ARCHIVE_BYTES:
                    skip_reasons["archive_invalid"] += 1
                    continue

                try:
                    zf = zipfile.ZipFile(osz_path, "r")
                except (zipfile.BadZipFile, OSError):
                    skip_reasons["archive_invalid"] += 1
                    continue

                with zf:
                    safe_infos: list[zipfile.ZipInfo] = []
                    by_norm_key: dict[str, zipfile.ZipInfo] = {}
                    for info in zf.infolist():
                        if info.is_dir():
                            continue
                        if not _is_safe_zip_member(info.filename):
                            skip_reasons["zip_slip"] += 1
                            continue
                        safe_infos.append(info)
                        norm_k = _normalize_zip_key(info.filename)
                        if norm_k not in by_norm_key:
                            by_norm_key[norm_k] = info

                    osu_infos = [i for i in safe_infos if i.filename.lower().endswith(".osu")]
                    archive_bytes_used = 0
                    archive_audio_cache: dict[str, _AudioSourceInfo] = {}
                    archive_candidates: list[dict[str, Any]] = []
                    archive_audio_sources: dict[str, _AudioSourceInfo] = {}
                    archive_aborted = False

                    for oinfo in osu_infos:
                        if _DELETE_DIFF_RE.search(oinfo.filename):
                            skip_reasons["delete_diff"] += 1
                            continue

                        raw_osu, err, archive_bytes_used = _read_zip_member_streamed(
                            zf,
                            oinfo,
                            max_member_bytes=_MAX_MEMBER_BYTES,
                            archive_bytes_used=archive_bytes_used,
                            max_archive_bytes=_MAX_ARCHIVE_BYTES,
                        )
                        if err is not None:
                            skip_reasons[err] += 1
                            if err == "archive_invalid":
                                archive_aborted = True
                                break
                            continue
                        assert raw_osu is not None

                        parse_stats = {}
                        try:
                            chart = parse_osu_lossless(raw_osu, stats=parse_stats)
                        except OsuParseError as exc:
                            skip_reasons[f"parse_{exc.reason}"] += 1
                            continue

                        if _DELETE_DIFF_RE.search(chart.version):
                            skip_reasons["delete_diff"] += 1
                            continue

                        # Resolve AudioFilename relative to .osu parent dir first, then archive root
                        af = chart.audio_filename.strip()
                        if not af:
                            skip_reasons["missing_audio_in_osz"] += 1
                            continue
                        osu_parent = PurePosixPath(oinfo.filename.replace("\\", "/")).parent
                        rel_candidate = _normalize_zip_key(str(osu_parent / af)) if str(osu_parent) not in ("", ".") else _normalize_zip_key(af)
                        root_candidate = _normalize_zip_key(af)
                        audio_info = by_norm_key.get(rel_candidate) or by_norm_key.get(root_candidate)
                        if audio_info is None:
                            skip_reasons["missing_audio_in_osz"] += 1
                            continue

                        a_key = _normalize_zip_key(audio_info.filename)
                        src_info = archive_audio_cache.get(a_key)
                        if src_info is None:
                            src_info, a_err, archive_bytes_used = _extract_audio_member_to_scratch(
                                zf,
                                audio_info,
                                probe_root,
                                lazer_files_dir,
                                max_member_bytes=_MAX_MEMBER_BYTES,
                                archive_bytes_used=archive_bytes_used,
                                max_archive_bytes=_MAX_ARCHIVE_BYTES,
                            )
                            if a_err is not None:
                                skip_reasons[a_err] += 1
                                if a_err == "archive_invalid":
                                    archive_aborted = True
                                    break
                                continue
                            assert src_info is not None
                            archive_audio_cache[a_key] = src_info

                        chart_id = hashlib.sha256(raw_osu).hexdigest().lower()
                        loc = _ChartLocator(
                            source_origin="exports_osz",
                            file_path=osz_path,
                            member_name=oinfo.filename,
                            archive_name=archive_name,
                            member_header_offset=int(oinfo.header_offset),
                        )
                        rec, skip = _extract_candidate_meta(
                            chart,
                            chart_id=chart_id,
                            audio_sha256=src_info.audio_sha256,
                            source_origin="exports_osz",
                            archive_name=archive_name,
                            realm_status="unsubmitted",
                            fallback_meta=None,
                            repaired_lns=parse_stats.get("repaired_degenerate_lns", 0),
                            locator=loc,
                        )
                        if skip is not None:
                            skip_reasons[skip] += 1
                            continue
                        assert rec is not None
                        archive_candidates.append(rec)
                        if src_info.audio_sha256 not in archive_audio_sources:
                            archive_audio_sources[src_info.audio_sha256] = src_info

                    # Commit archive candidates/audio ONLY if archive completed without bomb/corruption!
                    if not archive_aborted:
                        candidates.extend(archive_candidates)
                        for sha_a, info_a in archive_audio_sources.items():
                            if sha_a not in audio_sources:
                                audio_sources[sha_a] = info_a
            print(
                f"[build_canonical] Pass 1B: parsed {len(candidates) - before_exp} valid exports candidates in {time.perf_counter() - t_p1b:.1f}s",
                file=sys.stderr,
                flush=True,
            )

        # ---------------- PASS 1C: Parallel bounded streamed ffmpeg verification ----------------
        referenced_audio = {str(c["audio_sha256"]) for c in candidates}
        verified_durations: dict[str, float] = {}
        audio_errors: dict[str, str] = {}

        if referenced_audio:
            if shutil.which("ffmpeg") is None:
                raise FileNotFoundError("ffmpeg executable not found on PATH; cannot verify canonical audio")
            t_p1c = time.perf_counter()
            n_aud = len(referenced_audio)
            done_aud = 0
            with ThreadPoolExecutor(max_workers=max(1, int(probe_workers))) as pool:
                fut_map = {
                    pool.submit(_probe_audio_duration_ffmpeg, audio_sources[sha].probe_path): sha
                    for sha in sorted(referenced_audio)
                }
                for fut in as_completed(fut_map):
                    sha = fut_map[fut]
                    dur, err = fut.result()
                    if err is not None:
                        audio_errors[sha] = err
                    else:
                        assert dur is not None
                        verified_durations[sha] = dur
                    done_aud += 1
                    if n_aud >= 500 and (done_aud % 2000 == 0 or done_aud == n_aud):
                        print(
                            f"[build_canonical] Pass 1C: probed {done_aud}/{n_aud} audio blobs in {time.perf_counter() - t_p1c:.1f}s",
                            file=sys.stderr,
                            flush=True,
                        )

        # Filter by verified duration & marathon policy (>300 s explicit course title)
        audio_valid_candidates: list[dict[str, Any]] = []
        for c in candidates:
            sha = str(c["audio_sha256"])
            if sha in audio_errors:
                skip_reasons[audio_errors[sha]] += 1
                continue
            dur_sec = verified_durations[sha]
            loc: _ChartLocator = c["_locator"]
            if dur_sec > 300.0 and _MARATHON_COURSE_GT300_RE.search(
                f"{c['title']} {c['version']} {loc.archive_name}"
            ):
                skip_reasons["marathon_course_gt_300s"] += 1
                continue
            c["duration_sec"] = dur_sec
            audio_valid_candidates.append(c)

        # Post-validation dedup by chart_id (intra-Realm + .osz) with deterministic tie-break
        best_by_cid: dict[str, dict[str, Any]] = {}

        def _cid_tiebreak(rec: dict[str, Any]) -> tuple[Any, ...]:
            loc_i: _ChartLocator = rec["_locator"]
            bid = rec["beatmap_id"]
            return (
                0 if rec["source_origin"] == "lazer" else 1,
                _TIER_RANK.get(str(rec["source_tier"]), len(SOURCE_TIER_PRIORITY)),
                1 if bid is None else 0,
                int(bid or 0),
                str(rec["audio_sha256"]),
                loc_i.archive_name,
                loc_i.member_name,
            )

        for rec in audio_valid_candidates:
            cid = str(rec["chart_id"])
            prev = best_by_cid.get(cid)
            if prev is None:
                best_by_cid[cid] = rec
            else:
                skip_reasons["duplicate_chart_id"] += 1
                if _cid_tiebreak(rec) < _cid_tiebreak(prev):
                    best_by_cid[cid] = rec

        deduped_candidates = [best_by_cid[k] for k in sorted(best_by_cid.keys())]

        # ---------------- PASS 1D: Leak-proof Stage A–D clustering, split & rate collapse ----------------
        surviving, dedup_report = assign_splits_and_collapse_rates(
            deduped_candidates,
            manifest,
            val_ratio=val_ratio,
            seed=seed,
            allow_unmatched_holdout=allow_unmatched_holdout,
        )
        if not dedup_report["zero_leak_pass"]:
            raise RuntimeError(
                f"Post-Step-3 zero_leak_pass FAILED: {dedup_report['leak_details'][:5]}"
            )

        repaired_total = sum(int(r.get("_repaired_lns", 0)) for r in surviving)
        full_report = {
            **dedup_report,
            "skip_reasons": dict(sorted(skip_reasons.items())),
            "repaired_degenerate_lns": repaired_total,
        }

        if dry_run:
            return full_report

        # ---------------- PASS 2: Zero-orphan materialization & streaming Parquet ----------------
        out_dir.mkdir(parents=True, exist_ok=True)

        # 1. Materialize surviving extra_blobs & write songs.parquet
        surviving_shas = sorted({str(r["audio_sha256"]) for r in surviving})
        song_rows: list[dict[str, Any]] = []
        for sha in surviving_shas:
            info = audio_sources[sha]
            if info.source_root == "extra_blobs":
                dest_blob = out_dir / info.local_blob_relpath
                dest_blob.parent.mkdir(parents=True, exist_ok=True)
                if not dest_blob.exists():
                    shutil.copy2(info.probe_path, dest_blob)
            song_rows.append(
                {
                    "audio_sha256": sha,
                    "source_root": info.source_root,
                    "local_blob_relpath": info.local_blob_relpath,
                    "duration_sec": float(verified_durations[sha]),
                }
            )
        _write_table_atomic(
            pa.Table.from_pylist(song_rows, schema=songs_pa_schema()),
            out_dir / "songs.parquet",
        )

        # 2. Write charts.parquet (sorted by chart_id)
        surviving.sort(key=lambda r: str(r["chart_id"]))
        chart_rows = [
            {
                "chart_id": r["chart_id"],
                "audio_sha256": r["audio_sha256"],
                "cluster_id": r["cluster_id"],
                "pattern_fp": r["pattern_fp"],
                "split": r["split"],
                "source_tier": r["source_tier"],
                "keycount": int(r["keycount"]),
                "duration_sec": float(r["duration_sec"]),
                "note_count": int(r["note_count"]),
                "grouped_rows_1ms": int(r["grouped_rows_1ms"]),
                "ln_ratio": float(r["ln_ratio"]),
                "overall_difficulty": float(r["overall_difficulty"]),
                "hp_drain_rate": float(r["hp_drain_rate"]),
                "preview_time_ms": int(r["preview_time_ms"]),
                "audio_filename": r["audio_filename"],
                "general_sample_set": r["general_sample_set"],
                "has_nontrivial_hitsounds": bool(r["has_nontrivial_hitsounds"]),
                "title": r["title"],
                "title_unicode": r["title_unicode"],
                "artist": r["artist"],
                "artist_unicode": r["artist_unicode"],
                "creator": r["creator"],
                "version": r["version"],
                "beatmap_id": r["beatmap_id"],
                "beatmapset_id": r["beatmapset_id"],
                "source_origin": r["source_origin"],
            }
            for r in surviving
        ]
        _write_table_atomic(
            pa.Table.from_pylist(chart_rows, schema=charts_pa_schema()),
            out_dir / "charts.parquet",
        )

        # 3. Stream events_{split}.parquet and timing_points.parquet in globally sorted chart_id order
        t_p2 = time.perf_counter()
        ev_schema = events_pa_schema()
        tp_schema = timing_points_pa_schema()

        ev_tmp_paths = {sp: out_dir / f"events_{sp}.parquet.tmp" for sp in SPLITS}
        tp_tmp_path = out_dir / "timing_points.parquet.tmp"
        ev_writers = {sp: pq.ParquetWriter(ev_tmp_paths[sp], ev_schema, compression="zstd") for sp in SPLITS}
        tp_writer = pq.ParquetWriter(tp_tmp_path, tp_schema, compression="zstd")

        def _empty_ev_cols() -> dict[str, list[Any]]:
            return {
                "chart_id": [],
                "start_time_ms": [],
                "end_time_ms": [],
                "lane": [],
                "is_ln": [],
                "hitsound": [],
                "normal_set": [],
                "addition_set": [],
                "sample_index": [],
                "volume": [],
                "filename": [],
            }

        def _empty_tp_cols() -> dict[str, list[Any]]:
            return {
                "chart_id": [],
                "tp_order": [],
                "time_ms": [],
                "beat_length_ms": [],
                "meter": [],
                "sample_set": [],
                "sample_index": [],
                "volume": [],
                "uninherited": [],
                "effects": [],
            }

        ev_cols: dict[str, dict[str, list[Any]]] = {sp: _empty_ev_cols() for sp in SPLITS}
        tp_cols: dict[str, list[Any]] = _empty_tp_cols()
        ev_written = {sp: False for sp in SPLITS}
        tp_written = False

        open_zips: OrderedDict[Path, tuple[zipfile.ZipFile, dict[int, zipfile.ZipInfo]]] = OrderedDict()
        try:
            n_surv = len(surviving)
            for idx_r, r in enumerate(surviving, 1):
                cid = str(r["chart_id"])
                sp = str(r["split"])
                loc_r: _ChartLocator = r["_locator"]
                if loc_r.source_origin == "lazer":
                    raw_osu = loc_r.file_path.read_bytes()
                else:
                    entry = open_zips.get(loc_r.file_path)
                    if entry is None:
                        if len(open_zips) >= 64:
                            _, (old_zf, _) = open_zips.popitem(last=False)
                            old_zf.close()
                        zfh = zipfile.ZipFile(loc_r.file_path, "r")
                        info_by_off = {int(zi.header_offset): zi for zi in zfh.infolist()}
                        entry = (zfh, info_by_off)
                        open_zips[loc_r.file_path] = entry
                    else:
                        open_zips.move_to_end(loc_r.file_path)
                    zf_handle, info_by_off = entry
                    zinfo = (
                        info_by_off.get(loc_r.member_header_offset)
                        if loc_r.member_header_offset >= 0
                        else zf_handle.getinfo(loc_r.member_name)
                    )
                    if zinfo is None:
                        raise RuntimeError(
                            f"Pass 2 missing ZipInfo offset={loc_r.member_header_offset} in {loc_r.file_path}"
                        )
                    raw_osu_opt, p2_err, _ = _read_zip_member_streamed(
                        zf_handle,
                        zinfo,
                        max_member_bytes=_MAX_MEMBER_BYTES,
                        archive_bytes_used=0,
                        max_archive_bytes=_MAX_ARCHIVE_BYTES,
                    )
                    if p2_err is not None or raw_osu_opt is None:
                        raise RuntimeError(
                            f"Pass 2 bounded read failed ({p2_err}) for {loc_r.member_name} in {loc_r.file_path}"
                        )
                    raw_osu = raw_osu_opt

                if hashlib.sha256(raw_osu).hexdigest().lower() != cid:
                    raise RuntimeError(f"Pass 2 SHA-256 mismatch for chart_id={cid} ({loc_r.file_path})")

                chart_p2 = parse_osu_lossless(raw_osu)
                ec = ev_cols[sp]
                n_notes_c = len(chart_p2.notes)
                if n_notes_c:
                    ec["chart_id"].extend([cid] * n_notes_c)
                    ec["start_time_ms"].extend(n.start_time_ms for n in chart_p2.notes)
                    ec["end_time_ms"].extend(n.end_time_ms for n in chart_p2.notes)
                    ec["lane"].extend(n.lane for n in chart_p2.notes)
                    ec["is_ln"].extend(n.is_ln for n in chart_p2.notes)
                    ec["hitsound"].extend(n.hitsound for n in chart_p2.notes)
                    ec["normal_set"].extend(n.normal_set for n in chart_p2.notes)
                    ec["addition_set"].extend(n.addition_set for n in chart_p2.notes)
                    ec["sample_index"].extend(n.sample_index for n in chart_p2.notes)
                    ec["volume"].extend(n.volume for n in chart_p2.notes)
                    ec["filename"].extend(n.filename for n in chart_p2.notes)

                if len(ec["chart_id"]) >= _ROW_GROUP_SIZE:
                    ev_writers[sp].write_table(pa.table(ec, schema=ev_schema), row_group_size=_ROW_GROUP_SIZE)
                    ev_cols[sp] = _empty_ev_cols()
                    ev_written[sp] = True

                ordered_tps = sorted(chart_p2.timing_points, key=lambda x: x.tp_order)
                n_tps_c = len(ordered_tps)
                if n_tps_c:
                    tp_cols["chart_id"].extend([cid] * n_tps_c)
                    tp_cols["tp_order"].extend(tp.tp_order for tp in ordered_tps)
                    tp_cols["time_ms"].extend(tp.time_ms for tp in ordered_tps)
                    tp_cols["beat_length_ms"].extend(tp.beat_length_ms for tp in ordered_tps)
                    tp_cols["meter"].extend(tp.meter for tp in ordered_tps)
                    tp_cols["sample_set"].extend(tp.sample_set for tp in ordered_tps)
                    tp_cols["sample_index"].extend(tp.sample_index for tp in ordered_tps)
                    tp_cols["volume"].extend(tp.volume for tp in ordered_tps)
                    tp_cols["uninherited"].extend(tp.uninherited for tp in ordered_tps)
                    tp_cols["effects"].extend(tp.effects for tp in ordered_tps)

                if len(tp_cols["chart_id"]) >= _ROW_GROUP_SIZE:
                    tp_writer.write_table(pa.table(tp_cols, schema=tp_schema), row_group_size=_ROW_GROUP_SIZE)
                    tp_cols = _empty_tp_cols()
                    tp_written = True

                if n_surv >= 500 and (idx_r % 3000 == 0 or idx_r == n_surv):
                    print(
                        f"[build_canonical] Pass 2: streamed {idx_r}/{n_surv} charts in {time.perf_counter() - t_p2:.1f}s",
                        file=sys.stderr,
                        flush=True,
                    )

            # Flush remaining buffers (or schema-valid 0-row tables for empty splits)
            for sp in SPLITS:
                if ev_cols[sp]["chart_id"] or not ev_written[sp]:
                    ev_writers[sp].write_table(
                        pa.table(ev_cols[sp], schema=ev_schema),
                        row_group_size=_ROW_GROUP_SIZE,
                    )
                    ev_cols[sp] = _empty_ev_cols()
                ev_writers[sp].close()
                os.replace(ev_tmp_paths[sp], out_dir / f"events_{sp}.parquet")

            if tp_cols["chart_id"] or not tp_written:
                tp_writer.write_table(
                    pa.table(tp_cols, schema=tp_schema),
                    row_group_size=_ROW_GROUP_SIZE,
                )
                tp_cols = _empty_tp_cols()
            tp_writer.close()
            os.replace(tp_tmp_path, out_dir / "timing_points.parquet")
        finally:
            for zfh, _ in open_zips.values():
                try:
                    zfh.close()
                except Exception:
                    pass
            for w in ev_writers.values():
                try:
                    w.close()
                except Exception:
                    pass
            try:
                tp_writer.close()
            except Exception:
                pass

        # 4. Atomically write build_report.json
        rep_tmp = out_dir / "build_report.json.tmp"
        rep_tmp.write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(rep_tmp, out_dir / "build_report.json")
        return full_report
    finally:
        # Restore temp env and clean ephemeral scratch_dir unconditionally (including Realm lock sidecars)
        for k, prev_v in old_tmp.items():
            if prev_v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev_v
        tempfile.tempdir = old_tempdir
        shutil.rmtree(eff_scratch, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Liquid-Mania v4 canonical Parquet dataset.")
    parser.add_argument("--lazer-dir", type=Path, default=None, help="Read-only osu!lazer root (e.g. F:\\osufile)")
    parser.add_argument("--exports-dir", type=Path, default=None, help="Standalone exports\\*.osz directory")
    parser.add_argument(
        "--lazer-index-bin",
        type=Path,
        default=Path(r"E:\liquid_mania_v4\_bin\LazerIndex.exe"),
        help="Path to staged LazerIndex.exe",
    )
    parser.add_argument("--holdout-manifest", type=Path, required=True, help="Path to benchmark_holdout.yaml")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output canonical directory on E:")
    parser.add_argument("--scratch-dir", type=Path, default=None, help="Optional ephemeral scratch dir")
    parser.add_argument("--dry-run", action="store_true", help="Audit counts & leaks to stdout with zero persistent writes")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--probe-workers", type=int, default=8)
    parser.add_argument("--allow-unmatched-holdout", action="store_true")
    args = parser.parse_args(argv)

    report = build_canonical_dataset(
        lazer_dir=args.lazer_dir,
        exports_dir=args.exports_dir,
        lazer_index_bin=args.lazer_index_bin,
        holdout_manifest_path=args.holdout_manifest,
        out_dir=args.out_dir,
        scratch_dir=args.scratch_dir,
        dry_run=args.dry_run,
        seed=args.seed,
        val_ratio=args.val_ratio,
        probe_workers=args.probe_workers,
        allow_unmatched_holdout=args.allow_unmatched_holdout,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report.get("zero_leak_pass") else 1


if __name__ == "__main__":
    sys.exit(main())
