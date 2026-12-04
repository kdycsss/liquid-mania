"""Resumable atomic Cloud WebDataset packager (--mode mix | --mode demucs) for Liquid-Mania v4.

- --mode mix: Packs genuine stereo 48 kHz Opus (default 112k) shards + PAX-safe audio_index.parquet
  covering all unique songs with >= 1 non-vibro chart across train, val, and benchmark_holdout.
- --mode demucs: Decodes genuine 44.1 kHz stereo via AudioLoader (local_ref or webdataset),
  separates 4 stems via shared separate_stereo_44k1_to_4stems_48k(..., offload_to_cpu=False) with
  one outer try/finally CPU offload, encodes 64k mono Opus stems, commits all 4 stems atomically
  into the same shard, and flushes demucs_index.parquet after every finalized shard.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any, Literal

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from liquid_mania.v4.dataset.audio_loader import (
    AudioLoader,
    offload_htdemucs_cache,
    separate_stereo_44k1_to_4stems_48k,
)
from liquid_mania.v4.dataset.schema import (
    STEM_ORDER,
    audio_index_pa_schema,
    demucs_index_pa_schema,
)

_MIX_SHARD_RE = re.compile(r"^shard_(\d+)\.tar$")
_DEMUCS_SHARD_RE = re.compile(r"^demucs_shard_(\d+)\.tar$")


def _cleanup_orphan_tmps(out_dir: Path) -> None:
    if not out_dir.is_dir():
        return
    for p in out_dir.iterdir():
        if p.is_file() and p.name.endswith(".tmp"):
            p.unlink(missing_ok=True)


def _write_table_atomic(table: pa.Table, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    pq.write_table(table, tmp_path, compression="zstd")
    os.replace(tmp_path, out_path)


def _encode_file_stereo_opus_48k(src_path: Path, *, bitrate: str = "112k", timeout_sec: float = 90.0) -> bytes:
    """Single direct ffmpeg pass encoding src_path -> genuine stereo 48 kHz Ogg-Opus bytes."""
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-vn",
        "-v",
        "error",
        "-i",
        str(src_path),
        "-ac",
        "2",
        "-ar",
        "48000",
        "-c:a",
        "libopus",
        "-b:a",
        str(bitrate),
        "-application",
        "audio",
        "-f",
        "ogg",
        "pipe:1",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=timeout_sec, check=False)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"ffmpeg stereo Opus encode timed out for {src_path}") from exc
    if proc.returncode != 0 or not proc.stdout:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg stereo Opus encode failed for {src_path} (rc={proc.returncode}): {err}")
    return proc.stdout


def _encode_f32_mono_opus_48k(wav_mono_48k: np.ndarray, *, bitrate: str = "64k", timeout_sec: float = 90.0) -> bytes:
    """Encode 1D float32 48 kHz mono PCM -> Ogg-Opus bytes via ffmpeg pipe."""
    pcm = np.ascontiguousarray(wav_mono_48k, dtype=np.float32).tobytes()
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-vn",
        "-v",
        "error",
        "-f",
        "f32le",
        "-ar",
        "48000",
        "-ac",
        "1",
        "-i",
        "pipe:0",
        "-c:a",
        "libopus",
        "-b:a",
        str(bitrate),
        "-application",
        "audio",
        "-f",
        "ogg",
        "pipe:1",
    ]
    try:
        proc = subprocess.run(cmd, input=pcm, capture_output=True, timeout=timeout_sec, check=False)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("ffmpeg mono stem Opus encode timed out") from exc
    if proc.returncode != 0 or not proc.stdout:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg mono stem Opus encode failed (rc={proc.returncode}): {err}")
    return proc.stdout


def _load_joined_charts_sidecar(canonical_dir: Path) -> list[dict[str, Any]]:
    """Load charts.parquet joined 1:1 with sidecar_v4.parquet; fail fast if sidecar missing or incomplete."""
    charts_path = canonical_dir / "charts.parquet"
    sidecar_path = canonical_dir / "sidecar_v4.parquet"
    if not charts_path.is_file():
        raise FileNotFoundError(f"Missing charts.parquet: {charts_path}")
    if not sidecar_path.is_file():
        raise FileNotFoundError(
            f"Missing sidecar_v4.parquet ({sidecar_path}); run build_sidecar before pack_webdataset"
        )

    c_tbl = pq.read_table(
        charts_path,
        columns=["chart_id", "audio_sha256", "split", "grouped_rows_1ms"],
    )
    s_tbl = pq.read_table(
        sidecar_path,
        columns=["chart_id", "is_vibro_spam", "chart_mode_v4"],
    )
    sidecar_map: dict[str, tuple[bool, str]] = {}
    for cid, is_v, mode_v4 in zip(
        s_tbl["chart_id"].to_pylist(),
        s_tbl["is_vibro_spam"].to_pylist(),
        s_tbl["chart_mode_v4"].to_pylist(),
    ):
        sidecar_map[str(cid)] = (bool(is_v), str(mode_v4))

    joined: list[dict[str, Any]] = []
    missing_cids: list[str] = []
    for cid, sha, sp, grows in zip(
        c_tbl["chart_id"].to_pylist(),
        c_tbl["audio_sha256"].to_pylist(),
        c_tbl["split"].to_pylist(),
        c_tbl["grouped_rows_1ms"].to_pylist(),
    ):
        cid_s = str(cid)
        s_val = sidecar_map.get(cid_s)
        if s_val is None:
            missing_cids.append(cid_s)
            continue
        joined.append(
            {
                "chart_id": cid_s,
                "audio_sha256": str(sha).lower(),
                "split": str(sp),
                "grouped_rows_1ms": int(grows),
                "is_vibro_spam": s_val[0],
                "chart_mode_v4": s_val[1],
            }
        )

    if missing_cids:
        raise ValueError(
            f"sidecar_v4.parquet is missing {len(missing_cids)} chart_id(s) present in charts.parquet "
            f"(first 5: {missing_cids[:5]})"
        )
    return joined


def _finalize_pax_shard(
    out_dir: Path,
    shard_name: str,
    members: list[tuple[str, bytes]],
) -> dict[str, tuple[int, int]]:
    """Write PAX-format .tar atomically (.tmp -> os.replace) and return {member_name: (offset_data, size)}."""
    final_path = out_dir / shard_name
    tmp_path = out_dir / f"{shard_name}.tmp"
    with tarfile.open(tmp_path, "w", format=tarfile.PAX_FORMAT) as tf:
        for name, data in members:
            ti = tarfile.TarInfo(name=name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))

    offsets: dict[str, tuple[int, int]] = {}
    with tarfile.open(tmp_path, "r") as tf:
        for info in tf.getmembers():
            offsets[info.name] = (int(info.offset_data), int(info.size))

    os.replace(tmp_path, final_path)
    return offsets


def pack_mix_webdataset(
    *,
    canonical_dir: Path,
    lazer_dir: Path | None,
    out_dir: Path,
    bitrate: str = "112k",
    max_shard_mb: float = 512.0,
    workers: int = 1,
) -> dict[str, Any]:
    """Pack genuine stereo 48 kHz Opus mix shards with per-shard atomic resume & PAX-safe audio_index."""
    canonical_dir = Path(canonical_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _cleanup_orphan_tmps(out_dir)

    joined = _load_joined_charts_sidecar(canonical_dir)
    non_vibro_shas = {r["audio_sha256"] for r in joined if not r["is_vibro_spam"]}

    songs_path = canonical_dir / "songs.parquet"
    if not songs_path.is_file():
        raise FileNotFoundError(f"Missing songs.parquet: {songs_path}")
    songs_tbl = pq.read_table(songs_path, columns=["audio_sha256", "source_root", "local_blob_relpath"])
    song_paths: dict[str, Path] = {}
    for sha, root, rel in zip(
        songs_tbl["audio_sha256"].to_pylist(),
        songs_tbl["source_root"].to_pylist(),
        songs_tbl["local_blob_relpath"].to_pylist(),
    ):
        sha_l = str(sha).lower()
        if sha_l not in non_vibro_shas:
            continue
        if str(root) == "lazer":
            if lazer_dir is None:
                raise ValueError("lazer_dir is required because surviving songs include source_root=='lazer'")
            song_paths[sha_l] = Path(lazer_dir) / str(rel)
        else:
            song_paths[sha_l] = canonical_dir / str(rel)

    missing_songs = sorted(non_vibro_shas - song_paths.keys())
    if missing_songs:
        raise ValueError(
            f"songs.parquet is missing {len(missing_songs)} audio_sha256(s) referenced by charts.parquet "
            f"(first 5: {missing_songs[:5]})"
        )

    # Idempotent shard-level resume: keep rows whose shard exists on disk
    idx_path = out_dir / "audio_index.parquet"
    existing_rows: list[dict[str, Any]] = []
    packed_shas: set[str] = set()
    max_shard_idx = -1
    prev_row_count = 0
    if idx_path.is_file():
        prev_tbl = pq.read_table(idx_path)
        prev_row_count = int(prev_tbl.num_rows)
        for row in prev_tbl.to_pylist():
            sname = str(row["shard_name"])
            if (out_dir / sname).is_file():
                existing_rows.append(row)
                packed_shas.add(str(row["audio_sha256"]).lower())
                m = _MIX_SHARD_RE.match(sname)
                if m:
                    max_shard_idx = max(max_shard_idx, int(m.group(1)))

    todo_shas = sorted(sha for sha in song_paths.keys() if sha not in packed_shas)
    next_shard_idx = max_shard_idx + 1
    max_shard_bytes = max(1, int(float(max_shard_mb) * 1024 * 1024))
    codec = f"opus_{bitrate}_stereo_48k"
    eff_workers = max(1, int(workers))

    # Stream directly to shard_XXXX.tar.tmp on disk (zero 512 MB RAM buffer!)
    cur_tf: tarfile.TarFile | None = None
    cur_sname: str = ""
    cur_tmp_path: Path | None = None
    cur_shas: list[str] = []
    cur_bytes = 0
    shards_written = 0
    songs_packed_now = 0
    t0 = time.perf_counter()

    def _open_new_shard() -> None:
        nonlocal cur_tf, cur_sname, cur_tmp_path
        cur_sname = f"shard_{next_shard_idx:04d}.tar"
        cur_tmp_path = out_dir / f"{cur_sname}.tmp"
        cur_tf = tarfile.open(cur_tmp_path, "w", format=tarfile.PAX_FORMAT)

    def _flush_shard() -> None:
        nonlocal cur_tf, cur_sname, cur_tmp_path, next_shard_idx, cur_bytes, shards_written
        if cur_tf is None or not cur_shas or cur_tmp_path is None:
            return
        cur_tf.close()
        cur_tf = None
        offsets: dict[str, tuple[int, int]] = {}
        with tarfile.open(cur_tmp_path, "r") as rtf:
            for info in rtf.getmembers():
                offsets[info.name] = (int(info.offset_data), int(info.size))
        os.replace(cur_tmp_path, out_dir / cur_sname)
        cur_tmp_path = None
        for sha_m in cur_shas:
            mname = f"{sha_m}.opus"
            off, sz = offsets[mname]
            existing_rows.append(
                {
                    "audio_sha256": sha_m,
                    "shard_name": cur_sname,
                    "offset_bytes": off,
                    "size_bytes": sz,
                    "codec": codec,
                }
            )
        existing_rows.sort(key=lambda r: str(r["audio_sha256"]))
        _write_table_atomic(pa.Table.from_pylist(existing_rows, schema=audio_index_pa_schema()), idx_path)
        cur_shas.clear()
        cur_bytes = 0
        next_shard_idx += 1
        shards_written += 1

    def _consume_encoded(sha: str, opus_bytes: bytes) -> None:
        nonlocal cur_bytes, songs_packed_now
        if cur_shas and (cur_bytes + len(opus_bytes) > max_shard_bytes):
            _flush_shard()
        if cur_tf is None:
            _open_new_shard()
        assert cur_tf is not None
        ti = tarfile.TarInfo(name=f"{sha}.opus")
        ti.size = len(opus_bytes)
        cur_tf.addfile(ti, io.BytesIO(opus_bytes))
        cur_shas.append(sha)
        cur_bytes += len(opus_bytes)
        songs_packed_now += 1
        if len(todo_shas) >= 100 and (songs_packed_now % 250 == 0 or songs_packed_now == len(todo_shas)):
            elapsed = max(time.perf_counter() - t0, 1e-6)
            rate = songs_packed_now / elapsed
            eta_min = (len(todo_shas) - songs_packed_now) / max(rate, 1e-6) / 60.0
            print(
                f"[pack_webdataset:mix] Encoded {songs_packed_now}/{len(todo_shas)} songs "
                f"({shards_written} shards flushed, {rate:.1f} songs/s, ETA {eta_min:.1f}m) in {elapsed:.1f}s",
                file=sys.stderr,
                flush=True,
            )

    try:
        if eff_workers == 1 or len(todo_shas) <= 1:
            for sha in todo_shas:
                _consume_encoded(sha, _encode_file_stereo_opus_48k(song_paths[sha], bitrate=bitrate))
        else:
            # Bounded chunked ThreadPoolExecutor consumed in exact sorted todo_shas order (100% deterministic!)
            chunk_sz = max(eff_workers * 4, 32)
            with ThreadPoolExecutor(max_workers=eff_workers) as pool:
                for start in range(0, len(todo_shas), chunk_sz):
                    batch = todo_shas[start : start + chunk_sz]
                    futs = [
                        pool.submit(_encode_file_stereo_opus_48k, song_paths[sha], bitrate=bitrate)
                        for sha in batch
                    ]
                    for sha, fut in zip(batch, futs):
                        _consume_encoded(sha, fut.result())
        _flush_shard()
    finally:
        if cur_tf is not None:
            try:
                cur_tf.close()
            except Exception:
                pass
        if cur_tmp_path is not None and cur_tmp_path.exists():
            cur_tmp_path.unlink(missing_ok=True)
    if (len(existing_rows) != prev_row_count) or (not idx_path.is_file()):
        existing_rows.sort(key=lambda r: str(r["audio_sha256"]))
        _write_table_atomic(pa.Table.from_pylist(existing_rows, schema=audio_index_pa_schema()), idx_path)

    return {
        "mode": "mix",
        "codec": codec,
        "total_target_songs": len(song_paths),
        "already_packed": len(packed_shas),
        "newly_packed": songs_packed_now,
        "shards_written_this_run": shards_written,
        "total_index_rows": len(existing_rows),
    }


def pack_demucs_webdataset(
    *,
    canonical_dir: Path,
    audio_mode: Literal["local_ref", "webdataset"] = "webdataset",
    lazer_dir: Path | None = None,
    webdataset_dir: Path | None = None,
    subset_path: Path | None = None,
    include_val_rc: bool = False,
    allow_full_corpus: bool = False,
    out_dir: Path,
    torch_home: Path | None = None,
    device: str = "auto",
    bitrate: str = "64k",
    max_shard_mb: float = 512.0,
) -> dict[str, Any]:
    """Pack genuine-stereo-sourced 4-stem Demucs Opus shards with atomic 4-stem shard commit & resume."""
    if subset_path is not None and allow_full_corpus:
        raise ValueError("--subset and --allow-full-corpus are mutually exclusive")
    if subset_path is None and not allow_full_corpus:
        raise ValueError("Must provide --subset <parquet> (or explicitly pass --allow-full-corpus)")

    canonical_dir = Path(canonical_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _cleanup_orphan_tmps(out_dir)

    joined = _load_joined_charts_sidecar(canonical_dir)
    target_shas: set[str] = set()

    if allow_full_corpus:
        for r in joined:
            if not r["is_vibro_spam"]:
                target_shas.add(r["audio_sha256"])
    else:
        assert subset_path is not None
        sub_p = Path(subset_path)
        if not sub_p.is_file():
            raise FileNotFoundError(f"Missing subset parquet: {sub_p}")
        sub_tbl = pq.read_table(sub_p, columns=["audio_sha256"])
        for sha in sub_tbl["audio_sha256"].to_pylist():
            target_shas.add(str(sha).lower())

        if include_val_rc:
            for r in joined:
                if (
                    r["split"] == "val"
                    and r["chart_mode_v4"] in ("PURE_RC", "DECO_LN")
                    and (not r["is_vibro_spam"])
                    and r["grouped_rows_1ms"] <= 8000
                ):
                    target_shas.add(r["audio_sha256"])

    # Idempotent shard-level resume: retain ONLY songs where all 4 stems exist in valid shards on disk!
    idx_path = out_dir / "demucs_index.parquet"
    valid_existing_rows: list[dict[str, Any]] = []
    packed_shas: set[str] = set()
    max_shard_idx = -1
    pruned_partial_songs = 0
    prev_row_count = 0

    if idx_path.is_file():
        prev_tbl = pq.read_table(idx_path)
        prev_row_count = int(prev_tbl.num_rows)
        by_sha: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in prev_tbl.to_pylist():
            sname = str(row["shard_name"])
            if (out_dir / sname).is_file():
                by_sha[str(row["audio_sha256"]).lower()].append(row)
                m = _DEMUCS_SHARD_RE.match(sname)
                if m:
                    max_shard_idx = max(max_shard_idx, int(m.group(1)))

        required_stems = set(STEM_ORDER[1:])
        for sha_k, rows in sorted(by_sha.items()):
            present_stems = {str(r["stem_name"]) for r in rows}
            if required_stems.issubset(present_stems):
                # Keep exactly the 4 required stems
                dedup_stem = {str(r["stem_name"]): r for r in rows}
                for st in STEM_ORDER[1:]:
                    valid_existing_rows.append(dedup_stem[st])
                packed_shas.add(sha_k)
            else:
                pruned_partial_songs += 1

    todo_shas = sorted(sha for sha in target_shas if sha not in packed_shas)
    next_shard_idx = max_shard_idx + 1
    max_shard_bytes = max(1, int(float(max_shard_mb) * 1024 * 1024))
    codec = f"opus_{bitrate}_mono_48k"

    cur_members: list[tuple[str, bytes]] = []
    cur_song_entries: list[tuple[str, str]] = []  # (sha, stem_name)
    cur_bytes = 0
    shards_written = 0
    songs_packed_now = 0
    t0 = time.perf_counter()

    def _flush_shard() -> None:
        nonlocal next_shard_idx, cur_bytes, shards_written
        if not cur_members:
            return
        sname = f"demucs_shard_{next_shard_idx:04d}.tar"
        offsets = _finalize_pax_shard(out_dir, sname, cur_members)
        for sha_m, stem_m in cur_song_entries:
            mname = f"{sha_m}.{stem_m}.opus"
            off, sz = offsets[mname]
            valid_existing_rows.append(
                {
                    "audio_sha256": sha_m,
                    "stem_name": stem_m,
                    "shard_name": sname,
                    "offset_bytes": off,
                    "size_bytes": sz,
                    "codec": codec,
                }
            )
        valid_existing_rows.sort(key=lambda r: (str(r["audio_sha256"]), STEM_ORDER.index(str(r["stem_name"]))))
        _write_table_atomic(pa.Table.from_pylist(valid_existing_rows, schema=demucs_index_pa_schema()), idx_path)
        cur_members.clear()
        cur_song_entries.clear()
        cur_bytes = 0
        next_shard_idx += 1
        shards_written += 1

    if todo_shas:
        with AudioLoader(
            mode=audio_mode,
            canonical_dir=canonical_dir if audio_mode == "local_ref" else None,
            lazer_dir=lazer_dir,
            webdataset_dir=webdataset_dir,
        ) as loader:
            try:
                for sha in todo_shas:
                    stereo_44k1 = loader.load_stereo_44k1(sha)
                    target_len_48k = int(round(float(stereo_44k1.shape[1]) * 48000.0 / 44100.0))
                    stems_48k = separate_stereo_44k1_to_4stems_48k(
                        stereo_44k1,
                        target_len_48k=target_len_48k,
                        device=device,
                        torch_home=torch_home,
                        offload_to_cpu=False,
                    )

                    song_blobs: list[tuple[str, bytes]] = []
                    song_total_bytes = 0
                    for s_idx, stem_name in enumerate(STEM_ORDER[1:]):
                        blob = _encode_f32_mono_opus_48k(stems_48k[s_idx], bitrate=bitrate)
                        song_blobs.append((stem_name, blob))
                        song_total_bytes += len(blob)

                    # Commit ALL 4 stems of the song atomically into the SAME shard!
                    if cur_members and (cur_bytes + song_total_bytes > max_shard_bytes):
                        _flush_shard()

                    for stem_name, blob in song_blobs:
                        cur_members.append((f"{sha}.{stem_name}.opus", blob))
                        cur_song_entries.append((sha, stem_name))
                    cur_bytes += song_total_bytes
                    songs_packed_now += 1
                    if len(todo_shas) >= 50 and (songs_packed_now % 100 == 0 or songs_packed_now == len(todo_shas)):
                        print(
                            f"[pack_webdataset:demucs] Separated {songs_packed_now}/{len(todo_shas)} songs in {time.perf_counter() - t0:.1f}s",
                            file=sys.stderr,
                            flush=True,
                        )
            finally:
                offload_htdemucs_cache(torch_home)

    _flush_shard()
    if pruned_partial_songs > 0 or (len(valid_existing_rows) != prev_row_count) or (not idx_path.is_file()):
        valid_existing_rows.sort(key=lambda r: (str(r["audio_sha256"]), STEM_ORDER.index(str(r["stem_name"]))))
        _write_table_atomic(pa.Table.from_pylist(valid_existing_rows, schema=demucs_index_pa_schema()), idx_path)

    return {
        "mode": "demucs",
        "audio_mode": audio_mode,
        "codec": codec,
        "total_target_songs": len(target_shas),
        "already_packed_complete": len(packed_shas),
        "pruned_partial_songs": pruned_partial_songs,
        "newly_packed": songs_packed_now,
        "shards_written_this_run": shards_written,
        "total_index_rows": len(valid_existing_rows),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pack Liquid-Mania v4 portable WebDataset shards.")
    parser.add_argument("--mode", choices=("mix", "demucs"), required=True)
    parser.add_argument("--audio-mode", choices=("local_ref", "webdataset"), default="webdataset")
    parser.add_argument("--canonical-dir", type=Path, required=True)
    parser.add_argument("--lazer-dir", type=Path, default=None)
    parser.add_argument("--webdataset-dir", type=Path, default=None)
    parser.add_argument("--subset", type=Path, default=None)
    parser.add_argument("--include-val-rc", action="store_true")
    parser.add_argument("--allow-full-corpus", action="store_true")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--torch-home", type=Path, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--bitrate", type=str, default=None)
    parser.add_argument("--max-shard-mb", type=float, default=512.0)
    parser.add_argument(
        "--workers",
        type=int,
        default=min(16, max(2, (os.cpu_count() or 4) // 2)),
        help="Parallel ffmpeg workers for --mode mix (deterministic sorted order)",
    )
    parser.add_argument("--temp-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    old_tmp = {k: os.environ.get(k) for k in ("TMP", "TEMP", "TMPDIR")}
    old_tempdir = tempfile.tempdir
    auto_tmp_dir: Path | None = None
    try:
        if os.name == "nt" or args.temp_dir is not None:
            if args.temp_dir is not None:
                t_dir = Path(args.temp_dir)
            else:
                t_dir = args.out_dir / "_tmp"
                auto_tmp_dir = t_dir
            t_dir.mkdir(parents=True, exist_ok=True)
            s_dir = str(t_dir)
            os.environ["TMP"] = s_dir
            os.environ["TEMP"] = s_dir
            os.environ["TMPDIR"] = s_dir
            tempfile.tempdir = s_dir

        if args.mode == "mix":
            rep = pack_mix_webdataset(
                canonical_dir=args.canonical_dir,
                lazer_dir=args.lazer_dir,
                out_dir=args.out_dir,
                bitrate=args.bitrate or "112k",
                max_shard_mb=args.max_shard_mb,
                workers=args.workers,
            )
        else:
            rep = pack_demucs_webdataset(
                canonical_dir=args.canonical_dir,
                audio_mode=args.audio_mode,
                lazer_dir=args.lazer_dir,
                webdataset_dir=args.webdataset_dir,
                subset_path=args.subset,
                include_val_rc=args.include_val_rc,
                allow_full_corpus=args.allow_full_corpus,
                out_dir=args.out_dir,
                torch_home=args.torch_home,
                device=args.device,
                bitrate=args.bitrate or "64k",
                max_shard_mb=args.max_shard_mb,
            )
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        return 0
    finally:
        for k, prev_v in old_tmp.items():
            if prev_v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev_v
        tempfile.tempdir = old_tempdir
        if auto_tmp_dir is not None:
            shutil.rmtree(auto_tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
