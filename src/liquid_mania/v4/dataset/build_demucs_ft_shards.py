"""Resumable GPU cloud stem sharding CLI (`htdemucs_ft`) for Liquid-Mania v4.4 Pillar A.

Produces WebDataset PAX `.tar` shards (`demucs_shard_XXXX.tar`) and an atomic
`demucs_index.parquet` matching ``liquid_mania.v4.dataset.schema.demucs_index_pa_schema()``
and ``AudioLoader.load_5ch_48k()`` with zero schema mismatch:

- Exact composite PK `(audio_sha256, stem_name)` over locked `STEM_ORDER[1:]`
  (`("drums", "bass", "vocals", "other")`), all 4 stems of each song committed
  atomically into the exact same PAX `.tar` shard.
- Locked v4.4 default separator: `htdemucs_ft` with `shifts=1, overlap=0.25`.
- Default codec `opus_64k_mono_48k` (matching `pack_webdataset.py` & `SPEC-canonical-dataset.md`),
  with configurable `--codec` (`opus`, `flac`, `pcm16`/`wav`) and `--bitrate`.
- Blackwell RTX PRO 6000 (96 GiB VRAM / 48 vCPUs) throughput pipeline:
  * Single-worker (`--gpu-workers 1`): in-process bounded CPU decode prefetcher ->
    back-to-back GPU `htdemucs_ft` (`offload_to_cpu=False` with outer `try/finally` offload) ->
    background CPU 4-stem encoder -> streaming `.tar.tmp -> os.replace` shard writer.
  * Multi-worker (`--gpu-workers N`, e.g. 2–6): coordinator + `N` spawned GPU worker processes
    (each owning an independent `htdemucs_ft` replica, local decode prefetcher, and 4-stem
    encoder pool) fed via dynamic work-stealing queue, while the single coordinator writes
    deterministic PAX `.tar` shards and atomic `demucs_index.parquet` with zero races.
- Per-shard atomic `demucs_index.parquet`, `run_summary.json`, `drive_sync_manifest.json`,
  and optional atomic per-shard `--drive-sync-dir` copy (shard first, index second) so
  Colab interruption loses at most one partial shard.
- Zero `torch`, `demucs`, `huggingface_hub`, `torchaudio`, `ncps`, or `beat_this` imports
  anywhere in this module (all separation delegated cleanly to `audio_loader.py`); strictly
  respects `TEMP`/`TMP`/`TORCH_HOME` (zero hidden `C:` writes).
"""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
from concurrent.futures import Future, ThreadPoolExecutor
import contextlib
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import inspect
import io
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import queue
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any, Callable, Iterator, Literal
import wave

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from liquid_mania.v4.dataset.audio_loader import (
    V44_DEMUCS_MODEL,
    AudioLoader,
    decode_file_stereo_44k1,
    offload_htdemucs_cache,
    separate_stereo_44k1_to_4stems_48k,
)
from liquid_mania.v4.dataset.schema import (
    STEM_ORDER,
    demucs_index_pa_schema,
)

SCHEMA_VERSION: str = "v4.4_demucs_ft_shards_v1"
REQUIRED_STEMS: tuple[str, ...] = STEM_ORDER[1:]
_DEMUCS_SHARD_RE = re.compile(r"^demucs_shard_(\d+)\.tar$")
_OPUS_CODEC_RE = re.compile(r"^opus(?:_(\d+k))?(?:_mono_48k)?$")
_INLINE_IPC_MAX_BYTES: int = 32 * 1024 * 1024
_MULTIWORKER_THREAD_CAP_VARS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def _should_forward_chunk_batch_size(fn: Callable[..., Any], *, explicit_chunk_bs: bool) -> bool:
    """Return True iff `chunk_batch_size` should be forwarded to `fn`.

    Always forwards when `fn` explicitly declares `chunk_batch_size` (including production
    `separate_stereo_44k1_to_4stems_48k`). For `**kwargs`-only wrapper callables, forwards
    only when the caller explicitly specified `chunk_batch_size` so legacy test wrappers
    forwarding `**kwargs` to fixed-signature mocks remain 100% backward compatible.
    """
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    has_var_kw = False
    for param in sig.parameters.values():
        if param.name == "chunk_batch_size" and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            has_var_kw = True
    return bool(has_var_kw and explicit_chunk_bs)


@dataclass(frozen=True)
class CodecSpec:
    """Resolved stem encoding specification compatible with `AudioLoader.load_5ch_48k`."""

    family: Literal["opus", "flac", "pcm16"]
    ext: str
    codec_label: str
    bitrate: str | None = None


@dataclass(frozen=True)
class SongTask:
    """One song scheduled for 4-stem Demucs separation."""

    audio_sha256: str
    direct_path: Path | None = None


@dataclass
class _DecodeOutcome:
    sha: str
    stereo_44k1: np.ndarray | None = None
    target_len_48k: int = 0
    error_stage: str | None = None
    error_msg: str | None = None


@dataclass
class _PendingEncodedSong:
    sha: str
    stem_futures: list[tuple[str, Future[bytes]]]


@dataclass(frozen=True)
class _GpuWorkerConfig:
    worker_id: int
    audio_mode: Literal["webdataset", "local_ref", "manifest_paths"]
    canonical_dir: str | None
    lazer_dir: str | None
    webdataset_dir: str | None
    ipc_dir: str
    model_name: str
    shifts: int
    overlap: float
    chunk_batch_size: int | None
    explicit_chunk_bs: bool
    device: str
    torch_home: str | None
    codec_spec: CodecSpec
    decode_workers: int
    encode_workers: int
    prefetch: int
    max_duration_sec: float | None
    temp_dir: str | None
    use_init_lock: bool
    limit_blas_threads: bool
    separate_fn: Callable[..., np.ndarray] | None
    offload_fn: Callable[..., None] | None


def resolve_codec_spec(codec: str = "opus", bitrate: str | None = None) -> CodecSpec:
    """Normalize `--codec` and optional `--bitrate` into a canonical CodecSpec."""
    raw = str(codec).strip().lower()
    if not raw:
        raise ValueError("codec must be a non-empty string")

    m_opus = _OPUS_CODEC_RE.match(raw)
    if m_opus is not None:
        inferred_br = m_opus.group(1)
        eff_br = (
            str(bitrate).strip().lower() if bitrate is not None and str(bitrate).strip() else None
        ) or inferred_br or "64k"
        if not re.match(r"^\d+k$", eff_br):
            raise ValueError(f"Invalid Opus bitrate {eff_br!r}; expected e.g. '64k' or '96k'")
        return CodecSpec(
            family="opus",
            ext="opus",
            codec_label=f"opus_{eff_br}_mono_48k",
            bitrate=eff_br,
        )

    if raw in ("flac", "flac_mono_48k"):
        return CodecSpec(family="flac", ext="flac", codec_label="flac_mono_48k", bitrate=None)

    if raw in ("pcm16", "wav", "wav_pcm16", "wav_pcm16_mono_48k"):
        return CodecSpec(family="pcm16", ext="wav", codec_label="wav_pcm16_mono_48k", bitrate=None)

    raise ValueError(
        f"Unsupported codec {codec!r}; expected 'opus' (or 'opus_64k'/'opus_96k'), 'flac', or 'pcm16'/'wav'"
    )


def _encode_f32_mono_opus_48k(
    wav_mono_48k: np.ndarray,
    *,
    bitrate: str = "64k",
    timeout_sec: float = 90.0,
) -> bytes:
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
        raise RuntimeError(f"ffmpeg mono stem Opus encode timed out after {timeout_sec}s") from exc
    except OSError as exc:
        raise RuntimeError(f"ffmpeg mono stem Opus encode failed to start: {exc}") from exc
    if proc.returncode != 0 or not proc.stdout:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg mono stem Opus encode failed (rc={proc.returncode}): {err}")
    return proc.stdout


def _encode_f32_mono_flac_48k(
    wav_mono_48k: np.ndarray,
    *,
    compression_level: int = 5,
    timeout_sec: float = 90.0,
) -> bytes:
    """Encode 1D float32 48 kHz mono PCM -> lossless FLAC bytes via ffmpeg pipe."""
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
        "flac",
        "-compression_level",
        str(int(compression_level)),
        "-f",
        "flac",
        "pipe:1",
    ]
    try:
        proc = subprocess.run(cmd, input=pcm, capture_output=True, timeout=timeout_sec, check=False)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"ffmpeg mono stem FLAC encode timed out after {timeout_sec}s") from exc
    except OSError as exc:
        raise RuntimeError(f"ffmpeg mono stem FLAC encode failed to start: {exc}") from exc
    if proc.returncode != 0 or not proc.stdout:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg mono stem FLAC encode failed (rc={proc.returncode}): {err}")
    return proc.stdout


def _encode_f32_mono_pcm16_wav_48k(wav_mono_48k: np.ndarray) -> bytes:
    """Encode 1D float32 48 kHz mono waveform -> standard 16-bit PCM WAV bytes in memory."""
    arr = np.asarray(wav_mono_48k, dtype=np.float32)
    clipped = np.clip(arr, -1.0, 1.0)
    pcm16 = np.rint(clipped * 32767.0).astype("<i2", copy=False)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(48000)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def encode_stem_mono_48k(wav_mono_48k: np.ndarray, spec: CodecSpec) -> bytes:
    """Encode a validated 1D float32 48 kHz mono stem according to `spec`."""
    if spec.family == "opus":
        return _encode_f32_mono_opus_48k(wav_mono_48k, bitrate=spec.bitrate or "64k")
    if spec.family == "flac":
        return _encode_f32_mono_flac_48k(wav_mono_48k)
    return _encode_f32_mono_pcm16_wav_48k(wav_mono_48k)


def _decode_one_task(
    task: SongTask,
    loader: AudioLoader | None,
    max_duration_sec: float | None,
) -> _DecodeOutcome:
    try:
        if task.direct_path is not None:
            stereo = decode_file_stereo_44k1(task.direct_path, max_duration_sec=max_duration_sec)
        else:
            assert loader is not None
            stereo = loader.load_stereo_44k1(task.audio_sha256)
            if max_duration_sec is not None:
                dur = float(stereo.shape[1]) / 44100.0
                if dur > float(max_duration_sec) + 1e-6:
                    raise ValueError(
                        f"Decoded audio duration {dur:.3f}s exceeds max_duration_sec={float(max_duration_sec):.3f}s"
                    )
        arr = np.asarray(stereo, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] != 2 or arr.shape[1] == 0:
            raise ValueError(f"Expected non-empty stereo (2, S) array, got shape={arr.shape}")
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError("Decoded stereo audio contains NaN or Inf")
        target_len = max(1, int(round(float(arr.shape[1]) * 48000.0 / 44100.0)))
        return _DecodeOutcome(sha=task.audio_sha256, stereo_44k1=arr, target_len_48k=target_len)
    except Exception as exc:
        return _DecodeOutcome(
            sha=task.audio_sha256,
            error_stage="decode",
            error_msg=f"{type(exc).__name__}: {exc}",
        )


def _validate_separated_stems(stems: Any) -> tuple[np.ndarray | None, str | None, bool]:
    try:
        arr = np.asarray(stems, dtype=np.float32)
    except Exception as exc:
        return None, f"Failed to coerce separated stems to float32: {exc}", False
    if arr.ndim != 2 or arr.shape[0] != len(REQUIRED_STEMS) or arr.shape[1] == 0:
        return None, f"Expected separated stems shape (4, S) with S>0, got {arr.shape}", False
    if not bool(np.all(np.isfinite(arr))):
        n_bad = int(np.size(arr) - np.count_nonzero(np.isfinite(arr)))
        return None, f"Separated stems contain {n_bad} NaN/Inf sample(s)", True
    return arr, None, False


def _cleanup_orphan_tmps(directory: Path | None) -> int:
    if directory is None or not directory.is_dir():
        return 0
    removed = 0
    for p in directory.iterdir():
        if p.is_file() and p.name.endswith(".tmp"):
            p.unlink(missing_ok=True)
            removed += 1
    return removed


def _write_table_atomic(table: pa.Table, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f"{out_path.name}.tmp")
    pq.write_table(table, tmp_path, compression="zstd")
    os.replace(tmp_path, out_path)


def _write_json_atomic(payload: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f"{out_path.name}.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_path, out_path)


def _write_jsonl_atomic(records: list[dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f"{out_path.name}.tmp")
    lines = [json.dumps(r, ensure_ascii=False) for r in records]
    tmp_path.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")
    os.replace(tmp_path, out_path)


def _copy_file_atomic(src_path: Path, dst_path: Path) -> None:
    """Atomically copy `src_path` -> `dst_path` using a `.tmp` sibling in `dst_path.parent`."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_name(f"{dst_path.name}.tmp")
    try:
        shutil.copyfile(src_path, tmp_path)
        if tmp_path.stat().st_size != src_path.stat().st_size:
            raise OSError(
                f"Atomic copy size mismatch for {src_path.name}: "
                f"src={src_path.stat().st_size}, dst={tmp_path.stat().st_size}"
            )
        os.replace(tmp_path, dst_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _query_peak_vram_mb(device: str) -> float | None:
    """Return CUDA peak allocated VRAM in MiB without importing torch if unused."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return None
    dev_s = str(device).strip().lower()
    if dev_s != "auto" and not dev_s.startswith("cuda"):
        return None
    try:
        if not torch_mod.cuda.is_available():
            return None
        dev_arg = torch_mod.device(device) if dev_s.startswith("cuda") else None
        peak_bytes = int(torch_mod.cuda.max_memory_allocated(dev_arg))
        return round(peak_bytes / (1024.0 * 1024.0), 2)
    except Exception:
        return None


def _is_windows_c_path(path_str: str) -> bool:
    if os.name != "nt":
        return False
    s = str(path_str).strip().replace("/", "\\")
    return len(s) >= 2 and s[0].lower() == "c" and s[1] == ":"


def _resolve_torch_home(torch_home: Path | None) -> Path:
    """Resolve `TORCH_HOME` without ever silently defaulting to `C:` on Windows."""
    if torch_home is not None:
        return Path(torch_home)
    env_th = os.environ.get("TORCH_HOME", "").strip()
    if env_th:
        return Path(env_th)
    if os.name == "nt":
        raise ValueError(
            "torch_home or TORCH_HOME must be set explicitly on Windows so weights never download to C:"
        )
    colab_content = Path("/content")
    if colab_content.is_dir():
        return colab_content / "cache" / "torch"
    return Path(tempfile.gettempdir()) / "liquid_mania_torch_home"


@contextlib.contextmanager
def _first_init_model_lock(torch_home: Path | None, model_name: str, *, timeout_sec: float = 300.0) -> Iterator[None]:
    """Serialize cold-cache model download across multi-GPU workers without importing demucs/torch."""
    if torch_home is None:
        yield
        return
    safe_name = re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(model_name))
    torch_home.mkdir(parents=True, exist_ok=True)
    ready_file = torch_home / f".demucs_ready_{safe_name}"
    if ready_file.is_file():
        yield
        return

    lock_file = torch_home / f".demucs_init_{safe_name}.lock"
    acquired = False
    deadline = time.monotonic() + float(timeout_sec)
    while not acquired:
        if ready_file.is_file():
            yield
            return
        try:
            fd = os.open(str(lock_file), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            try:
                os.write(fd, f"{os.getpid()}\n".encode("ascii"))
            finally:
                os.close(fd)
            acquired = True
        except FileExistsError:
            if time.monotonic() >= deadline:
                lock_file.unlink(missing_ok=True)
                continue
            time.sleep(0.25)

    try:
        yield
        try:
            ready_file.write_text(f"{_utc_now_iso()}\n", encoding="utf-8")
        except OSError:
            pass
    finally:
        if acquired:
            lock_file.unlink(missing_ok=True)


def _gpu_worker_main(
    cfg: _GpuWorkerConfig,
    task_q: Any,
    result_q: Any,
) -> None:
    """Spawned GPU worker process holding one dedicated Demucs model replica + CPU decode/encode pools."""
    if cfg.limit_blas_threads:
        for env_k in _MULTIWORKER_THREAD_CAP_VARS:
            os.environ[env_k] = "1"

    if cfg.temp_dir:
        Path(cfg.temp_dir).mkdir(parents=True, exist_ok=True)
        os.environ["TMP"] = cfg.temp_dir
        os.environ["TEMP"] = cfg.temp_dir
        os.environ["TMPDIR"] = cfg.temp_dir
        tempfile.tempdir = cfg.temp_dir

    resolved_torch_home = Path(cfg.torch_home) if cfg.torch_home is not None else None
    ipc_root = Path(cfg.ipc_dir)
    sep_callable = cfg.separate_fn or separate_stereo_44k1_to_4stems_48k
    sep_has_chunk_bs = _should_forward_chunk_batch_size(sep_callable, explicit_chunk_bs=cfg.explicit_chunk_bs)
    offload_callable = cfg.offload_fn or offload_htdemucs_cache

    eff_dec = max(1, int(cfg.decode_workers))
    eff_enc = max(1, int(cfg.encode_workers))
    eff_prefetch = max(1, int(cfg.prefetch))
    eff_enc_q = max(2, min(4, eff_enc))

    loader_ctx: AudioLoader | None = None
    ran_sep = False
    first_sep_done = False

    def _emit_encoded(pending: _PendingEncodedSong) -> None:
        blobs: list[tuple[str, bytes]] = []
        total_sz = 0
        try:
            for stem_name, fut in pending.stem_futures:
                blob = fut.result()
                if not blob:
                    raise RuntimeError(f"Empty encoded blob for stem={stem_name}")
                blobs.append((stem_name, blob))
                total_sz += len(blob)
        except Exception as exc:
            result_q.put(
                (
                    "err",
                    cfg.worker_id,
                    pending.sha,
                    "encode",
                    f"{type(exc).__name__}: {exc}",
                    False,
                    _query_peak_vram_mb(cfg.device),
                )
            )
            return

        if total_sz <= _INLINE_IPC_MAX_BYTES:
            result_q.put(
                (
                    "ok_inline",
                    cfg.worker_id,
                    pending.sha,
                    blobs,
                    _query_peak_vram_mb(cfg.device),
                )
            )
        else:
            ipc_root.mkdir(parents=True, exist_ok=True)
            file_entries: list[tuple[str, str]] = []
            try:
                for stem_name, blob in blobs:
                    fp = ipc_root / f"w{cfg.worker_id}_{pending.sha}_{stem_name}.bin.tmp"
                    fp.write_bytes(blob)
                    file_entries.append((stem_name, str(fp)))
            except Exception as exc:
                for _, fp_s in file_entries:
                    Path(fp_s).unlink(missing_ok=True)
                result_q.put(
                    (
                        "err",
                        cfg.worker_id,
                        pending.sha,
                        "ipc_spill",
                        f"{type(exc).__name__}: {exc}",
                        False,
                        _query_peak_vram_mb(cfg.device),
                    )
                )
                return
            result_q.put(
                (
                    "ok_files",
                    cfg.worker_id,
                    pending.sha,
                    file_entries,
                    _query_peak_vram_mb(cfg.device),
                )
            )

    try:
        if cfg.audio_mode != "manifest_paths":
            loader_ctx = AudioLoader(
                mode=cfg.audio_mode,
                canonical_dir=Path(cfg.canonical_dir) if (cfg.audio_mode == "local_ref" and cfg.canonical_dir) else None,
                lazer_dir=Path(cfg.lazer_dir) if cfg.lazer_dir else None,
                webdataset_dir=Path(cfg.webdataset_dir) if cfg.webdataset_dir else None,
            )

        decode_queue: deque[Future[_DecodeOutcome]] = deque()
        encode_queue: deque[_PendingEncodedSong] = deque()
        exhausted = False

        def _fill_decode_queue(dec_pool: ThreadPoolExecutor) -> None:
            nonlocal exhausted
            while (not exhausted) and len(decode_queue) < eff_prefetch:
                try:
                    item = task_q.get_nowait() if decode_queue else task_q.get()
                except queue.Empty:
                    break
                if item is None:
                    exhausted = True
                    break
                decode_queue.append(dec_pool.submit(_decode_one_task, item, loader_ctx, cfg.max_duration_sec))

        with (
            ThreadPoolExecutor(max_workers=eff_dec, thread_name_prefix=f"w{cfg.worker_id}-dec") as dec_pool,
            ThreadPoolExecutor(max_workers=eff_enc, thread_name_prefix=f"w{cfg.worker_id}-enc") as enc_pool,
        ):
            _fill_decode_queue(dec_pool)
            while decode_queue:
                dec_fut = decode_queue.popleft()
                _fill_decode_queue(dec_pool)

                while encode_queue and all(f.done() for _, f in encode_queue[0].stem_futures):
                    _emit_encoded(encode_queue.popleft())

                outcome = dec_fut.result()
                if outcome.error_stage is not None or outcome.stereo_44k1 is None:
                    result_q.put(
                        (
                            "err",
                            cfg.worker_id,
                            outcome.sha,
                            outcome.error_stage or "decode",
                            outcome.error_msg or "Unknown decode failure",
                            False,
                            _query_peak_vram_mb(cfg.device),
                        )
                    )
                    if not decode_queue and not exhausted:
                        _fill_decode_queue(dec_pool)
                    continue

                ran_sep = True
                sep_kwargs: dict[str, Any] = {
                    "target_len_48k": outcome.target_len_48k,
                    "device": cfg.device,
                    "torch_home": resolved_torch_home,
                    "offload_to_cpu": False,
                    "model_name": cfg.model_name,
                    "shifts": cfg.shifts,
                    "overlap": cfg.overlap,
                }
                if sep_has_chunk_bs:
                    sep_kwargs["chunk_batch_size"] = cfg.chunk_batch_size
                try:
                    if cfg.use_init_lock and not first_sep_done:
                        with _first_init_model_lock(resolved_torch_home, cfg.model_name):
                            raw_stems = sep_callable(outcome.stereo_44k1, **sep_kwargs)
                        first_sep_done = True
                    else:
                        raw_stems = sep_callable(outcome.stereo_44k1, **sep_kwargs)
                        first_sep_done = True
                except Exception as exc:
                    result_q.put(
                        (
                            "err",
                            cfg.worker_id,
                            outcome.sha,
                            "separate",
                            f"{type(exc).__name__}: {exc}",
                            False,
                            _query_peak_vram_mb(cfg.device),
                        )
                    )
                    if not decode_queue and not exhausted:
                        _fill_decode_queue(dec_pool)
                    continue

                stems_48k, val_err, is_nan = _validate_separated_stems(raw_stems)
                if val_err is not None or stems_48k is None:
                    result_q.put(
                        (
                            "err",
                            cfg.worker_id,
                            outcome.sha,
                            "nan_check" if is_nan else "validate",
                            val_err or "Invalid stems",
                            is_nan,
                            _query_peak_vram_mb(cfg.device),
                        )
                    )
                    if not decode_queue and not exhausted:
                        _fill_decode_queue(dec_pool)
                    continue

                while len(encode_queue) >= eff_enc_q:
                    _emit_encoded(encode_queue.popleft())

                stem_futs = [
                    (
                        stem_name,
                        enc_pool.submit(encode_stem_mono_48k, stems_48k[s_idx], cfg.codec_spec),
                    )
                    for s_idx, stem_name in enumerate(REQUIRED_STEMS)
                ]
                encode_queue.append(_PendingEncodedSong(sha=outcome.sha, stem_futures=stem_futs))

                if not decode_queue and not exhausted:
                    _fill_decode_queue(dec_pool)

            while encode_queue:
                _emit_encoded(encode_queue.popleft())
    finally:
        if loader_ctx is not None:
            loader_ctx.close()
        if ran_sep:
            try:
                offload_callable(resolved_torch_home, model_name=cfg.model_name)
            except TypeError:
                offload_callable(resolved_torch_home)
        result_q.put(("done", cfg.worker_id, _query_peak_vram_mb(cfg.device)))


def _load_manifest_entries(manifest_path: Path) -> list[SongTask]:
    """Load target song IDs (and optional direct audio paths) from parquet/json/jsonl/csv/txt."""
    p = Path(manifest_path)
    if not p.is_file():
        raise FileNotFoundError(f"Missing manifest file: {p}")

    suffix = p.suffix.lower()
    tasks: list[SongTask] = []
    seen: set[str] = set()

    def _add(sha_val: Any, path_val: Any = None) -> None:
        if sha_val is None:
            return
        sha_s = str(sha_val).strip().lower()
        if not sha_s or sha_s in seen:
            return
        seen.add(sha_s)
        dpath = Path(str(path_val)) if (path_val is not None and str(path_val).strip()) else None
        tasks.append(SongTask(audio_sha256=sha_s, direct_path=dpath))

    if suffix == ".parquet":
        tbl = pq.read_table(p)
        cols = set(tbl.column_names)
        id_col = "audio_sha256" if "audio_sha256" in cols else ("song_id" if "song_id" in cols else None)
        if id_col is None:
            raise ValueError(
                f"Parquet manifest {p} must contain 'audio_sha256' or 'song_id' column; got {tbl.column_names}"
            )
        path_col = next((c for c in ("audio_path", "path", "file_path") if c in cols), None)
        ids = tbl[id_col].to_pylist()
        paths = tbl[path_col].to_pylist() if path_col is not None else [None] * len(ids)
        for sid, ap in zip(ids, paths):
            _add(sid, ap)
        return tasks

    if suffix == ".json":
        obj = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(obj, dict):
            items = obj.get("songs") or obj.get("audio_sha256s") or obj.get("items") or []
        elif isinstance(obj, list):
            items = obj
        else:
            raise ValueError(f"Unsupported JSON manifest root type: {type(obj).__name__}")
        for item in items:
            if isinstance(item, str):
                _add(item)
            elif isinstance(item, dict):
                sid = item.get("audio_sha256") or item.get("song_id") or item.get("id")
                ap = item.get("audio_path") or item.get("path") or item.get("file_path")
                _add(sid, ap)
        return tasks

    if suffix == ".jsonl":
        for line in p.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s:
                continue
            item = json.loads(s)
            if isinstance(item, str):
                _add(item)
            elif isinstance(item, dict):
                sid = item.get("audio_sha256") or item.get("song_id") or item.get("id")
                ap = item.get("audio_path") or item.get("path") or item.get("file_path")
                _add(sid, ap)
        return tasks

    if suffix in (".csv", ".tsv"):
        delim = "\t" if suffix == ".tsv" else ","
        with open(p, "r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh, delimiter=delim)
            fnames = set(reader.fieldnames or [])
            id_col = "audio_sha256" if "audio_sha256" in fnames else ("song_id" if "song_id" in fnames else None)
            if id_col is None:
                fh.seek(0)
                for row in csv.reader(fh, delimiter=delim):
                    if row and row[0].strip() and row[0].strip().lower() not in ("audio_sha256", "song_id"):
                        _add(row[0])
            else:
                path_col = next((c for c in ("audio_path", "path", "file_path") if c in fnames), None)
                for row in reader:
                    _add(row.get(id_col), row.get(path_col) if path_col else None)
        return tasks

    for line in p.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        _add(s)
    return tasks


def _resolve_audio_mode_and_targets(
    *,
    canonical_dir: Path | None,
    webdataset_dir: Path | None,
    manifest_path: Path | None,
    audio_mode: Literal["auto", "webdataset", "local_ref", "manifest_paths"] = "auto",
) -> tuple[Literal["webdataset", "local_ref", "manifest_paths"], list[SongTask], dict[str, Any]]:
    """Resolve input audio mode and deterministic target song list."""
    manifest_tasks: list[SongTask] | None = (
        _load_manifest_entries(manifest_path) if manifest_path is not None else None
    )

    if audio_mode == "auto":
        if webdataset_dir is not None:
            resolved_mode: Literal["webdataset", "local_ref", "manifest_paths"] = "webdataset"
        elif canonical_dir is not None:
            resolved_mode = "local_ref"
        elif manifest_tasks is not None and all(t.direct_path is not None for t in manifest_tasks):
            resolved_mode = "manifest_paths"
        else:
            raise ValueError(
                "Must provide --webdataset-dir, --canonical-dir, or a --manifest with audio_path entries"
            )
    else:
        resolved_mode = audio_mode

    input_stats: dict[str, Any] = {
        "audio_mode": resolved_mode,
        "manifest_songs": len(manifest_tasks) if manifest_tasks is not None else None,
        "canonical_songs": None,
        "webdataset_songs": None,
        "missing_from_audio_source": 0,
    }

    if resolved_mode == "manifest_paths":
        if manifest_tasks is None:
            raise ValueError("--manifest with audio_path entries is required for audio_mode='manifest_paths'")
        missing_paths = [t.audio_sha256 for t in manifest_tasks if t.direct_path is None]
        if missing_paths:
            raise ValueError(
                f"{len(missing_paths)} manifest entries lack audio_path for audio_mode='manifest_paths'"
            )
        return resolved_mode, manifest_tasks, input_stats

    if resolved_mode == "webdataset":
        if webdataset_dir is None:
            raise ValueError("--webdataset-dir is required for audio_mode='webdataset'")
        idx_path = Path(webdataset_dir) / "audio_index.parquet"
        if not idx_path.is_file():
            raise FileNotFoundError(f"Missing audio_index.parquet: {idx_path}")
        w_tbl = pq.read_table(idx_path, columns=["audio_sha256", "shard_name", "offset_bytes"])
        wds_order: dict[str, tuple[str, int]] = {}
        for sha, sname, off in zip(
            w_tbl["audio_sha256"].to_pylist(),
            w_tbl["shard_name"].to_pylist(),
            w_tbl["offset_bytes"].to_pylist(),
        ):
            wds_order[str(sha).strip().lower()] = (str(sname), int(off))
        input_stats["webdataset_songs"] = len(wds_order)

        canonical_set: set[str] | None = None
        if canonical_dir is not None:
            songs_p = Path(canonical_dir) / "songs.parquet"
            if songs_p.is_file():
                s_tbl = pq.read_table(songs_p, columns=["audio_sha256"])
                canonical_set = {str(x).strip().lower() for x in s_tbl["audio_sha256"].to_pylist()}
                input_stats["canonical_songs"] = len(canonical_set)

        if manifest_tasks is not None:
            requested = [t.audio_sha256 for t in manifest_tasks]
            available = [s for s in requested if s in wds_order]
            input_stats["missing_from_audio_source"] = len(requested) - len(available)
            available.sort(key=lambda s: (wds_order[s][0], wds_order[s][1], s))
            return resolved_mode, [SongTask(audio_sha256=s) for s in available], input_stats

        if canonical_set is not None:
            available = [s for s in wds_order.keys() if s in canonical_set]
            input_stats["missing_from_audio_source"] = len(canonical_set - wds_order.keys())
        else:
            available = list(wds_order.keys())
        available.sort(key=lambda s: (wds_order[s][0], wds_order[s][1], s))
        return resolved_mode, [SongTask(audio_sha256=s) for s in available], input_stats

    if canonical_dir is None:
        raise ValueError("--canonical-dir is required for audio_mode='local_ref'")
    songs_p = Path(canonical_dir) / "songs.parquet"
    if not songs_p.is_file():
        raise FileNotFoundError(f"Missing songs.parquet: {songs_p}")
    s_tbl = pq.read_table(songs_p, columns=["audio_sha256"])
    canonical_shas = sorted({str(x).strip().lower() for x in s_tbl["audio_sha256"].to_pylist()})
    canonical_set_local = set(canonical_shas)
    input_stats["canonical_songs"] = len(canonical_shas)

    if manifest_tasks is not None:
        requested = [t.audio_sha256 for t in manifest_tasks]
        available = [s for s in requested if s in canonical_set_local]
        input_stats["missing_from_audio_source"] = len(requested) - len(available)
        return resolved_mode, [SongTask(audio_sha256=s) for s in available], input_stats

    return resolved_mode, [SongTask(audio_sha256=s) for s in canonical_shas], input_stats


def _scan_max_shard_idx(*dirs: Path | None) -> int:
    max_idx = -1
    for d in dirs:
        if d is None or not d.is_dir():
            continue
        for p in d.iterdir():
            if p.is_file():
                m = _DEMUCS_SHARD_RE.match(p.name)
                if m:
                    max_idx = max(max_idx, int(m.group(1)))
    return max_idx


def _load_resumable_index(
    out_dir: Path,
    drive_sync_dir: Path | None,
) -> tuple[list[dict[str, Any]], set[str], int, int, int]:
    """Load complete 4-stem rows from existing `demucs_index.parquet` (out_dir & optional drive_sync_dir).

    Returns ``(valid_rows, completed_shas, max_shard_idx, pruned_partial_songs, prev_local_row_count)``.
    A song is kept ONLY iff all 4 required stems exist, have valid offsets/sizes, and their
    referenced shard exists on disk in ``out_dir`` or ``drive_sync_dir``.
    """
    local_idx = out_dir / "demucs_index.parquet"
    drive_idx = (drive_sync_dir / "demucs_index.parquet") if drive_sync_dir is not None else None

    prev_local_rows = 0
    by_sha: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    max_shard_idx = _scan_max_shard_idx(out_dir, drive_sync_dir)

    def _shard_exists(sname: str) -> bool:
        if (out_dir / sname).is_file():
            return True
        if drive_sync_dir is not None and (drive_sync_dir / sname).is_file():
            return True
        return False

    sources: list[tuple[Path, bool]] = []
    if drive_idx is not None and drive_idx.is_file():
        sources.append((drive_idx, False))
    if local_idx.is_file():
        sources.append((local_idx, True))

    for idx_file, is_local in sources:
        tbl = pq.read_table(idx_file)
        if is_local:
            prev_local_rows = int(tbl.num_rows)
        for row in tbl.to_pylist():
            sname = str(row["shard_name"])
            if not _shard_exists(sname):
                continue
            off = int(row["offset_bytes"])
            sz = int(row["size_bytes"])
            if off < 0 or sz <= 0:
                continue
            sha_k = str(row["audio_sha256"]).strip().lower()
            stem_k = str(row["stem_name"]).strip()
            if stem_k not in REQUIRED_STEMS:
                continue
            by_sha[sha_k][stem_k] = {
                "audio_sha256": sha_k,
                "stem_name": stem_k,
                "shard_name": sname,
                "offset_bytes": off,
                "size_bytes": sz,
                "codec": str(row["codec"]),
            }
            m = _DEMUCS_SHARD_RE.match(sname)
            if m:
                max_shard_idx = max(max_shard_idx, int(m.group(1)))

    valid_rows: list[dict[str, Any]] = []
    completed_shas: set[str] = set()
    pruned_partial = 0
    for sha_k, stem_map in sorted(by_sha.items()):
        if all(st in stem_map for st in REQUIRED_STEMS):
            for st in REQUIRED_STEMS:
                valid_rows.append(stem_map[st])
            completed_shas.add(sha_k)
        else:
            pruned_partial += 1

    return valid_rows, completed_shas, max_shard_idx, pruned_partial, prev_local_rows


def _build_drive_sync_manifest(
    *,
    out_dir: Path,
    drive_sync_dir: Path | None,
    index_rows: list[dict[str, Any]],
    new_shards_this_run: list[str],
    has_failed_log: bool,
) -> dict[str, Any]:
    shard_names = sorted({str(r["shard_name"]) for r in index_rows})
    files: list[dict[str, Any]] = []
    pending_sync: list[str] = []

    meta_names = ["demucs_index.parquet", "run_summary.json"]
    if has_failed_log:
        meta_names.append("failed_songs.jsonl")

    for fname in shard_names + meta_names:
        local_p = out_dir / fname
        drive_p = (drive_sync_dir / fname) if drive_sync_dir is not None else None
        sz = (
            int(local_p.stat().st_size)
            if local_p.is_file()
            else (int(drive_p.stat().st_size) if (drive_p is not None and drive_p.is_file()) else 0)
        )
        synced = bool(drive_p is not None and drive_p.is_file())
        if drive_sync_dir is not None and (not synced) and fname.startswith("demucs_shard_"):
            pending_sync.append(fname)
        files.append(
            {
                "name": fname,
                "kind": "shard" if fname.startswith("demucs_shard_") else "metadata",
                "size_bytes": sz,
                "local_present": local_p.is_file(),
                "drive_synced": synced,
            }
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "out_dir": str(out_dir),
        "drive_sync_dir": str(drive_sync_dir) if drive_sync_dir is not None else None,
        "total_shards": len(shard_names),
        "new_shards_this_run": list(new_shards_this_run),
        "pending_sync_shards": pending_sync,
        "files": files,
        "updated_at_utc": _utc_now_iso(),
    }


def _total_shard_bytes(
    out_dir: Path,
    drive_sync_dir: Path | None,
    index_rows: list[dict[str, Any]],
) -> int:
    total = 0
    for sname in {str(r["shard_name"]) for r in index_rows}:
        p_local = out_dir / sname
        if p_local.is_file():
            total += int(p_local.stat().st_size)
        elif drive_sync_dir is not None and (drive_sync_dir / sname).is_file():
            total += int((drive_sync_dir / sname).stat().st_size)
    return total


def build_demucs_ft_shards(
    *,
    out_dir: Path,
    canonical_dir: Path | None = None,
    webdataset_dir: Path | None = None,
    lazer_dir: Path | None = None,
    manifest_path: Path | None = None,
    audio_mode: Literal["auto", "webdataset", "local_ref", "manifest_paths"] = "auto",
    drive_sync_dir: Path | None = None,
    evict_local_shards: bool = False,
    model_name: str = V44_DEMUCS_MODEL,
    shifts: int = 1,
    overlap: float = 0.25,
    chunk_batch_size: int | None = None,
    device: str = "cuda",
    torch_home: Path | None = None,
    shard_size: int = 200,
    max_shard_mb: float = 0.0,
    resume: bool = False,
    overwrite: bool = False,
    max_songs: int = 0,
    codec: str = "opus",
    bitrate: str | None = None,
    gpu_workers: int = 1,
    decode_workers: int = 4,
    encode_workers: int = 4,
    prefetch: int = 8,
    max_duration_sec: float | None = None,
    max_consecutive_errors: int = 25,
    log_every: int = 10,
    separate_fn: Callable[..., np.ndarray] | None = None,
    offload_fn: Callable[..., None] | None = None,
) -> dict[str, Any]:
    """Extract 4-stem Demucs (`htdemucs_ft`) shards with atomic per-shard commits and resume."""
    if int(shard_size) < 1:
        raise ValueError(f"shard_size must be >= 1, got {shard_size!r}")
    if float(max_shard_mb) < 0.0 or not math.isfinite(float(max_shard_mb)):
        raise ValueError(f"max_shard_mb must be finite and >= 0, got {max_shard_mb!r}")
    if int(shifts) < 0:
        raise ValueError(f"shifts must be >= 0, got {shifts!r}")
    if not (math.isfinite(float(overlap)) and 0.0 <= float(overlap) < 1.0):
        raise ValueError(f"overlap must be finite and in [0.0, 1.0), got {overlap!r}")
    explicit_chunk_bs = chunk_batch_size is not None
    if chunk_batch_size is None:
        eff_chunk_batch_size: int | None = None
    elif (
        isinstance(chunk_batch_size, bool)
        or not isinstance(chunk_batch_size, (int, np.integer))
        or int(chunk_batch_size) < 1
    ):
        raise ValueError(f"chunk_batch_size must be >= 1, got {chunk_batch_size!r}")
    else:
        eff_chunk_batch_size = int(chunk_batch_size)
    if int(max_songs) < 0:
        raise ValueError(f"max_songs must be >= 0, got {max_songs!r}")
    if int(gpu_workers) < 1:
        raise ValueError(f"gpu_workers must be >= 1, got {gpu_workers!r}")
    if resume and overwrite:
        raise ValueError("--resume and --overwrite are mutually exclusive")

    codec_spec = resolve_codec_spec(codec=codec, bitrate=bitrate)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    sync_path: Path | None = Path(drive_sync_dir) if drive_sync_dir is not None else None
    if sync_path is not None:
        sync_path.mkdir(parents=True, exist_ok=True)
        if sync_path.resolve() == out_path.resolve():
            sync_path = None
            evict_local_shards = False

    if evict_local_shards and sync_path is None:
        raise ValueError("--evict-local-shards requires a distinct --drive-sync-dir")

    idx_path = out_path / "demucs_index.parquet"
    summary_path = out_path / "run_summary.json"
    failed_log_path = out_path / "failed_songs.jsonl"
    manifest_sync_path = out_path / "drive_sync_manifest.json"
    ipc_spill_dir = out_path / "_ipc_tmp"

    if (not resume) and (not overwrite):
        existing_idx_found = idx_path.is_file() or (
            sync_path is not None and (sync_path / "demucs_index.parquet").is_file()
        )
        if existing_idx_found:
            raise FileExistsError(
                f"Existing demucs_index.parquet found in {out_path}"
                + (f" or {sync_path}" if sync_path is not None else "")
                + "; pass --resume to continue cleanly or --overwrite to rebuild from scratch"
            )

    if overwrite:
        for p in out_path.iterdir():
            if p.is_file() and (
                _DEMUCS_SHARD_RE.match(p.name)
                or p.name
                in ("demucs_index.parquet", "run_summary.json", "failed_songs.jsonl", "drive_sync_manifest.json")
                or p.name.endswith(".tmp")
            ):
                p.unlink(missing_ok=True)

    _cleanup_orphan_tmps(out_path)
    _cleanup_orphan_tmps(sync_path)
    if ipc_spill_dir.is_dir():
        shutil.rmtree(ipc_spill_dir, ignore_errors=True)

    resolved_mode, all_tasks, input_stats = _resolve_audio_mode_and_targets(
        canonical_dir=canonical_dir,
        webdataset_dir=webdataset_dir,
        manifest_path=manifest_path,
        audio_mode=audio_mode,
    )

    if resume:
        valid_rows, completed_shas, max_shard_idx, pruned_partial, prev_local_rows = _load_resumable_index(
            out_path, sync_path
        )
    else:
        valid_rows = []
        completed_shas = set()
        max_shard_idx = _scan_max_shard_idx(out_path, sync_path)
        pruned_partial = 0
        prev_local_rows = 0

    synced_shards_this_run = 0
    if sync_path is not None and valid_rows:
        for sname in sorted({str(r["shard_name"]) for r in valid_rows}):
            local_s = out_path / sname
            drive_s = sync_path / sname
            if local_s.is_file() and not drive_s.is_file():
                _copy_file_atomic(local_s, drive_s)
                synced_shards_this_run += 1

    target_set = {t.audio_sha256 for t in all_tasks}
    already_completed_in_target = len(target_set & completed_shas)
    todo_tasks = [t for t in all_tasks if t.audio_sha256 not in completed_shas]
    if max_songs > 0:
        todo_tasks = todo_tasks[: int(max_songs)]

    resolved_torch_home = (
        _resolve_torch_home(torch_home)
        if todo_tasks
        else (Path(torch_home) if torch_home is not None else None)
    )

    sep_callable = separate_fn or separate_stereo_44k1_to_4stems_48k
    sep_has_chunk_bs = _should_forward_chunk_batch_size(sep_callable, explicit_chunk_bs=explicit_chunk_bs)
    offload_callable = offload_fn or offload_htdemucs_cache

    next_shard_idx = max_shard_idx + 1
    max_shard_bytes = int(float(max_shard_mb) * 1024 * 1024) if float(max_shard_mb) > 0.0 else 0
    eff_gpu_workers = max(1, min(int(gpu_workers), len(todo_tasks))) if todo_tasks else 1
    eff_decode_workers = max(1, int(decode_workers))
    eff_encode_workers = max(1, int(encode_workers))
    eff_prefetch = max(1, int(prefetch))
    eff_encode_queue = max(2, min(4, eff_encode_workers))
    eff_log_every = max(1, int(log_every))

    cur_tf: tarfile.TarFile | None = None
    cur_sname: str = ""
    cur_tmp_path: Path | None = None
    cur_song_shas: list[str] = []
    cur_shard_bytes = 0
    shards_written_this_run = 0
    new_shards_this_run: list[str] = []
    last_completed_shard: str | None = None
    newly_completed = 0
    attempted_this_run = 0
    nan_failures = 0
    consecutive_errors = 0
    failed_records: list[dict[str, Any]] = []
    worker_peak_vram: dict[int, float] = {}
    t0 = time.perf_counter()

    def _current_peak_vram_mb() -> float | None:
        if eff_gpu_workers > 1:
            if not worker_peak_vram:
                return None
            return round(sum(worker_peak_vram.values()), 2)
        return _query_peak_vram_mb(device)

    def _build_summary(status: str) -> dict[str, Any]:
        elapsed = max(time.perf_counter() - t0, 1e-6)
        songs_per_min = (newly_completed / elapsed) * 60.0 if newly_completed > 0 else 0.0
        remaining = max(0, len(todo_tasks) - attempted_this_run)
        eta_min = (remaining / songs_per_min) if (songs_per_min > 1e-9 and remaining > 0) else 0.0
        completed_total = len({str(r["audio_sha256"]) for r in valid_rows})
        total_shards = len({str(r["shard_name"]) for r in valid_rows})
        return {
            "schema_version": SCHEMA_VERSION,
            "status": status,
            "model": str(model_name),
            "shifts": int(shifts),
            "overlap": float(overlap),
            "chunk_batch_size": eff_chunk_batch_size if eff_chunk_batch_size is not None else "auto",
            "device": str(device),
            "gpu_workers": int(eff_gpu_workers),
            "codec": codec_spec.codec_label,
            "shard_size": int(shard_size),
            "max_shard_mb": float(max_shard_mb),
            "audio_mode": resolved_mode,
            "input_stats": input_stats,
            "total_target_songs": len(all_tasks),
            "scheduled_this_run": len(todo_tasks),
            "already_completed_before_run": already_completed_in_target,
            "pruned_partial_songs": pruned_partial,
            "newly_completed_songs": newly_completed,
            "total_completed_songs": completed_total,
            "remaining_songs": remaining,
            "failed_songs_this_run": len(failed_records),
            "nan_failures_this_run": nan_failures,
            "zero_nan_verified": (nan_failures == 0),
            "shards_written_this_run": shards_written_this_run,
            "total_shards": total_shards,
            "total_index_rows": len(valid_rows),
            "total_shard_bytes": _total_shard_bytes(out_path, sync_path, valid_rows),
            "elapsed_sec": round(elapsed, 2),
            "songs_per_min": round(songs_per_min, 2),
            "eta_min": round(eta_min, 2),
            "peak_vram_mb": _current_peak_vram_mb(),
            "peak_vram_per_worker_mb": (
                {str(k): round(v, 2) for k, v in sorted(worker_peak_vram.items())}
                if worker_peak_vram
                else None
            ),
            "last_completed_shard": last_completed_shard,
            "drive_sync_dir": str(sync_path) if sync_path is not None else None,
            "synced_shards_this_run": synced_shards_this_run,
            "updated_at_utc": _utc_now_iso(),
        }

    def _persist_metadata(status: str) -> dict[str, Any]:
        valid_rows.sort(key=lambda r: (str(r["audio_sha256"]), STEM_ORDER.index(str(r["stem_name"]))))
        _write_table_atomic(pa.Table.from_pylist(valid_rows, schema=demucs_index_pa_schema()), idx_path)
        if failed_records:
            _write_jsonl_atomic(failed_records, failed_log_path)
        summary = _build_summary(status)
        _write_json_atomic(summary, summary_path)
        sync_manifest = _build_drive_sync_manifest(
            out_dir=out_path,
            drive_sync_dir=sync_path,
            index_rows=valid_rows,
            new_shards_this_run=new_shards_this_run,
            has_failed_log=bool(failed_records),
        )
        _write_json_atomic(sync_manifest, manifest_sync_path)

        if sync_path is not None:
            _copy_file_atomic(idx_path, sync_path / "demucs_index.parquet")
            if failed_records and failed_log_path.is_file():
                _copy_file_atomic(failed_log_path, sync_path / "failed_songs.jsonl")
            _copy_file_atomic(summary_path, sync_path / "run_summary.json")
            sync_manifest_after = _build_drive_sync_manifest(
                out_dir=out_path,
                drive_sync_dir=sync_path,
                index_rows=valid_rows,
                new_shards_this_run=new_shards_this_run,
                has_failed_log=bool(failed_records),
            )
            _write_json_atomic(sync_manifest_after, manifest_sync_path)
            _copy_file_atomic(manifest_sync_path, sync_path / "drive_sync_manifest.json")
        return summary

    def _open_new_shard() -> None:
        nonlocal cur_tf, cur_sname, cur_tmp_path
        cur_sname = f"demucs_shard_{next_shard_idx:04d}.tar"
        cur_tmp_path = out_path / f"{cur_sname}.tmp"
        cur_tf = tarfile.open(cur_tmp_path, "w", format=tarfile.PAX_FORMAT)

    def _flush_shard(*, final_flush: bool = False) -> None:
        nonlocal cur_tf, cur_sname, cur_tmp_path, cur_shard_bytes
        nonlocal next_shard_idx, shards_written_this_run, last_completed_shard, synced_shards_this_run
        if cur_tf is None or not cur_song_shas or cur_tmp_path is None:
            return
        cur_tf.close()
        cur_tf = None

        offsets: dict[str, tuple[int, int]] = {}
        with tarfile.open(cur_tmp_path, "r") as rtf:
            for info in rtf.getmembers():
                offsets[info.name] = (int(info.offset_data), int(info.size))

        new_rows: list[dict[str, Any]] = []
        for sha_m in cur_song_shas:
            for stem_m in REQUIRED_STEMS:
                mname = f"{sha_m}.{stem_m}.{codec_spec.ext}"
                if mname not in offsets:
                    raise RuntimeError(f"Integrity error: missing member {mname} in {cur_sname}")
                off, sz = offsets[mname]
                if sz <= 0:
                    raise RuntimeError(f"Integrity error: empty member {mname} in {cur_sname}")
                new_rows.append(
                    {
                        "audio_sha256": sha_m,
                        "stem_name": stem_m,
                        "shard_name": cur_sname,
                        "offset_bytes": off,
                        "size_bytes": sz,
                        "codec": codec_spec.codec_label,
                    }
                )

        final_shard_path = out_path / cur_sname
        os.replace(cur_tmp_path, final_shard_path)
        cur_tmp_path = None

        # Copy completed shard to Drive BEFORE flushing demucs_index.parquet to Drive
        if sync_path is not None:
            _copy_file_atomic(final_shard_path, sync_path / cur_sname)
            synced_shards_this_run += 1

        valid_rows.extend(new_rows)
        shards_written_this_run += 1
        new_shards_this_run.append(cur_sname)
        last_completed_shard = cur_sname
        flushed_songs = len(cur_song_shas)
        cur_song_shas.clear()
        cur_shard_bytes = 0
        next_shard_idx += 1

        if evict_local_shards and sync_path is not None and (sync_path / cur_sname).is_file():
            final_shard_path.unlink(missing_ok=True)

        status_now = (
            ("completed_with_errors" if failed_records else "completed")
            if final_flush
            else "in_progress"
        )
        rep_now = _persist_metadata(status_now)
        vram_str = f"{rep_now['peak_vram_mb']:.0f}MB" if rep_now["peak_vram_mb"] is not None else "n/a"
        print(
            f"[build_demucs_ft_shards] Flushed {last_completed_shard} ({flushed_songs} songs, w={eff_gpu_workers}) | "
            f"done={newly_completed}/{len(todo_tasks)} (total={rep_now['total_completed_songs']}) | "
            f"rate={rep_now['songs_per_min']:.1f} songs/min | ETA={rep_now['eta_min']:.1f}m | "
            f"peak_vram={vram_str} | errors={len(failed_records)} | nan={nan_failures}",
            file=sys.stderr,
            flush=True,
        )

    def _record_failure(sha: str, stage: str, error: str, *, is_nan: bool = False) -> None:
        nonlocal nan_failures, consecutive_errors, attempted_this_run
        attempted_this_run += 1
        consecutive_errors += 1
        if is_nan:
            nan_failures += 1
        rec = {
            "audio_sha256": sha,
            "stage": stage,
            "error": str(error),
            "timestamp_utc": _utc_now_iso(),
        }
        failed_records.append(rec)
        print(
            f"[build_demucs_ft_shards] SKIP {sha[:12]} stage={stage}: {error}",
            file=sys.stderr,
            flush=True,
        )
        if max_consecutive_errors > 0 and consecutive_errors >= int(max_consecutive_errors):
            raise RuntimeError(
                f"Aborting after {consecutive_errors} consecutive song failures "
                f"(last: {sha[:12]} [{stage}] {error})"
            )

    def _commit_song_blobs(sha: str, blobs: list[tuple[str, bytes]]) -> None:
        nonlocal cur_shard_bytes, newly_completed, attempted_this_run, consecutive_errors
        if len(blobs) != len(REQUIRED_STEMS) or [s for s, _ in blobs] != list(REQUIRED_STEMS):
            _record_failure(sha, "validate", f"Incomplete or misordered stems for {sha}")
            return
        total_song_bytes = sum(len(b) for _, b in blobs)

        # Enforce shard boundaries BEFORE adding any stem so all 4 stems commit atomically to 1 shard
        if cur_song_shas and (
            len(cur_song_shas) >= int(shard_size)
            or (max_shard_bytes > 0 and cur_shard_bytes + total_song_bytes > max_shard_bytes)
        ):
            _flush_shard(final_flush=False)

        if cur_tf is None:
            _open_new_shard()
        assert cur_tf is not None

        for stem_name, blob in blobs:
            ti = tarfile.TarInfo(name=f"{sha}.{stem_name}.{codec_spec.ext}")
            ti.size = len(blob)
            cur_tf.addfile(ti, io.BytesIO(blob))

        cur_song_shas.append(sha)
        cur_shard_bytes += total_song_bytes
        newly_completed += 1
        attempted_this_run += 1
        consecutive_errors = 0

        if len(cur_song_shas) >= int(shard_size):
            _flush_shard(final_flush=False)
        elif newly_completed % eff_log_every == 0:
            elapsed = max(time.perf_counter() - t0, 1e-6)
            spm = (newly_completed / elapsed) * 60.0
            rem = max(0, len(todo_tasks) - attempted_this_run)
            eta_m = (rem / spm) if spm > 1e-9 else 0.0
            vram = _current_peak_vram_mb()
            vram_str = f"{vram:.0f}MB" if vram is not None else "n/a"
            print(
                f"[build_demucs_ft_shards] {newly_completed}/{len(todo_tasks)} songs (w={eff_gpu_workers}) | "
                f"{spm:.1f} songs/min | ETA {eta_m:.1f}m | peak_vram={vram_str} | "
                f"errors={len(failed_records)} | nan={nan_failures}",
                file=sys.stderr,
                flush=True,
            )

    def _commit_pending_song(pending: _PendingEncodedSong) -> None:
        blobs: list[tuple[str, bytes]] = []
        try:
            for stem_name, fut in pending.stem_futures:
                blob = fut.result()
                if not blob:
                    raise RuntimeError(f"Empty encoded blob for stem={stem_name}")
                blobs.append((stem_name, blob))
        except Exception as exc:
            _record_failure(pending.sha, "encode", f"{type(exc).__name__}: {exc}")
            return
        _commit_song_blobs(pending.sha, blobs)

    loader_ctx: AudioLoader | None = None
    ran_single_gpu_loop = False
    worker_procs: list[Any] = []
    mp_queues: list[Any] = []
    try:
        if todo_tasks and eff_gpu_workers == 1:
            if resolved_mode != "manifest_paths":
                loader_ctx = AudioLoader(
                    mode=resolved_mode,
                    canonical_dir=canonical_dir if resolved_mode == "local_ref" else None,
                    lazer_dir=lazer_dir,
                    webdataset_dir=webdataset_dir,
                )

            encode_queue: deque[_PendingEncodedSong] = deque()
            decode_queue: deque[Future[_DecodeOutcome]] = deque()
            next_submit_idx = 0

            with (
                ThreadPoolExecutor(max_workers=eff_decode_workers, thread_name_prefix="demucs-dec") as dec_pool,
                ThreadPoolExecutor(max_workers=eff_encode_workers, thread_name_prefix="demucs-enc") as enc_pool,
            ):
                while next_submit_idx < len(todo_tasks) and len(decode_queue) < eff_prefetch:
                    decode_queue.append(
                        dec_pool.submit(_decode_one_task, todo_tasks[next_submit_idx], loader_ctx, max_duration_sec)
                    )
                    next_submit_idx += 1

                ran_single_gpu_loop = True
                while decode_queue:
                    dec_fut = decode_queue.popleft()
                    if next_submit_idx < len(todo_tasks):
                        decode_queue.append(
                            dec_pool.submit(_decode_one_task, todo_tasks[next_submit_idx], loader_ctx, max_duration_sec)
                        )
                        next_submit_idx += 1

                    while encode_queue and all(f.done() for _, f in encode_queue[0].stem_futures):
                        _commit_pending_song(encode_queue.popleft())

                    outcome = dec_fut.result()
                    if outcome.error_stage is not None or outcome.stereo_44k1 is None:
                        _record_failure(
                            outcome.sha,
                            outcome.error_stage or "decode",
                            outcome.error_msg or "Unknown decode failure",
                        )
                        continue

                    try:
                        sep_kwargs_single: dict[str, Any] = {
                            "target_len_48k": outcome.target_len_48k,
                            "device": device,
                            "torch_home": resolved_torch_home,
                            "offload_to_cpu": False,
                            "model_name": model_name,
                            "shifts": shifts,
                            "overlap": overlap,
                        }
                        if sep_has_chunk_bs:
                            sep_kwargs_single["chunk_batch_size"] = eff_chunk_batch_size
                        raw_stems = sep_callable(outcome.stereo_44k1, **sep_kwargs_single)
                    except Exception as exc:
                        _record_failure(outcome.sha, "separate", f"{type(exc).__name__}: {exc}")
                        continue

                    stems_48k, val_err, is_nan = _validate_separated_stems(raw_stems)
                    if val_err is not None or stems_48k is None:
                        _record_failure(
                            outcome.sha,
                            "nan_check" if is_nan else "validate",
                            val_err or "Invalid stems",
                            is_nan=is_nan,
                        )
                        continue

                    while len(encode_queue) >= eff_encode_queue:
                        _commit_pending_song(encode_queue.popleft())

                    stem_futs = [
                        (
                            stem_name,
                            enc_pool.submit(encode_stem_mono_48k, stems_48k[s_idx], codec_spec),
                        )
                        for s_idx, stem_name in enumerate(REQUIRED_STEMS)
                    ]
                    encode_queue.append(_PendingEncodedSong(sha=outcome.sha, stem_futures=stem_futs))

                while encode_queue:
                    _commit_pending_song(encode_queue.popleft())

        elif todo_tasks and eff_gpu_workers > 1:
            ctx = mp.get_context("spawn")
            task_q = ctx.Queue()
            result_q = ctx.Queue(maxsize=max(4, eff_gpu_workers * 2))
            mp_queues.extend([task_q, result_q])

            per_worker_prefetch = max(2, math.ceil(eff_prefetch / eff_gpu_workers))
            cur_tmp_env = os.environ.get("TEMP") or os.environ.get("TMP") or tempfile.gettempdir()

            # Cap BLAS/OpenMP threads BEFORE spawning child workers so NumPy/PyArrow/Torch
            # initialize single-threaded inside each spawned worker (zero context-switch thrashing).
            saved_thread_env = {k: os.environ.get(k) for k in _MULTIWORKER_THREAD_CAP_VARS}
            try:
                for env_k in _MULTIWORKER_THREAD_CAP_VARS:
                    os.environ[env_k] = "1"
                for wid in range(eff_gpu_workers):
                    wcfg = _GpuWorkerConfig(
                        worker_id=wid,
                        audio_mode=resolved_mode,
                        canonical_dir=str(canonical_dir) if canonical_dir is not None else None,
                        lazer_dir=str(lazer_dir) if lazer_dir is not None else None,
                        webdataset_dir=str(webdataset_dir) if webdataset_dir is not None else None,
                        ipc_dir=str(ipc_spill_dir),
                        model_name=str(model_name),
                        shifts=int(shifts),
                        overlap=float(overlap),
                        chunk_batch_size=eff_chunk_batch_size,
                        explicit_chunk_bs=explicit_chunk_bs,
                        device=str(device),
                        torch_home=str(resolved_torch_home) if resolved_torch_home is not None else None,
                        codec_spec=codec_spec,
                        decode_workers=eff_decode_workers,
                        encode_workers=eff_encode_workers,
                        prefetch=per_worker_prefetch,
                        max_duration_sec=max_duration_sec,
                        temp_dir=str(cur_tmp_env) if cur_tmp_env else None,
                        use_init_lock=(separate_fn is None),
                        limit_blas_threads=True,
                        separate_fn=separate_fn,
                        offload_fn=offload_fn,
                    )
                    proc = ctx.Process(target=_gpu_worker_main, args=(wcfg, task_q, result_q), name=f"demucs-gpu-{wid}")
                    proc.start()
                    worker_procs.append(proc)
            finally:
                for env_k, prev_val in saved_thread_env.items():
                    if prev_val is None:
                        os.environ.pop(env_k, None)
                    else:
                        os.environ[env_k] = prev_val

            for t in todo_tasks:
                task_q.put(t)
            for _ in range(eff_gpu_workers):
                task_q.put(None)

            done_workers = 0
            while done_workers < eff_gpu_workers:
                try:
                    msg = result_q.get(timeout=1.0)
                except queue.Empty:
                    dead_bad = [p for p in worker_procs if (not p.is_alive()) and (p.exitcode not in (0, None))]
                    if dead_bad:
                        codes = ", ".join(f"{p.name}={p.exitcode}" for p in dead_bad)
                        raise RuntimeError(f"GPU worker process(es) terminated unexpectedly: {codes}")
                    if all(not p.is_alive() for p in worker_procs) and result_q.empty():
                        raise RuntimeError(
                            f"All {eff_gpu_workers} GPU workers exited before completing ({done_workers} sent done)"
                        )
                    continue

                kind = msg[0]
                if kind == "ok_inline":
                    _, wid, sha, blobs, pvram = msg
                    if pvram is not None:
                        worker_peak_vram[int(wid)] = float(pvram)
                    _commit_song_blobs(sha, blobs)
                elif kind == "ok_files":
                    _, wid, sha, file_entries, pvram = msg
                    if pvram is not None:
                        worker_peak_vram[int(wid)] = float(pvram)
                    blobs_read: list[tuple[str, bytes]] = []
                    read_err: str | None = None
                    try:
                        for stem_name, fp_s in file_entries:
                            fp = Path(fp_s)
                            blobs_read.append((stem_name, fp.read_bytes()))
                    except Exception as exc:
                        read_err = f"{type(exc).__name__}: {exc}"
                    finally:
                        for _, fp_s in file_entries:
                            Path(fp_s).unlink(missing_ok=True)
                    if read_err is not None:
                        _record_failure(sha, "ipc_read", read_err)
                    else:
                        _commit_song_blobs(sha, blobs_read)
                elif kind == "err":
                    _, wid, sha, stage, err_msg, is_nan, pvram = msg
                    if pvram is not None:
                        worker_peak_vram[int(wid)] = float(pvram)
                    _record_failure(sha, stage, err_msg, is_nan=bool(is_nan))
                elif kind == "done":
                    _, wid, pvram = msg
                    if pvram is not None:
                        worker_peak_vram[int(wid)] = float(pvram)
                    done_workers += 1

            for p in worker_procs:
                p.join(timeout=30.0)
                if p.exitcode not in (0, None):
                    raise RuntimeError(f"GPU worker {p.name} exited with code {p.exitcode}")

        _flush_shard(final_flush=True)

        final_status = "completed_with_errors" if failed_records else "completed"
        need_meta_flush = (
            shards_written_this_run == 0
            or pruned_partial > 0
            or len(valid_rows) != prev_local_rows
            or not idx_path.is_file()
            or not summary_path.is_file()
            or bool(failed_records)
        )
        if need_meta_flush:
            final_summary = _persist_metadata(final_status)
        else:
            final_summary = _build_summary(final_status)
            _write_json_atomic(final_summary, summary_path)
            if sync_path is not None:
                _copy_file_atomic(summary_path, sync_path / "run_summary.json")

        final_summary["failed_songs"] = list(failed_records)
        return final_summary
    finally:
        for p in worker_procs:
            if p.is_alive():
                p.terminate()
                p.join(timeout=5.0)
        for q_obj in mp_queues:
            try:
                q_obj.close()
                q_obj.cancel_join_thread()
            except Exception:
                pass
        if ipc_spill_dir.is_dir():
            shutil.rmtree(ipc_spill_dir, ignore_errors=True)
        if cur_tf is not None:
            try:
                cur_tf.close()
            except Exception:
                pass
        if cur_tmp_path is not None and cur_tmp_path.exists():
            cur_tmp_path.unlink(missing_ok=True)
        if loader_ctx is not None:
            loader_ctx.close()
        if ran_single_gpu_loop:
            try:
                offload_callable(resolved_torch_home, model_name=model_name)
            except TypeError:
                offload_callable(resolved_torch_home)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m liquid_mania.v4.dataset.build_demucs_ft_shards",
        description="Resumable GPU cloud stem sharding CLI (htdemucs_ft) for Liquid-Mania v4.4.",
    )
    parser.add_argument("--canonical-dir", type=Path, default=None, help="Canonical dataset dir (songs.parquet).")
    parser.add_argument(
        "--webdataset-dir",
        type=Path,
        default=None,
        help="WebDataset mix shards dir (audio_index.parquet + shard_XXXX.tar).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional target song manifest (.parquet/.json/.jsonl/.csv/.tsv/.txt).",
    )
    parser.add_argument("--lazer-dir", type=Path, default=None, help="osu!lazer root if using local_ref mode.")
    parser.add_argument(
        "--audio-mode",
        choices=("auto", "webdataset", "local_ref", "manifest_paths"),
        default="auto",
        help="Audio source resolution mode (default: auto).",
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="Output shard & demucs_index.parquet directory.")
    parser.add_argument(
        "--drive-sync-dir",
        type=Path,
        default=None,
        help="Optional Google Drive / persistent directory for per-shard atomic copy/sync.",
    )
    parser.add_argument(
        "--evict-local-shards",
        action="store_true",
        help="Delete local shard from --out-dir after verified atomic copy to --drive-sync-dir.",
    )
    parser.add_argument("--model", type=str, default=V44_DEMUCS_MODEL, help="Demucs model name (default: htdemucs_ft).")
    parser.add_argument("--shifts", type=int, default=1, help="Demucs equivariant shift count (default: 1).")
    parser.add_argument("--overlap", type=float, default=0.25, help="Demucs segment overlap in [0, 1) (default: 0.25).")
    parser.add_argument(
        "--chunk-batch-size",
        type=int,
        default=None,
        help="Concurrent Demucs chunks per GPU forward mini-batch (default: auto -> 4 on <24 GiB GPU, 8 on >=24 GiB GPU, 1 on CPU).",
    )
    parser.add_argument("--device", type=str, default="cuda", help="Torch device (default: cuda; supports cpu/auto).")
    parser.add_argument("--torch-home", type=Path, default=None, help="Explicit TORCH_HOME / HF cache root.")
    parser.add_argument(
        "--shard-size",
        type=int,
        default=200,
        help="Songs per PAX tar shard before atomic flush (default: 200).",
    )
    parser.add_argument(
        "--max-shard-mb",
        type=float,
        default=0.0,
        help="Optional secondary shard size cap in MiB (0 disables byte cap; default: 0).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume cleanly by skipping songs with all 4 stems present in demucs_index.parquet.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete existing demucs_shard_*.tar and demucs_index.parquet in --out-dir and rebuild.",
    )
    parser.add_argument(
        "--max-songs",
        type=int,
        default=0,
        help="Optional cap on pending songs to process this run (0 = all; useful for smoke tests).",
    )
    parser.add_argument(
        "--codec",
        type=str,
        default="opus",
        help="Stem audio codec: opus (default, 64k mono 48k), opus_96k, flac, or pcm16/wav.",
    )
    parser.add_argument("--bitrate", type=str, default=None, help="Optional bitrate override for opus (default: 64k).")
    parser.add_argument(
        "--gpu-workers",
        type=int,
        default=1,
        help="Concurrent GPU model-replica worker processes (e.g. 2-6 on 96 GiB Blackwell G4; default: 1).",
    )
    parser.add_argument(
        "--decode-workers",
        type=int,
        default=4,
        help="Background CPU audio decode threads per GPU worker (default: 4).",
    )
    parser.add_argument(
        "--encode-workers",
        type=int,
        default=4,
        help="Background CPU stem encoding threads per GPU worker (default: 4).",
    )
    parser.add_argument(
        "--prefetch",
        type=int,
        default=8,
        help="Total decoded songs buffered ahead of GPU across workers (default: 8).",
    )
    parser.add_argument(
        "--max-duration-sec",
        type=float,
        default=None,
        help="Optional max song duration guard in seconds.",
    )
    parser.add_argument(
        "--max-consecutive-errors",
        type=int,
        default=25,
        help="Abort after this many consecutive song failures (0 disables; default: 25).",
    )
    parser.add_argument("--log-every", type=int, default=10, help="Stderr telemetry cadence in songs (default: 10).")
    parser.add_argument("--temp-dir", type=Path, default=None, help="Explicit temp directory override (zero C: writes).")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    old_tmp = {k: os.environ.get(k) for k in ("TMP", "TEMP", "TMPDIR")}
    old_tempdir = tempfile.tempdir
    auto_tmp_dir: Path | None = None
    try:
        cur_temp = os.environ.get("TEMP", "") or os.environ.get("TMP", "")
        need_redirect = args.temp_dir is not None or (
            os.name == "nt" and ((not cur_temp) or _is_windows_c_path(cur_temp))
        )
        if need_redirect:
            if args.temp_dir is not None:
                t_dir = Path(args.temp_dir)
            else:
                t_dir = Path(args.out_dir) / "_tmp"
                auto_tmp_dir = t_dir
            t_dir.mkdir(parents=True, exist_ok=True)
            s_dir = str(t_dir)
            os.environ["TMP"] = s_dir
            os.environ["TEMP"] = s_dir
            os.environ["TMPDIR"] = s_dir
            tempfile.tempdir = s_dir
        elif cur_temp:
            os.environ.setdefault("TMP", cur_temp)
            os.environ.setdefault("TEMP", cur_temp)
            os.environ.setdefault("TMPDIR", cur_temp)
            tempfile.tempdir = cur_temp

        rep = build_demucs_ft_shards(
            out_dir=args.out_dir,
            canonical_dir=args.canonical_dir,
            webdataset_dir=args.webdataset_dir,
            lazer_dir=args.lazer_dir,
            manifest_path=args.manifest,
            audio_mode=args.audio_mode,
            drive_sync_dir=args.drive_sync_dir,
            evict_local_shards=args.evict_local_shards,
            model_name=args.model,
            shifts=args.shifts,
            overlap=args.overlap,
            chunk_batch_size=args.chunk_batch_size,
            device=args.device,
            torch_home=args.torch_home,
            shard_size=args.shard_size,
            max_shard_mb=args.max_shard_mb,
            resume=args.resume,
            overwrite=args.overwrite,
            max_songs=args.max_songs,
            codec=args.codec,
            bitrate=args.bitrate,
            gpu_workers=args.gpu_workers,
            decode_workers=args.decode_workers,
            encode_workers=args.encode_workers,
            prefetch=args.prefetch,
            max_duration_sec=args.max_duration_sec,
            max_consecutive_errors=args.max_consecutive_errors,
            log_every=args.log_every,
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
