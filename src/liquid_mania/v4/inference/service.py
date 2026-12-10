"""Single-GPU Wave-4 inference service, D1 Demucs offload, checkpoint hot-switch, .osu import & eager packaging.

Strict isolation: zero liquid_mania.inference, ncps, beat_this, or torchaudio imports.
All temp/cache writes are redirected off C: strictly via configure_runtime_dirs() in CLI main().
"""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import contextlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
import gc
import importlib.util
import json
import logging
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
from typing import Any, Callable, Literal
from urllib.parse import quote
import uuid
import zipfile

import numpy as np
import torch

from liquid_mania.v4.audio_ssm import (
    AudioSSMResult,
    SharedSpectralFeatures,
    compute_audio_ssm,
    extract_shared_100hz_features,
)
from liquid_mania.v4.dataset.audio_loader import (
    decode_file_mono_48k,
    separate_file_5ch_48k,
)
from liquid_mania.v4.dataset.osu_lossless import (
    LosslessNote,
    LosslessOsuChart,
    LosslessTimingPoint,
    OsuParseError,
    _decode_osu_bytes,
    _parse_finite_float,
    _parse_finite_int,
    compute_has_nontrivial_hitsounds,
    parse_osu_lossless,
    serialize_osu_lossless,
)
from liquid_mania.v4.dataset.schema import (
    DAN_TIERS,
    STYLE_MAJORS,
    STYLE_SUBTYPES_BY_MAJOR,
)
from liquid_mania.v4.eval.audio_salience import compute_audio_salience
from liquid_mania.v4.eval.diagnostics import compute_offline_diagnostics, is_rosu_pp_available
from liquid_mania.v4.eval.keysound_render import render_keysound_wav
from liquid_mania.v4.eval.schema import AudioSalience, CalibrationConfig, EvalChart
from liquid_mania.v4.inference.schemas import (
    CreateGenerationJobInput,
    DanTarget,
    ErrorBody,
    ErrorCode,
    EvalSummary,
    JobListResponse,
    JobRecord,
    JobStage,
    JobStatus,
    KeysoundMix,
    OsuTimingImportResponse,
    PaginationMeta,
    PostGenerationMetrics,
    PreviewDataResponse,
    PreviewRedLine,
    SectionPreviewItem,
    SectionStyleOverride,
    SunnySrTarget,
    SystemInfoResponse,
    TimingCandidateResponse,
    TimingResponse,
    validate_idempotency_key,
)
from liquid_mania.v4.model.liquid_v4_net import (
    LiquidManiaV4Net,
    V4GeneratedChart,
    V4GenerationRequest,
)
from liquid_mania.v4.model.prefix_cond import PrefixVocab
from liquid_mania.v4.structure import StructureFeatures
from liquid_mania.v4.timing.arrowvortex import ArrowVortexTimingEngine
from liquid_mania.v4.timing.interface import BeatGrid, RedLine, TimingResult

logger = logging.getLogger(__name__)

CANONICAL_SR: int = 48000
MAX_UPLOAD_MB: int = 50
MAX_UPLOAD_BYTES: int = MAX_UPLOAD_MB * 1024 * 1024
MAX_OSU_IMPORT_BYTES: int = 2 * 1024 * 1024
MIN_DURATION_SEC: float = 10.0
MAX_DURATION_SEC: int = 360
ALLOWED_AUDIO_EXTENSIONS: frozenset[str] = frozenset({".mp3", ".ogg", ".wav", ".flac"})
HIGHER_IS_BETTER_EVAL_KEYS: tuple[str, ...] = (
    "prec_no_air",
    "recall_skeleton",
    "accent_corr",
    "layer_consistency",
    "section_consistency",
    "pr_corr",
)
_WINDOWS_RESERVED_NAMES: frozenset[str] = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)
_CTRL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")
_WIN_ILLEGAL_RE = re.compile(r'[<>:"/\\|?*]')
_NEWLINE_RE = re.compile(r"[\r\n]+")
_ASCII_SAFE_RE = re.compile(r"[^A-Za-z0-9 _\-\[\]().,!'+&]")


class APIError(Exception):
    """Structured domain error serialized directly into ErrorEnvelope by web_app.py."""

    def __init__(
        self,
        status_code: int,
        code: ErrorCode,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = int(status_code)
        self.code: ErrorCode = code
        self.message = str(message)
        self.details: dict[str, Any] = dict(details) if details is not None else {}


class _ExportInvariantError(RuntimeError):
    """Internal violation of v4-RC export invariants (never silently mutated)."""


def is_demucs_available() -> bool:
    """Patchable probe for optional demucs package (required for D1 checkpoints)."""
    return importlib.util.find_spec("demucs") is not None


def configure_runtime_dirs(work_dir: Path, torch_home: Path) -> None:
    """Redirect temp, Torch Hub, and HuggingFace caches strictly off C: (CLI main() only)."""
    work_path = Path(work_dir)
    tmp_dir = work_path / "tmp"
    torch_path = Path(torch_home)
    hf_home = torch_path / "huggingface"
    hf_hub_cache = hf_home / "hub"

    tmp_dir.mkdir(parents=True, exist_ok=True)
    torch_path.mkdir(parents=True, exist_ok=True)
    hf_hub_cache.mkdir(parents=True, exist_ok=True)

    os.environ["TMPDIR"] = str(tmp_dir)
    os.environ["TMP"] = str(tmp_dir)
    os.environ["TEMP"] = str(tmp_dir)
    tempfile.tempdir = str(tmp_dir)

    os.environ["TORCH_HOME"] = str(torch_path)
    os.environ["HF_HOME"] = str(hf_home)
    os.environ["HF_HUB_CACHE"] = str(hf_hub_cache)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(hf_hub_cache)

    torch.hub.set_dir(str(torch_path))

    hf_const = sys.modules.get("huggingface_hub.constants")
    if hf_const is None:
        try:
            import huggingface_hub.constants as hf_const  # type: ignore[no-redef]
        except Exception:
            hf_const = None
    if hf_const is not None:
        hf_const.HF_HOME = str(hf_home)
        hf_const.HF_HUB_CACHE = str(hf_hub_cache)
        if hasattr(hf_const, "HUGGINGFACE_HUB_CACHE"):
            hf_const.HUGGINGFACE_HUB_CACHE = str(hf_hub_cache)


def _legacy_v42_tags_from_hierarchical(
    style_major: str | None,
    style_subtype: str | None,
    style_tech: bool,
) -> tuple[str, ...]:
    """Best-effort mapping when a legacy v4.0/v4.1/v4.2 checkpoint is hot-switched in Studio."""
    tags: list[str] = []
    if style_subtype == "chordjacks":
        tags.append("chordjack")
    elif style_subtype == "minijacks":
        tags.append("minijack")
    elif style_subtype == "longjacks":
        tags.append("chordjack")
    elif style_subtype == "jumpstream":
        tags.append("jumpstream")
    elif style_subtype == "handstream":
        tags.append("handstream")
    elif style_subtype == "jumptrill":
        tags.append("broken")
    elif style_major == "stream":
        tags.append("stream")
    elif style_major == "chordstream":
        tags.append("jumpstream")
    elif style_major == "jacks":
        tags.append("chordjack")
    if style_tech and "tech" not in tags:
        tags.append("tech")
    return tuple(tags)


def _format_v43_osu_tags(req: CreateGenerationJobInput, *, supports_v43: bool = True) -> str:
    parts = ["liquid-mania", "v4.3" if supports_v43 else "v4"]
    if req.style_major is not None:
        parts.append(req.style_major)
    if req.style_subtype is not None:
        parts.append(req.style_subtype)
    if req.style_tech:
        parts.append("tech")
    return " ".join(parts)


def _serialize_section_overrides(
    overrides: list[SectionStyleOverride],
) -> tuple[dict[str, Any], ...]:
    out: list[dict[str, Any]] = []
    for ov in overrides:
        if ov.mode == "auto":
            continue
        out.append(
            {
                "section_index": int(ov.section_index),
                "start_sec": float(ov.start_sec),
                "end_sec": float(ov.end_sec),
                "mode": ov.mode,
                "major": ov.major,
                "subtype": ov.subtype,
                "tech": bool(ov.tech),
            }
        )
    return tuple(out)


def _collect_protected_rest_spans_ms(
    req: CreateGenerationJobInput,
    structure: StructureFeatures | None,
) -> tuple[tuple[float, float], ...]:
    """Return sorted (start_ms, end_ms) spans protected from gap healing (explicit REST + SongFormer silence)."""
    spans: list[tuple[float, float]] = []
    for ov in req.section_overrides:
        if ov.mode == "rest" and ov.end_sec > ov.start_sec:
            spans.append((float(ov.start_sec) * 1000.0, float(ov.end_sec) * 1000.0))
    if structure is not None:
        for seg in structure.segments:
            if seg.label == "silence" and seg.end_sec > seg.start_sec:
                spans.append((float(seg.start_sec) * 1000.0, float(seg.end_sec) * 1000.0))
    spans.sort(key=lambda ab: ab[0])
    return tuple(spans)


def _compute_waveform_peaks(wav_1d: np.ndarray, n_bins: int = 640) -> list[float]:
    n_samples = int(wav_1d.shape[0])
    if n_samples == 0:
        return [0.0] * n_bins
    edges = np.linspace(0, n_samples, n_bins + 1, dtype=np.int64)
    raw_peaks = np.zeros(n_bins, dtype=np.float32)
    abs_wav = np.abs(wav_1d)
    for i in range(n_bins):
        lo = int(edges[i])
        hi = int(edges[i + 1])
        if hi > lo:
            raw_peaks[i] = float(np.max(abs_wav[lo:hi]))
        elif lo < n_samples:
            raw_peaks[i] = float(abs_wav[lo])
    gmax = float(np.max(raw_peaks))
    if gmax > 1e-6:
        raw_peaks = raw_peaks / gmax
    return [round(float(np.clip(v, 0.0, 1.0)), 4) for v in raw_peaks]


def _build_section_preview_items(
    structure: StructureFeatures | None,
    waveform_48k: np.ndarray | None = None,
    overrides: list[SectionStyleOverride] | None = None,
) -> list[SectionPreviewItem]:
    if structure is None or not structure.segments:
        return []
    ov_by_idx = {int(ov.section_index): ov for ov in (overrides or ())}
    wav_1d = None
    if waveform_48k is not None:
        wav_1d = waveform_48k[0] if waveform_48k.ndim == 2 else waveform_48k
    n_s = int(wav_1d.shape[0]) if wav_1d is not None else 0
    items: list[SectionPreviewItem] = []
    for idx, seg in enumerate(structure.segments):
        is_rest_sugg = seg.label == "silence"
        if not is_rest_sugg and wav_1d is not None and n_s > 0 and seg.label in ("intro", "outro", "bridge"):
            i0 = max(0, min(n_s, int(round(seg.start_sec * CANONICAL_SR))))
            i1 = max(i0, min(n_s, int(round(seg.end_sec * CANONICAL_SR))))
            if i1 - i0 >= CANONICAL_SR // 4:
                rms = float(np.sqrt(np.mean(np.square(wav_1d[i0:i1], dtype=np.float32)) + 1e-12))
                db = 20.0 * math.log10(max(rms, 1e-6))
                if db < -22.0:
                    is_rest_sugg = True
        ov = ov_by_idx.get(idx)
        items.append(
            SectionPreviewItem(
                index=idx,
                start_sec=round(float(seg.start_sec), 3),
                end_sec=round(float(seg.end_sec), 3),
                label=str(seg.label),
                is_rest_suggested=is_rest_sugg,
                override_mode=ov.mode if ov is not None else "auto",
                override_major=ov.major if ov is not None else None,
                override_subtype=ov.subtype if ov is not None else None,
                override_tech=bool(ov.tech) if ov is not None else False,
            )
        )
    return items


def build_generation_request(
    req: CreateGenerationJobInput,
    waveform: np.ndarray,
    beat_grid: BeatGrid,
    *,
    audio_ssm: AudioSSMResult | None = None,
    structure: StructureFeatures | None = None,
    model_supports_v43: bool = True,
) -> V4GenerationRequest:
    """Pure converter mapping Studio API v4.3 request to Wave-3/v4.3 V4GenerationRequest."""
    if isinstance(req.difficulty, DanTarget):
        diff_token = PrefixVocab.format_dan_token(req.difficulty.tier)
    else:
        diff_token = PrefixVocab.format_sunny_token(req.difficulty.value)
    if model_supports_v43:
        return V4GenerationRequest(
            waveform=waveform,
            beat_grid=beat_grid,
            diff_token=diff_token,
            rc_ln_mode=req.rc_ln_mode,
            style_tags=(),
            negative_style_tags=(),
            style_major=req.style_major,
            style_subtype=req.style_subtype,
            style_tech=bool(req.style_tech),
            structure=structure,
            section_overrides=_serialize_section_overrides(req.section_overrides),
            cfg_scale=float(req.cfg_scale),
            temperature=float(req.temperature),
            top_p=0.92,
            seed=req.seed,
            audio_ssm=audio_ssm,
            max_fast_jack_streak=None,
            fast_jack_dt_ms=95.0,
        )
    legacy_tags = _legacy_v42_tags_from_hierarchical(
        req.style_major, req.style_subtype, bool(req.style_tech)
    )
    return V4GenerationRequest(
        waveform=waveform,
        beat_grid=beat_grid,
        diff_token=diff_token,
        rc_ln_mode=req.rc_ln_mode,
        style_tags=legacy_tags,
        negative_style_tags=(),
        cfg_scale=float(req.cfg_scale),
        temperature=float(req.temperature),
        top_p=0.92,
        seed=req.seed,
        audio_ssm=audio_ssm,
        max_fast_jack_streak=3,
        fast_jack_dt_ms=95.0,
    )


# ---------------------------------------------------------------------------
# Internal Sanitization, Atomic I/O, Audio Probing & Preview Helpers
# ---------------------------------------------------------------------------


def _parse_uuid4(raw: str) -> str | None:
    if not isinstance(raw, str) or len(raw) != 36:
        return None
    try:
        parsed = uuid.UUID(raw)
    except ValueError:
        return None
    if parsed.version != 4:
        return None
    if str(parsed) != raw.lower():
        return None
    return str(parsed)


def _sanitize_uploaded_filename(raw_name: str | None) -> str:
    s = _CTRL_CHARS_RE.sub("", str(raw_name or "")).strip()
    if not s:
        return "audio"
    normalized = s.replace("\\", "/")
    base = PurePosixPath(normalized).name.strip()
    return base or "audio"


def _sanitize_export_stem(raw: str, max_len: int = 160) -> str:
    s = _CTRL_CHARS_RE.sub("", raw)
    s = _WIN_ILLEGAL_RE.sub("_", s)
    s = re.sub(r"\s+", " ", s).strip().rstrip(". ")
    if len(s) > max_len:
        s = s[:max_len].rstrip(". ")
    if not s:
        return "chart"
    head = s.split(".", 1)[0].strip().upper()
    if head in _WINDOWS_RESERVED_NAMES:
        s = f"_{s}"
    return s


def _ascii_download_filename(filename: str, *, fallback: str = "chart.osz") -> str:
    stem, ext = os.path.splitext(filename)
    ext_clean = ext if ext and ext.isascii() else ".osz"
    meta_part = stem.split(" [", 1)[0] if " [" in stem else stem
    meta_ascii = re.sub(r"\s+", " ", _ASCII_SAFE_RE.sub("", meta_part)).strip(" -_.")
    if not any(ch.isalnum() for ch in meta_ascii):
        return fallback
    ascii_stem = re.sub(r"\s+", " ", _ASCII_SAFE_RE.sub("", stem)).strip(" -_.")
    ascii_stem = re.sub(r"\s*-\s*(?=\[|$)", " ", ascii_stem)
    ascii_stem = re.sub(r"\s+", " ", ascii_stem).strip().rstrip(". ")
    if not any(ch.isalnum() for ch in ascii_stem):
        return fallback
    head = ascii_stem.split(".", 1)[0].strip().upper()
    if head in _WINDOWS_RESERVED_NAMES:
        ascii_stem = f"_{ascii_stem}"
    return f"{ascii_stem}{ext_clean}"


def _build_content_disposition(download_name: str) -> str:
    ascii_name = _ascii_download_filename(download_name, fallback="chart.osz")
    utf8_quoted = quote(download_name, safe="")
    return f"attachment; filename=\"{ascii_name}\"; filename*=UTF-8''{utf8_quoted}"


def _derive_artist_title(
    sanitized_filename: str,
    req_artist: str | None,
    req_title: str | None,
) -> tuple[str, str]:
    stem = Path(sanitized_filename).stem.strip()
    if " - " in stem:
        raw_a, raw_t = stem.split(" - ", 1)
        default_artist = raw_a.strip() or "Unknown"
        default_title = raw_t.strip() or stem or "Untitled"
    else:
        default_artist = "Unknown"
        default_title = stem or "Untitled"
    artist = req_artist if req_artist is not None else default_artist
    title = req_title if req_title is not None else default_title
    return artist, title


def _atomic_write_bytes(dst: Path, data: bytes) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
        os.replace(tmp, dst)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise
    return dst


def _atomic_copy_file(src: Path, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        shutil.copyfile(src, tmp)
        os.replace(tmp, dst)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise
    return dst


def _dir_size_bytes(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for root, _, files in os.walk(path):
        for fname in files:
            try:
                total += os.path.getsize(os.path.join(root, fname))
            except OSError:
                continue
    return total


def _probe_ogg_codec(path: Path, *, timeout_sec: float = 15.0) -> str:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=codec_name",
        "-of",
        "default=nw=1:nk=1",
        str(path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=timeout_sec, check=False)
    except subprocess.TimeoutExpired as exc:
        raise APIError(400, "AUDIO_INVALID", "OGG codec probe timed out.") from exc
    except OSError as exc:
        raise APIError(400, "AUDIO_INVALID", f"ffprobe failed to inspect OGG stream: {exc}") from exc
    if proc.returncode != 0:
        raise APIError(400, "AUDIO_INVALID", "Uploaded .ogg file has no valid audio stream.")
    codec = proc.stdout.decode("utf-8", errors="replace").strip().splitlines()
    if not codec or not codec[0].strip():
        raise APIError(400, "AUDIO_INVALID", "Unable to determine codec for uploaded .ogg file.")
    return codec[0].strip().lower()


def _probe_mp3_priming_ms(path: Path, *, timeout_sec: float = 10.0) -> float | None:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=start_time:format=start_time",
        "-of",
        "json",
        str(path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=timeout_sec, check=False)
    except (subprocess.TimeoutExpired, OSError):
        return None
    if proc.returncode != 0:
        return None
    try:
        payload = json.loads(proc.stdout.decode("utf-8", errors="replace"))
    except json.JSONDecodeError:
        return None
    raw_st: Any = None
    streams = payload.get("streams")
    if isinstance(streams, list) and streams and isinstance(streams[0], dict):
        raw_st = streams[0].get("start_time")
    if raw_st is None and isinstance(payload.get("format"), dict):
        raw_st = payload["format"].get("start_time")
    if raw_st is None:
        return None
    try:
        val_sec = float(raw_st)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val_sec) or val_sec < 0.0:
        return None
    return round(val_sec * 1000.0, 3)


def _transcode_to_vorbis_cached(src_path: Path, upload_dir: Path, job_id: str) -> Path:
    """Transcode .flac or non-Vorbis .ogg to sibling uploads/<token>/audio_vorbis.ogg atomically."""
    dst = upload_dir / "audio_vorbis.ogg"
    if dst.is_file():
        return dst
    tmp = upload_dir / f"audio_vorbis.{job_id}.tmp"
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-vn",
        "-v",
        "error",
        "-y",
        "-i",
        str(src_path),
        "-c:a",
        "libvorbis",
        "-q:a",
        "6",
        "-f",
        "ogg",
        str(tmp),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=30.0, check=False)
        if proc.returncode != 0 or not tmp.is_file() or tmp.stat().st_size == 0:
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"Ogg Vorbis transcode failed (rc={proc.returncode}): {err}")
        os.replace(tmp, dst)
        return dst
    finally:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)


def _parse_osu_timing_metadata(raw_bytes: bytes) -> tuple[str, str, list[LosslessTimingPoint]]:
    """Parse .osu redlines via osu_lossless (falling back to generic redline parse for non-4K maps)."""
    try:
        chart = parse_osu_lossless(raw_bytes)
        red_lines = [
            tp
            for tp in chart.timing_points
            if tp.uninherited and math.isfinite(tp.beat_length_ms) and tp.beat_length_ms > 0.0
        ]
        red_lines.sort(key=lambda tp: (tp.time_ms, tp.tp_order))
        return chart.title, chart.artist, red_lines
    except OsuParseError as exc:
        if exc.reason not in ("not_mania", "not_4k", "missing_circle_size"):
            raise

    # Clean fallback for osu!standard / 7K / timing-only .osu files reusing osu_lossless primitives
    text = _decode_osu_bytes(raw_bytes)
    metadata: dict[str, str] = {}
    red_lines: list[LosslessTimingPoint] = []
    section = ""
    tp_order = 0
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("//"):
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip()
            continue
        if section == "Metadata" and ":" in line:
            k, v = line.split(":", 1)
            metadata[k.strip()] = v.strip()
        elif section == "TimingPoints":
            parts = line.split(",")
            if len(parts) < 2:
                raise OsuParseError("malformed_timing_point", f"TimingPoint has <2 cols: {line!r}")
            t_ms = _parse_finite_float(parts[0], "malformed_timing_point")
            bl_ms = _parse_finite_float(parts[1], "malformed_timing_point")
            raw_meter = (
                _parse_finite_int(parts[2], "malformed_timing_point", default_if_empty=4)
                if len(parts) >= 3
                else 4
            )
            if len(parts) >= 7 and parts[6].strip() != "":
                uninherited = _parse_finite_int(parts[6], "malformed_timing_point") != 0
            else:
                uninherited = bl_ms > 0.0
            if uninherited and bl_ms > 0.0:
                red_lines.append(
                    LosslessTimingPoint(
                        tp_order=tp_order,
                        time_ms=t_ms,
                        beat_length_ms=bl_ms,
                        meter=4 if raw_meter <= 0 else max(1, min(255, raw_meter)),
                        sample_set=1,
                        sample_index=0,
                        volume=100,
                        uninherited=True,
                        effects=0,
                    )
                )
            tp_order += 1

    red_lines.sort(key=lambda tp: (tp.time_ms, tp.tp_order))
    return metadata.get("Title", ""), metadata.get("Artist", ""), red_lines


def _validate_calibration_config(cal: CalibrationConfig) -> None:
    if not math.isfinite(cal.active_hole_p99_beats):
        raise ValueError("CalibrationConfig.active_hole_p99_beats must be finite")
    if cal.mechanical_loop_p99_bars < 0:
        raise ValueError("CalibrationConfig.mechanical_loop_p99_bars must be >= 0")
    for key in HIGHER_IS_BETTER_EVAL_KEYS:
        qmap = cal.layer_a_quantiles.get(key)
        if not isinstance(qmap, dict) or "p10" not in qmap:
            raise ValueError(
                f"CalibrationConfig.layer_a_quantiles missing required key/p10 for {key!r}"
            )
        if not math.isfinite(float(qmap["p10"])):
            raise ValueError(f"CalibrationConfig.layer_a_quantiles[{key!r}]['p10'] must be finite")


def _compute_eval_badges(
    summary: EvalSummary,
    cal: CalibrationConfig | None,
    *,
    boundary_uncovered_beats: float | None = None,
) -> dict[str, Literal["ok", "warn"]] | None:
    if cal is None:
        return None
    badges: dict[str, Literal["ok", "warn"]] = {}
    for key in HIGHER_IS_BETTER_EVAL_KEYS:
        val = float(getattr(summary, key))
        p10 = float(cal.layer_a_quantiles[key]["p10"])
        badges[key] = "ok" if val >= p10 else "warn"
    interior_ok = summary.max_active_gap_beats <= cal.active_hole_p99_beats
    boundary_ok = (
        boundary_uncovered_beats is None
        or float(boundary_uncovered_beats) <= float(cal.boundary_uncovered_p99_beats)
    )
    badges["max_active_gap_beats"] = "ok" if (interior_ok and boundary_ok) else "warn"
    badges["mechanical_loop_bars"] = (
        "ok" if summary.mechanical_loop_bars <= cal.mechanical_loop_p99_bars else "warn"
    )
    return badges


_DEFAULT_DAN_SUNNY_SR: dict[str, float] = {
    "1st": 1.8, "2nd": 2.3, "3rd": 2.8, "4th": 3.3, "5th": 3.8,
    "6th": 4.3, "7th": 4.8, "8th": 5.3, "9th": 5.8, "10th": 6.3,
    "alpha": 6.5, "beta": 6.8, "gamma": 7.2, "delta": 7.8,
    "epsilon": 8.4, "zeta": 9.0, "eta": 9.8, "tachyon": 10.5,
}


def _find_uncovered_active_gaps(
    starts: np.ndarray,
    ends: np.ndarray,
    salience: AudioSalience,
    dur_ms: float,
    *,
    min_gap_ms: float = 6000.0,
    protected_spans_ms: tuple[tuple[float, float], ...] = (),
) -> list[tuple[float, float]]:
    """Return sorted (largest-first) uncovered active-music spans >= min_gap_ms across leading/interior/tail.

    Respects ``protected_spans_ms`` (explicit ``<SEC_REST>`` overrides & SongFormer ``silence`` spans)
    so gap healing NEVER overwrites user-designated rest sections.
    """
    active_mask = np.asarray(salience.active_mask, dtype=bool)
    frame_rms_db = np.asarray(salience.frame_rms_db, dtype=np.float32)
    times_ms = np.asarray(salience.times_ms, dtype=np.float64)
    effective_active = active_mask | (frame_rms_db > -32.0)
    if protected_spans_ms and effective_active.size > 0 and times_ms.size == effective_active.size:
        effective_active = effective_active.copy()
        for p0, p1 in protected_spans_ms:
            if p1 > p0:
                effective_active[(times_ms >= p0) & (times_ms <= p1)] = False
    if effective_active.size == 0 or not bool(np.any(effective_active)):
        return []

    # Merge note coverage spans AND protected REST/silence spans BEFORE finding candidate gaps
    # so an active gap straddling a protected span splits cleanly into two non-overlapping sides!
    cov_spans: list[tuple[float, float]] = []
    if starts.size > 0:
        order = np.argsort(starts, kind="mergesort")
        s_ord = starts[order]
        e_ord = np.maximum(ends[order], s_ord)
        for sv, ev in zip(s_ord.tolist(), e_ord.tolist()):
            cov_spans.append((max(0.0, float(sv)), min(float(dur_ms), float(ev))))
    for p0, p1 in protected_spans_ms:
        if p1 > p0:
            cov_spans.append((max(0.0, float(p0)), min(float(dur_ms), float(p1))))

    if not cov_spans:
        cand_gaps = [(0.0, float(dur_ms))]
    else:
        cov_spans.sort(key=lambda ab: ab[0])
        merged_cov: list[tuple[float, float]] = []
        for s_c, e_c in cov_spans:
            if not merged_cov or s_c > merged_cov[-1][1]:
                merged_cov.append((s_c, e_c))
            else:
                merged_cov[-1] = (merged_cov[-1][0], max(merged_cov[-1][1], e_c))
        cand_gaps: list[tuple[float, float]] = []
        if merged_cov[0][0] >= min_gap_ms:
            cand_gaps.append((0.0, merged_cov[0][0]))
        for i in range(1, len(merged_cov)):
            if merged_cov[i][0] - merged_cov[i - 1][1] >= min_gap_ms:
                cand_gaps.append((merged_cov[i - 1][1], merged_cov[i][0]))
        if float(dur_ms) - merged_cov[-1][1] >= min_gap_ms:
            cand_gaps.append((merged_cov[-1][1], float(dur_ms)))

    # 500 ms morphological dilation bridges inter-beat valleys in sparse percussion/click tracks
    # while preserving genuine >= 0.6 s silent breaks.
    dt_ms = float(np.median(np.diff(times_ms))) if times_ms.size > 1 else 10.0
    bridge_radius = max(1, int(round(250.0 / max(dt_ms, 1.0))))
    n_tot = int(effective_active.size)
    dilated = effective_active.copy()
    if n_tot > 1:
        k_len = 2 * bridge_radius + 1
        dilated = np.convolve(effective_active.astype(np.int32), np.ones(k_len, dtype=np.int32), mode="same") > 0

    uncovered: list[tuple[float, float]] = []
    for g0, g1 in cand_gaps:
        lo_m = g0 if g0 <= 1.0 else (g0 + 400.0)
        hi_m = g1 if g1 >= dur_ms - 1.0 else (g1 - 400.0)
        if hi_m - lo_m < min_gap_ms:
            continue
        in_gap = (times_ms >= lo_m) & (times_ms <= hi_m)
        gap_idx = np.flatnonzero(in_gap)
        if gap_idx.size == 0:
            continue
        sub_dil = dilated[gap_idx]
        sub_eff = effective_active[gap_idx]
        if not bool(np.any(sub_eff)):
            continue
        # Extract contiguous dilated active runs instead of taking a convex hull across quiet/protected valleys
        n_sub = int(sub_dil.size)
        padded = np.empty(n_sub + 2, dtype=bool)
        padded[0] = False
        padded[1:-1] = sub_dil
        padded[-1] = False
        diff = np.diff(padded.astype(np.int8))
        for r0, r1 in zip(np.flatnonzero(diff == 1).tolist(), np.flatnonzero(diff == -1).tolist()):
            raw_in_run = np.flatnonzero(sub_eff[r0:r1])
            if raw_in_run.size == 0:
                continue
            a_start = float(times_ms[gap_idx[r0 + int(raw_in_run[0])]])
            a_end = float(times_ms[gap_idx[r0 + int(raw_in_run[-1])]])
            if (a_end - a_start) >= min_gap_ms:
                uncovered.append((a_start, a_end))

    uncovered.sort(key=lambda ab: ab[1] - ab[0], reverse=True)
    return uncovered


def _build_preview_data(
    mix_waveform: np.ndarray,
    timing: TimingResult,
    notes: tuple[LosslessNote, ...],
    *,
    sections: list[SectionPreviewItem] | None = None,
) -> PreviewDataResponse:
    """Build compact preview_data.json payload from 1D mix_waveform, notes, and SongFormer sections."""
    wav_1d = mix_waveform[0] if mix_waveform.ndim == 2 else mix_waveform
    n_samples = int(wav_1d.shape[0])
    duration_sec = round(float(n_samples) / float(CANONICAL_SR), 4)
    peaks = _compute_waveform_peaks(wav_1d, n_bins=640)

    n_heat_bins = 160
    dur_ms = max(duration_sec * 1000.0, 1.0)
    bin_sec = max((dur_ms / float(n_heat_bins)) / 1000.0, 1e-6)
    if notes:
        starts_arr = np.fromiter((n.start_time_ms for n in notes), dtype=np.float64, count=len(notes))
        hist, _ = np.histogram(starts_arr, bins=n_heat_bins, range=(0.0, dur_ms))
        heatmap = [round(float(c) / bin_sec, 2) for c in hist]
    else:
        heatmap = [0.0] * n_heat_bins

    red_lines = [
        PreviewRedLine(time_ms=float(rl.time_ms), beat_length_ms=float(rl.beat_length_ms), meter=int(rl.meter))
        for rl in timing.red_lines
    ]
    note_tuples = [
        [int(round(n.start_time_ms)), int(round(n.end_time_ms)), int(n.lane), int(n.hitsound)]
        for n in notes
    ]

    return PreviewDataResponse(
        duration_sec=duration_sec,
        primary_bpm=float(timing.primary_bpm),
        primary_offset_ms=float(timing.primary_offset_ms),
        waveform_peaks=peaks,
        density_heatmap=heatmap,
        red_lines=red_lines,
        notes=note_tuples,
        sections=list(sections or ()),
    )


# ---------------------------------------------------------------------------
# Internal State Dataclasses & Idempotent _ArtifactLease
# ---------------------------------------------------------------------------


@dataclass
class _CachedAudioEntry:
    waveform_48k: np.ndarray  # (S,) float32 mono
    spectral: SharedSpectralFeatures | None = None
    salience: AudioSalience | None = None
    ssm_by_grid_hash: OrderedDict[str, AudioSSMResult] = field(default_factory=OrderedDict)
    stems_4ch_fp16: np.ndarray | None = None  # (4, S) float16 when D1
    structure: StructureFeatures | None = None


@dataclass
class _AudioSession:
    audio_token: str
    filename: str
    audio_format: str  # "mp3" | "ogg" | "wav" | "flac"
    codec_name: str | None  # populated for .ogg via ffprobe
    mp3_priming_ms: float | None
    duration_sec: float
    upload_dir: Path
    audio_path: Path
    bpm_min: float
    bpm_max: float
    timing: TimingResult
    created_mono: float
    last_accessed_mono: float
    in_flight_analyze: int = 0
    structure: StructureFeatures | None = None
    sections: tuple[SectionPreviewItem, ...] = ()


@dataclass
class _JobState:
    job_id: str
    seq: int
    audio_token: str
    filename: str
    difficulty: DanTarget | SunnySrTarget
    rc_ln_mode: Literal["deco_ln_only", "pure_rice"]
    job_dir: Path
    status: JobStatus = "QUEUED"
    stage: JobStage = "queued"
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    started_at: datetime | None = None
    completed_at: datetime | None = None
    elapsed_sec: float | None = None
    measured_metrics: PostGenerationMetrics | None = None
    osz_path: Path | None = None
    osz_download_name: str | None = None
    keysound_only_path: Path | None = None
    stereo_ab_path: Path | None = None
    preview_data_path: Path | None = None
    error: ErrorBody | None = None
    last_accessed_mono: float = field(default_factory=time.monotonic)
    pin_count: int = 0

    def to_record(self) -> JobRecord:
        is_done = self.status == "COMPLETED"
        return JobRecord(
            job_id=self.job_id,
            audio_token=self.audio_token,
            filename=self.filename,
            difficulty=self.difficulty.model_copy(deep=True),
            rc_ln_mode=self.rc_ln_mode,
            status=self.status,
            stage=self.stage,
            created_at=self.created_at,
            completed_at=self.completed_at,
            elapsed_sec=self.elapsed_sec,
            measured_metrics=(
                self.measured_metrics.model_copy(deep=True)
                if (is_done and self.measured_metrics is not None)
                else None
            ),
            osz_url=f"/api/v4/jobs/{self.job_id}/osz" if is_done else None,
            keysound_preview_url=(
                f"/api/v4/jobs/{self.job_id}/keysound-preview?mix=keysound_only"
                if is_done
                else None
            ),
            preview_data_url=f"/api/v4/jobs/{self.job_id}/preview-data" if is_done else None,
            error=self.error.model_copy(deep=True) if self.error is not None else None,
        )


class _ArtifactLease:
    """Idempotent reference-counted pin preventing eviction while streaming files."""

    def __init__(
        self,
        *,
        path: Path,
        media_type: str,
        headers: dict[str, str],
        on_release: Callable[[], None],
    ) -> None:
        self.path = path
        self.media_type = media_type
        self.headers = dict(headers)
        self._on_release = on_release
        self._release_lock = threading.Lock()
        self._released = False

    def release(self) -> None:
        with self._release_lock:
            if self._released:
                return
            self._released = True
        self._on_release()

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.release()


# ---------------------------------------------------------------------------
# V4InferenceEngine
# ---------------------------------------------------------------------------


class V4InferenceEngine:
    """Single-GPU Liquid-Mania v4 Studio inference coordinator with D1 VRAM offload & two-tier eviction."""

    def __init__(
        self,
        *,
        checkpoint_path: Path | None,
        work_dir: Path,
        torch_home: Path,
        device: str = "auto",
        calibration_path: Path | None = None,
        checkpoint_dir: Path | None = None,
        songformer_dir: Path | None = None,
        max_work_dir_bytes: int = 4 * 1024**3,
        ttl_sec: int = 86400,
        max_queued: int = 4,
        max_steps: int = 8000,
        max_rerolls: int = 2,
        model: Any = None,
        structure_extractor: Any = None,
    ) -> None:
        self.work_dir = Path(work_dir)
        self.torch_home = Path(torch_home)
        self.tmp_dir = self.work_dir / "tmp"
        self.uploads_dir = self.work_dir / "uploads"
        self.jobs_dir = self.work_dir / "jobs"
        self.max_work_dir_bytes = int(max_work_dir_bytes)
        self.ttl_sec = int(ttl_sec)
        self.max_queued = int(max_queued)
        self.max_steps = int(max_steps)
        self.max_rerolls = max(0, int(max_rerolls))

        # Device resolution (fail fast if explicit CUDA requested without CUDA availability)
        if str(device).strip().lower() == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            dev = torch.device(device)
            if dev.type == "cuda" and not torch.cuda.is_available():
                raise RuntimeError(
                    f"Requested CUDA device {device!r}, but CUDA is not available on this host."
                )
            self.device = dev

        # Validate & load optional calibration config
        self.calibration_path = Path(calibration_path) if calibration_path is not None else None
        self.calibration: CalibrationConfig | None = None
        if self.calibration_path is not None:
            cal = CalibrationConfig.from_json(self.calibration_path)
            _validate_calibration_config(cal)
            self.calibration = cal

        # Checkpoint inventory & hot-switch dir (defaults to checkpoint_path.parent when --checkpoint given)
        self.checkpoint_path: Path | None = Path(checkpoint_path) if checkpoint_path is not None else None
        self.checkpoint_name: str | None = (
            self.checkpoint_path.name if self.checkpoint_path is not None else None
        )
        if checkpoint_dir is not None:
            self.checkpoint_dir: Path | None = Path(checkpoint_dir)
        elif self.checkpoint_path is not None:
            self.checkpoint_dir = self.checkpoint_path.parent
        else:
            self.checkpoint_dir = None

        # Load checkpoint OR accept DI model (with D1 demucs gate applied symmetrically!)
        self.model: Any = None
        if model is not None:
            self._validate_and_place_model(model)
            self.model = model
        elif self.checkpoint_path is not None:
            loaded = LiquidManiaV4Net.from_checkpoint(
                self.checkpoint_path,
                device="cpu",
                use_ema=True,
            )
            self._validate_and_place_model(loaded)
            self.model = loaded

        # Prepare work directories & purge stale orphaned uploads/jobs from previous runs (never tmp/)
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        for root_dir in (self.uploads_dir, self.jobs_dir):
            for child in list(root_dir.iterdir()):
                with contextlib.suppress(OSError):
                    if child.is_dir():
                        shutil.rmtree(child)
                    else:
                        child.unlink(missing_ok=True)

        self._lock = threading.Lock()
        self._gpu_lock = threading.Lock()
        self.songformer_dir: Path | None = Path(songformer_dir) if songformer_dir is not None else None
        self._structure_extractor: Any = structure_extractor
        self._sessions: dict[str, _AudioSession] = {}
        self._jobs: dict[str, _JobState] = {}
        self._idempotency: dict[str, tuple[dict[str, Any], str]] = {}
        self._audio_cache: OrderedDict[str, _CachedAudioEntry] = OrderedDict()
        self._deferred_deletes: set[Path] = set()
        self._job_seq: int = 0
        self._shutting_down: bool = False
        self._switching_model: bool = False
        self._timing_engine = ArrowVortexTimingEngine()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="v4-studio-gpu")

    def _validate_and_place_model(self, model: Any) -> None:
        cfg = getattr(model, "config", None)
        demucs_variant = getattr(cfg, "demucs_variant", "D0")
        if demucs_variant == "D1" and not is_demucs_available():
            raise RuntimeError(
                "Loaded D1 model/checkpoint requires the optional 'demucs' package, which is not installed."
            )
        if hasattr(model, "to"):
            model.to(self.device)
        if hasattr(model, "eval"):
            model.eval()

    _NON_GENERATOR_CKPT_PREFIXES: tuple[str, ...] = (
        "craft_critic",
        "critic_",
        "trainer_state",
        "optimizer_",
    )

    @classmethod
    def _is_generator_checkpoint_name(cls, name: str) -> bool:
        low = name.lower()
        if not low.endswith(".pt"):
            return False
        return not any(low.startswith(prefix) for prefix in cls._NON_GENERATOR_CKPT_PREFIXES)

    def _list_available_checkpoints(self) -> list[str]:
        if self.checkpoint_dir is None or not self.checkpoint_dir.is_dir():
            return []
        root_res = self.checkpoint_dir.resolve()
        names: list[str] = []
        try:
            for entry in self.checkpoint_dir.iterdir():
                if not entry.is_file() or not self._is_generator_checkpoint_name(entry.name):
                    continue
                try:
                    resolved = entry.resolve()
                except OSError:
                    continue
                if resolved.parent != root_res:
                    continue
                names.append(entry.name)
        except OSError:
            return []
        return sorted(names)

    # -----------------------------------------------------------------------
    # Public API Methods
    # -----------------------------------------------------------------------

    def _is_songformer_available(self) -> bool:
        if self._structure_extractor is not None:
            return True
        if self.songformer_dir is None:
            return False
        try:
            from liquid_mania.v4.structure_songformer import is_songformer_available

            return bool(is_songformer_available(self.songformer_dir))
        except Exception:
            return False

    def _model_supports_v43(self, mdl: Any) -> bool:
        cfg = getattr(mdl, "config", None)
        return getattr(cfg, "frontend_version", "v4.0") == "v4.3"

    def _extract_structure_offloaded(self, waveform_48k: np.ndarray) -> StructureFeatures | None:
        """Run optional SongFormer once per uploaded audio with strict CPU VRAM offload (< 3.0 GiB)."""
        if not self._is_songformer_available():
            return None
        with self._gpu_lock:
            extractor = self._structure_extractor
            if extractor is None and self.songformer_dir is not None:
                try:
                    from liquid_mania.v4.structure_songformer import SongFormerExtractor

                    extractor = SongFormerExtractor(self.songformer_dir, device=str(self.device))
                    self._structure_extractor = extractor
                except Exception as exc:
                    logger.warning("SongFormer initialization failed; falling back to structure=None: %s", exc)
                    return None
            if extractor is None:
                return None

            with self._lock:
                mdl = self.model
            did_offload_model = False
            if self.device.type == "cuda" and mdl is not None and hasattr(mdl, "to"):
                with contextlib.suppress(Exception):
                    mdl.to("cpu")
                    did_offload_model = True
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            try:
                return extractor.extract_from_waveform_48k(waveform_48k)
            except Exception as exc:
                logger.warning("SongFormer extraction failed; falling back to structure=None: %s", exc)
                return None
            finally:
                if hasattr(extractor, "offload_to_cpu"):
                    with contextlib.suppress(Exception):
                        extractor.offload_to_cpu()
                gc.collect()
                if self.device.type == "cuda" and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if did_offload_model and mdl is not None and hasattr(mdl, "to"):
                    try:
                        mdl.to(self.device)
                    except torch.cuda.OutOfMemoryError:
                        with contextlib.suppress(Exception):
                            mdl.to("cpu")
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()

    def get_info(self) -> SystemInfoResponse:
        with self._lock:
            mdl = self.model
            ckpt_name = self.checkpoint_name
        loaded = mdl is not None
        supports_v43 = self._model_supports_v43(mdl) if loaded else False
        demucs_variant: Literal["D0", "D1"] | None = None
        if loaded:
            cfg = getattr(mdl, "config", None)
            dv = getattr(cfg, "demucs_variant", "D0")
            demucs_variant = "D1" if dv == "D1" else "D0"
        available_ckpts = self._list_available_checkpoints()
        switching_enabled = bool(self.checkpoint_dir is not None and self.checkpoint_dir.is_dir())
        return SystemInfoResponse(
            model_loaded=loaded,
            model_variant=("v4.3-RC" if supports_v43 else "v4-RC") if loaded else None,
            demucs_variant=demucs_variant,
            demucs_available=is_demucs_available(),
            calibration_loaded=self.calibration is not None,
            device=str(self.device),
            rosu_pp_available=is_rosu_pp_available(),
            max_upload_mb=MAX_UPLOAD_MB,
            max_duration_sec=MAX_DURATION_SEC,
            dan_tiers=list(DAN_TIERS),
            style_majors=list(STYLE_MAJORS),
            style_subtypes_by_major={k: list(v) for k, v in STYLE_SUBTYPES_BY_MAJOR.items()},
            supports_v43=supports_v43,
            songformer_available=self._is_songformer_available(),
            checkpoint_name=ckpt_name,
            available_checkpoints=available_ckpts,
            checkpoint_switching_enabled=switching_enabled,
        )

    def switch_checkpoint(self, checkpoint_name: str) -> SystemInfoResponse:
        """Safely hot-switch the active local checkpoint within --checkpoint-dir."""
        if self.checkpoint_dir is None or not self.checkpoint_dir.is_dir():
            raise APIError(
                400,
                "BAD_REQUEST",
                "Checkpoint hot-switching is disabled (no --checkpoint-dir configured).",
            )

        # Strict flat basename check (reject traversal, subdirs, control chars, non-.pt -> 404)
        if (
            not checkpoint_name
            or "/" in checkpoint_name
            or "\\" in checkpoint_name
            or checkpoint_name in (".", "..")
            or Path(checkpoint_name).name != checkpoint_name
            or _CTRL_CHARS_RE.search(checkpoint_name) is not None
            or not checkpoint_name.lower().endswith(".pt")
        ):
            raise APIError(404, "NOT_FOUND", f"Checkpoint not found: {checkpoint_name}")

        available = self._list_available_checkpoints()
        if checkpoint_name not in available:
            raise APIError(404, "NOT_FOUND", f"Checkpoint not found: {checkpoint_name}")

        root_res = self.checkpoint_dir.resolve()
        target = (self.checkpoint_dir / checkpoint_name).resolve()
        if target.parent != root_res or not target.is_file():
            raise APIError(404, "NOT_FOUND", f"Checkpoint not found: {checkpoint_name}")

        with self._lock:
            if self._shutting_down or self._switching_model:
                raise APIError(503, "SERVICE_BUSY", "Engine is busy; retry checkpoint switch shortly.")
            has_active = any(j.status in ("QUEUED", "RUNNING") for j in self._jobs.values())
            if has_active:
                raise APIError(
                    503,
                    "SERVICE_BUSY",
                    "Cannot switch checkpoints while generation jobs are queued or running.",
                )
            self._switching_model = True
            old_model = self.model

        try:
            with self._gpu_lock:
                # Unload old model off CUDA BEFORE loading the new checkpoint (avoids 2x VRAM spike)
                if old_model is not None and hasattr(old_model, "to"):
                    old_model.to("cpu")
                with self._lock:
                    self.model = None
                gc.collect()
                if self.device.type == "cuda" and torch.cuda.is_available():
                    torch.cuda.empty_cache()

                new_model = LiquidManiaV4Net.from_checkpoint(target, device="cpu", use_ema=True)
                cfg = getattr(new_model, "config", None)
                if getattr(cfg, "demucs_variant", "D0") == "D1" and not is_demucs_available():
                    raise RuntimeError("D1 checkpoint requires the 'demucs' package.")

                # Release old model reference completely before moving new model to CUDA
                old_model = None
                gc.collect()
                if self.device.type == "cuda" and torch.cuda.is_available():
                    torch.cuda.empty_cache()

                self._validate_and_place_model(new_model)
                with self._lock:
                    self.model = new_model
                    self.checkpoint_path = target
                    self.checkpoint_name = target.name
        except APIError:
            raise
        except Exception as exc:
            logger.exception("Checkpoint switch failed for %s", checkpoint_name)
            # Restore prior model under _gpu_lock so concurrent SongFormer never races on VRAM!
            if old_model is not None:
                with self._gpu_lock, contextlib.suppress(Exception):
                    self._validate_and_place_model(old_model)
                    with self._lock:
                        self.model = old_model
            raise APIError(
                500,
                "INTERNAL_ERROR",
                "Failed to load requested checkpoint.",
            ) from exc
        finally:
            with self._lock:
                self._switching_model = False

        return self.get_info()

    def analyze_timing(
        self,
        upload_path: Path,
        filename: str,
        *,
        bpm_min: float = 70.0,
        bpm_max: float = 320.0,
    ) -> TimingResponse:
        """Validate audio upload, run ArrowVortex timing, and persist session under uploads/<token>/."""
        self._sweep_ttl()

        # Validate BPM bounds
        try:
            b_min = float(bpm_min)
            b_max = float(bpm_max)
        except (TypeError, ValueError) as exc:
            raise APIError(422, "VALIDATION_ERROR", "bpm_min and bpm_max must be finite numbers.") from exc
        if not (math.isfinite(b_min) and math.isfinite(b_max) and 40.0 <= b_min < b_max <= 400.0):
            raise APIError(
                422,
                "VALIDATION_ERROR",
                "Require finite 40.0 <= bpm_min < bpm_max <= 400.0.",
            )

        clean_name = _sanitize_uploaded_filename(filename)
        ext = Path(clean_name).suffix.lower()
        if ext not in ALLOWED_AUDIO_EXTENSIONS:
            raise APIError(
                400,
                "AUDIO_INVALID",
                "Unsupported audio extension. Allowed formats: .mp3, .ogg, .wav, .flac.",
            )

        src_path = Path(upload_path)
        if not src_path.is_file():
            raise APIError(400, "AUDIO_INVALID", "Uploaded audio file is missing or unreadable.")
        if src_path.stat().st_size > MAX_UPLOAD_BYTES:
            raise APIError(413, "PAYLOAD_TOO_LARGE", f"Audio file exceeds {MAX_UPLOAD_MB} MB limit.")

        # Codec probe strictly on .ogg; lightweight non-fatal priming probe on .mp3; zero ffprobe on .wav/.flac
        codec_name: str | None = None
        mp3_priming_ms: float | None = None
        if ext == ".ogg":
            codec_name = _probe_ogg_codec(src_path, timeout_sec=15.0)
        elif ext == ".mp3":
            mp3_priming_ms = _probe_mp3_priming_ms(src_path, timeout_sec=10.0)

        try:
            waveform = decode_file_mono_48k(
                src_path,
                timeout_sec=30.0,
                max_duration_sec=float(MAX_DURATION_SEC + 1),
            )
        except (RuntimeError, ValueError, OSError) as exc:
            raise APIError(400, "AUDIO_INVALID", f"Audio decode failed: {exc}") from exc

        duration_sec = float(waveform.shape[0]) / float(CANONICAL_SR)
        if not (MIN_DURATION_SEC <= duration_sec <= float(MAX_DURATION_SEC)):
            raise APIError(
                400,
                "AUDIO_INVALID",
                f"Audio duration {duration_sec:.2f}s must be within [{MIN_DURATION_SEC:.0f}s, {MAX_DURATION_SEC}s].",
            )

        timing = self._timing_engine.analyze(
            waveform,
            CANONICAL_SR,
            bpm_range=(b_min, b_max),
            max_duration_sec=float(MAX_DURATION_SEC),
        )
        structure = self._extract_structure_offloaded(waveform)
        section_items = _build_section_preview_items(structure, waveform)
        timing_peaks = _compute_waveform_peaks(waveform, n_bins=320)

        audio_token = str(uuid.uuid4())
        upload_dir = self.uploads_dir / audio_token
        audio_dest = upload_dir / f"audio{ext}"
        try:
            _atomic_copy_file(src_path, audio_dest)
        except OSError as exc:
            with contextlib.suppress(OSError):
                shutil.rmtree(upload_dir)
            raise APIError(500, "INTERNAL_ERROR", "Failed to store uploaded audio.") from exc

        now = time.monotonic()
        session = _AudioSession(
            audio_token=audio_token,
            filename=clean_name,
            audio_format=ext.lstrip("."),
            codec_name=codec_name,
            mp3_priming_ms=mp3_priming_ms,
            duration_sec=duration_sec,
            upload_dir=upload_dir,
            audio_path=audio_dest,
            bpm_min=b_min,
            bpm_max=b_max,
            timing=timing,
            created_mono=now,
            last_accessed_mono=now,
            structure=structure,
            sections=tuple(section_items),
        )

        with self._lock:
            self._sessions[audio_token] = session
            self._put_audio_cache_locked(
                audio_token, _CachedAudioEntry(waveform_48k=waveform, structure=structure)
            )
            to_delete = self._collect_evictions_locked(
                now=now,
                check_bytes=True,
                exempt_audio_token=audio_token,
            )
        self._execute_deletes(to_delete)

        return TimingResponse(
            audio_token=audio_token,
            filename=clean_name,
            duration_sec=round(duration_sec, 4),
            primary_bpm=float(timing.primary_bpm),
            primary_offset_ms=float(timing.primary_offset_ms),
            confidence=float(timing.confidence),
            is_variable_bpm=bool(timing.is_variable_bpm),
            backend=timing.backend,
            candidates=[
                TimingCandidateResponse(
                    bpm=float(c.bpm),
                    offset_ms=float(c.offset_ms),
                    score=float(c.score),
                )
                for c in timing.candidates
            ],
            audio_format=session.audio_format,
            mp3_priming_ms=mp3_priming_ms,
            sections=section_items,
            waveform_peaks=timing_peaks,
        )

    def import_osu_timing(
        self,
        raw_bytes: bytes,
        filename: str,
        *,
        audio_token: str | None = None,
    ) -> OsuTimingImportResponse:
        """Parse first uninherited redline from an uploaded .osu file & emit MP3 delay advisory."""
        clean_name = _sanitize_uploaded_filename(filename)
        if Path(clean_name).suffix.lower() != ".osu":
            raise APIError(400, "BAD_REQUEST", "Expected a .osu beatmap file.")
        if len(raw_bytes) > MAX_OSU_IMPORT_BYTES:
            raise APIError(413, "PAYLOAD_TOO_LARGE", "Uploaded .osu file exceeds 2 MB limit.")
        if not raw_bytes:
            raise APIError(400, "BAD_REQUEST", "Uploaded .osu file is empty.")

        try:
            raw_title, raw_artist, red_lines = _parse_osu_timing_metadata(raw_bytes)
        except OsuParseError as exc:
            raise APIError(400, "BAD_REQUEST", f"Failed to parse .osu file: {exc}") from exc

        if not red_lines:
            raise APIError(400, "BAD_REQUEST", "No valid uninherited BPM redlines found in .osu file.")

        first_rl = red_lines[0]
        primary_bpm = 60000.0 / float(first_rl.beat_length_ms)
        if not (math.isfinite(primary_bpm) and 20.0 <= primary_bpm <= 600.0):
            raise APIError(400, "BAD_REQUEST", "First .osu redline has out-of-range BPM.")
        primary_offset_ms = float(first_rl.time_ms)
        title = _CTRL_CHARS_RE.sub("", _NEWLINE_RE.sub(" ", raw_title)).strip()
        artist = _CTRL_CHARS_RE.sub("", _NEWLINE_RE.sub(" ", raw_artist)).strip()

        mp3_delay_warning: str | None = None
        phase_delta_ms: float | None = None
        suggested_aligned_offset_ms: float | None = None

        if audio_token is not None and str(audio_token).strip() != "":
            tok = _parse_uuid4(str(audio_token).strip())
            if tok is None:
                raise APIError(422, "VALIDATION_ERROR", "audio_token must be a valid UUID4.")
            self._sweep_ttl()
            with self._lock:
                session = self._sessions.get(tok)
                if session is None:
                    raise APIError(404, "NOT_FOUND", f"Audio session not found: {tok}")
                session.in_flight_analyze += 1
                session.last_accessed_mono = time.monotonic()
            try:
                if session.audio_format == "mp3":
                    bl_ms = 60000.0 / primary_bpm
                    av_bpm = float(session.timing.primary_bpm)
                    is_harmonic_match = any(
                        abs(av_bpm - primary_bpm * ratio) / max(primary_bpm * ratio, 1e-6) <= 0.02
                        for ratio in (0.5, 1.0, 2.0)
                    )
                    if is_harmonic_match:
                        av_offset = float(session.timing.primary_offset_ms)
                    else:
                        _, mix_wav = self._get_or_load_audio_entry(tok)
                        re_timed = self._timing_engine.analyze(
                            mix_wav,
                            CANONICAL_SR,
                            user_bpm=primary_bpm,
                            max_duration_sec=float(MAX_DURATION_SEC),
                        )
                        av_offset = float(re_timed.primary_offset_ms)

                    # Signed circular phase delta (av_offset - osu_offset) in (-bl/2, +bl/2]
                    raw_diff = ((av_offset - primary_offset_ms + 0.5 * bl_ms) % bl_ms) - 0.5 * bl_ms
                    phase_delta_ms = round(float(raw_diff), 3)
                    if abs(raw_diff) > 8.0:
                        suggested_aligned_offset_ms = round(primary_offset_ms + float(raw_diff), 3)
                        priming_hint = (
                            f" (ffprobe MP3 priming: {session.mp3_priming_ms:.1f} ms)"
                            if session.mp3_priming_ms is not None
                            else ""
                        )
                        mp3_delay_warning = (
                            f"MP3 encoder-delay phase drift detected ({phase_delta_ms:+.1f} ms vs "
                            f"ffmpeg-decoded PCM grid{priming_hint}). Imported .osu offset "
                            f"({primary_offset_ms:.1f} ms) was preserved without modification; "
                            f"apply {suggested_aligned_offset_ms:.1f} ms if beats sound shifted."
                        )
            finally:
                with self._lock:
                    if tok in self._sessions:
                        self._sessions[tok].in_flight_analyze = max(
                            0, self._sessions[tok].in_flight_analyze - 1
                        )

        return OsuTimingImportResponse(
            filename=clean_name,
            primary_bpm=round(primary_bpm, 6),
            primary_offset_ms=primary_offset_ms,
            red_line_count=len(red_lines),
            title=title,
            artist=artist,
            mp3_delay_warning=mp3_delay_warning,
            phase_delta_ms=phase_delta_ms,
            suggested_aligned_offset_ms=suggested_aligned_offset_ms,
        )

    def submit_job(
        self,
        req: CreateGenerationJobInput,
        *,
        idempotency_key: str | None,
    ) -> tuple[int, JobRecord]:
        """Enqueue a generation job following strict check order (422 -> 503 -> Idempotency -> 404 -> 503 -> 202)."""
        # (1) Idempotency-Key validation (when called directly outside FastAPI route)
        try:
            validated_key = validate_idempotency_key(idempotency_key)
        except ValueError as exc:
            raise APIError(422, "VALIDATION_ERROR", str(exc)) from exc

        canonical_payload = req.model_dump(mode="json")
        token_str = str(req.audio_token)
        now = time.monotonic()

        pending_del: list[Path] = []
        return_replay: tuple[int, JobRecord] | None = None
        created_rec: JobRecord | None = None
        err_to_raise: APIError | None = None

        with self._lock:
            pending_del = self._collect_evictions_locked(now=now, check_bytes=False)

            # (2) Shutdown / switch / model_loaded guards
            if self._shutting_down:
                err_to_raise = APIError(503, "SERVICE_BUSY", "Server is shutting down.")
            elif self._switching_model:
                err_to_raise = APIError(
                    503, "SERVICE_BUSY", "Checkpoint switch in progress; retry shortly."
                )
            elif self.model is None:
                err_to_raise = APIError(
                    503,
                    "MODEL_NOT_LOADED",
                    "No v4 checkpoint is currently loaded on the server.",
                )

            # (3) Atomic Idempotency-Key lookup
            if err_to_raise is None and validated_key is not None and validated_key in self._idempotency:
                stored_payload, existing_job_id = self._idempotency[validated_key]
                if stored_payload != canonical_payload:
                    err_to_raise = APIError(
                        422,
                        "IDEMPOTENCY_PAYLOAD_MISMATCH",
                        "Idempotency-Key was already used with a different request payload.",
                    )
                else:
                    existing_job = self._jobs.get(existing_job_id)
                    if existing_job is not None:
                        if existing_job.status in ("QUEUED", "RUNNING"):
                            err_to_raise = APIError(
                                409,
                                "IDEMPOTENCY_CONFLICT",
                                "A job with this Idempotency-Key is currently in progress.",
                                details={"job_id": existing_job_id},
                            )
                        else:
                            existing_job.last_accessed_mono = now
                            return_replay = (200, existing_job.to_record())

            if err_to_raise is None and return_replay is None:
                # (4) audio_token lookup
                session = self._sessions.get(token_str)
                if session is None:
                    err_to_raise = APIError(
                        404, "NOT_FOUND", f"Audio session not found or expired: {token_str}"
                    )
                else:
                    # (5) Queue capacity cap: active_count >= max_queued + 1 -> 503
                    active_count = sum(
                        1 for j in self._jobs.values() if j.status in ("QUEUED", "RUNNING")
                    )
                    if active_count >= self.max_queued + 1:
                        err_to_raise = APIError(
                            503, "SERVICE_BUSY", "Generation queue is full; please wait and retry."
                        )
                    else:
                        # (6) Enqueue atomically
                        job_id = str(uuid.uuid4())
                        self._job_seq += 1
                        session.last_accessed_mono = now
                        job_state = _JobState(
                            job_id=job_id,
                            seq=self._job_seq,
                            audio_token=token_str,
                            filename=session.filename,
                            difficulty=req.difficulty.model_copy(deep=True),
                            rc_ln_mode=req.rc_ln_mode,
                            job_dir=self.jobs_dir / job_id,
                            last_accessed_mono=now,
                        )
                        self._jobs[job_id] = job_state
                        if validated_key is not None:
                            self._idempotency[validated_key] = (canonical_payload, job_id)
                        try:
                            self._executor.submit(self._run_job, job_id, req.model_copy(deep=True))
                        except RuntimeError:
                            self._jobs.pop(job_id, None)
                            if validated_key is not None:
                                self._idempotency.pop(validated_key, None)
                            err_to_raise = APIError(
                                503, "SERVICE_BUSY", "Server executor is shutting down."
                            )
                        else:
                            created_rec = job_state.to_record()

        if pending_del:
            self._execute_deletes(pending_del)
        if err_to_raise is not None:
            raise err_to_raise
        if return_replay is not None:
            return return_replay
        assert created_rec is not None
        return 202, created_rec

    def list_jobs(self, page: int = 1, page_size: int = 20) -> JobListResponse:
        if page < 1 or not (1 <= page_size <= 100):
            raise APIError(422, "VALIDATION_ERROR", "Require page >= 1 and 1 <= page_size <= 100.")
        self._sweep_ttl()
        with self._lock:
            ordered = sorted(
                self._jobs.values(),
                key=lambda j: (j.created_at, j.seq),
                reverse=True,
            )
            total_items = len(ordered)
            total_pages = 0 if total_items == 0 else math.ceil(total_items / page_size)
            start = (page - 1) * page_size
            slice_items = [j.to_record() for j in ordered[start : start + page_size]]
        return JobListResponse(
            items=slice_items,
            pagination=PaginationMeta(
                page=page,
                page_size=page_size,
                total_items=total_items,
                total_pages=total_pages,
            ),
        )

    def get_job(self, job_id: str) -> JobRecord:
        jid = _parse_uuid4(job_id)
        if jid is None:
            raise APIError(404, "NOT_FOUND", f"Job not found: {job_id}")
        self._sweep_ttl()
        with self._lock:
            job = self._jobs.get(jid)
            if job is None:
                raise APIError(404, "NOT_FOUND", f"Job not found: {job_id}")
            job.last_accessed_mono = time.monotonic()
            if job.audio_token in self._sessions:
                self._sessions[job.audio_token].last_accessed_mono = job.last_accessed_mono
            return job.to_record()

    def _acquire_job_artifact_lease(
        self,
        job_id: str,
        *,
        kind: Literal["osz", "keysound_only", "stereo_ab", "preview_data"],
    ) -> _ArtifactLease:
        jid = _parse_uuid4(job_id)
        if jid is None:
            raise APIError(404, "NOT_FOUND", f"Job not found: {job_id}")
        self._sweep_ttl()
        with self._lock:
            job = self._jobs.get(jid)
            if job is None:
                raise APIError(404, "NOT_FOUND", f"Job not found: {job_id}")
            if job.status != "COMPLETED":
                raise APIError(
                    409,
                    "JOB_NOT_READY",
                    f"Job {jid} is not ready for download (status={job.status}).",
                )

            if kind == "osz":
                path = job.osz_path
                media_type = "application/octet-stream"
                headers = {
                    "Content-Disposition": _build_content_disposition(
                        job.osz_download_name or "chart.osz"
                    )
                }
            elif kind == "keysound_only":
                path = job.keysound_only_path
                media_type = "audio/wav"
                headers = {"Content-Disposition": "inline"}
            elif kind == "stereo_ab":
                path = job.stereo_ab_path
                media_type = "audio/wav"
                headers = {"Content-Disposition": "inline"}
            else:
                path = job.preview_data_path
                media_type = "application/json"
                headers = {"X-Content-Type-Options": "nosniff"}

            if path is None or not path.is_file():
                raise APIError(404, "NOT_FOUND", f"Artifact for job {jid} is no longer available.")

            now = time.monotonic()
            job.last_accessed_mono = now
            if job.audio_token in self._sessions:
                self._sessions[job.audio_token].last_accessed_mono = now
            job.pin_count += 1

        def _release() -> None:
            with self._lock:
                j_ref = self._jobs.get(jid)
                if j_ref is not None:
                    j_ref.pin_count = max(0, j_ref.pin_count - 1)

        return _ArtifactLease(path=path, media_type=media_type, headers=headers, on_release=_release)

    def acquire_osz_lease(self, job_id: str) -> _ArtifactLease:
        return self._acquire_job_artifact_lease(job_id, kind="osz")

    def acquire_keysound_lease(self, job_id: str, mix: KeysoundMix = "keysound_only") -> _ArtifactLease:
        if mix not in ("keysound_only", "stereo_ab"):
            raise APIError(422, "VALIDATION_ERROR", f"Invalid mix={mix!r}; use 'keysound_only' or 'stereo_ab'.")
        return self._acquire_job_artifact_lease(job_id, kind=mix)

    def acquire_preview_data_lease(self, job_id: str) -> _ArtifactLease:
        return self._acquire_job_artifact_lease(job_id, kind="preview_data")

    def shutdown(self) -> None:
        """Stop accepting jobs and wait for worker completion cleanly (lock released BEFORE executor.shutdown)."""
        with self._lock:
            if self._shutting_down:
                return
            self._shutting_down = True
        # Release self._lock BEFORE waiting on worker threads to eliminate ABBA deadlock!
        self._executor.shutdown(wait=True, cancel_futures=True)

    # -----------------------------------------------------------------------
    # Internal Read-Through Audio Cache & Two-Tier Eviction
    # -----------------------------------------------------------------------

    def _put_audio_cache_locked(self, audio_token: str, entry: _CachedAudioEntry) -> None:
        self._audio_cache[audio_token] = entry
        self._audio_cache.move_to_end(audio_token)
        while len(self._audio_cache) > 2:
            self._audio_cache.popitem(last=False)

    def _get_or_load_audio_entry(self, audio_token: str) -> tuple[_CachedAudioEntry, np.ndarray]:
        with self._lock:
            entry = self._audio_cache.get(audio_token)
            if entry is not None:
                self._audio_cache.move_to_end(audio_token)
                return entry, entry.waveform_48k
            session = self._sessions.get(audio_token)
            if session is None:
                raise RuntimeError(f"Audio session missing during read-through: {audio_token}")
            audio_path = session.audio_path

        # Read-through decode strictly outside self._lock
        wav = decode_file_mono_48k(
            audio_path,
            timeout_sec=30.0,
            max_duration_sec=float(MAX_DURATION_SEC + 1),
        )
        new_entry = _CachedAudioEntry(waveform_48k=wav)
        with self._lock:
            existing = self._audio_cache.get(audio_token)
            if existing is not None:
                self._audio_cache.move_to_end(audio_token)
                return existing, existing.waveform_48k
            if audio_token in self._sessions:
                self._put_audio_cache_locked(audio_token, new_entry)
        return new_entry, wav

    def _sweep_ttl(self) -> None:
        self._retry_deferred_deletes()
        now = time.monotonic()
        with self._lock:
            to_delete = self._collect_evictions_locked(now=now, check_bytes=False)
        if to_delete:
            self._execute_deletes(to_delete)

    def _retry_deferred_deletes(self) -> None:
        with self._lock:
            if not self._deferred_deletes:
                return
            candidates = list(self._deferred_deletes)
        succeeded: list[Path] = []
        for path in candidates:
            if not path.exists():
                succeeded.append(path)
                continue
            try:
                shutil.rmtree(path)
                succeeded.append(path)
            except OSError:
                continue
        if succeeded:
            with self._lock:
                for p in succeeded:
                    self._deferred_deletes.discard(p)

    def _execute_deletes(self, paths: list[Path]) -> None:
        if not paths:
            return
        failed: list[Path] = []
        for path in paths:
            if not path.exists():
                continue
            try:
                shutil.rmtree(path)
            except OSError:
                failed.append(path)
        if failed:
            with self._lock:
                self._deferred_deletes.update(failed)

    def _remove_job_locked(self, job_id: str) -> Path | None:
        job = self._jobs.pop(job_id, None)
        if job is None:
            return None
        stale_keys = [k for k, (_, jid) in self._idempotency.items() if jid == job_id]
        for k in stale_keys:
            self._idempotency.pop(k, None)
        return job.job_dir

    def _is_session_idle_locked(
        self,
        session: _AudioSession,
        *,
        exempt_job_id: str | None = None,
        exempt_audio_token: str | None = None,
    ) -> bool:
        if session.audio_token == exempt_audio_token:
            return False
        if session.in_flight_analyze > 0:
            return False
        for job in self._jobs.values():
            if job.audio_token != session.audio_token:
                continue
            if job.job_id == exempt_job_id:
                return False
            if job.status in ("QUEUED", "RUNNING") or job.pin_count > 0:
                return False
        return True

    def _evict_session_locked(self, audio_token: str) -> list[Path]:
        paths: list[Path] = []
        session = self._sessions.pop(audio_token, None)
        self._audio_cache.pop(audio_token, None)
        child_ids = [jid for jid, j in self._jobs.items() if j.audio_token == audio_token]
        for jid in child_ids:
            jdir = self._remove_job_locked(jid)
            if jdir is not None:
                paths.append(jdir)
        if session is not None:
            paths.append(session.upload_dir)
        return paths

    def _collect_evictions_locked(
        self,
        *,
        now: float,
        check_bytes: bool,
        exempt_job_id: str | None = None,
        exempt_audio_token: str | None = None,
    ) -> list[Path]:
        to_delete: list[Path] = []

        # Step A: Tier-2 TTL expiry sweep over idle sessions
        expired_tokens = [
            tok
            for tok, sess in self._sessions.items()
            if (now - sess.last_accessed_mono) >= self.ttl_sec
            and self._is_session_idle_locked(
                sess,
                exempt_job_id=exempt_job_id,
                exempt_audio_token=exempt_audio_token,
            )
        ]
        for tok in expired_tokens:
            to_delete.extend(self._evict_session_locked(tok))

        if not check_bytes:
            return to_delete

        # Step B: Compute active bytes (live uploads/ + live jobs/, excluding tmp/ & _deferred_deletes)
        deferred = self._deferred_deletes
        session_sizes: dict[str, int] = {
            tok: (0 if sess.upload_dir in deferred else _dir_size_bytes(sess.upload_dir))
            for tok, sess in self._sessions.items()
        }
        job_sizes: dict[str, int] = {
            jid: (0 if job.job_dir in deferred else _dir_size_bytes(job.job_dir))
            for jid, job in self._jobs.items()
        }
        active_bytes = sum(session_sizes.values()) + sum(job_sizes.values())

        # Tier 1: Per-job LRU (evict oldest unpinned completed/failed job first, preserving parent upload)
        while active_bytes > self.max_work_dir_bytes:
            candidates = [
                job
                for job in self._jobs.values()
                if job.status in ("COMPLETED", "FAILED")
                and job.pin_count == 0
                and job.job_id != exempt_job_id
            ]
            if not candidates:
                break
            candidates.sort(key=lambda j: (j.last_accessed_mono, j.seq))
            victim = candidates[0]
            jdir = self._remove_job_locked(victim.job_id)
            active_bytes -= job_sizes.pop(victim.job_id, 0)
            if jdir is not None:
                to_delete.append(jdir)

        # Tier 2: Idle-session LRU (only if Tier 1 alone could not satisfy max_work_dir_bytes)
        while active_bytes > self.max_work_dir_bytes:
            sess_candidates = [
                sess
                for sess in self._sessions.values()
                if self._is_session_idle_locked(
                    sess,
                    exempt_job_id=exempt_job_id,
                    exempt_audio_token=exempt_audio_token,
                )
            ]
            if not sess_candidates:
                logger.warning(
                    "Work dir active bytes (%d) exceed cap (%d), but all remaining sessions/jobs are pinned.",
                    active_bytes,
                    self.max_work_dir_bytes,
                )
                break
            sess_candidates.sort(key=lambda s: (s.last_accessed_mono, s.created_mono))
            victim_sess = sess_candidates[0]
            child_ids = [jid for jid, j in self._jobs.items() if j.audio_token == victim_sess.audio_token]
            active_bytes -= session_sizes.pop(victim_sess.audio_token, 0)
            for jid in child_ids:
                active_bytes -= job_sizes.pop(jid, 0)
            to_delete.extend(self._evict_session_locked(victim_sess.audio_token))

        return to_delete

    # -----------------------------------------------------------------------
    # Background Single-GPU Worker Pipeline
    # -----------------------------------------------------------------------

    def _set_job_stage(self, job_id: str, stage: JobStage, *, status: JobStatus | None = None) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job.stage = stage
            if status is not None:
                job.status = status
                if status == "RUNNING" and job.started_at is None:
                    job.started_at = datetime.now(timezone.utc)

    def _fail_job(self, job_id: str, message: str, job_dir: Path | None) -> None:
        if job_dir is not None and job_dir.exists():
            with contextlib.suppress(OSError):
                shutil.rmtree(job_dir)
        now_dt = datetime.now(timezone.utc)
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job.status = "FAILED"
            job.stage = "failed"
            job.completed_at = now_dt
            base_t = job.started_at or job.created_at
            job.elapsed_sec = max(0.0, (now_dt - base_t).total_seconds())
            job.error = ErrorBody(code="INTERNAL_ERROR", message=message, details={})
            job.last_accessed_mono = time.monotonic()

    def _run_job(self, job_id: str, req: CreateGenerationJobInput) -> None:
        job_dir: Path | None = None
        try:
            with self._lock:
                job = self._jobs.get(job_id)
                if job is None:
                    return
                job_dir = job.job_dir
                token = job.audio_token
                session = self._sessions.get(token)
                model = self.model
                if session is None or model is None:
                    raise RuntimeError("Audio session or model unavailable at job start.")
                session_filename = session.filename
                session_audio_format = session.audio_format
                session_codec_name = session.codec_name
                session_upload_dir = session.upload_dir
                session_audio_path = session.audio_path
                session_bpm_min = session.bpm_min
                session_bpm_max = session.bpm_max
                cached_timing = session.timing
                cached_structure = session.structure

            self._set_job_stage(job_id, "timing", status="RUNNING")

            # Read-through mono waveform (local worker refs prevent invalidation by concurrent eviction!)
            entry, raw_wav = self._get_or_load_audio_entry(token)
            mix_waveform = np.ascontiguousarray(
                raw_wav[0] if raw_wav.ndim == 2 else raw_wav,
                dtype=np.float32,
            )
            with self._lock:
                structure = entry.structure if entry.structure is not None else cached_structure
                if entry.structure is None and structure is not None:
                    entry.structure = structure

            # 1. Timing reuse vs override re-run
            if req.bpm_override is None and req.offset_ms_override is None:
                effective_timing = cached_timing
            else:
                effective_timing = self._timing_engine.analyze(
                    mix_waveform,
                    CANONICAL_SR,
                    bpm_range=(session_bpm_min, session_bpm_max),
                    user_bpm=req.bpm_override,
                    user_offset_ms=req.offset_ms_override,
                    max_duration_sec=float(MAX_DURATION_SEC),
                )
            beat_grid = effective_timing.to_beat_grid()
            grid_hash = beat_grid.base_beat_grid_hash()
            ssm_cache_key = f"{grid_hash}_sf" if structure is not None else grid_hash

            # 2. Cached shared 100 Hz spectral, AudioSalience & AudioSSM (strictly 1D mix_waveform!)
            with self._lock:
                spectral = entry.spectral
                salience = entry.salience
                audio_ssm = entry.ssm_by_grid_hash.get(ssm_cache_key)

            if spectral is None:
                spectral = extract_shared_100hz_features(mix_waveform, sample_rate=CANONICAL_SR)
                with self._lock:
                    entry.spectral = spectral
            if salience is None:
                salience = compute_audio_salience(None, sample_rate=CANONICAL_SR, spectral=spectral)
                with self._lock:
                    entry.salience = salience
            if audio_ssm is None:
                audio_ssm = compute_audio_ssm(
                    mix_waveform,
                    beat_grid,
                    sample_rate=CANONICAL_SR,
                    spectral=spectral,
                    structure=structure,
                )
                with self._lock:
                    entry.ssm_by_grid_hash[ssm_cache_key] = audio_ssm
                    entry.ssm_by_grid_hash.move_to_end(ssm_cache_key)
                    while len(entry.ssm_by_grid_hash) > 16:
                        entry.ssm_by_grid_hash.popitem(last=False)

            # 3. Conditional D1 4-stem Demucs VRAM offload & fp16 stem cache + 4. Autoregressive generation
            cfg = getattr(model, "config", None)
            demucs_variant = getattr(cfg, "demucs_variant", "D0")
            supports_v43 = self._model_supports_v43(model)
            protected_spans_ms = _collect_protected_rest_spans_ms(req, structure)
            with self._gpu_lock:
                if demucs_variant == "D1":
                    self._set_job_stage(job_id, "demucs")
                    with self._lock:
                        stems_fp16 = entry.stems_4ch_fp16
                    if stems_fp16 is None:
                        if hasattr(model, "to"):
                            model.to("cpu")
                        if self.device.type == "cuda" and torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        upstream_exc: BaseException | None = None
                        try:
                            sep_5ch = separate_file_5ch_48k(
                                session_audio_path,
                                device=str(self.device),
                                torch_home=self.torch_home,
                                timeout_sec=60.0,
                                max_duration_sec=float(MAX_DURATION_SEC + 1),
                            )
                            stems_fp16 = np.asarray(sep_5ch[1:], dtype=np.float16).copy()
                            with self._lock:
                                entry.stems_4ch_fp16 = stems_fp16
                                if token in self._audio_cache:
                                    self._audio_cache.move_to_end(token)
                        except BaseException as exc:
                            upstream_exc = exc
                            raise
                        finally:
                            gc.collect()
                            if self.device.type == "cuda" and torch.cuda.is_available():
                                torch.cuda.empty_cache()
                            try:
                                if hasattr(model, "to"):
                                    model.to(self.device)
                            except torch.cuda.OutOfMemoryError:
                                if hasattr(model, "to"):
                                    model.to("cpu")
                                gc.collect()
                                if self.device.type == "cuda" and torch.cuda.is_available():
                                    torch.cuda.empty_cache()
                                if upstream_exc is None:
                                    raise

                    # Pre-allocate (5, S) float32 on cache hit/miss for V4GenerationRequest
                    n_s = int(mix_waveform.shape[0])
                    wav_5ch = np.empty((5, n_s), dtype=np.float32)
                    wav_5ch[0] = mix_waveform
                    s_len = min(n_s, int(stems_fp16.shape[1]))
                    wav_5ch[1:, :s_len] = stems_fp16[:, :s_len]
                    if s_len < n_s:
                        wav_5ch[1:, s_len:] = 0.0
                    model_waveform: np.ndarray = wav_5ch
                else:
                    model_waveform = mix_waveform

                # Post-separation device reconcile (ensures Job #2 after a Job #1 restore-OOM reconciles cleanly!)
                first_param = next(model.parameters(), None) if hasattr(model, "parameters") else None
                if first_param is not None and first_param.device != self.device:
                    try:
                        if hasattr(model, "to"):
                            model.to(self.device)
                    except torch.cuda.OutOfMemoryError:
                        if hasattr(model, "to"):
                            model.to("cpu")
                        gc.collect()
                        if self.device.type == "cuda" and torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        raise

                # 4. Autoregressive v4-RC generation with Ampere+ bf16 / fp16 / CPU fp32 autocast
                self._set_job_stage(job_id, "generating")
                gen_req = build_generation_request(
                    req,
                    model_waveform,
                    beat_grid,
                    audio_ssm=audio_ssm,
                    structure=structure,
                    model_supports_v43=supports_v43,
                )
                first_param = next(model.parameters(), None) if hasattr(model, "parameters") else None
                active_device = first_param.device if first_param is not None else self.device
                if active_device.type == "cuda" and torch.cuda.is_available():
                    major, _ = torch.cuda.get_device_capability(active_device)
                    amp_dtype = torch.bfloat16 if major >= 8 else torch.float16
                    amp_ctx: Any = torch.autocast(device_type="cuda", dtype=amp_dtype)
                else:
                    amp_ctx = contextlib.nullcontext()

                with amp_ctx:
                    raw_chart: V4GeneratedChart = model.generate(gen_req, max_steps=self.max_steps)

                # 4b. Unified Active-Music Gap Healing (leading, interior & tail; respects REST & silence!)
                raw_chart = self._continue_premature_eos_if_needed(
                    model=model,
                    raw_chart=raw_chart,
                    req=req,
                    gen_req=gen_req,
                    model_waveform=model_waveform,
                    beat_grid=beat_grid,
                    salience=salience,
                    amp_ctx=amp_ctx,
                    protected_spans_ms=protected_spans_ms,
                )

                # 4c. Single-song zero-Demucs quality-gate reroll (auto-seed only, skipped on invalid/empty charts)
                raw_chart = self._maybe_reroll_for_quality(
                    model=model,
                    raw_chart=raw_chart,
                    req=req,
                    gen_req=gen_req,
                    model_waveform=model_waveform,
                    beat_grid=beat_grid,
                    salience=salience,
                    amp_ctx=amp_ctx,
                    protected_spans_ms=protected_spans_ms,
                    supports_v43=supports_v43,
                )

            # 5. Strict Export Invariants + Integer-ms Adapter (Zero Silent Mutation)
            self._set_job_stage(job_id, "evaluating")
            rounded_notes = self._validate_and_convert_notes(raw_chart, beat_grid, req.rc_ln_mode)

            artist, title = _derive_artist_title(session_filename, req.artist, req.title)
            diff_token = gen_req.diff_token
            version = f"v4-RC {diff_token} {req.rc_ln_mode}"

            needs_vorbis = session_audio_format == "flac" or (
                session_audio_format == "ogg" and session_codec_name != "vorbis"
            )
            if needs_vorbis:
                audio_member_name = "audio.ogg"
                bundled_audio_path = _transcode_to_vorbis_cached(
                    session_audio_path, session_upload_dir, job_id
                )
            else:
                audio_member_name = f"audio.{session_audio_format}"
                bundled_audio_path = session_audio_path

            osu_tps = tuple(
                LosslessTimingPoint(
                    tp_order=idx,
                    time_ms=float(rl.time_ms),
                    beat_length_ms=float(rl.beat_length_ms),
                    meter=int(rl.meter),
                    sample_set=1,
                    sample_index=0,
                    volume=100,
                    uninherited=True,
                    effects=0,
                )
                for idx, rl in enumerate(effective_timing.red_lines)
            )
            osu_chart = LosslessOsuChart(
                title=title,
                title_unicode=title,
                artist=artist,
                artist_unicode=artist,
                creator="Liquid-Mania v4",
                version=version,
                tags=_format_v43_osu_tags(req, supports_v43=supports_v43),
                beatmap_id=None,
                beatmapset_id=None,
                audio_filename=audio_member_name,
                preview_time_ms=0,
                general_sample_set="Normal",
                overall_difficulty=8.0,
                hp_drain_rate=8.0,
                keycount=4,
                timing_points=osu_tps,
                notes=rounded_notes,
            )
            osu_text = serialize_osu_lossless(osu_chart, include_green_sv=False)

            # Build EvalChart from the exact integer-ms rounded export
            eval_chart = EvalChart(
                start_ms=np.array([n.start_time_ms for n in rounded_notes], dtype=np.float64),
                end_ms=np.array([n.end_time_ms for n in rounded_notes], dtype=np.float64),
                lane=np.array([n.lane for n in rounded_notes], dtype=np.uint8),
                is_ln=np.array([n.is_ln for n in rounded_notes], dtype=bool),
                hitsound=np.array([n.hitsound for n in rounded_notes], dtype=np.uint8),
                volume=np.array([n.volume for n in rounded_notes], dtype=np.uint8),
                beat_grid=beat_grid,
                rc_ln_mode=req.rc_ln_mode,
                is_generated_v4_rc=True,
                dan_tier=req.difficulty.tier if isinstance(req.difficulty, DanTarget) else None,
                target_sunny_sr=(
                    float(req.difficulty.value) if isinstance(req.difficulty, SunnySrTarget) else None
                ),
                style_tags=(),
                style_major=req.style_major,
                style_subtype=req.style_subtype,
                style_tech=bool(req.style_tech),
                section_overrides=_serialize_section_overrides(req.section_overrides),
                has_nontrivial_hitsounds=compute_has_nontrivial_hitsounds(rounded_notes),
            )

            diag = compute_offline_diagnostics(
                eval_chart,
                mix_waveform,
                CANONICAL_SR,
                audio_ssm=audio_ssm,
                salience=salience,
                spectral=spectral,
                structure=structure,
                osu_text=osu_text,
            )
            if diag.note_count < 1:
                raise _ExportInvariantError("Exported chart has 0 notes.")
            if diag.stub_ln_count != 0:
                raise _ExportInvariantError(
                    f"Exported chart has {diag.stub_ln_count} stub LNs (< 1 beat)."
                )
            if req.rc_ln_mode == "pure_rice" and diag.ln_count != 0:
                raise _ExportInvariantError("pure_rice chart unexpectedly contains LNs.")

            eval_summary = EvalSummary(
                prec_no_air=float(diag.prec_no_air),
                recall_skeleton=float(diag.recall_skeleton),
                max_active_gap_beats=float(diag.max_active_gap_beats),
                accent_corr=float(diag.accent_corr),
                layer_consistency=float(diag.layer_consistency),
                section_consistency=float(diag.section_consistency),
                pr_corr=float(diag.pr_corr),
                mechanical_loop_bars=int(diag.mechanical_loop_bars),
            )
            measured_metrics = PostGenerationMetrics(
                measured_sunny_sr=float(diag.sunny_sr),
                measured_osu_mania_sr=(
                    float(diag.osu_mania_sr) if diag.osu_mania_sr is not None else None
                ),
                note_count=int(diag.note_count),
                ln_count=int(diag.ln_count),
                stub_ln_count=int(diag.stub_ln_count),
                primary_bpm=float(effective_timing.primary_bpm),
                primary_offset_ms=float(effective_timing.primary_offset_ms),
                eval_summary=eval_summary,
                eval_badges=_compute_eval_badges(
                    eval_summary,
                    self.calibration,
                    boundary_uncovered_beats=float(diag.boundary_uncovered_beats),
                ),
            )

            # 6. Eager Atomic Packaging (.osz, keysound_only.wav, stereo_ab.wav, preview_data.json)
            self._set_job_stage(job_id, "packaging")
            assert job_dir is not None
            job_dir.mkdir(parents=True, exist_ok=True)

            osu_member_name = (
                _sanitize_export_stem(
                    f"{artist} - {title} ({osu_chart.creator}) [{version}]", max_len=160
                )
                + ".osu"
            )
            osz_download_name = (
                _sanitize_export_stem(f"{artist} - {title} [{version}]", max_len=160) + ".osz"
            )

            osz_path = job_dir / "chart.osz"
            osz_tmp = job_dir / f".chart.osz.{os.getpid()}.{threading.get_ident()}.tmp"
            try:
                with zipfile.ZipFile(osz_tmp, "w") as zf:
                    zf.writestr(
                        osu_member_name,
                        osu_text.encode("utf-8"),
                        compress_type=zipfile.ZIP_DEFLATED,
                    )
                    zf.write(
                        bundled_audio_path,
                        arcname=audio_member_name,
                        compress_type=zipfile.ZIP_STORED,
                    )
                os.replace(osz_tmp, osz_path)
            except BaseException:
                with contextlib.suppress(OSError):
                    osz_tmp.unlink(missing_ok=True)
                raise

            ks_only_bytes = render_keysound_wav(
                eval_chart,
                None,
                sample_rate=CANONICAL_SR,
                mix="keysound_only",
            )
            ks_only_path = _atomic_write_bytes(job_dir / "keysound_only.wav", ks_only_bytes)

            stereo_ab_bytes = render_keysound_wav(
                eval_chart,
                mix_waveform,
                sample_rate=CANONICAL_SR,
                mix="stereo_ab",
            )
            stereo_ab_path = _atomic_write_bytes(job_dir / "stereo_ab.wav", stereo_ab_bytes)

            preview_sections = _build_section_preview_items(
                structure, mix_waveform, overrides=req.section_overrides
            )
            preview_payload = _build_preview_data(
                mix_waveform, effective_timing, rounded_notes, sections=preview_sections
            )
            preview_json_bytes = preview_payload.model_dump_json().encode("utf-8")
            preview_data_path = _atomic_write_bytes(
                job_dir / "preview_data.json", preview_json_bytes
            )

            # Publish terminal JobRecord atomically under self._lock AFTER all atomic writes
            now_dt = datetime.now(timezone.utc)
            now_mono = time.monotonic()
            with self._lock:
                job_ref = self._jobs.get(job_id)
                if job_ref is not None:
                    job_ref.osz_path = osz_path
                    job_ref.osz_download_name = osz_download_name
                    job_ref.keysound_only_path = ks_only_path
                    job_ref.stereo_ab_path = stereo_ab_path
                    job_ref.preview_data_path = preview_data_path
                    job_ref.measured_metrics = measured_metrics
                    job_ref.completed_at = now_dt
                    base_t = job_ref.started_at or job_ref.created_at
                    job_ref.elapsed_sec = max(0.0, (now_dt - base_t).total_seconds())
                    job_ref.status = "COMPLETED"
                    job_ref.stage = "done"
                    job_ref.error = None
                    job_ref.last_accessed_mono = now_mono
                if token in self._sessions:
                    self._sessions[token].last_accessed_mono = now_mono
                to_delete = self._collect_evictions_locked(
                    now=now_mono,
                    check_bytes=True,
                    exempt_job_id=job_id,
                    exempt_audio_token=token,
                )
            self._execute_deletes(to_delete)

        except torch.cuda.OutOfMemoryError:
            logger.exception("CUDA OOM during generation job %s", job_id)
            gc.collect()
            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()
            self._fail_job(job_id, "GPU out of memory during generation.", job_dir)
        except _ExportInvariantError as exc:
            logger.warning("Export invariant failure in job %s: %s", job_id, exc)
            self._fail_job(job_id, f"Export invariant violation: {exc}", job_dir)
        except Exception:
            logger.exception("Generation job %s failed unexpectedly", job_id)
            self._fail_job(job_id, "Internal generation error.", job_dir)

    @staticmethod
    def _validate_and_convert_notes(
        raw_chart: V4GeneratedChart,
        beat_grid: BeatGrid,
        rc_ln_mode: Literal["deco_ln_only", "pure_rice"],
    ) -> tuple[LosslessNote, ...]:
        starts = np.asarray(raw_chart.note_start_ms, dtype=np.float64)
        ends = np.asarray(raw_chart.note_end_ms, dtype=np.float64)
        lanes = np.asarray(raw_chart.lanes, dtype=np.int64)
        hs = np.asarray(raw_chart.hitsound, dtype=np.int64)
        vols = np.asarray(raw_chart.volume, dtype=np.int64)

        n = int(starts.size)
        if not (ends.size == n and lanes.size == n and hs.size == n and vols.size == n):
            raise _ExportInvariantError("Mismatched array lengths in V4GeneratedChart.")
        if n == 0:
            raise _ExportInvariantError("Generated chart contains zero notes.")
        if not (np.all(np.isfinite(starts)) and np.all(np.isfinite(ends))):
            raise _ExportInvariantError("Generated chart contains non-finite note timestamps.")
        if np.any((lanes < 0) | (lanes > 3)):
            raise _ExportInvariantError("Generated chart contains out-of-range lane indices.")
        if np.any(starts < 0.0):
            raise _ExportInvariantError("Generated chart contains negative note timestamps.")
        if np.any(ends < starts):
            raise _ExportInvariantError("Generated chart contains end_ms < start_ms.")

        # Raw LN invariant check BEFORE rounding (< 1.0 - 1e-4 beats rejected; 1.0 passes!)
        raw_is_ln = ends > starts
        if rc_ln_mode == "pure_rice" and bool(np.any(raw_is_ln)):
            raise _ExportInvariantError("pure_rice chart contains raw LN notes.")
        if bool(np.any(raw_is_ln)):
            raw_dur_beats = beat_grid.ms_to_beat(ends[raw_is_ln]) - beat_grid.ms_to_beat(
                starts[raw_is_ln]
            )
            if bool(np.any(raw_dur_beats < (1.0 - 1e-4))):
                raise _ExportInvariantError("Generated chart contains raw stub LN < 1.0 beat.")

        # Integer-ms rounding for universal osu!stable + osu!lazer compatibility
        notes_list: list[LosslessNote] = []
        for idx in range(n):
            s_raw = float(starts[idx])
            e_raw = float(ends[idx])
            is_ln = e_raw > s_raw
            s_i = int(round(s_raw))
            e_i = int(round(e_raw)) if is_ln else s_i
            if s_i < 0:
                raise _ExportInvariantError("Rounded note start_time_ms < 0.")
            if is_ln and e_i <= s_i:
                raise _ExportInvariantError("Rounded LN collapsed to end_ms <= start_ms.")
            hs_i = max(0, min(255, int(hs[idx])))
            vol_i = max(0, min(100, int(vols[idx])))
            notes_list.append(
                LosslessNote(
                    start_time_ms=float(s_i),
                    end_time_ms=float(e_i),
                    lane=int(lanes[idx]),
                    is_ln=is_ln,
                    hitsound=hs_i,
                    normal_set=1,
                    addition_set=1,
                    sample_index=0,
                    volume=vol_i,
                    filename=None,
                )
            )

        notes_list.sort(key=lambda note: (note.start_time_ms, note.lane, note.end_time_ms))

        # Strict same-lane non-overlap: prev_end_ms < next_start_ms & rounded LN duration >= 0.95 beats
        last_end_by_lane: dict[int, float] = {}
        for note in notes_list:
            prev_end = last_end_by_lane.get(note.lane)
            if prev_end is not None and prev_end >= note.start_time_ms:
                raise _ExportInvariantError(
                    f"Same-lane overlap on lane {note.lane}: prev_end={prev_end} >= next_start={note.start_time_ms}"
                )
            if note.is_ln:
                dur_b = float(
                    beat_grid.ms_to_beat(note.end_time_ms)
                    - beat_grid.ms_to_beat(note.start_time_ms)
                )
                if dur_b < 0.95:
                    raise _ExportInvariantError(
                        f"Rounded LN on lane {note.lane} is shorter than 0.95 beats ({dur_b:.4f})."
                    )
            last_end_by_lane[note.lane] = note.end_time_ms

        return tuple(notes_list)

    def _continue_premature_eos_if_needed(
        self,
        *,
        model: Any,
        raw_chart: V4GeneratedChart,
        req: CreateGenerationJobInput,
        gen_req: V4GenerationRequest,
        model_waveform: np.ndarray,
        beat_grid: BeatGrid,
        salience: AudioSalience,
        amp_ctx: Any,
        protected_spans_ms: tuple[tuple[float, float], ...] = (),
        min_song_sec: float = 25.0,
        min_tail_gap_ms: float = 6000.0,
        max_hops: int = 4,
    ) -> V4GeneratedChart:
        """Heal leading (<SKIP_BREAK>), interior, and trailing (<EOS>) active-music gaps cleanly.

        Reuses the already-computed ``model_waveform`` (including cached D1 stems, 0 extra Demucs).
        Strictly respects explicit ``<SEC_REST>`` overrides and SongFormer ``silence`` spans.
        Leaves empty or invalid charts untouched so strict fail-fast export invariants always fire.
        """
        n_samples = int(model_waveform.shape[-1])
        dur_sec = float(n_samples) / float(CANONICAL_SR)
        dur_ms = dur_sec * 1000.0
        if dur_sec < min_song_sec:
            return raw_chart

        starts = np.asarray(raw_chart.note_start_ms, dtype=np.float64)
        ends = np.asarray(raw_chart.note_end_ms, dtype=np.float64)
        lanes = np.asarray(raw_chart.lanes, dtype=np.uint8)
        hs = np.asarray(raw_chart.hitsound, dtype=np.uint8)
        vols = np.asarray(raw_chart.volume, dtype=np.uint8)
        if starts.size == 0:
            return raw_chart
        if not (bool(np.all(np.isfinite(starts))) and bool(np.all(np.isfinite(ends)))):
            return raw_chart

        initial_gaps = _find_uncovered_active_gaps(
            starts,
            ends,
            salience,
            dur_ms,
            min_gap_ms=min_tail_gap_ms,
            protected_spans_ms=protected_spans_ms,
        )
        if not initial_gaps:
            return raw_chart

        all_s = starts.tolist()
        all_e = ends.tolist()
        all_l = lanes.tolist()
        all_h = hs.tolist()
        all_v = vols.tolist()

        bl_primary_ms = float(beat_grid.red_lines[0].beat_length_ms)
        bpm_primary = float(beat_grid.red_lines[0].bpm)
        off_primary_ms = float(beat_grid.red_lines[0].time_ms)
        hops_done = 0

        for hop in range(1, max_hops + 1):
            gaps = _find_uncovered_active_gaps(
                np.asarray(all_s, dtype=np.float64),
                np.asarray(all_e, dtype=np.float64),
                salience,
                dur_ms,
                min_gap_ms=min_tail_gap_ms,
                protected_spans_ms=protected_spans_ms,
            )
            if not gaps:
                break
            g_start_ms, g_end_ms = gaps[0]
            sub_start_ms = max(0.0, g_start_ms - 6000.0)
            sub_end_ms = min(dur_ms, g_end_ms + 4000.0)
            s0 = max(0, int(round((sub_start_ms / 1000.0) * float(CANONICAL_SR))))
            s1 = min(n_samples, int(round((sub_end_ms / 1000.0) * float(CANONICAL_SR))))
            if s1 - s0 < CANONICAL_SR * 3:
                break
            actual_sub_start_ms = (float(s0) / float(CANONICAL_SR)) * 1000.0
            actual_sub_end_ms = (float(s1) / float(CANONICAL_SR)) * 1000.0
            sub_wav = (
                np.ascontiguousarray(model_waveform[:, s0:s1])
                if model_waveform.ndim == 2
                else np.ascontiguousarray(model_waveform[s0:s1])
            )

            sub_off = off_primary_ms - actual_sub_start_ms
            while sub_off - bl_primary_ms >= 0.0:
                sub_off -= bl_primary_ms
            while sub_off < 0.0:
                sub_off += bl_primary_ms
            sub_grid = BeatGrid(red_lines=(RedLine(time_ms=sub_off, bpm=bpm_primary, meter=4),))

            sub_struct = (
                gen_req.structure.slice_time(actual_sub_start_ms / 1000.0, actual_sub_end_ms / 1000.0)
                if gen_req.structure is not None
                else None
            )
            sub_s0_s = actual_sub_start_ms / 1000.0
            sub_s1_s = actual_sub_end_ms / 1000.0
            sub_ov: list[dict[str, Any]] = []
            for ov_d in gen_req.section_overrides:
                o0 = max(sub_s0_s, float(ov_d["start_sec"]))
                o1 = min(sub_s1_s, float(ov_d["end_sec"]))
                if o1 > o0 + 1e-3:
                    sub_ov.append(
                        {
                            **ov_d,
                            "start_sec": o0 - sub_s0_s,
                            "end_sec": o1 - sub_s0_s,
                        }
                    )

            sub_seed = (int(req.seed) + 1000 * hop) % (2**32) if req.seed is not None else None
            sub_req = V4GenerationRequest(
                waveform=sub_wav,
                beat_grid=sub_grid,
                diff_token=gen_req.diff_token,
                rc_ln_mode=gen_req.rc_ln_mode,
                style_tags=gen_req.style_tags,
                negative_style_tags=gen_req.negative_style_tags,
                style_major=gen_req.style_major,
                style_subtype=gen_req.style_subtype,
                style_tech=gen_req.style_tech,
                structure=sub_struct,
                section_overrides=tuple(sub_ov),
                cfg_scale=gen_req.cfg_scale,
                temperature=gen_req.temperature,
                top_p=gen_req.top_p,
                seed=sub_seed,
                audio_ssm=None,
                max_fast_jack_streak=gen_req.max_fast_jack_streak,
                fast_jack_dt_ms=gen_req.fast_jack_dt_ms,
                max_active_skip_steps=gen_req.max_active_skip_steps,
            )
            with amp_ctx:
                sub_chart: V4GeneratedChart = model.generate(sub_req, max_steps=self.max_steps)

            s_sub = np.asarray(sub_chart.note_start_ms, dtype=np.float64)
            e_sub = np.asarray(sub_chart.note_end_ms, dtype=np.float64)
            l_sub = np.asarray(sub_chart.lanes, dtype=np.uint8)
            h_sub = np.asarray(sub_chart.hitsound, dtype=np.uint8)
            v_sub = np.asarray(sub_chart.volume, dtype=np.uint8)

            # Build per-lane existing intervals so leading/interior/tail splices NEVER overlap!
            lane_intervals: list[list[tuple[float, float]]] = [[], [], [], []]
            for s_v, e_v, ln_v in zip(all_s, all_e, all_l):
                if 0 <= int(ln_v) <= 3:
                    lane_intervals[int(ln_v)].append((float(s_v), max(float(s_v), float(e_v))))

            keep_lo_ms = max(0.0, g_start_ms - 250.0)
            keep_hi_ms = min(dur_ms, g_end_ms + 250.0)
            # Clamp splice bounds strictly outside any adjacent protected REST/silence span
            for p0, p1 in protected_spans_ms:
                if p1 <= g_start_ms and p1 > keep_lo_ms:
                    keep_lo_ms = p1
                if p0 >= g_end_ms and p0 < keep_hi_ms:
                    keep_hi_ms = p0
            added = 0
            for idx in range(int(s_sub.size)):
                sv = float(s_sub[idx])
                ev = float(e_sub[idx])
                if not (math.isfinite(sv) and math.isfinite(ev)):
                    continue
                sg = actual_sub_start_ms + sv
                eg = actual_sub_start_ms + max(ev, sv)
                if sg < keep_lo_ms or sg > keep_hi_ms:
                    continue
                # Hard guard: never splice a note starting inside a protected REST/silence span,
                # and truncate any LN tail that would extend into a protected span.
                in_protected = False
                for p0, p1 in protected_spans_ms:
                    if p0 <= sg < p1:
                        in_protected = True
                        break
                    if eg > p0 > sg:
                        eg = max(sg, p0 - 25.0)
                if in_protected:
                    continue
                ln = int(l_sub[idx])
                if ln < 0 or ln > 3:
                    continue
                if req.rc_ln_mode == "pure_rice" or (eg - sg) < bl_primary_ms:
                    eg = sg
                # Guard against overlapping any existing note on this lane (+/- 25 ms)
                overlaps_lane = False
                for es, ee in lane_intervals[ln]:
                    if sg <= ee + 25.0 and eg >= es - 25.0:
                        overlaps_lane = True
                        break
                if overlaps_lane:
                    continue
                lane_intervals[ln].append((sg, eg))
                all_s.append(sg)
                all_e.append(eg)
                all_l.append(ln)
                all_h.append(int(h_sub[idx]))
                all_v.append(int(v_sub[idx]))
                added += 1

            if added == 0:
                break
            hops_done += 1

        if hops_done == 0:
            return raw_chart

        order = np.lexsort((np.asarray(all_e), np.asarray(all_l), np.asarray(all_s)))
        merged_meta = dict(raw_chart.metadata)
        merged_meta["eos_continuation_hops"] = hops_done
        return V4GeneratedChart(
            note_start_ms=np.asarray(all_s, dtype=np.float64)[order],
            note_end_ms=np.asarray(all_e, dtype=np.float64)[order],
            lanes=np.asarray(all_l, dtype=np.uint8)[order],
            hitsound=np.asarray(all_h, dtype=np.uint8)[order],
            volume=np.asarray(all_v, dtype=np.uint8)[order],
            metadata=merged_meta,
        )

    def _target_sunny_sr_for_request(self, req: CreateGenerationJobInput) -> float | None:
        if isinstance(req.difficulty, SunnySrTarget):
            return float(req.difficulty.value)
        if isinstance(req.difficulty, DanTarget):
            tier = str(req.difficulty.tier).strip().lower()
            if self.calibration is not None and tier in self.calibration.dan_median_sunny_sr:
                return float(self.calibration.dan_median_sunny_sr[tier])
            return _DEFAULT_DAN_SUNNY_SR.get(tier)
        return None

    def _maybe_reroll_for_quality(
        self,
        *,
        model: Any,
        raw_chart: V4GeneratedChart,
        req: CreateGenerationJobInput,
        gen_req: V4GenerationRequest,
        model_waveform: np.ndarray,
        beat_grid: BeatGrid,
        salience: AudioSalience,
        amp_ctx: Any,
        protected_spans_ms: tuple[tuple[float, float], ...] = (),
        supports_v43: bool = True,
        min_song_sec: float = 25.0,
        sr_tolerance: float = 0.50,
    ) -> V4GeneratedChart:
        """Zero-Demucs single-song quality-gate reroll (auto-seed only; checks gaps, SR, and style adherence)."""
        if self.max_rerolls <= 0 or req.seed is not None:
            return raw_chart
        n_samples = int(model_waveform.shape[-1])
        dur_sec = float(n_samples) / float(CANONICAL_SR)
        dur_ms = dur_sec * 1000.0
        if dur_sec < min_song_sec:
            return raw_chart

        target_sr = self._target_sunny_sr_for_request(req)
        if target_sr is None:
            return raw_chart

        from liquid_mania.protocol.schema import ManiaNote
        from liquid_mania.protocol.sunny_rebirth import analyze_sunny_rebirth

        want_minijack = req.style_major == "jacks" and req.style_subtype == "minijacks"
        want_chordjack = req.style_major == "jacks" and req.style_subtype in (None, "chordjacks")
        want_stream = req.style_major == "stream"
        pos_tags = {str(t).strip().lower() for t in gen_req.style_tags}

        primary_bl_ms = (
            float(beat_grid.red_lines[0].beat_length_ms)
            if beat_grid.red_lines
            else 333.333
        )
        fast_mj_dt_ms = float(min(115.0, max(75.0, 0.38 * primary_bl_ms)))

        def _row_pattern_ratios(starts_arr: np.ndarray, lanes_arr: np.ndarray) -> tuple[float, float, float]:
            order = np.argsort(starts_arr, kind="mergesort")
            st = starts_arr[order]
            ln = lanes_arr[order]
            row_t: list[float] = []
            row_m: list[int] = []
            for tv, lv in zip(st, ln):
                li = int(lv)
                if li < 0 or li > 3:
                    continue
                tf = float(tv)
                if row_t and (tf - row_t[-1]) <= 2.0:
                    row_m[-1] |= 1 << li
                else:
                    row_t.append(tf)
                    row_m.append(1 << li)
            n_r = len(row_t)
            if n_r == 0:
                return 0.0, 0.0, 0.0
            c1 = sum(1 for m in row_m if (m & (m - 1)) == 0) / float(n_r)
            if n_r < 2:
                return 0.0, 0.0, float(c1)
            jacks = 0
            fast_mj = 0
            for i in range(n_r - 1):
                if (row_m[i] & row_m[i + 1]) != 0:
                    dt = row_t[i + 1] - row_t[i]
                    if dt <= 220.0:
                        jacks += 1
                    if dt <= fast_mj_dt_ms:
                        fast_mj += 1
            denom = float(n_r - 1)
            return float(jacks) / denom, float(fast_mj) / denom, float(c1)

        def _score_candidate(chart: V4GeneratedChart) -> tuple[float, float, float, float, str] | None:
            s = np.asarray(chart.note_start_ms, dtype=np.float64)
            e = np.asarray(chart.note_end_ms, dtype=np.float64)
            l = np.asarray(chart.lanes, dtype=np.uint8)
            if s.size == 0 or not (bool(np.all(np.isfinite(s))) and bool(np.all(np.isfinite(e)))):
                return None
            gaps = _find_uncovered_active_gaps(
                s,
                e,
                salience,
                dur_ms,
                min_gap_ms=6000.0,
                protected_spans_ms=protected_spans_ms,
            )
            gap_sec = sum((b - a) / 1000.0 for a, b in gaps)
            sn = [
                ManiaNote(int(lv), float(sv), float(ev), float(ev) > float(sv) + 1.0)
                for lv, sv, ev in zip(l, s, e)
                if 0 <= int(lv) <= 3
            ]
            if not sn:
                return None
            sr_res = analyze_sunny_rebirth(sn, keycount=4, od=8.0, speed_rate=1.0, with_interlude=False)
            sr_val = float(sr_res.star_rating) if math.isfinite(sr_res.star_rating) else 0.0
            sr_err = abs(sr_val - target_sr)

            style_penalty = 0.0
            hint = "resample"
            # Exclude protected REST/silence spans and conflicting per-section style overrides before global style audit
            excl_spans: list[tuple[float, float]] = list(protected_spans_ms)
            for ov in req.section_overrides:
                if ov.mode == "style" and ov.major != req.style_major:
                    excl_spans.append((float(ov.start_sec) * 1000.0, float(ov.end_sec) * 1000.0))
            if excl_spans:
                style_mask = np.ones(s.size, dtype=bool)
                for x0, x1 in excl_spans:
                    if x1 > x0:
                        style_mask &= ~((s >= x0) & (s <= x1))
                s_style = s[style_mask]
                l_style = l[style_mask]
            else:
                s_style, l_style = s, l
            if s_style.size >= max(24, int(0.35 * s.size)):
                consec_jack_ratio, fast_mj_ratio, chord_1k_ratio = _row_pattern_ratios(s_style, l_style)
                if want_minijack and target_sr >= 5.5:
                    if consec_jack_ratio < 0.18:
                        style_penalty += 2.0 + (0.18 - consec_jack_ratio) * 10.0
                        hint = "boost_jack"
                    if fast_mj_ratio < 0.08:
                        style_penalty += 2.0 + (0.08 - fast_mj_ratio) * 20.0
                        hint = "boost_jack"
                if want_chordjack and target_sr >= 6.0:
                    if consec_jack_ratio < 0.25:
                        style_penalty += 2.0 + (0.25 - consec_jack_ratio) * 10.0
                        hint = "boost_jack"
                    if chord_1k_ratio > 0.55:
                        style_penalty += 1.0 + (chord_1k_ratio - 0.55) * 5.0
                        hint = "boost_jack"
                if want_stream and target_sr >= 5.0 and consec_jack_ratio > 0.30:
                    style_penalty += 2.0 + (consec_jack_ratio - 0.30) * 10.0
                    hint = "boost_stream"
            if hint == "resample" and (sr_val < target_sr - sr_tolerance) and (want_minijack or want_chordjack):
                hint = "boost_jack"

            penalty = 10.0 * gap_sec + max(0.0, sr_err - sr_tolerance) + style_penalty
            return penalty, sr_err, sr_val, gap_sec, hint

        best_chart = raw_chart
        best_eval = _score_candidate(raw_chart)
        if best_eval is None or best_eval[0] <= 0.0:
            return raw_chart

        base_temp = float(gen_req.temperature)
        base_cfg = float(gen_req.cfg_scale)
        base_neg = tuple(gen_req.negative_style_tags)
        temp_offsets = (-0.05, 0.05, -0.08)
        feedback_sr = float(best_eval[2])
        feedback_gap_sec = float(best_eval[3])
        feedback_diff_token = gen_req.diff_token
        feedback_cond_sr = float(target_sr)
        for rr in range(1, self.max_rerolls + 1):
            cand_temp = float(min(1.05, max(0.70, base_temp + temp_offsets[(rr - 1) % len(temp_offsets)])))
            cand_neg = base_neg
            cand_cfg = base_cfg
            hint = best_eval[4]
            if hint == "boost_jack":
                if not supports_v43 and not cand_neg:
                    cand_neg = tuple(t for t in ("stream", "speed") if t not in pos_tags)
                cand_cfg = float(min(2.2 if supports_v43 else 2.4, max(base_cfg, 1.35 if supports_v43 else 1.6) + 0.15 * rr))
            elif hint == "boost_stream":
                if not supports_v43 and not cand_neg:
                    cand_neg = tuple(t for t in ("chordjack", "minijack") if t not in pos_tags)
                cand_cfg = float(min(2.2 if supports_v43 else 2.4, max(base_cfg, 1.35 if supports_v43 else 1.6) + 0.15 * rr))

            # Closed-loop difficulty compensation when a gap-free pass misses target SR beyond tolerance
            cand_diff_token = feedback_diff_token
            cand_cond_sr = feedback_cond_sr
            err_signed = float(target_sr) - feedback_sr
            if feedback_gap_sec <= 5.0 and abs(err_signed) > float(sr_tolerance):
                step_sr = float(min(1.50, max(-1.50, 0.85 * err_signed)))
                raw_next = float(min(12.00, max(2.00, feedback_cond_sr + step_sr)))
                cand_diff_token = PrefixVocab.format_sunny_token(raw_next)
                if cand_diff_token == feedback_diff_token:
                    nudge = 0.25 if err_signed > 0.0 else -0.25
                    cand_diff_token = PrefixVocab.format_sunny_token(
                        float(min(12.00, max(2.00, feedback_cond_sr + nudge)))
                    )
                cand_cond_sr = float(cand_diff_token.split(":", 1)[1])

            rr_req = V4GenerationRequest(
                waveform=gen_req.waveform,
                beat_grid=gen_req.beat_grid,
                diff_token=cand_diff_token,
                rc_ln_mode=gen_req.rc_ln_mode,
                style_tags=gen_req.style_tags,
                negative_style_tags=cand_neg,
                style_major=gen_req.style_major,
                style_subtype=gen_req.style_subtype,
                style_tech=gen_req.style_tech,
                structure=gen_req.structure,
                section_overrides=gen_req.section_overrides,
                cfg_scale=cand_cfg,
                temperature=cand_temp,
                top_p=gen_req.top_p,
                seed=None,
                audio_ssm=gen_req.audio_ssm,
                max_fast_jack_streak=gen_req.max_fast_jack_streak,
                fast_jack_dt_ms=gen_req.fast_jack_dt_ms,
                max_active_skip_steps=gen_req.max_active_skip_steps,
            )
            with amp_ctx:
                cand_chart: V4GeneratedChart = model.generate(rr_req, max_steps=self.max_steps)
            cand_chart = self._continue_premature_eos_if_needed(
                model=model,
                raw_chart=cand_chart,
                req=req,
                gen_req=rr_req,
                model_waveform=model_waveform,
                beat_grid=beat_grid,
                salience=salience,
                amp_ctx=amp_ctx,
                protected_spans_ms=protected_spans_ms,
            )
            cand_eval = _score_candidate(cand_chart)
            if cand_eval is not None:
                if cand_eval[3] <= 5.0:
                    feedback_sr = float(cand_eval[2])
                    feedback_gap_sec = float(cand_eval[3])
                    feedback_diff_token = cand_diff_token
                    feedback_cond_sr = cand_cond_sr
                if (cand_eval[0], cand_eval[1]) < (best_eval[0], best_eval[1]):
                    best_chart = cand_chart
                    best_eval = cand_eval
                    if best_eval[0] <= 0.0:
                        break

        return best_chart


__all__ = [
    "ALLOWED_AUDIO_EXTENSIONS",
    "APIError",
    "CANONICAL_SR",
    "MAX_DURATION_SEC",
    "MAX_OSU_IMPORT_BYTES",
    "MAX_UPLOAD_BYTES",
    "MAX_UPLOAD_MB",
    "MIN_DURATION_SEC",
    "V4InferenceEngine",
    "_ArtifactLease",
    "build_generation_request",
    "configure_runtime_dirs",
    "is_demucs_available",
]
