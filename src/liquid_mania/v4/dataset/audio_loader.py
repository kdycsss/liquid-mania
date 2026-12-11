"""Stateless canonical 48 kHz mono / 44.1 kHz stereo AudioLoader and shared D1 Demucs helpers.

Zero module-level torch, torchaudio, demucs, huggingface_hub, ncps, or beat_this imports.
Lazy torch/torchaudio/demucs imports occur strictly inside Demucs / GPU resample helpers.
"""

from __future__ import annotations

import contextlib
import math
import os
from pathlib import Path
import random
import subprocess
import sys
from typing import Any, Literal
import weakref

import numpy as np
import pyarrow.parquet as pq
from scipy.signal import resample_poly

from liquid_mania.v4.dataset.schema import STEM_ORDER

_HTDEMUCS_CACHE: dict[tuple[str, str], Any] = {}
_HTDEMUCS_FP16_CACHE: dict[tuple[str, str, str], tuple[weakref.ReferenceType[Any], Any]] = {}
DEFAULT_DEMUCS_MODEL: str = "htdemucs"
V44_DEMUCS_MODEL: str = "htdemucs_ft"
DEFAULT_CUDA_CHUNK_BATCH_SIZE: int = 8
DEFAULT_CUDA_CHUNK_BATCH_SIZE_LOW_VRAM: int = 4
_HIGH_VRAM_THRESHOLD_BYTES: int = 24 * (1024**3)
_GPU_RESAMPLE_METHOD: str = "sinc_interp_kaiser"
_GPU_RESAMPLE_LOWPASS_WIDTH: int = 10
_GPU_RESAMPLE_ROLLOFF: float = 1.0
_GPU_RESAMPLE_BETA: float = 5.0
_MAX_TAR_SLICE_BYTES: int = 200 * 1024 * 1024
_VALID_SOURCE_ROOTS: frozenset[str] = frozenset({"lazer", "extra_blobs"})


def _safe_shard_name(shard_name: str) -> str:
    s = str(shard_name)
    if not s or "/" in s or "\\" in s or s in (".", "..") or Path(s).name != s:
        raise ValueError(f"Invalid shard_name (path traversal rejected): {shard_name!r}")
    return s


def _safe_rel_path(base_dir: Path, rel: str) -> Path:
    s = str(rel).replace("\\", "/")
    if not s or s.startswith("/") or (len(s) >= 2 and s[1] == ":"):
        raise ValueError(f"Invalid absolute local_blob_relpath: {rel!r}")
    parts = [p for p in s.split("/") if p]
    if not parts or any(p == ".." for p in parts):
        raise ValueError(f"Invalid traversal local_blob_relpath: {rel!r}")
    base_res = base_dir.resolve()
    full_res = (base_res / Path(*parts)).resolve()
    if not full_res.is_relative_to(base_res):
        raise ValueError(f"Path {rel!r} escapes root {base_dir}")
    return full_res


def _validate_tar_bounds(offset_bytes: int, size_bytes: int) -> tuple[int, int]:
    off = int(offset_bytes)
    sz = int(size_bytes)
    if off < 0:
        raise ValueError(f"Negative tar offset_bytes={off}")
    if sz <= 0 or sz > _MAX_TAR_SLICE_BYTES:
        raise ValueError(
            f"Invalid tar size_bytes={sz} (must be in 1..{_MAX_TAR_SLICE_BYTES})"
        )
    return off, sz


def _validate_max_duration(max_duration_sec: float | None) -> float | None:
    if max_duration_sec is None:
        return None
    md = float(max_duration_sec)
    if not (math.isfinite(md) and md > 0.0):
        raise ValueError(f"max_duration_sec must be finite and > 0, got {max_duration_sec!r}")
    return md


def _run_ffmpeg_decode(
    cmd: list[str],
    *,
    input_bytes: bytes | None,
    sample_rate: int,
    channels: int,
    timeout_sec: float,
    max_duration_sec: float | None,
) -> np.ndarray:
    try:
        proc = subprocess.run(
            cmd,
            input=input_bytes,
            capture_output=True,
            timeout=timeout_sec,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"ffmpeg decode timed out after {timeout_sec}s") from exc
    except OSError as exc:
        raise RuntimeError(f"ffmpeg invocation failed: {exc}") from exc

    if proc.returncode != 0:
        err_msg = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg exited with code {proc.returncode}: {err_msg}")

    raw = proc.stdout
    frame_bytes = 4 * channels
    if not raw or len(raw) < frame_bytes:
        raise RuntimeError("ffmpeg produced empty audio output")

    usable = (len(raw) // frame_bytes) * frame_bytes
    arr = np.frombuffer(raw, dtype=np.float32, count=usable // 4)

    if channels == 1:
        wav = arr.copy()
        n_samples = wav.shape[0]
    else:
        wav = arr.reshape(-1, channels).T.copy()
        n_samples = wav.shape[1]

    if max_duration_sec is not None:
        dur = float(n_samples) / float(sample_rate)
        if dur > max_duration_sec + 1e-6:
            raise ValueError(
                f"Decoded audio duration {dur:.3f}s exceeds max_duration_sec={max_duration_sec:.3f}s"
            )
    return wav


def decode_file_mono_48k(
    path: Path,
    *,
    timeout_sec: float = 30.0,
    max_duration_sec: float | None = None,
) -> np.ndarray:
    """Decode any audio file via canonical ffmpeg to 1D float32 (S,) at 48,000 Hz."""
    md = _validate_max_duration(max_duration_sec)
    cmd = ["ffmpeg", "-nostdin", "-vn", "-v", "error", "-i", str(path), "-ac", "1", "-ar", "48000"]
    if md is not None:
        cmd.extend(["-t", f"{md + 0.5:.3f}"])
    cmd.extend(["-f", "f32le", "-"])
    return _run_ffmpeg_decode(
        cmd,
        input_bytes=None,
        sample_rate=48000,
        channels=1,
        timeout_sec=timeout_sec,
        max_duration_sec=md,
    )


def decode_file_stereo_44k1(
    path: Path,
    *,
    timeout_sec: float = 60.0,
    max_duration_sec: float | None = None,
) -> np.ndarray:
    """Decode any audio file via canonical ffmpeg to 2D float32 (2, S) stereo at 44,100 Hz."""
    md = _validate_max_duration(max_duration_sec)
    cmd = ["ffmpeg", "-nostdin", "-vn", "-v", "error", "-i", str(path), "-ac", "2", "-ar", "44100"]
    if md is not None:
        cmd.extend(["-t", f"{md + 0.5:.3f}"])
    cmd.extend(["-f", "f32le", "-"])
    return _run_ffmpeg_decode(
        cmd,
        input_bytes=None,
        sample_rate=44100,
        channels=2,
        timeout_sec=timeout_sec,
        max_duration_sec=md,
    )


def decode_bytes_mono_48k(
    data: bytes,
    *,
    timeout_sec: float = 30.0,
    max_duration_sec: float | None = None,
) -> np.ndarray:
    """Decode compressed audio bytes via ffmpeg pipe:0 to 1D float32 (S,) at 48,000 Hz."""
    md = _validate_max_duration(max_duration_sec)
    cmd = ["ffmpeg", "-nostdin", "-vn", "-v", "error", "-i", "pipe:0", "-ac", "1", "-ar", "48000"]
    if md is not None:
        cmd.extend(["-t", f"{md + 0.5:.3f}"])
    cmd.extend(["-f", "f32le", "-"])
    return _run_ffmpeg_decode(
        cmd,
        input_bytes=data,
        sample_rate=48000,
        channels=1,
        timeout_sec=timeout_sec,
        max_duration_sec=md,
    )


def decode_bytes_stereo_44k1(
    data: bytes,
    *,
    timeout_sec: float = 60.0,
    max_duration_sec: float | None = None,
) -> np.ndarray:
    """Decode compressed audio bytes via ffmpeg pipe:0 to 2D float32 (2, S) stereo at 44,100 Hz."""
    md = _validate_max_duration(max_duration_sec)
    cmd = ["ffmpeg", "-nostdin", "-vn", "-v", "error", "-i", "pipe:0", "-ac", "2", "-ar", "44100"]
    if md is not None:
        cmd.extend(["-t", f"{md + 0.5:.3f}"])
    cmd.extend(["-f", "f32le", "-"])
    return _run_ffmpeg_decode(
        cmd,
        input_bytes=data,
        sample_rate=44100,
        channels=2,
        timeout_sec=timeout_sec,
        max_duration_sec=md,
    )


def _read_tar_slice(shard_path: Path, offset_bytes: int, size_bytes: int) -> bytes:
    off, sz = _validate_tar_bounds(offset_bytes, size_bytes)
    with open(shard_path, "rb") as fh:
        fh.seek(off)
        blob = fh.read(sz)
    if len(blob) != sz:
        raise RuntimeError(
            f"Truncated shard read in {shard_path}: expected {sz} bytes at {off}, got {len(blob)}"
        )
    return blob


def _align_1d(arr: np.ndarray, target_len: int) -> np.ndarray:
    cur = arr.shape[0]
    if cur == target_len:
        return arr.astype(np.float32, copy=False)
    if cur > target_len:
        return arr[:target_len].astype(np.float32, copy=True)
    out = np.zeros(target_len, dtype=np.float32)
    out[:cur] = arr
    return out


class AudioLoader:
    """Stateless per-call audio loader supporting Local Reference and Cloud WebDataset modes."""

    def __init__(
        self,
        *,
        mode: Literal["local_ref", "webdataset"],
        canonical_dir: Path | None = None,
        lazer_dir: Path | None = None,
        webdataset_dir: Path | None = None,
        demucs_dir: Path | None = None,
    ) -> None:
        if mode not in ("local_ref", "webdataset"):
            raise ValueError(f"Unsupported AudioLoader mode={mode!r}")

        self.mode = mode
        self.canonical_dir = Path(canonical_dir) if canonical_dir is not None else None
        self.lazer_dir = Path(lazer_dir) if lazer_dir is not None else None
        self.webdataset_dir = Path(webdataset_dir) if webdataset_dir is not None else None
        self.demucs_dir = Path(demucs_dir) if demucs_dir is not None else None

        self._local_index: dict[str, tuple[str, str]] = {}
        self._wds_index: dict[str, tuple[str, int, int]] = {}
        self._demucs_index: dict[str, dict[str, tuple[str, int, int]]] = {}

        if mode == "local_ref":
            if self.canonical_dir is None:
                raise ValueError("canonical_dir is required for mode='local_ref'")
            songs_path = self.canonical_dir / "songs.parquet"
            if not songs_path.is_file():
                raise FileNotFoundError(f"Missing songs.parquet: {songs_path}")
            tbl = pq.read_table(songs_path, columns=["audio_sha256", "source_root", "local_blob_relpath"])
            needs_lazer = False
            for sha, root, rel in zip(
                tbl["audio_sha256"].to_pylist(),
                tbl["source_root"].to_pylist(),
                tbl["local_blob_relpath"].to_pylist(),
            ):
                sha_l = str(sha).lower()
                root_s = str(root)
                if root_s not in _VALID_SOURCE_ROOTS:
                    raise ValueError(f"Unsupported source_root={root_s!r} in songs.parquet")
                rel_s = str(rel)
                if root_s == "lazer":
                    needs_lazer = True
                else:
                    _safe_rel_path(self.canonical_dir, rel_s)
                self._local_index[sha_l] = (root_s, rel_s)
            if needs_lazer:
                if self.lazer_dir is None:
                    raise ValueError("lazer_dir is required because songs.parquet contains source_root=='lazer' entries")
                for root_s, rel_s in self._local_index.values():
                    if root_s == "lazer":
                        _safe_rel_path(self.lazer_dir, rel_s)
        else:
            if self.webdataset_dir is None:
                raise ValueError("webdataset_dir is required for mode='webdataset'")
            idx_path = self.webdataset_dir / "audio_index.parquet"
            if not idx_path.is_file():
                raise FileNotFoundError(f"Missing audio_index.parquet: {idx_path}")
            tbl = pq.read_table(idx_path, columns=["audio_sha256", "shard_name", "offset_bytes", "size_bytes"])
            for sha, shard, off, sz in zip(
                tbl["audio_sha256"].to_pylist(),
                tbl["shard_name"].to_pylist(),
                tbl["offset_bytes"].to_pylist(),
                tbl["size_bytes"].to_pylist(),
            ):
                s_name = _safe_shard_name(str(shard))
                v_off, v_sz = _validate_tar_bounds(int(off), int(sz))
                self._wds_index[str(sha).lower()] = (s_name, v_off, v_sz)

        if self.demucs_dir is not None:
            d_idx = self.demucs_dir / "demucs_index.parquet"
            if not d_idx.is_file():
                raise FileNotFoundError(f"Missing demucs_index.parquet: {d_idx}")
            dtbl = pq.read_table(
                d_idx,
                columns=["audio_sha256", "stem_name", "shard_name", "offset_bytes", "size_bytes"],
            )
            for sha, stem, shard, off, sz in zip(
                dtbl["audio_sha256"].to_pylist(),
                dtbl["stem_name"].to_pylist(),
                dtbl["shard_name"].to_pylist(),
                dtbl["offset_bytes"].to_pylist(),
                dtbl["size_bytes"].to_pylist(),
            ):
                s_name = _safe_shard_name(str(shard))
                v_off, v_sz = _validate_tar_bounds(int(off), int(sz))
                self._demucs_index.setdefault(str(sha).lower(), {})[str(stem)] = (s_name, v_off, v_sz)

    def __enter__(self) -> AudioLoader:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """No-op close (AudioLoader uses stateless per-call I/O with zero persistent FDs)."""
        return None

    def _resolve_local_path(self, audio_sha256: str) -> Path:
        key = audio_sha256.lower()
        if key not in self._local_index:
            raise KeyError(f"audio_sha256 not found in songs.parquet: {audio_sha256}")
        root, rel = self._local_index[key]
        if root == "lazer":
            assert self.lazer_dir is not None
            return _safe_rel_path(self.lazer_dir, rel)
        assert self.canonical_dir is not None
        return _safe_rel_path(self.canonical_dir, rel)

    def _read_wds_mix_bytes(self, audio_sha256: str) -> bytes:
        key = audio_sha256.lower()
        if key not in self._wds_index:
            raise KeyError(f"audio_sha256 not found in audio_index.parquet: {audio_sha256}")
        assert self.webdataset_dir is not None
        shard, off, sz = self._wds_index[key]
        return _read_tar_slice(self.webdataset_dir / shard, off, sz)

    def has_audio(self, audio_sha256: str) -> bool:
        key = audio_sha256.lower()
        if self.mode == "local_ref":
            return key in self._local_index
        return key in self._wds_index

    def has_demucs(self, audio_sha256: str) -> bool:
        if self.demucs_dir is None:
            return False
        stems = self._demucs_index.get(audio_sha256.lower())
        if not stems:
            return False
        return all(s in stems for s in STEM_ORDER[1:])

    def load_mono_48k(self, audio_sha256: str) -> np.ndarray:
        """Return 1D float32 mono waveform (S,) at 48,000 Hz."""
        if self.mode == "local_ref":
            return decode_file_mono_48k(self._resolve_local_path(audio_sha256))
        return decode_bytes_mono_48k(self._read_wds_mix_bytes(audio_sha256))

    def load_stereo_44k1(self, audio_sha256: str) -> np.ndarray:
        """Return 2D float32 stereo waveform (2, S) at 44,100 Hz under local_ref or webdataset."""
        if self.mode == "local_ref":
            return decode_file_stereo_44k1(self._resolve_local_path(audio_sha256))
        return decode_bytes_stereo_44k1(self._read_wds_mix_bytes(audio_sha256))

    def load_5ch_48k(self, audio_sha256: str) -> np.ndarray:
        """Return 2D float32 (5, S) aligned waveform in locked STEM_ORDER."""
        if not self.has_demucs(audio_sha256):
            raise KeyError(f"Demucs 4-stem data unavailable for audio_sha256={audio_sha256}")
        assert self.demucs_dir is not None
        mix = self.load_mono_48k(audio_sha256)
        target_len = mix.shape[0]
        stem_map = self._demucs_index[audio_sha256.lower()]
        channels = [mix]
        for stem_name in STEM_ORDER[1:]:
            shard, off, sz = stem_map[stem_name]
            stem_bytes = _read_tar_slice(self.demucs_dir / shard, off, sz)
            stem_wav = decode_bytes_mono_48k(stem_bytes)
            channels.append(_align_1d(stem_wav, target_len))
        return np.stack(channels, axis=0).astype(np.float32, copy=False)


def _redirect_demucs_caches(torch_home: Path) -> None:
    hf_home = torch_home / "huggingface"
    hf_hub_cache = hf_home / "hub"
    torch_home.mkdir(parents=True, exist_ok=True)
    hf_hub_cache.mkdir(parents=True, exist_ok=True)

    os.environ["TORCH_HOME"] = str(torch_home)
    os.environ["HF_HOME"] = str(hf_home)
    os.environ["HF_HUB_CACHE"] = str(hf_hub_cache)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(hf_hub_cache)

    import torch

    torch.hub.set_dir(str(torch_home))

    # Patch huggingface_hub.constants directly if already imported (or importable) — required by demucs==4.1.0!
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


def offload_htdemucs_cache(
    torch_home: Path | None = None,
    *,
    model_name: str | None = None,
) -> None:
    """Offload cached Demucs model(s) to CPU and clear CUDA cache if available."""
    if not _HTDEMUCS_CACHE and not _HTDEMUCS_FP16_CACHE:
        return
    import torch

    target_home = str(Path(torch_home).resolve()) if torch_home is not None else None
    target_model = str(model_name).strip() if model_name is not None else None
    for (k_home, k_model), model in list(_HTDEMUCS_CACHE.items()):
        if target_home is not None and k_home != target_home:
            continue
        if target_model is not None and k_model != target_model:
            continue
        if model is not None:
            model.to("cpu")
    for k_fp16 in list(_HTDEMUCS_FP16_CACHE.keys()):
        k_home, k_model, _k_dev = k_fp16
        if target_home is not None and k_home != target_home:
            continue
        if target_model is not None and k_model != target_model:
            continue
        _HTDEMUCS_FP16_CACHE.pop(k_fp16, None)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _resolve_demucs_params(
    model_name: str,
    shifts: int | None,
    overlap: float,
) -> tuple[str, int, float]:
    resolved_model = str(model_name).strip()
    if not resolved_model:
        raise ValueError(f"model_name must be a non-empty string, got {model_name!r}")
    if shifts is None:
        resolved_shifts = 1 if resolved_model == V44_DEMUCS_MODEL else 0
    else:
        resolved_shifts = int(shifts)
        if resolved_shifts < 0:
            raise ValueError(f"shifts must be >= 0, got {shifts!r}")
    resolved_overlap = float(overlap)
    if not (math.isfinite(resolved_overlap) and 0.0 <= resolved_overlap < 1.0):
        raise ValueError(f"overlap must be finite and in [0.0, 1.0), got {overlap!r}")
    return resolved_model, resolved_shifts, resolved_overlap


def _canonicalize_device(device: Any) -> Any:
    """Resolve bare `'cuda'` to explicit `'cuda:<current_index>'` for exact equality & cache keys."""
    import torch

    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return dev


def _validate_chunk_batch_size(
    chunk_batch_size: int | None,
    *,
    is_cuda: bool,
    device: Any = None,
) -> int:
    if chunk_batch_size is None:
        if not is_cuda:
            return 1
        try:
            import torch

            dev = _canonicalize_device(device if device is not None else "cuda")
            total_mem = int(torch.cuda.get_device_properties(dev).total_memory)
            return (
                DEFAULT_CUDA_CHUNK_BATCH_SIZE
                if total_mem >= _HIGH_VRAM_THRESHOLD_BYTES
                else DEFAULT_CUDA_CHUNK_BATCH_SIZE_LOW_VRAM
            )
        except Exception:
            return DEFAULT_CUDA_CHUNK_BATCH_SIZE_LOW_VRAM
    if isinstance(chunk_batch_size, bool) or not isinstance(chunk_batch_size, (int, np.integer)):
        raise ValueError(f"chunk_batch_size must be a positive integer, got {chunk_batch_size!r}")
    bs = int(chunk_batch_size)
    if bs < 1:
        raise ValueError(f"chunk_batch_size must be >= 1, got {chunk_batch_size!r}")
    return bs


class _TensorChunk:
    """Exact mirror of ``demucs.apply.TensorChunk`` without top-level demucs/torch imports."""

    def __init__(self, tensor: Any, offset: int = 0, length: int | None = None) -> None:
        total_length = int(tensor.shape[-1])
        assert offset >= 0
        assert offset < total_length
        if length is None:
            length = total_length - offset
        else:
            length = min(total_length - offset, length)
        if isinstance(tensor, _TensorChunk):
            self.tensor = tensor.tensor
            self.offset = offset + tensor.offset
        else:
            self.tensor = tensor
            self.offset = offset
        self.length = length
        self.device = tensor.device

    @property
    def shape(self) -> list[int]:
        shape = list(self.tensor.shape)
        shape[-1] = self.length
        return shape

    def padded(self, target_length: int) -> Any:
        import torch.nn.functional as F

        delta = int(target_length) - self.length
        total_length = int(self.tensor.shape[-1])
        assert delta >= 0
        start = self.offset - delta // 2
        end = start + int(target_length)
        correct_start = max(0, start)
        correct_end = min(total_length, end)
        pad_left = correct_start - start
        pad_right = end - correct_end
        out = F.pad(self.tensor[..., correct_start:correct_end], (pad_left, pad_right))
        assert int(out.shape[-1]) == int(target_length)
        return out


def _center_trim(tensor: Any, reference_len: int) -> Any:
    """Exact mirror of ``demucs.utils.center_trim`` along the last dimension."""
    delta = int(tensor.size(-1)) - int(reference_len)
    if delta < 0:
        raise ValueError(f"tensor must be larger than reference. Delta is {delta}.")
    if delta:
        tensor = tensor[..., delta // 2 : -(delta - delta // 2)]
    return tensor


def _is_cuda_oom(exc: BaseException) -> bool:
    import torch

    oom_cls = getattr(torch.cuda, "OutOfMemoryError", None)
    if oom_cls is not None and isinstance(exc, oom_cls):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def _is_bag_of_models(model: Any) -> bool:
    import torch

    return (
        isinstance(model, torch.nn.Module)
        and hasattr(model, "models")
        and hasattr(model, "weights")
        and hasattr(model, "sources")
    )


def _is_batchable_demucs_model(model: Any) -> bool:
    """Return True iff `model` is a real torch nn.Module (or BagOfModels) with Demucs chunking metadata."""
    import torch

    if not isinstance(model, torch.nn.Module):
        return False
    if _is_bag_of_models(model):
        sub_models = list(model.models)
        if not sub_models or len(model.weights) != len(sub_models):
            return False
        return all(
            isinstance(sm, torch.nn.Module)
            and getattr(sm, "segment", None) is not None
            and hasattr(sm, "samplerate")
            and hasattr(sm, "sources")
            for sm in sub_models
        )
    return (
        getattr(model, "segment", None) is not None
        and hasattr(model, "samplerate")
        and hasattr(model, "sources")
    )


def _valid_chunk_length(sub_model: Any, chunk_len: int, segment: float | None) -> int:
    ht_mod = sys.modules.get("demucs.htdemucs")
    ht_cls = getattr(ht_mod, "HTDemucs", None) if ht_mod is not None else None
    if ht_cls is not None and isinstance(sub_model, ht_cls) and segment is not None:
        return int(segment * sub_model.samplerate)
    if hasattr(sub_model, "valid_length"):
        return int(sub_model.valid_length(chunk_len))
    return int(chunk_len)


def _apply_single_model_split_batched(
    sub_model: Any,
    mix_chunk: _TensorChunk,
    *,
    overlap: float,
    transition_power: float,
    segment: float | None,
    device: Any,
    chunk_batch_size: int,
    active_src_idx: list[int] | None,
) -> tuple[Any, int]:
    """Evaluate all overlapping chunks of `mix_chunk` in mini-batches matching `demucs.apply.apply_model`."""
    import torch

    device = _canonicalize_device(device)
    batch, channels, length = mix_chunk.shape
    eff_segment = sub_model.segment if segment is None else segment
    assert eff_segment is not None and float(eff_segment) > 0.0
    segment_length = int(sub_model.samplerate * eff_segment)
    stride = int((1.0 - overlap) * segment_length)
    assert stride > 0

    weight = torch.cat(
        [
            torch.arange(1, segment_length // 2 + 1, device=device),
            torch.arange(segment_length - segment_length // 2, 0, -1, device=device),
        ]
    )
    assert int(weight.shape[0]) == segment_length
    weight = (weight.to(dtype=torch.float32) / float(weight.max().item())) ** float(transition_power)

    n_total_sources = len(sub_model.sources)
    slice_sources = active_src_idx is not None and len(active_src_idx) < n_total_sources
    n_out_sources = len(active_src_idx) if active_src_idx is not None else n_total_sources

    out = torch.zeros((batch, n_out_sources, channels, length), dtype=torch.float32, device=device)
    sum_weight = torch.zeros((length,), dtype=torch.float32, device=device)

    descs: list[tuple[int, _TensorChunk, int, int]] = []
    for seg_offset in range(0, length, stride):
        chunk = _TensorChunk(mix_chunk, seg_offset, segment_length)
        vlen = _valid_chunk_length(sub_model, chunk.length, segment)
        descs.append((seg_offset, chunk, chunk.length, vlen))

    # HTDemucs CrossTransformerEncoder._get_pos_embedding (emb=='sin', sin_random_shift==0)
    # calls `random.randrange(1)` once per forward pass, advancing Python's global RNG even
    # though the returned shift is always 0. Matching the per-chunk call count keeps fixed-seed
    # BagOfModels shift draws bit-exact with stock `demucs.apply.apply_model` for any batch size.
    ct = getattr(sub_model, "crosstransformer", None)
    consumes_sin_rng = (
        ct is not None
        and getattr(ct, "emb", None) == "sin"
        and int(getattr(ct, "sin_random_shift", 0)) == 0
    )

    cur_bs = max(1, int(chunk_batch_size))
    n_descs = len(descs)
    idx = 0
    while idx < n_descs:
        vlen = descs[idx][3]
        take = 1
        while take < cur_bs and (idx + take) < n_descs and descs[idx + take][3] == vlen:
            take += 1

        batch_chunks = [descs[idx + m][1].padded(vlen) for m in range(take)]
        batch_in = torch.cat(batch_chunks, dim=0)
        if batch_in.device != device:
            batch_in = batch_in.to(device=device, non_blocking=True)

        rng_state = random.getstate() if consumes_sin_rng else None
        try:
            batch_out = sub_model(batch_in)
        except Exception as exc:
            if _is_cuda_oom(exc) and take > 1:
                if rng_state is not None:
                    random.setstate(rng_state)
                del batch_in, batch_chunks
                if device.type == "cuda" and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                cur_bs = max(1, take // 2)
                continue
            raise

        if consumes_sin_rng and take > 1:
            for _ in range(take - 1):
                random.randrange(1)

        if slice_sources and active_src_idx is not None:
            batch_out = batch_out[:, active_src_idx]

        for m in range(take):
            seg_offset, _, chunk_len, _ = descs[idx + m]
            chunk_raw = batch_out[m * batch : (m + 1) * batch]
            chunk_out = _center_trim(chunk_raw, chunk_len)
            w_slice = weight[:chunk_len]
            out[..., seg_offset : seg_offset + chunk_len].add_(chunk_out.to(dtype=torch.float32) * w_slice)
            sum_weight[seg_offset : seg_offset + chunk_len].add_(w_slice)

        del batch_in, batch_chunks, batch_out
        idx += take

    assert float(sum_weight.min().item()) > 0.0
    out.div_(sum_weight)
    return out, cur_bs


def _apply_single_model_batched(
    sub_model: Any,
    mix: Any,
    *,
    shifts: int,
    overlap: float,
    transition_power: float,
    segment: float | None,
    device: Any,
    chunk_batch_size: int,
    active_src_idx: list[int] | None,
) -> tuple[Any, int]:
    """Apply shift trick (if `shifts > 0`) and batched split overlap-add for a single Demucs model."""
    length = int(mix.shape[-1])
    cur_bs = max(1, int(chunk_batch_size))

    if shifts > 0:
        max_shift = int(0.5 * sub_model.samplerate)
        mix_c = _TensorChunk(mix)
        padded_mix = mix_c.padded(length + 2 * max_shift)
        accum: Any = None
        for _shift_idx in range(shifts):
            offset = random.randint(0, max_shift)
            shifted = _TensorChunk(padded_mix, offset, length + max_shift - offset)
            shifted_out, cur_bs = _apply_single_model_split_batched(
                sub_model,
                shifted,
                overlap=overlap,
                transition_power=transition_power,
                segment=segment,
                device=device,
                chunk_batch_size=cur_bs,
                active_src_idx=active_src_idx,
            )
            aligned = shifted_out[..., max_shift - offset :]
            if accum is None:
                accum = aligned.clone() if shifts > 1 else aligned
            else:
                accum.add_(aligned)
            del shifted_out
        assert accum is not None
        if shifts > 1:
            accum.div_(float(shifts))
        return accum, cur_bs

    return _apply_single_model_split_batched(
        sub_model,
        _TensorChunk(mix),
        overlap=overlap,
        transition_power=transition_power,
        segment=segment,
        device=device,
        chunk_batch_size=cur_bs,
        active_src_idx=active_src_idx,
    )


def _apply_model_batched(
    model: Any,
    mix: Any,
    *,
    shifts: int = 1,
    overlap: float = 0.25,
    transition_power: float = 1.0,
    device: Any = None,
    segment: float | None = None,
    chunk_batch_size: int = DEFAULT_CUDA_CHUNK_BATCH_SIZE,
) -> Any:
    """Exact batched-chunk equivalent of ``demucs.apply.apply_model(..., split=True)``.

    Matches shift padding, sequential RNG shift draws per sub-model, triangular ramp weights,
    ``TensorChunk.padded`` / ``center_trim`` boundaries, and ``BagOfModels`` per-source weighting
    while evaluating overlapping segments in mini-batches of ``chunk_batch_size`` with OOM halving.
    """
    import torch

    assert transition_power >= 1.0, "transition_power < 1 leads to weird behavior."
    dev = _canonicalize_device(mix.device if device is None else device)
    if _canonicalize_device(mix.device) != dev:
        mix_dev = mix.to(device=dev)
    else:
        mix_dev = mix

    cur_bs = max(1, int(chunk_batch_size))

    if _is_bag_of_models(model):
        n_sources = len(model.sources)
        sub_models = list(model.models)
        bag_weights = list(model.weights)

        # Fast-path 1-model BagOfModels with unit weights (e.g. `htdemucs`) to avoid allocating
        # a redundant full-track stereo `estimates` buffer (~508 MiB on 6-min tracks).
        if len(sub_models) == 1 and len(bag_weights[0]) == n_sources and all(float(w) == 1.0 for w in bag_weights[0]):
            sub_model = sub_models[0]
            first_param = next(iter(sub_model.parameters()), None)
            orig_dev = _canonicalize_device(first_param.device) if first_param is not None else dev
            moved = orig_dev != dev
            if moved:
                sub_model.to(dev)
            sub_model.eval()
            try:
                sub_out, _ = _apply_single_model_batched(
                    sub_model,
                    mix_dev,
                    shifts=shifts,
                    overlap=overlap,
                    transition_power=transition_power,
                    segment=segment,
                    device=dev,
                    chunk_batch_size=cur_bs,
                    active_src_idx=None,
                )
            finally:
                if moved:
                    sub_model.to(orig_dev)
            return sub_out

        batch, channels, length = mix_dev.shape
        estimates = torch.zeros((batch, n_sources, channels, length), dtype=torch.float32, device=dev)
        totals = [0.0] * n_sources

        for sub_model, model_weights in zip(sub_models, bag_weights):
            first_param = next(iter(sub_model.parameters()), None)
            orig_dev = _canonicalize_device(first_param.device) if first_param is not None else dev
            moved = orig_dev != dev
            if moved:
                sub_model.to(dev)
            sub_model.eval()

            active_src_idx = [k for k, w in enumerate(model_weights) if float(w) != 0.0]
            try:
                if not active_src_idx:
                    if shifts > 0:
                        max_shift = int(0.5 * sub_model.samplerate)
                        for _ in range(shifts):
                            random.randint(0, max_shift)
                    continue
                sub_out, cur_bs = _apply_single_model_batched(
                    sub_model,
                    mix_dev,
                    shifts=shifts,
                    overlap=overlap,
                    transition_power=transition_power,
                    segment=segment,
                    device=dev,
                    chunk_batch_size=cur_bs,
                    active_src_idx=active_src_idx,
                )
            finally:
                if moved:
                    sub_model.to(orig_dev)

            for local_i, k in enumerate(active_src_idx):
                inst_weight = float(model_weights[k])
                if inst_weight == 1.0:
                    estimates[:, k, :, :].add_(sub_out[:, local_i, :, :])
                else:
                    estimates[:, k, :, :].add_(sub_out[:, local_i, :, :], alpha=inst_weight)
                totals[k] += inst_weight
            del sub_out

        for k in range(n_sources):
            if totals[k] != 1.0:
                estimates[:, k, :, :].div_(totals[k])
        return estimates

    first_param = next(iter(model.parameters()), None)
    orig_dev = _canonicalize_device(first_param.device) if first_param is not None else dev
    moved = orig_dev != dev
    if moved:
        model.to(dev)
    model.eval()
    try:
        out, _ = _apply_single_model_batched(
            model,
            mix_dev,
            shifts=shifts,
            overlap=overlap,
            transition_power=transition_power,
            segment=segment,
            device=dev,
            chunk_batch_size=cur_bs,
            active_src_idx=None,
        )
    finally:
        if moved:
            model.to(orig_dev)
    return out


def _resample_44k1_to_48k_torch(mono_44k_t: Any) -> Any:
    """Zero-phase (exact +0.0000 ms lag) GPU/torch 44.1 kHz -> 48 kHz Kaiser-sinc resampling.

    Matches ``scipy.signal.resample_poly(..., 160, 147, window=('kaiser', 5.0))`` parameters
    (half-width=10, rolloff=1.0, beta=5.0) to >= 0.999999 correlation even on broadband white noise.
    """
    import torch
    import torchaudio.functional as TAF

    x = mono_44k_t.to(dtype=torch.float32).contiguous()
    return TAF.resample(
        x,
        orig_freq=147,
        new_freq=160,
        lowpass_filter_width=_GPU_RESAMPLE_LOWPASS_WIDTH,
        rolloff=_GPU_RESAMPLE_ROLLOFF,
        resampling_method=_GPU_RESAMPLE_METHOD,
        beta=_GPU_RESAMPLE_BETA,
    )


def _resample_44k1_to_48k_fallback_safe(
    mono_44k_t: Any,
    *,
    target_len_48k: int | None = None,
    prefer_torch: bool | None = None,
) -> np.ndarray:
    """Resample `(N, S_44k)` tensor -> `(N, S_48k)` float32 ndarray via GPU torchaudio or scipy fallback."""
    use_torch = bool(mono_44k_t.is_cuda) if prefer_torch is None else bool(prefer_torch)
    if use_torch:
        res_t: Any = None
        try:
            import torch

            with torch.inference_mode():
                res_t = _resample_44k1_to_48k_torch(mono_44k_t)
            res_np = res_t.detach().to(device="cpu", dtype=torch.float32).numpy()
            res_t = None
            if target_len_48k is not None:
                tlen = int(target_len_48k)
                return np.stack([_align_1d(res_np[i], tlen) for i in range(res_np.shape[0])], axis=0).astype(
                    np.float32, copy=False
                )
            return np.ascontiguousarray(res_np, dtype=np.float32)
        except (ImportError, OSError):
            res_t = None
        except Exception as exc:
            res_t = None
            if _is_cuda_oom(exc):
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            else:
                raise

    mono_np = mono_44k_t.detach().to(device="cpu").numpy().astype(np.float32, copy=False)
    reordered: list[np.ndarray] = []
    for i in range(mono_np.shape[0]):
        mono_48k = resample_poly(mono_np[i], 160, 147).astype(np.float32, copy=False)
        if target_len_48k is not None:
            mono_48k = _align_1d(mono_48k, int(target_len_48k))
        reordered.append(mono_48k)
    return np.stack(reordered, axis=0).astype(np.float32, copy=False)


def _is_htdemucs_native_fp16_compatible(model: Any) -> bool:
    """Return True iff `model` is an HTDemucs (or BagOfModels of HTDemucs) eligible for native FP16."""
    ht_mod = sys.modules.get("demucs.htdemucs")
    if ht_mod is None:
        try:
            import demucs.htdemucs as ht_mod  # type: ignore[no-redef]
        except Exception:
            return False
    ht_cls = getattr(ht_mod, "HTDemucs", None)
    if ht_cls is None:
        return False
    if _is_bag_of_models(model):
        subs = list(model.models)
        return bool(subs) and all(isinstance(sm, ht_cls) for sm in subs)
    return isinstance(model, ht_cls)


def _deepcopy_module_to_fp16(module: Any, dev: Any) -> Any:
    """Deep-copy `module` directly to FP16 on `dev` without a 2x FP32 GPU allocation spike."""
    import copy
    import torch

    def _clone_tensor(t: Any) -> Any:
        if t.is_floating_point():
            return t.detach().to(device=dev, dtype=torch.float16, copy=True)
        return t.detach().to(device=dev, copy=True)

    memo: dict[int, Any] = {}
    for p in module.parameters():
        memo[id(p)] = torch.nn.Parameter(_clone_tensor(p), requires_grad=False)
    for b in module.buffers():
        memo[id(b)] = _clone_tensor(b)
    return copy.deepcopy(module, memo).eval()


def _wrap_htdemucs_native_fp16(model_fp32: Any, *, device: Any) -> Any:
    """Create a GPU native-FP16 HTDemucs replica with FP32 STFT/iSTFT and cached GPU embeddings.

    Uses ``weakref.ref`` inside all patched method closures so dropping the wrapped model
    releases GPU VRAM immediately by refcount without requiring ``gc.collect()``.
    """
    import torch
    from torch.nn import functional as F
    from einops import rearrange
    from demucs.hdemucs import pad1d
    from demucs.htdemucs import HTDemucs
    from demucs.transformer import (
        CrossTransformerEncoder,
        create_2d_sin_embedding,
        create_sin_embedding,
    )

    dev = _canonicalize_device(device)
    wrapped = _deepcopy_module_to_fp16(model_fp32, dev)
    sub_models = list(wrapped.models) if _is_bag_of_models(wrapped) else [wrapped]

    for sm in sub_models:
        if not isinstance(sm, HTDemucs):
            continue
        win_fp32 = torch.hann_window(sm.nfft, device=dev, dtype=torch.float32)
        sm_ref = weakref.ref(sm)

        def _make_fast_spec(m_ref: weakref.ReferenceType[Any], win: Any) -> Any:
            def _fast_spec(x: Any) -> Any:
                m = m_ref()
                assert m is not None
                x32 = x.float()
                hl = m.hop_length
                nfft = m.nfft
                le = int(math.ceil(x32.shape[-1] / hl))
                pad = hl // 2 * 3
                x32 = pad1d(x32, (pad, pad + le * hl - x32.shape[-1]), mode="reflect")
                *other, length = x32.shape
                w = (
                    win
                    if (win.device == x32.device and int(win.shape[0]) == nfft)
                    else torch.hann_window(nfft, device=x32.device, dtype=torch.float32)
                )
                z = torch.stft(
                    x32.reshape(-1, length),
                    nfft,
                    hl,
                    window=w,
                    win_length=nfft,
                    normalized=True,
                    center=True,
                    return_complex=True,
                    pad_mode="reflect",
                )
                _, freqs, frames = z.shape
                z = z.view(*other, freqs, frames)[..., :-1, :]
                return z[..., 2 : 2 + le]

            return _fast_spec

        def _make_fast_ispec(m_ref: weakref.ReferenceType[Any], win: Any) -> Any:
            def _fast_ispec(z: Any, length: int | None = None, scale: int = 0) -> Any:
                m = m_ref()
                assert m is not None
                assert length is not None
                hl = m.hop_length // (4**scale)
                z = F.pad(z.to(torch.complex64), (0, 0, 0, 1))
                z = F.pad(z, (2, 2))
                pad = hl // 2 * 3
                le = hl * int(math.ceil(length / hl)) + 2 * pad
                *other, freqs, frames = z.shape
                n_fft = 2 * freqs - 2
                w = (
                    win
                    if (win.device == z.device and int(win.shape[0]) == n_fft)
                    else torch.hann_window(n_fft, device=z.device, dtype=torch.float32)
                )
                x = torch.istft(
                    z.reshape(-1, freqs, frames),
                    n_fft,
                    hl,
                    window=w,
                    win_length=n_fft,
                    normalized=True,
                    length=le,
                    center=True,
                )
                x = x.view(*other, x.shape[-1])
                return x[..., pad : pad + length].to(torch.float16)

            return _fast_ispec

        def _make_fast_magnitude(m_ref: weakref.ReferenceType[Any]) -> Any:
            def _fast_mag(z: Any) -> Any:
                m = m_ref()
                assert m is not None
                return HTDemucs._magnitude(m, z).to(torch.float16)

            return _fast_mag

        def _make_fast_mask(m_ref: weakref.ReferenceType[Any]) -> Any:
            def _fast_mask(z: Any, x: Any) -> Any:
                m = m_ref()
                assert m is not None
                return HTDemucs._mask(m, z, x.float())

            return _fast_mask

        sm._spec = _make_fast_spec(sm_ref, win_fp32)
        sm._ispec = _make_fast_ispec(sm_ref, win_fp32)
        sm._magnitude = _make_fast_magnitude(sm_ref)
        sm._mask = _make_fast_mask(sm_ref)

        if isinstance(sm.crosstransformer, CrossTransformerEncoder):
            ct = sm.crosstransformer
            ct_ref = weakref.ref(ct)
            pe2d_cache: dict[tuple[Any, ...], Any] = {}
            pe1d_cache: dict[tuple[Any, ...], Any] = {}

            def _make_fast_ct_fwd(
                mod_ref: weakref.ReferenceType[Any],
                c2d: dict[tuple[Any, ...], Any],
                c1d: dict[tuple[Any, ...], Any],
            ) -> Any:
                def _ct_fwd(x: Any, xt: Any) -> tuple[Any, Any]:
                    ct_mod = mod_ref()
                    assert ct_mod is not None
                    B, C, Fr, T1 = x.shape
                    k2 = (C, Fr, T1, x.device, x.dtype)
                    pe2d = c2d.get(k2)
                    if pe2d is None:
                        pe2d = rearrange(
                            create_2d_sin_embedding(C, Fr, T1, x.device, ct_mod.max_period),
                            "b c fr t1 -> b (t1 fr) c",
                        ).to(x.dtype)
                        if len(c2d) >= 8:
                            c2d.clear()
                        c2d[k2] = pe2d
                    x = rearrange(x, "b c fr t1 -> b (t1 fr) c")
                    x = ct_mod.norm_in(x)
                    x = x + ct_mod.weight_pos_embed * pe2d

                    B, C, T2 = xt.shape
                    xt = rearrange(xt, "b c t2 -> b t2 c")
                    if ct_mod.emb == "sin" and int(ct_mod.sin_random_shift) == 0:
                        _ = random.randrange(1)
                        k1 = (T2, C, xt.device, xt.dtype)
                        pe1d = c1d.get(k1)
                        if pe1d is None:
                            pe1d = rearrange(
                                create_sin_embedding(T2, C, shift=0, device=xt.device, max_period=ct_mod.max_period),
                                "t2 b c -> b t2 c",
                            ).to(xt.dtype)
                            if len(c1d) >= 8:
                                c1d.clear()
                            c1d[k1] = pe1d
                    else:
                        pe1d = rearrange(
                            ct_mod._get_pos_embedding(T2, B, C, x.device), "t2 b c -> b t2 c"
                        ).to(xt.dtype)
                    xt = ct_mod.norm_in_t(xt)
                    xt = xt + ct_mod.weight_pos_embed * pe1d

                    for layer_idx in range(ct_mod.num_layers):
                        if layer_idx % 2 == ct_mod.classic_parity:
                            x = ct_mod.layers[layer_idx](x)
                            xt = ct_mod.layers_t[layer_idx](xt)
                        else:
                            old_x = x
                            x = ct_mod.layers[layer_idx](x, xt)
                            xt = ct_mod.layers_t[layer_idx](xt, old_x)
                    x = rearrange(x, "b (t1 fr) c -> b c fr t1", t1=T1)
                    xt = rearrange(xt, "b t2 c -> b c t2")
                    return x, xt

                return _ct_fwd

            ct.forward = _make_fast_ct_fwd(ct_ref, pe2d_cache, pe1d_cache)

    return wrapped


def separate_stereo_44k1_to_4stems_48k(
    stereo_44k1: np.ndarray,
    *,
    target_len_48k: int | None = None,
    device: str = "auto",
    torch_home: Path | None = None,
    offload_to_cpu: bool = True,
    model_name: str = DEFAULT_DEMUCS_MODEL,
    shifts: int | None = None,
    overlap: float = 0.25,
    chunk_batch_size: int | None = None,
) -> np.ndarray:
    """Single source of truth for genuine-stereo Demucs 4-stem separation -> (4, S) 48 kHz float32.

    Supports both ``"htdemucs"`` (default, ``shifts=0`` for backward compatibility) and
    v4.4 ``"htdemucs_ft"`` (defaults to ``shifts=1`` when ``shifts is None``), caching
    loaded models independently by ``(torch_home, model_name)``.

    On CUDA, runs exact batched-chunk native-FP16 HTDemucs inference (auto ``chunk_batch_size``:
    ``4`` on ``< 24 GiB`` GPUs to keep Studio VRAM well under 3.5 GiB, ``8`` on ``>= 24 GiB``
    GPUs, ``1`` on CPU; explicit ``chunk_batch_size`` is always honored), with automatic OOM
    halving, automatic BF16/FP32 self-healing retry if an extreme impulse overflows FP16, and
    zero-lag GPU 44.1 kHz -> 48 kHz Kaiser-sinc resampling via ``torchaudio`` (falling back to
    ``scipy.signal.resample_poly`` on CPU, missing/broken ``torchaudio``, or GPU OOM).
    """
    arr = np.asarray(stereo_44k1, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] != 2 or arr.shape[1] == 0:
        raise ValueError(f"Expected non-empty 2D stereo (2, S) array, got shape={arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("stereo_44k1 contains NaN or Inf values")

    resolved_model, resolved_shifts, resolved_overlap = _resolve_demucs_params(
        model_name=model_name,
        shifts=shifts,
        overlap=overlap,
    )

    if torch_home is not None:
        resolved_home = Path(torch_home)
    else:
        env_th = os.environ.get("TORCH_HOME", "").strip()
        if not env_th:
            raise ValueError(
                "torch_home or TORCH_HOME must be set explicitly so htdemucs weights never download to C:"
            )
        resolved_home = Path(env_th)

    _redirect_demucs_caches(resolved_home)

    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    raw_device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    resolved_dev = _canonicalize_device(raw_device)
    resolved_device = str(resolved_dev)
    is_cuda = resolved_dev.type == "cuda" and torch.cuda.is_available()
    eff_chunk_batch_size = _validate_chunk_batch_size(
        chunk_batch_size,
        is_cuda=is_cuda,
        device=resolved_dev,
    )

    cache_key = (str(resolved_home.resolve()), resolved_model)
    model = _HTDEMUCS_CACHE.get(cache_key)
    if model is None:
        model = get_model(resolved_model)
        _HTDEMUCS_CACHE[cache_key] = model

    if is_cuda:
        major, _ = torch.cuda.get_device_capability(resolved_dev)
        fallback_amp_ctx: Any = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if major >= 8
            else contextlib.nullcontext()
        )
        amp_dtype = torch.bfloat16 if major >= 8 else torch.float16
        amp_ctx: Any = torch.autocast(device_type="cuda", dtype=amp_dtype)
    else:
        fallback_amp_ctx = contextlib.nullcontext()
        amp_ctx = contextlib.nullcontext()

    use_batched = _is_batchable_demucs_model(model) and (is_cuda or eff_chunk_batch_size > 1)
    use_native_fp16 = bool(use_batched and is_cuda and _is_htdemucs_native_fp16_compatible(model))
    fp16_key = (cache_key[0], cache_key[1], resolved_device) if is_cuda else None
    sources = list(getattr(model, "sources", ("drums", "bass", "other", "vocals")))
    order_idx = [sources.index(stem_name) for stem_name in STEM_ORDER[1:]]

    cached_fp16: Any = None
    fp16_model: Any = None
    wav_t: Any = None
    wav_fp16: Any = None
    wav_fp32: Any = None
    wav_dev: Any = None
    separated: Any = None
    separated_fb: Any = None
    mono_44k_t: Any = None

    try:
        wav_t = torch.from_numpy(np.ascontiguousarray(arr)).unsqueeze(0)
        if use_native_fp16 and fp16_key is not None:
            cached_fp16 = _HTDEMUCS_FP16_CACHE.get(fp16_key)
            if cached_fp16 is None or cached_fp16[0]() is not model:
                fp16_model = _wrap_htdemucs_native_fp16(model, device=resolved_dev)
                _HTDEMUCS_FP16_CACHE[fp16_key] = (weakref.ref(model), fp16_model)
            else:
                fp16_model = cached_fp16[1]

            rng_before_fp16 = random.getstate()
            wav_fp16 = wav_t.to(device=resolved_dev, dtype=torch.float16)
            with torch.inference_mode():
                separated = _apply_model_batched(
                    fp16_model,
                    wav_fp16,
                    shifts=resolved_shifts,
                    overlap=resolved_overlap,
                    transition_power=1.0,
                    device=resolved_dev,
                    chunk_batch_size=eff_chunk_batch_size,
                )[0]
                wav_fp16 = None
                mono_44k_t = separated.to(dtype=torch.float32).mean(dim=1)[order_idx]
            separated = None
            stems_48k = _resample_44k1_to_48k_fallback_safe(
                mono_44k_t,
                target_len_48k=target_len_48k,
                prefer_torch=bool(mono_44k_t.is_cuda),
            )
            mono_44k_t = None

            # Self-healing guard: if an extreme impulse ever overflows FP16, replay in BF16/FP32.
            # _apply_model_batched streams 1 sub-model at a time and restores orig_dev (no 2x GPU spike).
            if not bool(np.all(np.isfinite(stems_48k))):
                random.setstate(rng_before_fp16)
                if offload_to_cpu:
                    cached_fp16 = None
                    fp16_model = None
                    _HTDEMUCS_FP16_CACHE.pop(fp16_key, None)
                    torch.cuda.empty_cache()
                try:
                    wav_fp32 = wav_t.to(device=resolved_dev, dtype=torch.float32)
                    with torch.inference_mode(), fallback_amp_ctx:
                        separated_fb = _apply_model_batched(
                            model,
                            wav_fp32,
                            shifts=resolved_shifts,
                            overlap=resolved_overlap,
                            transition_power=1.0,
                            device=resolved_dev,
                            chunk_batch_size=eff_chunk_batch_size,
                        )[0]
                    wav_fp32 = None
                    with torch.inference_mode():
                        mono_44k_t = separated_fb.to(dtype=torch.float32).mean(dim=1)[order_idx]
                    separated_fb = None
                    stems_48k = _resample_44k1_to_48k_fallback_safe(
                        mono_44k_t,
                        target_len_48k=target_len_48k,
                        prefer_torch=bool(mono_44k_t.is_cuda),
                    )
                    mono_44k_t = None
                finally:
                    wav_fp32 = None
                    separated_fb = None
                    mono_44k_t = None
                    torch.cuda.empty_cache()
        elif use_batched:
            model.to(resolved_dev)
            model.eval()
            wav_dev = wav_t.to(device=resolved_dev, dtype=torch.float32) if is_cuda else wav_t
            with torch.inference_mode(), amp_ctx:
                separated = _apply_model_batched(
                    model,
                    wav_dev,
                    shifts=resolved_shifts,
                    overlap=resolved_overlap,
                    transition_power=1.0,
                    device=resolved_dev,
                    chunk_batch_size=eff_chunk_batch_size,
                )[0]
            wav_dev = None
            with torch.inference_mode():
                mono_44k_t = separated.to(dtype=torch.float32).mean(dim=1)[order_idx]
            separated = None
            stems_48k = _resample_44k1_to_48k_fallback_safe(
                mono_44k_t,
                target_len_48k=target_len_48k,
                prefer_torch=bool(mono_44k_t.is_cuda),
            )
            mono_44k_t = None
        else:
            model.to(resolved_device)
            model.eval()
            with torch.inference_mode(), amp_ctx:
                separated = apply_model(
                    model,
                    wav_t,
                    shifts=resolved_shifts,
                    split=True,
                    overlap=resolved_overlap,
                    progress=False,
                    device=resolved_device,
                )[0]
            with torch.inference_mode():
                mono_44k_t = separated.to(dtype=torch.float32).mean(dim=1)[order_idx]
            separated = None
            stems_48k = _resample_44k1_to_48k_fallback_safe(
                mono_44k_t,
                target_len_48k=target_len_48k,
                prefer_torch=bool(mono_44k_t.is_cuda),
            )
            mono_44k_t = None
        wav_t = None
    finally:
        wav_t = None
        wav_fp16 = None
        wav_fp32 = None
        wav_dev = None
        separated = None
        separated_fb = None
        mono_44k_t = None
        if offload_to_cpu:
            cached_fp16 = None
            fp16_model = None
            if fp16_key is not None:
                _HTDEMUCS_FP16_CACHE.pop(fp16_key, None)
            model.to("cpu")
            if is_cuda:
                torch.cuda.empty_cache()

    return stems_48k


def separate_file_5ch_48k(
    path: Path,
    *,
    device: str = "auto",
    torch_home: Path | None = None,
    timeout_sec: float = 60.0,
    max_duration_sec: float | None = None,
    model_name: str = DEFAULT_DEMUCS_MODEL,
    shifts: int | None = None,
    overlap: float = 0.25,
    chunk_batch_size: int | None = None,
) -> np.ndarray:
    """Decode mix (48 kHz mono) + genuine stereo (44.1 kHz) and return (5, S) float32 in STEM_ORDER."""
    mix = decode_file_mono_48k(path, timeout_sec=timeout_sec, max_duration_sec=max_duration_sec)
    stereo = decode_file_stereo_44k1(path, timeout_sec=timeout_sec, max_duration_sec=max_duration_sec)
    stems = separate_stereo_44k1_to_4stems_48k(
        stereo,
        target_len_48k=mix.shape[0],
        device=device,
        torch_home=torch_home,
        offload_to_cpu=True,
        model_name=model_name,
        shifts=shifts,
        overlap=overlap,
        chunk_batch_size=chunk_batch_size,
    )
    return np.vstack([mix[None, :], stems]).astype(np.float32, copy=False)
