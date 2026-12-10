"""Stateless canonical 48 kHz mono / 44.1 kHz stereo AudioLoader and shared D1 Demucs helpers.

Zero module-level torch, torchaudio, demucs, huggingface_hub, ncps, or beat_this imports.
Lazy torch/demucs imports occur strictly inside separate_stereo_44k1_to_4stems_48k / separate_file_5ch_48k.
"""

from __future__ import annotations

import contextlib
import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Literal

import numpy as np
import pyarrow.parquet as pq
from scipy.signal import resample_poly

from liquid_mania.v4.dataset.schema import STEM_ORDER

_HTDEMUCS_CACHE: dict[tuple[str, str], Any] = {}
DEFAULT_DEMUCS_MODEL: str = "htdemucs"
V44_DEMUCS_MODEL: str = "htdemucs_ft"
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
    if not _HTDEMUCS_CACHE:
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
) -> np.ndarray:
    """Single source of truth for genuine-stereo Demucs 4-stem separation -> (4, S) 48 kHz float32.

    Supports both ``"htdemucs"`` (default, ``shifts=0`` for backward compatibility) and
    v4.4 ``"htdemucs_ft"`` (defaults to ``shifts=1`` when ``shifts is None``), caching
    loaded models independently by ``(torch_home, model_name)``.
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

    resolved_device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else str(device)
    cache_key = (str(resolved_home.resolve()), resolved_model)
    model = _HTDEMUCS_CACHE.get(cache_key)
    if model is None:
        model = get_model(resolved_model)
        _HTDEMUCS_CACHE[cache_key] = model

    if resolved_device.startswith("cuda") and torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(resolved_device)
        amp_dtype = torch.bfloat16 if major >= 8 else torch.float16
        amp_ctx: Any = torch.autocast(device_type="cuda", dtype=amp_dtype)
    else:
        amp_ctx = contextlib.nullcontext()

    try:
        model.to(resolved_device)
        model.eval()
        wav_t = torch.from_numpy(np.ascontiguousarray(arr)).unsqueeze(0)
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
        sep_np = separated.detach().to(device="cpu", dtype=torch.float32).numpy()
    finally:
        if offload_to_cpu:
            model.to("cpu")
            if resolved_device.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()

    sources = list(getattr(model, "sources", ("drums", "bass", "other", "vocals")))
    reordered: list[np.ndarray] = []
    for stem_name in STEM_ORDER[1:]:
        idx = sources.index(stem_name)
        mono_44k = sep_np[idx].mean(axis=0)
        mono_48k = resample_poly(mono_44k, 160, 147).astype(np.float32, copy=False)
        if target_len_48k is not None:
            mono_48k = _align_1d(mono_48k, int(target_len_48k))
        reordered.append(mono_48k)

    return np.stack(reordered, axis=0).astype(np.float32, copy=False)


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
    )
    return np.vstack([mix[None, :], stems]).astype(np.float32, copy=False)
