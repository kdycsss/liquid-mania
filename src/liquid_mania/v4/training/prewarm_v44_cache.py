"""Crash-safe multi-process pre-warmer for Liquid-Mania v4.4 Stage-1, Audio-SSM, and 3-Band Drum caches.

Decodes each unique song's 5-channel stems (``rate=1.0``) **EXACTLY ONCE** across ``N`` worker
processes (pinning ``OMP/MKL/OPENBLAS/NUMEXPR/torch`` threads to 1 and ``stage1_max_workers=1``)
and atomically writes:
  1. Stage-1 ``429D`` ``u8z`` cache (``<cache_dir>/stage1/{sha}_r100_{cfg_hash}.npz``)
  2. ``ssm_v4_4`` ``.npz`` cache (``<cache_dir>/ssm_v4_4/{sha}_{g_hash}[_sf]_v44.npz``) for all unique
     chart BeatGrids sharing that song (reusing a single 100 Hz STFT per song)
  3. ``drums_3band_v44`` ``.npz`` cache (``<cache_dir>/aligned_ssm/drums_3band_v44/{sha}.npz``) for
     instant GRPO & validation rollout reuse

Already-cached files are skipped cleanly by default (idempotent ``--resume`` behavior).

Example (Blackwell G4 48-vCPU):
    python -m liquid_mania.v4.training.prewarm_v44_cache \\
        --config configs/v4/train_v4_4_sft.yaml --workers 36

Zero ``ncps``, ``beat_this``, ``torchaudio``, or legacy ``liquid_mania.{protocol,data,training}`` imports.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
import contextlib
import math
import os
from pathlib import Path
import time
from typing import Any, Literal

import numpy as np
import yaml

from liquid_mania.v4.audio_ssm import extract_shared_100hz_features
from liquid_mania.v4.dataset.audio_loader import AudioLoader
from liquid_mania.v4.eval._corpus_io import (
    configure_off_c_temp,
    load_beat_grids_for_charts,
    load_structure_for_audio,
)
from liquid_mania.v4.eval.diagnostics import compute_drums_3band_100hz
from liquid_mania.v4.model.cochlear_async import (
    CochlearFrontendConfig,
    extract_cochlear_events,
    frontend_cfg_hash,
)
from liquid_mania.v4.model.liquid_v4_net import V4ModelConfig
from liquid_mania.v4.timing.interface import BeatGrid
from liquid_mania.v4.training.dataset import (
    Stage1FeatureCache,
    V4ChartMeta,
    compute_audio_ssm_v44,
    load_v4_rc_corpus_metadata,
    save_drums_3band_v44_npz,
    save_v44_ssm_npz,
)

# Per-worker process state initialized once via ProcessPoolExecutor(initializer=...)
_WORKER_STATE: dict[str, Any] = {}


_THREAD_ENV_KEYS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def _pin_worker_single_thread() -> None:
    """Prevent BLAS/OpenMP/PyTorch intra-op thread oversubscription inside pre-warm worker processes."""
    for env_key in _THREAD_ENV_KEYS:
        os.environ[env_key] = "1"
    try:
        import torch

        torch.set_num_threads(1)
    except Exception:
        pass


@contextlib.contextmanager
def _scoped_single_thread() -> Iterator[None]:
    """Temporarily pin BLAS/OpenMP/PyTorch threads to 1 and restore caller settings on exit."""
    saved_env = {k: os.environ.get(k) for k in _THREAD_ENV_KEYS}
    saved_torch_threads: int | None = None
    try:
        import torch

        saved_torch_threads = int(torch.get_num_threads())
    except Exception:
        saved_torch_threads = None
    _pin_worker_single_thread()
    try:
        yield
    finally:
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        if saved_torch_threads is not None:
            try:
                import torch

                torch.set_num_threads(saved_torch_threads)
            except Exception:
                pass


def _init_prewarm_worker(
    *,
    audio_mode: Literal["local_ref", "webdataset"],
    canonical_dir: str | None,
    lazer_dir: str | None,
    webdataset_dir: str | None,
    demucs_dir: str | None,
    structure_dir: str | None,
    cache_dir: str,
    cache_max_gb: float,
    storage_mode: Literal["fp16", "u8", "u8z"],
    frontend_cfg: CochlearFrontendConfig,
    uses_structure: bool,
    write_ssm_v44: bool,
    write_drums_3band: bool,
    overwrite: bool,
) -> None:
    _pin_worker_single_thread()
    cache_p = Path(cache_dir)
    audio_loader = AudioLoader(
        mode=audio_mode,
        canonical_dir=Path(canonical_dir) if (audio_mode == "local_ref" and canonical_dir) else None,
        lazer_dir=Path(lazer_dir) if lazer_dir else None,
        webdataset_dir=Path(webdataset_dir) if webdataset_dir else None,
        demucs_dir=Path(demucs_dir) if demucs_dir else None,
    )
    stage1_cache = Stage1FeatureCache(
        cache_p,
        max_gb=cache_max_gb,
        check_interval_writes=256,
        storage_mode=storage_mode,
    )
    ssm_v44_dir = cache_p / "ssm_v4_4"
    drums_3band_dir = cache_p / "aligned_ssm" / "drums_3band_v44"
    if write_ssm_v44:
        ssm_v44_dir.mkdir(parents=True, exist_ok=True)
    if write_drums_3band:
        drums_3band_dir.mkdir(parents=True, exist_ok=True)
    _WORKER_STATE.clear()
    _WORKER_STATE.update(
        {
            "audio_loader": audio_loader,
            "stage1_cache": stage1_cache,
            "frontend_cfg": frontend_cfg,
            "cfg_hash": frontend_cfg_hash(frontend_cfg),
            "structure_dir": Path(structure_dir) if structure_dir else None,
            "uses_structure": bool(uses_structure),
            "ssm_v44_dir": ssm_v44_dir,
            "drums_3band_dir": drums_3band_dir,
            "write_ssm_v44": bool(write_ssm_v44),
            "write_drums_3band": bool(write_drums_3band),
            "overwrite": bool(overwrite),
        }
    )


def _process_one_song_impl(
    sha: str,
    grid_specs: Sequence[tuple[str, BeatGrid]],
    *,
    audio_loader: Any,
    stage1_cache: Stage1FeatureCache,
    frontend_cfg: CochlearFrontendConfig,
    cfg_hash: str,
    structure_dir: Path | None,
    uses_structure: bool,
    ssm_v44_dir: Path,
    drums_3band_dir: Path,
    write_ssm_v44: bool,
    write_drums_3band: bool,
    overwrite: bool,
) -> dict[str, Any]:
    """Decode one unique song ONCE (rate=1.0) and write all missing Stage-1, SSM v4.4, and 3-band drum caches."""
    sha_l = sha.lower()
    is_d1 = frontend_cfg.demucs_variant == "D1"
    s1_path = stage1_cache._entry_path(sha_l, 100, cfg_hash)
    need_s1 = overwrite or (not s1_path.is_file())

    sf_raw = load_structure_for_audio(structure_dir, sha_l) if uses_structure else None

    missing_ssm: list[tuple[Path, BeatGrid]] = []
    if write_ssm_v44:
        seen_paths: set[Path] = set()
        for g_hash, grid in grid_specs:
            ssm_key = f"{g_hash}_sf_v44" if sf_raw is not None else f"{g_hash}_v44"
            ssm_path = ssm_v44_dir / f"{sha_l}_{ssm_key}.npz"
            if ssm_path in seen_paths:
                continue
            seen_paths.add(ssm_path)
            if overwrite or (not ssm_path.is_file()):
                missing_ssm.append((ssm_path, grid))

    d3_path = drums_3band_dir / f"{sha_l}.npz"
    need_d3 = is_d1 and write_drums_3band and (overwrite or (not d3_path.is_file()))

    if (not need_s1) and (not missing_ssm) and (not need_d3):
        return {
            "sha": sha_l,
            "status": "skipped",
            "stage1_written": 0,
            "ssm_written": 0,
            "d3_written": 0,
            "bytes_written": 0,
            "error": None,
        }

    bytes_written = 0
    s1_written = 0
    ssm_written = 0
    d3_written = 0

    try:
        # Decode 5ch (or mono for D0) EXACTLY ONCE for all 3 cache targets!
        wav = audio_loader.load_5ch_48k(sha_l) if is_d1 else audio_loader.load_mono_48k(sha_l)

        if need_s1:
            out = extract_cochlear_events(wav, frontend_cfg, max_workers=1)
            saved = stage1_cache.save(
                sha_l,
                100,
                cfg_hash,
                out.times_ms,
                out.acoustic_u,
                out.duration_ms,
                overwrite=overwrite,
            )
            if saved:
                s1_written = 1
                try:
                    bytes_written += s1_path.stat().st_size
                except OSError:
                    pass

        mix = (
            np.ascontiguousarray(wav[0], dtype=np.float32)
            if (wav.ndim == 2 and wav.shape[0] >= 1)
            else np.ascontiguousarray(wav, dtype=np.float32)
        )
        drums_wav = (
            np.ascontiguousarray(wav[1], dtype=np.float32)
            if (is_d1 and wav.ndim == 2 and wav.shape[0] >= 2)
            else None
        )

        spec: Any = None
        if missing_ssm:
            spec = extract_shared_100hz_features(mix, sample_rate=frontend_cfg.sample_rate)
            for ssm_path, grid in missing_ssm:
                ssm = compute_audio_ssm_v44(
                    mix,
                    grid,
                    sample_rate=frontend_cfg.sample_rate,
                    spectral=spec,
                    structure=sf_raw,
                    drums_waveform=drums_wav,
                )
                save_v44_ssm_npz(ssm_path, ssm)
                ssm_written += 1
                try:
                    bytes_written += ssm_path.stat().st_size
                except OSError:
                    pass

        if need_d3 and drums_wav is not None:
            hop_100 = max(1, int(round(0.010 * frontend_cfg.sample_rate)))
            n_frames = (
                int(spec.times_ms.shape[0])
                if spec is not None
                else (0 if int(mix.size) == 0 else (1 + int(mix.size) // hop_100))
            )
            d3 = compute_drums_3band_100hz(
                drums_wav,
                sample_rate=frontend_cfg.sample_rate,
                n_frames=n_frames,
            )
            save_drums_3band_v44_npz(d3_path, d3)
            d3_written = 1
            try:
                bytes_written += d3_path.stat().st_size
            except OSError:
                pass

        return {
            "sha": sha_l,
            "status": "computed",
            "stage1_written": s1_written,
            "ssm_written": ssm_written,
            "d3_written": d3_written,
            "bytes_written": bytes_written,
            "error": None,
        }
    except Exception as exc:
        return {
            "sha": sha_l,
            "status": "failed",
            "stage1_written": s1_written,
            "ssm_written": ssm_written,
            "d3_written": d3_written,
            "bytes_written": bytes_written,
            "error": f"{type(exc).__name__}: {exc}",
        }


def _worker_process_song(task: tuple[str, list[tuple[str, BeatGrid]]]) -> dict[str, Any]:
    sha, grid_specs = task
    st = _WORKER_STATE
    return _process_one_song_impl(
        sha,
        grid_specs,
        audio_loader=st["audio_loader"],
        stage1_cache=st["stage1_cache"],
        frontend_cfg=st["frontend_cfg"],
        cfg_hash=st["cfg_hash"],
        structure_dir=st["structure_dir"],
        uses_structure=st["uses_structure"],
        ssm_v44_dir=st["ssm_v44_dir"],
        drums_3band_dir=st["drums_3band_dir"],
        write_ssm_v44=st["write_ssm_v44"],
        write_drums_3band=st["write_drums_3band"],
        overwrite=st["overwrite"],
    )


def _dir_size_bytes(root: Path) -> int:
    total = 0
    if not root.exists():
        return 0
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            if fn.endswith(".npz"):
                try:
                    total += os.stat(os.path.join(dirpath, fn)).st_size
                except OSError:
                    continue
    return total


def _format_eta(seconds: float) -> str:
    if not math.isfinite(seconds) or seconds < 0.0:
        return "--:--"
    sec = int(round(seconds))
    mins, rem = divmod(sec, 60)
    hrs, mins = divmod(mins, 60)
    if hrs > 0:
        return f"{hrs:d}h{mins:02d}m{rem:02d}s"
    return f"{mins:02d}m{rem:02d}s"


def prewarm_v44_cache(
    *,
    meta_rows: Sequence[V4ChartMeta],
    grids: Mapping[str, BeatGrid],
    model_config: V4ModelConfig,
    cache_dir: Path | str,
    audio_loader: Any | None = None,
    audio_mode: Literal["local_ref", "webdataset"] = "webdataset",
    canonical_dir: Path | str | None = None,
    lazer_dir: Path | str | None = None,
    webdataset_dir: Path | str | None = None,
    demucs_dir: Path | str | None = None,
    structure_dir: Path | str | None = None,
    cache_max_gb: float = 180.0,
    storage_mode: Literal["fp16", "u8", "u8z"] = "u8z",
    workers: int = 36,
    overwrite: bool = False,
    limit_songs: int = 0,
    log_every: int = 50,
) -> dict[str, Any]:
    """Pre-warm Stage-1 (rate=1.0), ``ssm_v4_4``, and ``drums_3band_v44`` caches for unique songs.

    When ``audio_loader`` is passed explicitly (e.g. an in-memory test double) or ``workers <= 1``,
    runs in-process; otherwise distributes unique songs across ``workers`` isolated worker processes.
    """
    cache_p = Path(cache_dir)
    cache_p.mkdir(parents=True, exist_ok=True)
    frontend_cfg = model_config.to_frontend_config()
    cfg_hash = frontend_cfg_hash(frontend_cfg)
    is_d1 = model_config.demucs_variant == "D1"
    is_v44 = str(model_config.frontend_version) == "v4.4"
    uses_structure = str(model_config.frontend_version) in ("v4.3", "v4.4")
    write_ssm_v44 = is_v44 or (getattr(model_config, "ssm_version", None) == "v4.4")
    write_drums_3band = is_d1 and write_ssm_v44

    # Build temporary loader on main process to check availability when audio_loader isn't injected
    probe_loader = audio_loader
    if probe_loader is None:
        if is_d1 and demucs_dir is None:
            raise ValueError("D1 requires --demucs-dir (or data.demucs_dir in config)")
        probe_loader = AudioLoader(
            mode=audio_mode,
            canonical_dir=Path(canonical_dir) if (audio_mode == "local_ref" and canonical_dir) else None,
            lazer_dir=Path(lazer_dir) if lazer_dir else None,
            webdataset_dir=Path(webdataset_dir) if webdataset_dir else None,
            demucs_dir=Path(demucs_dir) if demucs_dir else None,
        )

    # Group deduplicated BeatGrids by unique audio_sha256
    song_grids: dict[str, dict[str, BeatGrid]] = defaultdict(dict)
    n_charts_eligible = 0
    for m in meta_rows:
        sha_l = m.audio_sha256.lower()
        if not probe_loader.has_audio(sha_l):
            continue
        if is_d1 and not probe_loader.has_demucs(sha_l):
            continue
        bg = grids.get(m.chart_id)
        if bg is None:
            continue
        n_charts_eligible += 1
        g_hash = bg.base_beat_grid_hash()
        song_grids[sha_l].setdefault(g_hash, bg)

    tasks: list[tuple[str, list[tuple[str, BeatGrid]]]] = [
        (sha, list(gmap.items())) for sha, gmap in sorted(song_grids.items())
    ]
    if int(limit_songs) > 0:
        tasks = tasks[: int(limit_songs)]

    n_songs = len(tasks)
    ssm_v44_dir = cache_p / "ssm_v4_4"
    drums_3band_dir = cache_p / "aligned_ssm" / "drums_3band_v44"
    if write_ssm_v44:
        ssm_v44_dir.mkdir(parents=True, exist_ok=True)
    if write_drums_3band:
        drums_3band_dir.mkdir(parents=True, exist_ok=True)

    initial_disk_bytes = _dir_size_bytes(cache_p)
    eff_workers = 1 if (audio_loader is not None or n_songs <= 1) else max(1, int(workers))
    print(
        f"[prewarm-v44] songs={n_songs} (charts={n_charts_eligible}) | cfg_hash={cfg_hash} | "
        f"mode={storage_mode} | workers={eff_workers} | cache_dir={cache_p} | "
        f"initial_disk={initial_disk_bytes / (1024.0**3):.2f} GB",
        flush=True,
    )

    t0 = time.perf_counter()
    done = 0
    computed = 0
    skipped = 0
    failed = 0
    stage1_written = 0
    ssm_written = 0
    d3_written = 0
    bytes_written = 0
    failures: list[dict[str, str]] = []
    log_step = max(1, int(log_every))

    def _consume(res: dict[str, Any]) -> None:
        nonlocal done, computed, skipped, failed, stage1_written, ssm_written, d3_written, bytes_written
        done += 1
        st = res["status"]
        if st == "computed":
            computed += 1
        elif st == "skipped":
            skipped += 1
        else:
            failed += 1
            if len(failures) < 50:
                failures.append({"sha": str(res["sha"]), "error": str(res["error"])})
        stage1_written += int(res["stage1_written"])
        ssm_written += int(res["ssm_written"])
        d3_written += int(res["d3_written"])
        bytes_written += int(res["bytes_written"])

        if done % log_step == 0 or done == n_songs:
            dt = max(1e-6, time.perf_counter() - t0)
            rate = float(done) / dt
            eta = float(n_songs - done) / max(rate, 1e-6)
            disk_gb = float(initial_disk_bytes + bytes_written) / (1024.0**3)
            print(
                f"[prewarm-v44] {done}/{n_songs} | computed={computed} skipped={skipped} failed={failed} | "
                f"{rate:.2f} songs/s | ETA={_format_eta(eta)} | disk={disk_gb:.2f} GB",
                flush=True,
            )

    if eff_workers <= 1:
        with _scoped_single_thread():
            stage1_cache = Stage1FeatureCache(
                cache_p,
                max_gb=cache_max_gb,
                check_interval_writes=256,
                storage_mode=storage_mode,
            )
            struct_p = Path(structure_dir) if structure_dir is not None else None
            for sha, grid_specs in tasks:
                _consume(
                    _process_one_song_impl(
                        sha,
                        grid_specs,
                        audio_loader=probe_loader,
                        stage1_cache=stage1_cache,
                        frontend_cfg=frontend_cfg,
                        cfg_hash=cfg_hash,
                        structure_dir=struct_p,
                        uses_structure=uses_structure,
                        ssm_v44_dir=ssm_v44_dir,
                        drums_3band_dir=drums_3band_dir,
                        write_ssm_v44=write_ssm_v44,
                        write_drums_3band=write_drums_3band,
                        overwrite=overwrite,
                    )
                )
    else:
        init_kwargs = {
            "audio_mode": audio_mode,
            "canonical_dir": str(canonical_dir) if canonical_dir is not None else None,
            "lazer_dir": str(lazer_dir) if lazer_dir is not None else None,
            "webdataset_dir": str(webdataset_dir) if webdataset_dir is not None else None,
            "demucs_dir": str(demucs_dir) if demucs_dir is not None else None,
            "structure_dir": str(structure_dir) if structure_dir is not None else None,
            "cache_dir": str(cache_p),
            "cache_max_gb": float(cache_max_gb),
            "storage_mode": storage_mode,
            "frontend_cfg": frontend_cfg,
            "uses_structure": uses_structure,
            "write_ssm_v44": write_ssm_v44,
            "write_drums_3band": write_drums_3band,
            "overwrite": overwrite,
        }
        # Wrapper avoids non-keyword initargs ordering drift across platforms
        with ProcessPoolExecutor(
            max_workers=eff_workers,
            initializer=_init_prewarm_worker_packed,
            initargs=(init_kwargs,),
        ) as pool:
            futs = [pool.submit(_worker_process_song, t) for t in tasks]
            for fut in as_completed(futs):
                _consume(fut.result())

    elapsed = time.perf_counter() - t0
    final_disk_bytes = _dir_size_bytes(cache_p)
    return {
        "cfg_hash": cfg_hash,
        "storage_mode": storage_mode,
        "cache_dir": str(cache_p),
        "total_songs": n_songs,
        "total_charts": n_charts_eligible,
        "computed": computed,
        "skipped": skipped,
        "failed": failed,
        "stage1_written": stage1_written,
        "ssm_written": ssm_written,
        "d3_written": d3_written,
        "bytes_written": bytes_written,
        "disk_gb": round(final_disk_bytes / (1024.0**3), 4),
        "elapsed_sec": round(elapsed, 3),
        "songs_per_sec": round(float(n_songs) / max(elapsed, 1e-6), 3),
        "failures": failures,
    }


def _init_prewarm_worker_packed(kwargs: dict[str, Any]) -> None:
    _init_prewarm_worker(**kwargs)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Crash-safe multi-process pre-warmer for Liquid-Mania v4.4 Stage-1, SSM v4.4, and 3-band drum caches"
    )
    parser.add_argument("--config", type=str, required=True, help="Path to SFT YAML config (e.g. configs/v4/train_v4_4_sft.yaml)")
    parser.add_argument(
        "--workers",
        type=int,
        default=min(36, max(1, (os.cpu_count() or 4) - 2)),
        help="Number of parallel worker processes (default: min(36, cpu_count-2))",
    )
    parser.add_argument(
        "--audio-mode",
        type=str,
        choices=("webdataset", "local_ref"),
        default="webdataset",
        help="AudioLoader mode",
    )
    parser.add_argument("--lazer-dir", type=str, default=None, help="osu!lazer files dir (local_ref mode)")
    parser.add_argument("--canonical-dir", type=str, default=None, help="Override data.canonical_dir")
    parser.add_argument("--webdataset-dir", type=str, default=None, help="Override data.webdataset_dir")
    parser.add_argument("--demucs-dir", type=str, default=None, help="Override data.demucs_dir")
    parser.add_argument("--structure-dir", type=str, default=None, help="Override data.structure_dir")
    parser.add_argument("--sidecar-name", type=str, default=None, help="Override data.sidecar_name")
    parser.add_argument("--cache-dir", type=str, default=None, help="Target cache dir (default: <out_dir>/cache_v4_stage1)")
    parser.add_argument("--cache-max-gb", type=float, default=None, help="Stage-1 cache cap in GB")
    parser.add_argument(
        "--storage-mode",
        type=str,
        choices=("fp16", "u8", "u8z"),
        default=None,
        help="Stage-1 storage mode override (default: data.cache_storage_mode or 'u8z')",
    )
    parser.add_argument("--splits", type=str, default="train,val", help="Comma-separated splits to prewarm (default: train,val)")
    parser.add_argument("--subset", type=str, default=None, help="Optional subset parquet path")
    parser.add_argument("--limit-songs", type=int, default=0, help="Optional max unique songs to process (0 = all)")
    parser.add_argument("--log-every", type=int, default=50, help="Log throughput every N songs")
    parser.add_argument("--overwrite", action="store_true", help="Recompute and overwrite existing cache entries")
    return parser


def run_prewarm_cli(args: argparse.Namespace) -> dict[str, Any]:
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected YAML mapping in {args.config}")
    model_dict = dict(cfg.get("model", {}))
    train_cfg = dict(cfg.get("training", {}))
    data_cfg = dict(cfg.get("data", {}))
    if "emit_drop_prob" not in model_dict and "p_emit_drop" in train_cfg:
        model_dict["emit_drop_prob"] = float(train_cfg["p_emit_drop"])
    if "ssm_bar_drop_prob" not in model_dict and "ssm_bar_drop_prob" in train_cfg:
        model_dict["ssm_bar_drop_prob"] = float(train_cfg["ssm_bar_drop_prob"])
    model_cfg = V4ModelConfig(**model_dict)
    is_v44 = str(model_cfg.frontend_version) == "v4.4"
    is_v43_or_v44 = str(model_cfg.frontend_version) in ("v4.3", "v4.4")

    eff_canonical_dir = args.canonical_dir or data_cfg.get("canonical_dir")
    if not eff_canonical_dir:
        raise ValueError("canonical_dir is required via --canonical-dir or data.canonical_dir")
    canonical_dir = Path(str(eff_canonical_dir))
    eff_webdataset_dir = args.webdataset_dir or data_cfg.get("webdataset_dir")
    eff_demucs_dir = args.demucs_dir or data_cfg.get("demucs_dir")
    if model_cfg.demucs_variant == "D1" and not eff_demucs_dir:
        raise ValueError("D1 requires --demucs-dir (or data.demucs_dir in config)")
    eff_structure_dir = args.structure_dir or data_cfg.get("structure_dir")
    eff_out_dir = train_cfg.get("out_dir")
    cache_dir = (
        Path(args.cache_dir)
        if args.cache_dir
        else (Path(str(eff_out_dir)) / "cache_v4_stage1" if eff_out_dir else None)
    )
    if cache_dir is None:
        raise ValueError("cache_dir is required via --cache-dir or training.out_dir")
    cache_dir.mkdir(parents=True, exist_ok=True)
    configure_off_c_temp(canonical_dir=canonical_dir, temp_dir=cache_dir / "_tmp")

    cache_max_gb = (
        float(args.cache_max_gb)
        if args.cache_max_gb is not None
        else float(data_cfg.get("cache_max_gb", 180.0))
    )
    storage_mode: Literal["fp16", "u8", "u8z"] = str(
        args.storage_mode or data_cfg.get("cache_storage_mode", "u8z")
    )  # type: ignore[assignment]

    eff_sidecar = args.sidecar_name or data_cfg.get("sidecar_name")
    if eff_sidecar is None:
        if is_v44 and (canonical_dir / "sidecar_v4_4.parquet").is_file():
            eff_sidecar = "sidecar_v4_4.parquet"
        elif is_v43_or_v44 and (canonical_dir / "sidecar_v4_3.parquet").is_file():
            eff_sidecar = "sidecar_v4_3.parquet"

    splits = tuple(s.strip() for s in str(args.splits).split(",") if s.strip())
    max_sunny_sr = float(data_cfg.get("max_sunny_sr", 11.5 if is_v44 else 9.5))
    all_meta = load_v4_rc_corpus_metadata(
        canonical_dir,
        splits=splits,
        subset_path=Path(args.subset) if args.subset else None,
        min_sunny_sr=float(data_cfg.get("min_sunny_sr", 3.0)),
        max_sunny_sr=max_sunny_sr,
        min_note_count=int(data_cfg.get("min_note_count", 100)),
        max_grouped_rows=int(data_cfg.get("max_grouped_rows", 8000)),
        drop_packs_all=data_cfg.get("drop_packs_all"),
        drop_packs_le_epsilon=data_cfg.get("drop_packs_le_epsilon"),
        drop_packs_lt_epsilon=data_cfg.get("drop_packs_lt_epsilon"),
        sidecar_filename=str(eff_sidecar) if eff_sidecar else None,
    )
    needed_ids = {m.chart_id for m in all_meta}
    grids = load_beat_grids_for_charts(canonical_dir, needed_ids)

    return prewarm_v44_cache(
        meta_rows=all_meta,
        grids=grids,
        model_config=model_cfg,
        cache_dir=cache_dir,
        audio_mode=args.audio_mode,
        canonical_dir=canonical_dir,
        lazer_dir=Path(args.lazer_dir) if args.lazer_dir else None,
        webdataset_dir=Path(str(eff_webdataset_dir)) if eff_webdataset_dir else None,
        demucs_dir=Path(str(eff_demucs_dir)) if eff_demucs_dir else None,
        structure_dir=Path(str(eff_structure_dir)) if eff_structure_dir else None,
        cache_max_gb=cache_max_gb,
        storage_mode=storage_mode,
        workers=int(args.workers),
        overwrite=bool(args.overwrite),
        limit_songs=int(args.limit_songs),
        log_every=int(args.log_every),
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    rep = run_prewarm_cli(args)
    if int(rep.get("failed", 0)) > 0:
        print(f"[prewarm-v44] Completed with {rep['failed']} failed songs (first few: {rep['failures'][:5]})", flush=True)
    return 0


__all__ = [
    "build_arg_parser",
    "main",
    "prewarm_v44_cache",
    "run_prewarm_cli",
]


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
