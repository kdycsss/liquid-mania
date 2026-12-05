"""Wave-2 Step-1 audio_sidecar_v4.parquet builder & shared salience/ssm cache warmer.

Partitions work strictly by audio_sha256 (1 audio decode per song, zero Windows multi-worker
WinError 32 cache races), populates BOTH salience/<sha>.npz and ssm/<sha>_<grid_hash>.npz
from a single SharedSpectralFeatures pass, computes deterministic per-chart pr_corr &
is_pitch_relevant (|pr_corr| >= 0.35) without running sunny_rebirth, and atomically writes
<canonical_dir>/audio_sidecar_v4.parquet.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from pathlib import Path
import threading
from typing import Any, Literal, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from liquid_mania.v4.audio_ssm import compute_audio_ssm, extract_shared_100hz_features
from liquid_mania.v4.dataset.audio_loader import AudioLoader
from liquid_mania.v4.eval._corpus_io import (
    ELIGIBLE_RC_MODES,
    RC_MAX_SUNNY_SR,
    RC_MIN_SUNNY_SR,
    CorpusChartMetaRow,
    FeatureCache,
    configure_off_c_temp,
    load_beat_grids_for_charts,
    load_corpus_metadata,
    load_eval_charts,
)
from liquid_mania.v4.eval.audio_salience import compute_audio_salience
from liquid_mania.v4.eval.diagnostics import compute_pr_corr_from_chart_and_salience
from liquid_mania.v4.eval.schema import EvalChart

PR_RELEVANT_THRESHOLD: float = 0.35

_WORKER_LOADER: AudioLoader | None = None
_WORKER_CACHE: FeatureCache | None = None


def audio_sidecar_pa_schema() -> pa.Schema:
    """Exact PyArrow schema for Wave-2 audio_sidecar_v4.parquet."""
    return pa.schema(
        [
            pa.field("chart_id", pa.string(), nullable=False),
            pa.field("pr_corr", pa.float32(), nullable=False),
            pa.field("is_pitch_relevant", pa.bool_(), nullable=False),
        ]
    )


def _init_worker(
    audio_mode: Literal["local_ref", "webdataset"],
    canonical_dir_str: str | None,
    temp_root_str: str | None,
    lazer_dir_str: str | None,
    webdataset_dir_str: str | None,
    cache_dir_str: str | None,
) -> None:
    global _WORKER_LOADER, _WORKER_CACHE
    cdir = Path(canonical_dir_str) if canonical_dir_str else None
    troot = Path(temp_root_str) if temp_root_str else cdir
    configure_off_c_temp(troot)
    _WORKER_LOADER = AudioLoader(
        mode=audio_mode,
        canonical_dir=cdir,
        lazer_dir=Path(lazer_dir_str) if lazer_dir_str else None,
        webdataset_dir=Path(webdataset_dir_str) if webdataset_dir_str else None,
    )
    _WORKER_CACHE = FeatureCache(Path(cache_dir_str) if cache_dir_str else None)


def _process_song_group(
    audio_sha256: str,
    charts_payload: list[tuple[str, EvalChart]],
    loader: AudioLoader,
    cache: FeatureCache,
) -> list[tuple[str, float, bool]]:
    """Decode song at most once, warm salience & all chart beat-grid SSMs, return per-chart PR."""
    sha = audio_sha256.lower()
    sal = cache.load_salience(sha)
    unique_grids = {c.beat_grid.base_beat_grid_hash(): c.beat_grid for _, c in charts_payload}
    missing_ssm_hashes = [gh for gh in unique_grids if cache.load_ssm(sha, gh) is None]

    if sal is None or missing_ssm_hashes:
        wav = loader.load_mono_48k(sha)
        spec = extract_shared_100hz_features(wav, sample_rate=48000)
        if sal is None:
            sal = compute_audio_salience(None, sample_rate=48000, spectral=spec)
            cache.save_salience(sha, sal)
        for gh in missing_ssm_hashes:
            ssm = compute_audio_ssm(wav, unique_grids[gh], sample_rate=48000, spectral=spec)
            cache.save_ssm(sha, gh, ssm)

    assert sal is not None
    results: list[tuple[str, float, bool]] = []
    for cid, chart in charts_payload:
        pr = float(compute_pr_corr_from_chart_and_salience(chart, sal))
        results.append((cid, pr, abs(pr) >= PR_RELEVANT_THRESHOLD))
    return results


def _worker_task(task: tuple[str, list[tuple[str, EvalChart]]]) -> list[tuple[str, float, bool]]:
    assert _WORKER_LOADER is not None and _WORKER_CACHE is not None
    sha, payload = task
    return _process_song_group(sha, payload, _WORKER_LOADER, _WORKER_CACHE)


def build_audio_sidecar(
    *,
    canonical_dir: Path,
    audio_mode: Literal["local_ref", "webdataset"] = "local_ref",
    lazer_dir: Path | None = None,
    webdataset_dir: Path | None = None,
    splits: Sequence[str] = ("train", "val"),
    workers: int = 4,
    salience_cache_dir: Path | None = None,
    all_modes: bool = False,
    show_progress: bool = False,
) -> Path:
    """Build <canonical_dir>/audio_sidecar_v4.parquet and warm salience/ + ssm/ caches."""
    cdir = Path(canonical_dir)
    configure_off_c_temp(cdir)

    # Load metadata for requested splits; filter to PURE_RC/DECO_LN non-vibro unless --all-modes
    all_rows = load_corpus_metadata(cdir, splits=splits, require_audio_sidecar=False, rc_only=False)
    selected: list[CorpusChartMetaRow] = []
    for r in all_rows:
        if all_modes:
            selected.append(r)
        elif (
            r.chart_mode_v4 in ELIGIBLE_RC_MODES
            and not r.is_vibro_spam
            and RC_MIN_SUNNY_SR <= float(r.sunny_sr) <= RC_MAX_SUNNY_SR
            and r.dan_tier != "tachyon"
        ):
            selected.append(r)

    needed_ids = {r.chart_id for r in selected}
    grids = load_beat_grids_for_charts(cdir, needed_ids)
    charts_map = load_eval_charts(cdir, selected, grids=grids)

    # Partition strictly by audio_sha256 (1 decode per song, zero Windows cache-write races!)
    by_song: dict[str, list[tuple[str, EvalChart]]] = {}
    for r in selected:
        chart = charts_map.get(r.chart_id)
        if chart is None:
            continue
        by_song.setdefault(r.audio_sha256, []).append((r.chart_id, chart))

    tasks = sorted(by_song.items(), key=lambda item: item[0])
    results: list[tuple[str, float, bool]] = []
    n_workers = max(1, int(workers))

    if n_workers == 1 or len(tasks) <= 1:
        loader = AudioLoader(
            mode=audio_mode,
            canonical_dir=cdir if audio_mode == "local_ref" else None,
            lazer_dir=lazer_dir,
            webdataset_dir=webdataset_dir,
        )
        cache = FeatureCache(salience_cache_dir)
        iterator: Any = tqdm(tasks, desc="build_audio_sidecar", unit="song") if show_progress else tasks
        for sha, payload in iterator:
            results.extend(_process_song_group(sha, payload, loader, cache))
    else:
        with ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_init_worker,
            initargs=(
                audio_mode,
                str(cdir) if audio_mode == "local_ref" else None,
                str(cdir),
                str(lazer_dir) if lazer_dir is not None else None,
                str(webdataset_dir) if webdataset_dir is not None else None,
                str(salience_cache_dir) if salience_cache_dir is not None else None,
            ),
        ) as pool:
            futs = [pool.submit(_worker_task, t) for t in tasks]
            completed_iter: Any = as_completed(futs)
            if show_progress:
                completed_iter = tqdm(completed_iter, total=len(futs), desc="build_audio_sidecar", unit="song")
            for fut in completed_iter:
                results.extend(fut.result())

    results.sort(key=lambda row: row[0])
    table = pa.table(
        {
            "chart_id": [r[0] for r in results],
            "pr_corr": np.array([r[1] for r in results], dtype=np.float32),
            "is_pitch_relevant": np.array([r[2] for r in results], dtype=bool),
        },
        schema=audio_sidecar_pa_schema(),
    )

    out_path = cdir / "audio_sidecar_v4.parquet"
    tmp_path = cdir / f".{out_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        pq.write_table(table, tmp_path, compression="zstd")
        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return out_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build Wave-2 audio_sidecar_v4.parquet and warm shared salience/ & ssm/ caches."
    )
    parser.add_argument("--canonical-dir", type=Path, required=True)
    parser.add_argument("--audio-mode", choices=("local_ref", "webdataset"), default="local_ref")
    parser.add_argument("--lazer-dir", type=Path, default=None)
    parser.add_argument("--webdataset-dir", type=Path, default=None)
    parser.add_argument("--splits", type=str, default="train,val")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--salience-cache-dir", type=Path, default=None)
    parser.add_argument("--all-modes", action="store_true", default=False)
    args = parser.parse_args(list(argv) if argv is not None else None)

    splits = tuple(s.strip() for s in args.splits.split(",") if s.strip())
    out = build_audio_sidecar(
        canonical_dir=args.canonical_dir,
        audio_mode=args.audio_mode,
        lazer_dir=args.lazer_dir,
        webdataset_dir=args.webdataset_dir,
        splits=splits,
        workers=args.workers,
        salience_cache_dir=args.salience_cache_dir,
        all_modes=args.all_modes,
        show_progress=True,
    )
    tbl = pq.read_table(out)
    n_rows = tbl.num_rows
    n_pr = int(np.sum(tbl["is_pitch_relevant"].to_numpy(zero_copy_only=False))) if n_rows > 0 else 0
    print(f"[build_audio_sidecar] wrote {out} ({n_rows} charts, {n_pr} pitch_relevant)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
