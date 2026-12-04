# Track Specification: Wave 1B — Canonical Dataset (`canonical_dataset_20261204`)

> **Track Type**: Feature  
> **Authoritative Module Spec**: [`spec/SPEC-canonical-dataset.md`](../../../spec/SPEC-canonical-dataset.md) (5-round Goldfish-hardened)  
> **Depends On**: None (Wave 1; shares `pyproject.toml` `pyarrow>=15.0` / `scipy>=1.11` and `src/liquid_mania/v4/__init__.py` with `timing_engine_20261204`)

## 1. Overview

Build a model-agnostic, lossless raw audio and 4K beatmap dataset layer from the user's read-only `osu!lazer` library (`F:\osufile` and `F:\osufile\exports\*.osz`) via a strict one-way pipeline (`build_canonical` → `build_sidecar` → `pack_webdataset`) plus a stateless `AudioLoader` (`local_ref` and `webdataset` modes), ensuring zero dataset rebuilds across downstream Wave 2–4 and v4.1 `v4-HB` consumers.

## 2. Functional Requirements

1. **Schemas, Lossless `.osu` v14 Parser/Serializer, Dedup & Holdout Manifest (`schema.py`, `osu_lossless.py`, `dedup.py`, `configs/v4/benchmark_holdout.yaml`)**:
   - Single-source vocabularies (`DAN_TIERS`, `STYLE_TAGS`, `STEM_ORDER`, `SOURCE_TIER_PRIORITY`) and Parquet metadata dataclasses (`CanonicalSongMeta`, `CanonicalChartMeta` with `grouped_rows_1ms`).
   - Slotted `LosslessNote` (resolved `normal_set`/`addition_set` in `1..3`), `LosslessTimingPoint`, `LosslessOsuChart` (exact dataclass round-trip equality with optional `parse_osu_lossless(raw_bytes, *, stats=...)`), legacy `.osu` v3–v9 column defaults, `compute_has_nontrivial_hitsounds`, and pure `torch`-free `sanitize_notes_for_sunny`.
   - Pure-stdlib vendored 4K fingerprinting and Stage A–D pre-clustered leak-proof 3-way splitter (`Stage D <= 16` distinct Stage-A pre-clusters), wide `[0.50, 2.00]` rate regex (`extract_rate_factor`, `_RATE_STRIP_RE`, `_RATE_PAREN_BARE_RE`), Step-3 pinned-holdout sub-cluster collapse, post-Step-3 `cluster_id = min(surviving chart_id)` recomputation + `zero_leak_pass` audit, and `configs/v4/benchmark_holdout.yaml`.
2. **Two-Pass Streaming Canonical Builder & Stateless `AudioLoader` (`build_canonical.py`, `audio_loader.py`, `dataset/__init__.py`)**:
   - Post-parse AI quarantine, `.osz` Zip Slip + `200 MB`/member + `2 GB` total-archive caps, `LazerIndex.exe --temp-dir <scratch_dir>`, bounded streamed `ffmpeg` `48 kHz` audio verification, `bl >= 30.0 ms` (`<= 2000.0 BPM`) redline requirement, `--dry-run` zero persistent writes (`--scratch-dir` defaulting to sibling `<out_dir>.dryrun_tmp`), and globally sorted `chart_id` Pass-2 streaming across 3 `events_{split}.parquet` + 1 `timing_points.parquet` writers.
   - Stateless per-call `AudioLoader(mode="local_ref"|"webdataset", canonical_dir=None, ...)` with 4-stem `has_demucs()`, `load_mono_48k`, `load_stereo_44k1`, `load_5ch_48k`, `decode_file_mono_48k`, `decode_file_stereo_44k1`, shared `separate_stereo_44k1_to_4stems_48k` (redirecting `TORCH_HOME`, `HF_HOME`, `HF_HUB_CACHE`, and `huggingface_hub.constants` for `demucs==4.1.0`), and `separate_file_5ch_48k`.
3. **Audio-Free Sidecar v4 & `ablation_subset_2k.parquet` (`build_sidecar.py`)**:
   - Pinned `od=8.0` 6-rate Sunny Rebirth curve via `sanitize_notes_for_sunny`, priority-outer `dan_single` Dan-Title override, 4-layer vibro detection with proportional `mma_batch` timeout and `TimeoutExpired` binary-split fallback, unified `_RedlineGrid` (`bl >= 30.0 ms`) powering `ln_median_beats`/`ln_stub_frac_095`/`chart_mode_v4`/`dominant_bpm`/`"polystream"`, all 10 audio-free `STYLE_TAGS`, and deterministic 1-row-per-cluster stratified `ablation_subset_2k.parquet`.
4. **Cloud Portable WebDataset & Conditional Demucs Shards (`pack_webdataset.py`)**:
   - `--mode mix` genuine stereo `112 kbps` Opus `.tar` shards (`~512 MB`) with per-shard atomic PAX-safe `audio_index.parquet` resume.
   - `--mode demucs` (`--subset` mutually exclusive with `--allow-full-corpus`, `--include-val-rc`) using `AudioLoader.load_stereo_44k1` + shared `separate_stereo_44k1_to_4stems_48k(..., offload_to_cpu=False)` and per-shard atomic `demucs_index.parquet` resume pruning partial `< 4`-stem rows.

## 3. Non-Functional Requirements

- **Read-Only & Disk Hygiene**: Zero mutations to `F:\osufile`; zero writes to `C:` drive (`E:\liquid_mania_v4\` only; Windows-only auto `TMPDIR` redirect); local `canonical/` `< 2 GB`.
- **Import Isolation**: Zero `ncps`/`beat_this` anywhere in `v4/`; zero `torch`/`liquid_mania.{data,protocol}` anywhere in `schema`, `osu_lossless`, `dedup`, `build_canonical`; zero module-level `torch`/`demucs` in `audio_loader.py` (enforced by AST + runtime import checks).
- **Memory & Speed**: Two-pass Step-1 host RAM `< 500 MB`; Step-2 data-buffer overhead `< 500 MB`/worker (`ProcessPoolExecutor(max_workers=4)`), full corpus `< 15 min` CPU; Local vs Cloud Opus impulse alignment error `< 0.5 ms`.

## 4. Acceptance Criteria

1. 100% of `tests/v4/test_canonical_dataset.py` passes (Groups 1–5 + Group 6 100-chart real-corpus lossless round-trip when `F:\osufile` present).
2. Real corpus build produces `E:\liquid_mania_v4\canonical\` (`< 2 GB`) with `build_report.json["zero_leak_pass"] == True`, `>= 1,500` recovered single-song Dan/Tech/Tournament charts, and frozen ~35-song `configs/v4/benchmark_holdout.yaml`.
3. `build_sidecar.py` generates `sidecar_v4.parquet`, `sidecar_report.json`, and `ablation_subset_2k.parquet` in `< 15 min` CPU with zero audio reads.

## 5. Out of Scope

- Automatic splitting of `> 360 s` multi-song Dan marathon courses (v4.1).
- Non-4K keymodes (5K/6K/7K) and lossless FLAC archival.
