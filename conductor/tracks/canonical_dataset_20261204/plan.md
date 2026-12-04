# Implementation Plan: Wave 1B — Canonical Dataset (`canonical_dataset_20261204`)

> **Methodology**: Strict TDD (Red → Green → Refactor) per [`conductor/workflow.md`](../../workflow.md).  
> **Authoritative Spec**: [`spec/SPEC-canonical-dataset.md`](../../../spec/SPEC-canonical-dataset.md)  
> **Test Command**: `$env:TEMP = $env:TMP = "E:\liquid_mania_v4\tmp\pytest-tmp"; .venv\Scripts\python.exe -m pytest tests/v4/test_canonical_dataset.py -q --basetemp=E:\liquid_mania_v4\tmp\pytest`

---

## Phase 1: Schema, Lossless `.osu` v14 Codec, Leak-Proof Dedup & Holdout Manifest [checkpoint: f3c9eae]

- [x] Task: Verify Wave-1 `pyproject.toml` deps (`pyarrow>=15.0`, `scipy>=1.11`, no `C:` `addopts`) and implement `schema.py`, `osu_lossless.py`, `dedup.py`, and `configs/v4/benchmark_holdout.yaml` via TDD `f3c9eae`
  - [x] Red: Write failing Group 1 (`.osu` v14 & v3–v9 lossless round-trip, `stats["repaired_degenerate_lns"]` preserving dataclass equality, resolved `normal_set`/`addition_set` `1..3`, earliest-TP inheritance, `compute_has_nontrivial_hitsounds`, `sanitize_notes_for_sunny`) and Group 3 (Stage A–D `<= 16` pre-clusters, empty `""` skip, `[0.50, 2.00]` rate regexes, Step-3 pinned-holdout collapse, post-Step-3 `cluster_id` & `zero_leak_pass`, `max_holdout_fraction` & zero-match guards) tests in `tests/v4/test_canonical_dataset.py`
  - [x] Green: Implement `src/liquid_mania/v4/dataset/schema.py`, `osu_lossless.py`, `dedup.py` (100% pure stdlib, zero `torch`/`liquid_mania.{data,protocol}`), and seed `configs/v4/benchmark_holdout.yaml` (`fastest_crash` + schema)
  - [x] Refactor & verify AST/runtime `torch`-free boundary, commit code + attach Git Note + record commit SHA
- [x] Task: Phase Verification & Checkpoint (Refer to workflow.md)

---

## Phase 2: Two-Pass Streaming Canonical Builder, `AudioLoader` & Local Corpus Materialization [checkpoint: a557689]

- [x] Task: Implement `build_canonical.py`, `audio_loader.py`, and `dataset/__init__.py` via TDD `a557689`
  - [x] Red: Write failing Group 2 (AI quarantine, `.osz` Zip Slip + `200 MB`/`2 GB` caps, `bl >= 30.0 ms` redline filter, global `(chart_id, tp_order)` sort, `--dry-run` `--scratch-dir` zero persistent writes) and Group 5 `AudioLoader` tests (`48 kHz` mono & `44.1 kHz` stereo decode, `max_duration_sec` cap, `canonical_dir=None` webdataset mode, 4-stem `has_demucs()`, `separate_stereo_44k1_to_4stems_48k` `HF_HOME`/`HF_HUB_CACHE`/`TORCH_HOME` redirection, `model.sources.index(stem)` reordering, AST + runtime import isolation)
  - [x] Green: Implement `src/liquid_mania/v4/dataset/build_canonical.py`, `audio_loader.py`, and `src/liquid_mania/v4/dataset/__init__.py`
  - [x] Stage `LazerIndex.exe` & MMA deps into `E:\liquid_mania_v4\`, run `--dry-run` audit to verify/freeze all ~35 curated holdout entries in `configs/v4/benchmark_holdout.yaml`, execute real `E:\liquid_mania_v4\canonical\` build, and pass Group 6 (100 random real `.osu` round-trip)
  - [x] Commit code + frozen holdout manifest + attach Git Note + record commit SHA
- [x] Task: Phase Verification & Checkpoint (Refer to workflow.md)

---

## Phase 3: Audio-Free Sidecar v4 & `ablation_subset_2k.parquet` (`build_sidecar.py`) [checkpoint: 93e17a5]

- [x] Task: Implement `src/liquid_mania/v4/dataset/build_sidecar.py` via TDD and build real `sidecar_v4.parquet` `93e17a5`
  - [x] Red: Write failing Group 4 tests (`od=8.0` 6-rate Sunny curve, half-up `rc_dan_numeric`, priority-outer `dan_single` Dan-Title override excluding `"1st Song"`/`"2025"`, MMA `ok: false` & `TimeoutExpired` binary-split fallback, `etterna_8d: null`, unified `_RedlineGrid` `bl >= 30.0 ms` for `ln_median_beats`/`ln_stub_frac_095`/`chart_mode_v4`/`dominant_bpm`/`"polystream"`, all 10 `STYLE_TAGS`, and 1-row-per-cluster stratified `ablation_subset_2k.parquet`)
  - [x] Green: Implement `src/liquid_mania/v4/dataset/build_sidecar.py` and pass all Group 4 tests
  - [x] Run `build_sidecar` against `E:\liquid_mania_v4\canonical` (`--workers 4 --seed 42`) and verify `sidecar_report.json` (`12,763 / 12,763`, `99.76%` MMA ok, `2,000` unique-cluster ablation rows)
  - [x] Commit code + attach Git Note + record commit SHA
- [x] Task: Phase Verification & Checkpoint (Refer to workflow.md)

---

## Phase 4: Cloud Portable WebDataset & Conditional Demucs Packager (`pack_webdataset.py`) [checkpoint: 5d0a0e8]

- [x] Task: Implement `src/liquid_mania/v4/dataset/pack_webdataset.py` via TDD `5d0a0e8`
  - [x] Red: Write failing Group 5 `pack_webdataset` tests (stereo `112k` Opus `< 0.5 ms` impulse alignment, `TarInfo.offset_data` PAX lookup, per-shard atomic resume including `< 4`-stem pruning, missing-sidecar fail-fast on `--mode mix`, `--mode demucs --audio-mode webdataset --include-val-rc` and mutually exclusive `--subset`/`--allow-full-corpus` guard)
  - [x] Green: Implement `src/liquid_mania/v4/dataset/pack_webdataset.py` reusing `separate_stereo_44k1_to_4stems_48k(..., offload_to_cpu=False)` and pass full `tests/v4/test_canonical_dataset.py`
  - [x] Refactor & verify coverage (`91.6% > 80%`), commit code + attach Git Note + record commit SHA
- [x] Task: Phase Verification & Checkpoint (Refer to workflow.md)
