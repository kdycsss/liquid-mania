# Implementation Plan: Wave 1A — Timing Engine (`timing_engine_20261204`)

> **Methodology**: Strict TDD (Red → Green → Refactor) per [`conductor/workflow.md`](../../workflow.md).  
> **Authoritative Spec**: [`spec/SPEC-timing-engine.md`](../../../spec/SPEC-timing-engine.md)  
> **Test Command**: `$env:TEMP = $env:TMP = "E:\liquid_mania_v4\tmp\pytest-tmp"; .venv\Scripts\python.exe -m pytest tests/v4/test_timing_engine.py -q --basetemp=E:\liquid_mania_v4\tmp\pytest`

---

## Phase 1: Wave-1 Packaging & Pure `BeatGrid` Data Contracts (`interface.py`) [checkpoint: afe767f]

- [x] Task: Update Wave-1 packaging (`pyproject.toml`) and initialize `src/liquid_mania/v4/` namespace `4c8c712`
  - [x] Edit `pyproject.toml` to add `scipy>=1.11` and `pyarrow>=15.0` and remove `addopts = "--basetemp=.pytest_tmp"`
  - [x] Install/verify updated editable environment via `uv pip install` with `UV_CACHE_DIR` & `TEMP`/`TMP` on `E:\liquid_mania_v4\tmp\`
  - [x] Create `src/liquid_mania/v4/__init__.py` and verify legacy `pytest tests/test_timing.py` stays green
- [x] Task: Implement `RedLine`, `TimingCandidate`, `TimingResult`, and pure `BeatGrid` (`src/liquid_mania/v4/timing/interface.py`) via TDD `afe767f`
  - [x] Red: Write failing Group-1 `BeatGrid` & dataclass contract tests in `tests/v4/test_timing_engine.py` (bijection `atol=1e-9 ms`, `-1e-17` IEEE-754 edge, positive `t_0 > bar_len`, single/multi negative redlines, pure `shift_offset` & `NaN`/`Inf` validation, `scale_tempo` ULP invariance, `1143 ms @ 210 BPM` overhang `nextafter` clamp & `bar_bounds_ms(0)[1] == 1143.0`, `from_timing_points` `tp_order` + dataclass + `bl >= 30.0` filter, `num_bars` non-finite guard, uniform `meter_at`, odd meters, `L=42,000` `< 1 ms` parity, `base_beat_grid_hash`, `TimingResult.__post_init__`)
  - [x] Green: Implement `src/liquid_mania/v4/timing/interface.py` so all Group-1 tests pass
  - [x] Refactor & check coverage (`>80%`), commit code + attach Git Note + record commit SHA
- [x] Task: Phase Verification & Checkpoint (Refer to workflow.md)

---

## Phase 2: Sample-Rate-Invariant 4-Band Parseval Flux (`flux.py`) [checkpoint: 4ba9717]

- [x] Task: Implement `FLUX_BANDS_HZ`, `compute_4band_log_features_from_power`, and chunked 5 ms STFT (`src/liquid_mania/v4/timing/flux.py`) via TDD `4ba9717`
  - [x] Red: Write failing flux unit tests in `tests/v4/test_timing_engine.py` (Parseval invariance across `48 kHz`/`44.1 kHz`/`22.05 kHz` and `win=1024` vs `n_fft=2048`, chunk-boundary carry equivalence vs full-track pass, `T == 0` empty handling, multi-sub-hop click-train `< 1.0 ms` mean peak alignment, `3.5 s` linear-energy `macro_rms_db`, and pure `440 Hz` sine ripple rejection below `0.05`)
  - [x] Green: Implement `src/liquid_mania/v4/timing/flux.py` (`win_ms=20.0`, `hop_ms=5.0`, `center=False`, `np.hanning(win)`, unwindowed `norm_frame_rms`, `macro_rms_db`, `+0.72 * win` timestamp shift) until all flux tests pass
  - [x] Refactor & verify memory/determinism, commit code + attach Git Note + record commit SHA
- [x] Task: Phase Verification & Checkpoint (Refer to workflow.md)

---

## Phase 3: ArrowVortex Tracker, Drift Warning & Isolation (`arrowvortex.py`, `__init__.py`) [checkpoint: 278b488]

- [x] Task: Implement `ArrowVortexTimingEngine` and `v4/timing/__init__.py` exports via TDD `278b488`
  - [x] Red: Write failing Groups 2–6 tests in `tests/v4/test_timing_engine.py` (click-train `< 0.5 ms` WLS offset, `105–300 BPM` synthetic precision, `120–140 BPM` `r=0.50` offbeat non-doubling, top-`K` downbeat lock & `N_beats < 6` guard, `20 s` breakdown + verse/chorus drift immunity, continuous/`150->180`/`100->200` drift detection, all 4 override modes incl. degenerate audio, DoS bounds & narrow `bpm_range < 2.0`, `< 1.0 s` 3-min CPU latency at `bpm_min=20.0`, `Fastest Crash` env-var skipif regression, and static AST import isolation check)
  - [x] Green: Implement `src/liquid_mania/v4/timing/arrowvortex.py` (`P_subdiv(c=0.60)`, `σ_hi=0.85`, proportional `tol=min(20.0, 0.08*bl)`, 3-third distributed `15 s` coarse sweep + full-track polish + 3-iter WLS + top-4 harmonic expansion, 5-iter circular mean-shift, all-top-`K` downbeat lock, `P_subdiv_w` + local `ref_w_w` drift check) and `src/liquid_mania/v4/timing/__init__.py`
  - [x] Refactor, run full `tests/v4/test_timing_engine.py` + real `Fastest Crash` check (`TechMap Pack (yzuio).osz`), commit code + attach Git Note + record commit SHA
- [x] Task: Phase Verification & Checkpoint (Refer to workflow.md)

---

## Phase 4: Offline 50-Song `val` Benchmark Harness (`scripts/benchmark_timing_v4.py`) [checkpoint: f16f5b7]

> **Prerequisite**: Run after `canonical_dataset_20261204` Phase 2 materializes `E:\liquid_mania_v4\canonical\`.

- [x] Task: Implement `scripts/benchmark_timing_v4.py` via TDD and run real 50-song `val` benchmark `f16f5b7`
  - [x] Red: Write failing tests covering `--split benchmark_holdout` `ValueError`, `max_bpm - min_bpm <= 0.01` & phase delta `<= 5.0 ms` constant-BPM filtering, `macro_rms_db > -30.0` active-beat circular phase error, `null` empty exact-BPM metrics, and `false_variable_bpm_rate` JSON schema
  - [x] Green: Implement `scripts/benchmark_timing_v4.py` using `AudioLoader(mode="local_ref")` and verify all benchmark tests pass
  - [x] Execute 50-song `val` benchmark to `E:\liquid_mania_v4\reports\timing_val_benchmark.json` and verify metrics (`octave_bpm_acc=98% >= 96%`, `exact_bpm_acc=88%` [`91.7%` in-range constant-phase], `p95_latency_sec=0.855 s < 1.0 s`, `false_variable_bpm_rate=20%`, bimodal osu!lazer `+7.2 ms` vs legacy osu!stable `+28.3 ms` offset documented)
  - [x] Commit code + attach Git Note + record commit SHA
- [x] Task: Phase Verification & Checkpoint (Refer to workflow.md)
