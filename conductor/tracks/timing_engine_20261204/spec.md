# Track Specification: Wave 1A — Timing Engine (`timing_engine_20261204`)

> **Track Type**: Feature  
> **Authoritative Module Spec**: [`spec/SPEC-timing-engine.md`](../../../spec/SPEC-timing-engine.md) (5-round Goldfish-hardened)  
> **Depends On**: None for Phases 1–3 (`v4/timing/` core); `canonical_dataset_20261204` for Phase 4 (`scripts/benchmark_timing_v4.py` 50-song `val` run)

## 1. Overview

Deliver a deterministic, pure-CPU, sub-second ArrowVortex-grade constant-BPM, downbeat, and offset tracker (`ArrowVortexTimingEngine`), a shared 4-band Parseval spectral flux primitive (`FLUX_BANDS_HZ`, `compute_4band_log_features_from_power`), an exact `float64` multi-redline `BeatGrid` value object, and an offline `val` benchmark harness (`scripts/benchmark_timing_v4.py`), with **zero `beat_this` or PyTorch usage inside `src/liquid_mania/v4/timing/`**.

## 2. Functional Requirements

1. **Wave-1 Packaging & Namespace Setup**:
   - Update `pyproject.toml` to add `scipy>=1.11` and `pyarrow>=15.0` (coordinated with Wave-1 `canonical-dataset`) and remove the `C:`-drive `addopts = "--basetemp=.pytest_tmp"` trap; sync `.venv` via `uv` with cache/temp strictly on `E:\liquid_mania_v4\tmp\`.
   - Create `src/liquid_mania/v4/__init__.py`.
2. **Data Contracts & Pure `BeatGrid` (`src/liquid_mania/v4/timing/interface.py`)**:
   - Frozen dataclasses `RedLine`, `TimingCandidate`, and `TimingResult` (with `__post_init__` consistency validation: `>= 1` red line, strictly increasing `time_ms`, matching `primary_bpm`/`primary_offset_ms`).
   - Pure value-object `BeatGrid` (zero hidden override state) supporting scalar and vectorized `float64` `ms_to_beat`, `beat_to_ms`, `bar_index`, `beat_in_bar` (strictly `[0.0, meter)` everywhere including `-1e-17` IEEE-754 edge and integer-ms overhang `nextafter(m_i, 0.0)` clamp), uniform `meter_at`, `num_bars` (validating finite `duration_ms`), gap-free `bar_bounds_ms`, `from_timing_points` (filtering `bl >= 30.0` / `<= 2000.0 BPM`, honoring `tp_order`), pure `scale_tempo` / `shift_offset` (finite `delta_ms`) / `scale_octave`, and `-0.0`-safe `base_beat_grid_hash()`.
3. **Sample-Rate-Invariant 4-Band Flux (`src/liquid_mania/v4/timing/flux.py`)**:
   - Export `FLUX_BANDS_HZ` and `compute_4band_log_features_from_power(power, freqs_hz, *, prev_log_energy=None)` with Parseval-equivalent band sum `E_b = (4.0 / 3.0) * sum P[t, k]`.
   - Internal chunked `10 s` uncentered (`center=False`) `np.hanning(win)` STFT (`win_ms=20.0`, `hop_ms=5.0`, `next_pow2`), `+0.72 * win` impulse-calibrated timestamps, unwindowed `norm_frame_rms`, and `3.5 s` linear-energy `macro_rms_db`.
4. **Upgraded ArrowVortex Tracker (`src/liquid_mania/v4/timing/arrowvortex.py` & `__init__.py`)**:
   - Strict input validation, full/partial override precedence, and degenerate fallback (`< 5.0 s`, RMS `< 1e-5`, or `< 4` onset peaks).
   - Bounded FFT autocorrelation seeder (`>= 1` uniform seed fallback even when `bpm_max - bpm_min < 2.0`), monotonic partial-credit `P_subdiv(c=0.60)` + `macro_rms_db > -30.0` `R_occ` inside `F1_grid`, `15 s` coarse sweep → `60 s` narrow polish → 3-iter full-track WLS → top-4 harmonic expansion (`< 350` evals, `< 150 ms` CPU), piecewise flat-top plateau prior (`σ_hi=0.85`), 5-iter Gaussian circular mean-shift phase polish, downbeat lock across all top-`K` `candidates`, and verse/chorus-safe `O(1)`-per-window triple drift warning (`P_subdiv_w`, window-local `ref_w_w`, `macro_rms_db`).
5. **Offline Benchmark Harness (`scripts/benchmark_timing_v4.py`)**:
   - Rejects `--split benchmark_holdout` with `ValueError`, filters constant-BPM songs (`max_bpm - min_bpm <= 0.01`, phase delta `<= 5.0 ms` vs `red_lines[0]` mod `bl_0`), uses `AudioLoader(mode="local_ref")`, evaluates `macro_rms_db > -30.0` active beats, and emits all pinned JSON metrics (`exact_bpm_acc`, `octave_bpm_acc`, `exact_bpm_median_phase_err_ms`, `exact_bpm_p90_phase_err_ms`, `all_*`, `signed_median_offset_bias_ms`, `false_variable_bpm_rate`, `p95_latency_sec`, `per_song[]`).

## 3. Non-Functional Requirements

- **Isolation**: Zero `beat_this` across ALL of `src/liquid_mania/v4/`; zero `torch`, `torchaudio`, `ncps`, `v4.dataset`, `liquid_mania.protocol`, or `liquid_mania.inference` inside `src/liquid_mania/v4/timing/` (enforced by static AST test).
- **Performance & Memory**: Pure CPU (`0 MB` VRAM, `< 50 MB` RAM), deterministic, `< 1.0 s` per 3–4 min `48 kHz` track even at `bpm_min=20.0`, `< 1 ms` vectorized `BeatGrid` on `L=42,000`.
- **Disk Hygiene**: Zero writes to `C:`; pytest `--basetemp`, `TEMP`/`TMP`, and reports target `E:\liquid_mania_v4\`.

## 4. Acceptance Criteria

1. 100% of `tests/v4/test_timing_engine.py` passes (all 6 groups in `SPEC-timing-engine.md §6`, including AST isolation and `< 0.5 ms` click-train WLS offset calibration).
2. `Fastest Crash` real-song test (when env vars configured) achieves `|pred_bpm - 210.0| <= 0.1` and median circular phase error `<= 5.0 ms`.
3. Phase-4 50-song `val` benchmark achieves `>= 92%` exact BPM (`±0.15`), `>= 96%` octave-aligned, `exact_bpm_median_phase_err_ms <= 5.0 ms`, `exact_bpm_p90_phase_err_ms <= 12.0 ms`, and `p95_latency_sec < 1.0 s`.

## 5. Out of Scope

- Automatic multi-redline `variable_bpm.py` synthesis and live rubato tracking (deferred to v4.1).
- Automatic non-4/4 time-signature inference (inference emits `meter=4`; `.osu` odd meters supported natively in `BeatGrid`).
