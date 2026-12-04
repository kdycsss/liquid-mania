# Track Specification: Wave 2 — Evaluation & GRPO v4 (`eval_and_grpo_20261204`)

> **Track Type**: Feature  
> **Authoritative Module Spec**: [`spec/SPEC-eval-and-grpo.md`](../../../spec/SPEC-eval-and-grpo.md) (5-round Goldfish-hardened)  
> **Depends On**: Wave 1A (`timing_engine_20261204`), Wave 1B (`canonical_dataset_20261204`)  
> **Consumers**: Wave 3 (`liquid-v4-model`), Wave 4 (`studio-inference`)

## 1. Overview

Deliver an empirically validated anti-reward-hacking evaluation suite, shared Wave-2 Audio Self-Similarity primitive (`src/liquid_mania/v4/audio_ssm.py`), pure-DSP audio salience (`v4/eval/audio_salience.py`), Layer-A offline diagnostics (`v4/eval/diagnostics.py`), deterministic 48 kHz Keysound-Only & Stereo A/B audition WAV renderer (`v4/eval/keysound_render.py`), Wave-2 `audio_sidecar_v4.parquet` builder + cache warmer (`v4/eval/build_audio_sidecar.py`), self-contained `~2.9M` `CraftCriticV4` (`v4/eval/critic.py`), startup-verified `GrpoRewardEngine` (`v4/eval/grpo_reward.py`), and out-of-sample Real-Chart Validation Gate (`v4/eval/validate_real_charts.py`), with **zero `v4.model`, `ncps`, or `beat_this` imports** and **zero NPS rewards**.

## 2. Corpus-Verified Scope Decisions (User-Approved 2026-12-04)

1. **Shared RC Eligibility Tiers**: Real corpus audit of `E:\liquid_mania_v4\canonical\` showed the narrow 5-tier filter (`dan_single`, `tech_pack`, `tournament`, `ranked`, `loved`) yields only `54` unique songs in `val` (`1,387` charts in `train`), below the Gate's `--min-val-positives 80` requirement, whereas `graveyard` RC charts in `F:\osufile` are predominantly curated high-craft 4K packs (`Jumpstream/Stream Complexes`, `Dan: Celestial`, `Beajek's Practice`, `Gamma++ Jack`, `Kether Dan`). Wave 2 includes `{"dan_single", "tech_pack", "tournament", "ranked", "loved", "approved", "qualified", "graveyard"}` (excluding `unsubmitted`), expanding eligible RC coverage to **`train = 3,309` charts (`2,866` unique songs)** and **`val = 174` charts (`144` deduplicated unique songs)** while keeping `benchmark_holdout` 100% sealed.
2. **#7 `"condition_mismatch"` Strongly Absent Tags on Wave-1 Sidecar**: Wave-1 `sidecar_v4.parquet` persists derived `tags` (`list<string>`) without raw MMA sub-dictionaries. Wave 2 checks exact `|pr_corr| < 0.15` from `audio_sidecar_v4.parquet` for `"pitch_relevant"`, honors optional raw MMA score dicts when explicitly provided, and otherwise selects strongly absent tags deterministically from `STYLE_TAGS` absent from `pos.style_tags` with sibling/attribute exclusion (e.g., excluding `"tech"` when `source_tier == "tech_pack"`, excluding `"stamina"` when `duration_sec >= 120.0` & high SR, excluding sibling stream-family overlaps when the chart carries an adjacent density tag).
3. **Local RTX 4080 Training Environment**: Local workstation has an NVIDIA RTX 4080 Laptop GPU (12 GB VRAM) while `C:` `.venv` holds CPU-only PyTorch. To preserve `C:` hygiene, `CraftCriticV4` training will use an isolated CUDA environment on `E:\liquid_mania_v4\_venv_cuda` (zero writes to `C:`), reusing local `E:\liquid_mania_v4\cache\critic_salience`.
4. **Gate #4 v3 Baselines Provisioning**: Phases 1–4 code, tests, `audio_sidecar_v4.parquet`, and `CraftCriticV4` training proceed first; `E:\liquid_mania_v4\v3_baselines\manifest.json` (`>= 20` legacy v3 `.osu` charts paired with `split == "val"` songs) will be provisioned once the user provides or syncs the legacy v3 checkpoint before running the formal `eval_real_chart_gate.json` unlock gate.

## 3. Functional Requirements

1. **Packaging (`pyproject.toml`)**: Add optional `[project.optional-dependencies] eval = ["rosu-pp-py>=3.0.0"]`.
2. **Shared Audio-SSM (`src/liquid_mania/v4/audio_ssm.py`)**:
   - `SharedSpectralFeatures` (`duration_ms`, `times_ms`, `mel_64`, `chroma_24`, `band_flux_4`, `melody_pitch_hz`, `frame_rms_db`), `AudioSSMResult`, `build_semitone_filterbank(48000, 8192, 24)` (unit-sum triangles before octave averaging), `extract_shared_100hz_features` (chunked `10 s` `< 80 MB` RAM, `center=True`, raw `frame_rms_db` before `-14 dBFS`/+24 dB cap RMS normalization, dual-resolution `win=2048` Parseval 4-band flux via `v4.timing.flux.compute_4band_log_features_from_power` + `win=4096/n_fft=8192` Slaney mel/chroma/C4–B6 centroid), and `compute_audio_ssm` (boxcar 8-bin sub-bar pooling with midpoint fallback, within-bar feature-axis-centered `1/sqrt(2)` group L2, even `8×8` barline-aligned checkerboard novelty, `tau_85` clipped `[0.70, 0.90]` top-1 prior bar matching).
3. **Schemas, Pure DSP Salience & Internal Corpus I/O (`schema.py`, `audio_salience.py`, `_corpus_io.py`)**:
   - `EvalChart` (`to_sunny_notes()` via `osu_lossless.sanitize_notes_for_sunny`), `AudioSalience` (with `frame_rms_db`), `OfflineDiagnostics` (14 Core + 5 Advisory), `CalibrationConfig` (18-key `layer_a_quantiles` excluding `osu_mania_sr`, `boundary_uncovered_p99_beats`, `dan_median_sunny_sr`), `GrpoRewardOutput` (including `diagnostics`).
   - Pure-DSP `compute_audio_salience` (brickwall-safe `max(P90(>-70)-18, -50)` smoothed `size=51` median, dead-band P95 floor `max(p95_b, 0.15*max_p95, 0.02)`, `30 ms` refractory peaks with `frame_rms_db > -65.0` post-filter + 3-point parabolic sub-frame interpolation + calibrated rising-edge shift `< 2.0 ms` click error, top-25% `skeleton_times_ms`).
   - `_corpus_io.py`: atomic wb-handle `FeatureCache` (`salience/` with `float32` `band_flux` + `ssm/` with `cache_version="v4.0"`), shared RC eligibility filter, Parquet-to-`EvalChart` loader, Windows off-`C:` temp redirection.
4. **Layer-A Diagnostics, Keysound WAV & Wave-2 Audio Sidecar (`diagnostics.py`, `keysound_render.py`, `build_audio_sidecar.py`)**:
   - All 14 Core + 5 Advisory metrics in `compute_offline_diagnostics` (`od=8.0` `analyze_sunny_rebirth(..., with_interlude=False)`, optional `osu_text`-only `rosu_pp_py` via `is_rosu_pp_available()`, zero-gradient, cold-vs-cached bit-exact `pr_corr`, interior vs boundary active gaps, `floor()`+`beat_to_ms` `mechanical_loop_bars`, disjoint `tol_ms` contiguous `illegal_snap_flip_rate`, trill/staircase-safe `anchor_excess_ratio`, exact 2-key same-hand `wrist_degen_ratio`).
   - Deterministic `48 kHz` stdlib `wave` PCM16 `render_keysound_wav` / `render_keysound_to_file` (`keysound_only` & `stereo_ab` zero-padded with `-14 dBFS`/`+24 dB` cap & `-1 dBFS` `tanh` limiter).
   - `build_audio_sidecar.py` CLI partitioning by `audio_sha256`, warming `salience/` + `ssm/` caches, writing `<canonical_dir>/audio_sidecar_v4.parquet` (`chart_id`, `pr_corr: float32`, `is_pitch_relevant: bool`).
5. **Self-Contained `CraftCriticV4` & 8-Family Corruptor (`critic.py`, `configs/v4/critic_v4.yaml`)**:
   - `~2.9M`-param 6-block ConvNeXt-ResNet (`d=256`, `d_ff=768`, `k=7`, dilations `[1,2,4,8,16,32]`, explicit pad-mask zeroing, zero-init FiLM on unified `sunny:<0.25-bin>` + `rc_ln_mode` + `STYLE_TAGS`, dual masked-attn-mean + masked-max MIL pooling, scalar `T_cal` calibration, hitsound/volume strictly excluded, `1 <= T <= 36,100`).
   - All 8 deterministic `CORRUPTION_FAMILIES` (`time_shift`, `chorus_hole`, `air_stuffing`, `broken_flow`, `mechanical_loop`, `layer_flip`, `condition_mismatch`, `wrong_song`) with post-edit LN/collision cleanup, training-only symmetric `±5 ms` `BeatGrid` jitter, internal 5% cluster-disjoint `critic_dev` selection & `T_cal` NLL fit, `weights_only=True` plain-dict checkpoint round-trip.
6. **Hard Vetoes, GRPO Reward & Real-Chart Validation Gate (`grpo_reward.py`, `validate_real_charts.py`, `eval/__init__.py`)**:
   - `compute_hard_vetoes`, `min_soft`, `compute_grpo_reward`, and startup-verified `GrpoRewardEngine.from_verified_gate` (raw-file SHA-256 verification of `critic_ckpt_sha256` & `calibration_config_sha256`, zero bypass flag, `< 0.4 s` cached `score_rollout`).
   - `validate_real_charts.py` CLI fitting `CalibrationConfig` strictly on `train` (`dan_median_sunny_sr` over all eligible `train` Dan charts from `sidecar_v4.parquet`) and evaluating all 5 hard pass criteria out-of-sample on `val` (keeping `benchmark_holdout` sealed).

## 4. Non-Functional Requirements

- **Isolation**: Zero `ncps`, `beat_this`, or `v4.model` imports across `src/liquid_mania/v4/audio_ssm.py` and `src/liquid_mania/v4/eval/` (enforced by static AST test); `audio_salience.py` stays 100% pure in-memory DSP (zero Parquet/disk/CLI deps).
- **Performance & Memory**: `extract_shared_100hz_features` `< 80 MB` peak RAM; shared-spectral `compute_audio_ssm + diagnostics + keysound_render < 2.0 s` CPU on 3-min track; cached `score_rollout < 0.4 s`; `CraftCriticV4` training `< 3.5 GB` VRAM.
- **Disk Hygiene**: Zero writes to `C:`; zero mutations to `F:\osufile`; caches/temps/checkpoints/reports strictly on `E:\liquid_mania_v4\`.

## 5. Acceptance Criteria

1. 100% of `tests/v4/test_eval_and_grpo.py` passes (all 7 test groups in `SPEC-eval-and-grpo.md §7`, `> 80%` module coverage).
2. `build_audio_sidecar.py` runs cleanly across eligible `train` + `val` RC charts, writing `E:\liquid_mania_v4\canonical\audio_sidecar_v4.parquet` and warming `E:\liquid_mania_v4\cache\critic_salience`.
3. `CraftCriticV4` trains to convergence on local RTX 4080 (`E:\liquid_mania_v4\_venv_cuda`) strictly on `train` (with internal `critic_dev` selection & `T_cal` calibration).
4. Once `E:\liquid_mania_v4\v3_baselines\manifest.json` is provisioned, `validate_real_charts.py` produces `eval_real_chart_gate.json["gate_passed"] == True` across all 5 hard pass criteria on out-of-sample `val`.

## 6. Out of Scope

- LN-specific release timing & LN-rice spacing craft rewards (deferred to v4.1 `v4-HB`).
- Wave-3 `trainer_grpo.py` policy optimization loop & token-level KL penalty.
