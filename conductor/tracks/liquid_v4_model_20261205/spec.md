# Track Specification: Wave 3 — Continuous-Time LNN Model (`liquid_v4_model_20261205`)

> **Track Type**: Feature  
> **Decision Record**: Approved 2026-12-05 (Wave-3 kickoff + 5-stage EGM Goldfish consolidated review)  
> **Authoritative Module Spec**: [`spec/SPEC-liquid-v4-model.md`](../../../spec/SPEC-liquid-v4-model.md)  
> **Upstream Tracks**: Wave 1A ([`timing_engine_20261204`](../timing_engine_20261204/index.md)), Wave 1B ([`canonical_dataset_20261204`](../canonical_dataset_20261204/index.md)), Wave 2 ([`eval_and_grpo_20261204`](../eval_and_grpo_20261204/index.md))  
> **Downstream Consumer**: Wave 4 (`studio-inference`, [`spec/SPEC-studio-inference.md`](../../../spec/SPEC-studio-inference.md))

---

## 1. Problem Statement & Overview

Legacy `Liquid-Mania v3` relies on `100 Hz` fixed-STFT `.pt` shards downsampled to `80 ms`, an 18-loss heuristic objective, and open-loop relative-`Δt` decoding (`48` ticks) that drifts into mechanical loops (`{0,1}<->{2,3}` split-jump oscillations, 4K quad spam, flat transitions, and active-section holes). External Transformer baselines (Whisper/Mapperatorinator) avoid open-loop drift but truncate context at `16 s` and quantize timestamps onto a fixed `10 ms` grid.

This track implements, validates, ablates, and trains **`Liquid-Mania v4-RC`** — a `~19.0M`-parameter continuous-time Liquid Neural Network specialized for 4K Rice-dominant (`PURE_RC` + decorative `DECO_LN >= 1.0 beat`) beatmap generation supporting both asynchronous event-triggered frontends (`A1`/`A2`) and a matched-budget `100 Hz` uniform control (`A3`).

### Track Terminology Key
- **Numbering Convention**: **Stage 1–4** = model architecture pipeline; **Build Phase 1–4** = incremental TDD code phases; **Ablation 1 / Ablation 2** = controlled `val` experiments inside Phase 5.
- **`v4-RC` / `PURE_RC` / `DECO_LN`**: 4K Rice-dominant generator (`PURE_RC`: `0` long notes; `DECO_LN`: `0 < ln_ratio <= 0.10`, holds constrained `>= 1.0 beat` with zero short stub LNs; distinct from deferred v4.1 Hybrid/Full-LN `v4-HB`).
- **`A1` / `A2` / `A3`**: Stage-1 frontend variants — `A1` transient-only async trigger (`L <= 24,000`), `A2` transient + harmonic pitch dual async trigger (`L <= 24,000`), `A3` matched-budget uniform `100 Hz` control (`m_max_a3 = 42,000`).
- **`D0` / `D1`**: Input channel variants — `D0` mix-only `48 kHz` mono (`216`-dim `acoustic_u`), `D1` mix + 4-stem `htdemucs` (`("mix","drums","bass","vocals","other")`, `344`-dim `acoustic_u`).
- **`LayerA_timing` / `S_val`**: Ablation selectors on `val` (`SPEC-liquid-v4-model.md §4`): `LayerA_timing = 0.40*prec_no_air + 0.40*recall_skeleton + 0.20*((accent_corr+1)/2)` and `S_val = 0.5*LayerA_composite + 0.5*R_craft ∈ [0, 1]` using Wave-2 `CraftCriticV4` probability `R_craft`.
- **Tri-Modal LAME `0 ms` Alignment**: Aligning osu! 4K charts across three LAME MP3 `26.122 ms` encoder-delay modes (`0×`, `1×`, `2×`) onto one common `target_zero_lag_ms = 3.0 ms` acoustic timeline.

---

## 2. Proposed Architecture & Public Contracts

### 2.1 End-to-End 4-Stage Pipeline Dataflow
1. **Stage 1 (`src/liquid_mania/v4/model/cochlear_async.py`)**: Frozen, `BeatGrid`-independent chunked CPU DSP (`< 100 MB/chunk`, `0 MB` VRAM) transforming `48 kHz` audio into strictly increasing `float64` timestamps `times_ms` and normalized acoustic features `acoustic_u` (`SPEC-liquid-v4-model.md §3.1`).
2. **Stage 2 (`layers.py`, `liquid_scan.py`, `liquid_encoder.py`)**: Unconditional 6-layer bidirectional `ContinuousLiquidScan` (`d_model=384`, `~10.7M` parameters, `fp32` parallel associative scan + custom backward + single-step `step()` API) encoding `acoustic_u` + dynamic `beat_phase_sin_cos(8)` into song-wide acoustic states `E` (`SPEC-liquid-v4-model.md §3.2`).
3. **Stage 3 (`prefix_cond.py`)**: Decoder-only prefix conditioning (`DIFF_TOKEN`, `RC_LN_MODE`, `PR_POLARITY`, `STYLE_TAGS` importing `DAN_TIERS`/`STYLE_TAGS` from `src/liquid_mania/v4/dataset/schema.py`), independent training dropout, and post-CFG legality masking (`pointer` and continuous heads strictly from the positive CFG branch, `SPEC-liquid-v4-model.md §3.3`).
4. **Stage 4 (`liquid_decoder.py`, `liquid_v4_net.py`)**: Two-phase causal liquid decoder (`~8.3M` parameters, `SPEC-liquid-v4-model.md §3.4`) — **Phase A** selects the next auditory interval (or `<SKIP_BREAK>` / `<EOS>`) over a `float64` `3.0 s` window via chunked 1D additive-bias pointer scoring and sub-interval interpolation `α_i`; **Phase B** runs 3 causal `ContinuousLiquidScan` layers (Layer 3 novelty-gated `z_layer`), prefix cross-attention, `K=1` bar-grouped Wave-2 `AudioSSMResult` recall, 1-step right-shifted `remaining_ln_hold_b`, 15-class chord head, `DECO_LN` head (`dur_beats ∈ [1.0, 16.0]`, post-`T_song`-clamp `< 1.0 beat` converted to Rice), and `emit_emb`-decoupled hitsound/volume head.

### 2.2 Downstream Wave-4 Public API (`src/liquid_mania/v4/model/liquid_v4_net.py`)
Wave 4 (`studio-inference`) consumes the exact typed contract in `SPEC-liquid-v4-model.md §3.5`:
- Dataclasses: `V4ModelConfig`, `V4GenerationRequest` (validating `(S,)` for `D0` and `(5, S)` for `D1`, slicing `mix = waveform[0]` before calling `compute_audio_ssm`), and `V4GeneratedChart`.
- Module: `LiquidManiaV4Net` exposing `encode(...)`, `score_pointer_step(...)`, `forward(batch)`, `generate(req, max_steps=8000)`, `save_checkpoint(...)`, and `from_checkpoint(path, device=..., use_ema=True)` (`weights_only=True` plain-dict schema).

---

## 3. Scope, Corpus & Execution Decisions

### 3.1 Track Scope & Two-Stage Controlled Ablation Protocol
- **In Scope**: Build Phases 1–4 (`v4/model/`, `v4/training/`, run YAMLs, 7 test groups), Phase-1 controlled ablations on `val`, and full `v4-RC` 3-Loss SFT training + evaluation.
- **Ablation 1 (`A1` vs `A2` vs `A3` under `D0`, 3 runs)** & **Ablation 2 (`D0` vs `D1` on winning `A*`, 1 run)**:
  - Trained on sync-filtered `ablation_subset_2k.parquet` (`4,000` optimizer steps each, hard early stopping **disabled** in `ablation_phase1.yaml` so every run completes `4,000` steps while saving checkpoints every `500` steps for equal-wall-clock comparison).
  - For Ablation 2 (`D1`), extract 4-stem `htdemucs` via existing `src/liquid_mania/v4/dataset/pack_webdataset.py --mode demucs --audio-mode webdataset --subset ablation_subset_2k.parquet --include-val-rc` so all `val` RC songs have stems for apples-to-apples teacher-forced `val_loss`.
  - Both Ablation 1 and Ablation 2 execute the **same unified `--eval-val-metrics --critic-ckpt --calibration-path`** command on a deterministic 48-song `val` subset (deduplicated by `audio_sha256` via `TIER_RANK`, sync-healthy, stratified by SR bin and style, `seed=42`). Ablation 1 selects on `LayerA_timing` jointly inspected with bridged `S_val`/`R_craft` & `pr_corr` (preferring the `4k` winner when equal-wall-clock margin is `< 0.01`, offset MAE & speed as tie-breakers); Ablation 2 adopts `D1` for full SFT only if `D1 - D0 >= +0.03` on `S_val`.

### 3.2 Corpus Eligibility, Sampling Caps & Tri-Modal LAME Alignment
- **Eligibility**: Load via `load_corpus_metadata(..., rc_only=False)` filtered by `chart_mode_v4 in {"PURE_RC", "DECO_LN"}` (`ln_ratio <= 0.10`), `is_vibro_spam == False`, `3.0 <= sunny_sr <= 9.5`, `dan_tier != "tachyon"`, `note_count >= 100`, and `grouped_rows_1ms <= 8,000` (`N_hard_max`). This includes `unsubmitted` at `1.0×` weight (`7,366` train / `383` val / `124` holdout pre-sync-filter in `E:\liquid_mania_v4\canonical\`) and left-joins Wave-2 `audio_sidecar_v4.parquet` read-only (`is_pitch_relevant=False` default if absent; `pr_corr <= -0.35` initializes `pr_pol:neg`).
- **Sampling Weights**: Reuse `src/liquid_mania/v4/eval/_corpus_io.py:RC_INVERTED_U_SR_BINS` (`6–8★` peak) × `2.0×` boost for 7-tier `CORE_RC_TIERS` (`dan_single`, `tech_pack`, `tournament`, `ranked`, `loved`, `approved`, `qualified`; `1.0×` for `graveyard`/`unsubmitted`). First cap total raw weight per `cluster_id` at `<= 2.5 * max_chart_weight_in_cluster`, then apply `<= 3.5×` per-chart water-filling cap.
- **Discrete Tri-Modal LAME `0 ms` Alignment**: Before building `WeightedRandomSampler`, `dataset.py` lazily computes & caches `<cache_dir>/sync_index_v4.parquet` (~400 KB, never mutating Wave-2's locked 3-column `audio_sidecar_v4.parquet`) strictly from Wave-2 warmed `AudioSalience` (`FeatureCache`, `target_zero_lag_ms = 3.0 ms`):
  1. Require `coverage >= 0.50` and `offgrid_ratio <= 0.50` via `_corpus_io.py`.
  2. Anchor `.ogg`/`.wav` to mode `0×` (`[-9, +15] ms`); for `.mp3`, score 3 narrow discrete windows around `0×` (`[-9, +15] ms`), `1×` (`[+17, +41] ms`), and `2×` (`[+42, +58] ms` covering rate-changed MP3s) weighted by downbeat & chord-size salience with contrast floor `(peak - median) / max(MAD, 1e-6) >= 3.0`, preventing `1/4`-beat aliasing at `200–240 BPM`.
  3. Jointly shift `(start_time_ms, end_time_ms)` (clamping `[0, 15) ms` early shifted notes to `>= 0.0 ms`) and `BeatGrid` by `shift_ms = lag_ms - 3.0` across both `train` and `val`.
  4. **SSM & Bar Invariant**: Reuse Wave-2 `ssm/<sha>_<raw_grid_hash>.npz` keyed on unshifted `raw_grid`, indexing `K=1` SSM recall, Layer-3 `z_layer`, and `phase_enc` at `raw_grid.bar_index(t_note * rate - shift_ms)` / `raw_grid.beat_in_bar(...)` (zero `t_bar0` ±1 bar wrap, 100% Wave-2 cache reuse).
- **Phase-4 Critic Zero-Point Offset Bridge**: Whenever `trainer_sft.py --eval-val-metrics` calls frozen Wave-2 `CraftCriticV4` (`calibration.train_ref_lag_ms = 26.13 ms`), a thin ~15-line helper shifts the temporary `EvalChart` view of Wave-3 `0 ms` rollouts by `delta = -(train_ref_lag_ms - 3.0)` with `ssm_beat_grid=orig_grid, ssm_crop_offset_ms=-delta` (matching `validate_real_charts.py:613-621`) and resolves `dan_tier` via `resolve_target_sunny_sr`. Layer-A diagnostics, exported `.osu`, and legacy `+26 ms` `v3_baselines` stay unshifted.

### 3.3 Compute, Storage & Path Hygiene
- **Cloud Training**: Run Phase-1 ablations and full SFT on Colab G4 (`NVIDIA RTX PRO 6000 Blackwell`, `102 GB` VRAM, `bf16` AMP + `fp32` scan + Linux `torch.compile`), staging the `~17 GB` mix WebDataset shards to local Colab NVMe before training (zero Drive FUSE random-seek contention) and syncing periodic checkpoints + logs to Google Drive `liquid_mania/v4_runs/` (aligning with `liquid_mania/{v4_canonical, v4_webdataset, v4_wave2_out, v4_wave2}`).
- **Local Workstation**: Run unit tests under `.venv`, non-skipped CUDA SLA benchmark under `E:\liquid_mania_v4\_venv_cuda\Scripts\python.exe` (RTX 4080, `torch 2.14.1+cu126`), and `.osu` (`osu_lossless.serialize_osu_lossless`) + Keysound WAV (`keysound_render.render_keysound_to_file`) audition with zero writes to `C:` or `F:\osufile`.

---

## 4. Functional Requirements & File Allowlist

### 4.1 Explicit File Allowlist (`Create` Only — Zero `pyproject.toml` or Wave-1/2 Mutations)
```text
Create:
  src/liquid_mania/v4/model/__init__.py
  src/liquid_mania/v4/model/layers.py
  src/liquid_mania/v4/model/cochlear_async.py
  src/liquid_mania/v4/model/liquid_scan.py
  src/liquid_mania/v4/model/liquid_encoder.py
  src/liquid_mania/v4/model/prefix_cond.py
  src/liquid_mania/v4/model/liquid_decoder.py
  src/liquid_mania/v4/model/liquid_v4_net.py
  src/liquid_mania/v4/training/__init__.py
  src/liquid_mania/v4/training/dataset.py
  src/liquid_mania/v4/training/losses.py
  src/liquid_mania/v4/training/trainer_sft.py
  configs/v4/ablation_phase1.yaml
  configs/v4/train_v4_rc_ultra.yaml
  tests/v4/test_liquid_v4_model.py
```

### 4.2 Module Deliverables & Mandatory Codebase Reuse
1. **Build Phase 1 (`cochlear_async.py`)**: Implement Stage-1 DSP (`SPEC-liquid-v4-model.md §3.1`), reusing `v4/timing/flux.py:compute_global_rms` and `v4/audio_ssm.py:build_semitone_filterbank(48000, 8192, 24)`. Enforce `L <= 24,000` and `max_gap <= 60.0 ms` strictly on `A1`/`A2`, and `m_max_a3 = 42,000` on `A3`.
2. **Build Phase 2 (`layers.py`, `liquid_scan.py`, `liquid_encoder.py`)**: Implement `RMSNorm` (`fp32`-variance `fp16` fallback), `SwiGLU(bias=False)`, portable `fp32` parallel `ContinuousLiquidScan` (+ `step()` + custom reverse-scan backward), and 6-layer 3-timescale unconditional Encoder (`SPEC-liquid-v4-model.md §3.2`).
3. **Build Phase 3 (`prefix_cond.py`, `liquid_decoder.py`, `liquid_v4_net.py`)**: Implement `PrefixVocab`, 2-phase causal decoder (`float64` span pointer masking `<SKIP_BREAK>` when `W_i = ∅`, 1-step right-shifted `remaining_ln_hold_b`, Layer-3 `r_nov` injected before `a_i` and `u_i^{in}`, `K=1` sub-chunked SSM recall, locked LSB-first 15-class chord bitmask, post-`T_song`-clamp `DECO_LN`, `emit_emb`-decoupled hitsound/volume), and `LiquidManiaV4Net` (`SPEC-liquid-v4-model.md §3.3–§3.5`).
4. **Build Phase 4 (`dataset.py`, `losses.py`, `trainer_sft.py`, 2 self-contained YAMLs)**:
   - Reuse `v4/dataset/audio_loader.py:AudioLoader(mode="webdataset"|"local_ref")`, `build_sidecar.py:SUNNY_RATE_ANCHORS`, `BeatGrid.{scale_tempo, shift_offset, scale_octave, base_beat_grid_hash}`, and `v4/eval/_corpus_io.py` helpers.
   - Quantize varispeed (`p = 0.30`) strictly to the 5 non-`1.0×` `SUNNY_RATE_ANCHORS` (`0.88, 0.94, 1.06, 1.12, 1.18`), caching Stage-1 features in the lock-free write-once NVMe cache keyed by `(audio_sha256, rate_pct, frontend_cfg_hash)` (zero coprime `up=100` CPU stalls; `dan:*` drops to the exact anchor `sunny:<bin>`).
   - Implement 3-Loss native `.osu` SFT (`1.0*L_time + 1.0*L_note + 0.3*L_hitsound`), self-contained `ModelEMA` (persisting `num_updates` and stripping `_orig_mod.`), PyTorch `2.2.x` `GradScaler` fallback, `use_reentrant=False` grad-checkpointing, runtime micro-splitting stepping strictly every `eff_batch_size = 32` charts, `V4GeneratedChart -> EvalChart` adapter, complete CLI flags (`--config`, `--variant`, `--audio-mode`, `--lazer-dir`, `--subset`, `--canonical-dir`, `--webdataset-dir`, `--demucs-dir`, `--salience-cache-dir`, `--cache-dir`, `--cache-max-gb`, `--critic-ckpt`, `--calibration-path`, `--eval-val-metrics`, `--eval-val-limit`, `--resume`, `--eval-only`, `--out-dir`), and advisory split-jump `{0,1}<->{2,3}` (`dt <= 200 ms`) & 4K quad ratio log scalars (zero changes to Wave-2 `OfflineDiagnostics`).

---

## 5. Non-Functional Requirements

- **Two-Tier DAG & Isolation**: Zero `ncps`, `beat_this`, `torchaudio`, or legacy `liquid_mania.{protocol,data,training}` imports across Wave-3 code; `v4/model/` stays strictly `v4/eval/`-free (consuming only `v4/audio_ssm.py`, `v4/timing/`, `v4/dataset/schema.py`); `v4/training/` consumes `v4/eval/` read-only.
- **Compatibility Floor**: Single `PyTorch >= 2.2.0` floor; no `>= 2.5`-only APIs (`flex_attention`, `Muon`).
- **Performance & Memory SLAs**: Stage-1 `< 100 MB/chunk`, `< 0.5 s` CPU per 3-minute song; local consumer GPU (`<= 8 GB` RTX 4080, `bf16`/`fp16`, `batch=1`, `cfg_scale=1.5`, 3–4 min song) peak VRAM `< 4.0 GB` and end-to-end latency `< 15 s` (`D0`) / `< 20 s` cold (`< 12 s` cached) if `D1` wins.
- **Split & Storage Hygiene**: Zero writes to `C:`; read-only `F:\osufile`; `benchmark_holdout` stays sealed throughout Phase-1 ablations and SFT checkpoint selection, unsealed strictly once for final post-selection evaluation.

---

## 6. Acceptance Criteria

1. **Automated Tests & CUDA SLA**: All 7 test groups in `tests/v4/test_liquid_v4_model.py` (`SPEC-liquid-v4-model.md §6`) pass under `.venv`, Group 7 CUDA SLA (`< 4.0 GB` VRAM, `< 15 s` latency) passes **non-skipped** under `E:\liquid_mania_v4\_venv_cuda\Scripts\python.exe` on RTX 4080, and full `tests/v4/` regression passes with zero failures.
2. **Phase-1 Ablation Record**: Empirical report saved to `E:\liquid_mania_v4\reports\ablation_phase1_report.json` documenting equal-step (`4k`) and equal-wall-clock `A1/A2/A3` results plus `D0/D1` `S_val` results on the deterministic 48-song `val` subset.
3. **Final `v4-RC` SFT Quality Gate**: Selected checkpoint (best `val` `S_val` / `val_loss` over `40,000` steps) passes:
   - `veto_active_hole == 0`, `0` stub LNs (`< 1.0 beat`), `0` overlapping LNs, `0` 50-second mechanical loops, Verse->Drop contrast & Chorus 1<->2 thematic echo, and Layer-A metrics landing inside the calibrated human 4K Tech band (`E:\liquid_mania_v4\reports\calibration_v4.json`);
   - Mean bridged `CraftCriticV4` `R_craft ∈ [0, 1]` gain **`>= +0.25`** with strictly higher Layer-B `R_env` against the `93` archived pure-Core `val` v3 baselines in `E:\liquid_mania_v4\v3_baselines\manifest.json`;
   - Post-selection single unseal on `benchmark_holdout` (`configs/v4/benchmark_holdout.yaml`, including `Fastest Crash ~ Gamma ~`): Keysound-Only WAV + `.osu` audition confirming recognizable melody/accents/drum skeleton.

---

## 7. Alternatives Considered (Track-Level Decisions)

*(Model-architecture alternatives are documented in [`SPEC-liquid-v4-model.md §9`](../../../spec/SPEC-liquid-v4-model.md#9-alternatives-considered).)*

| Decision Axis | Rejected Alternative | Rationale |
| :--- | :--- | :--- |
| **Phase-4 Critic Alignment** | Retraining Wave-2 `CraftCriticV4` on `0 ms` corpus OR heavy `TemporalFrameBridge` class | Retraining invalidates the verified Real-Chart Gate SHA-256 provenance and breaks `+26 ms` `v3_baselines` parity; a ~15-line pure helper calling existing `critic.score(..., ssm_beat_grid, ssm_crop_offset_ms)` bridges Wave-3 rollouts cleanly. |
| **Tri-Modal Lag Persistence** | Mutating Wave-2 `audio_sidecar_v4.parquet` OR building a new canonical CLI | Mutating `audio_sidecar_v4.parquet` breaks `test_eval_and_grpo.py:836`'s 3-column schema test; lazy `<cache_dir>/sync_index_v4.parquet` reuses Wave-2 `FeatureCache` in seconds with zero canonical schema churn. |
| **Varispeed Throughput** | Rewriting Stage-1 DSP on GPU OR keeping uncached `0.01`-step coprime `resample_poly` | GPU DSP duplicates Stage-1 into two code paths risking train/eval drift; `0.01`-step coprime FIR starves Blackwell GPU; quantizing to the 6 existing `SUNNY_RATE_ANCHORS` makes varispeed 100% cacheable with exact `sunny_sr_rates`. |
| **`D1` Ablation `val` Extraction** | Extracting `htdemucs` for only `48` `val` songs | Crashes teacher-forced `val_loss` (`KeyError` on the other `291` `val` songs); reusing existing `pack_webdataset.py --mode demucs --include-val-rc` costs ~15 min on Blackwell and keeps `D0`/`D1` `val_loss` apples-to-apples. |
| **Phase-5 GRPO Timing** | Implementing & running GRPO concurrently with SFT | Violates SFT-first discipline; deferring GRPO until post-SFT audition avoids premature complexity and targets only empirically observed defects. |

---

## 8. Risks & Mitigations (Track-Level)

*(Model-architecture risks are documented in [`SPEC-liquid-v4-model.md §10`](../../../spec/SPEC-liquid-v4-model.md#10-risks--mitigations).)*

| Risk | Mitigation |
| :--- | :--- |
| **Colab G4 session disconnect during 40k-step SFT** | Persist `trainer_state.pt` (including `ema_num_updates`, `elapsed_train_sec`, optimizer/scaler/step) every `val_every` (`500`/`2,000` steps) and sync periodically to Drive `liquid_mania/v4_runs/`; support `--resume`. |
| **LAME lag mis-estimation or `t_bar0` ±1 bar wrap** | Narrow discrete mode windows (`0×` locked for `.ogg/.wav`; `0×/1×/2×` for `.mp3`) + contrast floor `>= 3.0`; reuse unshifted `raw_grid` SSM cache keyed at `t_note * rate - shift_ms`. |
| **Drive FUSE seek contention or `A3+D1` cache overflow** | Stage `~17 GB` mix WebDataset shards to local Colab NVMe before training; 6-anchor cache fits `30 GB` Phase-1 cap, with configurable `--cache-max-gb >= 100` if `A3+D1` wins. |
| **`D1` `(5, S)` flattened by `audio_ssm.py:212`** | Explicit `ndim` validation + `mix = waveform[0]` slice at `cochlear_async.py` and `LiquidManiaV4Net.generate()`. |
| **Local `.venv` silently skipping CUDA SLA test** | Run Group 7 explicitly on `E:\liquid_mania_v4\_venv_cuda\Scripts\python.exe` (RTX 4080) as a mandatory acceptance gate. |

---

## 9. Out of Scope (Deferred)

- **`v4-HB`** (Hybrid / Full-LN specialist decoder head & release-tech modeling — deferred to v4.1).
- **Conditional `D2` 4-stem envelope distillation** (deferred per `SPEC-liquid-v4-model.md §11`; considered only in a follow-up track if `D1` wins Ablation 2).
- **Phase-5 `trainer_grpo.py`** policy optimization (deferred until post-SFT Layer-A & human audition identifies defects requiring RL).
- **Wave-4 `studio-inference`** FastAPI service, Studio WebUI, and `.osz` archive packaging.
