# Implementation Plan: Wave 3 — Continuous-Time LNN Model (`liquid_v4_model_20261205`)

> **Methodology**: Strict TDD (Red → Green → Refactor) per [`conductor/workflow.md`](../../workflow.md).  
> **Authoritative Spec**: [`spec/SPEC-liquid-v4-model.md`](../../../spec/SPEC-liquid-v4-model.md) & [`./spec.md`](./spec.md)  
> **CPU Unit Test Command**: `$env:TEMP = $env:TMP = "E:\liquid_mania_v4\tmp\pytest-tmp"; .venv\Scripts\python.exe -m pytest --basetemp=E:\liquid_mania_v4\tmp\pytest tests/v4/test_liquid_v4_model.py -q`  
> **RTX 4080 CUDA SLA Command**: `$env:TEMP = $env:TMP = "E:\liquid_mania_v4\tmp\pytest-tmp"; E:\liquid_mania_v4\_venv_cuda\Scripts\python.exe -m pytest --basetemp=E:\liquid_mania_v4\tmp\pytest tests/v4/test_liquid_v4_model.py -k cuda -q`

---

## Phase 1: Stage-1 Chunked Causal Cochlear Asynchronous Event Frontend (`cochlear_async.py`) [checkpoint: 7adb323]

- [x] Task: Implement `src/liquid_mania/v4/model/__init__.py` and `src/liquid_mania/v4/model/cochlear_async.py` via TDD `7adb323`
  - [x] Red: Write failing Test Group 1 in `tests/v4/test_liquid_v4_model.py` covering Glasberg-Moore ERB-spaced 64-band strictly causal 4th-order complex Gammatone impulse alignment (`40 Hz` vs `4 kHz` peak timestamp diff `< 1.0 ms`, `< 2%` carrier ripple on sustained `40 Hz` tone / `< 0.1%` at `150 Hz`), `n_fft=8192` non-zero `C2/F2` chroma bins via `v4/audio_ssm.py:build_semitone_filterbank`, `A1`/`A2` pre-heartbeat pruning + `60.0 ms` heartbeat insertion on a `360 s` noisy signal asserting BOTH `L <= 24,000` AND `max(diff(times_ms)) <= 60.0 ms`, `A3` `m_max_a3 = 42,000` @ `0.88×` varispeed (`409.1 s`, appending `T_song + 1.0 ms`), `dE_dt_slope` `t_k - 2.0 ms >= 0.0` clamp, `D1` `(5, S)` shape validation + mix-gain / 16-group mix-stat standardization preserving silent stems, `< 100 MB/chunk` memory bound, and `< 0.5 s` CPU latency on a 3-min track
  - [x] Green: Create `src/liquid_mania/v4/model/__init__.py` and implement `src/liquid_mania/v4/model/cochlear_async.py` reusing `v4/timing/flux.py:compute_global_rms` and `v4/audio_ssm.py:build_semitone_filterbank(48000, 8192, 24)`
  - [x] Refactor & verify CPU latency `< 0.5 s` on 3-min track and zero `ncps`/`beat_this`/`v4.eval` imports; commit code + attach Git Note + record commit SHA
- [x] Task: Phase Verification & Checkpoint (14/14 Phase-1 tests passed, 83.7% line coverage, full `tests/v4/` regression clean; 3-min `A2_D0` median `368.2 ms`, 3-chunk peak `15.90 MB`, 40 Hz vs 4 kHz diff `0.00 ms`, ripple `1.3033%` @ 40 Hz / `0.0384%` @ 150 Hz)

---

## Phase 2: Stage-2 Portable `fp32` Parallel `ContinuousLiquidScan` & Unconditional Bi-Liquid Encoder [checkpoint: 62872e7]

- [x] Task: Implement `src/liquid_mania/v4/model/layers.py`, `src/liquid_mania/v4/model/liquid_scan.py`, and `src/liquid_mania/v4/model/liquid_encoder.py` via TDD `62872e7`
  - [x] Red: Write failing Test Group 2 in `tests/v4/test_liquid_v4_model.py` covering `RMSNorm` `fp32`-variance `fp16` fallback parity, `SwiGLU(384, 1024, bias=False)`, unified `ContinuousLiquidScan` parallel-scan vs naive-sequential forward/backward equivalence (`atol=1e-5`), single-step `step(..., state_prev, is_first_step)` parity vs parallel scan, `exp(clamp(...))` overflow-free backward, separate `Δt_sec` & `Δb` gradient flow (including Slow tier `τ = 30 s` under `bf16` AMP), padded-batch vs single-item equivalence (`atol=1e-4`), dynamic 8-dim `beat_phase_sin_cos` inside `encode()`, unconditional Encoder parameter budget (`~10.7M`), and `grad_checkpoint_encoder` with `use_reentrant=False`
  - [x] Green: Implement `src/liquid_mania/v4/model/layers.py`, `src/liquid_mania/v4/model/liquid_scan.py`, and `src/liquid_mania/v4/model/liquid_encoder.py`
  - [x] Refactor & verify `PyTorch >= 2.2.0` compatibility, zero `ncps`/`flex_attention` usage, and all Group 1–2 tests pass; commit code + attach Git Note + record commit SHA
- [x] Task: Phase Verification & Checkpoint (25/25 `test_liquid_v4_model.py` [11/11 Group 2], 88 passed / 1 skipped full `tests/v4/` regression, 91.9% Phase-2 line coverage; D0 Encoder `10,715,520` params [`10.72M`]; par-vs-seq max abs diff `1.192e-7` fwd / `7.629e-6` bwd; step-vs-par `3.576e-7`; padded-batch diff `7.153e-7`; RTX 4080 `bf16` 18k-event Encoder `65.6 ms` / `348.7 MB` peak VRAM + Slow-tier `τ=30s/256` non-zero `fp32` grads)

---

## Phase 3: Stage-3/4 Prefix Conditioning, Two-Phase Causal Liquid Decoder, SSM Recall & `LiquidManiaV4Net` [checkpoint: 6f1b7e6]

- [x] Task: Implement `src/liquid_mania/v4/model/prefix_cond.py`, `src/liquid_mania/v4/model/liquid_decoder.py`, and `src/liquid_mania/v4/model/liquid_v4_net.py` via TDD `6f1b7e6`
  - [x] Red: Write failing Test Groups 3, 4, 5, 6, and 7 in `tests/v4/test_liquid_v4_model.py` covering:
    - Group 3: Strict Phase-A causality via `score_pointer_step(..., lengths=...)`, chunked 1D-additive-bias `pointer_nll` parity vs unchunked reference (including empty-`W_i` chunk masking `<SKIP_BREAK>` and leaving ONLY `<EOS>`), and `float64` bijective monotonicity (`t_0 = 0.0 ms`, `t ≈ 400,000 ms`, multi-note `60 ms` gaps)
    - Group 4: `<SKIP_BREAK>` & `<EOS>` state machine on 10 s silent intro + 8 s mid-song break, Layer-3 `z_layer` `r_nov` injected before BOTH `a_i` and `u_i^{in}`, zero intra-bar decay, crossed-bar Drop reset, and `2×` octave-relabel / `bar_i >= len(v_nov)` bounds guard
    - Group 5: `DECO_LN` overlap-first pre- & post-jitter `< 1.0 beat` sanitization, zero `log(0)` `NaN`, 1-step right-shifted `remaining_ln_hold_b` `cummax` causality & step parity, locked LSB-first 15-class chord bitmask, post-CFG legality mask (`-1e4`/`-1e9`, zero `NaN`), `<= 3` blocked-lane cap, `T_song` LN clamp conversion to Rice if `< 1.0 beat`, `PURE_RICE` 0-LN invariant, and `emit_emb`-decoupled hitsound/volume (`vol_5bin`, `hitsound = cls << 1`)
    - Group 6: Unconditional `1×` Encoder pass under CFG (`pos`/`neg` sync, `pointer` strictly `pos`-only), `PR_POLARITY` mirror flip, `K=1` sub-chunked (`<= 64` notes) bar-grouped `AudioSSMResult` recall (`0`-note prior bar, `<SKIP_BREAK>`, `b >= len` -> `0` residual), `D1` `(5, S)` `mix = waveform[0]` slice guard before `compute_audio_ssm`, `weights_only=True` `from_checkpoint(use_ema=True)` round-trip, `~19.0M` total params, and static AST test asserting zero `ncps`, `beat_this`, `torchaudio`, or `v4.eval` imports inside `src/liquid_mania/v4/model/`
    - Group 7: `@pytest.mark.skipif(not torch.cuda.is_available(), ...)` benchmark asserting `< 4.0 GB` peak VRAM and `< 15 s` latency across a `2,500`-step decode (`bf16`/`fp16`, `batch=1`, `cfg_scale=1.5`, 3–4 min track)
  - [x] Green: Implement `src/liquid_mania/v4/model/prefix_cond.py`, `src/liquid_mania/v4/model/liquid_decoder.py`, `src/liquid_mania/v4/model/liquid_v4_net.py`, and update `src/liquid_mania/v4/model/__init__.py` exports
  - [x] Refactor & verify Groups 1–6 pass under `.venv` AND Group 7 passes **non-skipped** under `E:\liquid_mania_v4\_venv_cuda\Scripts\python.exe` on RTX 4080; commit code + attach Git Note + record commit SHA
- [x] Task: Phase Verification & Checkpoint (39 passed / 1 skipped CPU `test_liquid_v4_model.py` [14/14 new Group 3–6 + AST isolation], 102 passed / 2 skipped full `tests/v4/` regression, 1/1 non-skipped RTX 4080 CUDA Group-7 SLA pass [`8.077 s < 15 s`, `0.131 GB` alloc / `0.193 GB` reserved `< 4.0 GB` VRAM, full `2,500`-step `bf16` `cfg_scale=1.5` `deco_ln_only` decode -> `2,637` notes, `0.000000 ms` CUDAGraph-vs-eager parity]; `91.5%` Phase-3 line coverage; `LiquidManiaV4Net` `19,272,901` total params [`10,715,520` Encoder + `8,557,381` Decoder])

---

## Phase 4: Wave-3 Training Pipeline, Discrete Tri-Modal Alignment, 3-Loss SFT & Unified Bridged Eval [checkpoint: 38468bb]

- [x] Task: Implement `src/liquid_mania/v4/training/{__init__,dataset,losses,trainer_sft}.py` and self-contained run configs `configs/v4/{ablation_phase1,train_v4_rc_ultra}.yaml` via TDD `38468bb`
  - [x] Red: Write failing training-pipeline tests in `tests/v4/test_liquid_v4_model.py` covering:
    - Corpus eligibility (`rc_only=False` + Wave-3 RC filter including `unsubmitted` at `1.0×`, `note_count >= 100`, `grouped_rows_1ms <= 8,000`, 7-tier `CORE_RC_TIERS`) and non-contradictory dual sampling caps (`cluster_id` `<= 2.5 * max_chart_weight_in_cluster` BEFORE `<= 3.5×` per-chart water-filling via `RC_INVERTED_U_SR_BINS`)
    - Discrete Tri-Modal LAME `0 ms` lag estimator (`.ogg`/`.wav` locked to `0×`; `.mp3` narrow `0×`/`1×`/`2×` windows + contrast floor `>= 3.0`, zero `1/4`-beat aliasing at `240 BPM`), lazy `<cache_dir>/sync_index_v4.parquet` write/reload (zero mutation to Wave-2 `audio_sidecar_v4.parquet`), early `[0, 15) ms` clamp `>= 0.0 ms`, and `raw_grid` SSM/z_layer/phase lookup at `t_note * rate - shift_ms`
    - 6-anchor `SUNNY_RATE_ANCHORS` cacheable varispeed (`dan:*` -> exact anchor `sunny:<bin>`), lock-free write-once NVMe cache keyed by `(sha, rate_pct, frontend_cfg_hash)`, `AudioLoader` reuse, and dual-budget `V4WindowedLengthBucketBatchSampler` + runtime micro-splitting stepping strictly every `eff_batch_size` charts
    - 3-Loss native `.osu` SFT (`1.0*L_time + 1.0*L_note + 0.3*L_hitsound`, clamped masked denominators, zero `log(0)` `NaN`)
    - Self-contained `ModelEMA` persisting `num_updates` across `--resume` and stripping `_orig_mod.`, PyTorch `2.2.x` `GradScaler` fallback, thin Phase-4 Critic Zero-Point Offset Bridge (`delta = -(train_ref_lag_ms - 3.0)`, `ssm_beat_grid=orig_grid, ssm_crop_offset_ms=-delta`, `resolve_target_sunny_sr`), `V4GeneratedChart -> EvalChart` adapter, deterministic 48-song `val` selection, advisory split-jump/4K-quad log scalars, and synthetic end-to-end 2-step train + `--resume` + `--eval-val-metrics` smoke test
  - [x] Green: Implement `src/liquid_mania/v4/training/__init__.py`, `dataset.py`, `losses.py`, `trainer_sft.py`, and `configs/v4/{ablation_phase1,train_v4_rc_ultra}.yaml`
  - [x] Refactor & verify full `tests/v4/` regression (Wave 1A + 1B + 2 + 3) passes under `.venv`, Group 7 passes under `_venv_cuda`, and AST isolation holds (zero `ncps`, `beat_this`, `torchaudio`, or legacy `protocol`/`data`/`training` imports); commit code + attach Git Note + record commit SHA
- [x] Task: Phase Verification & Checkpoint (111 passed / 2 skipped full CPU `tests/v4/` regression [48 passed / 1 skipped `test_liquid_v4_model.py`, 9/9 new Phase-4 + AST isolation]; 10 passed / 0 skipped RTX 4080 `_venv_cuda` [Group 7 CUDA SLA non-skipped + all 9 Phase-4 tests]; `92.1%` Phase-4 line coverage [`1429/1552`: `__init__` `100.0%`, `dataset` `92.1%`, `losses` `94.4%`, `trainer_sft` `91.7%`]; verified 240 BPM Tri-Modal anti-aliasing, `ModelEMA` resume `num_updates`, Critic Zero-Point Offset Bridge, and zero forbidden imports)
- [x] Task: Pre-Training Code Review Fixes (`C1`, `C2`, `M1`–`M4`, `Nit 1`–`4`, `Nit 6`) `263ecec` — zero-break/zero-thrash `torch.compile` (`torch.library.custom_op` power-of-2 Blelloch scan, branchless `compute_chord_legality_mask`, CPU-precomputed `bar_boundary`/`v_nov_crossed` & `BarGroupedSSMRecall` plan with GPU per-query-bar dropout, targeted `compile_training_core` compatible with `grad_checkpoint_encoder=True`), `step_optimizer_and_ema` non-finite grad & `fp16` `GradScaler` EMA guard, `log_every: 50` running-window logging, `V4MicroBatchCollator` + `persistent_workers` + pinned memory, `bf16` AMP `evaluate_val_rollouts` + isolated `aligned_ssm` cache + `best_val_loss.pt` selection, CUDA sync + `elapsed_data_sec`, and Nits 1–4/6 (114 passed / 3 skipped CPU `tests/v4/`; 13 passed / 0 skipped RTX 4080 `_venv_cuda`; `torch._dynamo.explain` `0` breaks across all 4 compiled cores; 10 unseen variable-shape compiled batches `1.287 s` with `0` recompile delta; Group-7 CUDA SLA `5.212 s`, `0.148 GB` alloc / `0.199 GB` reserved)

---

## Phase 5: Controlled Phase-1 Ablations & Full `v4-RC` SFT Execution on Colab G4

- [~] Task: Stage mix WebDataset to Colab G4 NVMe, tune `theta_trig`/`theta_pitch` on `val` if outside `[8k, 18k]`, and run Ablation 1 (`A1` vs `A2` vs `A3` under `D0`, `4,000` steps each)
  - [x] Stage `23.49 GB` (45/45) mix WebDataset shards + refreshed canonical + Wave-2 `ssm_cache.tar` + Wave-2 verified Critic/calibration onto local Colab G4 NVMe (`3014771`: calibrated `theta_trig=0.15, theta_pitch=0.35`, closed `+16 ms` LAME deadband, verified 12-step Blackwell smoke)
  - [~] Execute `A1_D0`, `A2_D0`, and `A3_D0` (`ablation_phase1.yaml`, hard early stopping disabled, checkpoints every `500` steps) and evaluate equal-step (`4k`) + equal-wall-clock checkpoints via unified bridged `--eval-val-metrics --critic-ckpt --calibration-path` on the 48-song `val` subset; sync checkpoints/logs to Drive `liquid_mania/v4_runs/`
  - [ ] Select winning frontend `A*` per `LayerA_timing` + bridged `S_val`/`R_craft` & `pr_corr`
- [ ] Task: Extract 4-stem `htdemucs` for `ablation_subset_2k + val RC` and run Ablation 2 (`D0` vs `D1` on winning `A*`)
  - [ ] Run existing `pack_webdataset.py --mode demucs --audio-mode webdataset --subset ablation_subset_2k.parquet --include-val-rc` on Colab G4 (syncing subset Demucs shards to Drive)
  - [ ] Execute `<A*>_D1` (`4,000` steps) and compare bridged `S_val` against `<A*>_D0`; write `E:\liquid_mania_v4\reports\ablation_phase1_report.json`; adopt `D1` for full SFT ONLY if `D1 - D0 >= +0.03`
- [ ] Task: Pre-SFT Model Capacity Audit (`19.27M` vs `~40M` scaling check)
  - [ ] Inspect Ablation 1/2 `train_loss` vs `val_loss` curves (gap vs plateau) and high-SR (`7–9★`) `val` rollout quality (`LayerA_timing`, `R_craft`, `offset MAE`); if clear underfitting appears, align with user on scaling `train_v4_rc_ultra.yaml` (`d_model: 384 -> 512`, `enc/dec` layers -> `~40M`, verifying local RTX 4080 `< 4 GB` / `< 15 s` SLA) before starting 40k Full SFT
- [ ] Task: Train Full `v4-RC` SFT (`40,000` steps on winning `A* + D*`) and run Final Quality Gate & Audition
  - [ ] If `D1` won Ablation 2, extract full-corpus Demucs shards on Colab G4; else proceed directly on `D0`
  - [ ] Run `train_v4_rc_ultra.yaml` (`40,000` steps, `val_every = 2,000`, periodic Drive sync to `liquid_mania/v4_runs/v4_rc_sft`, `--resume`-safe) and download best verified EMA checkpoint to `E:\liquid_mania_v4\checkpoints\v4_rc_sft_best.pt`
  - [ ] Evaluate on `93` archived pure-Core `val` `v3_baselines` (`>= +0.25` mean bridged `R_craft`, strictly higher `R_env`, calibrated human Layer-A band, `veto_active_hole == 0`, `0` stub/overlapping LNs, `0` 50 s loops)
  - [ ] Perform single post-selection unseal on `benchmark_holdout` (`configs/v4/benchmark_holdout.yaml`, including `Fastest Crash ~ Gamma ~`): export `.osu` (`serialize_osu_lossless`) + Keysound-Only WAV (`render_keysound_to_file`) for blind audition and record final sign-off report
- [ ] Task: Phase Verification & Checkpoint (Refer to workflow.md)
