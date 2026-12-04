# Implementation Plan: Wave 2 — Evaluation & GRPO v4 (`eval_and_grpo_20261204`)

> **Methodology**: Strict TDD (Red → Green → Refactor) per [`conductor/workflow.md`](../../workflow.md).  
> **Authoritative Spec**: [`spec/SPEC-eval-and-grpo.md`](../../../spec/SPEC-eval-and-grpo.md) & [`./spec.md`](./spec.md)  
> **Test Command**: `$env:TEMP = $env:TMP = "E:\liquid_mania_v4\tmp\pytest-tmp"; .venv\Scripts\python.exe -m pytest tests/v4/test_eval_and_grpo.py -q --basetemp=E:\liquid_mania_v4\tmp\pytest`

---

## Phase 1: Packaging, Shared Audio-SSM, Eval Schemas, Pure-DSP Salience & FeatureCache [checkpoint: ed77766]

- [x] Task: Add optional `[eval]` extra in `pyproject.toml` and implement `audio_ssm.py`, `eval/schema.py`, `eval/audio_salience.py`, and `eval/_corpus_io.py` via TDD `ed77766`
  - [x] Red: Write failing Group 1 (`audio_ssm.py`: semitone filterbank shape/equal-gain, loudness invariance, `adjacent_bar_sim === 1.0` vs `< 0.35`, even `8×8` novelty `argmax == b_drop >= 1.5`, `waveform=None` cached call, `band_flux_4` exact `(T, 4)` alignment, `< 80 ms` redline & negative-`t_0`, `n_bars == 1`/`< 5`/silent, monotonic `C4→C6` `melody_pitch_hz`) and Group 2a (`audio_salience.py` brickwall `active_mask`, dead-band P95 floor, `< 2.0 ms` click-train peaks, `FeatureCache` wb-handle atomic `savez_compressed`, `float32` `band_flux`, `cache_version` invalidation) tests in `tests/v4/test_eval_and_grpo.py`
  - [x] Green: Update `pyproject.toml` (`eval = ["rosu-pp-py>=3.0.0"]`) and implement `src/liquid_mania/v4/audio_ssm.py`, `src/liquid_mania/v4/eval/schema.py`, `src/liquid_mania/v4/eval/audio_salience.py`, and `src/liquid_mania/v4/eval/_corpus_io.py`
  - [x] Refactor & verify `< 80 MB` peak RAM, pure-DSP boundary of `audio_salience.py`, and `> 80%` coverage; commit code + attach Git Note + record commit SHA
- [x] Task: Phase Verification & Checkpoint (Refer to workflow.md)

---

## Phase 2: Layer-A Diagnostics, Keysound WAV Renderer & Wave-2 Audio Sidecar Builder [checkpoint: 6c7b3ae]

- [x] Task: Implement `eval/diagnostics.py`, `eval/keysound_render.py`, and `eval/build_audio_sidecar.py` via TDD `6c7b3ae`
  - [x] Red: Write failing Group 2b (`diagnostics.py`: all 14 Core + 5 Advisory metrics, bit-exact cold-vs-cached `pr_corr`, interior vs boundary active gaps, `±2 ms` jittered `mechanical_loop_bars >= 4`, disjoint contiguous `illegal_snap_flip_rate`, staircase/trill `anchor_excess_ratio == 0.0` vs jacks `> 0`, `minijack_spacing_ok`, `wrist_degen_ratio`, `285 ms` 210 BPM LN `stub_ln_count == 0`, `od=8.0` `sunny_sr` parity, `osu_mania_sr is None` when `osu_text is None`, edge cases, zero gradients), Group 2c (`build_audio_sidecar.py` end-to-end synthetic Parquet + `salience/` & `ssm/` cache warming), and Group 3 (`keysound_render.py` stdlib `wave` mono/stereo headers, `+500 ms` tail, zero truncation, `+24 dB` cap, peak `<= 0.99`, additive hitsounds, determinism, error validation) tests in `tests/v4/test_eval_and_grpo.py`
  - [x] Green: Implement `src/liquid_mania/v4/eval/diagnostics.py`, `src/liquid_mania/v4/eval/keysound_render.py`, and `src/liquid_mania/v4/eval/build_audio_sidecar.py`
  - [x] Refactor & verify CPU latency `< 2.0 s` on 3-min track and `> 80%` coverage; commit code + attach Git Note + record commit SHA
- [x] Task: Phase Verification & Checkpoint (Refer to workflow.md)

---

## Phase 3: Self-Contained `CraftCriticV4`, 8-Family Corruptor & Training CLI [checkpoint: cf51829]

- [x] Task: Implement `configs/v4/critic_v4.yaml` and `src/liquid_mania/v4/eval/critic.py` via TDD `cf51829`
  - [x] Red: Write failing Group 5 tests (all 8 `CORRUPTION_FAMILIES` collision-free non-empty outputs including #1 50/50 joint shift `ssm_beat_grid=neg.beat_grid`, #2 `3–8` beat hole, #4 `is_pitch_relevant`-gated PR inversion, #7 matched-cardinality absent-tag swap with symmetric dropout disabled, #8 `cluster_id_B != cluster_id_A` bar-projected SSM & tiled bar-boundary fallback; `log2_pitch_norm` + `pitch_valid`; bit-identical logits under hitsound/volume edits; `T=0`/`T>36,100` `ValueError` & `T=36,001` pass; unified `sunny_sr` FiLM + `UNK` dropout; `from_checkpoint(..., weights_only=True)` round-trip; tiny synthetic train loop with internal `critic_dev` & `T_cal` fit) in `tests/v4/test_eval_and_grpo.py`
  - [x] Green: Create `configs/v4/critic_v4.yaml` and implement `src/liquid_mania/v4/eval/critic.py` (`~2.9M` 6-block ConvNeXt-ResNet + Dual MIL + `T_cal` + training CLI)
  - [x] Refactor & verify parameter count (`~2.9M`), pad-mask invariance, and `> 80%` coverage; commit code + attach Git Note + record commit SHA
- [x] Task: Phase Verification & Checkpoint (Refer to workflow.md)

---

## Phase 4: Hard Vetoes, Startup-Verified `GrpoRewardEngine`, Real-Chart Gate CLI & Corpus Execution

- [x] Task: Implement `eval/grpo_reward.py`, `eval/validate_real_charts.py`, and `eval/__init__.py` via TDD `e606561`
  - [x] Red: Write failing Group 4 (`compute_hard_vetoes`: exact `0.0` at `== P99`, early-`<EOS>` boundary veto, `adjacent_bar_sim < 0.80` loop gating, `PURE_RICE`/`is_generated_v4_rc` stub LN veto), Group 6 (`CalibrationConfig` JSON round-trip, `GrpoRewardEngine.from_verified_gate` raw-file SHA-256 tamper & `gate_passed=False` rejection, `min_soft`, `GrpoRewardOutput.diagnostics`, zero NPS, `validate_real_charts.py` synthetic end-to-end gate enforcing `split=="val"` on `v3_manifest` & unconditional `|median_offset| <= 5.0 ms` on Gate #5), and Group 7 (CPU latency `< 2.0 s`, cached `score_rollout < 0.4 s`, static AST isolation asserting zero `ncps`/`beat_this`/`v4.model` imports) tests in `tests/v4/test_eval_and_grpo.py`
  - [x] Green: Implement `src/liquid_mania/v4/eval/grpo_reward.py`, `src/liquid_mania/v4/eval/validate_real_charts.py`, and `src/liquid_mania/v4/eval/__init__.py`
  - [x] Run full Wave-1 + Wave-2 regression & coverage check (`> 80%`), commit code + attach Git Note + record commit SHA
- [~] Task: Materialize `audio_sidecar_v4.parquet` + warm `salience/` & `ssm/` caches on `E:\liquid_mania_v4\`, set up `E:\liquid_mania_v4\_venv_cuda`, train `CraftCriticV4` on local RTX 4080, and prepare Real-Chart Validation Gate
  - [~] Run `python -m liquid_mania.v4.eval.build_audio_sidecar` on `E:\liquid_mania_v4\canonical` (`--splits train,val --salience-cache-dir E:\liquid_mania_v4\cache\critic_salience`) and verify `audio_sidecar_v4.parquet`
  - [ ] Provision `E:\liquid_mania_v4\_venv_cuda` (zero `C:` footprint) and train `CraftCriticV4` (`--out-ckpt E:\liquid_mania_v4\checkpoints\craft_critic_v4.pt`) on RTX 4080
  - [ ] Coordinate `E:\liquid_mania_v4\v3_baselines\manifest.json` provisioning with user and execute `validate_real_charts.py` to verify `eval_real_chart_gate.json["gate_passed"] == True`
- [ ] Task: Phase Verification & Checkpoint (Refer to workflow.md)
