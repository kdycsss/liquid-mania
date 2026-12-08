# Task Checklist: Liquid-Mania v4.2 (`SPEC-v4_2-frontend-and-grpo.md`)

## Task 1: Stage-1 v4.2 Perceptual Cochlear Frontend & Zero-Init Warm-Start

**Description:** Add ITU-R BS.1770-4 K-weighted loudness normalization and 10 explicit macro-energy/stem-dominance channels (`216 -> 220` D0, `344 -> 354` D1) behind `frontend_version="v4.2"` in `cochlear_async.py`, plus `V4ModelConfig.frontend_version` and `expand_v40_state_dict_to_v42()` in `liquid_v4_net.py`.

**Acceptance criteria:**
- [x] `frontend_version="v4.0"` default keeps `frontend_cfg_hash()`, tensor shapes, and outputs bit-identical for existing checkpoints.
- [x] `frontend_version="v4.2"` suppresses sub-bass Mid/High ERB z-drift to `< 0.05` and cleanly separates `percussive_gate < 0.15` (drumless interlude) vs `> 0.85` (drum drop).
- [x] `expand_v40_state_dict_to_v42()` aligns acoustic columns `[:ac_old]` and tail beat-phase columns `[-8:]` with zero-init `[ac_old:ac_new]` (exact step-0 output parity when new channels are zeroed).

**Verification:**
- [x] Tests pass: `pytest tests/v4/test_liquid_v4_model.py -k "v42 or cochlear or checkpoint" -v`

**Dependencies:** None

**Files likely touched:**
- `src/liquid_mania/v4/model/cochlear_async.py`
- `src/liquid_mania/v4/model/liquid_v4_net.py`
- `tests/v4/test_liquid_v4_model.py`

**Estimated scope:** Medium (3 files)

---

## Task 2: AudioSalience 10 Hz Stem Envelopes & 4 New Layer-A Diagnostics

**Description:** Add backward-compatible optional `drums_rms_db_10hz` and `bass_rms_db_10hz` fields on `AudioSalience`, populate them when 5-channel `D1` audio is passed to `compute_audio_salience()`, and implement `fast_vibro_max_streak`, `fast_jack_95_max_streak`, `windowed_sr_p10`, `drum_density_corr`, and `drumless_4k_ratio` on `OfflineDiagnostics`.

**Acceptance criteria:**
- [x] Existing `D0` 1D waveform callers get `drums_rms_db_10hz=None, bass_rms_db_10hz=None` with zero breaking changes.
- [x] Synthetic `07:52` vibro, `21:08` 1/1-beat collapse, `22:05` drumless 4K spam, and `15:13`/`22:05` energy-inversion fixtures produce exact expected diagnostic values.
- [x] `CalibrationConfig` cleanly serializes/deserializes optional v4.2 fields (`reward_version`, `fast_vibro_p99_streak_75`, `fast_vibro_p99_streak_95`, `drumless_4k_p99`) while still loading legacy `calibration_v4*.json`.

**Verification:**
- [x] Tests pass: `pytest tests/v4/test_eval_and_grpo.py -k "v42 or diagnostics or calibration" -v`

**Dependencies:** None

**Files likely touched:**
- `src/liquid_mania/v4/eval/schema.py`
- `src/liquid_mania/v4/eval/audio_salience.py`
- `src/liquid_mania/v4/eval/diagnostics.py`
- `tests/v4/test_eval_and_grpo.py`

**Estimated scope:** Medium (4 files)

---

## Checkpoint: Phase 1
- [x] `pytest tests/v4/test_liquid_v4_model.py tests/v4/test_eval_and_grpo.py` pass
- [x] AST isolation invariant holds

---

## Task 3: Stem-Aware CraftCriticV4 v4.2 (`25ch / 32align`), 3 New Corruptions & Warm-Start

**Description:** Extend `CraftCriticV4` with optional `in_channels=25` (`drums_rms_rel`, `percussive_gate`) and `global_align_dim=32` (`fast_vibro_score`, `drumless_4k_excess`), implement `expand_critic_v40_to_v42()` warm-start helper, add 3 new v4.2 corruption families (`single_lane_vibro`, `drumless_interlude_4k`, `climax_light_stream_collapse`), and support `--init-from` + `--critic-version v4.2` in the critic train CLI.

**Acceptance criteria:**
- [x] Legacy `in_channels=23, global_align_dim=30` checkpoints (`craft_critic_v4_1.pt`) still load & infer bit-identically.
- [x] `expand_critic_v40_to_v42()` preserves exact forward logits when new channels/align features are zeroed.
- [x] All 3 new corruption families generate valid, non-overlapping corrupted charts and train cleanly in a 2-step synthetic CPU smoke test.

**Verification:**
- [x] Tests pass: `pytest tests/v4/test_eval_and_grpo.py -k "critic or corrupt" -v`

**Dependencies:** Task 2

**Files likely touched:**
- `src/liquid_mania/v4/eval/critic.py`
- `tests/v4/test_eval_and_grpo.py`

**Estimated scope:** Small (2 files)

---

## Task 4: High-BPM Chordjack Sampling & SFT Differential-LR Warm-Start

**Description:** Add optional `high_bpm_chordjack_mult` in `compute_v4_sampling_weights()` (capped by `max_oversample_cap`), wire `frontend_version="v4.2"` automatic `expand_v40_state_dict_to_v42()` warm-start and differential `encoder_lr` vs `lr` into `trainer_sft.py`.

**Acceptance criteria:**
- [x] Default `high_bpm_chordjack_mult=1.0` preserves existing sampling weights bit-identically; `1.5` boosts `>= 195 BPM` chordjack charts without exceeding `max_oversample_cap`.
- [x] `trainer_sft.py` warm-starts a `v4.2` model from a `v4.0` checkpoint with differential encoder/decoder AdamW param groups and runs 2 synthetic SFT steps cleanly.

**Verification:**
- [x] Tests pass: `pytest tests/v4/test_liquid_v4_model.py -k "sft or sampling or warm_start" -v`

**Dependencies:** Task 1

**Files likely touched:**
- `src/liquid_mania/v4/training/dataset.py`
- `src/liquid_mania/v4/training/trainer_sft.py`
- `tests/v4/test_liquid_v4_model.py`

**Estimated scope:** Medium (3 files)

---

## Task 5: GRPO v4.2 Composite Reward, Real-Chart Gate v4.2 & Trainer Stem Bridge

**Description:** Implement `fast_vibro` & `drumless_4k` hard vetoes and `reward_version="v4.2"` composite reward (`r_diff_v42`, `r_energy`, `r_style`) in `grpo_reward.py`, extend `validate_real_charts.py` to calibrate v4.2 thresholds on `train` and gate all 11 corruption families on `val`, and pass D1 10 Hz stem envelopes into `AudioSalience` inside `trainer_grpo.py`.

**Acceptance criteria:**
- [x] `reward_version="v4.0"` path remains bit-identical; `reward_version="v4.2"` penalizes vibro, drumless 4K spam, climax collapse, and style drift while rewarding clean high-BPM chordjack (`p_floor == 0.0`).
- [x] `validate_real_charts.py --reward-version v4.2` calibrates & validates all 11 corruption families with zero bypass flags.
- [x] `trainer_grpo.py` synthetic 1-step GRPO test passes under `reward_version="v4.2"` with `CraftCriticV4(in_channels=25, global_align_dim=32)`.

**Verification:**
- [x] Tests pass: `pytest tests/v4/test_eval_and_grpo.py tests/v4/test_liquid_v4_model.py -k "grpo or gate or reward" -v`

**Dependencies:** Tasks 1, 2, 3

**Files likely touched:**
- `src/liquid_mania/v4/eval/grpo_reward.py`
- `src/liquid_mania/v4/eval/validate_real_charts.py`
- `src/liquid_mania/v4/training/trainer_grpo.py`
- `tests/v4/test_eval_and_grpo.py`

**Estimated scope:** Medium (4 files)

---

## Task 6: v4.2 Training Configs, Studio Compatibility Test & Push

**Description:** Create `configs/v4/critic_v4_2.yaml`, `configs/v4/train_v4_2_sft.yaml`, and `configs/v4/train_v4_2_grpo.yaml`, add a `test_studio_inference.py` test confirming Wave-4 Studio loads and hot-switches between `v4.0` and `v4.2` checkpoints seamlessly, run full test suite, and push to `origin/main`.

**Acceptance criteria:**
- [x] All 3 YAML configs parse cleanly and match `SPEC-v4_2-frontend-and-grpo.md`.
- [x] Full `tests/v4/` suite passes with zero regressions.
- [x] Clean commits pushed to `origin/main` so Colab clones exact code.

**Verification:**
- [x] Tests pass: `pytest tests/v4/test_liquid_v4_model.py tests/v4/test_eval_and_grpo.py tests/v4/test_studio_inference.py -v`

**Dependencies:** Tasks 3, 4, 5

**Files likely touched:**
- `configs/v4/critic_v4_2.yaml`
- `configs/v4/train_v4_2_sft.yaml`
- `configs/v4/train_v4_2_grpo.yaml`
- `tests/v4/test_studio_inference.py`

**Estimated scope:** Medium (4 files)

---

## Checkpoint: Phase 2 (Pre-Colab Hard Gate)
- [x] Full `tests/v4/` test suite passes
- [x] All commits pushed cleanly to `origin/main`

---

## Task 7: Continuous Colab GPU Pipeline (`Critic v4.2 -> Gate v4.2 -> SFT v4.2 -> GRPO v4.2`)

**Description:** Connect to Google Colab GPU via `colab-train`, pull `origin/main`, run `critic_v4_2` warm-start retrain -> `validate_real_charts` Gate v4.2 -> `v4_2_sft` warm-start SFT -> `v4_2_grpo` refinement continuously, persisting all checkpoints & reports to Google Drive.

**Acceptance criteria:**
- [x] `eval_real_chart_gate_v4_2.json["gate_passed"] == True` (`min_fam=97.5%` across all 11 families, `AUC=0.9799`, `veto_union_fpr=4.76% < 5%`, `v3_r_craft_wr=90.32%`, `ood_wr=93.75%`).
- [x] `v4_2_sft_best.pt` (step 3500 champion) achieves `val_mae=0.44 ms <= 0.50 ms` (`S_val=0.7318`, `R_craft=0.8294`, `R_env=0.5343`).
- [x] `v4_2_grpo_best.pt` completed 60 steps without kill-switch abort (`kl <= 0.0038 < 0.45`); `best_step=0` safeguard selected SFT-3500 champion as `v4_2_grpo_best.pt` (`step_20` also preserved at `v4_2_grpo_step_0020.pt` with `section_consistency=0.8367`, `p_floor=0.0417`, `0` mechanical loops).

**Verification:**
- [x] Manual/log check: verified `eval_real_chart_gate_v4_2.json`, `v4_2_pipeline_status.json`, and `v4_2_grpo_summary.json` locally and on Google Drive (`liquid_mania/v4_runs/v4_2/`).

**Dependencies:** Task 6

**Files likely touched:**
- Colab orchestration scratch script in artifacts scratch dir

**Estimated scope:** Small (Colab execution)

---

## Task 8: Local RTX 4080 Zero-Reroll 8-Spot Benchmark & Studio Deployment

**Description:** Download `craft_critic_v4_2.pt`, `calibration_v4_2.json`, `v4_2_sft_best.pt`, and `v4_2_grpo_best.pt` to `E:\liquid_mania_v4\`, run `bench_track1_8spots.py` on RTX 4080 with both `--max-rerolls 0` and `--max-rerolls 2`, switch live Wave-4 Studio (`http://127.0.0.1:7860`) to `v4_2_grpo_best.pt`, and mark `SPEC-v4_2-frontend-and-grpo.md` as `implemented`.

**Acceptance criteria:**
- [x] `FASTFUSION` 25-min benchmark completed for both `--max-rerolls 0` (local RTX 4080, 7/8 spots natively cured, `chunk_p10=6.46*`, `st75=2`, `22:05 4k=0.0%`) and `--max-rerolls 2` (Blackwell G4, 8/8 spots density/pattern cured, `chunk_p10=7.50*`, `Sunny=8.47*`, `st75=1`).
- [x] Live Wave-4 Studio serves `v4_2_grpo_best.pt` + `calibration_v4_2.json` with `/api/v4/info` 200 OK.
- [x] `spec/SPEC-v4_2-frontend-and-grpo.md` marked `Status: implemented` and committed/pushed.

**Verification:**
- [x] Benchmark reports (`bench_v42_rr0_report.json` + `all_g4_bench_reports.json`) + `Invoke-RestMethod http://127.0.0.1:7860/api/v4/info`

**Dependencies:** Task 7

**Files likely touched:**
- `spec/SPEC-v4_2-frontend-and-grpo.md`
- `tasks/todo.md`

**Estimated scope:** Small (2 files)
