# Implementation Plan: Liquid-Mania v4.2 — Perceptual Frontend & Anti-Collapse GRPO

Source spec: [spec/SPEC-v4_2-frontend-and-grpo.md](file:///C:/Users/DDyc/.gemini/antigravity/scratch/liquid-mania/spec/SPEC-v4_2-frontend-and-grpo.md)

## Overview

Eliminate the three structural root causes exposed by the `FASTFUSION` 1-hour playtest (broadband-RMS energy inversion, whole-song GRPO blind spots, and 240 BPM chordjack prior deficit) via three tightly scoped, backward-compatible engineering phases followed by a single continuous Colab GPU training run (`CraftCriticV4 v4.2 -> Real-Chart Gate v4.2 -> v4.2 Warm-Start SFT -> v4.2 GRPO`) and local RTX 4080 zero-reroll verification.

## Architecture Decisions

- **100% v4.0/v4.1 Backward Compatibility**: `frontend_version="v4.0"`, `reward_version="v4.0"`, `in_channels=23`, and `global_align_dim=30` remain defaults everywhere so all shipped `v4_rc_*` / `v4_1_*` checkpoints and existing tests run bit-identically.
- **Zero-Init Warm-Start Channel Expansion**: Both `LiquidManiaV4Net` (`344 -> 354` acoustic dims, keeping tail `8`-dim `beat_phase` exact-aligned) and `CraftCriticV4` (`23 -> 25` frame channels, `30 -> 32` global align scalars) warm-start from `v4_1` champions with zero-initialized new columns, preserving converged temporal precision.
- **Lightweight `10 Hz` Stem Envelopes**: `AudioSalience` carries optional `drums_rms_db_10hz` & `bass_rms_db_10hz` (`~1.5 KB`/song), giving `diagnostics.py`, `critic.py`, and `grpo_reward.py` full percussion/bass awareness with `< 1 ms` CPU overhead and zero raw-stem RAM bloat.
- **Gate-Enforced Continuous Colab Pipeline**: `train_v4_2_critic -> validate_real_charts (--reward-version v4.2) -> train_v4_2_sft -> train_v4_2_grpo` runs end-to-end on Colab GPU; GRPO automatically aborts if Real-Chart Gate v4.2 fails.

## Dependency Graph

```text
Task 1 (Stage-1 v4.2 Frontend + Net Warm-Start)
  ├── Task 4 (Dataset high-BPM CJ boost + SFT differential-LR warm-start)
  │     └── Task 6 (v4.2 YAML configs + Colab end-to-end training script)
Task 2 (AudioSalience 10Hz stems + v4.2 Layer-A Diagnostics)
  ├── Task 3 (CraftCriticV4 v4.2 25ch/32align + 3 new corruptions + warm-start)
  └── Task 5 (GRPO v4.2 Reward + Real-Chart Gate v4.2 + trainer_grpo stem bridge)
        └── Task 6 (v4.2 YAML configs + Colab end-to-end training script)
              └── Task 7 (Colab GPU Execution: Critic -> Gate -> SFT -> GRPO)
                    └── Task 8 (Download v4.2 weights, RTX 4080 zero-reroll benchmark, deploy Studio)
```

## Task List

### Phase 1: Perceptual Frontend & Evaluation Core
- [ ] Task 1: Stage-1 v4.2 Perceptual Cochlear Frontend (`cochlear_async.py`) & `LiquidManiaV4Net` Zero-Init Warm-Start (`liquid_v4_net.py`)
- [ ] Task 2: `AudioSalience` Optional 10 Hz Stem Envelopes & 4 New v4.2 Layer-A Diagnostics (`schema.py`, `audio_salience.py`, `diagnostics.py`)

### Checkpoint: Phase 1
- [ ] `pytest tests/v4/test_liquid_v4_model.py tests/v4/test_eval_and_grpo.py` green, AST isolation green, zero C: temp writes

### Phase 2: Stem-Aware Critic v4.2, GRPO v4.2 Reward & Training Wiring
- [ ] Task 3: `CraftCriticV4` v4.2 (`in_channels=25`, `global_align_dim=32`), 3 New Corruption Families & Warm-Start Trainer (`critic.py`)
- [ ] Task 4: High-BPM Chordjack Sampling & SFT Warm-Start Differential LR (`dataset.py`, `trainer_sft.py`)
- [ ] Task 5: GRPO v4.2 Composite Reward, Real-Chart Gate v4.2 & `trainer_grpo.py` Stem Bridge (`grpo_reward.py`, `validate_real_charts.py`, `trainer_grpo.py`)
- [ ] Task 6: v4.2 Training YAML Configs (`critic_v4_2.yaml`, `train_v4_2_sft.yaml`, `train_v4_2_grpo.yaml`) + Studio v4.2 Checkpoint Smoke Test & Push

### Checkpoint: Phase 2 (Pre-Colab Hard Gate)
- [ ] Full `pytest tests/v4/` suite green, git working tree clean & pushed to `origin/main`

### Phase 3: Continuous Colab GPU Run & Local RTX 4080 Verification
- [ ] Task 7: Execute Continuous Colab GPU Pipeline (`Critic v4.2 -> Gate v4.2 -> SFT v4.2 -> GRPO v4.2`) via `colab-train`
- [ ] Task 8: Download `v4_2` artifacts to `E:\liquid_mania_v4\`, run RTX 4080 zero-reroll 8-spot `FASTFUSION` benchmark, switch Wave-4 Studio to `v4_2_grpo_best.pt`, mark spec `implemented`

## Risks and Mitigations

| Risk | Impact | Mitigation |
| :--- | :--- | :--- |
| Unfreezing Encoder during SFT causes timing MAE drift | High | Use differential LR (`3e-5` on pretrained 6 Liquid layers vs `1e-4` on `in_proj`/Decoder) + zero-init new `in_proj` columns + monitor `val_mae <= 0.50 ms` |
| `v4.2` Stage-1 feature cache rebuild slow on Colab | Med | Build `v4.2` `u8z` cache once on Colab multi-worker CPU before SFT (`~10-15 min` for 5.6k songs, persisted to Drive) |
| Critic v4.2 warm-start overfits new corruptions or raises FP vetoes | High | Mandatory Real-Chart Validation Gate v4.2 (`>=95%` win-rate across all 11 families & `<5%` FP veto on `val`) gates GRPO automatically |
| Colab GPU disconnects mid-run | Med | Persist every checkpoint (`craft_critic_v4_2.pt`, `v4_2_sft_best.pt`, `v4_2_grpo_best.pt`) and cache atomically to Google Drive after each stage with resume support |
