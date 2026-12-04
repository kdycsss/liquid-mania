# Drift Report — `spec/` vs. Codebase (Post-Hardening Pass, 2026-12-04)

## SPEC-timing-engine.md

No drift detected (all code/test defects remediated and empirically calibrated Wave-1 DSP & benchmark parameters synced into `spec/SPEC-timing-engine.md`).

## SPEC-canonical-dataset.md

- **[Operational Artifact Pending]** Phase-4 cloud WebDataset output `E:\liquid_mania_v4\webdataset\` has not yet been materialized on disk (`pack_webdataset.py` is implemented and unit-tested; full `~13–17.5 GB` `--mode mix` export deferred until ready to upload to Colab / Google Drive).

## SPEC-eval-and-grpo.md

- **Unimplemented Future Wave (Wave 2)**: Target modules (`src/liquid_mania/v4/audio_ssm.py`, `src/liquid_mania/v4/eval/*`, `scripts/validate_real_charts_v4.py`, `tests/v4/test_eval_and_grpo.py`) are scheduled for Wave 2.

## SPEC-liquid-v4-model.md

- **Unimplemented Future Wave (Wave 3)**: Target modules (`src/liquid_mania/v4/model/*`, `scripts/train_v4.py`, `tests/v4/test_liquid_v4_model.py`) are scheduled for Wave 3.

## SPEC-studio-inference.md

- **Unimplemented Future Wave (Wave 4)**: Target modules (`src/liquid_mania/v4/inference/*`, `src/liquid_mania/v4/inference/static/index_v4.html`, `tests/v4/test_studio_inference.py`) are scheduled for Wave 4.
