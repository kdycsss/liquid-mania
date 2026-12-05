"""Liquid-Mania v4 Wave-3 training pipeline package (``src/liquid_mania/v4/training/``).

Consumes ``v4/model/``, ``v4/dataset/``, ``v4/timing/``, ``v4/audio_ssm.py``, and ``v4/eval/``
read-only. Strictly isolated from ``ncps``, ``beat_this``, ``torchaudio``, and legacy
``liquid_mania.{protocol,data,training}`` modules.
"""

from __future__ import annotations

from liquid_mania.v4.training.dataset import (
    LAME_MODE_WINDOWS,
    NON_UNIT_ANCHOR_INDICES,
    STAGE1_CACHE_VERSION,
    TARGET_ZERO_LAG_MS,
    Stage1FeatureCache,
    SyncIndexEntry,
    V4ChartMeta,
    V4MicroBatchCollator,
    V4SFTDataset,
    V4WindowedLengthBucketBatchSampler,
    apply_trimodal_alignment_to_notes,
    build_or_load_sync_index,
    collate_v4_sft_batch,
    compute_v4_sampling_weights,
    estimate_discrete_lame_lag_ms,
    group_notes_to_rows_1ms,
    is_v4_rc_eligible,
    load_v4_rc_corpus_metadata,
    resample_varispeed_anchor,
    split_batch_to_token_budget,
)
from liquid_mania.v4.training.losses import (
    V4LossBreakdown,
    compute_v4_sft_losses,
)
from liquid_mania.v4.training.trainer_sft import (
    ModelEMA,
    build_arg_parser,
    compute_advisory_craft_scalars,
    compute_cosine_lr,
    compute_layer_a_ablation_scores,
    evaluate_val_rollouts,
    evaluate_val_teacher_forced,
    generated_chart_to_eval_chart,
    main as trainer_sft_main,
    make_fused_adamw,
    make_grad_scaler,
    parse_variant_override,
    run_sft_trainer,
    score_rollout_with_critic_bridge,
    select_deterministic_val_eval_subset,
    step_optimizer_and_ema,
)

__all__ = [
    "LAME_MODE_WINDOWS",
    "NON_UNIT_ANCHOR_INDICES",
    "STAGE1_CACHE_VERSION",
    "TARGET_ZERO_LAG_MS",
    "ModelEMA",
    "Stage1FeatureCache",
    "SyncIndexEntry",
    "V4ChartMeta",
    "V4LossBreakdown",
    "V4MicroBatchCollator",
    "V4SFTDataset",
    "V4WindowedLengthBucketBatchSampler",
    "apply_trimodal_alignment_to_notes",
    "build_arg_parser",
    "build_or_load_sync_index",
    "collate_v4_sft_batch",
    "compute_advisory_craft_scalars",
    "compute_cosine_lr",
    "compute_layer_a_ablation_scores",
    "compute_v4_sampling_weights",
    "compute_v4_sft_losses",
    "estimate_discrete_lame_lag_ms",
    "evaluate_val_rollouts",
    "evaluate_val_teacher_forced",
    "generated_chart_to_eval_chart",
    "group_notes_to_rows_1ms",
    "is_v4_rc_eligible",
    "load_v4_rc_corpus_metadata",
    "make_fused_adamw",
    "make_grad_scaler",
    "parse_variant_override",
    "resample_varispeed_anchor",
    "run_sft_trainer",
    "score_rollout_with_critic_bridge",
    "select_deterministic_val_eval_subset",
    "split_batch_to_token_budget",
    "step_optimizer_and_ema",
    "trainer_sft_main",
]
