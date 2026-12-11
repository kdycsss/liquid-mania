"""Phase-5 On-Demand GRPO v4 Reinforcement Learning Refinement Trainer for Liquid-Mania v4-RC.

Implements ``SPEC-liquid-v4-model.md §5.2`` & ``SPEC-eval-and-grpo.md §4.3``:
- Startup gate provenance verification via ``GrpoRewardEngine.from_verified_gate`` (NO bypass flag).
- Freezes Stage-2 Encoder (``1x`` encode reused across all ``G`` rollouts + ref + PPO epochs),
  continuous sub-interval offset head ``mlp_alpha``, and ``dur_beats`` continuous slice of
  ``sustain_head`` (bit-exact immutable across AdamW steps).
- On-policy rollouts strictly at ``cfg_scale = 1.0, top_p = 1.0, temperature = 0.9`` (applying exact
  ``-log(sustain_pos_weight)`` Bernoulli debiasing) via ``LiquidManiaV4Net.rollout_from_encoded``.
- Token-level PPO/GRPO clipped surrogate ratio + exact analytical categorical/Bernoulli KL
  (``beta_KL = 0.05``) vs frozen SFT reference policy ``pi_sft``, strictly masked to actually-sampled
  discrete heads:
    * ``pointer`` on ``is_valid_step`` (including ``<SKIP_BREAK>`` and ``<EOS>``)
    * ``chord, hitsound, volume`` on ``is_note_step`` (``release_buf_b = INFERENCE_RELEASE_BUF_BEATS``)
    * ``sustain_gate`` on ``is_note_step & is_deco_ln & active_lane`` (raw sampled Bernoulli outcome)
- Mandatory Critic Zero-Point Offset Bridge (``delta = -(train_ref_lag_ms - target_zero_lag_ms)``)
  shared identically with Phase-4 ``trainer_sft.py``.
- Rolling-window Online Layer-A Divergence Kill-Switch guarding against Goodhart reward hacking.

Zero ``ncps``, ``beat_this``, ``torchaudio``, or legacy ``liquid_mania.{protocol,data,training}`` imports.
"""

from __future__ import annotations

import argparse
from collections import deque
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
import contextlib
from dataclasses import dataclass
import inspect
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Literal

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F
import yaml

from liquid_mania.v4.audio_ssm import (
    AudioSSMResult,
    compute_audio_ssm,
    extract_shared_100hz_features,
)
from liquid_mania.v4.dataset.audio_loader import AudioLoader
from liquid_mania.v4.eval._corpus_io import (
    FeatureCache,
    atomic_write_text,
    configure_off_c_temp,
    load_structure_for_audio,
)
from liquid_mania.v4.eval import diagnostics as _diag_mod
from liquid_mania.v4.eval.audio_salience import attach_stem_envelopes_to_salience, compute_audio_salience
from liquid_mania.v4.eval.diagnostics import compute_offline_diagnostics
from liquid_mania.v4.eval.grpo_reward import GrpoRewardEngine, compute_grpo_reward
from liquid_mania.v4.eval.schema import AudioSalience, CalibrationConfig, GrpoRewardOutput, OfflineDiagnostics
from liquid_mania.v4.model.liquid_decoder import (
    INFERENCE_RELEASE_BUF_BEATS,
    N_CHORD_CLASSES,
    N_LANES,
    PTR_BIAS_B_MAX,
    PTR_BIAS_T_MAX,
    SAME_LANE_REFRACTORY_MS,
    STEP_NOTE,
    STEP_PAD,
    STEP_SKIP,
    LiquidDecoder,
    _interp_1d_table,
    chord_class_to_lane_mask,
    compute_causal_lane_last_tap_ms,
    compute_chord_legality_mask,
    compute_crossed_bar_novelty,
    precompute_pointer_chunk_spans,
    precompute_ssm_recall_plan,
)
from liquid_mania.v4.model.liquid_v4_net import LiquidManiaV4Net, V4RolloutTrajectory
from liquid_mania.v4.model.prefix_cond import PR_POL_POS, PrefixVocab, apply_legality_mask, dtype_mask_value
from liquid_mania.v4.structure import StructureFeatures, evaluate_structure_at_events
from liquid_mania.v4.timing.interface import BeatGrid
from liquid_mania.v4.dataset.build_sidecar import SUNNY_RATE_ANCHORS
from liquid_mania.v4.training.dataset import (
    DRUMS_3BAND_CACHE_VERSION,
    TARGET_ZERO_LAG_MS,
    TARGET_ZERO_LAG_MS_V44,
    UPSPEED_ANCHOR_INDICES,
    V4ChartMeta,
    V4SFTDataset,
    build_or_load_sync_index,
    compute_audio_ssm_v44,
    compute_v4_sampling_weights,
    load_drums_3band_v44_npz,
    load_musicality_scores_map,
    load_section_labels_map,
    load_v44_ssm_npz,
    load_v4_rc_corpus_metadata,
    resample_varispeed_anchor,
    save_drums_3band_v44_npz,
    save_v44_ssm_npz,
)
from liquid_mania.v4.training.trainer_sft import (
    _append_jsonl,
    _attach_drums_3band_compat,
    _compute_offline_diagnostics_compat,
    _configure_cuda_throughput,
    _cuda_sync,
    _load_yaml_config,
    _resolve_device_and_amp,
    _set_global_seed,
    compute_cosine_lr,
    evaluate_val_rollouts,
    generated_chart_to_eval_chart,
    load_val_eval_chart_ids,
    score_rollout_with_critic_bridge,
)


def _normalize_cochlear_drums_3band_fallback(raw_3band: np.ndarray) -> np.ndarray:
    """Active-P95 normalize raw cochlear 3-band slopes to match ``compute_drums_3band_100hz`` ``[0, 4.0]`` scale."""
    arr = np.maximum(0.0, np.asarray(raw_3band, dtype=np.float64))
    if arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float32)
    p95 = np.zeros(3, dtype=np.float64)
    for bi in range(3):
        col = arr[:, bi]
        pos_v = col[col > 1e-4]
        if pos_v.size > 0:
            p95[bi] = float(np.percentile(pos_v, 95))
    max_p95 = float(np.max(p95))
    if max_p95 > 1e-6:
        scale = np.maximum(np.maximum(p95, 0.12 * max_p95), 0.03)
        arr = np.clip(arr / scale[None, :], 0.0, 4.0)
    else:
        arr = np.zeros_like(arr)
    return arr.astype(np.float32, copy=False)


def resolve_prompt_drums_3band_100hz(
    *,
    sal: AudioSalience,
    sal_key: str,
    drums_3band_cache_dir: Path | None,
    wav5: np.ndarray | None,
    sample_rate: int,
    acoustic_u_np: np.ndarray | None = None,
    times_ms_np: np.ndarray | None = None,
    is_v44_d1: bool = False,
    preloaded_d3: np.ndarray | None = None,
) -> tuple[AudioSalience, np.ndarray | None]:
    """Resolve and attach pure-DSP ``drums_3band_100hz`` with disk caching and active-P95 fallback.

    Mirrors ``eval/critic.py`` and ``trainer_sft.evaluate_val_rollouts`` so Critic ch 34..36
    sees identical ``compute_drums_3band_100hz(wav[1])`` distributions during GRPO rollouts.
    """
    t_sal_len = int(sal.times_ms.shape[0])
    d3_path = (drums_3band_cache_dir / f"{sal_key}.npz") if drums_3band_cache_dir is not None else None
    d3: np.ndarray | None = (
        preloaded_d3
        if preloaded_d3 is not None
        else (load_drums_3band_v44_npz(d3_path) if d3_path is not None else None)
    )

    if d3 is None and wav5 is not None and np.asarray(wav5).ndim == 2 and np.asarray(wav5).shape[0] >= 2:
        compute_fn = getattr(_diag_mod, "compute_drums_3band_100hz", None)
        if compute_fn is not None:
            d3 = compute_fn(wav5[1], sample_rate=int(sample_rate), n_frames=t_sal_len)
            if d3_path is not None:
                save_drums_3band_v44_npz(d3_path, d3)

    if d3 is None and is_v44_d1 and acoustic_u_np is not None and acoustic_u_np.shape[1] >= 424 and t_sal_len > 0:
        d3_raw = np.ascontiguousarray(acoustic_u_np[:, [419, 421, 423]], dtype=np.float32)
        if d3_raw.shape[0] != t_sal_len and d3_raw.shape[0] > 0 and times_ms_np is not None:
            d3_raw = np.column_stack(
                [np.interp(sal.times_ms, times_ms_np, d3_raw[:, c]) for c in range(3)]
            ).astype(np.float32)
        d3 = _normalize_cochlear_drums_3band_fallback(d3_raw)

    if d3 is not None:
        sal = _attach_drums_3band_compat(sal, drums_3band_100hz=d3)
        d3 = getattr(sal, "drums_3band_100hz", d3)
    return sal, d3


# ---------------------------------------------------------------------------
# Freeze Contract & Optimizer Helpers
# ---------------------------------------------------------------------------


def freeze_non_grpo_parameters(policy: LiquidManiaV4Net) -> list[nn.Parameter]:
    """Freeze Stage-2 Encoder, continuous ``mlp_alpha``, and ``sustain_head[0]``; mask ``dur_beats`` grad."""
    policy.encoder.eval()
    for p in policy.encoder.parameters():
        p.requires_grad_(False)

    dec = policy.decoder
    for p in dec.mlp_alpha.parameters():
        p.requires_grad_(False)

    # Freeze SFT-only 2-step lookahead auxiliary head (if present on v4.4 decoder)
    aux_head = getattr(dec, "aux_future_size_head", None)
    if aux_head is not None:
        for p in aux_head.parameters():
            p.requires_grad_(False)

    # Freeze shared hidden layer of sustain_head so dur_beats continuous readout cannot drift
    sh_in = dec.sustain_head[0]
    for p in sh_in.parameters():
        p.requires_grad_(False)

    # Zero gradients on dur_beats rows [N_LANES:] of sustain_head[2] while keeping gate rows [:N_LANES] trainable
    sh_out = dec.sustain_head[2]
    assert isinstance(sh_out, nn.Linear)
    if not getattr(sh_out, "_grpo_dur_hooks_attached", False):
        def _mask_w_grad(grad: Tensor) -> Tensor:
            out = grad.clone()
            out[N_LANES:].zero_()
            return out

        def _mask_b_grad(grad: Tensor) -> Tensor:
            out = grad.clone()
            out[N_LANES:].zero_()
            return out

        sh_out.weight.register_hook(_mask_w_grad)
        if sh_out.bias is not None:
            sh_out.bias.register_hook(_mask_b_grad)
        setattr(sh_out, "_grpo_dur_hooks_attached", True)

    trainable = [p for p in policy.parameters() if p.requires_grad]
    return trainable


@torch.no_grad()
def restore_frozen_dur_beats_slices(policy: LiquidManiaV4Net, ref_decoder: LiquidDecoder) -> None:
    """Restore bit-exact frozen ``dur_beats`` output rows ``[N_LANES:]`` (defending against AdamW weight decay)."""
    p_out = policy.decoder.sustain_head[2]
    r_out = ref_decoder.sustain_head[2]
    assert isinstance(p_out, nn.Linear) and isinstance(r_out, nn.Linear)
    p_out.weight[N_LANES:].copy_(r_out.weight[N_LANES:].to(device=p_out.weight.device, dtype=p_out.weight.dtype))
    if p_out.bias is not None and r_out.bias is not None:
        p_out.bias[N_LANES:].copy_(r_out.bias[N_LANES:].to(device=p_out.bias.device, dtype=p_out.bias.dtype))


def make_grpo_optimizer(
    policy: LiquidManiaV4Net,
    *,
    lr: float = 1.5e-5,
    weight_decay: float = 0.01,
    betas: tuple[float, float] = (0.9, 0.95),
) -> torch.optim.Optimizer:
    """Create AdamW strictly over trainable GRPO decoder parameters (zero weight decay on norms/biases/sustain_head[2])."""
    sh_out = policy.decoder.sustain_head[2]
    sh_out_ids = {id(p) for p in sh_out.parameters()}
    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []
    for name, p in policy.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "bias" in name or "norm" in name.lower() or id(p) in sh_out_ids:
            no_decay_params.append(p)
        else:
            decay_params.append(p)
    groups = [
        {"params": decay_params, "weight_decay": float(weight_decay)},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=float(lr), betas=betas)


# ---------------------------------------------------------------------------
# Trajectory Collation & Exact Analytical Log-Prob / KL Evaluation
# ---------------------------------------------------------------------------


def collate_grpo_trajectories(
    trajectories: Sequence[V4RolloutTrajectory],
    *,
    times_ms_np: np.ndarray,
    beats_np: np.ndarray,
    beat_grid: BeatGrid,
    audio_ssm: AudioSSMResult,
    prefix_vocab: PrefixVocab,
    diff_token: str,
    rc_ln_mode: Literal["pure_rice", "deco_ln_only"],
    style_tags: tuple[str, ...] = (),
    style_major: str | None = None,
    style_subtype: str | None = None,
    style_tech: bool = False,
    q_chunk_size: int = 128,
    w_look_ms: float = 3000.0,
    matched_prior_beat_sim: np.ndarray | None = None,
) -> dict[str, Any]:
    """Collate ``G`` trajectories of a single song into exact parallel Phase-B + chunked Phase-A tensors."""
    bsz = len(trajectories)
    if bsz == 0:
        raise ValueError("Cannot collate empty GRPO trajectory list")

    t_enc = np.asarray(times_ms_np, dtype=np.float64)
    b_enc = np.asarray(beats_np, dtype=np.float64)
    seq_l = int(t_enc.size)
    max_n = max(int(tr.step_type.size) for tr in trajectories)

    if prefix_vocab.is_hierarchical and (
        style_major is not None or style_subtype is not None or style_tech or not style_tags
    ):
        cfg_pair = prefix_vocab.build_hierarchical_cfg_prefix_pair(
            diff_token,
            rc_ln_mode,
            style_major=style_major,
            style_subtype=style_subtype,
            style_tech=style_tech,
            pr_polarity=PR_POL_POS,
        )
    else:
        cfg_pair = prefix_vocab.build_cfg_prefix_pair(
            diff_token, rc_ln_mode, style_tags, negative_style_tags=(), pr_polarity=PR_POL_POS
        )
    prefix_ids_1, prefix_mask_1 = prefix_vocab.pad_prefix_batch([cfg_pair.pos_ids], device=torch.device("cpu"))
    prefix_ids = prefix_ids_1.expand(bsz, -1).contiguous()
    prefix_mask = prefix_mask_1.expand(bsz, -1).contiguous()

    step_type = torch.full((bsz, max_n), STEP_PAD, dtype=torch.long)
    target_k = torch.zeros((bsz, max_n), dtype=torch.long)
    k_anchor = torch.zeros((bsz, max_n), dtype=torch.long)
    t_before_ms = torch.zeros((bsz, max_n), dtype=torch.float64)
    b_before = torch.zeros((bsz, max_n), dtype=torch.float64)
    t_after_ms = torch.zeros((bsz, max_n), dtype=torch.float64)
    b_after = torch.zeros((bsz, max_n), dtype=torch.float64)
    chord_class = torch.zeros((bsz, max_n), dtype=torch.long)
    sustain_gate = torch.zeros((bsz, max_n, N_LANES), dtype=torch.bool)
    sampled_sustain_gate = torch.zeros((bsz, max_n, N_LANES), dtype=torch.bool)
    dur_beats = torch.zeros((bsz, max_n, N_LANES), dtype=torch.float32)
    ln_end_beats = torch.zeros((bsz, max_n, N_LANES), dtype=torch.float64)
    target_hitsound = torch.zeros((bsz, max_n), dtype=torch.long)
    target_volume = torch.zeros((bsz, max_n), dtype=torch.long)

    old_logp_ptr = torch.zeros((bsz, max_n), dtype=torch.float32)
    old_logp_chord = torch.zeros((bsz, max_n), dtype=torch.float32)
    old_logp_sg = torch.zeros((bsz, max_n, N_LANES), dtype=torch.float32)
    old_logp_hs = torch.zeros((bsz, max_n), dtype=torch.float32)
    old_logp_vol = torch.zeros((bsz, max_n), dtype=torch.float32)

    step_bars = torch.zeros((bsz, max_n), dtype=torch.long)
    step_beat_in_bar = torch.zeros((bsz, max_n), dtype=torch.float32)
    step_meter = torch.full((bsz, max_n), 4.0, dtype=torch.float32)
    dec_lengths = torch.zeros((bsz,), dtype=torch.long)
    has_sec_ids = any(tr.step_section_ids is not None for tr in trajectories)
    step_section_ids = torch.zeros((bsz, max_n, 3), dtype=torch.long) if has_sec_ids else None

    for i, tr in enumerate(trajectories):
        n_i = int(tr.step_type.size)
        dec_lengths[i] = n_i
        if n_i == 0:
            continue
        step_type[i, :n_i] = torch.from_numpy(tr.step_type)
        target_k[i, :n_i] = torch.from_numpy(tr.target_k)
        k_anchor[i, :n_i] = torch.from_numpy(tr.anchor_k)
        t_before_ms[i, :n_i] = torch.from_numpy(tr.t_before_ms)
        b_before[i, :n_i] = torch.from_numpy(tr.b_before)
        t_after_ms[i, :n_i] = torch.from_numpy(tr.t_after_ms)
        b_after[i, :n_i] = torch.from_numpy(tr.b_after)
        chord_class[i, :n_i] = torch.from_numpy(tr.chord_class)
        sustain_gate[i, :n_i] = torch.from_numpy(tr.final_sustain_gate)
        sampled_sustain_gate[i, :n_i] = torch.from_numpy(tr.sampled_sustain_gate)
        dur_beats[i, :n_i] = torch.from_numpy(tr.final_dur_beats)
        ln_end_beats[i, :n_i] = torch.from_numpy(tr.final_end_beats)
        target_hitsound[i, :n_i] = torch.from_numpy(tr.target_hitsound)
        target_volume[i, :n_i] = torch.from_numpy(tr.target_volume)

        old_logp_ptr[i, :n_i] = torch.from_numpy(tr.old_logp_ptr)
        old_logp_chord[i, :n_i] = torch.from_numpy(tr.old_logp_chord)
        old_logp_sg[i, :n_i] = torch.from_numpy(tr.old_logp_sg)
        old_logp_hs[i, :n_i] = torch.from_numpy(tr.old_logp_hs)
        old_logp_vol[i, :n_i] = torch.from_numpy(tr.old_logp_vol)

        bars_arr = np.asarray([int(beat_grid.bar_index(float(t))) for t in tr.t_after_ms], dtype=np.int64)
        bib_arr = np.asarray([float(beat_grid.beat_in_bar(float(t))) for t in tr.t_after_ms], dtype=np.float32)
        met_arr = np.asarray([float(beat_grid.meter_at(float(t))) for t in tr.t_after_ms], dtype=np.float32)
        step_bars[i, :n_i] = torch.from_numpy(bars_arr)
        step_beat_in_bar[i, :n_i] = torch.from_numpy(bib_arr)
        step_meter[i, :n_i] = torch.from_numpy(met_arr)
        if step_section_ids is not None and tr.step_section_ids is not None:
            step_section_ids[i, :n_i] = torch.from_numpy(np.asarray(tr.step_section_ids, dtype=np.int64))

    n_bars = int(audio_ssm.novelty.size)
    ssm_nov_1 = torch.from_numpy(np.asarray(audio_ssm.novelty, dtype=np.float32)).unsqueeze(0)
    ssm_prior_1 = torch.from_numpy(np.asarray(audio_ssm.matched_prior_bar, dtype=np.int64)).unsqueeze(0)
    ssm_sim_1 = torch.from_numpy(np.asarray(audio_ssm.matched_prior_sim, dtype=np.float32)).unsqueeze(0)
    ssm_novelty = ssm_nov_1.expand(bsz, -1).contiguous()
    ssm_matched_prior_bar = ssm_prior_1.expand(bsz, -1).contiguous()
    ssm_matched_prior_sim = ssm_sim_1.expand(bsz, -1).contiguous()
    raw_beat_sim = (
        matched_prior_beat_sim
        if matched_prior_beat_sim is not None
        else getattr(audio_ssm, "matched_prior_beat_sim", None)
    )
    ssm_matched_prior_beat_sim: Tensor | None = None
    if raw_beat_sim is not None:
        bs_np = np.asarray(raw_beat_sim, dtype=np.float32)
        if bs_np.ndim == 2 and bs_np.shape[0] == n_bars and bs_np.shape[1] >= 1:
            ssm_matched_prior_beat_sim = torch.from_numpy(bs_np).unsqueeze(0).expand(bsz, -1, -1).contiguous()
    ssm_n_bars = torch.full((bsz,), n_bars, dtype=torch.long)

    times_ms = torch.from_numpy(t_enc).unsqueeze(0).expand(bsz, -1).contiguous()
    beats = torch.from_numpy(b_enc).unsqueeze(0).expand(bsz, -1).contiguous()
    enc_lengths = torch.full((bsz,), seq_l, dtype=torch.long)
    is_valid_step = step_type != STEP_PAD
    is_note_step = step_type == STEP_NOTE
    is_deco_ln = torch.full((bsz,), rc_ln_mode == "deco_ln_only", dtype=torch.bool)

    bar_boundary, v_nov_crossed = compute_crossed_bar_novelty(step_bars, ssm_novelty, ssm_n_bars)
    ssm_plan = precompute_ssm_recall_plan(
        is_note_step, step_bars, ssm_matched_prior_bar, ssm_matched_prior_sim, ssm_n_bars
    )
    ptr_chunk_k_min, ptr_chunk_s_max = precompute_pointer_chunk_spans(
        times_ms,
        enc_lengths,
        t_before_ms,
        is_valid_step,
        q_chunk_size=q_chunk_size,
        w_look_ms=w_look_ms,
    )

    out_batch: dict[str, Any] = {
        "times_ms": times_ms,
        "beats": beats,
        "enc_lengths": enc_lengths,
        "prefix_ids": prefix_ids,
        "prefix_mask": prefix_mask,
        "step_type": step_type,
        "dec_lengths": dec_lengths,
        "target_k": target_k,
        "k_anchor": k_anchor,
        "t_before_ms": t_before_ms,
        "b_before": b_before,
        "t_after_ms": t_after_ms,
        "b_after": b_after,
        "chord_class": chord_class,
        "sustain_gate": sustain_gate,
        "sampled_sustain_gate": sampled_sustain_gate,
        "dur_beats": dur_beats,
        "ln_end_beats": ln_end_beats,
        "target_hitsound": target_hitsound,
        "target_volume": target_volume,
        "is_deco_ln": is_deco_ln,
        "step_bars": step_bars,
        "step_beat_in_bar": step_beat_in_bar,
        "step_meter": step_meter,
        "ssm_novelty": ssm_novelty,
        "ssm_matched_prior_bar": ssm_matched_prior_bar,
        "ssm_matched_prior_sim": ssm_matched_prior_sim,
        "ssm_n_bars": ssm_n_bars,
        "bar_boundary": bar_boundary,
        "v_nov_crossed": v_nov_crossed,
        **ssm_plan,
        "ptr_chunk_k_min": ptr_chunk_k_min,
        "ptr_chunk_s_max": ptr_chunk_s_max,
        "old_logp_ptr": old_logp_ptr,
        "old_logp_chord": old_logp_chord,
        "old_logp_sg": old_logp_sg,
        "old_logp_hs": old_logp_hs,
        "old_logp_vol": old_logp_vol,
    }
    if ssm_matched_prior_beat_sim is not None:
        out_batch["ssm_matched_prior_beat_sim"] = ssm_matched_prior_beat_sim
        out_batch["matched_prior_beat_sim"] = ssm_matched_prior_beat_sim
    if step_section_ids is not None:
        out_batch["step_section_ids"] = step_section_ids
    return out_batch


def _slice_grpo_batch(batch: Mapping[str, Any], indices: Sequence[int]) -> dict[str, Any]:
    """Slice a collated GRPO batch cleanly for micro-batching (recomputes SSM recall plan per slice)."""
    idx_t = torch.tensor(list(indices), dtype=torch.long)
    out: dict[str, Any] = {}
    skip_keys = {
        "ssm_q_idx", "ssm_k_idx", "ssm_q_mask", "ssm_k_mask", "ssm_group_sim", "ssm_chunk_group_id",
        "ptr_chunk_k_min", "ptr_chunk_s_max",
    }
    for k, v in batch.items():
        if k in skip_keys:
            continue
        if isinstance(v, Tensor):
            out[k] = v[idx_t]
        else:
            out[k] = v

    is_valid_step = out["step_type"] != STEP_PAD
    is_note_step = out["step_type"] == STEP_NOTE
    ssm_plan = precompute_ssm_recall_plan(
        is_note_step,
        out["step_bars"],
        out["ssm_matched_prior_bar"],
        out["ssm_matched_prior_sim"],
        out["ssm_n_bars"],
    )
    out.update(ssm_plan)
    # Trim chunk k_min per slice while preserving valid chunk spans
    out["ptr_chunk_k_min"] = batch["ptr_chunk_k_min"][:, idx_t]
    out["ptr_chunk_s_max"] = batch["ptr_chunk_s_max"]
    return out


def _merge_grpo_group_batches(
    groups: Sequence[Mapping[str, Any]],
    *,
    q_chunk_size: int,
    w_look_ms: float,
) -> tuple[dict[str, Any], Tensor, np.ndarray, list[tuple[int, int, int]]]:
    """Fuse multiple song groups into a single padded GRPO batch for 1-pass GPU PPO updates.

    Preserves exact per-song ``enc_lengths``, ``prefix_mask``, ``step_type``, ``ssm_n_bars``,
    and tail-replication invariants so per-group PPO loss & gradients are mathematically identical
    to sequential per-group evaluation.
    """
    n_groups = len(groups)
    assert n_groups >= 2
    sizes = [len(g["valid_adv"]) for g in groups]
    bsz = sum(sizes)

    max_l = max(int(g["full_batch"]["times_ms"].shape[1]) for g in groups)
    max_n = max(int(g["full_batch"]["step_type"].shape[1]) for g in groups)
    max_p = max(int(g["full_batch"]["prefix_ids"].shape[1]) for g in groups)
    max_bars = max(int(g["full_batch"]["ssm_novelty"].shape[1]) for g in groups)

    has_sec_ids = any("step_section_ids" in g["full_batch"] for g in groups)
    beat_sim_flags = ["ssm_matched_prior_beat_sim" in g["full_batch"] for g in groups]
    if any(beat_sim_flags) and not all(beat_sim_flags):
        raise ValueError("Cannot merge GRPO groups with mixed ssm_matched_prior_beat_sim presence")
    has_beat_sim = all(beat_sim_flags)
    max_meter = 4
    if has_beat_sim:
        max_meter = max(
            int(g["full_batch"]["ssm_matched_prior_beat_sim"].shape[2])
            for g in groups
        )

    enc_ref = groups[0]["enc_out"]
    d_model = int(enc_ref.shape[-1])
    merged_enc = torch.zeros((bsz, max_l, d_model), dtype=enc_ref.dtype, device=enc_ref.device)

    times_ms = torch.zeros((bsz, max_l), dtype=torch.float64)
    beats = torch.zeros((bsz, max_l), dtype=torch.float64)
    enc_lengths = torch.zeros((bsz,), dtype=torch.long)

    prefix_ids = torch.zeros((bsz, max_p), dtype=torch.long)
    prefix_mask = torch.zeros((bsz, max_p), dtype=torch.bool)

    step_type = torch.full((bsz, max_n), STEP_PAD, dtype=torch.long)
    dec_lengths = torch.zeros((bsz,), dtype=torch.long)
    target_k = torch.zeros((bsz, max_n), dtype=torch.long)
    k_anchor = torch.zeros((bsz, max_n), dtype=torch.long)
    t_before_ms = torch.zeros((bsz, max_n), dtype=torch.float64)
    b_before = torch.zeros((bsz, max_n), dtype=torch.float64)
    t_after_ms = torch.zeros((bsz, max_n), dtype=torch.float64)
    b_after = torch.zeros((bsz, max_n), dtype=torch.float64)
    chord_class = torch.zeros((bsz, max_n), dtype=torch.long)
    sustain_gate = torch.zeros((bsz, max_n, N_LANES), dtype=torch.bool)
    sampled_sustain_gate = torch.zeros((bsz, max_n, N_LANES), dtype=torch.bool)
    dur_beats = torch.zeros((bsz, max_n, N_LANES), dtype=torch.float32)
    ln_end_beats = torch.zeros((bsz, max_n, N_LANES), dtype=torch.float64)
    target_hitsound = torch.zeros((bsz, max_n), dtype=torch.long)
    target_volume = torch.zeros((bsz, max_n), dtype=torch.long)
    is_deco_ln = torch.zeros((bsz,), dtype=torch.bool)

    step_bars = torch.zeros((bsz, max_n), dtype=torch.long)
    step_beat_in_bar = torch.zeros((bsz, max_n), dtype=torch.float32)
    step_meter = torch.full((bsz, max_n), 4.0, dtype=torch.float32)

    ssm_novelty = torch.zeros((bsz, max_bars), dtype=torch.float32)
    ssm_matched_prior_bar = torch.full((bsz, max_bars), -1, dtype=torch.long)
    ssm_matched_prior_sim = torch.zeros((bsz, max_bars), dtype=torch.float32)
    ssm_n_bars = torch.zeros((bsz,), dtype=torch.long)
    ssm_matched_prior_beat_sim = (
        torch.zeros((bsz, max_bars, max_meter), dtype=torch.float32) if has_beat_sim else None
    )

    bar_boundary = torch.zeros((bsz, max_n), dtype=torch.float32)
    v_nov_crossed = torch.zeros((bsz, max_n), dtype=torch.float32)

    old_logp_ptr = torch.zeros((bsz, max_n), dtype=torch.float32)
    old_logp_chord = torch.zeros((bsz, max_n), dtype=torch.float32)
    old_logp_sg = torch.zeros((bsz, max_n, N_LANES), dtype=torch.float32)
    old_logp_hs = torch.zeros((bsz, max_n), dtype=torch.float32)
    old_logp_vol = torch.zeros((bsz, max_n), dtype=torch.float32)
    step_section_ids = torch.zeros((bsz, max_n, 3), dtype=torch.long) if has_sec_ids else None

    adv_parts: list[np.ndarray] = []
    spans: list[tuple[int, int, int]] = []  # (start_idx, end_idx, orig_n_v)
    row = 0

    for g in groups:
        fb = g["full_batch"]
        adv_g = np.asarray(g["valid_adv"], dtype=np.float32)
        n_v = int(adv_g.size)
        r0, r1 = row, row + n_v
        spans.append((r0, r1, n_v))
        adv_parts.append(adv_g)

        l_g = int(fb["times_ms"].shape[1])
        n_g = int(fb["step_type"].shape[1])
        p_g = int(fb["prefix_ids"].shape[1])
        b_g = int(fb["ssm_novelty"].shape[1])

        merged_enc[r0:r1, :l_g] = g["enc_out"].expand(n_v, -1, -1)
        times_ms[r0:r1, :l_g] = fb["times_ms"]
        beats[r0:r1, :l_g] = fb["beats"]
        if l_g < max_l and l_g > 0:
            times_ms[r0:r1, l_g:] = fb["times_ms"][:, -1:]
            beats[r0:r1, l_g:] = fb["beats"][:, -1:]
        enc_lengths[r0:r1] = fb["enc_lengths"]

        prefix_ids[r0:r1, :p_g] = fb["prefix_ids"]
        prefix_mask[r0:r1, :p_g] = fb["prefix_mask"]

        step_type[r0:r1, :n_g] = fb["step_type"]
        dec_lengths[r0:r1] = fb["dec_lengths"]
        target_k[r0:r1, :n_g] = fb["target_k"]
        k_anchor[r0:r1, :n_g] = fb["k_anchor"]
        t_before_ms[r0:r1, :n_g] = fb["t_before_ms"]
        b_before[r0:r1, :n_g] = fb["b_before"]
        t_after_ms[r0:r1, :n_g] = fb["t_after_ms"]
        b_after[r0:r1, :n_g] = fb["b_after"]
        chord_class[r0:r1, :n_g] = fb["chord_class"]
        sustain_gate[r0:r1, :n_g] = fb["sustain_gate"]
        sampled_sustain_gate[r0:r1, :n_g] = fb["sampled_sustain_gate"]
        dur_beats[r0:r1, :n_g] = fb["dur_beats"]
        ln_end_beats[r0:r1, :n_g] = fb["ln_end_beats"]
        target_hitsound[r0:r1, :n_g] = fb["target_hitsound"]
        target_volume[r0:r1, :n_g] = fb["target_volume"]
        is_deco_ln[r0:r1] = fb["is_deco_ln"]

        step_bars[r0:r1, :n_g] = fb["step_bars"]
        step_beat_in_bar[r0:r1, :n_g] = fb["step_beat_in_bar"]
        step_meter[r0:r1, :n_g] = fb["step_meter"]
        bar_boundary[r0:r1, :n_g] = fb["bar_boundary"]
        v_nov_crossed[r0:r1, :n_g] = fb["v_nov_crossed"]

        old_logp_ptr[r0:r1, :n_g] = fb["old_logp_ptr"]
        old_logp_chord[r0:r1, :n_g] = fb["old_logp_chord"]
        old_logp_sg[r0:r1, :n_g] = fb["old_logp_sg"]
        old_logp_hs[r0:r1, :n_g] = fb["old_logp_hs"]
        old_logp_vol[r0:r1, :n_g] = fb["old_logp_vol"]

        if step_section_ids is not None and "step_section_ids" in fb and n_g > 0:
            step_section_ids[r0:r1, :n_g] = fb["step_section_ids"]

        if n_g < max_n and n_g > 0:
            k_anchor[r0:r1, n_g:] = fb["k_anchor"][:, -1:]
            t_after_ms[r0:r1, n_g:] = fb["t_after_ms"][:, -1:]
            b_after[r0:r1, n_g:] = fb["b_after"][:, -1:]
            t_before_ms[r0:r1, n_g:] = fb["t_after_ms"][:, -1:]
            b_before[r0:r1, n_g:] = fb["b_after"][:, -1:]
            step_bars[r0:r1, n_g:] = fb["step_bars"][:, -1:]

        ssm_novelty[r0:r1, :b_g] = fb["ssm_novelty"]
        ssm_matched_prior_bar[r0:r1, :b_g] = fb["ssm_matched_prior_bar"]
        ssm_matched_prior_sim[r0:r1, :b_g] = fb["ssm_matched_prior_sim"]
        ssm_n_bars[r0:r1] = fb["ssm_n_bars"]
        if ssm_matched_prior_beat_sim is not None and b_g > 0:
            bs_g = fb["ssm_matched_prior_beat_sim"]
            m_g = int(bs_g.shape[2])
            ssm_matched_prior_beat_sim[r0:r1, :b_g, :m_g] = bs_g

        row = r1

    is_valid_step = step_type != STEP_PAD
    is_note_step = step_type == STEP_NOTE
    ssm_plan = precompute_ssm_recall_plan(
        is_note_step, step_bars, ssm_matched_prior_bar, ssm_matched_prior_sim, ssm_n_bars
    )
    ptr_chunk_k_min, ptr_chunk_s_max = precompute_pointer_chunk_spans(
        times_ms,
        enc_lengths,
        t_before_ms,
        is_valid_step,
        q_chunk_size=q_chunk_size,
        w_look_ms=w_look_ms,
    )

    merged: dict[str, Any] = {
        "times_ms": times_ms,
        "beats": beats,
        "enc_lengths": enc_lengths,
        "prefix_ids": prefix_ids,
        "prefix_mask": prefix_mask,
        "step_type": step_type,
        "dec_lengths": dec_lengths,
        "target_k": target_k,
        "k_anchor": k_anchor,
        "t_before_ms": t_before_ms,
        "b_before": b_before,
        "t_after_ms": t_after_ms,
        "b_after": b_after,
        "chord_class": chord_class,
        "sustain_gate": sustain_gate,
        "sampled_sustain_gate": sampled_sustain_gate,
        "dur_beats": dur_beats,
        "ln_end_beats": ln_end_beats,
        "target_hitsound": target_hitsound,
        "target_volume": target_volume,
        "is_deco_ln": is_deco_ln,
        "step_bars": step_bars,
        "step_beat_in_bar": step_beat_in_bar,
        "step_meter": step_meter,
        "ssm_novelty": ssm_novelty,
        "ssm_matched_prior_bar": ssm_matched_prior_bar,
        "ssm_matched_prior_sim": ssm_matched_prior_sim,
        "ssm_n_bars": ssm_n_bars,
        "bar_boundary": bar_boundary,
        "v_nov_crossed": v_nov_crossed,
        **ssm_plan,
        "ptr_chunk_k_min": ptr_chunk_k_min,
        "ptr_chunk_s_max": ptr_chunk_s_max,
        "old_logp_ptr": old_logp_ptr,
        "old_logp_chord": old_logp_chord,
        "old_logp_sg": old_logp_sg,
        "old_logp_hs": old_logp_hs,
        "old_logp_vol": old_logp_vol,
    }
    if ssm_matched_prior_beat_sim is not None:
        merged["ssm_matched_prior_beat_sim"] = ssm_matched_prior_beat_sim
        merged["matched_prior_beat_sim"] = ssm_matched_prior_beat_sim
    if step_section_ids is not None:
        merged["step_section_ids"] = step_section_ids

    merged_adv = np.concatenate(adv_parts, axis=0)
    return merged, merged_enc, merged_adv, spans


def _move_grpo_batch(batch: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {}
    moved_cache: dict[int, Tensor] = {}
    for k, v in batch.items():
        if isinstance(v, Tensor) and k != "ptr_chunk_k_min":
            vid = id(v)
            mv = moved_cache.get(vid)
            if mv is None:
                mv = v.to(device=device, non_blocking=(device.type == "cuda"))
                moved_cache[vid] = mv
            out[k] = mv
        else:
            out[k] = v
    return out


def _categorical_logp_and_kl(
    logits_pol: Tensor,
    logits_ref: Tensor,
    target: Tensor,
    *,
    temperature: float,
    legal_mask: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Return exact taken-action ``logp`` and exact analytical ``KL(pi_pol || pi_ref)`` in fp32."""
    inv_t = 1.0 / float(temperature)
    lp_pol = F.log_softmax(logits_pol.float() * inv_t, dim=-1)
    lp_ref = F.log_softmax(logits_ref.float() * inv_t, dim=-1)
    logp = lp_pol.gather(-1, target.unsqueeze(-1)).squeeze(-1)

    p_pol = lp_pol.exp()
    diff = lp_pol - lp_ref
    if legal_mask is not None:
        kl_terms = torch.where(legal_mask, p_pol * diff, torch.zeros_like(diff))
    else:
        kl_terms = p_pol * diff
    kl = kl_terms.sum(dim=-1).clamp_min(0.0)
    return logp, kl


def _chunked_pointer_logp_and_kl(
    pol_dec: LiquidDecoder,
    ref_dec: LiquidDecoder,
    h_prev_pol: Tensor,
    enc_k_pol: Tensor,
    h_prev_ref: Tensor,
    enc_k_ref: Tensor,
    batch: Mapping[str, Any],
    *,
    temperature: float,
) -> tuple[Tensor, Tensor]:
    """Compute exact chunked pointer ``logp (B, N)`` and exact analytical ``KL(pi_pol || pi_ref) (B, N)``."""
    bsz, n_steps, _ = h_prev_pol.shape
    device = h_prev_pol.device
    if n_steps == 0:
        empty = torch.empty((bsz, 0), dtype=torch.float32, device=device)
        return empty, empty

    times_ms = batch["times_ms"].to(device=device, dtype=torch.float64)
    beats = batch["beats"].to(device=device, dtype=torch.float64)
    enc_lengths = batch["enc_lengths"].to(device=device, dtype=torch.long)
    t_before_ms = batch["t_before_ms"].to(device=device, dtype=torch.float64)
    b_before = batch["b_before"].to(device=device, dtype=torch.float64)
    step_type = batch["step_type"].to(device=device, dtype=torch.long)
    target_k = batch["target_k"].to(device=device, dtype=torch.long)
    is_valid = step_type != STEP_PAD

    ptr_chunk_k_min = batch.get("ptr_chunk_k_min")
    ptr_chunk_s_max = batch.get("ptr_chunk_s_max")
    if ptr_chunk_k_min is None or ptr_chunk_s_max is None:
        chunk_k_min_cpu, chunk_s_max_seq = precompute_pointer_chunk_spans(
            times_ms,
            enc_lengths,
            t_before_ms,
            is_valid,
            q_chunk_size=pol_dec.q_chunk_size,
            eps_min_ms=pol_dec.eps_min_ms,
            w_look_ms=pol_dec.w_look_ms,
        )
    else:
        chunk_k_min_cpu = ptr_chunk_k_min
        chunk_s_max_seq = ptr_chunk_s_max

    q_pol = pol_dec.project_pointer_query(h_prev_pol)
    out_dtype = q_pol.dtype
    mask_val = dtype_mask_value(out_dtype)
    enc_k_pol_d = enc_k_pol.to(dtype=out_dtype)
    k_skip_pol = pol_dec.ptr_k_skip.to(device=device, dtype=out_dtype)
    k_eos_pol = pol_dec.ptr_k_eos.to(device=device, dtype=out_dtype)

    with torch.no_grad():
        q_ref = ref_dec.project_pointer_query(h_prev_ref).to(dtype=out_dtype)
        enc_k_ref_d = enc_k_ref.to(dtype=out_dtype)
        k_skip_ref = ref_dec.ptr_k_skip.to(device=device, dtype=out_dtype)
        k_eos_ref = ref_dec.ptr_k_eos.to(device=device, dtype=out_dtype)

    seq_l = times_ms.shape[1]
    n_int = max(0, seq_l - 1)
    batch_idx = torch.arange(bsz, device=device, dtype=torch.long).unsqueeze(1)
    chunk_k_min_dev = chunk_k_min_cpu.to(device=device, dtype=torch.long)
    q_sz = max(1, pol_dec.q_chunk_size)

    logp_chunks: list[Tensor] = []
    kl_chunks: list[Tensor] = []

    for c_idx, q0 in enumerate(range(0, n_steps, q_sz)):
        q1 = min(n_steps, q0 + q_sz)
        qp_c = q_pol[:, q0:q1, :]
        qr_c = q_ref[:, q0:q1, :]
        t_cur_c = t_before_ms[:, q0:q1].unsqueeze(-1)
        b_cur_c = b_before[:, q0:q1].unsqueeze(-1)
        st_c = step_type[:, q0:q1]
        tk_c = target_k[:, q0:q1]
        valid_c = is_valid[:, q0:q1]

        s_skip_p = (qp_c * k_skip_pol).sum(dim=-1, keepdim=True) * pol_dec._ptr_scale
        s_eos_p = (qp_c * k_eos_pol).sum(dim=-1, keepdim=True) * pol_dec._ptr_scale
        with torch.no_grad():
            s_skip_r = (qr_c * k_skip_ref).sum(dim=-1, keepdim=True) * ref_dec._ptr_scale
            s_eos_r = (qr_c * k_eos_ref).sum(dim=-1, keepdim=True) * ref_dec._ptr_scale

        if n_int == 0:
            logits_p = torch.cat([torch.full_like(s_skip_p, mask_val), s_eos_p], dim=-1)
            logits_r = torch.cat([torch.full_like(s_skip_r, mask_val), s_eos_r], dim=-1)
            local_tgt = torch.where(st_c == STEP_SKIP, 0, 1).to(dtype=torch.long)
            legal_c = torch.zeros_like(logits_p, dtype=torch.bool)
            legal_c[..., 1] = True
        else:
            s_max = int(chunk_s_max_seq[c_idx])
            k_min_b = chunk_k_min_dev[c_idx]
            offsets = torch.arange(s_max, device=device, dtype=torch.long)
            k_unclamped = k_min_b.unsqueeze(1) + offsets.unsqueeze(0)
            k_clamped = k_unclamped.clamp(0, n_int - 1)

            t_left = times_ms[batch_idx, k_clamped].unsqueeze(1)
            t_right = times_ms[batch_idx, k_clamped + 1].unsqueeze(1)
            b_left = beats[batch_idx, k_clamped].unsqueeze(1)
            dt_ms = (t_left - t_cur_c).clamp_min(0.0).to(dtype=torch.float32)
            db = (b_left - b_cur_c).clamp_min(0.0).to(dtype=torch.float32)
            log_dt = torch.log1p(dt_ms)

            valid_k = (k_unclamped < (enc_lengths.unsqueeze(1) - 1)).unsqueeze(1) & (t_right > t_left)
            in_window = (
                valid_k
                & (t_right > (t_cur_c + pol_dec.eps_min_ms))
                & (t_left <= (t_cur_c + pol_dec.w_look_ms))
            )
            has_any = in_window.any(dim=-1, keepdim=True)

            k_span_p = enc_k_pol_d[batch_idx, k_clamped]
            dot_p = torch.bmm(qp_c, k_span_p.transpose(1, 2)) * pol_dec._ptr_scale
            bias_tp = _interp_1d_table(pol_dec.bias_t_table, log_dt, PTR_BIAS_T_MAX).to(dtype=out_dtype)
            bias_bp = _interp_1d_table(pol_dec.bias_b_table, db, PTR_BIAS_B_MAX).to(dtype=out_dtype)
            scores_p = (dot_p + bias_tp + bias_bp).masked_fill(~in_window, mask_val)
            s_skip_pm = torch.where(has_any, s_skip_p, torch.full_like(s_skip_p, mask_val))
            logits_p = torch.cat([scores_p, s_skip_pm, s_eos_p], dim=-1)

            with torch.no_grad():
                k_span_r = enc_k_ref_d[batch_idx, k_clamped]
                dot_r = torch.bmm(qr_c, k_span_r.transpose(1, 2)) * ref_dec._ptr_scale
                bias_tr = _interp_1d_table(ref_dec.bias_t_table, log_dt, PTR_BIAS_T_MAX).to(dtype=out_dtype)
                bias_br = _interp_1d_table(ref_dec.bias_b_table, db, PTR_BIAS_B_MAX).to(dtype=out_dtype)
                scores_r = (dot_r + bias_tr + bias_br).masked_fill(~in_window, mask_val)
                s_skip_rm = torch.where(has_any, s_skip_r, torch.full_like(s_skip_r, mask_val))
                logits_r = torch.cat([scores_r, s_skip_rm, s_eos_r], dim=-1)

            eos_legal = torch.ones_like(has_any, dtype=torch.bool)
            legal_c = torch.cat([in_window, has_any, eos_legal], dim=-1)

            note_local = (tk_c - k_min_b.unsqueeze(1)).clamp(0, s_max - 1)
            local_tgt = torch.where(
                st_c == STEP_NOTE,
                note_local,
                torch.where(st_c == STEP_SKIP, s_max, s_max + 1),
            ).to(dtype=torch.long)

        lp_c, kl_c = _categorical_logp_and_kl(
            logits_p, logits_r, local_tgt, temperature=temperature, legal_mask=legal_c
        )
        logp_chunks.append(torch.where(valid_c, lp_c, torch.zeros_like(lp_c)))
        kl_chunks.append(torch.where(valid_c, kl_c, torch.zeros_like(kl_c)))

    return torch.cat(logp_chunks, dim=1), torch.cat(kl_chunks, dim=1)


def evaluate_grpo_policy_and_kl(
    policy_decoder: LiquidDecoder,
    ref_decoder: LiquidDecoder,
    enc_out: Tensor,
    batch: Mapping[str, Any],
    *,
    temperature: float = 0.9,
    sustain_pos_weight: float = 4.0,
    release_buf_b: float = INFERENCE_RELEASE_BUF_BEATS,
    min_same_lane_ms: float = SAME_LANE_REFRACTORY_MS,
) -> dict[str, Tensor]:
    """Compute exact parallel log-probs & analytical KL across all discrete GRPO heads (dropout OFF)."""
    was_pol_train = policy_decoder.training
    was_ref_train = ref_decoder.training
    policy_decoder.eval()
    ref_decoder.eval()
    try:
        device = enc_out.device
        batch_d = dict(batch)

        pb_pol = policy_decoder._run_phase_b_parallel(enc_out, batch_d)
        logits_chord_raw_p, logits_sg_p, _, logits_hs_p, logits_vol_p = policy_decoder.compute_step_heads(
            pb_pol["h_pre"], pb_pol["e_anchor"], pb_pol["chord_class"]
        )
        enc_k_pol = policy_decoder.project_encoder_keys(enc_out)

        with torch.no_grad():
            pb_ref = ref_decoder._run_phase_b_parallel(enc_out, batch_d)
            logits_chord_raw_r, logits_sg_r, _, logits_hs_r, logits_vol_r = ref_decoder.compute_step_heads(
                pb_ref["h_pre"], pb_ref["e_anchor"], pb_ref["chord_class"]
            )
            enc_k_ref = ref_decoder.project_encoder_keys(enc_out)

        is_valid = pb_pol["is_valid_step"]
        is_note = pb_pol["is_note_step"]
        chord_tgt = pb_pol["chord_class"].clamp(0, N_CHORD_CLASSES - 1)

        # Pointer (all valid steps: note + SKIP_BREAK + EOS)
        logp_ptr, kl_ptr = _chunked_pointer_logp_and_kl(
            policy_decoder,
            ref_decoder,
            pb_pol["h_prev"],
            enc_k_pol,
            pb_ref["h_prev"],
            enc_k_ref,
            batch_d,
            temperature=temperature,
        )

        # Chord (note steps only, exact inference release_buf_b + 25 ms same-lane refractory mask!)
        active_lanes = chord_class_to_lane_mask(chord_tgt) & is_note.unsqueeze(-1)
        t_after_ms_t: Tensor | None = None
        lane_last_tap_prev: Tensor | None = None
        if float(min_same_lane_ms) > 0.0 and "t_after_ms" in batch_d:
            t_after_ms_t = batch_d["t_after_ms"].to(device=device, dtype=torch.float64)
            lane_last_tap_prev = compute_causal_lane_last_tap_ms(t_after_ms_t, is_note, active_lanes)
        legal_chord_mask, _ = compute_chord_legality_mask(
            pb_pol["lane_hold_end_b_prev"],
            pb_pol["b_after"],
            release_buf_b=float(release_buf_b),
            lane_last_tap_ms_prev=lane_last_tap_prev,
            cur_t_ms=t_after_ms_t,
            min_same_lane_ms=float(min_same_lane_ms),
        )
        logits_chord_p = apply_legality_mask(logits_chord_raw_p, legal_chord_mask)
        logits_chord_r = apply_legality_mask(logits_chord_raw_r, legal_chord_mask)
        logp_chord, kl_chord = _categorical_logp_and_kl(
            logits_chord_p, logits_chord_r, chord_tgt, temperature=temperature, legal_mask=legal_chord_mask
        )
        logp_chord = torch.where(is_note, logp_chord, torch.zeros_like(logp_chord))
        kl_chord = torch.where(is_note, kl_chord, torch.zeros_like(kl_chord))

        # Hitsound & Volume (note steps only)
        tgt_hs = batch_d["target_hitsound"].to(device=device, dtype=torch.long).clamp(0, 7)
        tgt_vol = batch_d["target_volume"].to(device=device, dtype=torch.long).clamp(0, 4)
        logp_hs, kl_hs = _categorical_logp_and_kl(logits_hs_p, logits_hs_r, tgt_hs, temperature=temperature)
        logp_vol, kl_vol = _categorical_logp_and_kl(logits_vol_p, logits_vol_r, tgt_vol, temperature=temperature)
        logp_hs = torch.where(is_note, logp_hs, torch.zeros_like(logp_hs))
        kl_hs = torch.where(is_note, kl_hs, torch.zeros_like(kl_hs))
        logp_vol = torch.where(is_note, logp_vol, torch.zeros_like(logp_vol))
        kl_vol = torch.where(is_note, kl_vol, torch.zeros_like(kl_vol))

        # Sustain gate (unscaled debiased Bernoulli strictly masked to is_note & is_deco_ln & active_lane!)
        is_deco_ln = batch_d["is_deco_ln"].to(device=device, dtype=torch.bool).view(-1, 1, 1)
        gate_mask = active_lanes & is_deco_ln
        samp_sg = batch_d["sampled_sustain_gate"].to(device=device, dtype=torch.bool)

        log_pw = math.log(float(sustain_pos_weight))
        z_pol = logits_sg_p.float() - log_pw
        z_ref = logits_sg_r.float() - log_pw

        lp_pol_1 = F.logsigmoid(z_pol)
        lp_pol_0 = F.logsigmoid(-z_pol)
        lp_ref_1 = F.logsigmoid(z_ref)
        lp_ref_0 = F.logsigmoid(-z_ref)
        logp_sg_raw = torch.where(samp_sg, lp_pol_1, lp_pol_0)
        p_sg = torch.sigmoid(z_pol)
        kl_sg_raw = (p_sg * (lp_pol_1 - lp_ref_1) + (1.0 - p_sg) * (lp_pol_0 - lp_ref_0)).clamp_min(0.0)

        logp_sg = torch.where(gate_mask, logp_sg_raw, torch.zeros_like(logp_sg_raw))
        kl_sg = torch.where(gate_mask, kl_sg_raw, torch.zeros_like(kl_sg_raw))

        return {
            "logp_ptr": logp_ptr,
            "kl_ptr": kl_ptr,
            "logp_chord": logp_chord,
            "kl_chord": kl_chord,
            "logp_sg": logp_sg,
            "kl_sg": kl_sg,
            "logp_hs": logp_hs,
            "kl_hs": kl_hs,
            "logp_vol": logp_vol,
            "kl_vol": kl_vol,
            "is_valid_step": is_valid,
            "is_note_step": is_note,
            "sustain_gate_mask": gate_mask,
        }
    finally:
        if was_pol_train:
            policy_decoder.train()
        if was_ref_train:
            ref_decoder.train()


# ---------------------------------------------------------------------------
# GRPO Group Advantages, Token-Level Clipped Objective & Online Kill-Switch
# ---------------------------------------------------------------------------


def compute_grpo_group_advantages(
    rewards: Sequence[float],
    *,
    eps: float = 1e-6,
    clip_adv: float = 5.0,
) -> np.ndarray:
    """Compute zero-variance-safe group-normalized advantages ``(R_g - mean) / std``."""
    arr = np.asarray(rewards, dtype=np.float64)
    if arr.size == 0:
        return np.zeros((0,), dtype=np.float32)
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    if (not math.isfinite(std)) or std < float(eps):
        return np.zeros(arr.shape, dtype=np.float32)
    adv = np.clip((arr - mean) / (std + float(eps)), -float(clip_adv), float(clip_adv))
    return adv.astype(np.float32)


@dataclass(frozen=True)
class GrpoLossBreakdown:
    total: Tensor
    policy_loss: Tensor
    kl_loss: Tensor
    mean_kl: Tensor
    clip_frac: Tensor
    active_tokens: Tensor


def _head_ppo_kl_sums(
    logp_new: Tensor,
    logp_old: Tensor,
    kl: Tensor,
    mask: Tensor,
    adv_b: Tensor,
    clip_eps: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return ``(pg_sum, kl_sum, clipped_count, token_count)`` for one discrete head."""
    m_f = mask.float()
    log_ratio = (logp_new - logp_old).clamp(-20.0, 20.0)
    ratio = torch.exp(log_ratio)
    ratio_clamped = torch.clamp(ratio, 1.0 - float(clip_eps), 1.0 + float(clip_eps))

    adv_view = adv_b.view(-1, *([1] * (logp_new.ndim - 1)))
    surr1 = ratio * adv_view
    surr2 = ratio_clamped * adv_view
    pg_per = -torch.minimum(surr1, surr2)

    pg_sum = (pg_per * m_f).sum()
    kl_sum = (kl * m_f).sum()
    clipped = ((ratio - ratio_clamped).abs() > 1e-6).float() * m_f
    return pg_sum, kl_sum, clipped.sum(), m_f.sum()


def compute_v4_grpo_loss(
    eval_out: Mapping[str, Tensor],
    batch: Mapping[str, Any],
    *,
    advantages: Tensor,
    clip_eps: float = 0.2,
    beta_kl: float = 0.05,
) -> GrpoLossBreakdown:
    """Compute exact token-level GRPO clipped surrogate + exact analytical KL over all masked discrete heads."""
    device = eval_out["logp_ptr"].device
    adv = advantages.to(device=device, dtype=torch.float32)

    valid_m = eval_out["is_valid_step"]
    note_m = eval_out["is_note_step"]
    gate_m = eval_out["sustain_gate_mask"]

    heads = [
        (eval_out["logp_ptr"], batch["old_logp_ptr"].to(device=device), eval_out["kl_ptr"], valid_m),
        (eval_out["logp_chord"], batch["old_logp_chord"].to(device=device), eval_out["kl_chord"], note_m),
        (eval_out["logp_sg"], batch["old_logp_sg"].to(device=device), eval_out["kl_sg"], gate_m),
        (eval_out["logp_hs"], batch["old_logp_hs"].to(device=device), eval_out["kl_hs"], note_m),
        (eval_out["logp_vol"], batch["old_logp_vol"].to(device=device), eval_out["kl_vol"], note_m),
    ]

    pg_tot = torch.zeros((), dtype=torch.float32, device=device)
    kl_tot = torch.zeros((), dtype=torch.float32, device=device)
    clip_tot = torch.zeros((), dtype=torch.float32, device=device)
    tok_tot = torch.zeros((), dtype=torch.float32, device=device)

    for lp_new, lp_old, kl_h, m_h in heads:
        pg_s, kl_s, cl_s, tk_s = _head_ppo_kl_sums(lp_new, lp_old, kl_h, m_h, adv, clip_eps)
        pg_tot = pg_tot + pg_s
        kl_tot = kl_tot + kl_s
        clip_tot = clip_tot + cl_s
        tok_tot = tok_tot + tk_s

    denom = tok_tot.clamp_min(1.0)
    policy_loss = pg_tot / denom
    mean_kl = kl_tot / denom
    kl_loss = float(beta_kl) * mean_kl
    total = policy_loss + kl_loss
    clip_frac = clip_tot / denom
    return GrpoLossBreakdown(
        total=total,
        policy_loss=policy_loss,
        kl_loss=kl_loss,
        mean_kl=mean_kl,
        clip_frac=clip_frac,
        active_tokens=tok_tot,
    )


class OnlineLayerAKillSwitch:
    """Rolling-window Layer-A divergence + KL ceiling kill-switch guarding against Critic Goodharting."""

    def __init__(
        self,
        calibration: CalibrationConfig,
        *,
        window_size: int = 24,
        consecutive_patience: int = 3,
        max_kl_abort: float = 0.50,
    ) -> None:
        q = calibration.layer_a_quantiles
        self.prec_min = float(q.get("prec_no_air", {}).get("p10", 0.08))
        self.anchor_max = float(q.get("anchor_excess_ratio", {}).get("p90", 0.50))
        wrist_p90 = float(q.get("wrist_degen_ratio", {}).get("p90", 0.0))
        wrist_p99 = float(q.get("wrist_degen_ratio", {}).get("p99", 0.01))
        self.wrist_max = max(wrist_p90, wrist_p99, 0.005)
        self.gap_p90_max = float(q.get("max_active_gap_beats", {}).get("p90", 12.0))
        self.gap_p99_max = float(calibration.active_hole_p99_beats)
        self.max_kl_abort = float(max_kl_abort)
        self.window_size = max(1, int(window_size))
        self.patience = max(1, int(consecutive_patience))

        self._prec: deque[float] = deque(maxlen=self.window_size)
        self._anchor: deque[float] = deque(maxlen=self.window_size)
        self._wrist: deque[float] = deque(maxlen=self.window_size)
        self._gap: deque[float] = deque(maxlen=self.window_size)
        self._kl: deque[float] = deque(maxlen=self.window_size)
        self._streak = 0

    def record_step(
        self,
        diagnostics_list: Sequence[OfflineDiagnostics],
        *,
        mean_kl: float,
    ) -> tuple[bool, str]:
        """Record one GRPO step's diagnostics & KL; returns ``(tripped, reason)``."""
        for d in diagnostics_list:
            self._prec.append(float(d.prec_no_air))
            self._anchor.append(float(d.anchor_excess_ratio))
            self._wrist.append(float(d.wrist_degen_ratio))
            self._gap.append(float(d.max_active_gap_beats))
        self._kl.append(float(mean_kl))

        if len(self._prec) < self.window_size:
            return False, ""

        reasons: list[str] = []
        m_prec = float(np.mean(self._prec))
        m_anc = float(np.mean(self._anchor))
        m_wri = float(np.mean(self._wrist))
        med_gap = float(np.median(self._gap))
        mean_gap = float(np.mean(self._gap))
        m_kl = float(np.mean(self._kl))

        if m_prec < self.prec_min:
            reasons.append(f"prec_no_air={m_prec:.4f} < P10({self.prec_min:.4f})")
        if m_anc > self.anchor_max:
            reasons.append(f"anchor_excess={m_anc:.4f} > P90({self.anchor_max:.4f})")
        if m_wri > self.wrist_max:
            reasons.append(f"wrist_degen={m_wri:.4f} > cap({self.wrist_max:.4f})")
        if med_gap > self.gap_p90_max:
            reasons.append(f"median_active_gap={med_gap:.2f} > P90({self.gap_p90_max:.2f})")
        if mean_gap > self.gap_p99_max:
            reasons.append(f"mean_active_gap={mean_gap:.2f} > P99({self.gap_p99_max:.2f})")
        if (not math.isfinite(m_kl)) or m_kl > self.max_kl_abort:
            reasons.append(f"mean_kl={m_kl:.4f} > max_kl({self.max_kl_abort:.4f})")

        if reasons:
            self._streak += 1
            if self._streak >= self.patience:
                return True, "; ".join(reasons)
        else:
            self._streak = 0
        return False, ""


# ---------------------------------------------------------------------------
# Single-Song GRPO Rollout + Bridged Reward + Update Primitives
# ---------------------------------------------------------------------------


def _balance_major_groups_subset(
    prompt_rows: Sequence[Any],
    base_weights: np.ndarray,
    indices: Sequence[int],
    *,
    equalize_other_bucket: bool = False,
) -> np.ndarray:
    """Return normalized probabilities over ``indices`` balancing major styles equally."""
    sub_n = len(indices)
    if sub_n == 0:
        return np.zeros((0,), dtype=np.float64)
    w_sub = np.asarray([float(base_weights[i]) for i in indices], dtype=np.float64)
    tot = float(np.sum(w_sub))
    if (not math.isfinite(tot)) or tot <= 0.0:
        return np.full((sub_n,), 1.0 / float(sub_n), dtype=np.float64)

    groups: dict[str, list[int]] = {}
    other_local: list[int] = []
    for loc_i, orig_i in enumerate(indices):
        raw_m = getattr(prompt_rows[orig_i], "style_major", None)
        m = str(raw_m).strip().lower() if raw_m is not None else ""
        if m in ("stream", "chordstream", "jacks"):
            groups.setdefault(m, []).append(loc_i)
        else:
            other_local.append(loc_i)

    if equalize_other_bucket:
        buckets: list[list[int]] = [
            idxs for idxs in groups.values() if float(np.sum(w_sub[idxs])) > 0.0
        ]
        if other_local and float(np.sum(w_sub[other_local])) > 0.0:
            buckets.append(other_local)
        if len(buckets) < 2:
            return w_sub / tot
        probs = np.zeros((sub_n,), dtype=np.float64)
        per_b = 1.0 / float(len(buckets))
        for idxs in buckets:
            gw = float(np.sum(w_sub[idxs]))
            probs[idxs] = per_b * (w_sub[idxs] / gw)
        s = float(np.sum(probs))
        return (probs / s) if s > 0.0 else (w_sub / tot)

    if len(groups) < 2:
        return w_sub / tot

    probs = np.zeros((sub_n,), dtype=np.float64)
    other_mass = 0.0
    if other_local:
        other_w = float(np.sum(w_sub[other_local]))
        other_mass = min(0.15, other_w / tot)
        if other_w > 0.0:
            probs[other_local] = other_mass * (w_sub[other_local] / other_w)

    rem_mass = 1.0 - other_mass
    active_groups = [idxs for idxs in groups.values() if float(np.sum(w_sub[idxs])) > 0.0]
    if not active_groups:
        return w_sub / tot
    per_group_mass = rem_mass / float(len(active_groups))
    for idxs in active_groups:
        gw = float(np.sum(w_sub[idxs]))
        probs[idxs] = per_group_mass * (w_sub[idxs] / gw)

    s = float(np.sum(probs))
    return (probs / s) if s > 0.0 else (w_sub / tot)


def compute_style_balanced_probs(
    prompt_rows: Sequence[Any],
    base_weights: np.ndarray,
    *,
    target_tech_prompt_frac: float | None = None,
) -> np.ndarray:
    """Reweight GRPO prompt probabilities for 1:1:1 major balance + optional v4.4 Tech quota."""
    w = np.asarray(base_weights, dtype=np.float64)
    n = len(prompt_rows)
    if n == 0 or w.ndim != 1 or w.size != n:
        raise ValueError(f"Expected matching non-empty 1D prompt_rows ({n}) and base_weights (shape={w.shape})")
    w = np.where(np.isfinite(w) & (w > 0.0), w, 0.0)
    total_w = float(np.sum(w))
    if (not math.isfinite(total_w)) or total_w <= 0.0:
        return np.full((n,), 1.0 / float(n), dtype=np.float64)

    tech_frac = float(target_tech_prompt_frac) if target_tech_prompt_frac is not None else 0.0
    if 0.0 < tech_frac < 1.0:
        tech_idxs = [i for i, r in enumerate(prompt_rows) if bool(getattr(r, "style_tech", False)) and w[i] > 0.0]
        nontech_idxs = [i for i, r in enumerate(prompt_rows) if (not bool(getattr(r, "style_tech", False))) and w[i] > 0.0]
        if tech_idxs and nontech_idxs:
            probs = np.zeros((n,), dtype=np.float64)
            # Balance tech subset across stream+tech, chordstream+tech, jacks+tech, and standalone tech
            p_tech = _balance_major_groups_subset(
                prompt_rows, w, tech_idxs, equalize_other_bucket=True
            )
            p_nontech = _balance_major_groups_subset(
                prompt_rows, w, nontech_idxs, equalize_other_bucket=False
            )
            probs[tech_idxs] = tech_frac * p_tech
            probs[nontech_idxs] = (1.0 - tech_frac) * p_nontech
            s = float(np.sum(probs))
            return (probs / s) if s > 0.0 else (w / total_w)

    return _balance_major_groups_subset(
        prompt_rows, w, list(range(n)), equalize_other_bucket=False
    )


def score_grpo_rollout_bridged(
    engine: GrpoRewardEngine,
    eval_chart: Any,
    salience: AudioSalience,
    audio_ssm: AudioSSMResult,
    *,
    sample_rate: int = 48000,
    target_zero_lag_ms: float = TARGET_ZERO_LAG_MS,
    structure: StructureFeatures | None = None,
    reward_profile: Literal["v4.3", "v4.3.1", "v4.4"] = "v4.3",
    drums_3band_100hz: np.ndarray | None = None,
    matched_prior_beat_sim: np.ndarray | None = None,
    precomputed_diag: OfflineDiagnostics | None = None,
) -> GrpoRewardOutput:
    """Score a 0 ms-aligned GRPO rollout with Wave-2/v4.4 diagnostics + bridged CraftCriticV4."""
    eff_d3 = drums_3band_100hz if drums_3band_100hz is not None else getattr(salience, "drums_3band_100hz", None)
    eff_bsim = (
        matched_prior_beat_sim
        if matched_prior_beat_sim is not None
        else getattr(audio_ssm, "matched_prior_beat_sim", None)
    )
    diag = (
        precomputed_diag
        if precomputed_diag is not None
        else _compute_offline_diagnostics_compat(
            eval_chart,
            sample_rate=sample_rate,
            audio_ssm=audio_ssm,
            salience=salience,
            structure=structure,
            drums_3band_100hz=eff_d3,
            matched_prior_beat_sim=eff_bsim,
        )
    )
    r_craft = score_rollout_with_critic_bridge(
        engine._critic,  # gate-verified CraftCriticV4 loaded via from_verified_gate
        eval_chart,
        salience,
        audio_ssm,
        engine.calibration,
        target_zero_lag_ms=target_zero_lag_ms,
        structure=structure,
        drums_3band_100hz=eff_d3,
        matched_prior_beat_sim=eff_bsim,
    )
    has_active = bool(np.any(salience.active_mask))
    return compute_grpo_reward(
        eval_chart,
        diag,
        r_craft,
        engine.calibration,
        has_active_audio=has_active,
        reward_profile=reward_profile,
    )


def collect_song_grpo_group(
    *,
    policy: LiquidManiaV4Net,
    engine: GrpoRewardEngine,
    times_ms_np: np.ndarray,
    acoustic_u_np: np.ndarray,
    duration_ms: float,
    beat_grid: BeatGrid,
    salience: AudioSalience,
    audio_ssm: AudioSSMResult,
    diff_token: str,
    dan_tier: str | None,
    target_sunny_sr: float | None,
    rc_ln_mode: Literal["pure_rice", "deco_ln_only"],
    style_tags: tuple[str, ...] = (),
    style_major: str | None = None,
    style_subtype: str | None = None,
    style_tech: bool = False,
    section_overrides: Sequence[dict[str, Any]] | None = None,
    structure: StructureFeatures | None = None,
    group_size: int = 6,
    temperature: float = 0.9,
    max_steps: int = 8000,
    seed: int = 42,
    amp_dtype: torch.dtype | None = None,
    target_zero_lag_ms: float = TARGET_ZERO_LAG_MS,
    use_cuda_graphs: bool = True,
    reward_profile: Literal["v4.3", "v4.3.1", "v4.4"] = "v4.3",
    matched_prior_beat_sim: np.ndarray | None = None,
    drums_3band_100hz: np.ndarray | None = None,
    diag_workers: int | None = None,
) -> dict[str, Any]:
    """Run 1x frozen encode + ``G`` on-policy rollouts + parallel CPU diagnostics + Critic scoring."""
    first_p = next(policy.parameters())
    device = first_p.device
    model_dtype = first_p.dtype
    amp_ctx: Any = (
        torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
        if (amp_dtype is not None and device.type == "cuda")
        else contextlib.nullcontext()
    )

    eff_beat_sim = (
        matched_prior_beat_sim
        if matched_prior_beat_sim is not None
        else getattr(audio_ssm, "matched_prior_beat_sim", None)
    )
    eff_d3 = drums_3band_100hz if drums_3band_100hz is not None else getattr(salience, "drums_3band_100hz", None)
    beats_np = beat_grid.ms_to_beat(times_ms_np).astype(np.float64)
    u_t = torch.from_numpy(acoustic_u_np).unsqueeze(0).to(device=device, dtype=model_dtype)
    t_t = torch.from_numpy(times_ms_np).unsqueeze(0).to(device=device, dtype=torch.float64)
    b_t = torch.from_numpy(beats_np).unsqueeze(0).to(device=device, dtype=torch.float64)
    len_t = torch.tensor([times_ms_np.size], dtype=torch.long, device=device)

    rollout_extra: dict[str, Any] = {}
    if eff_beat_sim is not None and "matched_prior_beat_sim" in inspect.signature(policy.rollout_from_encoded).parameters:
        rollout_extra["matched_prior_beat_sim"] = eff_beat_sim

    policy.eval()
    with torch.no_grad(), amp_ctx:
        enc_out = policy.encode(u_t, t_t, b_t, len_t)
        trajs = policy.rollout_from_encoded(
            enc_out=enc_out,
            times_ms_np=times_ms_np,
            beats_np=beats_np,
            t_song_ms=duration_ms,
            beat_grid=beat_grid,
            audio_ssm=audio_ssm,
            diff_token=diff_token,
            rc_ln_mode=rc_ln_mode,
            style_tags=style_tags,
            style_major=style_major,
            style_subtype=style_subtype,
            style_tech=style_tech,
            section_overrides=section_overrides,
            num_rollouts=int(group_size),
            temperature=float(temperature),
            seeds=[int(seed) + i for i in range(int(group_size))],
            max_steps=int(max_steps),
            use_cuda_graphs=use_cuda_graphs,
            **rollout_extra,
        )

    sec_ovr_tuple = tuple(section_overrides or ())
    sample_rate = policy.config.sample_rate

    def _compute_chart_and_diag(tr: V4RolloutTrajectory) -> tuple[Any, OfflineDiagnostics]:
        ev_chart = generated_chart_to_eval_chart(
            tr.chart,
            beat_grid,
            rc_ln_mode=rc_ln_mode,
            dan_tier=dan_tier,
            target_sunny_sr=(target_sunny_sr if dan_tier is None else None),
            style_tags=style_tags,
            style_major=style_major,
            style_subtype=style_subtype,
            style_tech=style_tech,
            section_overrides=sec_ovr_tuple,
        )
        diag = _compute_offline_diagnostics_compat(
            ev_chart,
            sample_rate=sample_rate,
            audio_ssm=audio_ssm,
            salience=salience,
            structure=structure,
            drums_3band_100hz=eff_d3,
            matched_prior_beat_sim=eff_beat_sim,
        )
        return ev_chart, diag

    n_workers = min(4, len(trajs)) if diag_workers is None else max(1, min(int(diag_workers), max(1, len(trajs))))
    if n_workers > 1 and len(trajs) >= 2:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            charts_and_diags = list(pool.map(_compute_chart_and_diag, trajs))
    else:
        charts_and_diags = [_compute_chart_and_diag(tr) for tr in trajs]

    outputs: list[GrpoRewardOutput] = []
    for ev_chart, diag in charts_and_diags:
        outputs.append(
            score_grpo_rollout_bridged(
                engine,
                ev_chart,
                salience,
                audio_ssm,
                sample_rate=sample_rate,
                target_zero_lag_ms=target_zero_lag_ms,
                structure=structure,
                reward_profile=reward_profile,
                drums_3band_100hz=eff_d3,
                matched_prior_beat_sim=eff_beat_sim,
                precomputed_diag=diag,
            )
        )

    rewards = [float(o.r_env) for o in outputs]
    adv_np = compute_grpo_group_advantages(rewards)
    valid_idxs = [i for i, tr in enumerate(trajs) if tr.step_type.size > 0]
    full_batch: dict[str, Any] | None = None
    valid_adv: np.ndarray = np.zeros((0,), dtype=np.float32)
    if valid_idxs:
        valid_trajs = [trajs[i] for i in valid_idxs]
        valid_adv = adv_np[valid_idxs]
        full_batch = collate_grpo_trajectories(
            valid_trajs,
            times_ms_np=times_ms_np,
            beats_np=beats_np,
            beat_grid=beat_grid,
            audio_ssm=audio_ssm,
            prefix_vocab=policy.prefix_vocab,
            diff_token=diff_token,
            rc_ln_mode=rc_ln_mode,
            style_tags=style_tags,
            style_major=style_major,
            style_subtype=style_subtype,
            style_tech=style_tech,
            q_chunk_size=policy.config.q_chunk_size,
            w_look_ms=policy.config.w_look_sec * 1000.0,
            matched_prior_beat_sim=eff_beat_sim,
        )

    return {
        "enc_out": enc_out,
        "full_batch": full_batch,
        "valid_adv": valid_adv,
        "outputs": outputs,
    }


def apply_grpo_ppo_updates(
    *,
    policy: LiquidManiaV4Net,
    ref_decoder: LiquidDecoder,
    song_groups: Sequence[Mapping[str, Any]],
    optimizer: torch.optim.Optimizer | None,
    ppo_epochs: int = 2,
    temperature: float = 0.9,
    clip_eps: float = 0.2,
    beta_kl: float = 0.05,
    grad_clip: float = 1.0,
    amp_dtype: torch.dtype | None = None,
    micro_batch_rollouts: int = 3,
) -> dict[str, Any]:
    """Run ``ppo_epochs`` strictly on-policy clipped GRPO + analytical KL updates across collected song groups."""
    device = next(policy.parameters()).device
    amp_ctx: Any = (
        torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
        if (amp_dtype is not None and device.type == "cuda")
        else contextlib.nullcontext()
    )
    active_groups = [g for g in song_groups if g["full_batch"] is not None and len(g["valid_adv"]) > 0]
    all_outputs: list[GrpoRewardOutput] = [o for g in song_groups for o in g["outputs"]]

    loss_acc = torch.zeros((), dtype=torch.float32, device=device)
    pg_acc = torch.zeros((), dtype=torch.float32, device=device)
    kl_acc = torch.zeros((), dtype=torch.float32, device=device)
    clip_acc = torch.zeros((), dtype=torch.float32, device=device)
    n_updates = 0
    mb = max(1, int(micro_batch_rollouts))

    if active_groups:
        n_groups = len(active_groups)
        # Pre-pack song groups into fused micro-batches ONCE across all ppo_epochs!
        # When micro_batch_rollouts >= sum(group_sizes) (e.g. 16 for 4x4 on G4), all 16
        # trajectories execute in ONE single fused forward+backward pass with exact per-group loss math.
        # Groups with differing ssm_matched_prior_beat_sim presence are never merged together.
        packed_chunks: list[
            tuple[
                dict[str, Any],
                Tensor,
                Tensor,
                list[tuple[int, int, float]],
                list[tuple[Mapping[str, Any], float]],
            ]
        ] = []
        pending_groups: list[Mapping[str, Any]] = []
        pending_n = 0

        def _flush_pending() -> None:
            nonlocal pending_groups, pending_n
            if not pending_groups:
                return
            w_grp = 1.0 / float(n_groups)
            if len(pending_groups) == 1:
                grp = pending_groups[0]
                nv = len(grp["valid_adv"])
                sub_dev = _move_grpo_batch(grp["full_batch"], device)
                enc_sub = grp["enc_out"].expand(nv, -1, -1)
                adv_sub = torch.from_numpy(np.asarray(grp["valid_adv"], dtype=np.float32)).to(
                    device=device, dtype=torch.float32
                )
                packed_chunks.append((sub_dev, enc_sub, adv_sub, [(0, nv, w_grp)], [(grp, w_grp)]))
            else:
                merged_b, merged_enc, merged_adv_np, spans = _merge_grpo_group_batches(
                    pending_groups,
                    q_chunk_size=policy.config.q_chunk_size,
                    w_look_ms=policy.config.w_look_sec * 1000.0,
                )
                sub_dev = _move_grpo_batch(merged_b, device)
                adv_sub = torch.from_numpy(merged_adv_np).to(device=device, dtype=torch.float32)
                w_spans = [(s0, s1, w_grp) for s0, s1, _ in spans]
                raw_refs = [(g, w_grp) for g in pending_groups]
                packed_chunks.append((sub_dev, merged_enc, adv_sub, w_spans, raw_refs))
            pending_groups = []
            pending_n = 0

        for grp in active_groups:
            n_v = len(grp["valid_adv"])
            if n_v > mb:
                _flush_pending()
                full_batch = grp["full_batch"]
                valid_adv = grp["valid_adv"]
                enc_out = grp["enc_out"]
                for s in range(0, n_v, mb):
                    sl = list(range(s, min(n_v, s + mb)))
                    sub_b = _slice_grpo_batch(full_batch, sl)
                    sub_dev = _move_grpo_batch(sub_b, device)
                    enc_sub = enc_out.expand(len(sl), -1, -1)
                    adv_sub = torch.from_numpy(valid_adv[sl]).to(device=device, dtype=torch.float32)
                    w_sl = (float(len(sl)) / float(n_v)) / float(n_groups)
                    packed_chunks.append((sub_dev, enc_sub, adv_sub, [(0, len(sl), w_sl)], []))
            else:
                grp_has_bsim = "ssm_matched_prior_beat_sim" in grp["full_batch"]
                if pending_groups and (
                    (pending_n + n_v > mb)
                    or (("ssm_matched_prior_beat_sim" in pending_groups[0]["full_batch"]) != grp_has_bsim)
                ):
                    _flush_pending()
                pending_groups.append(grp)
                pending_n += n_v
        _flush_pending()

        for _ in range(max(1, int(ppo_epochs))):
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            any_backward = False
            for sub_dev, enc_sub, adv_sub, w_spans, raw_refs in packed_chunks:
                if len(w_spans) == 1:
                    _, _, w_sl = w_spans[0]
                    with amp_ctx:
                        ev = evaluate_grpo_policy_and_kl(
                            policy.decoder,
                            ref_decoder,
                            enc_sub,
                            sub_dev,
                            temperature=float(temperature),
                            sustain_pos_weight=policy.config.sustain_pos_weight,
                            release_buf_b=INFERENCE_RELEASE_BUF_BEATS,
                        )
                        bd = compute_v4_grpo_loss(
                            ev,
                            sub_dev,
                            advantages=adv_sub,
                            clip_eps=float(clip_eps),
                            beta_kl=float(beta_kl),
                        )
                    if torch.isfinite(bd.total):
                        (bd.total * w_sl).backward()
                        any_backward = True
                        loss_acc.add_(bd.total.detach(), alpha=w_sl)
                        pg_acc.add_(bd.policy_loss.detach(), alpha=w_sl)
                        kl_acc.add_(bd.mean_kl.detach(), alpha=w_sl)
                        clip_acc.add_(bd.clip_frac.detach(), alpha=w_sl)
                else:
                    # Fused multi-group forward: verify ALL groups are finite BEFORE calling .backward()
                    # so SliceBackward can never propagate 0.0 * NaN = NaN across sibling groups!
                    with amp_ctx:
                        ev = evaluate_grpo_policy_and_kl(
                            policy.decoder,
                            ref_decoder,
                            enc_sub,
                            sub_dev,
                            temperature=float(temperature),
                            sustain_pos_weight=policy.config.sustain_pos_weight,
                            release_buf_b=INFERENCE_RELEASE_BUF_BEATS,
                        )
                        finite_items: list[tuple[int, GrpoLossBreakdown, float]] = []
                        any_nonfinite = False
                        for g_idx, (s0, s1, w_g) in enumerate(w_spans):
                            ev_g = {k: v[s0:s1] for k, v in ev.items()}
                            b_g = {
                                "old_logp_ptr": sub_dev["old_logp_ptr"][s0:s1],
                                "old_logp_chord": sub_dev["old_logp_chord"][s0:s1],
                                "old_logp_sg": sub_dev["old_logp_sg"][s0:s1],
                                "old_logp_hs": sub_dev["old_logp_hs"][s0:s1],
                                "old_logp_vol": sub_dev["old_logp_vol"][s0:s1],
                            }
                            bd_g = compute_v4_grpo_loss(
                                ev_g,
                                b_g,
                                advantages=adv_sub[s0:s1],
                                clip_eps=float(clip_eps),
                                beta_kl=float(beta_kl),
                            )
                            if torch.isfinite(bd_g.total):
                                finite_items.append((g_idx, bd_g, w_g))
                            else:
                                any_nonfinite = True

                    if not any_nonfinite:
                        chunk_loss: Tensor | None = None
                        for _, bd_g, w_g in finite_items:
                            term = bd_g.total * w_g
                            chunk_loss = term if chunk_loss is None else (chunk_loss + term)
                            loss_acc.add_(bd_g.total.detach(), alpha=w_g)
                            pg_acc.add_(bd_g.policy_loss.detach(), alpha=w_g)
                            kl_acc.add_(bd_g.mean_kl.detach(), alpha=w_g)
                            clip_acc.add_(bd_g.clip_frac.detach(), alpha=w_g)
                        if chunk_loss is not None:
                            chunk_loss.backward()
                            any_backward = True
                    else:
                        # Discard fused autograd graph without backward; replay ONLY finite groups in isolation!
                        finite_indices = [g_idx for g_idx, _, _ in finite_items]
                        del ev, finite_items
                        for g_idx in finite_indices:
                            grp_iso, w_g = raw_refs[g_idx]
                            nv_iso = len(grp_iso["valid_adv"])
                            sub_iso = _move_grpo_batch(grp_iso["full_batch"], device)
                            enc_iso = grp_iso["enc_out"].expand(nv_iso, -1, -1)
                            adv_iso = torch.from_numpy(
                                np.asarray(grp_iso["valid_adv"], dtype=np.float32)
                            ).to(device=device, dtype=torch.float32)
                            with amp_ctx:
                                ev_iso = evaluate_grpo_policy_and_kl(
                                    policy.decoder,
                                    ref_decoder,
                                    enc_iso,
                                    sub_iso,
                                    temperature=float(temperature),
                                    sustain_pos_weight=policy.config.sustain_pos_weight,
                                    release_buf_b=INFERENCE_RELEASE_BUF_BEATS,
                                )
                                bd_iso = compute_v4_grpo_loss(
                                    ev_iso,
                                    sub_iso,
                                    advantages=adv_iso,
                                    clip_eps=float(clip_eps),
                                    beta_kl=float(beta_kl),
                                )
                            if torch.isfinite(bd_iso.total):
                                (bd_iso.total * w_g).backward()
                                any_backward = True
                                loss_acc.add_(bd_iso.total.detach(), alpha=w_g)
                                pg_acc.add_(bd_iso.policy_loss.detach(), alpha=w_g)
                                kl_acc.add_(bd_iso.mean_kl.detach(), alpha=w_g)
                                clip_acc.add_(bd_iso.clip_frac.detach(), alpha=w_g)

            if optimizer is not None and any_backward:
                train_params = [p for p in policy.parameters() if p.requires_grad]
                if float(grad_clip) > 0.0:
                    grad_norm_t = torch.nn.utils.clip_grad_norm_(train_params, float(grad_clip))
                    grad_norm_val = (
                        float(grad_norm_t.item()) if isinstance(grad_norm_t, Tensor) else float(grad_norm_t)
                    )
                else:
                    grads = [p.grad for p in train_params if p.grad is not None]
                    if grads:
                        grad_norm_t = torch.linalg.vector_norm(
                            torch.stack([torch.linalg.vector_norm(g.detach().float()) for g in grads])
                        )
                        grad_norm_val = float(grad_norm_t.item())
                    else:
                        grad_norm_val = 0.0
                if math.isfinite(grad_norm_val):
                    optimizer.step()
                    restore_frozen_dur_beats_slices(policy, ref_decoder)
                else:
                    optimizer.zero_grad(set_to_none=True)
                    print(
                        f"[warn] GRPO PPO epoch non-finite grad_norm={grad_norm_val} — skipping optimizer.step()",
                        flush=True,
                    )
            n_updates += 1

    inv_u = 1.0 / float(max(1, n_updates))
    loss_v, pg_v, kl_v, clip_v = torch.stack([loss_acc, pg_acc, kl_acc, clip_acc]).detach().cpu().tolist()
    return {
        "loss_total": float(loss_v) * inv_u,
        "policy_loss": float(pg_v) * inv_u,
        "mean_kl": float(kl_v) * inv_u,
        "clip_frac": float(clip_v) * inv_u,
        "mean_r_env": float(np.mean([o.r_env for o in all_outputs])),
        "std_r_env": float(np.std([o.r_env for o in all_outputs])),
        "mean_r_craft": float(np.mean([o.r_craft for o in all_outputs])),
        "mean_r_diff": float(np.mean([o.r_diff for o in all_outputs])),
        "mean_r_style": float(np.mean([o.r_style for o in all_outputs])),
        "mean_r_struct": float(np.mean([o.r_struct for o in all_outputs])),
        "mean_r_energy": float(np.mean([o.r_energy for o in all_outputs])),
        "mean_r_ergo_soft": float(np.mean([float(getattr(o, "r_ergo_soft", 1.0)) for o in all_outputs])),
        "mean_p_floor": float(np.mean([o.p_floor for o in all_outputs])),
        "mean_notes": float(np.mean([o.diagnostics.note_count for o in all_outputs])),
        "mean_prec_no_air": float(np.mean([o.diagnostics.prec_no_air for o in all_outputs])),
        "mean_recall_skeleton": float(np.mean([o.diagnostics.recall_skeleton for o in all_outputs])),
        "mean_subbeat_accent_fidelity": float(
            np.mean([float(getattr(o.diagnostics, "subbeat_accent_fidelity", 0.5)) for o in all_outputs])
        ),
        "mean_beat_gated_motif_consistency": float(
            np.mean([float(getattr(o.diagnostics, "beat_gated_motif_consistency", 0.5)) for o in all_outputs])
        ),
        "diagnostics": [o.diagnostics for o in all_outputs],
    }


def run_grpo_step_on_song(
    *,
    policy: LiquidManiaV4Net,
    ref_decoder: LiquidDecoder,
    engine: GrpoRewardEngine,
    times_ms_np: np.ndarray,
    acoustic_u_np: np.ndarray,
    duration_ms: float,
    beat_grid: BeatGrid,
    salience: AudioSalience,
    audio_ssm: AudioSSMResult,
    diff_token: str,
    dan_tier: str | None,
    target_sunny_sr: float | None,
    rc_ln_mode: Literal["pure_rice", "deco_ln_only"],
    style_tags: tuple[str, ...] = (),
    style_major: str | None = None,
    style_subtype: str | None = None,
    style_tech: bool = False,
    section_overrides: Sequence[dict[str, Any]] | None = None,
    structure: StructureFeatures | None = None,
    group_size: int = 6,
    temperature: float = 0.9,
    ppo_epochs: int = 2,
    clip_eps: float = 0.2,
    beta_kl: float = 0.05,
    max_steps: int = 8000,
    seed: int = 42,
    optimizer: torch.optim.Optimizer | None = None,
    grad_clip: float = 1.0,
    amp_dtype: torch.dtype | None = None,
    micro_batch_rollouts: int = 3,
    target_zero_lag_ms: float = TARGET_ZERO_LAG_MS,
    use_cuda_graphs: bool = True,
    reward_profile: Literal["v4.3", "v4.3.1", "v4.4"] = "v4.3",
    matched_prior_beat_sim: np.ndarray | None = None,
    drums_3band_100hz: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run ``G`` on-policy rollouts on 1 song, score via bridged Critic, and execute ``ppo_epochs`` GRPO updates."""
    grp = collect_song_grpo_group(
        policy=policy,
        engine=engine,
        times_ms_np=times_ms_np,
        acoustic_u_np=acoustic_u_np,
        duration_ms=duration_ms,
        beat_grid=beat_grid,
        salience=salience,
        audio_ssm=audio_ssm,
        diff_token=diff_token,
        dan_tier=dan_tier,
        target_sunny_sr=target_sunny_sr,
        rc_ln_mode=rc_ln_mode,
        style_tags=style_tags,
        style_major=style_major,
        style_subtype=style_subtype,
        style_tech=style_tech,
        section_overrides=section_overrides,
        structure=structure,
        group_size=group_size,
        temperature=temperature,
        max_steps=max_steps,
        seed=seed,
        amp_dtype=amp_dtype,
        target_zero_lag_ms=target_zero_lag_ms,
        use_cuda_graphs=use_cuda_graphs,
        reward_profile=reward_profile,
        matched_prior_beat_sim=matched_prior_beat_sim,
        drums_3band_100hz=drums_3band_100hz,
    )
    return apply_grpo_ppo_updates(
        policy=policy,
        ref_decoder=ref_decoder,
        song_groups=[grp],
        optimizer=optimizer,
        ppo_epochs=ppo_epochs,
        temperature=temperature,
        clip_eps=clip_eps,
        beta_kl=beta_kl,
        grad_clip=grad_clip,
        amp_dtype=amp_dtype,
        micro_batch_rollouts=micro_batch_rollouts,
    )


# ---------------------------------------------------------------------------
# Full Phase-5 GRPO Orchestrator & CLI
# ---------------------------------------------------------------------------


def run_grpo_trainer(args: argparse.Namespace) -> dict[str, Any]:
    """Run gate-verified Phase-5 GRPO refinement starting from a converged SFT champion checkpoint."""
    cfg = _load_yaml_config(Path(args.config))
    gcfg = dict(cfg.get("grpo", {}))
    dcfg = dict(cfg.get("data", {}))

    eff_out_dir = args.out_dir or gcfg.get("out_dir")
    if not eff_out_dir:
        raise ValueError("out_dir is required via --out-dir or grpo.out_dir")
    eff_canonical_dir = args.canonical_dir or dcfg.get("canonical_dir")
    if not eff_canonical_dir:
        raise ValueError("canonical_dir is required via --canonical-dir or data.canonical_dir")
    eff_webdataset_dir = args.webdataset_dir or dcfg.get("webdataset_dir")
    eff_demucs_dir = args.demucs_dir or dcfg.get("demucs_dir")

    out_dir = Path(str(eff_out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir) if args.cache_dir else (out_dir / "cache_v4_stage1")
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_max_gb = float(args.cache_max_gb) if args.cache_max_gb is not None else float(dcfg.get("cache_max_gb", 165.0))

    canonical_dir = Path(str(eff_canonical_dir))
    configure_off_c_temp(canonical_dir=canonical_dir, temp_dir=cache_dir / "_tmp")

    seed = int(gcfg.get("seed", 42))
    _set_global_seed(seed)
    device, amp_dtype, _ = _resolve_device_and_amp(str(args.device), str(gcfg.get("amp_dtype", "bf16")))
    _configure_cuda_throughput(device)

    # 1) Mandatory Startup Real-Chart Gate Verification (NO bypass flag!)
    engine = GrpoRewardEngine.from_verified_gate(
        Path(args.gate_report),
        Path(args.critic_ckpt),
        Path(args.calibration_path),
        device=str(device),
    )
    print(
        f"[grpo] Verified Wave-2 gate report {args.gate_report} "
        f"(train_ref_lag_ms={engine.calibration.train_ref_lag_ms:.2f} ms)",
        flush=True,
    )

    # 2) Load SFT champion policy + frozen reference decoder
    sft_ckpt = Path(args.sft_ckpt)
    policy = LiquidManiaV4Net.from_checkpoint(sft_ckpt, device=device, use_ema=True)
    ref_model = LiquidManiaV4Net.from_checkpoint(sft_ckpt, device=device, use_ema=True)
    ref_decoder = ref_model.decoder.eval()
    for p in ref_decoder.parameters():
        p.requires_grad_(False)
    del ref_model.encoder  # free unused duplicate encoder VRAM immediately

    trainable = freeze_non_grpo_parameters(policy)
    n_train_params = sum(p.numel() for p in trainable)
    print(
        f"[grpo] Loaded SFT champion {sft_ckpt.name} ({policy.config.trigger_variant}_{policy.config.demucs_variant}) "
        f"| trainable discrete decoder params={n_train_params:,}",
        flush=True,
    )

    # 3) Load train + val corpus metadata & Stage-1/Salience/SSM caches
    audio_loader = AudioLoader(
        mode=args.audio_mode,
        canonical_dir=canonical_dir if args.audio_mode == "local_ref" else None,
        lazer_dir=Path(args.lazer_dir) if args.lazer_dir else None,
        webdataset_dir=Path(str(eff_webdataset_dir)) if eff_webdataset_dir else None,
        demucs_dir=Path(str(eff_demucs_dir)) if eff_demucs_dir else None,
    )
    is_v43 = str(policy.config.frontend_version) == "v4.3"
    is_v44 = str(policy.config.frontend_version) == "v4.4"
    is_v43_or_v44 = is_v43 or is_v44
    if is_v43:
        if engine.calibration.reward_version != "v4.3":
            raise RuntimeError(
                f"v4.3 SFT policy requires v4.3 calibration (reward_version='v4.3'), "
                f"got {engine.calibration.reward_version!r}"
            )
        if getattr(engine._critic, "style_vocab_version", "v4.2") != "v4.3":
            raise RuntimeError(
                f"v4.3 SFT policy requires v4.3 Critic (style_vocab_version='v4.3'), "
                f"got {getattr(engine._critic, 'style_vocab_version', None)!r}"
            )
    elif is_v44:
        if engine.calibration.reward_version not in ("v4.3", "v4.4"):
            raise RuntimeError(
                f"v4.4 SFT policy requires v4.4/v4.3 calibration, got {engine.calibration.reward_version!r}"
            )
        if getattr(engine._critic, "style_vocab_version", "v4.2") not in ("v4.3", "v4.4"):
            raise RuntimeError(
                f"v4.4 SFT policy requires v4.4/v4.3 Critic (style_vocab_version in {{'v4.3','v4.4'}}), "
                f"got {getattr(engine._critic, 'style_vocab_version', None)!r}"
            )
    eff_sidecar = getattr(args, "sidecar_name", None) or dcfg.get("sidecar_name")
    if eff_sidecar is None:
        if is_v44 and (canonical_dir / "sidecar_v4_4.parquet").is_file():
            eff_sidecar = "sidecar_v4_4.parquet"
        elif is_v43_or_v44 and (canonical_dir / "sidecar_v4_3.parquet").is_file():
            eff_sidecar = "sidecar_v4_3.parquet"
    structure_dir_val = getattr(args, "structure_dir", None) or dcfg.get("structure_dir")
    structure_dir_path = Path(str(structure_dir_val)) if structure_dir_val else None
    musicality_scores_path = getattr(args, "musicality_scores_path", None) or dcfg.get("musicality_scores_path")
    section_labels_map = load_section_labels_map(canonical_dir) if is_v43_or_v44 else {}

    max_sunny_sr = float(dcfg.get("max_sunny_sr", 11.5 if is_v44 else 9.5))
    default_zero_lag = TARGET_ZERO_LAG_MS_V44 if is_v44 else TARGET_ZERO_LAG_MS
    target_zero_lag_ms = float(dcfg.get("target_zero_lag_ms", default_zero_lag))

    all_meta = load_v4_rc_corpus_metadata(
        canonical_dir,
        splits=("train", "val"),
        min_sunny_sr=float(dcfg.get("min_sunny_sr", 3.0)),
        max_sunny_sr=max_sunny_sr,
        min_note_count=int(dcfg.get("min_note_count", 100)),
        max_grouped_rows=int(dcfg.get("max_grouped_rows", 8000)),
        drop_packs_all=dcfg.get("drop_packs_all"),
        drop_packs_le_epsilon=dcfg.get("drop_packs_le_epsilon"),
        drop_packs_lt_epsilon=dcfg.get("drop_packs_lt_epsilon"),
        sidecar_filename=str(eff_sidecar) if eff_sidecar else None,
        musicality_scores_path=musicality_scores_path,
    )
    sync_index = build_or_load_sync_index(
        all_meta,
        canonical_dir=canonical_dir,
        salience_cache_dir=Path(args.salience_cache_dir) if args.salience_cache_dir else None,
        cache_dir=cache_dir,
        audio_loader=audio_loader,
        target_zero_lag_ms=target_zero_lag_ms,
        min_coverage=float(dcfg.get("min_coverage", 0.50)),
        max_offgrid_ratio=float(dcfg.get("max_offgrid_ratio", 0.50)),
        min_contrast=float(dcfg.get("min_sync_contrast", 3.0)),
    )
    train_meta = [m for m in all_meta if m.split == "train"]
    val_meta = [m for m in all_meta if m.split == "val"]

    train_ds = V4SFTDataset(
        train_meta,
        sync_index=sync_index,
        canonical_dir=canonical_dir,
        audio_loader=audio_loader,
        salience_cache_dir=Path(args.salience_cache_dir) if args.salience_cache_dir else None,
        cache_dir=cache_dir,
        model_config=policy.config,
        is_train=True,
        cache_max_gb=cache_max_gb,
        cache_storage_mode=str(dcfg.get("cache_storage_mode", "u8z")),  # type: ignore[arg-type]
        p_varispeed=0.0,
        p_mirror=0.0,
        p_grid_jitter=0.0,
        p_octave_relabel=0.0,
        structure_dir=structure_dir_path,
        seed=seed,
    )
    val_ds = V4SFTDataset(
        val_meta,
        sync_index=sync_index,
        canonical_dir=canonical_dir,
        audio_loader=audio_loader,
        salience_cache_dir=Path(args.salience_cache_dir) if args.salience_cache_dir else None,
        cache_dir=cache_dir,
        model_config=policy.config,
        is_train=False,
        cache_max_gb=cache_max_gb,
        structure_dir=structure_dir_path,
        seed=seed + 1000,
    )

    # Filter GRPO prompt pool to <= max_prompt_duration_sec (default 240s) for fast high-diversity rollouts
    max_prompt_dur = float(gcfg.get("max_prompt_duration_sec", 260.0))
    prompt_rows: list[V4ChartMeta] = [
        m for m in train_ds.meta_rows if float(m.duration_sec) <= max_prompt_dur
    ]
    if not prompt_rows:
        prompt_rows = list(train_ds.meta_rows)

    mus_scores_map = load_musicality_scores_map(musicality_scores_path) if musicality_scores_path else None
    weights = compute_v4_sampling_weights(
        prompt_rows,
        core_multiplier=float(dcfg.get("core_multiplier", 2.0)),
        max_cluster_mult=float(dcfg.get("max_cluster_mult", 2.5)),
        max_oversample_cap=float(dcfg.get("max_oversample_cap", 3.5)),
        high_bpm_chordjack_mult=float(dcfg.get("high_bpm_chordjack_mult", 1.0)),
        rare_combo_boost=bool(dcfg.get("rare_combo_boost", is_v43_or_v44)),
        max_sunny_sr=max_sunny_sr,
        high_sr_base_mult=float(dcfg.get("high_sr_base_mult", 1.5 if is_v44 else 1.0)),
        musicality_scores=mus_scores_map,
        musicality_low_pct=float(dcfg.get("musicality_low_pct", 0.10 if is_v44 else 0.0)),
        musicality_low_weight=float(dcfg.get("musicality_low_weight", 0.40)),
    )
    balance_style_major = bool(gcfg.get("balance_style_major", False))
    target_tech_prompt_frac = float(
        gcfg.get("target_tech_prompt_frac", 0.35 if (is_v44 and balance_style_major) else 0.0)
    )
    reward_profile_str = str(gcfg.get("reward_profile", "v4.4" if is_v44 else "v4.3"))
    if reward_profile_str not in ("v4.3", "v4.3.1", "v4.4"):
        raise ValueError(
            f"Unsupported grpo.reward_profile={reward_profile_str!r}; expected 'v4.3', 'v4.3.1', or 'v4.4'"
        )
    reward_profile: Literal["v4.3", "v4.3.1", "v4.4"] = reward_profile_str  # type: ignore[assignment]
    high_sr_varispeed_prob = float(gcfg.get("high_sr_varispeed_prob", 0.35 if is_v44 else 0.0))
    probs = (
        compute_style_balanced_probs(
            prompt_rows,
            weights,
            target_tech_prompt_frac=(target_tech_prompt_frac if target_tech_prompt_frac > 0.0 else None),
        )
        if (balance_style_major or target_tech_prompt_frac > 0.0)
        else (weights / float(np.sum(weights)))
    )
    print(
        f"[grpo] prompt_pool={len(prompt_rows)} | reward_profile={reward_profile} | "
        f"balance_style_major={balance_style_major} | target_tech_prompt_frac={target_tech_prompt_frac:.2f} | "
        f"max_sunny_sr={max_sunny_sr:.1f}",
        flush=True,
    )

    val_eval_ids_raw = args.val_eval_ids or gcfg.get("val_eval_ids")
    val_eval_chart_ids = load_val_eval_chart_ids(Path(str(val_eval_ids_raw))) if val_eval_ids_raw else None

    total_steps = int(gcfg.get("total_steps", 200))
    warmup_steps = int(gcfg.get("warmup_steps", 15))
    prompts_per_step = max(1, int(gcfg.get("prompts_per_step", 2)))
    group_size = max(2, int(gcfg.get("group_size", 6)))
    ppo_epochs = max(1, int(gcfg.get("ppo_epochs", 2)))
    micro_batch_rollouts = max(1, int(gcfg.get("micro_batch_rollouts", 3)))
    temperature = float(gcfg.get("temperature", 0.9))
    clip_eps = float(gcfg.get("clip_eps", 0.2))
    beta_kl = float(gcfg.get("beta_kl", 0.05))
    lr = float(gcfg.get("lr", 1.5e-5))
    min_lr = float(gcfg.get("min_lr", 3.0e-6))
    weight_decay = float(gcfg.get("weight_decay", 0.01))
    grad_clip = float(gcfg.get("grad_clip", 1.0))
    max_steps = int(gcfg.get("max_steps", 6000))
    eval_every = max(1, int(gcfg.get("eval_every", 40)))
    eval_temp = float(gcfg.get("eval_temperature", 0.70 if is_v44 else 0.85))
    eval_top_p = float(gcfg.get("eval_top_p", 0.92))

    optimizer = make_grpo_optimizer(policy, lr=lr, weight_decay=weight_decay)
    kill_switch = OnlineLayerAKillSwitch(
        engine.calibration,
        window_size=int(gcfg.get("kill_switch_window", 24)),
        consecutive_patience=int(gcfg.get("kill_switch_patience", 3)),
        max_kl_abort=float(gcfg.get("max_kl_abort", 0.45)),
    )

    aligned_ssm_cache = FeatureCache(cache_dir / "aligned_ssm")
    v44_ssm_cache_dir = cache_dir / "aligned_ssm" / "ssm_v4_4"
    drums_3band_cache_dir = cache_dir / "aligned_ssm" / "drums_3band_v44"
    need_v44_ssm = (
        is_v44
        or (reward_profile == "v4.4")
        or (getattr(policy.config, "resolved_ssm_version", None) == "v4.4")
    )
    if need_v44_ssm:
        v44_ssm_cache_dir.mkdir(parents=True, exist_ok=True)
    need_stems = (
        getattr(engine.calibration, "reward_version", "v4.0") in ("v4.2", "v4.3", "v4.4")
        or is_v44
        or int(getattr(engine._critic, "in_channels", 23)) >= 25
    ) and (eff_demucs_dir is not None)
    need_drums_3band = need_stems and (
        need_v44_ssm or int(getattr(engine._critic, "in_channels", 23)) >= 37
    )
    if need_drums_3band:
        drums_3band_cache_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    log_path = out_dir / "grpo_log.jsonl"

    # Reusable in-RAM cache for the 48 val charts across step-0 and all periodic eval_every checkpoints
    val_precomputed_cache: dict[Any, Any] = {}

    # Baseline val_eval_48.yaml evaluation at step 0 (exact SFT champion anchor!)
    print("[grpo] Running step-0 baseline eval on val_eval_48.yaml...", flush=True)
    eval0 = evaluate_val_rollouts(
        policy,
        val_ds=val_ds,
        eval_val_limit=int(gcfg.get("eval_val_limit", 48)),
        seed=seed,
        cfg_scale=1.0,
        temperature=eval_temp,
        top_p=eval_top_p,
        max_steps=8000,
        critic=engine._critic,
        calibration=engine.calibration,
        target_zero_lag_ms=target_zero_lag_ms,
        amp_dtype=amp_dtype,
        val_eval_chart_ids=val_eval_chart_ids,
        reward_profile=reward_profile,
        val_precomputed_cache=val_precomputed_cache,
    )
    best_s_val = float(eval0.get("S_val", -1.0))
    best_r_env = float(eval0.get("r_env", -99.0))
    best_step = 0
    atomic_write_text(out_dir / "eval_step_0000.json", json.dumps(eval0, indent=2, sort_keys=True) + "\n")
    policy.save_checkpoint(
        out_dir / "grpo_best.pt",
        ablation_meta={"stage": "grpo", "step": 0, "S_val": best_s_val, "r_env": best_r_env},
    )
    print(
        f"[grpo] step=0 baseline | S_val={best_s_val:.4f} R_craft={eval0.get('r_craft', 0.0):.4f} "
        f"R_env={best_r_env:.4f} LayerA_t={eval0.get('LayerA_timing', 0.0):.4f} "
        f"accent={eval0.get('subbeat_accent_fidelity', 0.5):.3f} "
        f"motif={eval0.get('beat_gated_motif_consistency', 0.5):.3f} "
        f"p_floor={eval0.get('p_floor', 0.0):.4f} quads={eval0.get('quad_4k_ratio', 0.0):.4f}",
        flush=True,
    )

    t_start = time.perf_counter()
    aborted = False
    abort_reason = ""
    _MILESTONE_KEYS = (
        "S_val",
        "r_craft",
        "r_env",
        "r_diff",
        "r_energy",
        "r_style",
        "r_struct",
        "p_floor",
        "LayerA_timing",
        "LayerA_composite",
        "subbeat_accent_fidelity",
        "beat_gated_motif_consistency",
        "note_vs_drum_attack_median_ms",
        "quad_4k_ratio",
        "fast_minijack_ratio",
        "structure_boundary_alignment",
        "oht_excess_ratio",
        "ohjump_ratio",
        "fast_gap1_anchor_max_run",
        "veto_active_hole_mean",
        "veto_mechanical_loop_mean",
    )
    milestones: dict[str, Any] = {
        "step_0": {k: eval0[k] for k in _MILESTONE_KEYS if k in eval0}
    }

    for step in range(1, total_steps + 1):
        cur_lr = compute_cosine_lr(step - 1, total_steps=total_steps, warmup_steps=warmup_steps, lr=lr, min_lr=min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        t_step0 = time.perf_counter()
        song_groups: list[dict[str, Any]] = []

        # Collect prompts_per_step distinct songs (12 trajectories) strictly on-policy before PPO updates
        chosen_idxs = rng.choice(len(prompt_rows), size=min(prompts_per_step, len(prompt_rows)), replace=False, p=probs)
        for p_ord, row_idx in enumerate(chosen_idxs):
            meta = prompt_rows[int(row_idx)]
            sha = meta.audio_sha256.lower()
            sync_entry = train_ds.sync_index[meta.chart_id]
            raw_grid = train_ds.get_raw_grid(meta.chart_id)
            aligned_grid = raw_grid.shift_offset(sync_entry.shift_ms)

            # Optional v4.4 high-SR varispeed prompt upsampling on 8.0-9.5* base charts (Zeta+/Eta coverage)
            prompt_rate = 1.0
            prompt_dan_tier = meta.dan_tier
            prompt_target_sr: float | None = meta.sunny_sr if meta.dan_tier is None else None
            if (
                high_sr_varispeed_prob > 0.0
                and 8.0 <= float(meta.sunny_sr) <= 9.5
                and UPSPEED_ANCHOR_INDICES
                and float(rng.random()) < high_sr_varispeed_prob
            ):
                up_cands = [
                    i
                    for i in UPSPEED_ANCHOR_INDICES
                    if float(meta.sunny_sr_rates[i]) <= max_sunny_sr + 0.25
                ]
                if up_cands:
                    a_idx = int(up_cands[int(rng.integers(0, len(up_cands)))])
                    prompt_rate = float(SUNNY_RATE_ANCHORS[a_idx])
                    prompt_dan_tier = None
                    prompt_target_sr = float(meta.sunny_sr_rates[a_idx])
            rate_pct = int(round(prompt_rate * 100.0))
            eff_grid = aligned_grid.scale_tempo(prompt_rate) if rate_pct != 100 else aligned_grid

            # Fast 100%-cached Stage-1 load (+ dynamic 12-dim v4.3/v4.4 StructureFeatures!)
            times_ms_np, acoustic_u_np, duration_ms = train_ds._get_or_compute_stage1(sha, prompt_rate)
            sf_p = load_structure_for_audio(structure_dir_path, sha) if is_v43_or_v44 else None
            if is_v43_or_v44:
                sf_use = sf_p.remap_time(rate=prompt_rate, shift_ms=0.0) if (sf_p is not None and rate_pct != 100) else sf_p
                struct_12 = evaluate_structure_at_events(sf_use, times_ms_np, beat_grid=eff_grid)
                acoustic_u_np = np.concatenate([acoustic_u_np, struct_12], axis=1)
            else:
                sf_use = None

            # Cached salience & aligned Audio-SSM (computed once per song across all G rollouts; attaches D1 stems!)
            sal_key = sha if rate_pct == 100 else f"{sha}_r{rate_pct:03d}"
            aligned_hash = eff_grid.base_beat_grid_hash()
            aligned_ssm_key = f"{aligned_hash}_sf" if sf_use is not None else aligned_hash
            if need_stems:
                sal = aligned_ssm_cache.load_salience(sal_key) or (
                    train_ds.feature_cache.load_salience(sha) if rate_pct == 100 else None
                )
            else:
                sal = (
                    train_ds.feature_cache.load_salience(sha) if rate_pct == 100 else None
                ) or aligned_ssm_cache.load_salience(sal_key)

            ssm: AudioSSMResult | None = None
            v44_ssm_p = (v44_ssm_cache_dir / f"{sal_key}_{aligned_ssm_key}_v44.npz") if need_v44_ssm else None
            if v44_ssm_p is not None:
                ssm = load_v44_ssm_npz(v44_ssm_p)
            elif not need_v44_ssm:
                ssm = (
                    train_ds.feature_cache.load_ssm(sha, aligned_ssm_key) if rate_pct == 100 else None
                ) or aligned_ssm_cache.load_ssm(sal_key, aligned_ssm_key)

            need_sal_upgrade = need_stems and (sal is not None) and (sal.drums_rms_db_10hz is None)
            d3_cache_p = (drums_3band_cache_dir / f"{sal_key}.npz") if need_drums_3band else None
            d3_preloaded = load_drums_3band_v44_npz(d3_cache_p) if d3_cache_p is not None else None
            need_d3_compute = need_drums_3band and (d3_preloaded is None)
            wav5: np.ndarray | None = None
            if sal is None or ssm is None or need_sal_upgrade or need_d3_compute:
                if need_stems:
                    wav5 = audio_loader.load_5ch_48k(sha)
                    if rate_pct != 100:
                        wav5 = resample_varispeed_anchor(wav5, prompt_rate)
                    mix = np.ascontiguousarray(wav5[0], dtype=np.float32)
                else:
                    mix = audio_loader.load_mono_48k(sha)
                    if rate_pct != 100:
                        mix = resample_varispeed_anchor(mix, prompt_rate)
                if sal is None or ssm is None:
                    spec = extract_shared_100hz_features(mix, sample_rate=policy.config.sample_rate)
                    if sal is None:
                        sal = compute_audio_salience(
                            wav5 if wav5 is not None else None,
                            sample_rate=policy.config.sample_rate,
                            spectral=spec,
                        )
                        aligned_ssm_cache.save_salience(sal_key, sal)
                    if ssm is None:
                        drums_w = np.ascontiguousarray(wav5[1], dtype=np.float32) if wav5 is not None else None
                        if need_v44_ssm:
                            ssm = compute_audio_ssm_v44(
                                mix,
                                eff_grid,
                                sample_rate=policy.config.sample_rate,
                                spectral=spec,
                                structure=sf_use,
                                drums_waveform=drums_w,
                            )
                            if v44_ssm_p is not None:
                                save_v44_ssm_npz(v44_ssm_p, ssm)
                        else:
                            ssm = compute_audio_ssm(
                                mix, eff_grid, sample_rate=policy.config.sample_rate, spectral=spec, structure=sf_use
                            )
                            aligned_ssm_cache.save_ssm(sal_key, aligned_ssm_key, ssm)
                if wav5 is not None and sal.drums_rms_db_10hz is None:
                    sal = attach_stem_envelopes_to_salience(
                        sal, wav5[1], wav5[2], sample_rate=policy.config.sample_rate
                    )
                    aligned_ssm_cache.save_salience(sal_key, sal)

            # Attach v4.4 pure-DSP 3-band drum curves (cached under drums_3band_v44/; active-P95 cochlear fallback)
            prompt_d3: np.ndarray | None = None
            if need_drums_3band or need_v44_ssm:
                sal, prompt_d3 = resolve_prompt_drums_3band_100hz(
                    sal=sal,
                    sal_key=sal_key,
                    drums_3band_cache_dir=(drums_3band_cache_dir if need_drums_3band else None),
                    wav5=wav5,
                    sample_rate=policy.config.sample_rate,
                    acoustic_u_np=acoustic_u_np,
                    times_ms_np=times_ms_np,
                    is_v44_d1=(is_v44 and policy.config.demucs_variant == "D1"),
                    preloaded_d3=d3_preloaded,
                )

            diff_tok = (
                policy.prefix_vocab.format_dan_token(prompt_dan_tier)
                if prompt_dan_tier is not None
                else policy.prefix_vocab.format_sunny_token(float(prompt_target_sr if prompt_target_sr is not None else meta.sunny_sr))
            )
            p_major = meta.style_major if is_v43_or_v44 else None
            p_sub = meta.style_subtype if is_v43_or_v44 else None
            p_tech = bool(meta.style_tech) if is_v43_or_v44 else False
            p_sec_overrides: list[dict[str, Any]] = []
            if is_v43_or_v44:
                # Reinforce all user selection modes in GRPO (full combo, major-only, standalone Tech, explicit <SEC_REST>)
                # v4.4 balances standalone tech (~25% of tech prompts) alongside stream/chordstream/jacks+tech
                standalone_tech_p = 0.25 if is_v44 else 0.15
                if p_tech and p_major is not None and float(rng.random()) < standalone_tech_p:
                    p_major, p_sub = None, None
                elif p_sub is not None and float(rng.random()) < 0.15:
                    p_sub = None
                chart_secs = section_labels_map.get(meta.chart_id, ())
                rest_secs = [s for s in chart_secs if s.get("mode") == "rest" and (s["end_sec"] - s["start_sec"]) >= 2.0]
                if rest_secs and float(rng.random()) < 0.25:
                    shift_s = float(sync_entry.shift_ms) / 1000.0
                    p_sec_overrides = [
                        {
                            "start_sec": max(0.0, (float(rs["start_sec"]) + shift_s) / prompt_rate),
                            "end_sec": max(0.0, (float(rs["end_sec"]) + shift_s) / prompt_rate),
                            "mode": "rest",
                        }
                        for rs in rest_secs[:2]
                    ]

            song_groups.append(
                collect_song_grpo_group(
                    policy=policy,
                    engine=engine,
                    times_ms_np=times_ms_np,
                    acoustic_u_np=acoustic_u_np,
                    duration_ms=duration_ms,
                    beat_grid=eff_grid,
                    salience=sal,
                    audio_ssm=ssm,
                    diff_token=diff_tok,
                    dan_tier=prompt_dan_tier,
                    target_sunny_sr=(prompt_target_sr if prompt_dan_tier is None else None),
                    rc_ln_mode=meta.rc_ln_mode,
                    style_tags=() if is_v43_or_v44 else meta.merged_style_tags,
                    style_major=p_major,
                    style_subtype=p_sub,
                    style_tech=p_tech,
                    section_overrides=p_sec_overrides,
                    structure=sf_use,
                    group_size=group_size,
                    temperature=temperature,
                    max_steps=max_steps,
                    seed=seed + step * 1009 + p_ord * 37,
                    amp_dtype=amp_dtype,
                    target_zero_lag_ms=target_zero_lag_ms,
                    use_cuda_graphs=(device.type == "cuda"),
                    reward_profile=reward_profile,
                    matched_prior_beat_sim=getattr(ssm, "matched_prior_beat_sim", None),
                    drums_3band_100hz=prompt_d3,
                )
            )

        step_m = apply_grpo_ppo_updates(
            policy=policy,
            ref_decoder=ref_decoder,
            song_groups=song_groups,
            optimizer=optimizer,
            ppo_epochs=ppo_epochs,
            temperature=temperature,
            clip_eps=clip_eps,
            beta_kl=beta_kl,
            grad_clip=grad_clip,
            amp_dtype=amp_dtype,
            micro_batch_rollouts=micro_batch_rollouts,
        )
        step_diags = step_m["diagnostics"]

        _cuda_sync(device)
        dt_step = time.perf_counter() - t_step0
        rec = {
            "step": step,
            "lr": cur_lr,
            "step_sec": round(dt_step, 2),
            "elapsed_sec": round(time.perf_counter() - t_start, 1),
            "loss_total": float(step_m["loss_total"]),
            "policy_loss": float(step_m["policy_loss"]),
            "mean_kl": float(step_m["mean_kl"]),
            "clip_frac": float(step_m["clip_frac"]),
            "mean_r_env": float(step_m["mean_r_env"]),
            "std_r_env": float(step_m["std_r_env"]),
            "mean_r_craft": float(step_m["mean_r_craft"]),
            "mean_r_diff": float(step_m["mean_r_diff"]),
            "mean_r_style": float(step_m["mean_r_style"]),
            "mean_r_struct": float(step_m["mean_r_struct"]),
            "mean_r_energy": float(step_m["mean_r_energy"]),
            "mean_r_ergo_soft": float(step_m["mean_r_ergo_soft"]),
            "mean_p_floor": float(step_m["mean_p_floor"]),
            "mean_notes": float(step_m["mean_notes"]),
            "mean_prec_no_air": float(step_m["mean_prec_no_air"]),
            "mean_recall_skeleton": float(step_m["mean_recall_skeleton"]),
            "mean_subbeat_accent_fidelity": float(step_m["mean_subbeat_accent_fidelity"]),
            "mean_beat_gated_motif_consistency": float(step_m["mean_beat_gated_motif_consistency"]),
            "subbeat_accent_fidelity": float(step_m["mean_subbeat_accent_fidelity"]),
            "beat_gated_motif_consistency": float(step_m["mean_beat_gated_motif_consistency"]),
        }
        _append_jsonl(log_path, rec)
        if step % int(gcfg.get("log_every", 5)) == 0 or step == 1:
            print(
                f"[grpo] step={step}/{total_steps} lr={cur_lr:.2e} R_env={rec['mean_r_env']:.4f}(±{rec['std_r_env']:.3f}) "
                f"R_craft={rec['mean_r_craft']:.4f} R_diff={rec['mean_r_diff']:.4f} p_fl={rec['mean_p_floor']:.3f} "
                f"accent={rec['subbeat_accent_fidelity']:.3f} motif={rec['beat_gated_motif_consistency']:.3f} "
                f"kl={rec['mean_kl']:.4f} clip={rec['clip_frac']:.3f} prec={rec['mean_prec_no_air']:.3f} "
                f"sec={dt_step:.1f}s",
                flush=True,
            )

        # Online Layer-A Divergence Kill-Switch
        tripped, reason = kill_switch.record_step(step_diags, mean_kl=rec["mean_kl"])
        if tripped:
            aborted = True
            abort_reason = reason
            print(f"[grpo] KILL-SWITCH TRIPPED at step={step}: {reason} -> halting cleanly (grpo_best.pt preserved!)", flush=True)
            break

        # Periodic val_eval_48.yaml evaluation & checkpointing
        if step % eval_every == 0 or step == total_steps:
            ck_p = out_dir / f"grpo_step_{step:04d}.pt"
            policy.save_checkpoint(ck_p, ablation_meta={"stage": "grpo", "step": step, **rec})
            ev_rep = evaluate_val_rollouts(
                policy,
                val_ds=val_ds,
                eval_val_limit=int(gcfg.get("eval_val_limit", 48)),
                seed=seed,
                cfg_scale=1.0,
                temperature=eval_temp,
                top_p=eval_top_p,
                max_steps=8000,
                critic=engine._critic,
                calibration=engine.calibration,
                target_zero_lag_ms=target_zero_lag_ms,
                amp_dtype=amp_dtype,
                val_eval_chart_ids=val_eval_chart_ids,
                reward_profile=reward_profile,
                val_precomputed_cache=val_precomputed_cache,
            )
            atomic_write_text(out_dir / f"eval_step_{step:04d}.json", json.dumps(ev_rep, indent=2, sort_keys=True) + "\n")
            s_val = float(ev_rep.get("S_val", -1.0))
            r_env_v = float(ev_rep.get("r_env", -99.0))
            milestones[f"step_{step}"] = {
                k: ev_rep[k]
                for k in _MILESTONE_KEYS
                if k in ev_rep
            }
            print(
                f"[grpo-eval] step={step} | S_val={s_val:.4f} (best={best_s_val:.4f}) "
                f"R_craft={ev_rep.get('r_craft', 0.0):.4f} R_env={r_env_v:.4f} "
                f"LayerA_t={ev_rep.get('LayerA_timing', 0.0):.4f} "
                f"accent={ev_rep.get('subbeat_accent_fidelity', 0.5):.3f} "
                f"motif={ev_rep.get('beat_gated_motif_consistency', 0.5):.3f} "
                f"p_floor={ev_rep.get('p_floor', 0.0):.4f} quads={ev_rep.get('quad_4k_ratio', 0.0):.4f}",
                flush=True,
            )
            # Composite champion check: strictly higher S_val OR equal S_val (+-0.002) with strictly better R_env
            if (s_val > best_s_val) or (abs(s_val - best_s_val) <= 0.002 and r_env_v > best_r_env):
                best_s_val = s_val
                best_r_env = r_env_v
                best_step = step
                policy.save_checkpoint(
                    out_dir / "grpo_best.pt",
                    ablation_meta={"stage": "grpo", "step": step, "S_val": best_s_val, "r_env": best_r_env},
                )

    policy.save_checkpoint(
        out_dir / "grpo_final.pt",
        ablation_meta={"stage": "grpo", "step": step if total_steps > 0 else 0, "aborted": aborted},
    )
    summary = {
        "schema_version": "v4.0",
        "sft_ckpt": str(sft_ckpt),
        "reward_profile": reward_profile,
        "balance_style_major": balance_style_major,
        "best_step": best_step,
        "best_S_val": best_s_val,
        "best_r_env": best_r_env,
        "aborted": aborted,
        "abort_reason": abort_reason,
        "wall_sec": round(time.perf_counter() - t_start, 1),
        "milestones": milestones,
    }
    atomic_write_text(out_dir / "grpo_summary.json", json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Liquid-Mania v4-RC Phase-5 GRPO Refinement Trainer")
    parser.add_argument("--config", type=str, required=True, help="Path to GRPO YAML config")
    parser.add_argument("--sft-ckpt", type=str, required=True, help="Converged SFT champion checkpoint path")
    parser.add_argument("--gate-report", type=str, required=True, help="Verified Wave-2 eval_real_chart_gate.json")
    parser.add_argument("--critic-ckpt", type=str, required=True, help="Frozen Wave-2 CraftCriticV4 checkpoint")
    parser.add_argument("--calibration-path", type=str, required=True, help="Frozen Wave-2 calibration_v4.json")
    parser.add_argument("--audio-mode", type=str, choices=("webdataset", "local_ref"), default="webdataset")
    parser.add_argument("--lazer-dir", type=str, default=None)
    parser.add_argument("--canonical-dir", type=str, default=None)
    parser.add_argument("--webdataset-dir", type=str, default=None)
    parser.add_argument("--demucs-dir", type=str, default=None)
    parser.add_argument("--salience-cache-dir", type=str, default=None)
    parser.add_argument("--structure-dir", type=str, default=None)
    parser.add_argument("--sidecar-name", type=str, default=None)
    parser.add_argument("--musicality-scores-path", type=str, default=None)
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--cache-max-gb", type=float, default=None)
    parser.add_argument("--val-eval-ids", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    run_grpo_trainer(args)
    return 0


__all__ = [
    "DRUMS_3BAND_CACHE_VERSION",
    "GrpoLossBreakdown",
    "OnlineLayerAKillSwitch",
    "apply_grpo_ppo_updates",
    "build_arg_parser",
    "collect_song_grpo_group",
    "collate_grpo_trajectories",
    "compute_grpo_group_advantages",
    "compute_style_balanced_probs",
    "compute_v4_grpo_loss",
    "evaluate_grpo_policy_and_kl",
    "freeze_non_grpo_parameters",
    "load_drums_3band_v44_npz",
    "main",
    "make_grpo_optimizer",
    "resolve_prompt_drums_3band_100hz",
    "restore_frozen_dur_beats_slices",
    "run_grpo_step_on_song",
    "run_grpo_trainer",
    "save_drums_3band_v44_npz",
    "score_grpo_rollout_bridged",
]


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
