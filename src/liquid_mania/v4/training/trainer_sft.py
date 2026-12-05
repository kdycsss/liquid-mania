"""Wave-3 SFT Trainer, Self-Contained ModelEMA, Critic Zero-Point Bridge & Unified Val Eval CLI.

Implements ``SPEC-liquid-v4-model.md §4–§6``:
- Self-contained ``ModelEMA(decay=0.999, warmup_steps=500)`` persisting ``num_updates`` inside
  ``state_dict()`` / ``load_state_dict()`` and stripping ``_orig_mod.`` prefixes under ``torch.compile``.
- PyTorch ``>= 2.2.0`` compatible ``GradScaler`` guard, Fused ``AdamW`` (CUDA with CPU fallback),
  cosine LR with linear warmup, ``grad_clip = 1.0``, ``bf16`` AMP on Ampere+ (``fp16`` fallback on
  older CUDA, ``fp32`` on CPU), and ``use_reentrant=False`` encoder gradient checkpointing.
- Runtime dual-budget micro-splitting stepping the optimizer strictly every ``eff_batch_size`` charts
  with exact ``len(sub_batch) / eff_batch_size`` backward loss scaling.
- Atomic ``trainer_state.pt`` persistence & ``--resume`` (zero EMA warmup reset, val/eval excluded
  from ``elapsed_train_sec``).
- Thin Phase-4 Critic Zero-Point Offset Bridge (``delta = -(train_ref_lag_ms - 3.0)``,
  ``ssm_beat_grid=orig_grid``, ``ssm_crop_offset_ms=-delta``, ``resolve_target_sunny_sr``) +
  ``V4GeneratedChart -> EvalChart`` adapter + deterministic 48-song ``val`` subset selector +
  advisory v3-regression scalars (``split_jump_osc_rate``, ``quad_4k_ratio``) without touching
  Wave-2 ``OfflineDiagnostics``.

Zero ``ncps``, ``beat_this``, ``torchaudio``, or legacy ``liquid_mania.{protocol,data,training}`` imports.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
import contextlib
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import random
import sys
import threading
import time
from typing import Any, Literal

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader
import yaml

from liquid_mania.v4.audio_ssm import AudioSSMResult, compute_audio_ssm
from liquid_mania.v4.dataset.audio_loader import AudioLoader
from liquid_mania.v4.dataset.osu_lossless import LosslessNote, compute_has_nontrivial_hitsounds
from liquid_mania.v4.eval._corpus_io import (
    RC_INVERTED_U_SR_BINS,
    TIER_RANK,
    FeatureCache,
    atomic_write_text,
    configure_off_c_temp,
)
from liquid_mania.v4.eval.critic import CraftCriticV4
from liquid_mania.v4.eval.diagnostics import compute_offline_diagnostics
from liquid_mania.v4.eval.grpo_reward import compute_grpo_reward, resolve_target_sunny_sr
from liquid_mania.v4.eval.schema import AudioSalience, CalibrationConfig, EvalChart
from liquid_mania.v4.model.liquid_v4_net import (
    LiquidManiaV4Net,
    V4GeneratedChart,
    V4GenerationRequest,
    V4ModelConfig,
)
from liquid_mania.v4.timing.interface import BeatGrid
from liquid_mania.v4.training.dataset import (
    TARGET_ZERO_LAG_MS,
    SyncIndexEntry,
    V4ChartMeta,
    V4SFTDataset,
    V4WindowedLengthBucketBatchSampler,
    build_or_load_sync_index,
    collate_v4_sft_batch,
    compute_v4_sampling_weights,
    load_v4_rc_corpus_metadata,
    split_batch_to_token_budget,
)
from liquid_mania.v4.training.losses import compute_v4_sft_losses


# ---------------------------------------------------------------------------
# Self-Contained ModelEMA (Persists num_updates, Strips _orig_mod. Prefix)
# ---------------------------------------------------------------------------


def _strip_orig_mod_prefix(state_dict: Mapping[str, Tensor]) -> dict[str, Tensor]:
    return {
        (k[10:] if k.startswith("_orig_mod.") else k): v
        for k, v in state_dict.items()
    }


class ModelEMA:
    """Exponential Moving Average persisting ``num_updates`` across ``--resume`` and stripping ``_orig_mod.``."""

    def __init__(
        self,
        model: nn.Module,
        *,
        decay: float = 0.999,
        warmup_steps: int = 500,
    ) -> None:
        if not (0.0 <= float(decay) <= 1.0):
            raise ValueError(f"EMA decay must be in [0, 1], got {decay}")
        self.decay: float = float(decay)
        self.warmup_steps: int = max(0, int(warmup_steps))
        self.num_updates: int = 0
        self.shadow: dict[str, Tensor] = {}
        for k, v in _strip_orig_mod_prefix(model.state_dict()).items():
            if v.is_floating_point():
                self.shadow[k] = v.detach().clone().to(dtype=torch.float32)
            else:
                self.shadow[k] = v.detach().clone()

    def effective_decay(self, num_updates: int | None = None) -> float:
        """Compute warmup-adjusted EMA decay for ``num_updates``."""
        n_upd = self.num_updates if num_updates is None else int(num_updates)
        if self.warmup_steps <= 0:
            return self.decay
        frac = min(1.0, float(max(0, n_upd)) / float(self.warmup_steps))
        return self.decay * frac

    @torch.no_grad()
    def update(self, model: nn.Module) -> float:
        """Update shadow weights from ``model`` (stripping ``_orig_mod.``) and return effective decay."""
        self.num_updates += 1
        d = self.effective_decay(self.num_updates)
        src = _strip_orig_mod_prefix(model.state_dict())
        for k, v in src.items():
            if k not in self.shadow:
                self.shadow[k] = (
                    v.detach().clone().to(dtype=torch.float32)
                    if v.is_floating_point()
                    else v.detach().clone()
                )
                continue
            sh = self.shadow[k]
            if sh.is_floating_point():
                sh.mul_(d).add_(v.detach().to(device=sh.device, dtype=sh.dtype), alpha=1.0 - d)
            else:
                sh.copy_(v.detach().to(device=sh.device))
        return d

    def state_dict(self) -> dict[str, Any]:
        """Serialize EMA state including ``num_updates`` for resume-safe checkpointing."""
        return {
            "decay": self.decay,
            "warmup_steps": self.warmup_steps,
            "num_updates": int(self.num_updates),
            "shadow": {k: v.detach().cpu() for k, v in self.shadow.items()},
        }

    def load_state_dict(
        self,
        state: Mapping[str, Any],
        *,
        device: str | torch.device | None = None,
    ) -> None:
        """Restore EMA shadow weights AND ``num_updates`` (never resetting warmup decay!)."""
        self.decay = float(state.get("decay", self.decay))
        self.warmup_steps = max(0, int(state.get("warmup_steps", self.warmup_steps)))
        self.num_updates = max(0, int(state["num_updates"]))
        raw_shadow = _strip_orig_mod_prefix(state["shadow"])
        new_shadow: dict[str, Tensor] = {}
        for k, v in raw_shadow.items():
            ref = self.shadow.get(k)
            target_dev = device if device is not None else (ref.device if ref is not None else v.device)
            if v.is_floating_point():
                new_shadow[k] = v.detach().clone().to(device=target_dev, dtype=torch.float32)
            else:
                new_shadow[k] = v.detach().clone().to(device=target_dev)
        self.shadow = new_shadow

    @contextlib.contextmanager
    def apply_to(self, model: nn.Module) -> Iterator[None]:
        """Temporarily load EMA shadow weights onto ``model`` for validation/eval, restoring on exit."""
        raw_model = getattr(model, "_orig_mod", model)
        backup = {k: v.detach().clone() for k, v in raw_model.state_dict().items()}
        try:
            ema_cast = {
                k: self.shadow[k].to(device=v.device, dtype=v.dtype) if k in self.shadow else v
                for k, v in backup.items()
            }
            raw_model.load_state_dict(ema_cast, strict=True)
            yield
        finally:
            raw_model.load_state_dict(backup, strict=True)


# ---------------------------------------------------------------------------
# PyTorch >= 2.2 Compatibility Helpers (GradScaler, Fused AdamW, Cosine LR)
# ---------------------------------------------------------------------------


def make_grad_scaler(enabled: bool, device_type: str = "cuda") -> Any:
    """PyTorch 2.2.x compatible GradScaler factory (``torch.amp`` with ``torch.cuda.amp`` fallback)."""
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler(device_type, enabled=bool(enabled))
        except TypeError:
            pass
    return torch.cuda.amp.GradScaler(enabled=bool(enabled))


def make_fused_adamw(
    model: nn.Module,
    *,
    lr: float = 3e-4,
    weight_decay: float = 0.02,
    betas: tuple[float, float] = (0.9, 0.95),
    device_type: str = "cuda",
) -> torch.optim.AdamW:
    """Create Fused AdamW on CUDA (standard fallback on CPU), excluding 1D/bias/tau params from decay."""
    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or name.endswith(".bias") or "norm" in name or "log_tau0" in name or "table" in name:
            no_decay_params.append(p)
        else:
            decay_params.append(p)

    groups = [
        {"params": decay_params, "weight_decay": float(weight_decay)},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    if device_type == "cuda":
        try:
            return torch.optim.AdamW(groups, lr=float(lr), betas=betas, fused=True)
        except (TypeError, RuntimeError):
            pass
    return torch.optim.AdamW(groups, lr=float(lr), betas=betas)


def compute_cosine_lr(
    step: int,
    *,
    total_steps: int,
    warmup_steps: int,
    lr: float,
    min_lr: float,
) -> float:
    """Linear warmup over ``[0, warmup_steps)`` followed by cosine decay to ``min_lr``."""
    s = max(0, int(step))
    warm = max(0, int(warmup_steps))
    tot = max(1, int(total_steps))
    if warm > 0 and s < warm:
        return float(lr) * float(s + 1) / float(warm)
    if s >= tot:
        return float(min_lr)
    denom = max(1, tot - warm)
    progress = float(s - warm) / float(denom)
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))
    return float(min_lr) + (float(lr) - float(min_lr)) * cosine


def parse_variant_override(variant: str) -> tuple[Literal["A1", "A2", "A3"], Literal["D0", "D1"]]:
    """Parse CLI ``--variant`` such as ``A1_D0``, ``A2_D0``, ``A3_D0``, ``A2_D1``."""
    parts = str(variant).strip().upper().split("_")
    if len(parts) != 2 or parts[0] not in ("A1", "A2", "A3") or parts[1] not in ("D0", "D1"):
        raise ValueError(
            f"Invalid --variant={variant!r}; expected '<A1|A2|A3>_<D0|D1>' (e.g. 'A2_D0')"
        )
    return parts[0], parts[1]  # type: ignore[return-value]


def _resolve_device_and_amp(
    device_arg: str,
    amp_dtype_name: str,
) -> tuple[torch.device, torch.dtype | None, bool]:
    if device_arg == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_arg)

    if device.type != "cuda":
        return device, None, False

    req = str(amp_dtype_name).strip().lower()
    if req in ("fp32", "float32", "none"):
        return device, None, False
    if req in ("bf16", "bfloat16"):
        if torch.cuda.is_bf16_supported():
            return device, torch.bfloat16, False
        return device, torch.float16, True
    if req in ("fp16", "float16"):
        return device, torch.float16, True
    raise ValueError(f"Unsupported amp_dtype={amp_dtype_name!r}")


def _save_torch_atomic(payload: dict[str, Any], path: Path) -> Path:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        torch.save(payload, tmp)
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return dst


def _move_batch_to_device(batch: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in batch.items():
        if isinstance(v, Tensor) and k != "ptr_chunk_k_min":
            out[k] = v.to(device=device, non_blocking=(device.type == "cuda"))
        else:
            out[k] = v
    return out


# ---------------------------------------------------------------------------
# Adapter, Thin Phase-4 Critic Zero-Point Offset Bridge & Advisory Scalars
# ---------------------------------------------------------------------------


def generated_chart_to_eval_chart(
    gen: V4GeneratedChart,
    beat_grid: BeatGrid,
    *,
    rc_ln_mode: Literal["pure_rice", "deco_ln_only"],
    dan_tier: str | None = None,
    target_sunny_sr: float | None = None,
    style_tags: Sequence[str] = (),
) -> EvalChart:
    """Adapt Wave-3 ``V4GeneratedChart`` into Wave-2 ``EvalChart`` (strictly ``is_generated_v4_rc=True``)."""
    starts = np.asarray(gen.note_start_ms, dtype=np.float64)
    ends = np.maximum(np.asarray(gen.note_end_ms, dtype=np.float64), starts)
    lanes = np.asarray(gen.lanes, dtype=np.uint8)
    is_ln = ends > starts
    hs = np.asarray(gen.hitsound, dtype=np.uint8)
    vol = np.asarray(gen.volume, dtype=np.uint8)

    lossless_notes = [
        LosslessNote(
            start_time_ms=float(starts[i]),
            end_time_ms=float(ends[i]),
            lane=int(lanes[i]),
            is_ln=bool(is_ln[i]),
            hitsound=int(hs[i]),
            normal_set=1,
            addition_set=1,
            sample_index=0,
            volume=int(vol[i]),
            filename=None,
        )
        for i in range(starts.size)
    ]
    has_hs = compute_has_nontrivial_hitsounds(lossless_notes) if lossless_notes else False

    return EvalChart(
        start_ms=starts,
        end_ms=ends,
        lane=lanes,
        is_ln=is_ln,
        hitsound=hs,
        volume=vol,
        beat_grid=beat_grid,
        rc_ln_mode=rc_ln_mode,
        is_generated_v4_rc=True,
        dan_tier=dan_tier,
        target_sunny_sr=target_sunny_sr,
        style_tags=tuple(str(t) for t in style_tags),
        has_nontrivial_hitsounds=has_hs,
    )


def score_rollout_with_critic_bridge(
    critic: CraftCriticV4,
    eval_chart: EvalChart,
    salience: AudioSalience,
    audio_ssm: AudioSSMResult,
    calibration: CalibrationConfig,
    *,
    target_zero_lag_ms: float = TARGET_ZERO_LAG_MS,
) -> float:
    """Thin Phase-4 Critic Zero-Point Offset Bridge aligning 0 ms rollouts to frozen Wave-2 Critic.

    Matches ``validate_real_charts.py:613-621``:
      - Resolves ``dan_tier`` via ``resolve_target_sunny_sr``;
      - Shifts temporary ``EvalChart`` view & ``BeatGrid`` by
        ``delta = -(calibration.train_ref_lag_ms - target_zero_lag_ms)``;
      - Calls ``critic.score(shifted_chart, salience, audio_ssm,
        ssm_beat_grid=eval_chart.beat_grid, ssm_crop_offset_ms=-delta)``.
    """
    resolved_sr = resolve_target_sunny_sr(eval_chart, calibration)
    delta = -(float(calibration.train_ref_lag_ms) - float(target_zero_lag_ms))

    shifted_s = eval_chart.start_ms + delta
    shifted_e = eval_chart.end_ms + delta
    keep = np.isfinite(shifted_s) & (shifted_s >= 0.0)
    shifted_grid = eval_chart.beat_grid.shift_offset(delta)

    shifted_chart = EvalChart(
        start_ms=shifted_s[keep],
        end_ms=np.maximum(shifted_e[keep], shifted_s[keep]),
        lane=eval_chart.lane[keep],
        is_ln=eval_chart.is_ln[keep],
        hitsound=eval_chart.hitsound[keep],
        volume=eval_chart.volume[keep],
        beat_grid=shifted_grid,
        rc_ln_mode=eval_chart.rc_ln_mode,
        is_generated_v4_rc=eval_chart.is_generated_v4_rc,
        dan_tier=eval_chart.dan_tier,
        target_sunny_sr=(resolved_sr if eval_chart.target_sunny_sr is None else eval_chart.target_sunny_sr),
        style_tags=eval_chart.style_tags,
        has_nontrivial_hitsounds=eval_chart.has_nontrivial_hitsounds,
    )
    return float(
        critic.score(
            shifted_chart,
            salience,
            audio_ssm,
            ssm_beat_grid=eval_chart.beat_grid,
            ssm_crop_offset_ms=-delta,
        )
    )


def compute_advisory_craft_scalars(gen: V4GeneratedChart) -> dict[str, float]:
    """Compute advisory v3-regression scalars without modifying Wave-2 ``OfflineDiagnostics``.

    - ``split_jump_osc_rate``: fraction of consecutive row transitions matching
      ``{0,1} <-> {2,3}`` with ``dt_ms <= 200.0``.
    - ``quad_4k_ratio``: fraction of grouped rows with all 4 lanes active (``0b1111``).
    """
    starts = np.asarray(gen.note_start_ms, dtype=np.float64)
    lanes = np.asarray(gen.lanes, dtype=np.uint8)
    valid = np.isfinite(starts) & (starts >= 0.0)
    if not np.any(valid):
        return {"split_jump_osc_rate": 0.0, "quad_4k_ratio": 0.0}

    s = starts[valid]
    l = lanes[valid] & 0x3
    order = np.argsort(s, kind="mergesort")
    s = s[order]
    l = l[order]

    row_times: list[float] = []
    row_masks: list[int] = []
    anchor = float(s[0])
    cur_mask = 1 << int(l[0])
    for i in range(1, s.size):
        t_i = float(s[i])
        if (t_i - anchor) <= 2.0:
            cur_mask |= 1 << int(l[i])
        else:
            row_times.append(anchor)
            row_masks.append(cur_mask)
            anchor = t_i
            cur_mask = 1 << int(l[i])
    row_times.append(anchor)
    row_masks.append(cur_mask)

    n_rows = len(row_masks)
    quad_ratio = float(sum(1 for m in row_masks if m == 0b1111)) / float(max(1, n_rows))
    if n_rows < 2:
        return {"split_jump_osc_rate": 0.0, "quad_4k_ratio": quad_ratio}

    osc = 0
    for i in range(n_rows - 1):
        dt = row_times[i + 1] - row_times[i]
        m0 = row_masks[i]
        m1 = row_masks[i + 1]
        if dt <= 200.0 and ((m0 == 0b0011 and m1 == 0b1100) or (m0 == 0b1100 and m1 == 0b0011)):
            osc += 1
    osc_rate = float(osc) / float(n_rows - 1)
    return {"split_jump_osc_rate": osc_rate, "quad_4k_ratio": quad_ratio}


# ---------------------------------------------------------------------------
# Deterministic 48-Song Val Subset Selector & Unified Ablation Evaluator
# ---------------------------------------------------------------------------


def _sr_bin_label(sr: float) -> str:
    for name, lo, hi, _ in RC_INVERTED_U_SR_BINS:
        if lo <= sr < hi:
            return name
    return RC_INVERTED_U_SR_BINS[0][0] if sr < RC_INVERTED_U_SR_BINS[0][1] else RC_INVERTED_U_SR_BINS[-1][0]


def _primary_style_label(tags: Sequence[str]) -> str:
    tag_set = set(tags)
    for st in ("tech", "chordjack", "handstream", "jumpstream", "stream"):
        if st in tag_set:
            return st
    return "other"


def select_deterministic_val_eval_subset(
    val_meta: Sequence[V4ChartMeta],
    *,
    limit: int = 48,
    seed: int = 42,
) -> list[V4ChartMeta]:
    """Deterministically select up to ``limit`` unique-song ``val`` charts stratified by SR bin & style."""
    if not val_meta or int(limit) <= 0:
        return []

    def _rep_key(r: V4ChartMeta) -> tuple[Any, ...]:
        return (
            TIER_RANK.get(r.source_tier, len(TIER_RANK) + 1),
            -round(float(r.sunny_sr), 6),
            r.chart_id,
        )

    by_audio: dict[str, list[V4ChartMeta]] = defaultdict(list)
    for r in val_meta:
        by_audio[r.audio_sha256.lower()].append(r)
    unique_reps = [min(group, key=_rep_key) for group in by_audio.values()]

    n_avail = len(unique_reps)
    target_n = min(int(limit), n_avail)
    if target_n >= n_avail:
        return sorted(unique_reps, key=lambda r: r.chart_id)

    by_stratum: dict[str, list[V4ChartMeta]] = defaultdict(list)
    for rep in unique_reps:
        sk = f"{_sr_bin_label(rep.sunny_sr)}:{_primary_style_label(rep.merged_style_tags)}"
        by_stratum[sk].append(rep)
    for rows in by_stratum.values():
        rows.sort(key=lambda r: r.chart_id)

    strata_keys = sorted(by_stratum.keys())
    quotas: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []
    allocated = 0
    for sk in strata_keys:
        exact = float(target_n) * float(len(by_stratum[sk])) / float(n_avail)
        base = int(math.floor(exact))
        quotas[sk] = base
        allocated += base
        remainders.append((-(exact - base), sk))

    remainders.sort()
    rem_slots = target_n - allocated
    for _, sk in remainders:
        if rem_slots <= 0:
            break
        if quotas[sk] < len(by_stratum[sk]):
            quotas[sk] += 1
            rem_slots -= 1

    rng = random.Random(int(seed))
    selected: list[V4ChartMeta] = []
    for sk in strata_keys:
        q = quotas[sk]
        if q <= 0:
            continue
        pool = by_stratum[sk]
        chosen = rng.sample(pool, q) if q < len(pool) else list(pool)
        selected.extend(chosen)

    selected.sort(key=lambda r: r.chart_id)
    return selected


def compute_layer_a_ablation_scores(diag: Any) -> tuple[float, float]:
    """Compute exact §4 ``(LayerA_timing, LayerA_composite)`` in ``[0, 1]``."""
    acc_norm = 0.5 * (float(diag.accent_corr) + 1.0)
    layer_a_timing = (
        0.40 * float(diag.prec_no_air)
        + 0.40 * float(diag.recall_skeleton)
        + 0.20 * acc_norm
    )
    layer_a_composite = (
        0.25 * float(diag.prec_no_air)
        + 0.25 * float(diag.recall_skeleton)
        + 0.15 * acc_norm
        + 0.20 * float(diag.layer_consistency)
        + 0.15 * float(diag.section_consistency)
    )
    return float(layer_a_timing), float(layer_a_composite)


@torch.no_grad()
def evaluate_val_teacher_forced(
    model: nn.Module,
    ema: ModelEMA | None,
    val_ds: V4SFTDataset,
    *,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    max_n_budget: int = 18000,
    max_l_budget: int = 96000,
    bucket_batch_size: int = 4,
    max_charts: int = 0,
    w_time: float = 1.0,
    w_note: float = 1.0,
    w_hs: float = 0.3,
    sustain_pos_weight: float = 4.0,
) -> dict[str, float]:
    """Run teacher-forced validation loss & offset MAE under EMA weights."""
    n_total = len(val_ds)
    if n_total == 0:
        return {
            "val_loss": float("inf"),
            "val_l_time": 0.0,
            "val_l_note": 0.0,
            "val_l_hitsound": 0.0,
            "val_offset_mae_ms": 0.0,
            "val_charts": 0.0,
        }

    n_eval = min(n_total, int(max_charts)) if int(max_charts) > 0 else n_total
    raw_model = getattr(model, "_orig_mod", model)
    was_training = raw_model.training
    raw_model.eval()

    ctx_ema = ema.apply_to(raw_model) if ema is not None else contextlib.nullcontext()
    amp_ctx: Any = (
        torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
        if (amp_dtype is not None and device.type == "cuda")
        else contextlib.nullcontext()
    )

    acc_loss = 0.0
    acc_time = 0.0
    acc_note = 0.0
    acc_hs = 0.0
    acc_mae = 0.0
    acc_count = 0

    try:
        with ctx_ema:
            for start in range(0, n_eval, max(1, int(bucket_batch_size))):
                end = min(n_eval, start + max(1, int(bucket_batch_size)))
                raw_items = [val_ds[i] for i in range(start, end)]
                for sub_items in split_batch_to_token_budget(
                    raw_items, max_n_budget=max_n_budget, max_l_budget=max_l_budget
                ):
                    batch = collate_v4_sft_batch(
                        sub_items,
                        q_chunk_size=val_ds.model_config.q_chunk_size,
                        w_look_ms=val_ds.model_config.w_look_sec * 1000.0,
                    )
                    batch_dev = _move_batch_to_device(batch, device)
                    with amp_ctx:
                        outputs = raw_model(batch_dev)
                        bd = compute_v4_sft_losses(
                            outputs,
                            batch_dev,
                            w_time=w_time,
                            w_note=w_note,
                            w_hs=w_hs,
                            sustain_pos_weight=sustain_pos_weight,
                        )
                    b_sz = len(sub_items)
                    acc_loss += float(bd.total.item()) * b_sz
                    acc_time += float(bd.l_time.item()) * b_sz
                    acc_note += float(bd.l_note.item()) * b_sz
                    acc_hs += float(bd.l_hitsound.item()) * b_sz
                    acc_mae += float(bd.offset_mae_ms.item()) * b_sz
                    acc_count += b_sz
    finally:
        if was_training:
            raw_model.train()

    denom = float(max(1, acc_count))
    return {
        "val_loss": acc_loss / denom,
        "val_l_time": acc_time / denom,
        "val_l_note": acc_note / denom,
        "val_l_hitsound": acc_hs / denom,
        "val_offset_mae_ms": acc_mae / denom,
        "val_charts": float(acc_count),
    }


@torch.no_grad()
def evaluate_val_rollouts(
    model: LiquidManiaV4Net,
    *,
    val_ds: V4SFTDataset,
    eval_val_limit: int = 48,
    seed: int = 42,
    cfg_scale: float = 1.0,
    temperature: float = 0.85,
    top_p: float = 0.92,
    max_steps: int = 8000,
    critic: CraftCriticV4 | None = None,
    calibration: CalibrationConfig | None = None,
    target_zero_lag_ms: float = TARGET_ZERO_LAG_MS,
) -> dict[str, Any]:
    """Run unified autoregressive ``--eval-val-metrics`` on deterministic ``val`` subset with Critic bridge."""
    selected = select_deterministic_val_eval_subset(val_ds.meta_rows, limit=eval_val_limit, seed=seed)
    was_training = model.training
    model.eval()

    per_chart: list[dict[str, Any]] = []
    try:
        for idx, meta in enumerate(selected):
            sync_entry = val_ds.sync_index[meta.chart_id]
            raw_grid = val_ds.get_raw_grid(meta.chart_id)
            aligned_grid = raw_grid.shift_offset(sync_entry.shift_ms)
            sha = meta.audio_sha256.lower()

            if model.config.demucs_variant == "D1":
                wav = val_ds.audio_loader.load_5ch_48k(sha)
                mix = np.ascontiguousarray(wav[0], dtype=np.float32)
            else:
                wav = val_ds.audio_loader.load_mono_48k(sha)
                mix = wav

            sal = val_ds.feature_cache.load_salience(sha)
            eval_ssm = val_ds.feature_cache.load_ssm(sha, aligned_grid.base_beat_grid_hash())
            if sal is None or eval_ssm is None:
                sal, eval_ssm = val_ds.feature_cache.get_or_compute(
                    sha, aligned_grid, val_ds.audio_loader, waveform=mix
                )

            diff_tok = (
                model.prefix_vocab.format_dan_token(meta.dan_tier)
                if meta.dan_tier is not None
                else model.prefix_vocab.format_sunny_token(meta.sunny_sr)
            )
            req = V4GenerationRequest(
                waveform=wav,
                beat_grid=aligned_grid,
                diff_token=diff_tok,
                rc_ln_mode=meta.rc_ln_mode,
                style_tags=meta.merged_style_tags,
                negative_style_tags=(),
                cfg_scale=float(cfg_scale),
                temperature=float(temperature),
                top_p=float(top_p),
                seed=int(seed) + idx,
                audio_ssm=eval_ssm,
            )

            t0 = time.perf_counter()
            gen = model.generate(req, max_steps=int(max_steps))
            gen_sec = time.perf_counter() - t0

            eval_chart = generated_chart_to_eval_chart(
                gen,
                aligned_grid,
                rc_ln_mode=meta.rc_ln_mode,
                dan_tier=meta.dan_tier,
                target_sunny_sr=meta.sunny_sr if meta.dan_tier is None else None,
                style_tags=meta.merged_style_tags,
            )
            diag = compute_offline_diagnostics(
                eval_chart,
                waveform=None,
                sample_rate=model.config.sample_rate,
                audio_ssm=eval_ssm,
                salience=sal,
                osu_text=None,
            )
            layer_a_timing, layer_a_comp = compute_layer_a_ablation_scores(diag)
            adv = compute_advisory_craft_scalars(gen)

            rec: dict[str, Any] = {
                "chart_id": meta.chart_id,
                "audio_sha256": sha,
                "source_tier": meta.source_tier,
                "rc_ln_mode": meta.rc_ln_mode,
                "diff_token": diff_tok,
                "gen_sec": float(gen_sec),
                "note_count": int(diag.note_count),
                "ln_count": int(diag.ln_count),
                "stub_ln_count": int(diag.stub_ln_count),
                "prec_no_air": float(diag.prec_no_air),
                "recall_skeleton": float(diag.recall_skeleton),
                "accent_corr": float(diag.accent_corr),
                "layer_consistency": float(diag.layer_consistency),
                "section_consistency": float(diag.section_consistency),
                "section_contrast": float(diag.section_contrast),
                "pr_corr": float(diag.pr_corr),
                "sunny_sr": float(diag.sunny_sr),
                "mechanical_loop_bars": int(diag.mechanical_loop_bars),
                "LayerA_timing": float(layer_a_timing),
                "LayerA_composite": float(layer_a_comp),
                "split_jump_osc_rate": float(adv["split_jump_osc_rate"]),
                "quad_4k_ratio": float(adv["quad_4k_ratio"]),
            }

            if critic is not None and calibration is not None:
                r_craft = score_rollout_with_critic_bridge(
                    critic,
                    eval_chart,
                    sal,
                    eval_ssm,
                    calibration,
                    target_zero_lag_ms=target_zero_lag_ms,
                )
                s_val = 0.5 * layer_a_comp + 0.5 * r_craft
                grpo_out = compute_grpo_reward(
                    eval_chart,
                    diag,
                    r_craft,
                    calibration,
                    has_active_audio=bool(np.any(sal.active_mask)),
                )
                rec["r_craft"] = float(r_craft)
                rec["S_val"] = float(s_val)
                rec["r_diff"] = float(grpo_out.r_diff)
                rec["r_env"] = float(grpo_out.r_env)
                rec["p_floor"] = float(grpo_out.p_floor)
                rec["veto_active_hole"] = float(grpo_out.veto_flags["active_hole"])
                rec["veto_stub_ln"] = float(grpo_out.veto_flags["stub_ln"])
                rec["veto_mechanical_loop"] = float(grpo_out.veto_flags["mechanical_loop"])

            per_chart.append(rec)
    finally:
        if was_training:
            model.train()

    def _mean(key: str) -> float:
        vals = [float(r[key]) for r in per_chart if key in r]
        return float(np.mean(vals)) if vals else 0.0

    summary: dict[str, Any] = {
        "schema_version": "v4.0",
        "n_evaluated": len(per_chart),
        "trigger_variant": model.config.trigger_variant,
        "demucs_variant": model.config.demucs_variant,
        "LayerA_timing": _mean("LayerA_timing"),
        "LayerA_composite": _mean("LayerA_composite"),
        "prec_no_air": _mean("prec_no_air"),
        "recall_skeleton": _mean("recall_skeleton"),
        "accent_corr": _mean("accent_corr"),
        "layer_consistency": _mean("layer_consistency"),
        "section_consistency": _mean("section_consistency"),
        "section_contrast": _mean("section_contrast"),
        "pr_corr": _mean("pr_corr"),
        "split_jump_osc_rate": _mean("split_jump_osc_rate"),
        "quad_4k_ratio": _mean("quad_4k_ratio"),
        "mean_note_count": _mean("note_count"),
        "mean_gen_sec": _mean("gen_sec"),
        "stub_ln_total": int(sum(int(r["stub_ln_count"]) for r in per_chart)),
        "per_chart": per_chart,
    }
    if critic is not None and calibration is not None:
        summary["r_craft"] = _mean("r_craft")
        summary["S_val"] = _mean("S_val")
        summary["r_diff"] = _mean("r_diff")
        summary["r_env"] = _mean("r_env")
        summary["p_floor"] = _mean("p_floor")
        summary["veto_active_hole_mean"] = _mean("veto_active_hole")
        summary["veto_stub_ln_mean"] = _mean("veto_stub_ln")
        summary["veto_mechanical_loop_mean"] = _mean("veto_mechanical_loop")
    return summary


# ---------------------------------------------------------------------------
# Main SFT Training & Evaluation Orchestrator
# ---------------------------------------------------------------------------


def _load_yaml_config(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping in YAML config {path}")
    return raw


def _set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _append_jsonl(path: Path, rec: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(rec), sort_keys=True) + "\n")


def _load_optional_critic_and_calibration(
    critic_ckpt: Path | None,
    calibration_path: Path | None,
    device: torch.device,
) -> tuple[CraftCriticV4 | None, CalibrationConfig | None]:
    if critic_ckpt is None and calibration_path is None:
        return None, None
    if critic_ckpt is None or calibration_path is None:
        raise ValueError("Both --critic-ckpt and --calibration-path must be provided together")
    cal = CalibrationConfig.from_json(Path(calibration_path))
    critic = CraftCriticV4.from_checkpoint(Path(critic_ckpt), device=device, weights_only=True)
    critic.eval()
    return critic, cal


def run_sft_trainer(args: argparse.Namespace) -> dict[str, Any]:
    """Execute SFT training (with optional ``--resume``) and/or ``--eval-only`` / ``--eval-val-metrics``."""
    cfg = _load_yaml_config(Path(args.config))
    model_dict = dict(cfg.get("model", {}))
    train_cfg = dict(cfg.get("training", {}))
    data_cfg = dict(cfg.get("data", {}))

    if args.variant:
        trig_v, dem_v = parse_variant_override(args.variant)
        model_dict["trigger_variant"] = trig_v
        model_dict["demucs_variant"] = dem_v

    model_cfg = V4ModelConfig(**model_dict)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cache_dir = Path(args.cache_dir) if args.cache_dir else (out_dir / "cache_v4_stage1")
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_max_gb = float(args.cache_max_gb) if args.cache_max_gb is not None else float(data_cfg.get("cache_max_gb", 30.0))

    canonical_dir = Path(args.canonical_dir)
    configure_off_c_temp(canonical_dir=canonical_dir, temp_dir=cache_dir / "_tmp")

    seed = int(train_cfg.get("seed", 42))
    _set_global_seed(seed)

    device, amp_dtype, use_scaler = _resolve_device_and_amp(
        str(args.device), str(train_cfg.get("amp_dtype", "bf16"))
    )

    audio_loader = AudioLoader(
        mode=args.audio_mode,
        canonical_dir=canonical_dir if args.audio_mode == "local_ref" else None,
        lazer_dir=Path(args.lazer_dir) if args.lazer_dir else None,
        webdataset_dir=Path(args.webdataset_dir) if args.webdataset_dir else None,
        demucs_dir=Path(args.demucs_dir) if args.demucs_dir else None,
    )

    # Load Wave-3 RC eligible train & val metadata (benchmark_holdout stays 100% sealed!)
    splits_to_load: tuple[str, ...] = ("val",) if args.eval_only else ("train", "val")
    all_meta = load_v4_rc_corpus_metadata(
        canonical_dir,
        splits=splits_to_load,
        subset_path=Path(args.subset) if args.subset else None,
        min_sunny_sr=float(data_cfg.get("min_sunny_sr", 3.0)),
        max_sunny_sr=float(data_cfg.get("max_sunny_sr", 9.5)),
        min_note_count=int(data_cfg.get("min_note_count", 100)),
        max_grouped_rows=int(data_cfg.get("max_grouped_rows", 8000)),
    )

    # Lazy <cache_dir>/sync_index_v4.parquet (never mutates Wave-2 audio_sidecar_v4.parquet!)
    sync_index: dict[str, SyncIndexEntry] = build_or_load_sync_index(
        all_meta,
        canonical_dir=canonical_dir,
        salience_cache_dir=Path(args.salience_cache_dir) if args.salience_cache_dir else None,
        cache_dir=cache_dir,
        audio_loader=audio_loader,
        target_zero_lag_ms=float(data_cfg.get("target_zero_lag_ms", TARGET_ZERO_LAG_MS)),
        min_coverage=float(data_cfg.get("min_coverage", 0.50)),
        max_offgrid_ratio=float(data_cfg.get("max_offgrid_ratio", 0.50)),
        min_contrast=float(data_cfg.get("min_sync_contrast", 3.0)),
    )

    train_meta = [m for m in all_meta if m.split == "train"]
    val_meta = [m for m in all_meta if m.split == "val"]

    val_ds = V4SFTDataset(
        val_meta,
        sync_index=sync_index,
        canonical_dir=canonical_dir,
        audio_loader=audio_loader,
        salience_cache_dir=Path(args.salience_cache_dir) if args.salience_cache_dir else None,
        cache_dir=cache_dir,
        model_config=model_cfg,
        is_train=False,
        cache_max_gb=cache_max_gb,
        seed=seed + 1000,
    )

    eval_val_limit = int(args.eval_val_limit) if args.eval_val_limit is not None else int(train_cfg.get("eval_val_limit", 48))

    # ------------------------------------------------------------------
    # --eval-only fast path (evaluate an existing saved Wave-4 checkpoint)
    # ------------------------------------------------------------------
    if args.eval_only:
        ckpt_path = Path(args.ckpt) if args.ckpt else (out_dir / "best_val_loss.pt")
        if not ckpt_path.is_file():
            ckpt_path = out_dir / "final.pt"
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found for --eval-only: {ckpt_path}")

        eval_model = LiquidManiaV4Net.from_checkpoint(ckpt_path, device=device, use_ema=True)
        val_ds_eval = V4SFTDataset(
            val_meta,
            sync_index=sync_index,
            canonical_dir=canonical_dir,
            audio_loader=audio_loader,
            salience_cache_dir=Path(args.salience_cache_dir) if args.salience_cache_dir else None,
            cache_dir=cache_dir,
            model_config=eval_model.config,
            is_train=False,
            cache_max_gb=cache_max_gb,
            seed=seed + 1000,
        )
        critic, cal = _load_optional_critic_and_calibration(
            Path(args.critic_ckpt) if args.critic_ckpt else None,
            Path(args.calibration_path) if args.calibration_path else None,
            device,
        )
        eval_report = evaluate_val_rollouts(
            eval_model,
            val_ds=val_ds_eval,
            eval_val_limit=eval_val_limit,
            seed=seed,
            cfg_scale=float(train_cfg.get("eval_cfg_scale", 1.0)),
            temperature=float(train_cfg.get("eval_temperature", 0.85)),
            top_p=float(train_cfg.get("eval_top_p", 0.92)),
            max_steps=int(train_cfg.get("eval_max_steps", 8000)),
            critic=critic,
            calibration=cal,
            target_zero_lag_ms=float(data_cfg.get("target_zero_lag_ms", TARGET_ZERO_LAG_MS)),
        )
        eval_report["checkpoint"] = str(ckpt_path)
        atomic_write_text(out_dir / "eval_val_metrics.json", json.dumps(eval_report, indent=2, sort_keys=True) + "\n")
        return eval_report

    # ------------------------------------------------------------------
    # Full SFT Training Path
    # ------------------------------------------------------------------
    train_ds = V4SFTDataset(
        train_meta,
        sync_index=sync_index,
        canonical_dir=canonical_dir,
        audio_loader=audio_loader,
        salience_cache_dir=Path(args.salience_cache_dir) if args.salience_cache_dir else None,
        cache_dir=cache_dir,
        model_config=model_cfg,
        is_train=True,
        cache_max_gb=cache_max_gb,
        p_varispeed=float(data_cfg.get("p_varispeed", 0.30)),
        p_mirror=float(data_cfg.get("p_mirror", 0.50)),
        p_grid_jitter=float(data_cfg.get("p_grid_jitter", 0.30)),
        p_octave_relabel=float(data_cfg.get("p_octave_relabel", 0.05)),
        seed=seed,
    )
    if len(train_ds) == 0:
        raise RuntimeError("Zero synced eligible training charts available after Tri-Modal alignment")

    weights = compute_v4_sampling_weights(
        train_ds.meta_rows,
        core_multiplier=float(data_cfg.get("core_multiplier", 2.0)),
        max_cluster_mult=float(data_cfg.get("max_cluster_mult", 2.5)),
        max_oversample_cap=float(data_cfg.get("max_oversample_cap", 3.5)),
    )
    length_costs = train_ds.estimate_length_costs()

    total_steps = int(train_cfg.get("total_steps", 4000))
    warmup_steps = int(train_cfg.get("warmup_steps", 200))
    val_every = max(1, int(train_cfg.get("val_every", 500)))
    early_stopping_patience = int(train_cfg.get("early_stopping_patience", 0))
    lr = float(train_cfg.get("lr", 3.0e-4))
    min_lr = float(train_cfg.get("min_lr", 1.0e-5))
    weight_decay = float(train_cfg.get("weight_decay", 0.02))
    betas_raw = train_cfg.get("betas", [0.9, 0.95])
    betas = (float(betas_raw[0]), float(betas_raw[1]))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    eff_batch_size = max(1, int(train_cfg.get("eff_batch_size", 32)))
    bucket_batch_size = max(1, int(train_cfg.get("bucket_batch_size", 4)))
    bucket_window_size = max(bucket_batch_size, int(train_cfg.get("bucket_window_size", 64)))
    max_n_budget = int(train_cfg.get("max_n_budget", 18000))
    max_l_budget = int(train_cfg.get("max_l_budget", 96000))
    w_time = float(train_cfg.get("w_time", 1.0))
    w_note = float(train_cfg.get("w_note", 1.0))
    w_hs = float(train_cfg.get("w_hs", 0.3))
    ema_decay = float(train_cfg.get("ema_decay", 0.999))
    ema_warmup_steps = int(train_cfg.get("ema_warmup_steps", 500))
    grad_ckpt_enc = bool(train_cfg.get("grad_checkpoint_encoder", True))
    use_compile = bool(train_cfg.get("torch_compile", False)) and device.type == "cuda" and (not sys.platform.startswith("win"))
    num_workers = int(train_cfg.get("num_workers", 0))
    val_max_charts = int(train_cfg.get("val_max_charts", 0))

    raw_model = LiquidManiaV4Net(model_cfg, grad_checkpoint_encoder=grad_ckpt_enc).to(device=device)
    ema = ModelEMA(raw_model, decay=ema_decay, warmup_steps=ema_warmup_steps)
    optimizer = make_fused_adamw(
        raw_model, lr=lr, weight_decay=weight_decay, betas=betas, device_type=device.type
    )
    scaler = make_grad_scaler(enabled=use_scaler, device_type=device.type)

    step = 0
    best_val_loss = float("inf")
    patience_counter = 0
    elapsed_train_sec = 0.0

    # Optional --resume restoring full trainer state (including ema_state["num_updates"]!)
    if args.resume:
        r_path = Path(args.resume)
        if not r_path.is_file():
            raise FileNotFoundError(f"Missing --resume trainer_state checkpoint: {r_path}")
        try:
            r_state = torch.load(r_path, map_location="cpu", weights_only=True)
        except Exception:
            r_state = torch.load(r_path, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(_strip_orig_mod_prefix(r_state["model_state"]), strict=True)
        if "ema_state" in r_state and r_state["ema_state"] is not None:
            ema.load_state_dict(r_state["ema_state"], device=device)
        if "optimizer_state" in r_state and r_state["optimizer_state"] is not None:
            optimizer.load_state_dict(r_state["optimizer_state"])
        if "scaler_state" in r_state and r_state["scaler_state"] is not None:
            try:
                scaler.load_state_dict(r_state["scaler_state"])
            except Exception:
                pass
        step = int(r_state.get("step", 0))
        best_val_loss = float(r_state.get("best_val_loss", float("inf")))
        patience_counter = int(r_state.get("patience_counter", 0))
        elapsed_train_sec = float(r_state.get("elapsed_train_sec", 0.0))

    model: nn.Module = torch.compile(raw_model) if use_compile else raw_model  # type: ignore[assignment]
    amp_ctx: Any = (
        torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
        if (amp_dtype is not None and device.type == "cuda")
        else contextlib.nullcontext()
    )

    def _set_lr(cur_step: int) -> float:
        cur_lr = compute_cosine_lr(
            cur_step, total_steps=total_steps, warmup_steps=warmup_steps, lr=lr, min_lr=min_lr
        )
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr
        return cur_lr

    def _save_state_and_ckpt(cur_step: int, val_metrics: Mapping[str, float]) -> None:
        ab_meta = {
            "variant": f"{model_cfg.trigger_variant}_{model_cfg.demucs_variant}",
            "step": int(cur_step),
            "elapsed_train_sec": float(elapsed_train_sec),
            **{k: float(v) for k, v in val_metrics.items()},
        }
        raw_model.save_checkpoint(
            out_dir / f"ckpt_step_{cur_step:06d}.pt",
            ema_state=ema.state_dict(),
            ablation_meta=ab_meta,
        )
        t_payload = {
            "schema_version": "v4.0",
            "model_config": asdict(model_cfg),
            "model_state": {k: v.detach().cpu() for k, v in _strip_orig_mod_prefix(raw_model.state_dict()).items()},
            "ema_state": ema.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scaler_state": scaler.state_dict(),
            "step": int(cur_step),
            "best_val_loss": float(best_val_loss),
            "patience_counter": int(patience_counter),
            "elapsed_train_sec": float(elapsed_train_sec),
            "config": cfg,
        }
        _save_torch_atomic(t_payload, out_dir / "trainer_state.pt")

    sampler = V4WindowedLengthBucketBatchSampler(
        weights=weights,
        length_costs=length_costs,
        batch_size=bucket_batch_size,
        num_samples=max(len(train_ds), eff_batch_size * 4),
        window_size=bucket_window_size,
        seed=seed + step,
    )
    train_loader: DataLoader[Any] = DataLoader(
        train_ds,
        batch_sampler=sampler,
        num_workers=num_workers,
        collate_fn=list,
        pin_memory=(device.type == "cuda"),
    )

    log_path = out_dir / "train_log.jsonl"
    model.train()
    optimizer.zero_grad(set_to_none=True)
    cur_lr = _set_lr(step)

    acc_charts = 0
    step_loss_sum = 0.0
    step_time_sum = 0.0
    step_note_sum = 0.0
    step_hs_sum = 0.0
    step_mae_sum = 0.0
    early_stopped = False

    def _consume_items(chunk_items: list[dict[str, Any]]) -> None:
        nonlocal acc_charts, step_loss_sum, step_time_sum, step_note_sum, step_hs_sum, step_mae_sum
        sub_batches = split_batch_to_token_budget(
            chunk_items, max_n_budget=max_n_budget, max_l_budget=max_l_budget
        )
        for sub_items in sub_batches:
            b_sz = len(sub_items)
            batch = collate_v4_sft_batch(
                sub_items,
                q_chunk_size=model_cfg.q_chunk_size,
                w_look_ms=model_cfg.w_look_sec * 1000.0,
            )
            batch_dev = _move_batch_to_device(batch, device)
            with amp_ctx:
                outputs = model(batch_dev)
                bd = compute_v4_sft_losses(
                    outputs,
                    batch_dev,
                    w_time=w_time,
                    w_note=w_note,
                    w_hs=w_hs,
                    sustain_pos_weight=model_cfg.sustain_pos_weight,
                )
                scale = float(b_sz) / float(eff_batch_size)
                scaled_loss = bd.total * scale
            scaler.scale(scaled_loss).backward()
            acc_charts += b_sz
            step_loss_sum += float(bd.total.detach().item()) * scale
            step_time_sum += float(bd.l_time.detach().item()) * scale
            step_note_sum += float(bd.l_note.detach().item()) * scale
            step_hs_sum += float(bd.l_hitsound.detach().item()) * scale
            step_mae_sum += float(bd.offset_mae_ms.detach().item()) * scale

    while step < total_steps and not early_stopped:
        for bucket_items in train_loader:
            if step >= total_steps or early_stopped:
                break
            pending = list(bucket_items)
            while pending and step < total_steps and not early_stopped:
                need = eff_batch_size - acc_charts
                take = pending[:need]
                pending = pending[need:]

                t_step_start = time.perf_counter()
                _consume_items(take)
                if acc_charts >= eff_batch_size:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(raw_model.parameters(), grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    ema.update(model)
                    step += 1
                    elapsed_train_sec += time.perf_counter() - t_step_start

                    rec = {
                        "step": step,
                        "lr": cur_lr,
                        "train_loss": step_loss_sum,
                        "train_l_time": step_time_sum,
                        "train_l_note": step_note_sum,
                        "train_l_hitsound": step_hs_sum,
                        "train_offset_mae_ms": step_mae_sum,
                        "ema_num_updates": ema.num_updates,
                        "elapsed_train_sec": elapsed_train_sec,
                    }

                    acc_charts = 0
                    step_loss_sum = 0.0
                    step_time_sum = 0.0
                    step_note_sum = 0.0
                    step_hs_sum = 0.0
                    step_mae_sum = 0.0
                    cur_lr = _set_lr(step)

                    if (step % val_every == 0) or (step == total_steps):
                        # Strictly exclude val_loss & checkpoint saving from elapsed_train_sec!
                        val_m = evaluate_val_teacher_forced(
                            raw_model,
                            ema,
                            val_ds,
                            device=device,
                            amp_dtype=amp_dtype,
                            max_n_budget=max_n_budget,
                            max_l_budget=max_l_budget,
                            bucket_batch_size=bucket_batch_size,
                            max_charts=val_max_charts,
                            w_time=w_time,
                            w_note=w_note,
                            w_hs=w_hs,
                            sustain_pos_weight=model_cfg.sustain_pos_weight,
                        )
                        rec.update(val_m)
                        if val_m["val_loss"] < best_val_loss:
                            best_val_loss = float(val_m["val_loss"])
                            patience_counter = 0
                            raw_model.save_checkpoint(
                                out_dir / "best_val_loss.pt",
                                ema_state=ema.state_dict(),
                                ablation_meta={
                                    "variant": f"{model_cfg.trigger_variant}_{model_cfg.demucs_variant}",
                                    "step": step,
                                    "elapsed_train_sec": elapsed_train_sec,
                                    **val_m,
                                },
                            )
                        else:
                            patience_counter += 1
                            if early_stopping_patience > 0 and patience_counter >= early_stopping_patience:
                                early_stopped = True

                        _save_state_and_ckpt(step, val_m)
                        _append_jsonl(log_path, rec)
                        model.train()
                else:
                    elapsed_train_sec += time.perf_counter() - t_step_start

    # Save final checkpoint
    raw_model.save_checkpoint(
        out_dir / "final.pt",
        ema_state=ema.state_dict(),
        ablation_meta={
            "variant": f"{model_cfg.trigger_variant}_{model_cfg.demucs_variant}",
            "step": step,
            "best_val_loss": best_val_loss,
            "elapsed_train_sec": elapsed_train_sec,
        },
    )

    result: dict[str, Any] = {
        "step": step,
        "best_val_loss": best_val_loss,
        "elapsed_train_sec": elapsed_train_sec,
        "early_stopped": early_stopped,
        "train_charts": len(train_ds),
        "val_charts": len(val_ds),
    }

    if args.eval_val_metrics:
        critic, cal = _load_optional_critic_and_calibration(
            Path(args.critic_ckpt) if args.critic_ckpt else None,
            Path(args.calibration_path) if args.calibration_path else None,
            device,
        )
        with ema.apply_to(raw_model):
            eval_report = evaluate_val_rollouts(
                raw_model,
                val_ds=val_ds,
                eval_val_limit=eval_val_limit,
                seed=seed,
                cfg_scale=float(train_cfg.get("eval_cfg_scale", 1.0)),
                temperature=float(train_cfg.get("eval_temperature", 0.85)),
                top_p=float(train_cfg.get("eval_top_p", 0.92)),
                max_steps=int(train_cfg.get("eval_max_steps", 8000)),
                critic=critic,
                calibration=cal,
                target_zero_lag_ms=float(data_cfg.get("target_zero_lag_ms", TARGET_ZERO_LAG_MS)),
            )
        eval_report["step"] = step
        eval_report["elapsed_train_sec"] = elapsed_train_sec
        atomic_write_text(
            out_dir / "eval_val_metrics.json",
            json.dumps(eval_report, indent=2, sort_keys=True) + "\n",
        )
        result["eval_val_metrics"] = eval_report

    return result


# ---------------------------------------------------------------------------
# Locked CLI Interface (SPEC-liquid-v4-model.md §6)
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Liquid-Mania v4-RC 3-Loss Native SFT Trainer & Unified Bridged Val Evaluator"
    )
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file")
    parser.add_argument(
        "--variant",
        type=str,
        default=None,
        help="Optional frontend/demucs override (e.g. A1_D0, A2_D0, A3_D0, A2_D1)",
    )
    parser.add_argument(
        "--audio-mode",
        type=str,
        choices=("webdataset", "local_ref"),
        default="webdataset",
        help="AudioLoader mode",
    )
    parser.add_argument("--lazer-dir", type=str, default=None, help="osu!lazer files dir (local_ref mode)")
    parser.add_argument("--subset", type=str, default=None, help="Optional train subset parquet (e.g. ablation_subset_2k.parquet)")
    parser.add_argument("--canonical-dir", type=str, required=True, help="Canonical Parquet directory")
    parser.add_argument("--webdataset-dir", type=str, default=None, help="WebDataset mix shards directory")
    parser.add_argument("--demucs-dir", type=str, default=None, help="Optional Demucs 4-stem shards directory (D1)")
    parser.add_argument("--salience-cache-dir", type=str, default=None, help="Wave-2 FeatureCache (salience + ssm) directory")
    parser.add_argument("--cache-dir", type=str, default=None, help="Ephemeral Stage-1 + sync_index_v4 NVMe cache dir")
    parser.add_argument("--cache-max-gb", type=float, default=None, help="Write-once Stage-1 NVMe cache cap in GB")
    parser.add_argument("--critic-ckpt", type=str, default=None, help="Frozen Wave-2 CraftCriticV4 checkpoint path")
    parser.add_argument("--calibration-path", type=str, default=None, help="Wave-2 calibration_v4.json path")
    parser.add_argument("--eval-val-metrics", action="store_true", help="Run deterministic val rollout eval after training")
    parser.add_argument("--eval-val-limit", type=int, default=None, help="Max val songs for rollout eval (default 48)")
    parser.add_argument("--resume", type=str, default=None, help="Resume from atomic trainer_state.pt checkpoint")
    parser.add_argument("--eval-only", action="store_true", help="Skip training and run bridged val rollout eval on --ckpt")
    parser.add_argument("--ckpt", type=str, default=None, help="Checkpoint path for --eval-only")
    parser.add_argument("--out-dir", type=str, required=True, help="Run output directory")
    parser.add_argument("--device", type=str, default="auto", help="Target torch device ('auto', 'cuda', 'cpu')")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    run_sft_trainer(args)
    return 0


__all__ = [
    "ModelEMA",
    "build_arg_parser",
    "compute_advisory_craft_scalars",
    "compute_cosine_lr",
    "compute_layer_a_ablation_scores",
    "evaluate_val_rollouts",
    "evaluate_val_teacher_forced",
    "generated_chart_to_eval_chart",
    "main",
    "make_fused_adamw",
    "make_grad_scaler",
    "parse_variant_override",
    "run_sft_trainer",
    "score_rollout_with_critic_bridge",
    "select_deterministic_val_eval_subset",
]


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
