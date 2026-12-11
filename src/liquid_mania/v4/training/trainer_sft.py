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
import inspect
import json
import math
import os
from pathlib import Path
import random
import sys
import threading
import time
from typing import Any, Literal
import warnings
import weakref

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader
import yaml

from liquid_mania.v4.audio_ssm import AudioSSMResult, compute_audio_ssm, extract_shared_100hz_features
from liquid_mania.v4.dataset.audio_loader import AudioLoader
from liquid_mania.v4.dataset.osu_lossless import LosslessNote, compute_has_nontrivial_hitsounds
from liquid_mania.v4.eval._corpus_io import (
    RC_INVERTED_U_SR_BINS,
    TIER_RANK,
    FeatureCache,
    atomic_write_text,
    configure_off_c_temp,
    load_structure_for_audio,
)
from liquid_mania.v4.eval import diagnostics as _diag_mod
from liquid_mania.v4.eval.audio_salience import attach_stem_envelopes_to_salience, compute_audio_salience
from liquid_mania.v4.eval.critic import CraftCriticV4
from liquid_mania.v4.eval.diagnostics import compute_offline_diagnostics
from liquid_mania.v4.eval.grpo_reward import compute_grpo_reward, resolve_target_sunny_sr
from liquid_mania.v4.eval.schema import AudioSalience, CalibrationConfig, EvalChart
from liquid_mania.v4.model.cochlear_async import extract_cochlear_events, frontend_cfg_hash
from liquid_mania.v4.model.liquid_v4_net import (
    LiquidManiaV4Net,
    V4GeneratedChart,
    V4GenerationRequest,
    V4ModelConfig,
    _compute_mix_rms_10hz_db,
    expand_v40_state_dict_to_v42,
)
from liquid_mania.v4.structure import StructureFeatures, evaluate_structure_at_events
from liquid_mania.v4.timing.interface import BeatGrid
from liquid_mania.v4.training.dataset import (
    TARGET_ZERO_LAG_MS,
    TARGET_ZERO_LAG_MS_V44,
    SyncIndexEntry,
    V4ChartMeta,
    V4MicroBatchCollator,
    V4SFTDataset,
    V4WindowedLengthBucketBatchSampler,
    build_or_load_sync_index,
    collate_v4_sft_batch,
    compute_audio_ssm_v44,
    compute_v4_sampling_weights,
    load_drums_3band_v44_npz,
    load_musicality_scores_map,
    load_v44_ssm_npz,
    load_v4_rc_corpus_metadata,
    save_v44_ssm_npz,
    split_batch_to_token_budget,
)
from liquid_mania.v4.training.losses import (
    DEFAULT_LOOKAHEAD_MAX_DT_MS,
    DEFAULT_TRANSIENT_CHORD_MAX_WEIGHT,
    compute_v4_sft_losses,
)


# ---------------------------------------------------------------------------
# Self-Contained ModelEMA (Persists num_updates, Strips _orig_mod. Prefix)
# ---------------------------------------------------------------------------


def _strip_orig_mod_prefix(state_dict: Mapping[str, Tensor]) -> dict[str, Tensor]:
    return {
        k.replace("._orig_mod.", ".").removeprefix("_orig_mod."): v
        for k, v in state_dict.items()
    }


def _cuda_sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _configure_cuda_throughput(device: torch.device) -> None:
    """Enable Blackwell/Ampere+ TF32 matmul & cuDNN throughput acceleration on CUDA."""
    if device.type != "cuda":
        return
    torch.set_float32_matmul_precision("high")
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = True
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = True


def _sft_dataloader_worker_init(worker_id: int) -> None:
    """Pin intra-op BLAS/OpenMP/PyTorch threads to 1 inside DataLoader workers to avoid CPU thrashing."""
    del worker_id
    for env_key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[env_key] = "1"
    try:
        torch.set_num_threads(1)
    except Exception:
        pass


class SftMetricAccumulator:
    """Zero-sync 0-D GPU tensor accumulator for SFT microbatch & logging-window scalar metrics."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.step_loss = torch.zeros((), dtype=torch.float32, device=device)
        self.step_time = torch.zeros((), dtype=torch.float32, device=device)
        self.step_note = torch.zeros((), dtype=torch.float32, device=device)
        self.step_hs = torch.zeros((), dtype=torch.float32, device=device)
        self.step_la = torch.zeros((), dtype=torch.float32, device=device)
        self.step_cw = torch.zeros((), dtype=torch.float32, device=device)
        self.step_mae = torch.zeros((), dtype=torch.float32, device=device)
        self._step_tensors: list[Tensor] = [
            self.step_loss,
            self.step_time,
            self.step_note,
            self.step_hs,
            self.step_la,
            self.step_cw,
            self.step_mae,
        ]
        self._win_tensors: list[Tensor] = [
            torch.zeros((), dtype=torch.float32, device=device) for _ in self._step_tensors
        ]
        self.win_steps: int = 0
        self.win_gnorm: float = 0.0

    @torch.no_grad()
    def add_microbatch(self, bd: Any, scale: float) -> None:
        """Accumulate 7 loss breakdown scalars directly on GPU with zero host synchronization."""
        s = float(scale)
        vals = [
            bd.total.detach().to(device=self.device, dtype=torch.float32),
            bd.l_time.detach().to(device=self.device, dtype=torch.float32),
            bd.l_note.detach().to(device=self.device, dtype=torch.float32),
            bd.l_hitsound.detach().to(device=self.device, dtype=torch.float32),
            bd.l_lookahead.detach().to(device=self.device, dtype=torch.float32),
            bd.chord_weight_mean.detach().to(device=self.device, dtype=torch.float32),
            bd.offset_mae_ms.detach().to(device=self.device, dtype=torch.float32),
        ]
        torch._foreach_add_(self._step_tensors, vals, alpha=s)

    @torch.no_grad()
    def scale_microbatch(self, corr: float) -> None:
        """Rescale current step microbatch accumulators on GPU when ``acc_charts != eff_batch_size``."""
        torch._foreach_mul_(self._step_tensors, float(corr))

    @torch.no_grad()
    def reset_microbatch(self) -> None:
        """Zero microbatch accumulators in place on GPU with zero host synchronization."""
        torch._foreach_zero_(self._step_tensors)

    @torch.no_grad()
    def commit_step(self, grad_norm: float) -> None:
        """Fold finished step accumulators into the logging window on GPU and reset step sums."""
        torch._foreach_add_(self._win_tensors, self._step_tensors)
        torch._foreach_zero_(self._step_tensors)
        self.win_steps += 1
        self.win_gnorm += float(grad_norm)

    @torch.no_grad()
    def read_step_sums(self) -> list[float]:
        """Single GPU->CPU sync returning the 7 accumulated step scalars without mutating state."""
        return [float(x) for x in torch.stack(self._step_tensors).detach().cpu().tolist()]

    @torch.no_grad()
    def flush_window(self) -> dict[str, float | int]:
        """Single GPU->CPU sync returning mean window scalars and resetting window accumulators."""
        n_steps = int(self.win_steps)
        inv_w = 1.0 / float(max(1, n_steps))
        sums = torch.stack(self._win_tensors).detach().cpu().tolist()
        torch._foreach_zero_(self._win_tensors)
        gnorm_sum = self.win_gnorm
        self.win_steps = 0
        self.win_gnorm = 0.0
        return {
            "window_steps": n_steps,
            "mean_loss": float(sums[0]) * inv_w,
            "mean_time": float(sums[1]) * inv_w,
            "mean_note": float(sums[2]) * inv_w,
            "mean_hs": float(sums[3]) * inv_w,
            "mean_la": float(sums[4]) * inv_w,
            "mean_cw": float(sums[5]) * inv_w,
            "mean_mae": float(sums[6]) * inv_w,
            "mean_gnorm": float(gnorm_sum) * inv_w,
        }


def step_optimizer_and_ema(
    *,
    raw_model: nn.Module,
    optimizer: torch.optim.Optimizer,
    ema: ModelEMA,
    scaler: Any,
    use_scaler: bool,
    grad_clip: float,
    step: int,
) -> tuple[bool, float]:
    """Unscale, clip gradients with non-finite guard, step optimizer, and safely update EMA.

    Returns ``(step_applied, grad_norm)``. On non-finite gradients or ``fp16`` ``GradScaler``
    step skips (detected via ``scaler.get_scale() < scale_before``), clears gradients and skips
    ``optimizer.step()`` / ``ema.update()`` so weights and EMA shadow remain strictly finite.
    """
    if use_scaler:
        scaler.unscale_(optimizer)
    grad_norm_t = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), float(grad_clip))
    grad_norm = float(grad_norm_t.item()) if isinstance(grad_norm_t, Tensor) else float(grad_norm_t)

    if not math.isfinite(grad_norm):
        optimizer.zero_grad(set_to_none=True)
        if use_scaler:
            scaler.update()
        print(
            f"[warn] step={step} non-finite grad_norm={grad_norm} — skipping step & EMA update",
            flush=True,
        )
        return False, grad_norm

    if use_scaler:
        scale_before = float(scaler.get_scale())
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        scale_after = float(scaler.get_scale())
        if scale_after < scale_before:
            print(
                f"[warn] step={step} fp16 GradScaler overflow "
                f"(scale {scale_before:.1f} -> {scale_after:.1f}) — skipping EMA update",
                flush=True,
            )
            return False, grad_norm
    else:
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    ema.update(raw_model)
    return True, grad_norm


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
        self._cache_finalizer: Any = None
        self._invalidate_cache()

    @staticmethod
    def _finalize_ema_cache(ema_ref: Any) -> None:
        ema_obj = ema_ref()
        if ema_obj is not None:
            ema_obj._invalidate_cache()

    def _invalidate_cache(self) -> None:
        prev_fin = getattr(self, "_cache_finalizer", None)
        if prev_fin is not None:
            prev_fin.detach()
        self._cache_finalizer = None
        self._cache_raw_ref: Any = None
        self._cache_params: tuple[nn.Parameter, ...] = ()
        self._cache_buffers: tuple[Tensor, ...] = ()
        self._cache_param_req_grad: tuple[bool, ...] = ()
        self._cache_shadow_len: int = -1
        self._cache_shadow_keys: tuple[str, ...] = ()
        self._cache_shadow_tensors: tuple[Tensor, ...] = ()
        self._cache_fp_groups: list[tuple[list[Tensor], list[Tensor], torch.device, torch.dtype]] = []
        self._cache_fp_cast: list[tuple[Tensor, Tensor]] = []
        self._cache_non_fp: list[tuple[Tensor, Tensor]] = []

    def _is_cache_valid(self, raw_model: nn.Module) -> bool:
        if self._cache_raw_ref is None or self._cache_raw_ref() is not raw_model:
            return False
        if len(self.shadow) != self._cache_shadow_len:
            return False
        cur_params = tuple(raw_model.parameters())
        if len(cur_params) != len(self._cache_params):
            return False
        for p, cp, rg in zip(cur_params, self._cache_params, self._cache_param_req_grad):
            if (p is not cp) or (p.requires_grad != rg):
                return False
        cur_buffers = tuple(raw_model.buffers())
        if len(cur_buffers) != len(self._cache_buffers):
            return False
        for b, cb in zip(cur_buffers, self._cache_buffers):
            if b is not cb:
                return False
        for k, sh in zip(self._cache_shadow_keys, self._cache_shadow_tensors):
            if self.shadow.get(k) is not sh:
                return False
        for sh_list, src_list, dev, dt in self._cache_fp_groups:
            for sh, src in zip(sh_list, src_list):
                if sh.device != dev or sh.dtype != dt or src.device != dev or src.dtype != dt:
                    return False
        return True

    def _rebuild_cache(
        self,
        model: nn.Module,
        raw_model: nn.Module,
    ) -> tuple[
        list[tuple[list[Tensor], list[Tensor], torch.device, torch.dtype]],
        list[tuple[Tensor, Tensor]],
        list[tuple[Tensor, Tensor]],
    ]:
        src_map = _strip_orig_mod_prefix(model.state_dict(keep_vars=True))
        frozen_names = {
            k.replace("._orig_mod.", ".").removeprefix("_orig_mod.")
            for k, p in raw_model.named_parameters()
            if not p.requires_grad
        }
        fp_buckets: dict[tuple[torch.device, torch.dtype], tuple[list[Tensor], list[Tensor]]] = {}
        fp_cast: list[tuple[Tensor, Tensor]] = []
        non_fp: list[tuple[Tensor, Tensor]] = []
        had_new_keys = False

        for k, v in src_map.items():
            if k in frozen_names and k in self.shadow:
                continue
            if k not in self.shadow:
                self.shadow[k] = (
                    v.detach().clone().to(dtype=torch.float32)
                    if v.is_floating_point()
                    else v.detach().clone()
                )
                had_new_keys = True
                continue
            sh = self.shadow[k]
            if sh.is_floating_point():
                if v.is_floating_point() and sh.device == v.device and sh.dtype == v.dtype:
                    key_dd = (sh.device, sh.dtype)
                    bucket = fp_buckets.get(key_dd)
                    if bucket is None:
                        bucket = ([], [])
                        fp_buckets[key_dd] = bucket
                    bucket[0].append(sh)
                    bucket[1].append(v)
                else:
                    fp_cast.append((sh, v))
            else:
                non_fp.append((sh, v))

        fp_groups = [
            (sh_l, src_l, dev, dt) for (dev, dt), (sh_l, src_l) in fp_buckets.items() if sh_l
        ]
        if had_new_keys:
            # Leave cache invalidated so next step caches newly inserted keys too
            self._invalidate_cache()
        else:
            prev_fin = getattr(self, "_cache_finalizer", None)
            if prev_fin is not None:
                prev_fin.detach()
            cur_params = tuple(raw_model.parameters())
            cur_buffers = tuple(raw_model.buffers())
            self._cache_raw_ref = weakref.ref(raw_model)
            self._cache_finalizer = weakref.finalize(
                raw_model, ModelEMA._finalize_ema_cache, weakref.ref(self)
            )
            self._cache_params = cur_params
            self._cache_buffers = cur_buffers
            self._cache_param_req_grad = tuple(bool(p.requires_grad) for p in cur_params)
            self._cache_shadow_len = len(self.shadow)
            self._cache_shadow_keys = tuple(self.shadow.keys())
            self._cache_shadow_tensors = tuple(self.shadow.values())
            self._cache_fp_groups = fp_groups
            self._cache_fp_cast = fp_cast
            self._cache_non_fp = non_fp
        return fp_groups, fp_cast, non_fp

    def effective_decay(self, num_updates: int | None = None) -> float:
        """Compute warmup-adjusted EMA decay for ``num_updates``."""
        n_upd = self.num_updates if num_updates is None else int(num_updates)
        if self.warmup_steps <= 0:
            return self.decay
        frac = min(1.0, float(max(0, n_upd)) / float(self.warmup_steps))
        return self.decay * frac

    @torch.no_grad()
    def update(self, model: nn.Module) -> float:
        """Update shadow weights from ``model`` via fused ``torch._foreach_lerp_`` and return decay."""
        self.num_updates += 1
        d = self.effective_decay(self.num_updates)
        raw_model = getattr(model, "_orig_mod", model)
        if not self._is_cache_valid(raw_model):
            fp_groups, fp_cast, non_fp = self._rebuild_cache(model, raw_model)
        else:
            fp_groups = self._cache_fp_groups
            fp_cast = self._cache_fp_cast
            non_fp = self._cache_non_fp

        w = 1.0 - d
        for sh_list, src_list, _, _ in fp_groups:
            if sh_list:
                torch._foreach_lerp_(sh_list, src_list, w)
        for sh, src in fp_cast:
            sh.mul_(d).add_(src.detach().to(device=sh.device, dtype=sh.dtype), alpha=w)
        for sh, src in non_fp:
            sh.copy_(src.detach().to(device=sh.device))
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
        self._invalidate_cache()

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
    encoder_lr: float | None = None,
    weight_decay: float = 0.02,
    betas: tuple[float, float] = (0.9, 0.95),
    device_type: str = "cuda",
) -> torch.optim.AdamW:
    """Create Fused AdamW on CUDA (standard fallback on CPU), excluding 1D/bias/tau params from decay.

    When ``encoder_lr`` is set (v4.2 warm-start), ``encoder.*`` backbone layers (excluding
    ``encoder.in_proj.*`` which adapts the new macro/stem channels at full ``lr``) receive a
    separate differential LR group scaled by ``encoder_lr / lr``.
    """
    if encoder_lr is None:
        decay_params: list[nn.Parameter] = []
        no_decay_params: list[nn.Parameter] = []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim < 2 or name.endswith(".bias") or "norm" in name or "log_tau0" in name or "table" in name:
                no_decay_params.append(p)
            else:
                decay_params.append(p)
        groups: list[dict[str, Any]] = [
            {"params": decay_params, "weight_decay": float(weight_decay), "lr_scale": 1.0},
            {"params": no_decay_params, "weight_decay": 0.0, "lr_scale": 1.0},
        ]
    else:
        enc_scale = float(encoder_lr) / max(float(lr), 1e-12)
        main_decay: list[nn.Parameter] = []
        main_no_decay: list[nn.Parameter] = []
        enc_decay: list[nn.Parameter] = []
        enc_no_decay: list[nn.Parameter] = []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            is_no_decay = (
                p.ndim < 2 or name.endswith(".bias") or "norm" in name or "log_tau0" in name or "table" in name
            )
            is_enc_backbone = name.startswith("encoder.") and not name.startswith("encoder.in_proj.")
            if is_enc_backbone:
                (enc_no_decay if is_no_decay else enc_decay).append(p)
            else:
                (main_no_decay if is_no_decay else main_decay).append(p)
        groups = []
        for params, wd, lrs, g_lr in (
            (main_decay, float(weight_decay), 1.0, float(lr)),
            (main_no_decay, 0.0, 1.0, float(lr)),
            (enc_decay, float(weight_decay), enc_scale, float(encoder_lr)),
            (enc_no_decay, 0.0, enc_scale, float(encoder_lr)),
        ):
            if params:
                groups.append({"params": params, "weight_decay": wd, "lr": g_lr, "lr_scale": lrs})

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


def _attach_drums_3band_compat(
    sal: AudioSalience,
    *,
    drums_3band_100hz: np.ndarray | None = None,
    drums_waveform: np.ndarray | None = None,
    sample_rate: int = 48000,
) -> AudioSalience:
    """Attach v4.4 3-band drum impulse curves to ``AudioSalience`` when Pillar D-Eval helper is available."""
    fn = getattr(_diag_mod, "attach_drums_3band_to_salience", None)
    if fn is None:
        return sal
    if getattr(sal, "drums_3band_100hz", None) is not None and drums_3band_100hz is None:
        return sal
    if drums_3band_100hz is None and drums_waveform is None:
        return sal
    return fn(
        sal,
        drums_3band_100hz=drums_3band_100hz,
        drums_waveform=drums_waveform,
        sample_rate=sample_rate,
    )


def _compute_note_attack_lag_compat(
    eval_chart: EvalChart,
    sal: AudioSalience,
    *,
    drums_3band_100hz: np.ndarray | None = None,
) -> dict[str, float | int]:
    """Call Pillar D-Eval ``compute_note_attack_lag_ms`` cleanly (with safe fallback if unavailable)."""
    fn = getattr(_diag_mod, "compute_note_attack_lag_ms", None)
    if fn is None:
        return {
            "note_vs_grid_median_ms": float("nan"),
            "note_vs_grid_abs_median_ms": float("nan"),
            "note_vs_drum_attack_median_ms": float("nan"),
            "note_vs_drum_attack_abs_median_ms": float("nan"),
            "n_matched_drum_rows": 0,
        }
    return dict(fn(eval_chart, sal, drums_3band_100hz=drums_3band_100hz))


def _compute_offline_diagnostics_compat(
    eval_chart: EvalChart,
    *,
    sample_rate: int,
    audio_ssm: AudioSSMResult,
    salience: AudioSalience,
    structure: StructureFeatures | None = None,
    drums_3band_100hz: np.ndarray | None = None,
    matched_prior_beat_sim: np.ndarray | None = None,
) -> Any:
    """Call ``compute_offline_diagnostics`` forwarding v4.4 kwargs when supported."""
    kwargs: dict[str, Any] = {
        "waveform": None,
        "sample_rate": sample_rate,
        "audio_ssm": audio_ssm,
        "salience": salience,
        "structure": structure,
        "osu_text": None,
    }
    sig = inspect.signature(compute_offline_diagnostics)
    if drums_3band_100hz is not None and "drums_3band_100hz" in sig.parameters:
        kwargs["drums_3band_100hz"] = drums_3band_100hz
    if matched_prior_beat_sim is not None and "matched_prior_beat_sim" in sig.parameters:
        kwargs["matched_prior_beat_sim"] = matched_prior_beat_sim
    return compute_offline_diagnostics(eval_chart, **kwargs)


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
    style_major: str | None = None,
    style_subtype: str | None = None,
    style_tech: bool = False,
    section_overrides: Sequence[dict[str, Any]] = (),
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
        style_major=style_major,
        style_subtype=style_subtype,
        style_tech=bool(style_tech),
        section_overrides=tuple(dict(s) for s in section_overrides),
    )


def score_rollout_with_critic_bridge(
    critic: CraftCriticV4,
    eval_chart: EvalChart,
    salience: AudioSalience,
    audio_ssm: AudioSSMResult,
    calibration: CalibrationConfig,
    *,
    target_zero_lag_ms: float = TARGET_ZERO_LAG_MS,
    structure: StructureFeatures | None = None,
    drums_3band_100hz: np.ndarray | None = None,
    matched_prior_beat_sim: np.ndarray | None = None,
) -> float:
    """Thin Phase-4 Critic Zero-Point Offset Bridge aligning 0 ms rollouts to frozen Wave-2 Critic."""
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
        style_major=eval_chart.style_major,
        style_subtype=eval_chart.style_subtype,
        style_tech=eval_chart.style_tech,
        section_overrides=eval_chart.section_overrides,
    )
    score_kwargs: dict[str, Any] = {
        "ssm_beat_grid": eval_chart.beat_grid,
        "ssm_crop_offset_ms": -delta,
    }
    if structure is not None:
        score_kwargs["structure"] = structure
    eff_d3 = drums_3band_100hz if drums_3band_100hz is not None else getattr(salience, "drums_3band_100hz", None)
    eff_bsim = (
        matched_prior_beat_sim
        if matched_prior_beat_sim is not None
        else getattr(audio_ssm, "matched_prior_beat_sim", None)
    )
    score_sig = inspect.signature(critic.score)
    if eff_d3 is not None and "drums_3band_100hz" in score_sig.parameters:
        score_kwargs["drums_3band_100hz"] = eff_d3
    if eff_bsim is not None and "matched_prior_beat_sim" in score_sig.parameters:
        score_kwargs["matched_prior_beat_sim"] = eff_bsim
    return float(
        critic.score(
            shifted_chart,
            salience,
            audio_ssm,
            **score_kwargs,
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


def _primary_style_label(
    tags: Sequence[str],
    *,
    style_major: str | None = None,
    style_tech: bool = False,
) -> str:
    if style_major is not None and str(style_major).strip():
        return str(style_major).strip().lower()
    if style_tech:
        return "tech"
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
        sk = (
            f"{_sr_bin_label(rep.sunny_sr)}:"
            f"{_primary_style_label(rep.merged_style_tags, style_major=rep.style_major, style_tech=rep.style_tech)}"
        )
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
    w_lookahead: float = 0.0,
    lookahead_max_dt_ms: float = DEFAULT_LOOKAHEAD_MAX_DT_MS,
    use_transient_chord_weighting: bool = False,
    transient_chord_max_weight: float = DEFAULT_TRANSIENT_CHORD_MAX_WEIGHT,
) -> dict[str, float]:
    """Run teacher-forced validation loss & offset MAE under EMA weights."""
    n_total = len(val_ds)
    if n_total == 0:
        return {
            "val_loss": float("inf"),
            "val_l_time": 0.0,
            "val_l_note": 0.0,
            "val_l_hitsound": 0.0,
            "val_l_lookahead": 0.0,
            "val_chord_weight_mean": 1.0,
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

    val_accum = SftMetricAccumulator(device)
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
                            w_lookahead=w_lookahead,
                            lookahead_max_dt_ms=lookahead_max_dt_ms,
                            use_transient_chord_weighting=use_transient_chord_weighting,
                            transient_chord_max_weight=transient_chord_max_weight,
                        )
                    b_sz = len(sub_items)
                    val_accum.add_microbatch(bd, float(b_sz))
                    acc_count += b_sz
    finally:
        if was_training:
            raw_model.train()

    denom = float(max(1, acc_count))
    sums = val_accum.read_step_sums()
    return {
        "val_loss": float(sums[0]) / denom,
        "val_l_time": float(sums[1]) / denom,
        "val_l_note": float(sums[2]) / denom,
        "val_l_hitsound": float(sums[3]) / denom,
        "val_l_lookahead": float(sums[4]) / denom,
        "val_chord_weight_mean": float(sums[5]) / denom,
        "val_offset_mae_ms": float(sums[6]) / denom,
        "val_charts": float(acc_count),
    }


def load_val_eval_chart_ids(path: Path | str) -> list[str]:
    """Load ordered unique validation ``chart_id``s from YAML or JSON.

    Accepts ``configs/v4/val_eval_48.yaml`` format (``{"charts": [{"chart_id": ...}, ...]}``),
    ``{"chart_ids": [...]}``, or a top-level list of strings / ``{"chart_id": ...}`` dicts.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Missing val_eval_ids file: {p}")
    text = p.read_text(encoding="utf-8")
    raw: Any = json.loads(text) if p.suffix.lower() == ".json" else yaml.safe_load(text)
    if isinstance(raw, Mapping):
        if "charts" in raw:
            items = raw["charts"]
        elif "chart_ids" in raw:
            items = raw["chart_ids"]
        else:
            raise ValueError(f"Expected 'charts' or 'chart_ids' key in val_eval_ids mapping: {p}")
    elif isinstance(raw, list):
        items = raw
    else:
        raise ValueError(f"Expected list or mapping in val_eval_ids file {p}, got {type(raw).__name__}")
    if not isinstance(items, list):
        raise ValueError(f"Expected list of chart entries in val_eval_ids file {p}, got {type(items).__name__}")

    out: list[str] = []
    seen: set[str] = set()
    for entry in items:
        if isinstance(entry, str):
            cid = entry.strip()
        elif isinstance(entry, Mapping) and "chart_id" in entry:
            cid = str(entry["chart_id"]).strip()
        else:
            raise ValueError(
                f"Invalid entry in val_eval_ids file {p}: expected str or mapping with 'chart_id'"
            )
        if not cid:
            continue
        if cid not in seen:
            seen.add(cid)
            out.append(cid)
    if not out:
        raise ValueError(f"No valid chart_id entries found in val_eval_ids file: {p}")
    return out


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
    amp_dtype: torch.dtype | None = None,
    aligned_ssm_cache_dir: Path | None = None,
    val_eval_chart_ids: Sequence[str] | None = None,
    reward_profile: Literal["v4.3", "v4.3.1", "v4.4"] = "v4.3",
    val_precomputed_cache: dict[Any, Any] | None = None,
) -> dict[str, Any]:
    """Run unified autoregressive ``--eval-val-metrics`` on explicit or deterministic ``val`` subset."""
    if val_eval_chart_ids is not None:
        by_id = {m.chart_id: m for m in val_ds.meta_rows}
        selected: list[V4ChartMeta] = []
        missing: list[str] = []
        seen_req: set[str] = set()
        for raw_cid in val_eval_chart_ids:
            cid = str(raw_cid).strip()
            if not cid or cid in seen_req:
                continue
            seen_req.add(cid)
            row = by_id.get(cid)
            if row is not None:
                selected.append(row)
            else:
                missing.append(cid)
        if not selected:
            raise ValueError(
                f"None of the {len(seen_req)} requested val_eval_chart_ids matched synced val_ds "
                f"(val_ds has {len(val_ds.meta_rows)} charts)"
            )
        if missing:
            msg = (
                f"{len(missing)} requested val_eval_chart_ids missing from synced val_ds "
                f"(evaluating {len(selected)} matched): {missing[:5]}"
            )
            warnings.warn(msg, UserWarning, stacklevel=2)
            print(f"[warn] {msg}", flush=True)
    else:
        selected = select_deterministic_val_eval_subset(val_ds.meta_rows, limit=eval_val_limit, seed=seed)
    was_training = model.training
    model.eval()

    dev = next(model.parameters()).device
    amp_ctx: Any = (
        torch.amp.autocast(device_type=dev.type, dtype=amp_dtype)
        if (amp_dtype is not None and dev.type == "cuda")
        else contextlib.nullcontext()
    )
    eff_aligned_dir = (
        Path(aligned_ssm_cache_dir)
        if aligned_ssm_cache_dir is not None
        else ((val_ds.stage1_cache.cache_dir / "aligned_ssm") if val_ds.stage1_cache.cache_dir is not None else None)
    )
    aligned_ssm_cache = FeatureCache(eff_aligned_dir) if eff_aligned_dir is not None else None
    frontend_cfg = model.config.to_frontend_config()
    model_cfg_hash = frontend_cfg_hash(frontend_cfg)
    drums_3band_dir = (eff_aligned_dir / "drums_3band_v44") if eff_aligned_dir is not None else None

    per_chart: list[dict[str, Any]] = []
    try:
        for idx, meta in enumerate(selected):
            sync_entry = val_ds.sync_index[meta.chart_id]
            raw_grid = val_ds.get_raw_grid(meta.chart_id)
            sha = meta.audio_sha256.lower()
            is_v44_mod = str(model.config.frontend_version) == "v4.4"
            uses_struct = str(model.config.frontend_version) in ("v4.3", "v4.4")

            cache_key = (
                meta.chart_id,
                sha,
                raw_grid.base_beat_grid_hash(),
                float(sync_entry.shift_ms),
                model_cfg_hash,
                str(model.config.frontend_version),
                str(model.config.demucs_variant),
                str(model.config.resolved_ssm_version),
                str(reward_profile),
                str(val_ds.structure_dir) if val_ds.structure_dir is not None else None,
                str(val_ds.feature_cache.cache_dir) if val_ds.feature_cache.cache_dir is not None else None,
            )
            cached_entry = val_precomputed_cache.get(cache_key) if val_precomputed_cache is not None else None

            if cached_entry is not None:
                aligned_grid = cached_entry["aligned_grid"]
                sf_v = cached_entry["structure"]
                sal = cached_entry["salience"]
                eval_ssm = cached_entry["eval_ssm"]
                precomputed_stage1: dict[str, Any] | None = cached_entry["precomputed_stage1"]
                wav_for_req = np.empty((0,), dtype=np.float32)
            else:
                aligned_grid = raw_grid.shift_offset(sync_entry.shift_ms)

                if model.config.demucs_variant == "D1":
                    wav = val_ds.audio_loader.load_5ch_48k(sha)
                    mix = np.ascontiguousarray(wav[0], dtype=np.float32)
                else:
                    wav = val_ds.audio_loader.load_mono_48k(sha)
                    mix = wav

                # Strictly read-only on Wave-2 --salience-cache-dir! Never write shifted aligned_grid .npz into it.
                sf_v = (
                    load_structure_for_audio(val_ds.structure_dir, sha)
                    if uses_struct
                    else None
                )
                aligned_hash = aligned_grid.base_beat_grid_hash()
                aligned_ssm_key = f"{aligned_hash}_sf" if sf_v is not None else aligned_hash
                sal = val_ds.feature_cache.load_salience(sha)
                need_v44_ssm = is_v44_mod or (str(reward_profile) == "v4.4")
                v44_ssm_path = (
                    (eff_aligned_dir / "ssm_v4_4" / f"{sha}_{aligned_ssm_key}_v44.npz")
                    if (eff_aligned_dir is not None and need_v44_ssm)
                    else None
                )
                eval_ssm: AudioSSMResult | None = None
                if v44_ssm_path is not None:
                    eval_ssm = load_v44_ssm_npz(v44_ssm_path)
                if eval_ssm is None and not need_v44_ssm:
                    eval_ssm = val_ds.feature_cache.load_ssm(sha, aligned_ssm_key)
                    if eval_ssm is None and aligned_ssm_cache is not None:
                        eval_ssm = aligned_ssm_cache.load_ssm(sha, aligned_ssm_key)
                if sal is None or eval_ssm is None:
                    spec = extract_shared_100hz_features(mix, sample_rate=model.config.sample_rate)
                    if sal is None:
                        sal = compute_audio_salience(None, sample_rate=model.config.sample_rate, spectral=spec)
                    if eval_ssm is None:
                        drums_wav = np.ascontiguousarray(wav[1], dtype=np.float32) if (wav.ndim == 2 and wav.shape[0] >= 5) else None
                        if need_v44_ssm:
                            eval_ssm = compute_audio_ssm_v44(
                                mix,
                                aligned_grid,
                                sample_rate=model.config.sample_rate,
                                spectral=spec,
                                structure=sf_v,
                                drums_waveform=drums_wav,
                            )
                            if v44_ssm_path is not None:
                                save_v44_ssm_npz(v44_ssm_path, eval_ssm)
                        else:
                            eval_ssm = compute_audio_ssm(
                                mix, aligned_grid, sample_rate=model.config.sample_rate, spectral=spec, structure=sf_v
                            )
                            if aligned_ssm_cache is not None:
                                aligned_ssm_cache.save_ssm(sha, aligned_ssm_key, eval_ssm)
                if wav.ndim == 2 and wav.shape[0] >= 5:
                    if sal.drums_rms_db_10hz is None:
                        sal = attach_stem_envelopes_to_salience(sal, wav[1], wav[2], sample_rate=model.config.sample_rate)
                    cached_d3: np.ndarray | None = None
                    if drums_3band_dir is not None:
                        d3_cand = load_drums_3band_v44_npz(drums_3band_dir / f"{sha}.npz")
                        if d3_cand is not None and d3_cand.shape[0] == int(sal.times_ms.size):
                            cached_d3 = d3_cand
                    if cached_d3 is not None:
                        sal = _attach_drums_3band_compat(sal, drums_3band_100hz=cached_d3)
                    else:
                        sal = _attach_drums_3band_compat(sal, drums_waveform=wav[1], sample_rate=model.config.sample_rate)

                if val_precomputed_cache is not None:
                    rms_10hz_db, active_skip_thresh_db = _compute_mix_rms_10hz_db(
                        mix, model.config.sample_rate
                    )
                    cochlear = extract_cochlear_events(wav, frontend_cfg)
                    if uses_struct:
                        struct_12 = evaluate_structure_at_events(
                            sf_v, cochlear.times_ms, beat_grid=aligned_grid
                        )
                        acoustic_u_np = np.concatenate([cochlear.acoustic_u, struct_12], axis=1)
                    else:
                        acoustic_u_np = cochlear.acoustic_u
                    precomputed_stage1 = {
                        "times_ms_np": cochlear.times_ms,
                        "acoustic_u_np": acoustic_u_np,
                        "duration_ms": float(cochlear.duration_ms),
                        "rms_10hz_db": rms_10hz_db,
                        "active_skip_thresh_db": float(active_skip_thresh_db),
                    }
                    val_precomputed_cache[cache_key] = {
                        "aligned_grid": aligned_grid,
                        "structure": sf_v,
                        "salience": sal,
                        "eval_ssm": eval_ssm,
                        "precomputed_stage1": precomputed_stage1,
                    }
                    wav_for_req = np.empty((0,), dtype=np.float32)
                    del wav, mix
                else:
                    precomputed_stage1 = None
                    wav_for_req = wav

            diff_tok = (
                model.prefix_vocab.format_dan_token(meta.dan_tier)
                if meta.dan_tier is not None
                else model.prefix_vocab.format_sunny_token(meta.sunny_sr)
            )
            is_v43_mod = model.prefix_vocab.is_hierarchical
            req = V4GenerationRequest(
                waveform=wav_for_req,
                beat_grid=aligned_grid,
                diff_token=diff_tok,
                rc_ln_mode=meta.rc_ln_mode,
                style_tags=() if is_v43_mod else meta.merged_style_tags,
                negative_style_tags=(),
                style_major=meta.style_major if is_v43_mod else None,
                style_subtype=meta.style_subtype if is_v43_mod else None,
                style_tech=bool(meta.style_tech) if is_v43_mod else False,
                structure=sf_v,
                cfg_scale=float(cfg_scale),
                temperature=float(temperature),
                top_p=float(top_p),
                seed=int(seed) + idx,
                audio_ssm=eval_ssm,
                precomputed_stage1=precomputed_stage1,
            )

            _cuda_sync(dev)
            t0 = time.perf_counter()
            with amp_ctx:
                gen = model.generate(req, max_steps=int(max_steps))
            _cuda_sync(dev)
            gen_sec = time.perf_counter() - t0

            eval_chart = generated_chart_to_eval_chart(
                gen,
                aligned_grid,
                rc_ln_mode=meta.rc_ln_mode,
                dan_tier=meta.dan_tier,
                target_sunny_sr=meta.sunny_sr if meta.dan_tier is None else None,
                style_tags=() if is_v43_mod else meta.merged_style_tags,
                style_major=meta.style_major if is_v43_mod else None,
                style_subtype=meta.style_subtype if is_v43_mod else None,
                style_tech=bool(meta.style_tech) if is_v43_mod else False,
            )
            eff_d3 = getattr(sal, "drums_3band_100hz", None)
            eff_beat_sim = getattr(eval_ssm, "matched_prior_beat_sim", None)
            diag = _compute_offline_diagnostics_compat(
                eval_chart,
                sample_rate=model.config.sample_rate,
                audio_ssm=eval_ssm,
                salience=sal,
                structure=sf_v,
                drums_3band_100hz=eff_d3,
                matched_prior_beat_sim=eff_beat_sim,
            )
            lag_audit = _compute_note_attack_lag_compat(eval_chart, sal, drums_3band_100hz=eff_d3)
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
                "subbeat_accent_fidelity": float(getattr(diag, "subbeat_accent_fidelity", 0.5)),
                "beat_gated_motif_consistency": float(getattr(diag, "beat_gated_motif_consistency", 0.5)),
                "note_vs_drum_attack_median_ms": float(lag_audit.get("note_vs_drum_attack_median_ms", float("nan"))),
                "note_vs_drum_attack_abs_median_ms": float(lag_audit.get("note_vs_drum_attack_abs_median_ms", float("nan"))),
                "note_vs_grid_median_ms": float(lag_audit.get("note_vs_grid_median_ms", float("nan"))),
                "n_matched_drum_rows": int(lag_audit.get("n_matched_drum_rows", 0)),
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
                "fast_minijack_ratio": float(diag.fast_minijack_ratio),
                "structure_boundary_alignment": float(diag.structure_boundary_alignment),
                "oht_excess_ratio": float(diag.oht_excess_ratio),
                "ohjump_ratio": float(diag.ohjump_ratio),
                "fast_gap1_anchor_max_run": int(diag.fast_gap1_anchor_max_run),
            }

            if critic is not None and calibration is not None:
                r_craft = score_rollout_with_critic_bridge(
                    critic,
                    eval_chart,
                    sal,
                    eval_ssm,
                    calibration,
                    target_zero_lag_ms=target_zero_lag_ms,
                    structure=sf_v,
                    drums_3band_100hz=eff_d3,
                    matched_prior_beat_sim=eff_beat_sim,
                )
                s_val = 0.5 * layer_a_comp + 0.5 * r_craft
                grpo_out = compute_grpo_reward(
                    eval_chart,
                    diag,
                    r_craft,
                    calibration,
                    has_active_audio=bool(np.any(sal.active_mask)),
                    reward_profile=reward_profile,
                )
                rec["r_craft"] = float(r_craft)
                rec["S_val"] = float(s_val)
                rec["r_diff"] = float(grpo_out.r_diff)
                rec["r_energy"] = float(grpo_out.r_energy)
                rec["r_style"] = float(grpo_out.r_style)
                rec["r_struct"] = float(grpo_out.r_struct)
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
        vals = [float(r[key]) for r in per_chart if key in r and math.isfinite(float(r[key]))]
        return float(np.mean(vals)) if vals else 0.0

    def _finite_median(key: str) -> float:
        vals = [float(r[key]) for r in per_chart if key in r and math.isfinite(float(r[key]))]
        return float(np.median(vals)) if vals else 0.0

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
        "subbeat_accent_fidelity": _mean("subbeat_accent_fidelity"),
        "beat_gated_motif_consistency": _mean("beat_gated_motif_consistency"),
        "note_vs_drum_attack_median_ms": _finite_median("note_vs_drum_attack_median_ms"),
        "note_vs_drum_attack_abs_median_ms": _finite_median("note_vs_drum_attack_abs_median_ms"),
        "note_vs_grid_median_ms": _finite_median("note_vs_grid_median_ms"),
        "layer_consistency": _mean("layer_consistency"),
        "section_consistency": _mean("section_consistency"),
        "section_contrast": _mean("section_contrast"),
        "pr_corr": _mean("pr_corr"),
        "split_jump_osc_rate": _mean("split_jump_osc_rate"),
        "quad_4k_ratio": _mean("quad_4k_ratio"),
        "fast_minijack_ratio": _mean("fast_minijack_ratio"),
        "structure_boundary_alignment": _mean("structure_boundary_alignment"),
        "oht_excess_ratio": _mean("oht_excess_ratio"),
        "ohjump_ratio": _mean("ohjump_ratio"),
        "fast_gap1_anchor_max_run": _mean("fast_gap1_anchor_max_run"),
        "mean_note_count": _mean("note_count"),
        "mean_gen_sec": _mean("gen_sec"),
        "stub_ln_total": int(sum(int(r["stub_ln_count"]) for r in per_chart)),
        "per_chart": per_chart,
    }
    if critic is not None and calibration is not None:
        summary["r_craft"] = _mean("r_craft")
        summary["S_val"] = _mean("S_val")
        summary["r_diff"] = _mean("r_diff")
        summary["r_energy"] = _mean("r_energy")
        summary["r_style"] = _mean("r_style")
        summary["r_struct"] = _mean("r_struct")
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

    # Allow Spec v4.4 training-section aliases (p_emit_drop / ssm_bar_drop_prob) to populate V4ModelConfig cleanly
    if "emit_drop_prob" not in model_dict and "p_emit_drop" in train_cfg:
        model_dict["emit_drop_prob"] = float(train_cfg["p_emit_drop"])
    if "ssm_bar_drop_prob" not in model_dict and "ssm_bar_drop_prob" in train_cfg:
        model_dict["ssm_bar_drop_prob"] = float(train_cfg["ssm_bar_drop_prob"])

    model_cfg = V4ModelConfig(**model_dict)
    is_v44 = str(model_cfg.frontend_version) == "v4.4"
    is_v43_or_v44 = str(model_cfg.frontend_version) in ("v4.3", "v4.4")

    eff_canonical_dir = args.canonical_dir or data_cfg.get("canonical_dir")
    if not eff_canonical_dir:
        raise ValueError("canonical_dir is required via --canonical-dir or data.canonical_dir")
    eff_webdataset_dir = args.webdataset_dir or data_cfg.get("webdataset_dir")
    eff_demucs_dir = args.demucs_dir or data_cfg.get("demucs_dir")
    eff_out_dir = args.out_dir or train_cfg.get("out_dir")
    if not eff_out_dir:
        raise ValueError("out_dir is required via --out-dir or training.out_dir")

    if (not args.eval_only) and model_cfg.demucs_variant == "D1" and not eff_demucs_dir:
        raise ValueError("D1 requires --demucs-dir (or data.demucs_dir in config)")

    out_dir = Path(str(eff_out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)

    cache_dir = Path(args.cache_dir) if args.cache_dir else (out_dir / "cache_v4_stage1")
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_max_gb = float(args.cache_max_gb) if args.cache_max_gb is not None else float(data_cfg.get("cache_max_gb", 30.0))

    canonical_dir = Path(str(eff_canonical_dir))
    configure_off_c_temp(canonical_dir=canonical_dir, temp_dir=cache_dir / "_tmp")

    seed = int(train_cfg.get("seed", 42))
    _set_global_seed(seed)

    device, amp_dtype, use_scaler = _resolve_device_and_amp(
        str(args.device), str(train_cfg.get("amp_dtype", "bf16"))
    )
    _configure_cuda_throughput(device)

    audio_loader = AudioLoader(
        mode=args.audio_mode,
        canonical_dir=canonical_dir if args.audio_mode == "local_ref" else None,
        lazer_dir=Path(args.lazer_dir) if args.lazer_dir else None,
        webdataset_dir=Path(str(eff_webdataset_dir)) if eff_webdataset_dir else None,
        demucs_dir=Path(str(eff_demucs_dir)) if eff_demucs_dir else None,
    )

    # Load Wave-3 RC eligible train & val metadata (benchmark_holdout stays 100% sealed!)
    splits_to_load: tuple[str, ...] = ("val",) if args.eval_only else ("train", "val")
    eff_sidecar = getattr(args, "sidecar_name", None) or data_cfg.get("sidecar_name")
    if eff_sidecar is None:
        if is_v44 and (canonical_dir / "sidecar_v4_4.parquet").is_file():
            eff_sidecar = "sidecar_v4_4.parquet"
        elif is_v43_or_v44 and (canonical_dir / "sidecar_v4_3.parquet").is_file():
            eff_sidecar = "sidecar_v4_3.parquet"
    structure_dir_val = getattr(args, "structure_dir", None) or data_cfg.get("structure_dir")
    structure_dir_path = Path(str(structure_dir_val)) if structure_dir_val else None
    musicality_scores_path = getattr(args, "musicality_scores_path", None) or data_cfg.get("musicality_scores_path")

    default_max_sr = 11.5 if is_v44 else 9.5
    max_sunny_sr = float(data_cfg.get("max_sunny_sr", default_max_sr))
    default_zero_lag = TARGET_ZERO_LAG_MS_V44 if is_v44 else TARGET_ZERO_LAG_MS
    target_zero_lag_ms = float(data_cfg.get("target_zero_lag_ms", default_zero_lag))

    all_meta = load_v4_rc_corpus_metadata(
        canonical_dir,
        splits=splits_to_load,
        subset_path=Path(args.subset) if args.subset else None,
        min_sunny_sr=float(data_cfg.get("min_sunny_sr", 3.0)),
        max_sunny_sr=max_sunny_sr,
        min_note_count=int(data_cfg.get("min_note_count", 100)),
        max_grouped_rows=int(data_cfg.get("max_grouped_rows", 8000)),
        drop_packs_all=data_cfg.get("drop_packs_all"),
        drop_packs_le_epsilon=data_cfg.get("drop_packs_le_epsilon"),
        drop_packs_lt_epsilon=data_cfg.get("drop_packs_lt_epsilon"),
        sidecar_filename=str(eff_sidecar) if eff_sidecar else None,
        musicality_scores_path=musicality_scores_path,
    )

    # Lazy <cache_dir>/sync_index_v4*.parquet (never mutates Wave-2 audio_sidecar_v4.parquet!)
    sync_index: dict[str, SyncIndexEntry] = build_or_load_sync_index(
        all_meta,
        canonical_dir=canonical_dir,
        salience_cache_dir=Path(args.salience_cache_dir) if args.salience_cache_dir else None,
        cache_dir=cache_dir,
        audio_loader=audio_loader,
        target_zero_lag_ms=target_zero_lag_ms,
        min_coverage=float(data_cfg.get("min_coverage", 0.50)),
        max_offgrid_ratio=float(data_cfg.get("max_offgrid_ratio", 0.50)),
        min_contrast=float(data_cfg.get("min_sync_contrast", 3.0)),
    )

    train_meta = [m for m in all_meta if m.split == "train"]
    val_meta = [m for m in all_meta if m.split == "val"]

    eval_val_limit = int(args.eval_val_limit) if args.eval_val_limit is not None else int(train_cfg.get("eval_val_limit", 48))
    cli_val_eval_ids = getattr(args, "val_eval_ids", None)
    val_eval_ids_raw = cli_val_eval_ids if cli_val_eval_ids else train_cfg.get("val_eval_ids")
    val_eval_chart_ids: list[str] | None = None
    if val_eval_ids_raw and (args.eval_only or args.eval_val_metrics or cli_val_eval_ids):
        val_eval_chart_ids = load_val_eval_chart_ids(Path(str(val_eval_ids_raw)))

    # ------------------------------------------------------------------
    # --eval-only fast path (builds val_ds ONCE using checkpoint's model_config!)
    # ------------------------------------------------------------------
    if args.eval_only:
        ckpt_path = Path(args.ckpt) if args.ckpt else (out_dir / "best_val_loss.pt")
        if not ckpt_path.is_file():
            ckpt_path = out_dir / "final.pt"
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found for --eval-only: {ckpt_path}")

        eval_model = LiquidManiaV4Net.from_checkpoint(ckpt_path, device=device, use_ema=True)
        if eval_model.config.demucs_variant == "D1" and not eff_demucs_dir:
            raise ValueError("D1 requires --demucs-dir (or data.demucs_dir in config)")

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
            structure_dir=structure_dir_path,
            seed=seed + 1000,
        )
        if len(val_ds_eval) == 0:
            d1_hint = (
                " (demucs_variant=='D1' requires --demucs-dir with matching Demucs shards)"
                if eval_model.config.demucs_variant == "D1"
                else ""
            )
            raise RuntimeError(f"Zero synced eligible val charts available for --eval-only{d1_hint}")

        critic, cal = _load_optional_critic_and_calibration(
            Path(args.critic_ckpt) if args.critic_ckpt else None,
            Path(args.calibration_path) if args.calibration_path else None,
            device,
        )
        eval_reward_profile: Literal["v4.3", "v4.3.1", "v4.4"] = str(
            train_cfg.get("eval_reward_profile", "v4.4" if eval_model.config.frontend_version == "v4.4" else "v4.3")
        )  # type: ignore[assignment]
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
            target_zero_lag_ms=target_zero_lag_ms,
            amp_dtype=amp_dtype,
            aligned_ssm_cache_dir=cache_dir / "aligned_ssm",
            val_eval_chart_ids=val_eval_chart_ids,
            reward_profile=eval_reward_profile,
        )
        eval_report["checkpoint"] = str(ckpt_path)
        atomic_write_text(out_dir / "eval_val_metrics.json", json.dumps(eval_report, indent=2, sort_keys=True) + "\n")
        return eval_report

    # ------------------------------------------------------------------
    # Full SFT Training Path
    # ------------------------------------------------------------------
    num_workers = int(train_cfg.get("num_workers", 0))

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
        structure_dir=structure_dir_path,
        seed=seed + 1000,
    )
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
        cache_storage_mode=str(data_cfg.get("cache_storage_mode", "fp16")),  # type: ignore[arg-type]
        p_varispeed=float(data_cfg.get("p_varispeed", 0.30)),
        p_mirror=float(data_cfg.get("p_mirror", 0.50)),
        p_grid_jitter=float(data_cfg.get("p_grid_jitter", 0.30)),
        p_octave_relabel=float(data_cfg.get("p_octave_relabel", 0.05)),
        p_tech_drop=(
            float(data_cfg["p_tech_drop"])
            if data_cfg.get("p_tech_drop") is not None
            else None
        ),
        structure_dir=structure_dir_path,
        p_struct_drop=float(data_cfg.get("p_struct_drop", 0.15)),
        p_sec_song_drop=float(data_cfg.get("p_sec_song_drop", 0.35)),
        p_sec_item_drop=float(data_cfg.get("p_sec_item_drop", 0.50)),
        high_sr_varispeed_boost=bool(data_cfg.get("high_sr_varispeed_boost", is_v44)),
        high_sr_p_varispeed=(
            float(data_cfg["high_sr_p_varispeed"])
            if data_cfg.get("high_sr_p_varispeed") is not None
            else None
        ),
        high_sr_upspeed_bias=float(data_cfg.get("high_sr_upspeed_bias", 0.75)),
        max_sunny_sr=max_sunny_sr,
        seed=seed,
        stage1_max_workers=(1 if num_workers > 0 else None),
    )
    if len(train_ds) == 0:
        raise RuntimeError("Zero synced eligible training charts available after Tri-Modal alignment")

    mus_scores_map = load_musicality_scores_map(musicality_scores_path) if musicality_scores_path else None
    weights = compute_v4_sampling_weights(
        train_ds.meta_rows,
        core_multiplier=float(data_cfg.get("core_multiplier", 2.0)),
        max_cluster_mult=float(data_cfg.get("max_cluster_mult", 2.5)),
        max_oversample_cap=float(data_cfg.get("max_oversample_cap", 3.5)),
        high_bpm_chordjack_mult=float(data_cfg.get("high_bpm_chordjack_mult", 1.0)),
        rare_combo_boost=bool(data_cfg.get("rare_combo_boost", is_v43_or_v44)),
        max_sunny_sr=max_sunny_sr,
        high_sr_base_mult=float(data_cfg.get("high_sr_base_mult", 1.5 if is_v44 else 1.0)),
        musicality_scores=mus_scores_map,
        musicality_low_pct=float(data_cfg.get("musicality_low_pct", 0.10 if is_v44 else 0.0)),
        musicality_low_weight=float(data_cfg.get("musicality_low_weight", 0.40)),
    )
    length_costs = train_ds.estimate_length_costs()

    total_steps = int(train_cfg.get("total_steps", 4000))
    warmup_steps = int(train_cfg.get("warmup_steps", 200))
    log_every = max(1, int(train_cfg.get("log_every", 50)))
    val_every = max(1, int(train_cfg.get("val_every", 500)))
    early_stopping_patience = int(train_cfg.get("early_stopping_patience", 0))
    lr = float(train_cfg.get("lr", 3.0e-4))
    encoder_lr_raw = train_cfg.get("encoder_lr", None)
    encoder_lr: float | None = float(encoder_lr_raw) if encoder_lr_raw is not None else None
    min_lr = float(train_cfg.get("min_lr", 1.0e-5))
    weight_decay = float(train_cfg.get("weight_decay", 0.02))
    betas_raw = train_cfg.get("betas", [0.9, 0.95])
    betas = (float(betas_raw[0]), float(betas_raw[1]))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    eff_batch_size = max(1, int(train_cfg.get("eff_batch_size", 32)))
    bucket_batch_size = max(1, int(train_cfg.get("bucket_batch_size", 4)))
    eff_bucket_bs = min(bucket_batch_size, eff_batch_size)
    bucket_window_size = max(eff_bucket_bs, int(train_cfg.get("bucket_window_size", 64)))
    max_n_budget = int(train_cfg.get("max_n_budget", 18000))
    max_l_budget = int(train_cfg.get("max_l_budget", 96000))
    w_time = float(train_cfg.get("w_time", 1.0))
    w_note = float(train_cfg.get("w_note", 1.0))
    w_hs = float(train_cfg.get("w_hs", 0.3))
    w_lookahead = float(train_cfg.get("w_lookahead", 0.15 if is_v44 else 0.0))
    lookahead_max_dt_ms = float(train_cfg.get("lookahead_max_dt_ms", DEFAULT_LOOKAHEAD_MAX_DT_MS))
    use_transient_chord_weighting = bool(train_cfg.get("use_transient_chord_weighting", is_v44))
    transient_chord_max_weight = float(
        train_cfg.get("transient_chord_max_weight", DEFAULT_TRANSIENT_CHORD_MAX_WEIGHT)
    )
    chord_label_smoothing = float(train_cfg.get("chord_label_smoothing", 0.0))
    ema_decay = float(train_cfg.get("ema_decay", 0.999))
    ema_warmup_steps = int(train_cfg.get("ema_warmup_steps", 500))
    grad_ckpt_enc = bool(train_cfg.get("grad_checkpoint_encoder", True))
    freeze_encoder = bool(getattr(args, "freeze_encoder", False) or train_cfg.get("freeze_encoder", False))
    init_ckpt_arg = getattr(args, "init_ckpt", None) or train_cfg.get("init_ckpt", None)
    if init_ckpt_arg and args.resume:
        raise ValueError("--init-ckpt and --resume are mutually exclusive; pick one")
    if freeze_encoder:
        grad_ckpt_enc = False
    use_compile = bool(train_cfg.get("torch_compile", False)) and device.type == "cuda" and (not sys.platform.startswith("win"))
    val_max_charts = int(train_cfg.get("val_max_charts", 0))

    raw_model = LiquidManiaV4Net(model_cfg, grad_checkpoint_encoder=grad_ckpt_enc).to(device=device)
    if init_ckpt_arg:
        init_p = Path(str(init_ckpt_arg))
        if not init_p.is_file():
            raise FileNotFoundError(f"Missing --init-ckpt checkpoint: {init_p}")
        init_src = LiquidManiaV4Net.from_checkpoint(init_p, device="cpu", use_ema=True)
        init_sd = _strip_orig_mod_prefix(init_src.state_dict())
        if (
            init_src.config.frontend_version == "v4.0"
            and model_cfg.frontend_version == "v4.2"
            and init_src.config.demucs_variant == model_cfg.demucs_variant
        ):
            init_sd = expand_v40_state_dict_to_v42(init_sd, model_cfg)
        raw_model.load_state_dict(init_sd, strict=True)
        del init_src
    if freeze_encoder:
        raw_model.encoder.requires_grad_(False)
        raw_model.encoder.eval()
    ema = ModelEMA(raw_model, decay=ema_decay, warmup_steps=ema_warmup_steps)
    optimizer = make_fused_adamw(
        raw_model,
        lr=lr,
        encoder_lr=encoder_lr,
        weight_decay=weight_decay,
        betas=betas,
        device_type=device.type,
    )
    scaler = make_grad_scaler(enabled=use_scaler, device_type=device.type)

    step = 0
    best_val_loss = float("inf")
    best_val_step = 0
    patience_counter = 0
    elapsed_train_sec = 0.0
    elapsed_data_sec = 0.0

    # Optional --resume restoring full trainer state (including ema_state["num_updates"] & seed offset!)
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
        best_val_step = int(r_state.get("best_val_step", step))
        patience_counter = int(r_state.get("patience_counter", 0))
        elapsed_train_sec = float(r_state.get("elapsed_train_sec", 0.0))
        elapsed_data_sec = float(r_state.get("elapsed_data_sec", 0.0))
        train_ds.seed = seed + step

    if use_compile:
        raw_model.compile_training_core()
    model: nn.Module = raw_model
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
            pg["lr"] = cur_lr * float(pg.get("lr_scale", 1.0))
        return cur_lr

    def _save_state_and_ckpt(cur_step: int, val_metrics: Mapping[str, float]) -> None:
        _cuda_sync(device)
        ab_meta = {
            "variant": f"{model_cfg.trigger_variant}_{model_cfg.demucs_variant}",
            "step": int(cur_step),
            "elapsed_train_sec": float(elapsed_train_sec),
            "elapsed_data_sec": float(elapsed_data_sec),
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
            "best_val_step": int(best_val_step),
            "patience_counter": int(patience_counter),
            "elapsed_train_sec": float(elapsed_train_sec),
            "elapsed_data_sec": float(elapsed_data_sec),
            "config": cfg,
        }
        _save_torch_atomic(t_payload, out_dir / "trainer_state.pt")

    # Round sampler.num_samples to an exact multiple of lcm(eff_bucket_bs, eff_batch_size)
    # and enable persistent_workers=(num_workers > 0) to eliminate repeated worker-pool respawn.
    sample_unit = math.lcm(eff_bucket_bs, eff_batch_size)
    base_num_samples = max(len(train_ds), eff_batch_size * 4)
    rounded_num_samples = ((base_num_samples + sample_unit - 1) // sample_unit) * sample_unit

    sampler = V4WindowedLengthBucketBatchSampler(
        weights=weights,
        length_costs=length_costs,
        batch_size=eff_bucket_bs,
        num_samples=rounded_num_samples,
        window_size=bucket_window_size,
        seed=seed + step,
        drop_last=False,
    )
    collator = V4MicroBatchCollator(
        max_n_budget=max_n_budget,
        max_l_budget=max_l_budget,
        q_chunk_size=model_cfg.q_chunk_size,
        w_look_ms=model_cfg.w_look_sec * 1000.0,
    )
    prefetch_factor_raw = train_cfg.get("prefetch_factor", None)
    prefetch_factor: int | None = (
        max(1, int(prefetch_factor_raw))
        if (num_workers > 0 and prefetch_factor_raw is not None)
        else (2 if num_workers > 0 else None)
    )
    train_loader: DataLoader[Any] = DataLoader(
        train_ds,
        batch_sampler=sampler,
        num_workers=num_workers,
        collate_fn=collator,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
        prefetch_factor=prefetch_factor,
        worker_init_fn=(_sft_dataloader_worker_init if num_workers > 0 else None),
    )

    log_path = out_dir / "train_log.jsonl"
    model.train()
    if freeze_encoder:
        raw_model.encoder.eval()
    optimizer.zero_grad(set_to_none=True)
    cur_lr = _set_lr(step)

    acc_charts = 0
    metric_accum = SftMetricAccumulator(device)
    val_precomputed_cache: dict[Any, Any] = {}

    early_stopped = False
    consecutive_skips = 0

    def _reset_micro_accum() -> None:
        nonlocal acc_charts
        acc_charts = 0
        metric_accum.reset_microbatch()

    loader_iter: Iterator[Any] | None = iter(train_loader)
    try:
        while step < total_steps and not early_stopped:
            t_data0 = time.perf_counter()
            assert loader_iter is not None
            try:
                sub_batches = next(loader_iter)
            except StopIteration:
                loader_iter = iter(train_loader)
                sub_batches = next(loader_iter)
            elapsed_data_sec += time.perf_counter() - t_data0

            t_step_start = time.perf_counter()
            for batch in sub_batches:
                b_sz = int(batch["enc_lengths"].shape[0])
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
                        chord_label_smoothing=chord_label_smoothing,
                        w_lookahead=w_lookahead,
                        lookahead_max_dt_ms=lookahead_max_dt_ms,
                        use_transient_chord_weighting=use_transient_chord_weighting,
                        transient_chord_max_weight=transient_chord_max_weight,
                    )
                    scale = float(b_sz) / float(eff_batch_size)
                    scaled_loss = bd.total * scale
                scaler.scale(scaled_loss).backward()
                acc_charts += b_sz
                metric_accum.add_microbatch(bd, scale)

            if acc_charts >= eff_batch_size:
                if acc_charts != eff_batch_size:
                    corr = float(eff_batch_size) / float(acc_charts)
                    grads = [p.grad for p in raw_model.parameters() if p.grad is not None]
                    if grads:
                        torch._foreach_mul_(grads, corr)
                    metric_accum.scale_microbatch(corr)

                step_applied, grad_norm_val = step_optimizer_and_ema(
                    raw_model=raw_model,
                    optimizer=optimizer,
                    ema=ema,
                    scaler=scaler,
                    use_scaler=use_scaler,
                    grad_clip=grad_clip,
                    step=step,
                )

                if not step_applied:
                    elapsed_train_sec += time.perf_counter() - t_step_start
                    _reset_micro_accum()
                    consecutive_skips += 1
                    if consecutive_skips >= 50:
                        raise RuntimeError(
                            f"Aborting after {consecutive_skips} consecutive skipped non-finite/overflow steps"
                        )
                    continue

                consecutive_skips = 0
                step += 1
                acc_charts = 0
                metric_accum.commit_step(grad_norm_val)

                step_lr = cur_lr
                cur_lr = _set_lr(step)

                is_val_step = (step % val_every == 0) or (step == total_steps)
                is_log_step = (step % log_every == 0) or is_val_step
                if is_log_step:
                    _cuda_sync(device)
                elapsed_train_sec += time.perf_counter() - t_step_start

                if is_log_step:
                    flushed = metric_accum.flush_window()
                    win_steps = int(flushed["window_steps"])
                    mean_loss = float(flushed["mean_loss"])
                    mean_time = float(flushed["mean_time"])
                    mean_note = float(flushed["mean_note"])
                    mean_hs = float(flushed["mean_hs"])
                    mean_la = float(flushed["mean_la"])
                    mean_cw = float(flushed["mean_cw"])
                    mean_mae = float(flushed["mean_mae"])
                    mean_gnorm = float(flushed["mean_gnorm"])

                    rec: dict[str, Any] = {
                        "step": step,
                        "lr": step_lr,
                        "window_steps": win_steps,
                        "train_loss": mean_loss,
                        "train_l_time": mean_time,
                        "train_l_note": mean_note,
                        "train_l_hitsound": mean_hs,
                        "train_l_lookahead": mean_la,
                        "train_chord_weight_mean": mean_cw,
                        "l_lookahead": mean_la,
                        "chord_weight_mean": mean_cw,
                        "train_offset_mae_ms": mean_mae,
                        "grad_norm": mean_gnorm,
                        "ema_num_updates": ema.num_updates,
                        "elapsed_train_sec": elapsed_train_sec,
                        "elapsed_data_sec": elapsed_data_sec,
                    }

                    if is_val_step:
                        # Strictly exclude val_loss & checkpoint saving from elapsed_train_sec!
                        _cuda_sync(device)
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
                            w_lookahead=w_lookahead,
                            lookahead_max_dt_ms=lookahead_max_dt_ms,
                            use_transient_chord_weighting=use_transient_chord_weighting,
                            transient_chord_max_weight=transient_chord_max_weight,
                        )
                        _cuda_sync(device)
                        rec.update(val_m)
                        if val_m["val_loss"] < best_val_loss:
                            best_val_loss = float(val_m["val_loss"])
                            best_val_step = int(step)
                            patience_counter = 0
                            raw_model.save_checkpoint(
                                out_dir / "best_val_loss.pt",
                                ema_state=ema.state_dict(),
                                ablation_meta={
                                    "variant": f"{model_cfg.trigger_variant}_{model_cfg.demucs_variant}",
                                    "step": step,
                                    "elapsed_train_sec": elapsed_train_sec,
                                    "elapsed_data_sec": elapsed_data_sec,
                                    **val_m,
                                },
                            )
                        else:
                            patience_counter += 1
                            if early_stopping_patience > 0 and patience_counter >= early_stopping_patience:
                                early_stopped = True

                        _save_state_and_ckpt(step, val_m)
                        print(
                            f"[train] step={step}/{total_steps} lr={step_lr:.2e} "
                            f"loss={mean_loss:.4f} (t={mean_time:.4f} n={mean_note:.4f} hs={mean_hs:.4f} "
                            f"la={mean_la:.4f} cw={mean_cw:.3f}) "
                            f"mae={mean_mae:.2f}ms gnorm={mean_gnorm:.3f} "
                            f"val_loss={val_m['val_loss']:.4f} val_mae={val_m['val_offset_mae_ms']:.2f}ms "
                            f"train={elapsed_train_sec:.1f}s data={elapsed_data_sec:.1f}s",
                            flush=True,
                        )
                        model.train()
                        if freeze_encoder:
                            raw_model.encoder.eval()
                    else:
                        print(
                            f"[train] step={step}/{total_steps} lr={step_lr:.2e} "
                            f"loss={mean_loss:.4f} (t={mean_time:.4f} n={mean_note:.4f} hs={mean_hs:.4f} "
                            f"la={mean_la:.4f} cw={mean_cw:.3f}) "
                            f"mae={mean_mae:.2f}ms gnorm={mean_gnorm:.3f} "
                            f"train={elapsed_train_sec:.1f}s data={elapsed_data_sec:.1f}s",
                            flush=True,
                        )

                    _append_jsonl(log_path, rec)
            else:
                elapsed_train_sec += time.perf_counter() - t_step_start
    finally:
        loader_iter = None

    _cuda_sync(device)
    # Save final checkpoint
    raw_model.save_checkpoint(
        out_dir / "final.pt",
        ema_state=ema.state_dict(),
        ablation_meta={
            "variant": f"{model_cfg.trigger_variant}_{model_cfg.demucs_variant}",
            "step": step,
            "best_val_loss": best_val_loss,
            "best_val_step": best_val_step,
            "elapsed_train_sec": elapsed_train_sec,
            "elapsed_data_sec": elapsed_data_sec,
        },
    )

    result: dict[str, Any] = {
        "step": step,
        "best_val_loss": best_val_loss,
        "best_val_step": best_val_step,
        "elapsed_train_sec": elapsed_train_sec,
        "elapsed_data_sec": elapsed_data_sec,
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
        eval_reward_profile_t: Literal["v4.3", "v4.3.1", "v4.4"] = str(
            train_cfg.get("eval_reward_profile", "v4.4" if is_v44 else "v4.3")
        )  # type: ignore[assignment]
        best_ckpt_path = out_dir / "best_val_loss.pt"
        if best_ckpt_path.is_file() and (early_stopped or best_val_step != step):
            best_eval_model = LiquidManiaV4Net.from_checkpoint(best_ckpt_path, device=device, use_ema=True)
            eval_report = evaluate_val_rollouts(
                best_eval_model,
                val_ds=val_ds,
                eval_val_limit=eval_val_limit,
                seed=seed,
                cfg_scale=float(train_cfg.get("eval_cfg_scale", 1.0)),
                temperature=float(train_cfg.get("eval_temperature", 0.85)),
                top_p=float(train_cfg.get("eval_top_p", 0.92)),
                max_steps=int(train_cfg.get("eval_max_steps", 8000)),
                critic=critic,
                calibration=cal,
                target_zero_lag_ms=target_zero_lag_ms,
                amp_dtype=amp_dtype,
                aligned_ssm_cache_dir=cache_dir / "aligned_ssm",
                val_eval_chart_ids=val_eval_chart_ids,
                reward_profile=eval_reward_profile_t,
                val_precomputed_cache=val_precomputed_cache,
            )
            eval_report["checkpoint"] = str(best_ckpt_path)
            eval_report["checkpoint_kind"] = "best_val_loss"
            eval_report["evaluated_step"] = int(best_val_step)
        else:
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
                    target_zero_lag_ms=target_zero_lag_ms,
                    amp_dtype=amp_dtype,
                    aligned_ssm_cache_dir=cache_dir / "aligned_ssm",
                    val_eval_chart_ids=val_eval_chart_ids,
                    reward_profile=eval_reward_profile_t,
                    val_precomputed_cache=val_precomputed_cache,
                )
            has_best = best_ckpt_path.is_file()
            eval_report["checkpoint"] = str(best_ckpt_path if has_best else (out_dir / "final.pt"))
            eval_report["checkpoint_kind"] = "best_val_loss" if has_best else "final"
            eval_report["evaluated_step"] = int(best_val_step if has_best else step)

        eval_report["step"] = step
        eval_report["early_stopped"] = early_stopped
        eval_report["elapsed_train_sec"] = elapsed_train_sec
        eval_report["elapsed_data_sec"] = elapsed_data_sec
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
    parser.add_argument("--canonical-dir", type=str, default=None, help="Canonical Parquet directory (or data.canonical_dir in config)")
    parser.add_argument("--webdataset-dir", type=str, default=None, help="WebDataset mix shards directory")
    parser.add_argument("--demucs-dir", type=str, default=None, help="Optional Demucs 4-stem shards directory (D1)")
    parser.add_argument("--salience-cache-dir", type=str, default=None, help="Wave-2 FeatureCache (salience + ssm) directory")
    parser.add_argument("--structure-dir", type=str, default=None, help="Optional v4.3/v4.4 SongFormer StructureFeatures .npz directory")
    parser.add_argument("--sidecar-name", type=str, default=None, help="Optional sidecar parquet filename (e.g. sidecar_v4_3.parquet)")
    parser.add_argument("--musicality-scores-path", type=str, default=None, help="Optional precomputed subbeat_accent_fidelity parquet/json path")
    parser.add_argument("--cache-dir", type=str, default=None, help="Ephemeral Stage-1 + sync_index_v4 NVMe cache dir")
    parser.add_argument("--cache-max-gb", type=float, default=None, help="Write-once Stage-1 NVMe cache cap in GB")
    parser.add_argument("--critic-ckpt", type=str, default=None, help="Frozen Wave-2 CraftCriticV4 checkpoint path")
    parser.add_argument("--calibration-path", type=str, default=None, help="Wave-2 calibration_v4.json path")
    parser.add_argument("--eval-val-metrics", action="store_true", help="Run deterministic val rollout eval after training")
    parser.add_argument("--eval-val-limit", type=int, default=None, help="Max val songs for rollout eval (default 48)")
    parser.add_argument(
        "--val-eval-ids",
        type=str,
        default=None,
        help="Optional YAML/JSON file listing explicit val chart_ids for rollout eval (overrides training.val_eval_ids)",
    )
    parser.add_argument("--init-ckpt", type=str, default=None, help="Warm-start EMA weights into fresh schedule (mutually exclusive with --resume)")
    parser.add_argument("--freeze-encoder", action="store_true", help="Freeze unconditional Stage-2 Encoder during SFT fine-tuning")
    parser.add_argument("--resume", type=str, default=None, help="Resume from atomic trainer_state.pt checkpoint")
    parser.add_argument("--eval-only", action="store_true", help="Skip training and run bridged val rollout eval on --ckpt")
    parser.add_argument("--ckpt", type=str, default=None, help="Checkpoint path for --eval-only")
    parser.add_argument("--out-dir", type=str, default=None, help="Run output directory (or training.out_dir in config)")
    parser.add_argument("--device", type=str, default="auto", help="Target torch device ('auto', 'cuda', 'cpu')")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    run_sft_trainer(args)
    return 0


__all__ = [
    "ModelEMA",
    "SftMetricAccumulator",
    "_configure_cuda_throughput",
    "_sft_dataloader_worker_init",
    "build_arg_parser",
    "compute_advisory_craft_scalars",
    "compute_cosine_lr",
    "compute_layer_a_ablation_scores",
    "evaluate_val_rollouts",
    "evaluate_val_teacher_forced",
    "generated_chart_to_eval_chart",
    "load_val_eval_chart_ids",
    "main",
    "make_fused_adamw",
    "make_grad_scaler",
    "parse_variant_override",
    "run_sft_trainer",
    "score_rollout_with_critic_bridge",
    "select_deterministic_val_eval_subset",
    "step_optimizer_and_ema",
]


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
