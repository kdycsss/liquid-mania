"""bf16/fp32 training loop with EMA, scheduled sampling ramp, and Colab Drive checkpointing."""

from __future__ import annotations

import copy
from dataclasses import asdict
import math
import os
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..config import ProjectConfig, TrainConfig
from .losses import LiquidManiaLoss


class ModelEMA:
    """Exponential Moving Average of model weights with optional step warmup."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.999, warmup_steps: int = 0) -> None:
        self.decay = decay
        self.warmup_steps = max(0, int(warmup_steps))
        self.num_updates = 0
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.num_updates += 1
        if self.warmup_steps > 0 and self.num_updates <= self.warmup_steps:
            eff_decay = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        else:
            eff_decay = self.decay

        ema_fp: list[torch.Tensor] = []
        cur_fp: list[torch.Tensor] = []
        ema_nonfp: list[torch.Tensor] = []
        cur_nonfp: list[torch.Tensor] = []

        for ema_p, cur_p in zip(self.module.parameters(), model.parameters()):
            if ema_p.dtype.is_floating_point and ema_p.dtype == cur_p.dtype:
                ema_fp.append(ema_p)
                cur_fp.append(cur_p.detach())
            else:
                ema_nonfp.append(ema_p)
                cur_nonfp.append(cur_p.detach())

        ema_bufs = list(self.module.buffers())
        cur_bufs = [b.detach() for b in model.buffers()]

        if hasattr(torch, "_foreach_lerp_") and ema_fp:
            torch._foreach_lerp_(ema_fp, cur_fp, 1.0 - eff_decay)
        else:
            for e_t, c_t in zip(ema_fp, cur_fp):
                e_t.lerp_(c_t, 1.0 - eff_decay)

        copy_dst = ema_nonfp + ema_bufs
        copy_src = cur_nonfp + cur_bufs
        if hasattr(torch, "_foreach_copy_") and copy_dst:
            torch._foreach_copy_(copy_dst, copy_src)
        else:
            for e_t, c_t in zip(copy_dst, copy_src):
                e_t.copy_(c_t)

    def state_dict(self) -> dict[str, Any]:
        return self.module.state_dict()

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.module.load_state_dict(state)


class Trainer:
    """Lightweight, Colab L4-friendly trainer for HybridLiquidManiaNet."""

    def __init__(
        self,
        model: torch.nn.Module,
        cfg: ProjectConfig,
        output_dir: str | Path = "checkpoints",
        device: str | torch.device | None = None,
    ) -> None:
        self.cfg = cfg
        self.tcfg: TrainConfig = cfg.train
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        self.model = model.to(self.device)
        self.criterion = LiquidManiaLoss(self.tcfg).to(self.device)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.ema = (
            ModelEMA(self.model, decay=self.tcfg.ema_decay, warmup_steps=self.tcfg.ema_warmup_steps)
            if self.tcfg.ema_decay > 0.0
            else None
        )
        if self.tcfg.grad_checkpoint_encoder and hasattr(self.model, "encoder"):
            self.model.encoder.grad_checkpoint = True
            self.model.encoder.grad_checkpoint_layers = self.tcfg.grad_checkpoint_encoder_layers
        if (
            self.device.type == "cuda"
            and self.tcfg.compile_encoder
            and hasattr(self.model, "encoder")
            and hasattr(self.model.encoder, "compile_conv_blocks")
        ):
            try:
                self.model.encoder.compile_conv_blocks(dynamic=True)
            except Exception as exc:
                print(f"[WARN] torch.compile(encoder._forward_conv_blocks) failed ({exc}); continuing eager.", flush=True)

        adamw_kwargs: dict[str, Any] = {
            "lr": self.tcfg.lr,
            "weight_decay": self.tcfg.weight_decay,
            "betas": (0.9, 0.95),
        }
        if self.device.type == "cuda":
            try:
                self.optimizer = torch.optim.AdamW(self.model.parameters(), fused=True, **adamw_kwargs)
            except (TypeError, RuntimeError):
                self.optimizer = torch.optim.AdamW(self.model.parameters(), **adamw_kwargs)
        else:
            self.optimizer = torch.optim.AdamW(self.model.parameters(), **adamw_kwargs)
        self.global_step = 0
        self.best_val_loss = float("inf")

        if self.device.type == "cuda" and self.tcfg.amp_dtype == "bf16" and torch.cuda.is_bf16_supported():
            self.amp_dtype: torch.dtype | None = torch.bfloat16
        elif self.device.type == "cuda" and self.tcfg.amp_dtype == "fp16":
            self.amp_dtype = torch.float16
        else:
            self.amp_dtype = None

        self.scaler = torch.amp.GradScaler("cuda", enabled=(self.amp_dtype == torch.float16))

    def _move_batch(self, batch: dict[str, Any]) -> dict[str, Any]:
        return {
            k: (v.to(self.device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
            for k, v in batch.items()
        }

    def _update_lr(self, total_steps: int) -> float:
        warmup = max(1, self.tcfg.warmup_steps)
        if self.global_step < warmup:
            scale = float(self.global_step + 1) / float(warmup)
            lr = self.tcfg.lr * scale
        else:
            progress = min(1.0, float(self.global_step - warmup) / float(max(1, total_steps - warmup)))
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            lr = self.tcfg.min_lr + (self.tcfg.lr - self.tcfg.min_lr) * cosine
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        return lr

    def _scheduled_sampling_for_epoch(self, epoch: int, total_epochs: int) -> float:
        target = self.tcfg.scheduled_sampling_prob
        if target <= 0.0 or total_epochs <= 1:
            return target
        ramp_start = int(0.4 * total_epochs)
        if epoch < ramp_start:
            return 0.0
        denom = max(1, total_epochs - 1 - ramp_start)
        frac = min(1.0, float(epoch - ramp_start + 1) / float(denom + 1))
        return target * frac

    def _compute_loss_tensors(
        self,
        outputs: dict[str, torch.Tensor],
        batch: dict[str, Any],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if hasattr(self.criterion, "forward_tensors"):
            return self.criterion.forward_tensors(outputs, batch)
        loss, metrics = self.criterion(outputs, batch)
        return loss, {
            k: torch.tensor(v, device=loss.device, dtype=torch.float32)
            for k, v in metrics.items()
        }

    @staticmethod
    def _reduce_epoch_tensors(
        totals_t: dict[str, torch.Tensor],
        n_batches: int | dict[str, int],
    ) -> dict[str, float]:
        if not totals_t:
            return {}
        keys = list(totals_t.keys())
        if isinstance(n_batches, dict):
            denoms = [float(max(1, n_batches.get(k, 1))) for k in keys]
        else:
            if n_batches <= 0:
                return {}
            denoms = [float(n_batches)] * len(keys)
        denom_t = torch.tensor(denoms, device=totals_t[keys[0]].device, dtype=torch.float32)
        vals = (torch.stack([totals_t[k] for k in keys]) / denom_t).detach().cpu().tolist()
        return {k: float(v) for k, v in zip(keys, vals)}

    def train_epoch(
        self,
        loader: DataLoader[Any],
        total_steps: int,
        scheduled_sampling_prob: float = 0.0,
    ) -> dict[str, float]:
        self.model.train()
        accum = max(1, self.tcfg.grad_accum_steps)
        totals_t: dict[str, torch.Tensor] = {}
        counts_t: dict[str, int] = {}
        skipped_nonfinite = 0
        total_loader_steps = len(loader)
        window_start = 0
        micro_cnt = 0

        self.optimizer.zero_grad(set_to_none=True)
        pbar = tqdm(loader, desc="Train", leave=False)
        for step, raw_batch in enumerate(pbar):
            batch = self._move_batch(raw_batch)
            use_amp = self.amp_dtype is not None
            window_target = max(1, min(accum, total_loader_steps - window_start))
            with torch.amp.autocast(
                device_type=self.device.type,
                dtype=self.amp_dtype or torch.float32,
                enabled=use_amp,
            ):
                ss_bias = -torch.log(self.criterion.class_weights.clamp(min=1e-6))
                outputs = self.model(
                    audio_feat=batch["audio_feat"],
                    frame_mask=batch["frame_mask"],
                    cond_vec=batch["cond_vec"],
                    keycount=batch["keycount"],
                    frame_idx=batch["frame_idx"],
                    dt_sec=batch["dt_sec"],
                    dt_beats=batch["dt_beats"],
                    lane_states=batch["lane_states"],
                    active_ln_mask=batch["active_ln_mask"],
                    ln_held_sec=batch["ln_held_sec"],
                    event_mask=batch["event_mask"],
                    scheduled_sampling_prob=scheduled_sampling_prob,
                    event_time_sec=batch.get("event_time_sec"),
                    timing_in=batch.get("timing_in"),
                    phys_feat=batch.get("phys_feat"),
                    ss_logit_bias=ss_bias,
                )
                loss, step_tensors = self._compute_loss_tensors(outputs, batch)
                scaled_loss = loss / float(window_target)

            bad_loss = not bool(torch.isfinite(loss))
            if bad_loss:
                print(f"[WARN] Step {step}: non-finite loss={float(loss.detach())}, skipping batch.", flush=True)
                skipped_nonfinite += 1
            else:
                if self.scaler.is_enabled():
                    self.scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()
                micro_cnt += 1

            is_boundary = (step + 1) % accum == 0 or (step + 1) == total_loader_steps
            if is_boundary:
                if micro_cnt > 0:
                    if self.scaler.is_enabled():
                        self.scaler.unscale_(self.optimizer)
                    if micro_cnt != window_target:
                        # Compensate for any non-finite micro-batches skipped inside this window
                        rescale = float(window_target) / float(micro_cnt)
                        with torch.no_grad():
                            for p in self.model.parameters():
                                if p.grad is not None:
                                    p.grad.mul_(rescale)
                    if self.tcfg.log_grad_norms and (self.global_step == 0 or (self.global_step + 1) % 50 == 0):
                        with torch.no_grad():
                            for mod_name in ("encoder", "onset_head", "decoder"):
                                mod = getattr(self.model, mod_name, None)
                                if mod is None:
                                    continue
                                sq = sum(
                                    float(p.grad.detach().float().pow(2).sum().item())
                                    for p in mod.parameters()
                                    if p.grad is not None
                                )
                                gn_key = f"grad_norm_{mod_name}"
                                gn_val = torch.tensor(math.sqrt(max(0.0, sq)), device=self.device, dtype=torch.float32)
                                totals_t[gn_key] = gn_val if gn_key not in totals_t else (totals_t[gn_key] + gn_val)
                                counts_t[gn_key] = counts_t.get(gn_key, 0) + 1
                    total_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.tcfg.grad_clip)
                    if not torch.isfinite(total_norm):
                        print(
                            f"[WARN] Step {step}: non-finite grad_norm={float(total_norm.detach())}, skipping optimizer step.",
                            flush=True,
                        )
                        self.optimizer.zero_grad(set_to_none=True)
                        if self.scaler.is_enabled():
                            self.scaler.update()
                        skipped_nonfinite += 1
                        micro_cnt = 0
                        window_start = step + 1
                        continue
                    self._update_lr(total_steps)
                    if self.scaler.is_enabled():
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                    else:
                        self.optimizer.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    self.global_step += 1
                    if self.ema is not None:
                        self.ema.update(self.model)
                else:
                    self.optimizer.zero_grad(set_to_none=True)
                micro_cnt = 0
                window_start = step + 1

            if bad_loss:
                continue

            for k, v in step_tensors.items():
                val = v.detach().float()
                totals_t[k] = val if k not in totals_t else (totals_t[k] + val)
                counts_t[k] = counts_t.get(k, 0) + 1

            if step == 0 or (step + 1) % 25 == 0 or (step + 1) == total_loader_steps:
                loss_v, acc_v = (
                    torch.stack([step_tensors["loss_total"], step_tensors["lane_acc"]])
                    .detach()
                    .float()
                    .cpu()
                    .tolist()
                )
                pbar.set_postfix(loss=f"{loss_v:.4f}", acc=f"{acc_v:.3f}")

        metrics = self._reduce_epoch_tensors(totals_t, counts_t)
        if skipped_nonfinite > 0:
            metrics["skipped_nonfinite"] = float(skipped_nonfinite)
        return metrics

    @torch.no_grad()
    def validate(self, loader: DataLoader[Any]) -> dict[str, float]:
        eval_model = self.ema.module if self.ema is not None else self.model
        eval_model.eval()
        totals_t: dict[str, torch.Tensor] = {}
        n_batches = 0
        for raw_batch in loader:
            batch = self._move_batch(raw_batch)
            use_amp = self.amp_dtype is not None
            with torch.amp.autocast(
                device_type=self.device.type,
                dtype=self.amp_dtype or torch.float32,
                enabled=use_amp,
            ):
                outputs = eval_model(
                    audio_feat=batch["audio_feat"],
                    frame_mask=batch["frame_mask"],
                    cond_vec=batch["cond_vec"],
                    keycount=batch["keycount"],
                    frame_idx=batch["frame_idx"],
                    dt_sec=batch["dt_sec"],
                    dt_beats=batch["dt_beats"],
                    lane_states=batch["lane_states"],
                    active_ln_mask=batch["active_ln_mask"],
                    ln_held_sec=batch["ln_held_sec"],
                    event_mask=batch["event_mask"],
                    event_time_sec=batch.get("event_time_sec"),
                    timing_in=batch.get("timing_in"),
                    phys_feat=batch.get("phys_feat"),
                )
                _, step_tensors = self._compute_loss_tensors(outputs, batch)
            for k, v in step_tensors.items():
                val = v.detach().float()
                totals_t[k] = val if k not in totals_t else (totals_t[k] + val)
            n_batches += 1
        return self._reduce_epoch_tensors(totals_t, n_batches)

    def save_checkpoint(self, path: str | Path, epoch: int, extra: dict[str, Any] | None = None) -> Path:
        ckpt_path = Path(path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "epoch": epoch,
            "global_step": self.global_step,
            "best_val_loss": self.best_val_loss,
            "project_config": asdict(self.cfg),
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "extra": extra or {},
        }
        if self.ema is not None:
            payload["ema_state"] = self.ema.state_dict()
            payload["ema_num_updates"] = int(self.ema.num_updates)
        tmp_path = ckpt_path.with_name(f"{ckpt_path.name}.tmp")
        torch.save(payload, tmp_path)
        os.replace(tmp_path, ckpt_path)
        return ckpt_path

    def load_checkpoint(self, path: str | Path) -> int:
        ckpt = torch.load(Path(path), map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state"])
        if "optimizer_state" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer_state"])
        self.global_step = int(ckpt.get("global_step", 0))
        self.best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        if self.ema is not None and "ema_state" in ckpt:
            self.ema.load_state_dict(ckpt["ema_state"])
            self.ema.num_updates = int(ckpt.get("ema_num_updates", self.global_step))
        return int(ckpt.get("epoch", 0))

    def fit(
        self,
        train_loader: DataLoader[Any],
        val_loader: DataLoader[Any] | None = None,
        epochs: int | None = None,
        start_epoch: int = 0,
    ) -> list[dict[str, float]]:
        n_epochs = epochs or self.tcfg.epochs
        steps_per_epoch = max(1, math.ceil(len(train_loader) / max(1, self.tcfg.grad_accum_steps)))
        total_steps = n_epochs * steps_per_epoch
        history: list[dict[str, float]] = []

        for epoch in range(start_epoch, n_epochs):
            sampler = getattr(train_loader, "sampler", None)
            if sampler is not None and hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)
            batch_sampler = getattr(train_loader, "batch_sampler", None)
            if batch_sampler is not None and hasattr(batch_sampler, "set_epoch"):
                batch_sampler.set_epoch(epoch)
            ss_prob = self._scheduled_sampling_for_epoch(epoch, n_epochs)
            train_metrics = self.train_epoch(train_loader, total_steps, scheduled_sampling_prob=ss_prob)
            record = {f"train_{k}": v for k, v in train_metrics.items()}
            is_best = False

            if val_loader is not None and (epoch + 1) % self.tcfg.val_every_epochs == 0:
                val_metrics = self.validate(val_loader)
                record.update({f"val_{k}": v for k, v in val_metrics.items()})
                val_loss = val_metrics.get("loss_total", float("nan"))
                if math.isfinite(val_loss) and val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.save_checkpoint(self.output_dir / "best.pt", epoch + 1, record)
                    is_best = True

            if (epoch + 1) % self.tcfg.save_every_epochs == 0 or (epoch + 1) == n_epochs:
                if math.isfinite(train_metrics.get("loss_total", float("nan"))):
                    self.save_checkpoint(self.output_dir / "last.pt", epoch + 1, record)
                else:
                    print(f"[WARN] Epoch {epoch + 1}: skipping last.pt save due to non-finite train_loss.", flush=True)

            summary_parts = [
                f"[Epoch {epoch + 1}/{n_epochs}]",
                f"train_loss={train_metrics.get('loss_total', 0.0):.4f}",
                f"train_acc={train_metrics.get('lane_acc', 0.0):.3f}",
            ]
            if "val_loss_total" in record:
                summary_parts.append(f"val_loss={record['val_loss_total']:.4f}")
                summary_parts.append(f"val_acc={record['val_lane_acc']:.3f}")
            if record.get("val_loss_tpp", 0.0) > 0.0 or record.get("train_loss_tpp", 0.0) > 0.0:
                tpp_v = record.get("val_loss_tpp", record.get("train_loss_tpp", 0.0))
                summary_parts.append(f"tpp={tpp_v:.3f}")
            if record.get("val_metrical_slot_acc", 0.0) > 0.0 or record.get("train_metrical_slot_acc", 0.0) > 0.0:
                met_v = record.get("val_metrical_slot_acc", record.get("train_metrical_slot_acc", 0.0))
                summary_parts.append(f"met_acc={met_v:.3f}")
            summary_parts.append(f"ss_prob={ss_prob:.3f}")
            if train_metrics.get("skipped_nonfinite", 0.0) > 0:
                summary_parts.append(f"skipped={int(train_metrics['skipped_nonfinite'])}")
            if is_best:
                summary_parts.append("[BEST]")
            print(" | ".join(summary_parts), flush=True)

            history.append(record)
        return history
