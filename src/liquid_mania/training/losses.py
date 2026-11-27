"""Multi-task losses and ergonomic diagnostics for Hybrid Liquid-ManiaNet."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import TrainConfig
from ..protocol.schema import NUM_STATES, STATE_EMPTY, STATE_LN_HEAD, STATE_LN_TAIL, STATE_TAP
from ..protocol.state_machine import apply_legality_mask


def soft_binary_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor | None = None,
    gamma: float = 2.0,
    alpha: float = 0.75,
) -> torch.Tensor:
    """Binary focal loss supporting Gaussian soft targets in [0, 1]."""
    probs = torch.sigmoid(logits)
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    pt = targets * probs + (1.0 - targets) * (1.0 - probs)
    alpha_t = targets * alpha + (1.0 - targets) * (1.0 - alpha)
    focal = alpha_t * ((1.0 - pt).clamp(min=1e-4) ** gamma) * bce
    if mask is not None:
        m = mask.to(focal.dtype)
        return (focal * m).sum() / m.sum().clamp(min=1.0)
    return focal.mean()


class LiquidManiaLoss(nn.Module):
    """Combined Stage A (onset/density/SV) + Stage B (masked lane CE) loss."""

    def __init__(self, cfg: TrainConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or TrainConfig()
        class_weights = torch.tensor(
            [self.cfg.empty_class_weight, 1.0, 1.0, 1.0],
            dtype=torch.float32,
        )
        self.register_buffer("class_weights", class_weights, persistent=False)

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        frame_mask = batch["frame_mask"]
        event_mask = batch["event_mask"]
        f_mask_f = frame_mask.to(torch.float32)
        f_denom = f_mask_f.sum().clamp(min=1.0)

        # Stage A losses
        onset_loss = soft_binary_focal_loss(
            outputs["onset_logits"].float(),
            batch["onset_target"].float(),
            mask=frame_mask,
        )
        density_loss = (
            F.smooth_l1_loss(
                outputs["density_pred"].float(),
                batch["density_target"].float(),
                reduction="none",
            )
            * f_mask_f
        ).sum() / f_denom
        sv_loss = (
            F.smooth_l1_loss(
                outputs["sv_pred"].float(),
                batch["sv_target"].float(),
                reduction="none",
            )
            * f_mask_f
        ).sum() / f_denom

        # Stage B lane classification loss (masked by state machine legality & active keycount)
        lane_logits = outputs["lane_logits"].float()  # (B, N, K_max, 4)
        bsz, n_len, max_k, _ = lane_logits.shape
        masked_logits = apply_legality_mask(lane_logits, batch["active_ln_mask"])

        lane_targets = batch["lane_states"]  # (B, N, K_max)
        keycount = batch["keycount"]  # (B,)
        lane_idx = torch.arange(max_k, device=lane_logits.device)[None, None, :]
        valid_lane = (lane_idx < keycount[:, None, None]) & event_mask.unsqueeze(-1)

        flat_logits = masked_logits.view(-1, NUM_STATES)
        flat_targets = lane_targets.view(-1)
        flat_valid = valid_lane.view(-1)

        if flat_valid.any():
            ce_per = F.cross_entropy(
                flat_logits[flat_valid],
                flat_targets[flat_valid],
                weight=self.class_weights.to(flat_logits.device),
                reduction="mean",
            )
        else:
            ce_per = lane_logits.sum() * 0.0

        w = self.cfg.loss_weights
        total = (
            w.onset * onset_loss
            + w.density * density_loss
            + w.sv * sv_loss
            + w.lane * ce_per
        )

        # Non-differentiable diagnostics
        with torch.no_grad():
            preds = masked_logits.argmax(dim=-1)
            acc = (
                (preds[valid_lane] == lane_targets[valid_lane]).float().mean().item()
                if valid_lane.any()
                else 0.0
            )
            hit_pred = (preds == STATE_TAP) | (preds == STATE_LN_HEAD)
            hit_tgt = (lane_targets == STATE_TAP) | (lane_targets == STATE_LN_HEAD)
            pred_chord = (hit_pred & valid_lane).sum(dim=-1).float()
            tgt_chord = (hit_tgt & valid_lane).sum(dim=-1).float()
            chord_err = (
                (pred_chord - tgt_chord).abs()[event_mask].mean().item()
                if event_mask.any()
                else 0.0
            )
            fast_dt = (batch["dt_sec"] < 0.075).unsqueeze(-1)
            if n_len > 1:
                same_jack = (hit_pred[:, 1:] & hit_pred[:, :-1] & fast_dt[:, 1:] & valid_lane[:, 1:]).float().mean().item()
            else:
                same_jack = 0.0

        metrics = {
            "loss_total": float(total.item()),
            "loss_onset": float(onset_loss.item()),
            "loss_density": float(density_loss.item()),
            "loss_sv": float(sv_loss.item()),
            "loss_lane": float(ce_per.item()),
            "lane_acc": acc,
            "chord_mae": chord_err,
            "fast_jack_rate": same_jack,
        }
        return total, metrics
