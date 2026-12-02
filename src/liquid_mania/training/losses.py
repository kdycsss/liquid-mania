"""Multi-task losses (focal, windowed onset density, legality-masked label-smoothed CE) and diagnostics."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import TrainConfig
from ..protocol.schema import NUM_STATES, STATE_LN_HEAD, STATE_TAP
from ..protocol.state_machine import apply_legality_mask, compute_legality_mask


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


def masked_label_smoothed_ce(
    masked_logits: torch.Tensor,
    targets: torch.Tensor,
    legal_mask: torch.Tensor,
    class_weights: torch.Tensor,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Cross-entropy distributing label smoothing strictly across legal state-machine classes."""
    if label_smoothing <= 0.0:
        return F.cross_entropy(masked_logits, targets, weight=class_weights, reduction="mean")

    log_probs = F.log_softmax(masked_logits, dim=-1)
    n_legal = legal_mask.sum(dim=-1, keepdim=True).to(masked_logits.dtype).clamp(min=1.0)
    smooth_val = label_smoothing / n_legal
    smooth_dist = torch.where(legal_mask, smooth_val, torch.zeros_like(smooth_val))
    one_hot = F.one_hot(targets, num_classes=NUM_STATES).to(masked_logits.dtype)
    target_dist = (1.0 - label_smoothing) * one_hot + smooth_dist

    safe_prod = torch.where(legal_mask, target_dist * log_probs, torch.zeros_like(log_probs))
    per_sample = -safe_prod.sum(dim=-1)
    sample_weights = class_weights[targets]
    return (per_sample * sample_weights).sum() / sample_weights.sum().clamp(min=1e-6)


class LiquidManiaLoss(nn.Module):
    """Combined Stage A (onset/count/density/SV) + Stage B (masked smoothed lane CE) loss."""

    def __init__(self, cfg: TrainConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or TrainConfig()
        class_weights = torch.tensor(
            [
                self.cfg.empty_class_weight,
                1.0,
                self.cfg.ln_head_class_weight,
                self.cfg.ln_tail_class_weight,
            ],
            dtype=torch.float32,
        )
        self.register_buffer("class_weights", class_weights, persistent=False)

    def forward_tensors(
        self,
        outputs: dict[str, torch.Tensor],
        batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute total loss and detached 0-d metric tensors without CPU/GPU synchronization."""
        frame_mask = batch["frame_mask"]
        event_mask = batch["event_mask"]
        f_mask_f = frame_mask.to(torch.float32)
        f_denom = f_mask_f.sum().clamp(min=1.0)

        # Stage A frame losses
        onset_logits = outputs["onset_logits"].float()
        onset_target = batch["onset_target"].float()
        onset_loss = soft_binary_focal_loss(
            onset_logits, onset_target, mask=frame_mask, alpha=self.cfg.onset_focal_alpha
        )

        # Stage A 2-second windowed onset density/count alignment
        t_len = onset_logits.shape[1]
        win = min(200, max(1, t_len))
        stride = min(100, win)
        pred_win = F.avg_pool1d((torch.sigmoid(onset_logits) * f_mask_f).unsqueeze(1), kernel_size=win, stride=stride)
        tgt_win = F.avg_pool1d((onset_target * f_mask_f).unsqueeze(1), kernel_size=win, stride=stride)
        onset_count_loss = F.smooth_l1_loss(pred_win, tgt_win, reduction="mean")

        density_loss = (
            F.smooth_l1_loss(
                outputs["density_pred"].float(),
                batch["density_target"].float(),
                reduction="none",
            )
            * f_mask_f
        ).sum() / f_denom
        sv_raw = F.smooth_l1_loss(
            outputs["sv_pred"].float(),
            batch["sv_target"].float(),
            reduction="none",
        )
        if self.cfg.sv_loss_active_only and "sv_active_mask" in batch:
            sv_w = torch.where(
                batch["sv_active_mask"].unsqueeze(-1),
                torch.ones_like(f_mask_f),
                torch.full_like(f_mask_f, 0.1),
            ) * f_mask_f
            sv_loss = (sv_raw * sv_w).sum() / sv_w.sum().clamp(min=1.0)
        else:
            sv_loss = (sv_raw * f_mask_f).sum() / f_denom

        zero_scalar = onset_loss * 0.0
        beat_mask = frame_mask
        if self.cfg.timing_input_dropout_prob > 0.0 and "timing_dropped" in batch:
            beat_mask = frame_mask & batch["timing_dropped"].unsqueeze(-1)

        if "beat_logits" in outputs and "beat_target" in batch and beat_mask.any():
            beat_loss = soft_binary_focal_loss(outputs["beat_logits"].float(), batch["beat_target"].float(), mask=beat_mask)
        else:
            beat_loss = zero_scalar

        if "downbeat_logits" in outputs and "downbeat_target" in batch and beat_mask.any():
            downbeat_loss = soft_binary_focal_loss(
                outputs["downbeat_logits"].float(), batch["downbeat_target"].float(), mask=beat_mask
            )
        else:
            downbeat_loss = zero_scalar

        if "local_diff_pred" in outputs and "local_diff_target" in batch:
            local_diff_loss = (
                F.smooth_l1_loss(
                    outputs["local_diff_pred"].float(),
                    batch["local_diff_target"].float(),
                    reduction="none",
                )
                * f_mask_f
            ).sum() / f_denom
        else:
            local_diff_loss = zero_scalar

        if "sunny_phys_pred" in outputs and "sunny_phys_target" in batch:
            sunny_mask_f = f_mask_f
            if "sunny_phys_valid" in batch:
                sv = batch["sunny_phys_valid"].to(device=f_mask_f.device, dtype=torch.float32)
                if sv.ndim == 1:
                    sv = sv.unsqueeze(-1)
                sunny_mask_f = sunny_mask_f * sv
            sunny_phys_loss = (
                F.smooth_l1_loss(
                    outputs["sunny_phys_pred"].float(),
                    batch["sunny_phys_target"].float(),
                    reduction="none",
                ).mean(dim=-1)
                * sunny_mask_f
            ).sum() / sunny_mask_f.sum().clamp(min=1.0)
        else:
            sunny_phys_loss = zero_scalar

        if "section_energy_pred" in outputs and "section_energy_target" in batch:
            section_energy_loss = (
                F.smooth_l1_loss(
                    outputs["section_energy_pred"].float(),
                    batch["section_energy_target"].float(),
                    reduction="none",
                )
                * f_mask_f
            ).sum() / f_denom
        else:
            section_energy_loss = zero_scalar

        if "section_boundary_logits" in outputs and "section_boundary_target" in batch:
            section_boundary_loss = soft_binary_focal_loss(
                outputs["section_boundary_logits"].float(),
                batch["section_boundary_target"].float(),
                mask=frame_mask,
                alpha=0.75,
            )
        else:
            section_boundary_loss = zero_scalar

        # Stage B lane classification loss (masked by state machine legality & active keycount)
        lane_logits = outputs["lane_logits"].float()
        bsz, n_len, max_k, _ = lane_logits.shape
        masked_logits = apply_legality_mask(lane_logits, batch["active_ln_mask"])
        legal_mask = compute_legality_mask(batch["active_ln_mask"])

        lane_targets = batch["lane_states"]
        keycount = batch["keycount"]
        lane_idx = torch.arange(max_k, device=lane_logits.device)[None, None, :]
        valid_lane = (lane_idx < keycount[:, None, None]) & event_mask.unsqueeze(-1)

        flat_logits = masked_logits.view(-1, NUM_STATES)
        flat_targets = lane_targets.view(-1)
        flat_legal = legal_mask.view(-1, NUM_STATES)
        flat_valid = valid_lane.view(-1)

        if flat_valid.any():
            ce_per = masked_label_smoothed_ce(
                masked_logits=flat_logits[flat_valid],
                targets=flat_targets[flat_valid],
                legal_mask=flat_legal[flat_valid],
                class_weights=self.class_weights.to(flat_logits.device),
                label_smoothing=self.cfg.label_smoothing,
            )
        else:
            ce_per = lane_logits.sum() * 0.0

        tpp_loss = outputs["tpp_nll"].float() if "tpp_nll" in outputs else zero_scalar
        metrical_time_loss = (
            outputs["metrical_time_loss"].float() if "metrical_time_loss" in outputs else zero_scalar
        )
        metrical_slot_acc = (
            outputs["metrical_slot_acc"].detach().float() if "metrical_slot_acc" in outputs else zero_scalar.detach()
        )

        # Differentiable v3 playability losses: anti-bullet, chord-size calibration, hand balance
        w = self.cfg.loss_weights
        need_probs = (w.anti_bullet > 0.0) or (w.chord_size > 0.0) or (w.hand_balance > 0.0)
        if need_probs and event_mask.any():
            lane_probs = F.softmax(masked_logits, dim=-1)  # (B, N, K, 4)
            p_hit = (lane_probs[..., STATE_TAP] + lane_probs[..., STATE_LN_HEAD]) * valid_lane.float()
            hit_tgt_f = ((lane_targets == STATE_TAP) | (lane_targets == STATE_LN_HEAD)) & valid_lane

            # 1. Anti-bullet: penalize predicted <85ms same-lane hits where ground truth is NOT a jack
            if w.anti_bullet > 0.0 and n_len > 1:
                fast_pair = (batch["dt_sec"][:, 1:] < 0.085).unsqueeze(-1)
                prev_hit = hit_tgt_f[:, :-1]
                non_jack_tgt = ~hit_tgt_f[:, 1:]
                bullet_mask = prev_hit & fast_pair & non_jack_tgt & valid_lane[:, 1:]
                if bullet_mask.any():
                    anti_bullet_loss = (p_hit[:, 1:] * bullet_mask.float()).sum() / bullet_mask.float().sum().clamp(min=1.0)
                else:
                    anti_bullet_loss = zero_scalar
            else:
                anti_bullet_loss = zero_scalar

            # 2. Chord-size calibration: align expected simultaneous hits per event with human chord density
            if w.chord_size > 0.0:
                pred_chord_exp = p_hit.sum(dim=-1)
                tgt_chord_cnt = hit_tgt_f.float().sum(dim=-1)
                ev_f = event_mask.float()
                chord_size_loss = (
                    F.smooth_l1_loss(pred_chord_exp, tgt_chord_cnt, reduction="none") * ev_f
                ).sum() / ev_f.sum().clamp(min=1.0)
            else:
                chord_size_loss = zero_scalar

            # 3. Hand balance: match L/R hand hit balance across each chart
            if w.hand_balance > 0.0 and max_k >= 2:
                half_k = (keycount // 2).clamp(min=1)
                left_mask = (lane_idx < half_k[:, None, None]) & valid_lane
                right_mask = (lane_idx >= half_k[:, None, None]) & valid_lane
                p_left = (p_hit * left_mask.float()).sum(dim=(1, 2))
                p_right = (p_hit * right_mask.float()).sum(dim=(1, 2))
                p_tot = (p_left + p_right).clamp(min=1.0)
                pred_imb = (p_left - p_right).abs() / p_tot
                t_left = (hit_tgt_f & left_mask).float().sum(dim=(1, 2))
                t_right = (hit_tgt_f & right_mask).float().sum(dim=(1, 2))
                tgt_imb = (t_left - t_right).abs() / (t_left + t_right).clamp(min=1.0)
                hand_balance_loss = F.relu(pred_imb - tgt_imb.clamp(min=0.015)).mean()
            else:
                hand_balance_loss = zero_scalar
        else:
            anti_bullet_loss = zero_scalar
            chord_size_loss = zero_scalar
            hand_balance_loss = zero_scalar

        if "stem_focus_logits" in outputs and "stem_focus_target" in batch and event_mask.any():
            stem_logits = outputs["stem_focus_logits"].float()
            log_p_stem = F.log_softmax(stem_logits, dim=-1)
            tgt_stem = batch["stem_focus_target"].float().clamp(min=1e-6)
            tgt_stem = tgt_stem / tgt_stem.sum(dim=-1, keepdim=True)
            kl_ev = F.kl_div(log_p_stem, tgt_stem, reduction="none").sum(dim=-1)
            stem_focus_loss = (kl_ev * event_mask.float()).sum() / event_mask.float().sum().clamp(min=1.0)

            if n_len > 1:
                p_stem = F.softmax(stem_logits, dim=-1).clamp(min=1e-6)
                sym_kl = 0.5 * (
                    (p_stem[:, 1:] * (log_p_stem[:, 1:] - log_p_stem[:, :-1])).sum(dim=-1)
                    + (p_stem[:, :-1] * (log_p_stem[:, :-1] - log_p_stem[:, 1:])).sum(dim=-1)
                )
                pair_valid = (event_mask[:, 1:] & event_mask[:, :-1]).float()
                if "section_boundary_target" in batch:
                    f_next = batch["frame_idx"][:, 1:].long().clamp(0, max(0, t_len - 1))
                    bnd_next = torch.gather(batch["section_boundary_target"].float(), 1, f_next)
                    pair_valid = pair_valid * (1.0 - bnd_next).clamp(0.0, 1.0)
                stem_consistency_loss = (sym_kl * pair_valid).sum() / pair_valid.sum().clamp(min=1.0)
            else:
                stem_consistency_loss = zero_scalar
        else:
            stem_focus_loss = zero_scalar
            stem_consistency_loss = zero_scalar

        total = (
            w.onset * onset_loss
            + w.onset_count * onset_count_loss
            + w.density * density_loss
            + w.sv * sv_loss
            + w.beat * beat_loss
            + w.downbeat * downbeat_loss
            + w.local_diff * local_diff_loss
            + w.lane * ce_per
            + w.tpp * tpp_loss
            + w.metrical_time * metrical_time_loss
            + w.sunny_phys * sunny_phys_loss
            + w.anti_bullet * anti_bullet_loss
            + w.chord_size * chord_size_loss
            + w.hand_balance * hand_balance_loss
            + w.section_energy * section_energy_loss
            + w.section_boundary * section_boundary_loss
            + w.stem_focus * stem_focus_loss
            + w.stem_consistency * stem_consistency_loss
        )

        # Non-differentiable diagnostics kept as 0-d tensors to avoid per-step GPU sync stalls
        with torch.no_grad():
            zero_t = torch.zeros((), device=lane_logits.device, dtype=torch.float32)
            preds = masked_logits.argmax(dim=-1)
            acc = (preds[valid_lane] == lane_targets[valid_lane]).float().mean() if valid_lane.any() else zero_t
            hit_pred = (preds == STATE_TAP) | (preds == STATE_LN_HEAD)
            hit_tgt = (lane_targets == STATE_TAP) | (lane_targets == STATE_LN_HEAD)
            pred_chord = (hit_pred & valid_lane).sum(dim=-1).float()
            tgt_chord = (hit_tgt & valid_lane).sum(dim=-1).float()
            chord_err = (pred_chord - tgt_chord).abs()[event_mask].mean() if event_mask.any() else zero_t
            fast_dt = (batch["dt_sec"] < 0.075).unsqueeze(-1)
            if n_len > 1:
                same_jack = (hit_pred[:, 1:] & hit_pred[:, :-1] & fast_dt[:, 1:] & valid_lane[:, 1:]).float().mean()
            else:
                same_jack = zero_t

        tensor_metrics = {
            "loss_total": total.detach(),
            "loss_onset": onset_loss.detach(),
            "loss_onset_count": onset_count_loss.detach(),
            "loss_density": density_loss.detach(),
            "loss_sv": sv_loss.detach(),
            "loss_beat": beat_loss.detach(),
            "loss_downbeat": downbeat_loss.detach(),
            "loss_local_diff": local_diff_loss.detach(),
            "loss_sunny_phys": sunny_phys_loss.detach(),
            "loss_lane": ce_per.detach(),
            "loss_tpp": tpp_loss.detach(),
            "loss_metrical_time": metrical_time_loss.detach(),
            "loss_anti_bullet": anti_bullet_loss.detach(),
            "loss_chord_size": chord_size_loss.detach(),
            "loss_hand_balance": hand_balance_loss.detach(),
            "loss_section_energy": section_energy_loss.detach(),
            "loss_section_boundary": section_boundary_loss.detach(),
            "loss_stem_focus": stem_focus_loss.detach(),
            "loss_stem_consistency": stem_consistency_loss.detach(),
            "lane_acc": acc,
            "metrical_slot_acc": metrical_slot_acc,
            "chord_mae": chord_err,
            "fast_jack_rate": same_jack,
        }
        return total, tensor_metrics

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        total, tensor_metrics = self.forward_tensors(outputs, batch)
        keys = list(tensor_metrics.keys())
        vals = torch.stack([tensor_metrics[k].detach().float() for k in keys]).cpu().tolist()
        metrics = {k: float(v) for k, v in zip(keys, vals)}
        return total, metrics
