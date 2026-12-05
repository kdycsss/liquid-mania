"""Pure 3-Loss Native `.osu` Ground-Truth SFT Objective for Liquid-Mania v4-RC.

Implements ``SPEC-liquid-v4-model.md §5`` (zero heuristic pseudo-label soup, zero ``0/0``,
zero ``log(0)`` NaN on Rice notes):
  1. ``L_time`` (``w_time = 1.0``):
     ``pointer_nll`` masked to ``is_valid_step`` + ``0.1 * huber((t_hat_ms - t_after_ms).float(), 0, delta=2.0)``
     masked strictly to ``is_note_step``.
  2. ``L_note`` (``w_note = 1.0``):
     ``chord_15_ce`` (``is_note_step``, using legality-masked ``logits_chord``)
     + ``0.5 * bce_with_logits(logits_sustain_gate, sustain_gate, pos_weight=4.0)``
       masked strictly to ``is_note_step & is_deco_ln & active_lane``
     + ``0.5 * huber(log(dur_beats_pred), log(clamp(dur_beats, 1.0, 16.0)), delta=0.2)``
       masked strictly to ``is_note_step & is_deco_ln & active_lane & sustain_gate``.
  3. ``L_hitsound`` (``w_hs = 0.3``):
     ``hitsound_8_ce + 0.5 * volume_5_ce`` masked strictly to ``is_note_step & has_nontrivial_hitsounds``.

Zero ``ncps``, ``beat_this``, ``torchaudio``, or legacy ``liquid_mania.{protocol,data,training}`` imports.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import Tensor
import torch.nn.functional as F

from liquid_mania.v4.model.liquid_decoder import (
    LN_DUR_MAX_BEATS,
    LN_DUR_MIN_BEATS,
    N_CHORD_CLASSES,
    chord_class_to_lane_mask,
)


@dataclass(frozen=True)
class V4LossBreakdown:
    """Typed breakdown of the 3-loss native `.osu` SFT objective."""

    total: Tensor
    l_time: Tensor
    l_pointer: Tensor
    l_offset: Tensor
    l_note: Tensor
    l_chord: Tensor
    l_sustain_gate: Tensor
    l_sustain_dur: Tensor
    l_hitsound: Tensor
    l_hs_class: Tensor
    l_volume: Tensor
    offset_mae_ms: Tensor

    def metrics_dict(self) -> dict[str, float]:
        """Return detached scalar floats for logging and validation tracking."""
        return {
            "loss_total": float(self.total.detach().item()),
            "l_time": float(self.l_time.detach().item()),
            "l_pointer": float(self.l_pointer.detach().item()),
            "l_offset": float(self.l_offset.detach().item()),
            "l_note": float(self.l_note.detach().item()),
            "l_chord": float(self.l_chord.detach().item()),
            "l_sustain_gate": float(self.l_sustain_gate.detach().item()),
            "l_sustain_dur": float(self.l_sustain_dur.detach().item()),
            "l_hitsound": float(self.l_hitsound.detach().item()),
            "l_hs_class": float(self.l_hs_class.detach().item()),
            "l_volume": float(self.l_volume.detach().item()),
            "offset_mae_ms": float(self.offset_mae_ms.detach().item()),
        }


def compute_v4_sft_losses(
    outputs: Mapping[str, Tensor],
    batch: Mapping[str, Tensor],
    *,
    w_time: float = 1.0,
    w_note: float = 1.0,
    w_hs: float = 0.3,
    sustain_pos_weight: float = 4.0,
    chord_label_smoothing: float = 0.0,
) -> V4LossBreakdown:
    """Compute exact 3-loss native `.osu` SFT breakdown with clamped masked denominators."""
    smooth_eps = float(chord_label_smoothing)
    if not (0.0 <= smooth_eps < 1.0):
        raise ValueError(f"chord_label_smoothing must be in [0, 1), got {chord_label_smoothing}")

    pointer_nll = outputs["pointer_nll"].float()  # (B, N)
    device = pointer_nll.device
    bsz, n_steps = pointer_nll.shape

    is_valid = outputs["is_valid_step"].to(device=device, dtype=torch.bool)
    is_note = outputs["is_note_step"].to(device=device, dtype=torch.bool)

    valid_f = is_valid.float()
    note_f = is_note.float()
    valid_den = valid_f.sum().clamp_min(1.0)
    note_den = note_f.sum().clamp_min(1.0)

    # ------------------------------------------------------------------
    # 1) L_time: pointer NLL (all valid steps) + 0.1 * Huber offset (notes only)
    # ------------------------------------------------------------------
    l_pointer = (pointer_nll * valid_f).sum() / valid_den

    t_hat_ms = outputs["t_hat_ms"].to(device=device, dtype=torch.float64)
    t_after_ms = batch["t_after_ms"].to(device=device, dtype=torch.float64)
    offset_err = (t_hat_ms - t_after_ms).float()
    offset_huber = F.huber_loss(offset_err, torch.zeros_like(offset_err), reduction="none", delta=2.0)
    l_offset = (offset_huber * note_f).sum() / note_den
    l_time = l_pointer + 0.1 * l_offset

    with torch.no_grad():
        offset_mae_ms = (offset_err.detach().abs() * note_f).sum() / note_den

    # ------------------------------------------------------------------
    # 2) L_note: chord 15-CE + 0.5 * DECO_LN gate BCE + 0.5 * log-dur Huber
    # ------------------------------------------------------------------
    logits_chord = outputs["logits_chord"].float()  # (B, N, 15), legality-masked
    chord_tgt = batch["chord_class"].to(device=device, dtype=torch.long).clamp(0, N_CHORD_CLASSES - 1)
    if n_steps > 0:
        if smooth_eps == 0.0:
            chord_ce_per = F.cross_entropy(
                logits_chord.reshape(-1, N_CHORD_CLASSES),
                chord_tgt.reshape(-1),
                reduction="none",
            ).view(bsz, n_steps)
        else:
            # Smooth strictly over LEGAL classes so masked -1e4/-1e9 illegal classes NEVER inject NaN/inf!
            legal_from_logits = logits_chord > -1e3
            if "legal_chord_mask" in outputs:
                legal_mask = outputs["legal_chord_mask"].to(device=device, dtype=torch.bool) & legal_from_logits
            else:
                legal_mask = legal_from_logits
            has_any_legal = legal_mask.any(dim=-1, keepdim=True)
            legal_mask = torch.where(has_any_legal, legal_mask, torch.ones_like(legal_mask))

            log_probs = F.log_softmax(logits_chord, dim=-1)
            nll_gt = -log_probs.gather(-1, chord_tgt.unsqueeze(-1)).squeeze(-1)
            n_legal = legal_mask.float().sum(dim=-1).clamp_min(1.0)
            smooth_mean = -torch.where(legal_mask, log_probs, torch.zeros_like(log_probs)).sum(dim=-1) / n_legal
            chord_ce_per = (1.0 - smooth_eps) * nll_gt + smooth_eps * smooth_mean
    else:
        chord_ce_per = torch.zeros((bsz, 0), dtype=torch.float32, device=device)
    l_chord = torch.where(is_note, chord_ce_per, torch.zeros_like(chord_ce_per)).sum() / note_den

    sustain_tgt = batch["sustain_gate"].to(device=device, dtype=torch.bool)
    if "active_lanes" in batch:
        active_lanes = batch["active_lanes"].to(device=device, dtype=torch.bool)
    else:
        active_lanes = chord_class_to_lane_mask(chord_tgt)
    active_note_lanes = active_lanes & is_note.unsqueeze(-1)

    if "is_deco_ln" in batch:
        is_deco_ln = batch["is_deco_ln"].to(device=device, dtype=torch.bool).view(bsz, 1, 1)
    else:
        is_deco_ln = sustain_tgt.any(dim=(1, 2)).view(bsz, 1, 1)

    gate_mask = active_note_lanes & is_deco_ln
    gate_f = gate_mask.float()
    logits_sg = outputs["logits_sustain_gate"].float()
    pos_w = torch.tensor(float(sustain_pos_weight), device=device, dtype=torch.float32)
    sg_bce_per = F.binary_cross_entropy_with_logits(
        logits_sg,
        sustain_tgt.float(),
        pos_weight=pos_w,
        reduction="none",
    )
    l_sustain_gate = (sg_bce_per * gate_f).sum() / gate_f.sum().clamp_min(1.0)

    dur_mask = gate_mask & sustain_tgt
    dur_f = dur_mask.float()
    dur_pred = outputs["dur_beats_pred"].float().clamp(LN_DUR_MIN_BEATS, LN_DUR_MAX_BEATS)
    # Clamp target BEFORE log to guarantee ZERO log(0) NaN on Rice notes even in backward!
    dur_gt_safe = batch["dur_beats"].to(device=device, dtype=torch.float32).clamp(
        LN_DUR_MIN_BEATS, LN_DUR_MAX_BEATS
    )
    dur_huber_per = F.huber_loss(
        torch.log(dur_pred),
        torch.log(dur_gt_safe),
        reduction="none",
        delta=0.2,
    )
    l_sustain_dur = (dur_huber_per * dur_f).sum() / dur_f.sum().clamp_min(1.0)
    l_note = l_chord + 0.5 * l_sustain_gate + 0.5 * l_sustain_dur

    # ------------------------------------------------------------------
    # 3) L_hitsound: hitsound 8-CE + 0.5 * volume 5-CE (nontrivial charts only)
    # ------------------------------------------------------------------
    if "has_nontrivial_hitsounds" in batch:
        has_hs = batch["has_nontrivial_hitsounds"].to(device=device, dtype=torch.bool).view(bsz, 1)
    else:
        has_hs = torch.zeros((bsz, 1), dtype=torch.bool, device=device)

    hs_mask = is_note & has_hs
    hs_f = hs_mask.float()
    hs_den = hs_f.sum().clamp_min(1.0)

    logits_hs = outputs["logits_hitsound"].float()  # (B, N, 8)
    logits_vol = outputs["logits_volume"].float()  # (B, N, 5)
    tgt_hs = (
        batch["target_hitsound"].to(device=device, dtype=torch.long).clamp(0, 7)
        if "target_hitsound" in batch
        else torch.zeros((bsz, n_steps), dtype=torch.long, device=device)
    )
    tgt_vol = (
        batch["target_volume"].to(device=device, dtype=torch.long).clamp(0, 4)
        if "target_volume" in batch
        else torch.zeros((bsz, n_steps), dtype=torch.long, device=device)
    )

    if n_steps > 0:
        hs_ce_per = F.cross_entropy(
            logits_hs.reshape(-1, 8),
            tgt_hs.reshape(-1),
            reduction="none",
        ).view(bsz, n_steps)
        vol_ce_per = F.cross_entropy(
            logits_vol.reshape(-1, 5),
            tgt_vol.reshape(-1),
            reduction="none",
        ).view(bsz, n_steps)
    else:
        hs_ce_per = torch.zeros((bsz, 0), dtype=torch.float32, device=device)
        vol_ce_per = torch.zeros((bsz, 0), dtype=torch.float32, device=device)

    l_hs_class = (hs_ce_per * hs_f).sum() / hs_den
    l_volume = (vol_ce_per * hs_f).sum() / hs_den
    l_hitsound = l_hs_class + 0.5 * l_volume

    total = float(w_time) * l_time + float(w_note) * l_note + float(w_hs) * l_hitsound

    return V4LossBreakdown(
        total=total,
        l_time=l_time,
        l_pointer=l_pointer,
        l_offset=l_offset,
        l_note=l_note,
        l_chord=l_chord,
        l_sustain_gate=l_sustain_gate,
        l_sustain_dur=l_sustain_dur,
        l_hitsound=l_hitsound,
        l_hs_class=l_hs_class,
        l_volume=l_volume,
        offset_mae_ms=offset_mae_ms,
    )


__all__ = [
    "V4LossBreakdown",
    "compute_v4_sft_losses",
]
