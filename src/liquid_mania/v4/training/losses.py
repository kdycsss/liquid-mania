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
    STEP_SKIP,
    chord_class_to_lane_mask,
)

DEFAULT_LOOKAHEAD_MAX_DT_MS: float = 350.0
DEFAULT_TRANSIENT_CHORD_MAX_WEIGHT: float = 2.0
_STRUCTURE_DIMS: frozenset[int] = frozenset({232, 233, 366, 441})


@dataclass(frozen=True)
class V4LossBreakdown:
    """Typed breakdown of the 3-loss native `.osu` SFT objective (+ v4.4 lookahead & chord weight telemetry)."""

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
    l_lookahead: Tensor
    chord_weight_mean: Tensor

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
            "l_lookahead": float(self.l_lookahead.detach().item()),
            "chord_weight_mean": float(self.chord_weight_mean.detach().item()),
        }


@torch.no_grad()
def compute_transient_fill_chord_weights(
    batch: Mapping[str, Tensor],
    is_note: Tensor,
    *,
    max_weight: float = DEFAULT_TRANSIENT_CHORD_MAX_WEIGHT,
    consec_max_dt_ms: float = DEFAULT_LOOKAHEAD_MAX_DT_MS,
) -> Tensor:
    """Compute bounded per-step SFT chord importance weights strictly in ``[1.0, max_weight]``.

    Upweights ``chord_ce_per`` (Spec v4.4 §3.3 #3) on note steps where:
      (a) chord size changes sharply on off-beat subdivisions (``.25 / .50 / .75``, fills & syncopation),
      (b) strong drum/melody transient onset coincides with a section/phrase transition, or
      (c) the step immediately precedes/follows a musical brake/stop (``dt > 1.5 * local_q``
          while audio energy drops abruptly).

    Zero GPU->CPU syncs, zero NaN/Inf on degenerate/empty batches, and flat ``4222`` baseline
    stays at ``1.0``.
    """
    max_w = float(max_weight)
    if max_w < 1.0:
        raise ValueError(f"max_weight must be >= 1.0, got {max_weight}")

    device = is_note.device
    bsz, n_steps = is_note.shape
    ones = torch.ones((bsz, n_steps), dtype=torch.float32, device=device)
    if bsz == 0 or n_steps == 0 or max_w <= 1.0 + 1e-8:
        return ones

    note_m = is_note.to(device=device, dtype=torch.bool)
    chord_tgt = batch["chord_class"].to(device=device, dtype=torch.long).clamp(0, N_CHORD_CLASSES - 1)
    chord_size = chord_class_to_lane_mask(chord_tgt).sum(dim=-1).float()
    chord_size = torch.where(note_m, chord_size, torch.zeros_like(chord_size))

    t_after_ms = batch["t_after_ms"].to(device=device, dtype=torch.float64)

    # Shifted prev / next step note masks & inter-step timing
    prev_is_note = torch.zeros_like(note_m)
    next_is_note = torch.zeros_like(note_m)
    prev_size = torch.zeros_like(chord_size)
    dt_prev_ms = torch.zeros((bsz, n_steps), dtype=torch.float32, device=device)
    dt_next_ms = torch.zeros((bsz, n_steps), dtype=torch.float32, device=device)
    if n_steps >= 2:
        prev_is_note[:, 1:] = note_m[:, :-1]
        next_is_note[:, :-1] = note_m[:, 1:]
        prev_size[:, 1:] = chord_size[:, :-1]
        dt_diff = (t_after_ms[:, 1:] - t_after_ms[:, :-1]).float()
        dt_prev_ms[:, 1:] = dt_diff
        dt_next_ms[:, :-1] = dt_diff

    consec_prev = note_m & prev_is_note & (dt_prev_ms >= 0.0) & (dt_prev_ms <= float(consec_max_dt_ms))

    # ------------------------------------------------------------------
    # (a) Off-beat fill & syncopation chord-size change (strictly 0 on flat 4222!)
    # ------------------------------------------------------------------
    boost_a = torch.zeros((bsz, n_steps), dtype=torch.float32, device=device)
    has_beats = "b_after" in batch
    if has_beats:
        b_after = batch["b_after"].to(device=device, dtype=torch.float64)
        sub_frac = b_after - torch.floor(b_after)
        dist_int = torch.minimum(sub_frac, 1.0 - sub_frac)
        is_offbeat = note_m & (dist_int >= 0.12)

        prev_is_offbeat = torch.zeros_like(is_offbeat)
        if n_steps >= 2:
            prev_is_offbeat[:, 1:] = is_offbeat[:, :-1]

        up_jump = torch.where(
            is_offbeat & consec_prev,
            (chord_size - prev_size).clamp_min(0.0),
            torch.zeros_like(chord_size),
        )
        off_to_off_diff = torch.where(
            is_offbeat & prev_is_offbeat & consec_prev,
            (chord_size - prev_size).abs(),
            torch.zeros_like(chord_size),
        )

        two_back_up = torch.zeros_like(chord_size)
        if n_steps >= 3:
            prev2_off = is_offbeat[:, :-2]
            prev2_sz = chord_size[:, :-2]
            consec_2 = consec_prev[:, 2:] & consec_prev[:, 1:-1]
            m_2 = is_offbeat[:, 2:] & prev_is_offbeat[:, 2:] & prev2_off & consec_2
            two_back_up[:, 2:] = torch.where(
                m_2,
                (chord_size[:, 2:] - prev2_sz).clamp_min(0.0),
                torch.zeros_like(prev2_sz),
            )

        beat_change = torch.zeros_like(chord_size)
        if n_steps >= 5:
            db4 = (b_after[:, 4:] - b_after[:, :-4]).float()
            same_sub_1beat = is_offbeat[:, 4:] & is_offbeat[:, :-4] & ((db4 - 1.0).abs() <= 0.12)
            beat_change[:, 4:] = torch.where(
                same_sub_1beat,
                (chord_size[:, 4:] - chord_size[:, :-4]).abs(),
                torch.zeros_like(db4),
            )

        boost_a = (
            0.35 * up_jump + 0.25 * off_to_off_diff + 0.30 * two_back_up + 0.20 * beat_change
        ).clamp(0.0, 0.85)

    # ------------------------------------------------------------------
    # Acoustic anchor lookup (shared by signals (b) and (c))
    # ------------------------------------------------------------------
    has_audio = (
        "acoustic_u" in batch
        and "k_anchor" in batch
        and batch["acoustic_u"].ndim == 3
        and batch["acoustic_u"].shape[1] > 0
    )
    u_anc: Tensor | None = None
    energy_seq: Tensor | None = None
    k_clamped: Tensor | None = None
    enc_l = 0
    ac_dim = 0
    if has_audio:
        ac_u = batch["acoustic_u"].to(device=device, dtype=torch.float32)
        enc_l = int(ac_u.shape[1])
        ac_dim = int(ac_u.shape[2])
        k_clamped = batch["k_anchor"].to(device=device, dtype=torch.long).clamp(0, enc_l - 1)
        idx_u = k_clamped.unsqueeze(-1).expand(bsz, n_steps, ac_dim)
        u_anc = ac_u.gather(1, idx_u)
        e_ch = min(64, ac_dim)
        energy_seq = ac_u[..., :e_ch].mean(dim=-1)  # (B, L)

    # ------------------------------------------------------------------
    # (b) Strong drum/melody transient onset coinciding with section/phrase transition
    # ------------------------------------------------------------------
    trans_score = torch.zeros((bsz, n_steps), dtype=torch.float32, device=device)
    if "bar_boundary" in batch and "v_nov_crossed" in batch:
        bb = batch["bar_boundary"].to(device=device, dtype=torch.float32)
        vnov = batch["v_nov_crossed"].to(device=device, dtype=torch.float32)
        ssm_trans = (bb > 0.5).float() * ((vnov - 0.5) / 1.5).clamp(0.0, 1.0)
        trans_score = torch.maximum(trans_score, ssm_trans)
    if "step_section_ids" in batch and n_steps >= 2:
        sec_ids = batch["step_section_ids"].to(device=device, dtype=torch.long)
        sec_chg = torch.zeros((bsz, n_steps), dtype=torch.float32, device=device)
        sec_chg[:, 1:] = (sec_ids[:, 1:] != sec_ids[:, :-1]).any(dim=-1).float()
        trans_score = torch.maximum(trans_score, sec_chg)
    if u_anc is not None and ac_dim in _STRUCTURE_DIMS:
        sf_tail = u_anc[..., -12:]
        sf_bprob = sf_tail[..., 8].clamp(0.0, 1.0)
        sf_in = (sf_tail[..., 10] > 0.78).float() * 0.85
        sf_out = (sf_tail[..., 11] > 0.78).float() * 0.85
        sf_trans = torch.maximum(sf_bprob, torch.maximum(sf_in, sf_out))
        trans_score = torch.maximum(trans_score, sf_trans)

    onset_score = torch.zeros((bsz, n_steps), dtype=torch.float32, device=device)
    if u_anc is not None:
        if ac_dim >= 429:
            drum_3b = torch.maximum(
                u_anc[..., 419],
                torch.maximum(u_anc[..., 421], u_anc[..., 423]),
            )
            drum_s = u_anc[..., 248:264].amax(dim=-1)
            mel_s = u_anc[..., 392:408].amax(dim=-1)
            mix_s = u_anc[..., 128:192].amax(dim=-1)
            raw_tr = torch.maximum(
                drum_3b,
                torch.maximum(0.75 * drum_s, torch.maximum(0.75 * mel_s, 0.55 * mix_s)),
            )
        elif ac_dim >= 192:
            raw_tr = u_anc[..., 128:192].amax(dim=-1)
        else:
            raw_tr = u_anc.amax(dim=-1)
        onset_score = ((raw_tr - 0.8) / 2.2).clamp(0.0, 1.0)

    boost_b = 0.65 * trans_score.clamp(0.0, 1.0) * onset_score

    # ------------------------------------------------------------------
    # (c) Step immediately preceding/following a musical brake/stop
    #     (dt > 1.5 * local_q while audio energy drops abruptly)
    # ------------------------------------------------------------------
    boost_c = torch.zeros((bsz, n_steps), dtype=torch.float32, device=device)
    if energy_seq is not None and k_clamped is not None and enc_l > 0:
        local_q_ms = torch.full((bsz, n_steps), 100.0, dtype=torch.float32, device=device)
        if has_beats and n_steps >= 2:
            b_after = batch["b_after"].to(device=device, dtype=torch.float64)
            db_pair = (b_after[:, 1:] - b_after[:, :-1]).float()
            dt_pair = (t_after_ms[:, 1:] - t_after_ms[:, :-1]).float()
            valid_q = note_m[:, 1:] & note_m[:, :-1] & (db_pair > 1e-3) & (dt_pair > 1.0)
            q_pair = (0.25 * dt_pair / db_pair.clamp_min(1e-3)).clamp(25.0, 400.0)
            vq_f = valid_q.float()
            q_row_mean = (q_pair * vq_f).sum(dim=-1, keepdim=True) / vq_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
            q_row_fb = torch.where(vq_f.sum(dim=-1, keepdim=True) > 0.0, q_row_mean, torch.full_like(q_row_mean, 100.0))
            local_q_ms = q_row_fb.expand(bsz, n_steps).clone()
            local_q_ms[:, 1:] = torch.where(valid_q, q_pair, local_q_ms[:, 1:])
        elif n_steps >= 2:
            valid_dt = note_m[:, 1:] & note_m[:, :-1] & (dt_prev_ms[:, 1:] > 1.0)
            vd_f = valid_dt.float()
            dt_clamped = dt_prev_ms[:, 1:].clamp(25.0, 400.0)
            q_row_mean = (dt_clamped * vd_f).sum(dim=-1, keepdim=True) / vd_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
            q_row_fb = torch.where(vd_f.sum(dim=-1, keepdim=True) > 0.0, q_row_mean, torch.full_like(q_row_mean, 100.0))
            local_q_ms = q_row_fb.expand(bsz, n_steps)

        prev_is_skip = torch.zeros_like(note_m)
        next_is_skip = torch.zeros_like(note_m)
        if "step_type" in batch and n_steps >= 2:
            st = batch["step_type"].to(device=device, dtype=torch.long)
            prev_is_skip[:, 1:] = st[:, :-1] == STEP_SKIP
            next_is_skip[:, :-1] = st[:, 1:] == STEP_SKIP

        long_gap_after = note_m & ((next_is_note & (dt_next_ms > 1.5 * local_q_ms)) | next_is_skip)
        long_gap_before = note_m & ((prev_is_note & (dt_prev_ms > 1.5 * local_q_ms)) | prev_is_skip)

        e_cur = energy_seq.gather(1, k_clamped)
        k_prev = k_clamped.clone()
        k_next = k_clamped.clone()
        e_prev = e_cur.clone()
        if n_steps >= 2:
            k_prev[:, 1:] = k_clamped[:, :-1]
            k_next[:, :-1] = k_clamped[:, 1:]
            e_prev[:, 1:] = e_cur[:, :-1]

        k_mid_after = torch.where(
            next_is_note,
            ((k_clamped + k_next) // 2).clamp(0, enc_l - 1),
            (k_clamped + 5).clamp(0, enc_l - 1),
        )
        k_p5 = torch.where(
            next_is_note,
            torch.minimum(k_clamped + 5, k_next).clamp(0, enc_l - 1),
            (k_clamped + 5).clamp(0, enc_l - 1),
        )
        e_gap_after = torch.minimum(energy_seq.gather(1, k_mid_after), energy_seq.gather(1, k_p5))
        brake_after = ((e_cur - e_gap_after - 0.35) / 1.0).clamp(0.0, 1.0) * long_gap_after.float()

        k_mid_before = torch.where(
            prev_is_note,
            ((k_prev + k_clamped) // 2).clamp(0, enc_l - 1),
            (k_clamped - 5).clamp(0, enc_l - 1),
        )
        k_m5 = torch.where(
            prev_is_note,
            torch.maximum(k_clamped - 5, k_prev).clamp(0, enc_l - 1),
            (k_clamped - 5).clamp(0, enc_l - 1),
        )
        e_gap_before = torch.minimum(energy_seq.gather(1, k_mid_before), energy_seq.gather(1, k_m5))
        drop_before = torch.maximum(e_cur - e_gap_before, e_prev - e_gap_before)
        brake_before = ((drop_before - 0.35) / 1.0).clamp(0.0, 1.0) * long_gap_before.float()

        boost_c = 0.80 * torch.maximum(brake_after, brake_before)

    w_raw = (1.0 + boost_a + boost_b + boost_c).clamp(1.0, max_w)
    w_safe = torch.nan_to_num(w_raw, nan=1.0, posinf=max_w, neginf=1.0).clamp(1.0, max_w)
    return torch.where(note_m, w_safe, ones)


def compute_lookahead_horizon_loss(
    aux_future_size_logits: Tensor,
    chord_tgt: Tensor,
    is_note: Tensor,
    t_after_ms: Tensor,
    *,
    max_dt_ms: float = DEFAULT_LOOKAHEAD_MAX_DT_MS,
) -> Tensor:
    """Compute masked 2-step lookahead CE predicting ``chord_size(t+1)`` & ``chord_size(t+2)`` in ``{1..4}``.

    Strictly masks steps whose next 1-step (or 2-step consecutive) inter-note delta exceeds
    ``max_dt_ms`` (default ``350.0 ms``), sequence ends, skips/EOS, and padding.
    """
    logits = aux_future_size_logits.float()
    if logits.ndim != 4 or logits.shape[2] != 2 or logits.shape[3] != 4:
        raise ValueError(
            f"Expected aux_future_size_logits shape (B, N, 2, 4), got {tuple(logits.shape)}"
        )
    device = logits.device
    bsz, n_steps = logits.shape[0], logits.shape[1]
    if bsz == 0 or n_steps < 2:
        return logits.sum() * 0.0

    note_m = is_note.to(device=device, dtype=torch.bool)
    t_ms = t_after_ms.to(device=device, dtype=torch.float64)
    size_tgt = (chord_class_to_lane_mask(chord_tgt).sum(dim=-1) - 1).clamp(0, 3).long()
    max_dt = float(max_dt_ms)

    dt1 = t_ms[:, 1:] - t_ms[:, :-1]
    m1 = note_m[:, :-1] & note_m[:, 1:] & (dt1 >= 0.0) & (dt1 <= max_dt)
    ce1 = F.cross_entropy(
        logits[:, :-1, 0, :].reshape(-1, 4),
        size_tgt[:, 1:].reshape(-1),
        reduction="none",
    ).view(bsz, n_steps - 1)
    m1_f = m1.float()
    loss_sum = torch.where(m1, ce1, torch.zeros_like(ce1)).sum()
    valid_cnt = m1_f.sum()

    if n_steps >= 3:
        dt_a = dt1[:, :-1]
        dt_b = dt1[:, 1:]
        m2 = (
            note_m[:, :-2]
            & note_m[:, 1:-1]
            & note_m[:, 2:]
            & (dt_a >= 0.0)
            & (dt_a <= max_dt)
            & (dt_b >= 0.0)
            & (dt_b <= max_dt)
        )
        ce2 = F.cross_entropy(
            logits[:, :-2, 1, :].reshape(-1, 4),
            size_tgt[:, 2:].reshape(-1),
            reduction="none",
        ).view(bsz, n_steps - 2)
        m2_f = m2.float()
        loss_sum = loss_sum + torch.where(m2, ce2, torch.zeros_like(ce2)).sum()
        valid_cnt = valid_cnt + m2_f.sum()

    return loss_sum / valid_cnt.clamp_min(1.0)


def compute_v4_sft_losses(
    outputs: Mapping[str, Tensor],
    batch: Mapping[str, Tensor],
    *,
    w_time: float = 1.0,
    w_note: float = 1.0,
    w_hs: float = 0.3,
    sustain_pos_weight: float = 4.0,
    chord_label_smoothing: float = 0.0,
    w_lookahead: float = 0.0,
    lookahead_max_dt_ms: float = DEFAULT_LOOKAHEAD_MAX_DT_MS,
    use_transient_chord_weighting: bool = False,
    transient_chord_max_weight: float = DEFAULT_TRANSIENT_CHORD_MAX_WEIGHT,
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

    if use_transient_chord_weighting:
        chord_weights = compute_transient_fill_chord_weights(
            batch,
            is_note,
            max_weight=transient_chord_max_weight,
            consec_max_dt_ms=lookahead_max_dt_ms,
        )
        w_note_f = torch.where(is_note, chord_weights, torch.zeros_like(chord_weights))
        w_den = w_note_f.sum().clamp_min(1.0)
        l_chord = torch.where(is_note, chord_ce_per * chord_weights, torch.zeros_like(chord_ce_per)).sum() / w_den
        with torch.no_grad():
            chord_weight_mean = torch.where(
                note_f.sum() > 0.0,
                w_note_f.sum() / note_den,
                torch.ones((), dtype=torch.float32, device=device),
            )
    else:
        l_chord = torch.where(is_note, chord_ce_per, torch.zeros_like(chord_ce_per)).sum() / note_den
        chord_weight_mean = torch.ones((), dtype=torch.float32, device=device)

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

    # ------------------------------------------------------------------
    # 4) v4.4 2-Step Lookahead Auxiliary Horizon Loss (optional)
    # ------------------------------------------------------------------
    w_la = float(w_lookahead)
    if w_la < 0.0:
        raise ValueError(f"w_lookahead must be >= 0.0, got {w_lookahead}")
    if w_la > 0.0 and "aux_future_size_logits" in outputs and outputs["aux_future_size_logits"] is not None:
        l_lookahead = compute_lookahead_horizon_loss(
            outputs["aux_future_size_logits"],
            chord_tgt,
            is_note,
            t_after_ms,
            max_dt_ms=lookahead_max_dt_ms,
        )
    else:
        l_lookahead = torch.zeros((), dtype=torch.float32, device=device)

    total = float(w_time) * l_time + float(w_note) * l_note + float(w_hs) * l_hitsound + w_la * l_lookahead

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
        l_lookahead=l_lookahead,
        chord_weight_mean=chord_weight_mean,
    )


__all__ = [
    "DEFAULT_LOOKAHEAD_MAX_DT_MS",
    "DEFAULT_TRANSIENT_CHORD_MAX_WEIGHT",
    "V4LossBreakdown",
    "compute_lookahead_horizon_loss",
    "compute_transient_fill_chord_weights",
    "compute_v4_sft_losses",
]
