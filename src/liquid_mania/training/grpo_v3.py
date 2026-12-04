"""Stage 3 Critic-Free GRPO Alignment for Liquid-Mania v3.

Follows ChartGenEval (arXiv:2607.12857, Fig. 3) anti-reward-hacking principles:
  - STRICTLY EXCLUDES raw LM perplexity and raw self-similarity from rewards (prevents
    template memorization and loop collapse).
  - Optimizes strictly first-principles Sunny Rebirth physics + ChartGenEval middle-80%
    human typicality bands (4-gram entropy/repetition, Reciprocity, Interlude Variety),
    non-jack <85ms bullet avoidance, L/R hand balance, and Run-Head Onset Support,
    regularized by token-level KL divergence against the frozen Stage 2 reference policy.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import copy
import math
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from ..protocol.events import _compute_beat_targets, compute_metrical_phase_features, compute_physiological_features
from ..protocol.schema import STATE_EMPTY, STATE_LN_HEAD, STATE_LN_TAIL, STATE_TAP, TimingPoint
from ..protocol.state_machine import apply_legality_mask
from ..protocol.sunny_rebirth import compute_sunny_from_events
from ..protocol.timing import compute_dt_beats


def typicality_band_score(value: float, p10: float, p90: float) -> float:
    """ChartGenEval Eq. (1): s(x) = 1 / (1 + d(x)^2) relative to human 10th-90th band."""
    width = max(1e-4, float(p90) - float(p10))
    if p10 <= value <= p90:
        return 1.0
    if value < p10:
        d = (p10 - value) / width
    else:
        d = (value - p90) / width
    return 1.0 / (1.0 + d * d)


def compute_playability_reward(
    timestamps_ms: np.ndarray,
    lane_states: np.ndarray,
    *,
    target_sunny_sr: float | None = None,
    target_ln_ratio: float | None = None,
    target_is_jack: bool = False,
    target_mode: str | None = None,
    target_skill_10d: Mapping[str, float] | None = None,
    target_sections: Sequence[tuple[float, float, float]] | None = None,
    onset_flux_100hz: np.ndarray | None = None,
    dominant_bpm: float = 140.0,
    human_band: Mapping[str, Mapping[str, float]] | None = None,
    keycount: int = 4,
) -> tuple[float, dict[str, float]]:
    """Compute anti-hack composite playability reward in [-2, +2] from first principles."""
    ts = np.asarray(timestamps_ms, dtype=np.float64)
    ls = np.asarray(lane_states, dtype=np.int64)
    if ts.size < 16 or ls.size == 0:
        return -1.5, {"empty_penalty": -1.5}

    # 1. First-principles Sunny Rebirth physics & Interlude Variety
    sunny = compute_sunny_from_events(ts, ls, keycount=keycount, od=8.0, with_interlude=True)
    if sunny.total_notes < 16:
        return -1.5, {"empty_penalty": -1.5}

    parts: dict[str, float] = {}

    # 1a. Target Sunny SR alignment
    if target_sunny_sr is not None and target_sunny_sr > 0.5:
        sr_err = abs(sunny.star_rating - float(target_sunny_sr))
        parts["r_sunny_sr"] = float(math.exp(-((sr_err / 0.65) ** 2)))
    else:
        parts["r_sunny_sr"] = 0.5

    # 1b. Target LN ratio alignment
    if target_ln_ratio is not None:
        lr_err = abs(sunny.ln_ratio - float(target_ln_ratio))
        parts["r_ln_ratio"] = float(math.exp(-((lr_err / 0.15) ** 2)))
    else:
        parts["r_ln_ratio"] = 0.5

    # 2. Hard feasibility penalties (BPM-aware non-jack bullets, micro-LN <40ms, loop collapse)
    quarter_ms = 60000.0 / max(40.0, float(dominant_bpm)) / 4.0
    eff_bullet_ms = min(85.0, max(58.0, 0.90 * quarter_ms))
    hits = (ls == STATE_TAP) | (ls == STATE_LN_HEAD)
    last_hit = [-1e9] * keycount
    open_ln = [-1.0] * keycount
    bullets = 0
    total_hits = 0
    micro_lns = 0
    total_lns = 0
    l_hits = 0
    r_hits = 0
    row_masks: list[int] = []
    row_times: list[float] = []

    for i in range(ts.size):
        t = float(ts[i])
        mask = 0
        for k in range(keycount):
            st = int(ls[i, k])
            if st == STATE_TAP or st == STATE_LN_HEAD:
                mask |= (1 << k)
                total_hits += 1
                if k < keycount // 2:
                    l_hits += 1
                else:
                    r_hits += 1
                if (t - last_hit[k]) < eff_bullet_ms:
                    bullets += 1
                last_hit[k] = t
                if st == STATE_LN_HEAD:
                    open_ln[k] = t
            elif st == STATE_LN_TAIL and open_ln[k] >= 0.0:
                total_lns += 1
                if (t - open_ln[k]) < 40.0:
                    micro_lns += 1
                open_ln[k] = -1.0
        if mask > 0:
            row_masks.append(mask)
            row_times.append(t)

    bullet_rate = bullets / float(max(1, total_hits))
    bullet_tol = 0.08 if target_is_jack else (0.012 if float(dominant_bpm) >= 185.0 else 0.005)
    parts["p_bullet"] = -2.0 * max(0.0, bullet_rate - bullet_tol)

    micro_ln_rate = micro_lns / float(max(1, total_lns)) if total_lns > 0 else 0.0
    parts["p_micro_ln"] = -1.5 * max(0.0, micro_ln_rate - 0.01)

    hand_imb = abs(l_hits - r_hits) / float(max(1, total_hits))
    parts["r_hand_bal"] = float(math.exp(-((max(0.0, hand_imb - 0.015) / 0.04) ** 2)))

    # 3. Anti-Loop-Collapse check (ICMR 2026: L=16, R=4 consecutive repeats)
    loop_collapse = 0.0
    if len(row_masks) >= 64:
        for L in (8, 12, 16):
            streak = 0
            for i in range(L, len(row_masks) - L + 1, L):
                if row_masks[i : i + L] == row_masks[i - L : i]:
                    streak += 1
                    if streak >= 3:
                        loop_collapse = 1.0
                        break
                else:
                    streak = 0
            if loop_collapse > 0:
                break
    parts["p_loop_collapse"] = -1.5 * loop_collapse

    # 4. ChartGenEval 4-gram 10-90% typicality band (NOT raw perplexity / NOT raw self-similarity!)
    band = human_band or {}
    if len(row_masks) >= 8:
        grams = [tuple(row_masks[i : i + 4]) for i in range(len(row_masks) - 3)]
        cnt = Counter(grams)
        probs = np.array([c / float(len(grams)) for c in cnt.values()], dtype=np.float64)
        ent = float(-np.sum(probs * np.log2(np.maximum(probs, 1e-12))))
        b_ent = band.get("gram4_entropy", {"p10": 4.2, "p90": 7.8})
        parts["r_gram4_band"] = typicality_band_score(ent, b_ent["p10"], b_ent["p90"])
    else:
        parts["r_gram4_band"] = 0.3

    # 5. Interlude Variety typicality band
    var_v = sunny.interlude.mean_variety if sunny.interlude is not None else 0.0
    b_var = band.get("interlude_variety", {"p10": 2.5, "p90": 9.0})
    parts["r_variety_band"] = typicality_band_score(var_v, b_var["p10"], b_var["p90"])

    # 6. Reciprocity (non-adjacent 2-bar motif return within human typicality band)
    bar2_ms = 8.0 * (60000.0 / max(40.0, float(dominant_bpm)))
    reciprocity = 0.0
    if len(row_masks) >= 32 and bar2_ms > 500.0:
        t0 = row_times[0]
        phrases: dict[int, set[tuple[int, ...]]] = defaultdict(set)
        for i in range(len(row_masks) - 3):
            phrases[int((row_times[i] - t0) // bar2_ms)].add(tuple(row_masks[i : i + 4]))
        p_keys = sorted(k for k, s in phrases.items() if len(s) >= 4)
        bests = []
        for ka in p_keys:
            sa = phrases[ka]
            best = 0.0
            for kb in p_keys:
                if abs(ka - kb) < 2:
                    continue
                sb = phrases[kb]
                inter = len(sa & sb)
                if inter > 0:
                    j = inter / float(len(sa | sb))
                    if j > best:
                        best = j
            bests.append(best)
        reciprocity = float(np.mean(bests)) if bests else 0.0
    b_rec = band.get("reciprocity", {"p10": 0.05, "p90": 0.45})
    parts["r_reciprocity"] = typicality_band_score(reciprocity, b_rec["p10"], b_rec["p90"])

    # 7. Run-Head Onset Support (optional audio flux alignment at phrase starts)
    if onset_flux_100hz is not None and len(onset_flux_100hz) > 10 and len(row_times) >= 4:
        flux = np.asarray(onset_flux_100hz, dtype=np.float32)
        f_mean = float(np.mean(flux))
        f_std = max(1e-4, float(np.std(flux)))
        # Run heads: rows preceded by gap >= 180ms
        head_z = []
        for i, rt in enumerate(row_times):
            if i == 0 or (rt - row_times[i - 1]) >= 180.0:
                fi = min(len(flux) - 1, max(0, int(round(rt / 10.0))))
                lo = max(0, fi - 2)
                hi = min(len(flux), fi + 3)
                peak = float(np.max(flux[lo:hi]))
                head_z.append((peak - f_mean) / f_std)
        if head_z:
            mean_z = float(np.mean(head_z))
            parts["r_run_head_onset"] = float(1.0 / (1.0 + math.exp(-1.5 * mean_z)))
        else:
            parts["r_run_head_onset"] = 0.5
    else:
        parts["r_run_head_onset"] = 0.5

    # 8. Optional Style / Mode adherence & Section Pacing adherence (for Best-of-N reranking)
    r_style: float | None = None
    style_scores: list[float] = []
    if target_mode:
        mt = target_mode.strip().upper()
        # Measure real simultaneous tap+LN rows for HB verification
        tap_mask = ls == STATE_TAP
        head_mask = ls == STATE_LN_HEAD
        hit_rows = (tap_mask | head_mask).any(axis=1)
        hb_rows = tap_mask.any(axis=1) & head_mask.any(axis=1)
        hb_row_ratio = float(hb_rows.sum()) / float(max(1, int(hit_rows.sum())))
        if mt == "RC":
            style_scores.append(1.0 if sunny.ln_ratio <= 0.12 else math.exp(-(((sunny.ln_ratio - 0.12) / 0.15) ** 2)))
        elif mt == "LN":
            style_scores.append(1.0 if sunny.ln_ratio >= 0.85 else math.exp(-(((0.85 - sunny.ln_ratio) / 0.20) ** 2)))
        elif mt == "HB":
            in_hb_lr = 1.0 if 0.16 <= sunny.ln_ratio <= 0.85 else math.exp(-((min(abs(sunny.ln_ratio - 0.16), abs(sunny.ln_ratio - 0.85)) / 0.15) ** 2))
            has_hb_mix = min(1.0, hb_row_ratio / 0.08)
            style_scores.append(0.65 * in_hb_lr + 0.35 * has_hb_mix)

    if target_skill_10d:
        j_v = float(sunny.p90_j)
        x_v = float(sunny.p90_x)
        r_v = float(sunny.p90_r)
        a_v = float(sunny.mean_a)
        if float(target_skill_10d.get("rc_jack", 0.0)) >= 0.35:
            # Reward strong J relative to X
            style_scores.append(float(1.0 / (1.0 + math.exp(-0.25 * (j_v / max(1.0, x_v) - 2.6)))))
        if float(target_skill_10d.get("rc_speed", 0.0)) + float(target_skill_10d.get("rc_stamina", 0.0)) >= 0.45:
            style_scores.append(float(1.0 / (1.0 + math.exp(-0.4 * (x_v - 4.5)))))
        if float(target_skill_10d.get("rc_tech", 0.0)) >= 0.35:
            # Sunny Rebirth: higher A_bar (0.95..1.00) = technical/irregular (uniform streams get nerfed)
            style_scores.append(typicality_band_score(a_v, 0.95, 1.00))
        if sum(float(target_skill_10d.get(k, 0.0)) for k in ("ln_release", "ln_wall", "ln_inverse")) >= 0.35:
            style_scores.append(float(1.0 / (1.0 + math.exp(-0.8 * (r_v - 2.2)))))
    if style_scores:
        r_style = float(np.mean(style_scores))
        parts["r_style"] = r_style

    r_sec_pacing: float | None = None
    if target_sections:
        s_curve = sunny.to_2s_curve(window_sec=2.0, normalized=False)
        if s_curve.size > 0 and s_curve.shape[0] >= 2:
            d_curve = s_curve[:, 6]
            sec_errs: list[float] = []
            for t0_s, t1_s, tgt_sr in target_sections:
                if tgt_sr is None or tgt_sr <= 0.5 or t1_s <= t0_s:
                    continue
                i0 = max(0, int(math.floor(float(t0_s) / 2.0)))
                i1 = min(len(d_curve), int(math.ceil(float(t1_s) / 2.0)))
                if i1 > i0:
                    sec_d = float(np.percentile(d_curve[i0:i1], 80))
                    # Sunny D_local correlates roughly linearly with Sunny SR (~1.0x)
                    sec_errs.append(float(math.exp(-((abs(sec_d - float(tgt_sr)) / 1.4) ** 2))))
            if sec_errs:
                r_sec_pacing = float(np.mean(sec_errs))
                parts["r_section_pacing"] = r_sec_pacing

    base_pos = (
        0.25 * parts["r_sunny_sr"]
        + 0.15 * parts["r_ln_ratio"]
        + 0.15 * parts["r_hand_bal"]
        + 0.15 * parts["r_gram4_band"]
        + 0.10 * parts["r_variety_band"]
        + 0.10 * parts["r_reciprocity"]
        + 0.10 * parts["r_run_head_onset"]
    )
    extra_w = 0.0
    extra_sum = 0.0
    if r_style is not None:
        extra_w += 0.16
        extra_sum += 0.16 * r_style
    if r_sec_pacing is not None:
        extra_w += 0.12
        extra_sum += 0.12 * r_sec_pacing
    pos_total = (base_pos + extra_sum) / (1.0 + extra_w)

    reward = (
        pos_total
        + parts["p_bullet"]
        + parts["p_micro_ln"]
        + parts["p_loop_collapse"]
    )
    return float(reward), parts


def _compute_ln_held_from_events(
    timestamps_ms: np.ndarray,
    lane_states: np.ndarray,
    max_dt_sec: float = 4.0,
) -> np.ndarray:
    """Compute per-event `(N, K)` LN hold durations (sec) matching `beatmap_to_events`."""
    n_ev, k = lane_states.shape
    held = np.zeros((n_ev, k), dtype=np.float32)
    holding = np.zeros(k, dtype=bool)
    start_ms = np.zeros(k, dtype=np.float64)
    for i in range(n_ev):
        t_cur = float(timestamps_ms[i])
        for lane in range(k):
            if holding[lane]:
                held[i, lane] = min(max_dt_sec, max(0.0, (t_cur - start_ms[lane]) / 1000.0))
        for lane in range(k):
            act = int(lane_states[i, lane])
            if act == STATE_LN_HEAD:
                holding[lane] = True
                start_ms[lane] = t_cur
            elif act == STATE_LN_TAIL:
                holding[lane] = False
                start_ms[lane] = 0.0
    return held


def _build_timing_in_from_tps(
    tps: list[TimingPoint] | None,
    t_len: int,
    t_dim: int,
    fps: float,
    device: torch.device,
) -> torch.Tensor:
    """Build `(1, T, t_dim)` timing input tensor matching `HybridLiquidManiaNet.generate_from_features`."""
    if not tps:
        return torch.zeros(1, t_len, t_dim, device=device, dtype=torch.float32)
    if t_dim >= 12:
        ti = compute_metrical_phase_features(tps, t_len, fps).to(device=device, dtype=torch.float32)
        if t_dim > 12:
            ti = torch.cat([ti, torch.zeros(t_len, t_dim - 12, device=device, dtype=torch.float32)], dim=-1)
    else:
        b_t, db_t = _compute_beat_targets(tps, t_len, fps)
        ti = torch.stack([b_t, db_t, torch.ones_like(b_t)], dim=-1).to(device=device, dtype=torch.float32)
    return ti.unsqueeze(0)


def _forward_lane_logits_only(
    model: torch.nn.Module,
    *,
    audio_feat: torch.Tensor,
    frame_mask: torch.Tensor,
    cond_vec: torch.Tensor,
    keycount: torch.Tensor,
    frame_idx: torch.Tensor,
    dt_sec: torch.Tensor,
    dt_beats: torch.Tensor,
    lane_states: torch.Tensor,
    active_ln_mask: torch.Tensor,
    ln_held_sec: torch.Tensor,
    event_mask: torch.Tensor,
    event_time_sec: torch.Tensor,
    timing_in: torch.Tensor | None,
    phys_feat: torch.Tensor | None,
) -> torch.Tensor:
    """Run Stage A + Stage B decoder returning only `lane_logits` (skipping unused metrical/Hawkes loss graph)."""
    if (
        hasattr(model, "cond_encoder")
        and hasattr(model, "encoder")
        and hasattr(model, "onset_head")
        and hasattr(model, "decoder")
        and hasattr(model.decoder, "forward_train")
    ):
        cond_emb = model.cond_encoder(cond_vec, keycount)
        enc_out = model.encoder(audio_feat, cond_emb, frame_mask=frame_mask, timing_in=timing_in)
        stage_a = model.onset_head(enc_out, cond_emb)
        section_ctx = model._build_section_ctx(stage_a) if hasattr(model, "_build_section_ctx") else None
        lane_logits = model.decoder.forward_train(
            enc_out=enc_out,
            cond_emb=cond_emb,
            keycount=keycount,
            frame_idx=frame_idx,
            dt_sec=dt_sec,
            dt_beats=dt_beats,
            lane_states=lane_states,
            active_ln_mask=active_ln_mask,
            ln_held_sec=ln_held_sec,
            event_mask=event_mask,
            event_time_sec=event_time_sec,
            section_ctx=section_ctx,
            phys_feat=phys_feat,
            return_aux=False,
        )
        return lane_logits[0] if isinstance(lane_logits, tuple) else lane_logits

    out = model(
        audio_feat=audio_feat,
        frame_mask=frame_mask,
        cond_vec=cond_vec,
        keycount=keycount,
        frame_idx=frame_idx,
        dt_sec=dt_sec,
        dt_beats=dt_beats,
        lane_states=lane_states,
        active_ln_mask=active_ln_mask,
        ln_held_sec=ln_held_sec,
        event_mask=event_mask,
        event_time_sec=event_time_sec,
        timing_in=timing_in,
        phys_feat=phys_feat,
    )
    return out["lane_logits"]


def critic_free_grpo_step(
    policy_model: torch.nn.Module,
    ref_model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    audio_feat: torch.Tensor,
    cond_vec: torch.Tensor,
    *,
    keycount: int = 4,
    group_size: int = 4,
    kl_beta: float = 0.04,
    clip_eps: float = 0.2,
    temperature: float = 0.9,
    time_temperature: float = 0.5,
    target_sunny_sr: float | None = None,
    target_ln_ratio: float | None = None,
    target_mode: str | None = None,
    target_is_jack: bool = False,
    dominant_bpm: float = 140.0,
    timing_points: list[TimingPoint] | None = None,
    timing_in: torch.Tensor | None = None,
    snap_divisor: int | None = None,
    human_band: Mapping[str, Mapping[str, float]] | None = None,
    grad_clip: float = 1.0,
) -> dict[str, float]:
    """Perform one Critic-Free Group Relative Policy Optimization (GRPO) step on a song.

    Samples `group_size` complete charts under the current policy, scores them with
    anti-hack Sunny+ChartGenEval rewards, normalizes group-relative advantages
    `A_g = (r_g - mean(r)) / (std(r) + 1e-4)`, and updates policy lane log-probs with
    KL regularization against the frozen Stage 2 reference checkpoint.
    """
    device = next(policy_model.parameters()).device
    audio_dev = audio_feat.to(device=device, dtype=torch.float32)
    cond_dev = cond_vec.to(device=device, dtype=torch.float32)
    if audio_dev.ndim == 2:
        audio_dev = audio_dev.unsqueeze(0)
    if cond_dev.ndim == 1:
        cond_dev = cond_dev.unsqueeze(0)        # (1, D)
    elif cond_dev.ndim == 2 and cond_dev.shape[0] > 1:
        cond_dev = cond_dev.unsqueeze(0)        # (1, S, D) 3D time-varying condition

    timing_in_fallback: torch.Tensor | None = None
    if timing_in is not None:
        timing_in_fallback = timing_in.to(device=device, dtype=torch.float32)
        if timing_in_fallback.ndim == 2:
            timing_in_fallback = timing_in_fallback.unsqueeze(0)

    eff_tps = timing_points
    if not eff_tps and dominant_bpm and dominant_bpm > 10.0:
        eff_tps = [TimingPoint(time_ms=0.0, beat_length=60000.0 / float(dominant_bpm), meter=4, uninherited=True)]
    mcfg = getattr(policy_model, "mcfg", None)
    fps = float(getattr(getattr(policy_model, "pcfg", None), "fps", 100.0))
    use_metrical = str(getattr(mcfg, "timing_head_type", "hawkes")).lower() == "metrical"
    use_phys = bool(getattr(mcfg, "use_physiological_state", False))
    use_timing_in = bool(getattr(mcfg, "use_timing_input", False))
    t_dim = int(getattr(mcfg, "timing_in_dim", 12))
    eff_snap = int(snap_divisor) if snap_divisor is not None else (48 if use_metrical else 0)
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()

    # Extract 100Hz global onset flux proxy for Run-Head Onset Support
    flux_100 = (
        audio_dev[0, :, 104:128].mean(dim=-1).detach().cpu().numpy()
        if audio_dev.shape[-1] >= 128
        else None
    )

    was_training = policy_model.training
    rollouts: list[dict[str, Any]] = []
    rewards: list[float] = []
    policy_model.eval()
    ref_model.eval()
    try:
        with torch.no_grad():
            for _ in range(max(2, int(group_size))):
                gen = policy_model.generate_from_features(
                    audio_feat=audio_dev[0],
                    cond_vec=cond_dev[0],
                    keycount=keycount,
                    temperature=temperature,
                    time_temperature=time_temperature,
                    cfg_scale=1.0,
                    timing_points=eff_tps,
                    snap_divisor=eff_snap,
                    anti_bullet_mode="adaptive",
                    target_is_jack=target_is_jack,
                )
                ts = gen["timestamps_ms"].cpu().numpy()
                ls = gen["lane_states"].cpu().numpy()
                r, _ = compute_playability_reward(
                    ts,
                    ls,
                    target_sunny_sr=target_sunny_sr,
                    target_ln_ratio=target_ln_ratio,
                    target_is_jack=target_is_jack,
                    target_mode=target_mode,
                    onset_flux_100hz=flux_100,
                    dominant_bpm=dominant_bpm,
                    human_band=human_band,
                    keycount=keycount,
                )
                rollouts.append(gen)
                rewards.append(r)

        r_arr = np.array(rewards, dtype=np.float64)
        r_mean = float(np.mean(r_arr))
        r_std = float(np.std(r_arr))
        if r_std < 1e-5:
            return {"grpo_loss": 0.0, "reward_mean": r_mean, "reward_std": r_std, "kl_mean": 0.0}
        advantages = [(r - r_mean) / (r_std + 1e-4) for r in rewards]

        valid_pairs = [
            (gen, adv)
            for gen, adv in zip(rollouts, advantages)
            if gen["timestamps_ms"].numel() >= 4
        ]
        if not valid_pairs:
            return {"grpo_loss": 0.0, "reward_mean": r_mean, "reward_std": r_std, "kl_mean": 0.0}

        # Keep policy_model in eval() during GRPO gradient pass so dropout=0 matches both
        # eval() rollouts and ref_model.eval() (zero step-0 KL bias); gradients still flow.
        policy_model.eval()
        ref_model.eval()
        optimizer.zero_grad(set_to_none=True)

        valid_g = len(valid_pairs)
        good_g = 0
        total_loss_val = 0.0
        total_kl = 0.0
        t_len = int(audio_dev.shape[1])
        fr_mask = torch.ones(1, t_len, device=device, dtype=torch.bool)
        k_t = torch.tensor([keycount], device=device, dtype=torch.long)

        # Cache timing_in when eff_tps matches rollout timing_points
        cached_tps_key: tuple[tuple[float, float, int], ...] | None = None
        cached_timing_in: torch.Tensor | None = None

        for gen, adv in valid_pairs:
            ts_t = gen["timestamps_ms"].to(device=device, dtype=torch.float32)
            ls_t = gen["lane_states"].to(device=device, dtype=torch.long)
            alm_t = gen["active_ln_mask"].to(device=device, dtype=torch.float32)

            ts_np = gen["timestamps_ms"].detach().cpu().numpy()
            ls_np = gen["lane_states"].detach().cpu().numpy()
            alm_np = gen["active_ln_mask"].detach().cpu().numpy()
            gen_tps = gen.get("timing_points") or eff_tps or []
            dt_sec_np, dt_beats_np = compute_dt_beats(
                timestamps_ms=ts_np,
                timing_points=gen_tps,
                fallback_bpm=float(dominant_bpm or 140.0),
                min_dt_sec=0.005,
                max_dt_sec=4.0,
            )
            ln_held_np = _compute_ln_held_from_events(ts_np, ls_np, max_dt_sec=4.0)

            t_sec = (ts_t / 1000.0).unsqueeze(0)
            f_idx = torch.round(t_sec * fps).long().clamp(0, max(0, t_len - 1))
            dt_sec = torch.from_numpy(dt_sec_np).to(device=device, dtype=torch.float32).unsqueeze(0)
            dt_beats = torch.from_numpy(dt_beats_np).to(device=device, dtype=torch.float32).unsqueeze(0)
            ln_held = torch.from_numpy(ln_held_np).to(device=device, dtype=torch.float32).unsqueeze(0)
            phys_dev: torch.Tensor | None = None
            if use_phys:
                phys_dev = compute_physiological_features(
                    timestamps_ms=ts_np,
                    lane_states=ls_np,
                    active_ln_mask=alm_np,
                    ln_held_sec=ln_held_np,
                    keycount=keycount,
                ).to(device=device, dtype=torch.float32).unsqueeze(0)

            timing_in_dev: torch.Tensor | None = None
            if use_timing_in:
                if gen_tps:
                    tps_key = tuple(
                        (round(float(tp.time_ms), 2), round(float(tp.beat_length), 4), int(tp.meter))
                        for tp in gen_tps
                        if tp.uninherited and tp.beat_length > 0
                    )
                    if tps_key != cached_tps_key or cached_timing_in is None:
                        cached_timing_in = _build_timing_in_from_tps(gen_tps, t_len, t_dim, fps, device)
                        cached_tps_key = tps_key
                    timing_in_dev = cached_timing_in
                else:
                    timing_in_dev = timing_in_fallback
            elif timing_in_fallback is not None:
                timing_in_dev = timing_in_fallback

            ev_mask = torch.ones(1, ts_t.numel(), device=device, dtype=torch.bool)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                pol_raw = _forward_lane_logits_only(
                    policy_model,
                    audio_feat=audio_dev,
                    frame_mask=fr_mask,
                    cond_vec=cond_dev,
                    keycount=k_t,
                    frame_idx=f_idx,
                    dt_sec=dt_sec,
                    dt_beats=dt_beats,
                    lane_states=ls_t.unsqueeze(0),
                    active_ln_mask=alm_t.unsqueeze(0),
                    ln_held_sec=ln_held,
                    event_mask=ev_mask,
                    event_time_sec=t_sec,
                    timing_in=timing_in_dev,
                    phys_feat=phys_dev,
                )
                with torch.no_grad():
                    ref_raw = _forward_lane_logits_only(
                        ref_model,
                        audio_feat=audio_dev,
                        frame_mask=fr_mask,
                        cond_vec=cond_dev,
                        keycount=k_t,
                        frame_idx=f_idx,
                        dt_sec=dt_sec,
                        dt_beats=dt_beats,
                        lane_states=ls_t.unsqueeze(0),
                        active_ln_mask=alm_t.unsqueeze(0),
                        ln_held_sec=ln_held,
                        event_mask=ev_mask,
                        event_time_sec=t_sec,
                        timing_in=timing_in_dev,
                        phys_feat=phys_dev,
                    )

            pol_logits = apply_legality_mask(pol_raw.float(), alm_t.unsqueeze(0))
            ref_logits = apply_legality_mask(ref_raw.float(), alm_t.unsqueeze(0))

            log_p = F.log_softmax(pol_logits, dim=-1)
            log_q = F.log_softmax(ref_logits, dim=-1)
            p_prob = log_p.exp()

            # Gather action log-probs (single-step on-policy GRPO: pi_old = detached current policy,
            # while explicit kl_beta * KL(policy || ref) anchors to frozen Stage 2 reference)
            act_idx = ls_t.unsqueeze(0).unsqueeze(-1)
            lp_act = torch.gather(log_p, -1, act_idx).squeeze(-1)

            ratio = torch.exp((lp_act - lp_act.detach()).clamp(-4.0, 4.0))
            adv_t = torch.tensor(float(adv), device=device, dtype=torch.float32)
            surr1 = ratio * adv_t
            surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_t
            pg_loss = -torch.minimum(surr1, surr2).mean()

            # Token-level KL(policy || ref)
            kl = (p_prob * (log_p - log_q)).sum(dim=-1).clamp(min=0.0).mean()
            loss_g = pg_loss + float(kl_beta) * kl
            if not bool(torch.isfinite(loss_g)):
                continue

            # Accumulate per rollout immediately so only one rollout's autograd graph lives in VRAM
            (loss_g / float(valid_g)).backward()
            total_loss_val += float(loss_g.detach().item())
            total_kl += float(kl.detach().item())
            good_g += 1

        if good_g == 0:
            optimizer.zero_grad(set_to_none=True)
            return {"grpo_loss": 0.0, "reward_mean": r_mean, "reward_std": r_std, "kl_mean": 0.0}

        if good_g < valid_g:
            rescale = float(valid_g) / float(good_g)
            with torch.no_grad():
                for p in policy_model.parameters():
                    if p.grad is not None:
                        p.grad.mul_(rescale)

        grad_norm = torch.nn.utils.clip_grad_norm_(policy_model.parameters(), grad_clip)
        if not bool(torch.isfinite(grad_norm)):
            optimizer.zero_grad(set_to_none=True)
            return {
                "grpo_loss": total_loss_val / float(good_g),
                "reward_mean": r_mean,
                "reward_std": r_std,
                "kl_mean": total_kl / float(good_g),
                "skipped_nonfinite": 1.0,
            }

        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        return {
            "grpo_loss": total_loss_val / float(good_g),
            "reward_mean": r_mean,
            "reward_std": r_std,
            "kl_mean": total_kl / float(good_g),
        }
    finally:
        if was_training:
            policy_model.train()
