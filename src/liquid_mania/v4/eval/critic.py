"""Self-contained Wave-2 CraftCriticV4 (~2.9M ConvNeXt-ResNet + Dual MIL), 8-family corruptor & train CLI.

Zero Wave-3 (v4.model), ncps, or beat_this imports.
Hitsound & volume channels are strictly excluded from model inputs (zero Dan/Tech vs Ranked leak).
"""

from __future__ import annotations

import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Literal, Mapping, Sequence

import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.optimize import minimize_scalar
from scipy.stats import rankdata
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt
import yaml

from liquid_mania.v4.audio_ssm import AudioSSMResult
from liquid_mania.v4.dataset.audio_loader import AudioLoader
from liquid_mania.v4.dataset.schema import STYLE_MAJORS, STYLE_SUBTYPES, STYLE_SUBTYPES_BY_MAJOR, STYLE_TAGS
from liquid_mania.v4.eval._corpus_io import (
    CorpusChartMetaRow,
    FeatureCache,
    _atomic_savez_compressed,
    compute_rc_inverted_u_weights,
    configure_off_c_temp,
    is_chart_sync_healthy,
    load_beat_grids_for_charts,
    load_corpus_metadata,
    load_eval_charts,
    load_raw_mma_map,
    load_structure_for_audio,
)
from liquid_mania.v4.eval.diagnostics import (
    _align_3band_length,
    _call_compute_audio_ssm,
    _resolve_drum_3band_curves,
    attach_drums_3band_to_salience,
    compute_beat_gated_motif_consistency,
    compute_drums_3band_100hz,
    compute_pr_corr_from_chart_and_salience,
    compute_subbeat_accent_fidelity,
)
from liquid_mania.v4.eval.schema import AudioSalience, EvalChart
from liquid_mania.v4.structure import StructureFeatures
from liquid_mania.v4.timing.interface import BeatGrid

CORRUPTION_FAMILIES: tuple[str, ...] = (
    "time_shift",
    "chorus_hole",
    "air_stuffing",
    "broken_flow",
    "mechanical_loop",
    "layer_flip",
    "condition_mismatch",
    "wrong_song",
)

CORRUPTION_FAMILIES_V42: tuple[str, ...] = CORRUPTION_FAMILIES + (
    "single_lane_vibro",
    "drumless_interlude_4k",
    "climax_light_stream_collapse",
)

CORRUPTION_FAMILIES_V43: tuple[str, ...] = CORRUPTION_FAMILIES_V42 + (
    "boundary_lag_smear",
    "style_minijack_collapse",
)

CORRUPTION_FAMILIES_V44: tuple[str, ...] = CORRUPTION_FAMILIES_V43 + (
    "fill_accent_inversion",
    "inconsistent_repeat_motif",
)

MAX_CRITIC_FRAMES: int = 36_100
CRITIC_IN_CHANNELS: int = 23
CRITIC_IN_CHANNELS_V42: int = 25
CRITIC_IN_CHANNELS_V43: int = 34
CRITIC_IN_CHANNELS_V44: int = 37
_GLOBAL_ALIGN_DIM: int = 30
_GLOBAL_ALIGN_DIM_V42: int = 32
_GLOBAL_ALIGN_DIM_V43: int = 35
_GLOBAL_ALIGN_DIM_V44: int = 37
_DIFF_MIN_SR: float = 2.0
_DIFF_MAX_SR: float = 12.0
_DIFF_STEP_SR: float = 0.25
_NUM_DIFF_BINS: int = int(round((_DIFF_MAX_SR - _DIFF_MIN_SR) / _DIFF_STEP_SR)) + 1  # 41
NUM_DIFF_TOKENS: int = _NUM_DIFF_BINS + 1  # 0 = diff:unk, 1..41 = sunny:<0.25-bin>
NUM_MODE_TOKENS: int = 2                   # 0 = deco_ln_only, 1 = pure_rice
STYLE_TO_IDX: dict[str, int] = {tag: idx + 1 for idx, tag in enumerate(STYLE_TAGS)}  # 0 = style:unk
NUM_STYLE_TOKENS: int = len(STYLE_TAGS) + 1
STYLE_TOKENS_V43: tuple[str, ...] = (
    *(f"major:{m}" for m in STYLE_MAJORS),
    *(f"sub:{s}" for s in STYLE_SUBTYPES),
    "style:tech",
)
STYLE_TO_IDX_V43: dict[str, int] = {tok: idx + 1 for idx, tok in enumerate(STYLE_TOKENS_V43)}  # 0 = style:unk
NUM_STYLE_TOKENS_V43: int = len(STYLE_TOKENS_V43) + 1

# Symmetric close sibling tags excluded from strongly-absent fallback candidates when raw MMA dicts are absent
_STYLE_SIBLINGS: dict[str, frozenset[str]] = {
    "stream": frozenset({"jumpstream", "speed", "stamina", "polystream"}),
    "jumpstream": frozenset({"stream", "handstream"}),
    "handstream": frozenset({"jumpstream", "chordjack"}),
    "chordjack": frozenset({"handstream", "minijack"}),
    "speed": frozenset({"stream", "stamina"}),
    "stamina": frozenset({"stream", "speed"}),
    "minijack": frozenset({"chordjack", "tech"}),
    "broken": frozenset({"tech"}),
    "polystream": frozenset({"tech", "stream"}),
    "tech": frozenset({"broken", "minijack", "polystream"}),
}

_LOG2_C4: float = math.log2(261.63)


def compute_roc_auc(y_true: Sequence[int] | np.ndarray, y_score: Sequence[float] | np.ndarray) -> float:
    """Exact tie-aware Mann-Whitney U ROC-AUC in pure NumPy/SciPy (zero scikit-learn)."""
    yt = np.asarray(y_true, dtype=np.int64)
    ys = np.asarray(y_score, dtype=np.float64)
    pos_mask = yt == 1
    n_pos = int(np.sum(pos_mask))
    n_neg = int(yt.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = rankdata(ys)
    u_stat = float(np.sum(ranks[pos_mask])) - 0.5 * float(n_pos * (n_pos + 1))
    return float(np.clip(u_stat / float(n_pos * n_neg), 0.0, 1.0))


def encode_sunny_diff_token(target_sunny_sr: float | None) -> int:
    """Map target_sunny_sr to unified sunny:<0.25-bin> token id (0 = diff:unk, 1..41 = [2.00..12.00])."""
    if target_sunny_sr is None or not math.isfinite(float(target_sunny_sr)):
        return 0
    clamped = float(np.clip(float(target_sunny_sr), _DIFF_MIN_SR, _DIFF_MAX_SR))
    q_bin = int(round((clamped - _DIFF_MIN_SR) / _DIFF_STEP_SR))
    q_bin = max(0, min(_NUM_DIFF_BINS - 1, q_bin))
    return 1 + q_bin


def encode_mode_token(rc_ln_mode: str) -> int:
    return 1 if rc_ln_mode == "pure_rice" else 0


def encode_style_tokens(
    style_tags: Sequence[str],
    *,
    style_vocab_version: str = "v4.2",
) -> list[int]:
    if str(style_vocab_version) in ("v4.3", "v4.4"):
        ids: list[int] = []
        for raw in style_tags:
            t = str(raw).strip().lower()
            if t in STYLE_TO_IDX_V43:
                ids.append(STYLE_TO_IDX_V43[t])
            elif f"major:{t}" in STYLE_TO_IDX_V43:
                ids.append(STYLE_TO_IDX_V43[f"major:{t}"])
            elif f"sub:{t}" in STYLE_TO_IDX_V43:
                ids.append(STYLE_TO_IDX_V43[f"sub:{t}"])
            elif t == "tech":
                ids.append(STYLE_TO_IDX_V43["style:tech"])
        return ids if ids else [0]
    ids = [STYLE_TO_IDX[t] for t in style_tags if t in STYLE_TO_IDX]
    return ids if ids else [0]


def build_critic_frame_features(
    chart: EvalChart,
    salience: AudioSalience,
    audio_ssm: AudioSSMResult,
    *,
    ssm_beat_grid: BeatGrid | None = None,
    ssm_crop_offset_ms: float = 0.0,
    structure: StructureFeatures | None = None,
    drums_3band_100hz: np.ndarray | None = None,
    in_channels: int = CRITIC_IN_CHANNELS,
) -> np.ndarray:
    """Build 100 Hz aligned (T, 23|25|34|37) float32 Critic input.

    Channels:
      0..9:   audio_feat (band_flux_4, active_mask, audio_bar_rms_z, log2_pitch_norm, pitch_valid, ssm_adj, ssm_prior)
      10..22: chart_feat (lane_onset_4, lane_hold_4, beat_phase_sin_cos, chart_adj, chart_prior, chart_bar_density_z)
      23..24: v4.2 stems (drums_rms_rel, percussive_gate) when in_channels >= 25
      25..33: v4.3 macro-structure (8-class section_probs + boundary_prob; exact 0.0 if absent) when in_channels >= 34
      34..36: v4.4 3-band drum transients (kick_imp, snare_imp, hat_imp; exact 0.0 if absent) when in_channels >= 37.
    Hitsound and volume fields are strictly excluded.
    """
    times_ms = np.asarray(salience.times_ms, dtype=np.float64)
    t_len = int(times_ms.size)
    if t_len == 0 or t_len > MAX_CRITIC_FRAMES:
        raise ValueError(f"CraftCriticV4 requires 1 <= T <= {MAX_CRITIC_FRAMES}, got T={t_len}")
    n_ch = int(in_channels)
    if n_ch not in (CRITIC_IN_CHANNELS, CRITIC_IN_CHANNELS_V42, CRITIC_IN_CHANNELS_V43, CRITIC_IN_CHANNELS_V44):
        raise ValueError(f"Unsupported Critic in_channels={n_ch}; expected 23, 25, 34, or 37")

    out = np.zeros((t_len, n_ch), dtype=np.float32)

    # --- audio_feat (0..9) ---
    out[:, 0:4] = np.asarray(salience.band_flux, dtype=np.float32)
    out[:, 4] = np.asarray(salience.active_mask, dtype=np.float32)

    hz = np.asarray(salience.melody_pitch_hz, dtype=np.float64)
    valid_p = hz > 65.5
    safe_hz = np.where(valid_p, hz, 261.63)
    log2_p = np.clip((np.log2(safe_hz) - _LOG2_C4) / 3.0, 0.0, 1.0)
    out[:, 6] = np.where(valid_p, log2_p, 0.0).astype(np.float32)
    out[:, 7] = valid_p.astype(np.float32)

    n_bars = int(audio_ssm.adjacent_bar_sim.size)
    if n_bars > 0:
        grid_ssm = ssm_beat_grid if ssm_beat_grid is not None else chart.beat_grid
        # Bar-level linear RMS loudness z-score (brickwall-safe, aligned to grid_ssm + ssm_crop_offset_ms!)
        rms_db = np.asarray(salience.frame_rms_db, dtype=np.float64)
        lin_e = np.power(10.0, np.clip(rms_db, -120.0, 6.0) / 10.0)
        raw_bar_idx = np.clip(grid_ssm.bar_index(times_ms), 0, n_bars - 1)
        bar_e_sum = np.bincount(raw_bar_idx, weights=lin_e, minlength=n_bars)
        bar_f_cnt = np.bincount(raw_bar_idx, minlength=n_bars).astype(np.float64)
        bar_rms = np.sqrt(bar_e_sum / np.maximum(bar_f_cnt, 1.0))
        act_rms = (bar_f_cnt > 0.0) & (bar_rms > 1e-3)
        bar_rms_z = np.zeros(n_bars, dtype=np.float32)
        if np.any(act_rms):
            m_r = float(np.mean(bar_rms[act_rms]))
            s_r = max(float(np.std(bar_rms[act_rms])), 1e-4)
            bar_rms_z = np.tanh((bar_rms - m_r) / s_r).astype(np.float32)

        bar_idx = np.clip(grid_ssm.bar_index(times_ms + float(ssm_crop_offset_ms)), 0, n_bars - 1)
        out[:, 5] = bar_rms_z[bar_idx]
        out[:, 8] = np.asarray(audio_ssm.adjacent_bar_sim, dtype=np.float32)[bar_idx]
        out[:, 9] = np.asarray(audio_ssm.matched_prior_sim, dtype=np.float32)[bar_idx]

    # --- chart_feat (10..22): strictly hitsound/volume free! ---
    starts = np.asarray(chart.start_ms, dtype=np.float64)
    ends = np.asarray(chart.end_ms, dtype=np.float64)
    lanes = np.asarray(chart.lane, dtype=np.int64)
    is_ln = np.asarray(chart.is_ln, dtype=bool)
    dt_ms = float(times_ms[1] - times_ms[0]) if t_len > 1 else 10.0
    inv_dt = 1.0 / max(dt_ms, 1e-6)
    t0_ms = float(times_ms[0])

    valid_notes = np.isfinite(starts) & (starts >= 0.0)
    if np.any(valid_notes):
        s_v = starts[valid_notes]
        e_k = ends[valid_notes]
        e_v = np.where(np.isfinite(e_k), np.maximum(e_k, s_v), s_v)
        l_v = lanes[valid_notes] & 0x3
        ln_v = is_ln[valid_notes]

        # Linear sub-frame splatting for lane_onset_4 (channels 10..13)
        f_pos = (s_v - t0_ms) * inv_dt
        i0 = np.floor(f_pos).astype(np.int64)
        frac = (f_pos - i0).astype(np.float32)
        in0 = (i0 >= 0) & (i0 < t_len)
        if np.any(in0):
            np.add.at(out[:, 10:14], (i0[in0], l_v[in0]), 1.0 - frac[in0])
        i1 = i0 + 1
        in1 = (i1 >= 0) & (i1 < t_len)
        if np.any(in1):
            np.add.at(out[:, 10:14], (i1[in1], l_v[in1]), frac[in1])
        np.clip(out[:, 10:14], 0.0, 1.0, out=out[:, 10:14])

        # lane_hold_4 (channels 14..17) via fast difference array per lane
        if np.any(ln_v):
            ln_s = s_v[ln_v]
            ln_e = e_v[ln_v]
            ln_l = l_v[ln_v]
            h_diff = np.zeros((t_len + 1, 4), dtype=np.int32)
            a_idx = np.clip(np.ceil((ln_s - t0_ms) * inv_dt).astype(np.int64), 0, t_len)
            b_idx = np.clip(np.floor((ln_e - t0_ms) * inv_dt).astype(np.int64) + 1, 0, t_len)
            valid_span = b_idx > a_idx
            if np.any(valid_span):
                np.add.at(h_diff, (a_idx[valid_span], ln_l[valid_span]), 1)
                np.add.at(h_diff, (b_idx[valid_span], ln_l[valid_span]), -1)
                out[:, 14:18] = (np.cumsum(h_diff[:-1], axis=0) > 0).astype(np.float32)

    # beat_phase_sin_cos over period P = 1.0 beat (channels 18..19, exact bijection on beat mod 1.0)
    beats = chart.beat_grid.ms_to_beat(times_ms)
    ang_full = (2.0 * math.pi) * beats
    out[:, 18] = np.sin(ang_full).astype(np.float32)
    out[:, 19] = np.cos(ang_full).astype(np.float32)

    # --- BPM-invariant chart bar-level structure mirroring Audio-SSM & Audio-RMS (channels 20..22) ---
    chart_bar_frames = chart.beat_grid.bar_index(times_ms)
    max_bar_f = int(np.max(chart_bar_frames)) if chart_bar_frames.size > 0 else 0
    n_bars_chart = max(int(audio_ssm.adjacent_bar_sim.size), max_bar_f + 1, 1)
    bar_hist = np.zeros((n_bars_chart, 64), dtype=np.float32)
    if np.any(valid_notes):
        b_note = chart.beat_grid.bar_index(s_v)
        in_b = (b_note >= 0) & (b_note < n_bars_chart)
        if np.any(in_b):
            beats_v = chart.beat_grid.ms_to_beat(s_v[in_b])
            slots = np.clip(np.floor(np.mod(beats_v, 4.0) * 4.0).astype(np.int64), 0, 15)
            cols = slots * 4 + l_v[in_b]
            np.add.at(bar_hist, (b_note[in_b], cols), 1.0)

    bar_counts = bar_hist.sum(axis=1)
    bar_norms = np.linalg.norm(bar_hist, axis=1)

    # ch 20: chart_adj_bar_sim (bar b vs bar b-1 cosine similarity)
    c_adj = np.zeros(n_bars_chart, dtype=np.float32)
    if n_bars_chart > 1:
        den_adj = bar_norms[1:] * bar_norms[:-1]
        ok_adj = den_adj > 1e-6
        if np.any(ok_adj):
            dots = np.sum(bar_hist[1:] * bar_hist[:-1], axis=1)
            c_adj[1:] = np.where(ok_adj, np.clip(dots / np.maximum(den_adj, 1e-6), 0.0, 1.0), 0.0)

    # ch 21: chart_matched_prior_sim (16-slot lane-invariant rhythm cosine similarity vs audio_ssm.matched_prior_bar[b],
    # matching diagnostics.py section_consistency so lane-mirrored/rotated Chorus-2 repeats score ~1.0!)
    bar_hist_16 = bar_hist.reshape(n_bars_chart, 16, 4).sum(axis=2)
    bar_norms_16 = np.linalg.norm(bar_hist_16, axis=1)
    c_prior = np.zeros(n_bars_chart, dtype=np.float32)
    mp_arr = np.asarray(audio_ssm.matched_prior_bar, dtype=np.int64)
    n_mp = min(int(mp_arr.size), n_bars_chart)
    if n_mp > 0:
        js = mp_arr[:n_mp]
        ok_p = (js >= 0) & (js < n_bars_chart)
        if np.any(ok_p):
            bs_ok = np.flatnonzero(ok_p)
            js_ok = js[bs_ok]
            na_16 = bar_norms_16[bs_ok]
            nb_16 = bar_norms_16[js_ok]
            both_empty = (na_16 <= 1e-6) & (nb_16 <= 1e-6)
            if np.any(both_empty):
                c_prior[bs_ok[both_empty]] = 1.0
            den_p = na_16 * nb_16
            nz_p = den_p > 1e-6
            if np.any(nz_p):
                bs_nz = bs_ok[nz_p]
                js_nz = js_ok[nz_p]
                dots_p = np.sum(bar_hist_16[bs_nz] * bar_hist_16[js_nz], axis=1)
                c_prior[bs_nz] = np.clip(dots_p / np.maximum(den_p[nz_p], 1e-6), 0.0, 1.0)

    # ch 22: peak-normalized relative bar density in [0.0, 1.5] (preserves true verse/drop dynamic range;
    # empty bar = 0.0, peak chorus = 1.0, flat wall-to-wall note soup stays flat at ~0.85..1.0!)
    c_dens = np.zeros(n_bars_chart, dtype=np.float32)
    act_bars = bar_counts > 0.0
    if np.any(act_bars):
        p90_c = max(float(np.percentile(bar_counts[act_bars], 90)), 1.0)
        c_dens = np.clip(bar_counts / p90_c, 0.0, 1.5).astype(np.float32)

    cbf_clip = np.clip(chart_bar_frames, 0, n_bars_chart - 1)
    out[:, 20] = c_adj[cbf_clip]
    out[:, 21] = c_prior[cbf_clip]
    out[:, 22] = c_dens[cbf_clip]

    if n_ch >= CRITIC_IN_CHANNELS_V42:
        drums_10 = salience.drums_rms_db_10hz
        if drums_10 is not None and drums_10.size > 0:
            dr_arr = np.asarray(drums_10, dtype=np.float64)
            t_dr = np.arange(dr_arr.size, dtype=np.float64) * 100.0
            dr_100 = np.interp(times_ms, t_dr, dr_arr)
            # 1.0 s moving average in linear energy domain for stable percussive_gate
            lin_dr = np.power(10.0, np.clip(dr_arr, -120.0, 6.0) / 10.0)
            k_1s = min(10, max(1, dr_arr.size))
            lin_1s = np.convolve(lin_dr, np.ones(k_1s, dtype=np.float64) / float(k_1s), mode="same")
            db_1s_10 = 10.0 * np.log10(np.maximum(lin_1s, 1e-12))
            db_1s_100 = np.interp(times_ms, t_dr, db_1s_10)
            out[:, 23] = np.clip((dr_100 + 14.0) / 18.0, -2.5, 1.5).astype(np.float32)
            out[:, 24] = (1.0 / (1.0 + np.exp(-np.clip((db_1s_100 + 18.0) / 3.0, -20.0, 20.0)))).astype(np.float32)
        else:
            out[:, 23] = 0.0
            out[:, 24] = 1.0

    if n_ch >= CRITIC_IN_CHANNELS_V43 and structure is not None and structure.section_probs.shape[0] > 0:
        t_sec = times_ms / 1000.0
        sf_t = structure.frame_times_sec
        for c_i in range(8):
            out[:, 25 + c_i] = np.interp(t_sec, sf_t, structure.section_probs[:, c_i]).astype(np.float32)
        out[:, 33] = np.interp(t_sec, sf_t, structure.boundary_prob, left=0.0, right=0.0).astype(np.float32)

    if n_ch >= CRITIC_IN_CHANNELS_V44:
        src_3b = drums_3band_100hz if drums_3band_100hz is not None else salience.drums_3band_100hz
        if src_3b is not None:
            arr_3b = _align_3band_length(src_3b, t_len)
            out[:, 34:37] = np.clip(np.maximum(0.0, arr_3b), 0.0, 4.0).astype(np.float32, copy=False)

    return out


# ---------------------------------------------------------------------------
# Self-Contained CraftCriticV4 Neural Architecture (~2.88M params)
# ---------------------------------------------------------------------------


class _ConvNeXtBlock1D(nn.Module):
    """Multi-scale dilated 1D ConvNeXt-ResNet block with optional bounded zero-init FiLM & explicit pad zeroing."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        cond_dim: int,
        dilation: int,
        dropout: float = 0.0,
        use_film: bool = True,
    ) -> None:
        super().__init__()
        self.dropout = float(dropout)
        self.use_film = bool(use_film)
        self.dw_conv = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=7,
            padding=3 * dilation,
            dilation=dilation,
            groups=d_model,
        )
        self.norm = nn.LayerNorm(d_model)
        self.pw1 = nn.Linear(d_model, d_ff)
        self.pw2 = nn.Linear(d_ff, d_model)
        self.film: nn.Linear | None = nn.Linear(cond_dim, 2 * d_model) if self.use_film else None
        if self.film is not None:
            # Zero-init FiLM so condition modulation starts as exact identity (1 + 0, + 0)
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)

    def forward(self, h: torch.Tensor, mask_f: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # Explicitly zero padded timesteps BEFORE depthwise convolution!
        h_masked = h * mask_f
        res = self.dw_conv(h_masked)
        res = self.norm(res.transpose(1, 2))
        res = F.gelu(self.pw1(res))
        if self.dropout > 0.0:
            res = F.dropout(res, p=self.dropout, training=self.training)
        res = self.pw2(res).transpose(1, 2)
        if self.dropout > 0.0:
            res = F.dropout(res, p=self.dropout, training=self.training)
        out = h_masked + res
        if self.film is not None:
            gamma_raw, beta_raw = self.film(cond).chunk(2, dim=-1)
            gamma = 0.5 * torch.tanh(gamma_raw)
            beta = 0.5 * torch.tanh(beta_raw)
            out = out * (1.0 + gamma.unsqueeze(-1)) + beta.unsqueeze(-1)
        return out * mask_f


def _compute_global_align_features(
    x_feat: torch.Tensor,
    mask_bool: torch.Tensor,
    *,
    global_align_dim: int = _GLOBAL_ALIGN_DIM,
    extra_global_v44: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zero-channel, exact pad-invariant 30-dim global audio<->chart alignment & flow summary (float32).

    Computes purely from x_feat (B, T, 23) + valid_mask (B, T):
      - [0..10]:  standardized 11-lag unweighted onset-vs-salience cross-correlation (-50..+50 ms)
      - [11..21]: standardized 11-lag downbeat-weighted (cos(2*pi*b) > 0) cross-correlation (-50..+50 ms,
                  anti-aliasing fast 16th-note streams!)
      - [22]:     span-weighted section contrast: 0.5 * (1 + corr(audio_bar_rms_z, chart_bar_density)) * span
      - [23]:     masked mean(chart_matched_prior_sim_16slot | audio_matched_prior_sim > 0.70) (section_consistency)
      - [24]:     masked mean(chart_adj_bar_sim | audio_adj_bar_sim < 0.80) (mechanical_loop mean)
      - [25]:     BPM-invariant 16-beat (5-bar) sliding-window peak of ((chart_adj_bar_sim > 0.98) & (audio_adj_bar_sim < 0.80))
                  (0.00/0.25/0.50/0.75/1.00 for 1/2/3/4/5+ bar mechanical loops across any BPM!)
      - [26]:     masked correlation(onset_chord_size, local_50ms_salience) over onset frames (accent_corr)
      - [27]:     masked std(chart_bar_density) (chart dynamic range)
      - [28]:     BPM-invariant alternating-row anchor excess ratio (row_gap==2, dt<=250ms, >=8 hits, 2-lane trill excluded)
      - [29]:     BPM-invariant stream-embedded micro-LN stub rate (< 0.85 beats within <= 180 ms of adjacent rows)
    """
    bsz, t_len, _ = x_feat.shape
    mask_f = mask_bool.to(dtype=torch.float32)
    x32 = x_feat.float() * mask_f.unsqueeze(-1)
    n_valid = mask_f.sum(dim=1).clamp(min=1.0)

    onset = x32[:, :, 10:14].sum(dim=-1)  # (B, T)
    beat_w = F.relu(x32[:, :, 19])  # cos(2*pi*beat) > 0 on-beat weight (already 0 on pad)
    onset_db = onset * beat_w
    sal = (
        0.35 * x32[:, :, 0]
        + 0.25 * x32[:, :, 1]
        + 0.25 * x32[:, :, 2]
        + 0.15 * x32[:, :, 3]
    )  # (B, T), >= 0

    sal_mean = (sal.sum(dim=1) / n_valid).clamp(min=1e-4)

    def _lag_profile_11(sig: torch.Tensor) -> torch.Tensor:
        sig_sum = sig.sum(dim=1).clamp(min=1e-4)
        denom = sig_sum * sal_mean
        lag_dots: list[torch.Tensor] = []
        for d in range(-5, 6):
            if t_len <= abs(d):
                lag_dots.append(torch.zeros(bsz, device=x_feat.device, dtype=torch.float32))
            elif d > 0:
                lag_dots.append((sig[:, :-d] * sal[:, d:]).sum(dim=1) / denom)
            elif d < 0:
                k = -d
                lag_dots.append((sig[:, k:] * sal[:, :-k]).sum(dim=1) / denom)
            else:
                lag_dots.append((sig * sal).sum(dim=1) / denom)
        c_raw = torch.stack(lag_dots, dim=-1)  # (B, 11)
        c_mean = c_raw.mean(dim=-1, keepdim=True)
        c_std = c_raw.std(dim=-1, unbiased=False, keepdim=True).clamp(min=1e-4)
        return ((c_raw - c_mean) / c_std).clamp(-4.0, 4.0)

    c_norm = _lag_profile_11(onset)
    c_db_norm = _lag_profile_11(onset_db)

    # 2) Span-weighted section contrast: 0.5 * (1 + corr(audio_bar_rms_z [ch 5], chart_bar_density [ch 22])) * span
    a_rms = x32[:, :, 5]
    c_dens = x32[:, :, 22]
    m_a = (a_rms * mask_f).sum(dim=1) / n_valid
    m_c = (c_dens * mask_f).sum(dim=1) / n_valid
    da = (a_rms - m_a.unsqueeze(1)) * mask_f
    dc = (c_dens - m_c.unsqueeze(1)) * mask_f
    var_a = (da * da).sum(dim=1) / n_valid
    var_c = (dc * dc).sum(dim=1) / n_valid
    cov_ac = (da * dc).sum(dim=1) / n_valid
    corr_ac = torch.where(
        (var_a > 1e-6) & (var_c > 1e-6),
        cov_ac / torch.sqrt(var_a.clamp(min=1e-6) * var_c.clamp(min=1e-6)),
        torch.zeros(bsz, device=x_feat.device, dtype=torch.float32),
    ).clamp(-1.0, 1.0)
    with torch.no_grad():
        spans: list[torch.Tensor] = []
        for b_i in range(bsz):
            cv = c_dens[b_i][mask_bool[b_i]]
            if cv.numel() >= 4:
                cv_sub = cv[::5] if cv.numel() >= 40 else cv
                q90 = torch.quantile(cv_sub, 0.90)
                q10 = torch.quantile(cv_sub, 0.10)
                spans.append(((q90 - q10) / q90.clamp(min=1e-4)).clamp(0.0, 1.0))
            else:
                spans.append(torch.zeros((), device=x_feat.device, dtype=torch.float32))
        span_t = torch.stack(spans, dim=0)
    g_sec_contrast = (0.5 * (1.0 + corr_ac) * span_t).clamp(0.0, 1.0)
    g_dens_std = torch.sqrt(var_c.clamp(min=0.0)).clamp(0.0, 1.0)

    # 3) Repeated-section consistency: mean(chart_matched_prior_sim | audio_matched_prior_sim > 0.70)
    w_pri = (x32[:, :, 9] > 0.70).to(dtype=torch.float32) * mask_f
    w_pri_sum = w_pri.sum(dim=1)
    g_sec_consist = torch.where(
        w_pri_sum > 0.5,
        (x32[:, :, 21] * w_pri).sum(dim=1) / w_pri_sum.clamp(min=1.0),
        torch.full((bsz,), 0.5, device=x_feat.device, dtype=torch.float32),
    ).clamp(0.0, 1.0)

    # 4) Non-musical repetition mean + BPM-invariant 16-beat (5-bar) sliding-window peak (exact pad-invariant!)
    w_nonrep = (x32[:, :, 8] < 0.80).to(dtype=torch.float32) * mask_f
    g_mech_loop = ((x32[:, :, 20] * w_nonrep).sum(dim=1) / w_nonrep.sum(dim=1).clamp(min=1.0)).clamp(0.0, 1.0)
    with torch.no_grad():
        if t_len >= 2:
            # Exact 1 tick per beat from cos(2*pi*beat) upward zero-crossing (ch 19); strictly False on pad!
            is_beat = (x32[:, 1:, 19] > 0.0) & (x32[:, :-1, 19] <= 0.0) & mask_bool[:, 1:] & mask_bool[:, :-1]
            loop_at_t = ((x32[:, 1:, 20] > 0.98) & (x32[:, 1:, 8] < 0.80)) & mask_bool[:, 1:]
            n_beats = is_beat.long().sum(dim=1)
            b_max = int(n_beats.max().item()) if bsz > 0 else 0
            if b_max >= 1:
                beat_pos = (is_beat.long().cumsum(dim=1) - 1).clamp(min=0, max=b_max - 1)
                beat_loop = torch.zeros((bsz, b_max), device=x_feat.device, dtype=torch.float32)
                bb_nz, tt_nz = torch.nonzero(is_beat, as_tuple=True)
                beat_loop[bb_nz, beat_pos[bb_nz, tt_nz]] = loop_at_t[bb_nz, tt_nz].to(dtype=torch.float32)
                win_b = 16  # 16 beats = 4 consecutive identical adjacent-bar transitions = 5-bar loop
                cs_b = torch.cumsum(beat_loop, dim=1)
                if b_max > win_b:
                    cs_b_prev = F.pad(cs_b[:, :-win_b], (win_b, 0), mode="constant", value=0.0)
                else:
                    cs_b_prev = torch.zeros_like(cs_b)
                b_valid = (torch.arange(b_max, device=x_feat.device).unsqueeze(0) < n_beats.unsqueeze(1)).to(
                    dtype=torch.float32
                )
                g_loop_peak = (((cs_b - cs_b_prev) / float(win_b)) * b_valid).max(dim=1).values.clamp(0.0, 1.0)
            else:
                g_loop_peak = torch.zeros(bsz, device=x_feat.device, dtype=torch.float32)
        else:
            g_loop_peak = torch.zeros(bsz, device=x_feat.device, dtype=torch.float32)

    # 5) Accent correlation (zero-padded max_pool1d preserves exact pad invariance; zero lag-biased precision/recall!)
    sal_pad = F.pad(sal.unsqueeze(1), (2, 2), mode="constant", value=0.0)
    sal_loc = F.max_pool1d(sal_pad, kernel_size=5, stride=1, padding=0).squeeze(1) * mask_f
    w_on = (onset > 0.05).to(dtype=torch.float32) * mask_f
    w_on_sum = w_on.sum(dim=1).clamp(min=1.0)
    m_o = (onset * w_on).sum(dim=1) / w_on_sum
    m_s = (sal_loc * w_on).sum(dim=1) / w_on_sum
    do = (onset - m_o.unsqueeze(1)) * w_on
    ds = (sal_loc - m_s.unsqueeze(1)) * w_on
    var_o = (do * do).sum(dim=1) / w_on_sum
    var_s = (ds * ds).sum(dim=1) / w_on_sum
    cov_os = (do * ds).sum(dim=1) / w_on_sum
    g_accent = torch.where(
        (w_on_sum >= 4.0) & (var_o > 1e-6) & (var_s > 1e-6),
        cov_os / torch.sqrt(var_o.clamp(min=1e-6) * var_s.clamp(min=1e-6)),
        torch.zeros(bsz, device=x_feat.device, dtype=torch.float32),
    ).clamp(-1.0, 1.0)

    # 6) BPM-invariant, exact pad-invariant alternating-row anchor ratio (row_gap==2, dt<=250ms, >=8 hits, 2-lane trill excluded)
    with torch.no_grad():
        on4 = x32[:, :, 10:14]  # (B, T, 4), zeroed on pad
        r_sum = on4.sum(dim=-1)
        prev_s = F.pad(r_sum[:, :-1], (1, 0), mode="constant", value=0.0)
        next_s = F.pad(r_sum[:, 1:], (0, 1), mode="constant", value=0.0)
        is_row = (r_sum > 0.25) & (r_sum >= prev_s) & (r_sum > next_s) & mask_bool
        n_rows = is_row.long().sum(dim=1)
        r_max = int(n_rows.max().item()) if bsz > 0 else 0
        if r_max >= 15:
            on4_pad = F.pad(on4.transpose(1, 2), (1, 1), mode="constant", value=0.0)
            on4_loc = F.max_pool1d(on4_pad, kernel_size=3, stride=1, padding=0).transpose(1, 2)
            row_pos = (is_row.long().cumsum(dim=1) - 1).clamp(min=0, max=r_max - 1)
            row_act = torch.zeros((bsz, r_max, 4), device=x_feat.device, dtype=torch.bool)
            row_t = torch.zeros((bsz, r_max), device=x_feat.device, dtype=torch.long)
            b_nz, t_nz = torch.nonzero(is_row, as_tuple=True)
            r_nz = row_pos[b_nz, t_nz]
            row_act[b_nz, r_nz] = on4_loc[b_nz, t_nz] > 0.15
            row_t[b_nz, r_nz] = t_nz

            row_valid = torch.arange(r_max, device=x_feat.device).unsqueeze(0) < n_rows.unsqueeze(1)
            bits = torch.tensor([1, 2, 4, 8], device=x_feat.device, dtype=torch.long)
            row_mask = (row_act.long() * bits).sum(dim=-1)
            valid_link = row_valid[:, 2:] & ((row_t[:, 2:] - row_t[:, :-2]) <= 25)
            alt_link = row_act[:, 2:] & row_act[:, :-2] & (~row_act[:, 1:-1]) & valid_link.unsqueeze(-1)
            mid_mask = row_mask[:, 1:-1]
            flagged_row = torch.zeros((bsz, r_max), device=x_feat.device, dtype=torch.bool)
            for par in (0, 1):
                lp = alt_link[:, par::2, :]
                mp = mid_mask[:, par::2]
                m_len = int(lp.shape[1])
                if m_len < 7:
                    continue
                win7 = (
                    lp[:, :-6]
                    & lp[:, 1:-5]
                    & lp[:, 2:-4]
                    & lp[:, 3:-3]
                    & lp[:, 4:-2]
                    & lp[:, 5:-1]
                    & lp[:, 6:]
                )
                m0 = mp[:, :-6]
                is_single = (m0 > 0) & ((m0 & (m0 - 1)) == 0)
                all_same = (
                    is_single
                    & (mp[:, 1:-5] == m0)
                    & (mp[:, 2:-4] == m0)
                    & (mp[:, 3:-3] == m0)
                    & (mp[:, 4:-2] == m0)
                    & (mp[:, 5:-1] == m0)
                    & (mp[:, 6:] == m0)
                )
                hit_any_lane = (win7 & (~all_same.unsqueeze(-1))).any(dim=-1)
                for k_off in range(8):
                    flagged_row[:, par + 2 * k_off : par + 2 * (m_len - 6 + k_off) : 2] |= hit_any_lane
            alt_ratio = (flagged_row & row_valid).float().sum(dim=1) / n_rows.float().clamp(min=1.0)
            g_alt_anchor = torch.tanh(4.0 * alt_ratio).clamp(0.0, 1.0)
        else:
            g_alt_anchor = torch.zeros(bsz, device=x_feat.device, dtype=torch.float32)

        # 7) BPM-invariant, exact pad-invariant stream-embedded micro-LN stub rate (< 0.85 beats inside <= 180 ms stream)
        hold4 = (x32[:, :, 14:18] > 0.5) & mask_bool.unsqueeze(-1)
        if bool(hold4.any().item()) and t_len >= 2:
            theta = torch.atan2(x32[:, :, 18], x32[:, :, 19])
            dtheta = theta[:, 1:] - theta[:, :-1]
            dtheta = torch.where(dtheta < -math.pi, dtheta + 2.0 * math.pi, dtheta)
            dtheta = torch.where(dtheta > math.pi, dtheta - 2.0 * math.pi, dtheta)
            d_beat = (dtheta.clamp(min=0.0) / (2.0 * math.pi)) * (mask_bool[:, 1:] & mask_bool[:, :-1]).to(dtype=torch.float32)
            cum_beat = F.pad(torch.cumsum(d_beat, dim=1), (1, 0), mode="constant", value=0.0)
            row_cs = torch.cumsum(is_row.long(), dim=1)
            prev_h = F.pad(hold4[:, :-1, :], (0, 0, 1, 0), value=False)
            next_h = F.pad(hold4[:, 1:, :], (0, 0, 0, 1), value=False)
            h_starts = hold4 & (~prev_h)
            h_ends = hold4 & (~next_h)
            n_notes_b = on4.sum(dim=(1, 2)).clamp(min=1.0)
            stub_vals: list[float] = []
            for b_i in range(bsz):
                valid_len = int(mask_bool[b_i].long().sum().item())
                if valid_len < 2 or not bool(hold4[b_i, :valid_len].any().item()):
                    stub_vals.append(0.0)
                    continue
                cb_b = cum_beat[b_i]
                rcs_b = row_cs[b_i]
                n_stream_stub = 0
                for li in range(4):
                    s_idx = torch.nonzero(h_starts[b_i, :valid_len, li], as_tuple=False).squeeze(-1)
                    if s_idx.numel() == 0:
                        continue
                    e_idx = torch.nonzero(h_ends[b_i, :valid_len, li], as_tuple=False).squeeze(-1)
                    n_seg = min(int(s_idx.numel()), int(e_idx.numel()))
                    s_seg = s_idx[:n_seg]
                    e_seg = torch.clamp(e_idx[:n_seg] + 1, max=valid_len - 1)
                    dur_b = cb_b[e_seg] - cb_b[s_seg]
                    short_mask = dur_b < 0.85
                    if not bool(short_mask.any().item()):
                        continue
                    ts_short = s_seg[short_mask]
                    # Check if any adjacent onset row lies within [ts-18, ts-2] or [ts+2, ts+18] (<= 180 ms stream!)
                    l_hi = torch.clamp(ts_short - 2, min=0)
                    l_lo = torch.clamp(ts_short - 19, min=0)
                    l_cnt = torch.where(ts_short >= 2, rcs_b[l_hi] - torch.where(ts_short >= 19, rcs_b[l_lo], 0), 0)
                    r_lo = torch.clamp(ts_short + 1, max=valid_len - 1)
                    r_hi = torch.clamp(ts_short + 18, max=valid_len - 1)
                    r_cnt = rcs_b[r_hi] - rcs_b[r_lo]
                    n_stream_stub += int(((l_cnt + r_cnt) >= 1).sum().item())
                rate = float(n_stream_stub) / float(n_notes_b[b_i].item())
                stub_vals.append(float(math.tanh(25.0 * rate)))
            g_stream_stub_ln = torch.tensor(stub_vals, device=x_feat.device, dtype=torch.float32).clamp(0.0, 1.0)
        else:
            g_stream_stub_ln = torch.zeros(bsz, device=x_feat.device, dtype=torch.float32)

    g_struct = torch.stack(
        [
            g_sec_contrast,
            g_sec_consist,
            g_mech_loop,
            g_loop_peak,
            g_accent,
            g_dens_std,
            g_alt_anchor,
            g_stream_stub_ln,
        ],
        dim=-1,
    )
    base_30 = torch.cat([c_norm, c_db_norm, g_struct], dim=-1)  # (B, 30)
    if int(global_align_dim) <= _GLOBAL_ALIGN_DIM:
        return base_30

    # v4.2 extra global features [30..31]: fast_vibro_score & drumless_4k_excess
    with torch.no_grad():
        on4_b = (x32[:, :, 10:14] > 0.35) & mask_bool.unsqueeze(-1)
        prev_on4 = F.pad(on4_b[:, :-1, :], (0, 0, 1, 0), value=False)
        hits4 = on4_b & (~prev_on4)
        vibro_scores: list[float] = []
        for b_i in range(bsz):
            v_len = int(mask_bool[b_i].long().sum().item())
            worst_st = 0
            if v_len > 1:
                for li in range(4):
                    idx_h = torch.nonzero(hits4[b_i, :v_len, li], as_tuple=False).squeeze(-1)
                    n_h = int(idx_h.numel())
                    if n_h < 3:
                        continue
                    diffs = (idx_h[1:] - idx_h[:-1]).cpu().numpy()
                    cur = 1
                    for df in diffs:
                        cur = cur + 1 if (0 < int(df) <= 8) else 1  # <= 80 ms @ 100 Hz
                        if cur > worst_st:
                            worst_st = cur
            vibro_scores.append(float(np.clip((float(worst_st) - 2.0) / 5.0, 0.0, 1.0)))
        g_fast_vibro = torch.tensor(vibro_scores, device=x_feat.device, dtype=torch.float32)

        if x_feat.shape[2] >= CRITIC_IN_CHANNELS_V42:
            pg = x32[:, :, 24]
            row_hits = hits4.sum(dim=-1)
            is_row_h = (row_hits >= 1) & mask_bool
            is_4k_h = (row_hits >= 4) & mask_bool
            drumless = (pg < 0.25) & mask_bool
            dl_rows = (is_row_h & drumless).float().sum(dim=1)
            dl_4k = (is_4k_h & drumless).float().sum(dim=1)
            g_drumless_4k = torch.where(
                dl_rows >= 15.0,
                (dl_4k / dl_rows.clamp(min=1.0)).clamp(0.0, 1.0),
                torch.zeros_like(dl_rows),
            )
        else:
            g_drumless_4k = torch.zeros(bsz, device=x_feat.device, dtype=torch.float32)

    base_32 = torch.cat([base_30, g_fast_vibro.unsqueeze(-1), g_drumless_4k.unsqueeze(-1)], dim=-1)  # (B, 32)
    if int(global_align_dim) <= _GLOBAL_ALIGN_DIM_V42:
        return base_32

    # v4.3 extra global features [32..34]: fast_minijack_ratio, structure_boundary_alignment, section_density_contrast_sf
    with torch.no_grad():
        # Single batched GPU->CPU transfer avoids 2*B CUDA sync stalls per step
        hits4_np = hits4.detach().cpu().numpy()  # (B, T, 4) bool
        v_lens = mask_bool.long().sum(dim=1).detach().cpu().tolist()
        mj_vals: list[float] = []
        for b_i in range(bsz):
            v_len = int(v_lens[b_i])
            if v_len <= 1:
                mj_vals.append(0.0)
                continue
            h_b = hits4_np[b_i, :v_len]  # (T_v, 4)
            r_idx = np.flatnonzero(np.any(h_b, axis=-1))
            if r_idx.size < 2:
                mj_vals.append(0.0)
                continue
            r_lanes = h_b[r_idx]
            r_dt = r_idx[1:] - r_idx[:-1]
            r_ov = np.any(r_lanes[:-1] & r_lanes[1:], axis=-1)
            mj_vals.append(float(np.mean(r_ov & (r_dt > 0) & (r_dt <= 12))))
        g_fast_mj = torch.tensor(mj_vals, device=x_feat.device, dtype=torch.float32)

        if x_feat.shape[2] >= CRITIC_IN_CHANNELS_V43:
            c_dens = x32[:, :, 22]
            sf_probs = x32[:, :, 25:33]
            sf_bnd = x32[:, :, 33]
            # 1) Structure boundary alignment: density step across +/-1.5s vs boundary_prob
            shift_f = min(150, max(1, x32.shape[1] // 4))
            if x32.shape[1] > 2 * shift_f:
                d_step = (c_dens[:, shift_f:] - c_dens[:, :-shift_f]).abs()
                bnd_mid = sf_bnd[:, shift_f // 2 : shift_f // 2 + d_step.shape[1]]
                m_mid = mask_bool[:, shift_f:].float()
                w_bnd = (bnd_mid > 0.25).float() * bnd_mid * m_mid
                w_oth = (bnd_mid <= 0.15).float() * m_mid
                has_bnd = w_bnd.sum(dim=1) > 0.5
                s_bnd = (d_step * w_bnd).sum(dim=1) / w_bnd.sum(dim=1).clamp(min=1e-4)
                s_oth = (d_step * w_oth).sum(dim=1) / w_oth.sum(dim=1).clamp(min=1e-4)
                raw_align = s_bnd / (s_bnd + s_oth + 1e-4)
                g_bnd_align = torch.where(has_bnd, raw_align.clamp(0.0, 1.0), torch.full_like(raw_align, 0.5))
            else:
                g_bnd_align = torch.full((bsz,), 0.5, device=x_feat.device, dtype=torch.float32)

            # 2) Section density contrast across 8 SongFormer functional section classes
            m_f = mask_bool.float().unsqueeze(-1)
            p_w = sf_probs * m_f  # (B, T, 8)
            p_mass = p_w.sum(dim=1)  # (B, 8)
            sec_mean_d = (p_w * c_dens.unsqueeze(-1)).sum(dim=1) / p_mass.clamp(min=1e-4)
            sec_present = p_mass >= 100.0  # >= 1.0s presence
            n_pres = sec_present.float().sum(dim=1)
            sec_w = sec_present.float() / n_pres.clamp(min=1.0).unsqueeze(-1)
            mean_all = (sec_mean_d * sec_w).sum(dim=1, keepdim=True)
            sec_var = ((sec_mean_d - mean_all).pow(2) * sec_w).sum(dim=1)
            g_sec_contrast = torch.where(
                n_pres >= 2.0,
                sec_var.clamp(min=0.0).sqrt().clamp(0.0, 1.5),
                torch.zeros_like(n_pres),
            )
        else:
            g_bnd_align = torch.full((bsz,), 0.5, device=x_feat.device, dtype=torch.float32)
            g_sec_contrast = torch.zeros(bsz, device=x_feat.device, dtype=torch.float32)

    base_35 = torch.cat(
        [base_32, g_fast_mj.unsqueeze(-1), g_bnd_align.unsqueeze(-1), g_sec_contrast.unsqueeze(-1)],
        dim=-1,
    )  # (B, 35)
    if int(global_align_dim) <= _GLOBAL_ALIGN_DIM_V43:
        return base_35

    # v4.4 extra global features [35..36]: subbeat_accent_fidelity & beat_gated_motif_consistency
    if extra_global_v44 is not None:
        ext = extra_global_v44.to(device=x_feat.device, dtype=torch.float32)
        if ext.ndim != 2 or ext.shape != (bsz, 2):
            raise ValueError(f"extra_global_v44 must have shape ({bsz}, 2), got {tuple(ext.shape)}")
        g_subbeat = ext[:, 0].clamp(0.0, 1.0)
        g_motif = ext[:, 1].clamp(0.0, 1.0)
    else:
        # Pure-x_feat exact pad-invariant fallback when forward() is called with 5 standard args
        with torch.no_grad():
            if x_feat.shape[2] >= CRITIC_IN_CHANNELS_V44:
                d_kick = F.relu(x32[:, :, 34])
                d_snare = F.relu(x32[:, :, 35])
                has_d3 = ((d_kick + d_snare).sum(dim=1) > 1e-4).unsqueeze(1)
                d_imp_3b = 0.55 * d_kick + 0.45 * d_snare
                d_imp_mix = 0.55 * x32[:, :, 0] + 0.45 * (0.35 * x32[:, :, 1] + 0.65 * x32[:, :, 2])
                d_imp = torch.where(has_d3, d_imp_3b, d_imp_mix) * mask_f
            else:
                d_imp = (0.55 * x32[:, :, 0] + 0.45 * (0.35 * x32[:, :, 1] + 0.65 * x32[:, :, 2])) * mask_f
            d_pad = F.pad(d_imp.unsqueeze(1), (1, 1), mode="constant", value=0.0)
            d_loc = F.max_pool1d(d_pad, kernel_size=3, stride=1, padding=0).squeeze(1) * mask_f
            w_sub = is_row.to(dtype=torch.float32) * mask_f
            w_sub_sum = w_sub.sum(dim=1).clamp(min=1.0)
            m_ro = (r_sum * w_sub).sum(dim=1) / w_sub_sum
            m_di = (d_loc * w_sub).sum(dim=1) / w_sub_sum
            dro = (r_sum - m_ro.unsqueeze(1)) * w_sub
            ddi = (d_loc - m_di.unsqueeze(1)) * w_sub
            vro = (dro * dro).sum(dim=1) / w_sub_sum
            vdi = (ddi * ddi).sum(dim=1) / w_sub_sum
            cov_rd = (dro * ddi).sum(dim=1) / w_sub_sum
            corr_rd = torch.where(
                (w_sub_sum >= 4.0) & (vro > 1e-6) & (vdi > 1e-6),
                cov_rd / torch.sqrt(vro.clamp(min=1e-6) * vdi.clamp(min=1e-6)),
                torch.zeros(bsz, device=x_feat.device, dtype=torch.float32),
            ).clamp(-1.0, 1.0)
            g_subbeat = (0.5 * (1.0 + corr_rd)).clamp(0.0, 1.0)

            w_hi_rep = (x32[:, :, 9] >= 0.90).to(dtype=torch.float32) * mask_f
            w_hi_sum = w_hi_rep.sum(dim=1)
            g_motif = torch.where(
                w_hi_sum > 0.5,
                (x32[:, :, 21] * w_hi_rep).sum(dim=1) / w_hi_sum.clamp(min=1.0),
                torch.full((bsz,), 0.5, device=x_feat.device, dtype=torch.float32),
            ).clamp(0.0, 1.0)

    return torch.cat([base_35, g_subbeat.unsqueeze(-1), g_motif.unsqueeze(-1)], dim=-1)  # (B, 37)


class CraftCriticV4(nn.Module):
    """~2.89M 50Hz-backbone 6-block ConvNeXt-ResNet + Dual MIL + Global Align Craft Critic."""

    def __init__(
        self,
        *,
        in_channels: int = CRITIC_IN_CHANNELS,
        global_align_dim: int = _GLOBAL_ALIGN_DIM,
        num_style_tokens: int = NUM_STYLE_TOKENS,
        style_vocab_version: str = "v4.2",
        d_model: int = 256,
        d_ff: int = 768,
        cond_dim: int = 128,
        dilations: Sequence[int] = (1, 2, 4, 8, 16, 32),
        dropout: float = 0.05,
        grad_checkpoint: bool = True,
        temperature: float = 1.0,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.global_align_dim = int(global_align_dim)
        self.num_style_tokens = int(num_style_tokens)
        self.style_vocab_version = str(style_vocab_version)
        self.d_model = int(d_model)
        self.d_ff = int(d_ff)
        self.cond_dim = int(cond_dim)
        self.dilations = tuple(int(d) for d in dilations)
        self.dropout = float(dropout)
        self.grad_checkpoint = bool(grad_checkpoint)
        self.temperature = float(temperature)

        self.diff_emb = nn.Embedding(NUM_DIFF_TOKENS, self.cond_dim)
        self.mode_emb = nn.Embedding(NUM_MODE_TOKENS, self.cond_dim)
        self.style_emb = nn.Embedding(self.num_style_tokens, self.cond_dim)
        self.cond_norm = nn.LayerNorm(self.cond_dim)

        # Single stride-2 stem directly to 50 Hz (zero 100 Hz pre-stem bloat!)
        # Bounded 0.5*tanh FiLM across all 6 blocks lets local flow detectors respect chordjack/minijack style
        # while LayerNorm(cond) + tanh bound prevent FiLM explosion on rare multi-tag combinations!
        self.stem = nn.Conv1d(self.in_channels, self.d_model, kernel_size=5, stride=2, padding=2)
        self.blocks = nn.ModuleList(
            [
                _ConvNeXtBlock1D(
                    self.d_model,
                    self.d_ff,
                    self.cond_dim,
                    d,
                    dropout=self.dropout,
                    use_film=True,
                )
                for d in self.dilations
            ]
        )

        self.attn_scorer = nn.Linear(self.d_model, 1)
        # Regularized bottleneck prevents any single g_align scalar from hijacking the ConvNeXt backbone!
        self.g_align_proj = nn.Sequential(
            nn.LayerNorm(self.global_align_dim),
            nn.Dropout(0.05),
            nn.Linear(self.global_align_dim, 32),
            nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(2 * self.d_model + 32, 128),
            nn.SiLU(),
            nn.Dropout(self.dropout),
            nn.Linear(128, 1),
        )

    def config_dict(self) -> dict[str, Any]:
        """Plain JSON-primitive config dict safe for torch.load(..., weights_only=True)."""
        out: dict[str, Any] = {
            "in_channels": self.in_channels,
            "d_model": self.d_model,
            "d_ff": self.d_ff,
            "cond_dim": self.cond_dim,
            "dilations": list(self.dilations),
            "dropout": self.dropout,
            "grad_checkpoint": self.grad_checkpoint,
        }
        if self.global_align_dim != _GLOBAL_ALIGN_DIM:
            out["global_align_dim"] = self.global_align_dim
        if self.num_style_tokens != NUM_STYLE_TOKENS or self.style_vocab_version != "v4.2":
            out["num_style_tokens"] = self.num_style_tokens
            out["style_vocab_version"] = self.style_vocab_version
        return out

    def forward(
        self,
        x_feat: torch.Tensor,
        valid_mask: torch.Tensor,
        diff_ids: torch.Tensor,
        mode_ids: torch.Tensor,
        style_ids: torch.Tensor,
        *,
        extra_global_v44: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass returning uncalibrated scalar logits of shape (B,)."""
        if x_feat.ndim != 3 or x_feat.shape[2] != self.in_channels:
            raise ValueError(f"Expected x_feat shape (B, T, {self.in_channels}), got {tuple(x_feat.shape)}")
        t_len = int(x_feat.shape[1])
        if t_len == 0 or t_len > MAX_CRITIC_FRAMES:
            raise ValueError(f"CraftCriticV4 requires 1 <= T <= {MAX_CRITIC_FRAMES}, got T={t_len}")

        mask_bool = valid_mask.to(dtype=torch.bool)
        if mask_bool.shape != (x_feat.shape[0], t_len):
            raise ValueError(f"valid_mask shape {tuple(mask_bool.shape)} != {(x_feat.shape[0], t_len)}")

        # Condition embedding: diff + mode + mean_pool(style)
        s_valid = (style_ids >= 0).to(dtype=x_feat.dtype)
        s_safe = style_ids.clamp(min=0)
        s_emb = self.style_emb(s_safe) * s_valid.unsqueeze(-1)
        s_pool = s_emb.sum(dim=1) / s_valid.sum(dim=1, keepdim=True).clamp(min=1.0)
        cond = self.cond_norm(self.diff_emb(diff_ids) + self.mode_emb(mode_ids) + s_pool)

        # Zero-channel differentiable global alignment & structural/flow coherence summary
        g_align = _compute_global_align_features(
            x_feat,
            mask_bool,
            global_align_dim=self.global_align_dim,
            extra_global_v44=extra_global_v44,
        )

        # Zero padded input timesteps BEFORE stride-2 stem (exact pad invariance!)
        mask_100_f = mask_bool.unsqueeze(1).to(dtype=x_feat.dtype)
        x_clean = x_feat.transpose(1, 2) * mask_100_f
        h = self.stem(x_clean)  # (B, d_model, L_50)

        # Exact stride-2 valid mask at 50 Hz
        valid_lens_100 = mask_bool.long().sum(dim=1)
        valid_lens_50 = (valid_lens_100 + 1) // 2
        l_50 = int(h.shape[2])
        pos_50 = torch.arange(l_50, device=h.device).unsqueeze(0)
        mask_50 = pos_50 < valid_lens_50.unsqueeze(1)
        # Guard against an all-False degenerate mask
        mask_50 = mask_50 | (pos_50 == 0)
        mask_f = mask_50.unsqueeze(1).to(dtype=h.dtype)
        h = h * mask_f

        for block in self.blocks:
            if self.training and self.grad_checkpoint:
                h = grad_ckpt(block, h, mask_f, cond, use_reentrant=False)
            else:
                h = block(h, mask_f, cond)

        # Dual Masked-Attention-Mean + Masked-Max MIL Pooling in float32 (AMP-overflow-safe)
        h_f32 = h.float()
        attn_logits = self.attn_scorer(h.transpose(1, 2)).squeeze(-1).float()
        attn_logits = attn_logits.masked_fill(~mask_50, -1e9)
        attn_w = torch.softmax(attn_logits, dim=-1)
        attn_mean = torch.sum(h_f32 * attn_w.unsqueeze(1), dim=-1)

        h_max_in = h_f32.masked_fill(~mask_50.unsqueeze(1), -1e9)
        masked_max = h_max_in.max(dim=-1).values

        g_emb = self.g_align_proj(g_align.to(dtype=self.head[0].weight.dtype))
        pooled = torch.cat([attn_mean.to(dtype=g_emb.dtype), masked_max.to(dtype=g_emb.dtype), g_emb], dim=-1)
        return self.head(pooled).squeeze(-1)

    @torch.no_grad()
    def score_logit(
        self,
        chart: EvalChart,
        salience: AudioSalience,
        audio_ssm: AudioSSMResult,
        *,
        ssm_beat_grid: BeatGrid | None = None,
        ssm_crop_offset_ms: float = 0.0,
        structure: StructureFeatures | None = None,
        drums_3band_100hz: np.ndarray | None = None,
        matched_prior_beat_sim: np.ndarray | None = None,
    ) -> float:
        """Compute uncalibrated scalar logit for a single EvalChart."""
        device = next(self.parameters()).device
        feat = build_critic_frame_features(
            chart,
            salience,
            audio_ssm,
            ssm_beat_grid=ssm_beat_grid,
            ssm_crop_offset_ms=ssm_crop_offset_ms,
            structure=structure,
            drums_3band_100hz=drums_3band_100hz,
            in_channels=self.in_channels,
        )
        x = torch.from_numpy(feat).unsqueeze(0).to(device=device)
        m = torch.ones((1, feat.shape[0]), dtype=torch.bool, device=device)
        d_id = torch.tensor([encode_sunny_diff_token(chart.target_sunny_sr)], dtype=torch.long, device=device)
        mo_id = torch.tensor([encode_mode_token(chart.rc_ln_mode)], dtype=torch.long, device=device)
        s_toks = chart.effective_style_tokens if self.style_vocab_version in ("v4.3", "v4.4") else chart.style_tags
        st_ids = torch.tensor(
            [encode_style_tokens(s_toks, style_vocab_version=self.style_vocab_version)],
            dtype=torch.long,
            device=device,
        )
        extra_v44: torch.Tensor | None = None
        if self.global_align_dim >= _GLOBAL_ALIGN_DIM_V44:
            g_sub = compute_subbeat_accent_fidelity(chart, salience, drums_3band_100hz=drums_3band_100hz)
            g_mot = compute_beat_gated_motif_consistency(
                chart,
                audio_ssm,
                matched_prior_beat_sim=matched_prior_beat_sim,
                ssm_beat_grid=ssm_beat_grid,
                ssm_crop_offset_ms=ssm_crop_offset_ms,
            )
            extra_v44 = torch.tensor([[g_sub, g_mot]], dtype=torch.float32, device=device)
        was_training = self.training
        self.eval()
        try:
            logit = self.forward(x, m, d_id, mo_id, st_ids, extra_global_v44=extra_v44)
        finally:
            if was_training:
                self.train()
        return float(logit.item())

    @torch.no_grad()
    def score(
        self,
        chart: EvalChart,
        salience: AudioSalience,
        audio_ssm: AudioSSMResult,
        *,
        ssm_beat_grid: BeatGrid | None = None,
        ssm_crop_offset_ms: float = 0.0,
        structure: StructureFeatures | None = None,
        drums_3band_100hz: np.ndarray | None = None,
        matched_prior_beat_sim: np.ndarray | None = None,
    ) -> float:
        """Return calibrated R_craft probability sigmoid(logit / T_cal) in [0, 1]."""
        logit = self.score_logit(
            chart,
            salience,
            audio_ssm,
            ssm_beat_grid=ssm_beat_grid,
            ssm_crop_offset_ms=ssm_crop_offset_ms,
            structure=structure,
            drums_3band_100hz=drums_3band_100hz,
            matched_prior_beat_sim=matched_prior_beat_sim,
        )
        if not math.isfinite(logit):
            raise ValueError(f"CraftCriticV4 produced non-finite logit={logit!r}")
        temp = max(float(self.temperature), 1e-4)
        scaled = max(-40.0, min(40.0, logit / temp))
        return float(1.0 / (1.0 + math.exp(-scaled)))

    def save_checkpoint(self, path: Path) -> Path:
        """Atomically save weights_only-compatible checkpoint with plain-dict config & T_cal."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "v4.0",
            "config": self.config_dict(),
            "temperature": float(self.temperature),
            "weights": {k: v.detach().cpu() for k, v in self.state_dict().items()},
        }
        tmp_path = out_path.parent / f".{out_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            torch.save(payload, tmp_path)
            os.replace(tmp_path, out_path)
        except Exception:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            raise
        return out_path

    @classmethod
    def from_checkpoint(
        cls,
        path: Path,
        *,
        device: str | torch.device = "cpu",
        weights_only: bool = True,
    ) -> CraftCriticV4:
        """Load CraftCriticV4 checkpoint safely with weights_only=True by default."""
        ckpt = torch.load(Path(path), map_location="cpu", weights_only=weights_only)
        if not isinstance(ckpt, dict) or ckpt.get("schema_version") != "v4.0":
            raise ValueError(f"Invalid CraftCriticV4 checkpoint schema_version={ckpt.get('schema_version')!r}")
        cfg = ckpt["config"]
        model = cls(
            in_channels=int(cfg.get("in_channels", CRITIC_IN_CHANNELS)),
            global_align_dim=int(cfg.get("global_align_dim", _GLOBAL_ALIGN_DIM)),
            num_style_tokens=int(cfg.get("num_style_tokens", NUM_STYLE_TOKENS)),
            style_vocab_version=str(cfg.get("style_vocab_version", "v4.2")),
            d_model=int(cfg["d_model"]),
            d_ff=int(cfg["d_ff"]),
            cond_dim=int(cfg["cond_dim"]),
            dilations=tuple(int(d) for d in cfg["dilations"]),
            dropout=float(cfg.get("dropout", 0.0)),
            grad_checkpoint=bool(cfg.get("grad_checkpoint", False)),
            temperature=float(ckpt.get("temperature", 1.0)),
        )
        model.load_state_dict(ckpt["weights"], strict=True)
        model.to(device)
        model.eval()
        return model


def expand_critic_v40_to_v42(
    src_state: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Expand a v4.0/v4.1 CraftCriticV4 state_dict (23ch/30align) to v4.2 (25ch/32align) via zero-init."""
    out = {k: v.detach().clone() for k, v in src_state.items()}
    if "stem.weight" in out and int(out["stem.weight"].shape[1]) == CRITIC_IN_CHANNELS:
        w = out["stem.weight"]
        w_new = w.new_zeros((w.shape[0], CRITIC_IN_CHANNELS_V42, w.shape[2]))
        w_new[:, :CRITIC_IN_CHANNELS, :] = w
        out["stem.weight"] = w_new
    if "g_align_proj.0.weight" in out and int(out["g_align_proj.0.weight"].shape[0]) == _GLOBAL_ALIGN_DIM:
        ln_w = out["g_align_proj.0.weight"]
        ln_b = out["g_align_proj.0.bias"]
        nw = ln_w.new_ones((_GLOBAL_ALIGN_DIM_V42,))
        nb = ln_b.new_zeros((_GLOBAL_ALIGN_DIM_V42,))
        nw[:_GLOBAL_ALIGN_DIM] = ln_w
        nb[:_GLOBAL_ALIGN_DIM] = ln_b
        out["g_align_proj.0.weight"] = nw
        out["g_align_proj.0.bias"] = nb
    if "g_align_proj.2.weight" in out and int(out["g_align_proj.2.weight"].shape[1]) == _GLOBAL_ALIGN_DIM:
        gw = out["g_align_proj.2.weight"]
        gw_new = gw.new_zeros((gw.shape[0], _GLOBAL_ALIGN_DIM_V42))
        gw_new[:, :_GLOBAL_ALIGN_DIM] = gw
        out["g_align_proj.2.weight"] = gw_new
    return out


def expand_critic_to_v43(
    src_state: Mapping[str, torch.Tensor],
    *,
    num_style_tokens: int = NUM_STYLE_TOKENS_V43,
) -> dict[str, torch.Tensor]:
    """Expand a v4.0/v4.2 CraftCriticV4 state_dict (23/25ch, 30/32align) to v4.3 (34ch, 35align) via zero-init."""
    out = {k: v.detach().clone() for k, v in src_state.items()}
    if "stem.weight" in out and int(out["stem.weight"].shape[1]) < CRITIC_IN_CHANNELS_V43:
        w = out["stem.weight"]
        old_c = int(w.shape[1])
        w_new = w.new_zeros((w.shape[0], CRITIC_IN_CHANNELS_V43, w.shape[2]))
        w_new[:, :old_c, :] = w
        out["stem.weight"] = w_new
    if "g_align_proj.0.weight" in out and int(out["g_align_proj.0.weight"].shape[0]) < _GLOBAL_ALIGN_DIM_V43:
        ln_w = out["g_align_proj.0.weight"]
        ln_b = out["g_align_proj.0.bias"]
        old_g = int(ln_w.shape[0])
        nw = ln_w.new_ones((_GLOBAL_ALIGN_DIM_V43,))
        nb = ln_b.new_zeros((_GLOBAL_ALIGN_DIM_V43,))
        nw[:old_g] = ln_w
        nb[:old_g] = ln_b
        out["g_align_proj.0.weight"] = nw
        out["g_align_proj.0.bias"] = nb
    if "g_align_proj.2.weight" in out and int(out["g_align_proj.2.weight"].shape[1]) < _GLOBAL_ALIGN_DIM_V43:
        gw = out["g_align_proj.2.weight"]
        old_g = int(gw.shape[1])
        gw_new = gw.new_zeros((gw.shape[0], _GLOBAL_ALIGN_DIM_V43))
        gw_new[:, :old_g] = gw
        out["g_align_proj.2.weight"] = gw_new
    if "style_emb.weight" in out and int(out["style_emb.weight"].shape[0]) != int(num_style_tokens):
        old_se = out["style_emb.weight"]
        se_new = old_se.new_zeros((int(num_style_tokens), old_se.shape[1]))
        se_new[0] = old_se[0]
        nn.init.normal_(se_new[1:], mean=0.0, std=0.02)
        out["style_emb.weight"] = se_new
    return out


def expand_critic_to_v44(
    src_state: Mapping[str, torch.Tensor],
    *,
    num_style_tokens: int = NUM_STYLE_TOKENS_V43,
) -> dict[str, torch.Tensor]:
    """Expand a v4.0/v4.2/v4.3 CraftCriticV4 state_dict (23/25/34ch, 30/32/35d) to v4.4 (37ch, 37d)."""
    out = {k: v.detach().clone() for k, v in src_state.items()}
    if "stem.weight" in out and int(out["stem.weight"].shape[1]) < CRITIC_IN_CHANNELS_V44:
        w = out["stem.weight"]
        old_c = int(w.shape[1])
        w_new = w.new_zeros((w.shape[0], CRITIC_IN_CHANNELS_V44, w.shape[2]))
        w_new[:, :old_c, :] = w
        out["stem.weight"] = w_new
    if "g_align_proj.0.weight" in out and int(out["g_align_proj.0.weight"].shape[0]) < _GLOBAL_ALIGN_DIM_V44:
        ln_w = out["g_align_proj.0.weight"]
        ln_b = out["g_align_proj.0.bias"]
        old_g = int(ln_w.shape[0])
        nw = ln_w.new_ones((_GLOBAL_ALIGN_DIM_V44,))
        nb = ln_b.new_zeros((_GLOBAL_ALIGN_DIM_V44,))
        nw[:old_g] = ln_w
        nb[:old_g] = ln_b
        out["g_align_proj.0.weight"] = nw
        out["g_align_proj.0.bias"] = nb
    if "g_align_proj.2.weight" in out and int(out["g_align_proj.2.weight"].shape[1]) < _GLOBAL_ALIGN_DIM_V44:
        gw = out["g_align_proj.2.weight"]
        old_g = int(gw.shape[1])
        gw_new = gw.new_zeros((gw.shape[0], _GLOBAL_ALIGN_DIM_V44))
        gw_new[:, :old_g] = gw
        out["g_align_proj.2.weight"] = gw_new
    if "style_emb.weight" in out and int(out["style_emb.weight"].shape[0]) != int(num_style_tokens):
        old_se = out["style_emb.weight"]
        se_new = old_se.new_zeros((int(num_style_tokens), old_se.shape[1]))
        se_new[0] = old_se[0]
        nn.init.normal_(se_new[1:], mean=0.0, std=0.02)
        out["style_emb.weight"] = se_new
    return out


# ---------------------------------------------------------------------------
# 8 Deterministic Corruption Families + Post-Edit Cleanup + Symmetric Jitter
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CorruptedSample:
    chart: EvalChart
    salience: AudioSalience
    audio_ssm: AudioSSMResult
    ssm_beat_grid: BeatGrid
    ssm_crop_offset_ms: float = 0.0
    disable_dropout_slot: Literal["diff", "style"] | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    structure: StructureFeatures | None = None


def _cleanup_notes_arrays(
    start_ms: np.ndarray,
    end_ms: np.ndarray,
    lane: np.ndarray,
    is_ln: np.ndarray,
    hitsound: np.ndarray,
    volume: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Post-edit LN-overlap & same-lane <= 2 ms collision cleanup (drops start_ms < 0)."""
    s = np.asarray(start_ms, dtype=np.float64)
    e = np.asarray(end_ms, dtype=np.float64)
    l = np.asarray(lane, dtype=np.uint8) & np.uint8(3)
    ln = np.asarray(is_ln, dtype=bool)
    hs = np.asarray(hitsound, dtype=np.uint8)
    vol = np.asarray(volume, dtype=np.uint8)

    keep = np.isfinite(s) & (s >= 0.0)
    if not np.any(keep):
        return (
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.uint8),
            np.zeros(0, dtype=bool),
            np.zeros(0, dtype=np.uint8),
            np.zeros(0, dtype=np.uint8),
        )

    s = s[keep]
    e_k = e[keep]
    e = np.where(ln[keep] & np.isfinite(e_k), np.maximum(e_k, s), s)
    l = l[keep]
    ln = ln[keep]
    hs = hs[keep]
    vol = vol[keep]

    order = np.lexsort((e, l, s))
    s = s[order]
    e = e[order]
    l = l[order]
    ln = ln[order]
    hs = hs[order]
    vol = vol[order]

    # Convert degenerate LNs (e <= s + 1.0) to Rice upfront
    degen = ln & (e <= s + 1.0)
    if np.any(degen):
        ln = ln.copy()
        e = e.copy()
        ln[degen] = False
        e[degen] = s[degen]

    # Fast per-lane collision & LN overlap cleanup (exact parity with greedy scan, 25x faster!)
    keep_mask = np.ones(s.size, dtype=bool)
    e_out = e.copy()
    ln_out = ln.copy()
    for li in range(4):
        idx_l = np.flatnonzero(l == li)
        if idx_l.size <= 1:
            continue
        s_l = s[idx_l]
        if np.any(np.diff(s_l) <= 2.0):
            # Rare collision path: greedy keep > 2.0 ms from last kept note
            surv: list[int] = [int(idx_l[0])]
            last_t = float(s_l[0])
            for pos_k in range(1, idx_l.size):
                cur_t = float(s_l[pos_k])
                if (cur_t - last_t) <= 2.0:
                    keep_mask[int(idx_l[pos_k])] = False
                else:
                    surv.append(int(idx_l[pos_k]))
                    last_t = cur_t
            idx_l = np.array(surv, dtype=np.int64)
            if idx_l.size <= 1:
                continue
        prev_idx = idx_l[:-1]
        next_idx = idx_l[1:]
        ov = ln_out[prev_idx] & (e_out[prev_idx] >= s[next_idx])
        if np.any(ov):
            ov_prev = prev_idx[ov]
            new_e = s[next_idx[ov]] - 1.0
            bad_ln = new_e <= s[ov_prev] + 1.0
            e_out[ov_prev] = np.where(bad_ln, s[ov_prev], new_e)
            ln_out[ov_prev] = ~bad_ln

    if np.all(keep_mask):
        return s, e_out, l, ln_out, hs, vol
    return s[keep_mask], e_out[keep_mask], l[keep_mask], ln_out[keep_mask], hs[keep_mask], vol[keep_mask]


def _rebuild_chart(
    base: EvalChart,
    s: np.ndarray,
    e: np.ndarray,
    l: np.ndarray,
    ln: np.ndarray,
    hs: np.ndarray,
    vol: np.ndarray,
    *,
    beat_grid: BeatGrid | None = None,
    target_sunny_sr: float | None = None,
    keep_target_sr: bool = True,
    style_tags: tuple[str, ...] | None = None,
) -> EvalChart:
    cs, ce, cl, cln, chs, cvol = _cleanup_notes_arrays(s, e, l, ln, hs, vol)
    return EvalChart(
        start_ms=cs,
        end_ms=ce,
        lane=cl,
        is_ln=cln,
        hitsound=chs,
        volume=cvol,
        beat_grid=beat_grid if beat_grid is not None else base.beat_grid,
        rc_ln_mode=base.rc_ln_mode,
        is_generated_v4_rc=base.is_generated_v4_rc,
        dan_tier=base.dan_tier,
        target_sunny_sr=base.target_sunny_sr if keep_target_sr else target_sunny_sr,
        style_tags=base.style_tags if style_tags is None else style_tags,
        has_nontrivial_hitsounds=base.has_nontrivial_hitsounds,
        style_major=base.style_major,
        style_subtype=base.style_subtype,
        style_tech=base.style_tech,
        section_overrides=base.section_overrides,
    )


def apply_symmetric_beatgrid_jitter(
    pos: EvalChart,
    neg: EvalChart,
    *,
    rng: np.random.Generator,
    p: float = 0.5,
    max_jitter_ms: float = 5.0,
) -> tuple[EvalChart, EvalChart, float]:
    """Training-only identical +/-5 ms BeatGrid-only jitter applied symmetrically to pos & neg.

    Returns ``(pos_j, neg_j, jitter_delta_ms)`` so callers can pass
    ``ssm_crop_offset_ms = -jitter_delta_ms`` on the unshifted base BeatGrid without
    triggering BeatGrid's t_bar0 +/-1 bar-index wrap.
    """
    if float(rng.random()) >= p:
        return pos, neg, 0.0
    delta = float(rng.uniform(-max_jitter_ms, max_jitter_ms))
    pos_j = replace(pos, beat_grid=pos.beat_grid.shift_offset(delta))
    neg_j = replace(neg, beat_grid=neg.beat_grid.shift_offset(delta))
    return pos_j, neg_j, delta


def _group_row_indices_2ms(start_ms: np.ndarray) -> list[list[int]]:
    if start_ms.size == 0:
        return []
    groups: list[list[int]] = [[0]]
    anchor = float(start_ms[0])
    for i in range(1, start_ms.size):
        t = float(start_ms[i])
        if (t - anchor) <= 2.0:
            groups[-1].append(i)
        else:
            groups.append([i])
            anchor = t
    return groups


def _corrupt_time_shift(
    chart: EvalChart,
    salience: AudioSalience,
    audio_ssm: AudioSSMResult,
    rng: np.random.Generator,
) -> CorruptedSample:
    sign = -1.0 if float(rng.random()) < 0.5 else 1.0
    delta = sign * float(rng.uniform(25.0, 65.0))
    # Spec exact 50/50 split: joint (chart + beat_grid) audio sync drift vs note-only off-grid drift
    joint_shift = bool(float(rng.random()) < 0.50)
    dur_ms = float(salience.times_ms[-1]) if salience.times_ms.size > 0 else float(np.max(chart.end_ms) + 100.0)

    s = chart.start_ms.astype(np.float64).copy()
    e = chart.end_ms.astype(np.float64).copy()
    if joint_shift:
        s = s + delta
        e = e + delta
        # Ensure we don't drop all notes if delta < 0 near t=0
        if np.all(s < 0.0):
            s = chart.start_ms.astype(np.float64) + abs(delta)
            e = chart.end_ms.astype(np.float64) + abs(delta)
            delta = abs(delta)
        new_grid = chart.beat_grid.shift_offset(delta)
        neg = _rebuild_chart(chart, s, e, chart.lane, chart.is_ln, chart.hitsound, chart.volume, beat_grid=new_grid)
        # Use base chart.beat_grid with crop offset -delta so bar_broadcast_ssm transitions
        # align strictly with neg.beat_grid barlines WITHOUT BeatGrid t_bar0 +/-1 bar wrap!
        return CorruptedSample(
            chart=neg,
            salience=salience,
            audio_ssm=audio_ssm,
            ssm_beat_grid=chart.beat_grid,
            ssm_crop_offset_ms=-delta,
            meta={"joint_shift": True, "delta_ms": delta},
        )

    # Note-only off-grid shift (30% adds per-note jitter +/-8 ms)
    if float(rng.random()) < 0.30:
        jitter = rng.uniform(-8.0, 8.0, size=s.size)
        s = np.clip(s + delta + jitter, 0.0, max(dur_ms, 1.0))
        e = np.where(chart.is_ln, np.maximum(s + (chart.end_ms - chart.start_ms), s + 5.0), s)
    else:
        s = s + delta
        e = e + delta
        if np.all(s < 0.0):
            s = chart.start_ms.astype(np.float64) + abs(delta)
            e = chart.end_ms.astype(np.float64) + abs(delta)
            delta = abs(delta)
    neg = _rebuild_chart(chart, s, e, chart.lane, chart.is_ln, chart.hitsound, chart.volume)
    return CorruptedSample(
        chart=neg,
        salience=salience,
        audio_ssm=audio_ssm,
        ssm_beat_grid=chart.beat_grid,
        meta={"joint_shift": False, "delta_ms": delta},
    )


def _corrupt_chorus_hole(
    chart: EvalChart,
    salience: AudioSalience,
    audio_ssm: AudioSSMResult,
    rng: np.random.Generator,
) -> CorruptedSample:
    grid = chart.beat_grid
    s = chart.start_ms.astype(np.float64)
    e = chart.end_ms.astype(np.float64)
    if s.size <= 4:
        return _corrupt_time_shift(chart, salience, audio_ssm, rng)

    first_b = float(grid.ms_to_beat(float(s[0])))
    last_b = float(grid.ms_to_beat(float(s[-1])))
    note_beats = np.sort(grid.ms_to_beat(s))
    skel_beats = (
        np.sort(grid.ms_to_beat(salience.skeleton_times_ms))
        if salience.skeleton_times_ms.size > 0
        else np.zeros(0, dtype=np.float64)
    )
    has_times = salience.times_ms.size > 0
    act_cs = (
        np.concatenate(([0], np.cumsum(salience.active_mask.astype(np.int32))))
        if has_times
        else np.zeros(1, dtype=np.int32)
    )

    chosen_window: tuple[float, float] | None = None
    widths = [float(rng.uniform(3.0, 8.0)), 6.0, 8.0, 10.0]
    for w_beats in widths:
        if last_b - first_b <= w_beats + 1.0:
            continue
        cand_starts = np.arange(first_b + 0.5, last_b - w_beats - 0.5, 1.0, dtype=np.float64)
        if cand_starts.size == 0:
            continue
        cand_ends = cand_starts + w_beats
        n_in = np.searchsorted(note_beats, cand_ends, side="right") - np.searchsorted(note_beats, cand_starts, side="left")
        ok = (n_in >= 12) & (n_in < s.size - 2)
        if not np.any(ok):
            continue
        if skel_beats.size > 0:
            n_skel = np.searchsorted(skel_beats, cand_ends, side="right") - np.searchsorted(skel_beats, cand_starts, side="left")
            ok &= n_skel >= int(math.floor(w_beats))
            if not np.any(ok):
                continue
        t0s = grid.beat_to_ms(cand_starts[ok])
        t1s = grid.beat_to_ms(cand_ends[ok])
        if has_times:
            f0s = np.searchsorted(salience.times_ms, t0s, side="left")
            f1s = np.searchsorted(salience.times_ms, t1s, side="right")
            spans = np.maximum(f1s - f0s, 1)
            act_ok = (f1s > f0s) & (((act_cs[f1s] - act_cs[f0s]) / spans) >= 0.70)
            if not np.any(act_ok):
                continue
            t0s = t0s[act_ok]
            t1s = t1s[act_ok]
        pick = int(rng.integers(0, t0s.size))
        chosen_window = (float(t0s[pick]), float(t1s[pick]))
        break

    if chosen_window is None:
        # Vectorized fallback: densest interior window keeping >= 2 notes outside (never a 0-note no-op!)
        w_b = min(4.0, max(1.5, 0.35 * (last_b - first_b)))
        best_pair: tuple[float, float] | None = None
        if last_b - first_b > w_b + 0.5:
            scan_starts = np.arange(first_b + 0.25, last_b - w_b - 0.25, 0.5, dtype=np.float64)
            if scan_starts.size > 0:
                scan_ends = scan_starts + w_b
                cnts = np.searchsorted(note_beats, scan_ends, side="right") - np.searchsorted(
                    note_beats, scan_starts, side="left"
                )
                valid_c = (cnts >= 1) & (cnts <= s.size - 2)
                if np.any(valid_c):
                    idx_valid = np.flatnonzero(valid_c)
                    best_i = int(idx_valid[int(np.argmax(cnts[valid_c]))])
                    best_pair = (
                        float(grid.beat_to_ms(float(scan_starts[best_i]))),
                        float(grid.beat_to_ms(float(scan_ends[best_i]))),
                    )
        if best_pair is not None:
            chosen_window = best_pair
        else:
            mid_idx = s.size // 2
            lo_idx = max(1, mid_idx - max(1, s.size // 8))
            hi_idx = min(s.size - 2, mid_idx + max(1, s.size // 8))
            chosen_window = (float(s[lo_idx]), float(s[hi_idx]))

    h0, h1 = chosen_window
    drop = (s >= h0) & (s <= h1)
    keep = ~drop
    if not np.any(keep) or not np.any(drop):
        return _corrupt_time_shift(chart, salience, audio_ssm, rng)

    ns = s[keep].copy()
    ne = e[keep].copy()
    nln = chart.is_ln[keep].copy()
    cross = nln & (ns < h0) & (ne > h0)
    if np.any(cross):
        ne[cross] = h0 - 1.0
        bad = cross & (ne <= ns + 1.0)
        nln[bad] = False
        ne[bad] = ns[bad]

    neg = _rebuild_chart(
        chart,
        ns,
        ne,
        chart.lane[keep],
        nln,
        chart.hitsound[keep],
        chart.volume[keep],
    )
    return CorruptedSample(
        chart=neg,
        salience=salience,
        audio_ssm=audio_ssm,
        ssm_beat_grid=chart.beat_grid,
        meta={"hole_ms": chosen_window},
    )


def _corrupt_air_stuffing(
    chart: EvalChart,
    salience: AudioSalience,
    audio_ssm: AudioSSMResult,
    rng: np.random.Generator,
) -> CorruptedSample:
    grid = chart.beat_grid
    s = chart.start_ms.astype(np.float64)
    rows = _group_row_indices_2ms(s)
    r_times = np.array([float(s[g[0]]) for g in rows], dtype=np.float64) if rows else np.zeros(0)

    add_s: list[float] = []
    add_l: list[int] = []

    # 1) Quiet spans (active_mask == False)
    dur_ms = float(salience.times_ms[-1]) if salience.times_ms.size > 0 else float(s[-1])
    if salience.times_ms.size > 0 and np.any(~salience.active_mask):
        inact = ~salience.active_mask
        padded = np.concatenate(([False], inact, [False]))
        diff = np.diff(padded.astype(np.int8))
        st = np.flatnonzero(diff == 1)
        en = np.flatnonzero(diff == -1) - 1
        for a, b in zip(st, en):
            t0 = float(salience.times_ms[int(a)])
            t1 = float(salience.times_ms[int(b)])
            if t1 - t0 >= 250.0:
                b0 = float(grid.ms_to_beat(t0))
                b1 = float(grid.ms_to_beat(t1))
                cur = math.ceil(b0 * 4.0) / 4.0
                while cur < b1 and len(add_s) < 600:
                    tm = float(grid.beat_to_ms(cur))
                    if 0.0 <= tm <= dur_ms:
                        k_ch = int(rng.integers(2, 4))
                        for ln_i in rng.choice(4, size=k_ch, replace=False):
                            add_s.append(tm)
                            add_l.append(int(ln_i))
                    cur += 0.25

    # 2) Inter-row gaps > 0.5 beats
    if len(add_s) < 16 and r_times.size >= 2:
        r_beats = grid.ms_to_beat(r_times)
        for i in range(r_beats.size - 1):
            if r_beats[i + 1] - r_beats[i] > 0.55:
                cur = float(r_beats[i]) + 0.25
                while cur < float(r_beats[i + 1]) - 0.10 and len(add_s) < 600:
                    tm = float(grid.beat_to_ms(cur))
                    if 0.0 <= tm <= dur_ms:
                        k_ch = int(rng.integers(2, 4))
                        for ln_i in rng.choice(4, size=k_ch, replace=False):
                            add_s.append(tm)
                            add_l.append(int(ln_i))
                    cur += 0.25

    # 3) Fallback on wall-to-wall streams: insert 1/8-beat off-grid chords across 20% of active bars
    if len(add_s) < 16:
        n_bars = max(1, grid.num_bars(dur_ms))
        n_pick = max(1, int(round(0.20 * n_bars)))
        chosen_bars = rng.choice(n_bars, size=min(n_bars, n_pick), replace=False)
        for b in chosen_bars:
            t0, t1 = grid.bar_bounds_ms(int(b))
            b0 = float(grid.ms_to_beat(max(0.0, t0)))
            b1 = float(grid.ms_to_beat(min(dur_ms, t1)))
            cur = b0 + 0.125
            while cur < b1:
                tm = float(grid.beat_to_ms(cur))
                if 0.0 <= tm <= dur_ms:
                    k_ch = int(rng.integers(2, 4))
                    for ln_i in rng.choice(4, size=k_ch, replace=False):
                        add_s.append(tm)
                        add_l.append(int(ln_i))
                cur += 0.25

    add_s_arr = np.array(add_s, dtype=np.float64)
    add_l_arr = np.array(add_l, dtype=np.uint8)
    neg = _rebuild_chart(
        chart,
        np.concatenate([chart.start_ms, add_s_arr]),
        np.concatenate([chart.end_ms, add_s_arr]),
        np.concatenate([chart.lane, add_l_arr]),
        np.concatenate([chart.is_ln, np.zeros(add_s_arr.size, dtype=bool)]),
        np.concatenate([chart.hitsound, np.zeros(add_s_arr.size, dtype=np.uint8)]),
        np.concatenate([chart.volume, np.full(add_s_arr.size, 80, dtype=np.uint8)]),
    )
    return CorruptedSample(chart=neg, salience=salience, audio_ssm=audio_ssm, ssm_beat_grid=chart.beat_grid)


def _corrupt_broken_flow(
    chart: EvalChart,
    salience: AudioSalience,
    audio_ssm: AudioSSMResult,
    rng: np.random.Generator,
    *,
    is_pitch_relevant: bool = False,
) -> CorruptedSample:
    grid = chart.beat_grid
    s = chart.start_ms.astype(np.float64).copy()
    e = chart.end_ms.astype(np.float64).copy()
    l = chart.lane.astype(np.uint8).copy()
    ln = chart.is_ln.astype(bool).copy()
    hs = chart.hitsound.astype(np.uint8).copy()
    vol = chart.volume.astype(np.uint8).copy()

    rows = _group_row_indices_2ms(s)
    if len(rows) < 8:
        return _corrupt_time_shift(chart, salience, audio_ssm, rng)

    modes = ["anchors", "wrist_degen", "snap_thrash", "stub_ln"]
    pr_window_rows: tuple[int, int] | None = None
    if is_pitch_relevant and len(rows) >= 16:
        # Gate (d) strictly to windows where |local_pr_corr| >= 0.45
        win_r = max(12, int(round(0.30 * len(rows))))
        for _ in range(4):
            r0 = int(rng.integers(0, max(1, len(rows) - win_r + 1)))
            r1 = min(len(rows), r0 + win_r)
            idx_flat = [idx for grp in rows[r0:r1] for idx in grp]
            sub_chart = EvalChart(
                start_ms=s[idx_flat],
                end_ms=e[idx_flat],
                lane=l[idx_flat],
                is_ln=ln[idx_flat],
                hitsound=hs[idx_flat],
                volume=vol[idx_flat],
                beat_grid=grid,
            )
            if abs(compute_pr_corr_from_chart_and_salience(sub_chart, salience)) >= 0.45:
                pr_window_rows = (r0, r1)
                modes.append("pr_inversion")
                break

    if len(modes) == 4:
        sub_mode = str(rng.choice(modes, p=[0.31, 0.21, 0.21, 0.27]))
    else:
        sub_mode = str(rng.choice(modes, p=[0.27, 0.17, 0.17, 0.22, 0.17]))

    if sub_mode == "pr_inversion" and pr_window_rows is not None:
        r0, r1 = pr_window_rows
        for grp in rows[r0:r1]:
            for idx in grp:
                l[idx] = np.uint8(3 - int(l[idx]))
        neg = _rebuild_chart(chart, s, e, l, ln, hs, vol)
        return CorruptedSample(
            chart=neg, salience=salience, audio_ssm=audio_ssm, ssm_beat_grid=grid, meta={"sub_mode": sub_mode}
        )

    if sub_mode == "stub_ln":
        # Realistic stream-embedded micro-LN corruption (3.5%..9.0% of notes, targeting dense interior RC streams
        # with min(dt_prev, dt_next) <= 180 ms and 0.15..0.50 beat stub durations — matches real AI stream-LN spam!)
        rl_t = np.array([rl.time_ms for rl in grid.red_lines], dtype=np.float64)
        r_times_st = np.array([float(s[grp[0]]) for grp in rows], dtype=np.float64)
        stream_rice: list[int] = []
        for ri, grp in enumerate(rows):
            d_prev = (r_times_st[ri] - r_times_st[ri - 1]) if ri > 0 else 9999.0
            d_next = (r_times_st[ri + 1] - r_times_st[ri]) if ri + 1 < len(rows) else 9999.0
            if min(d_prev, d_next) <= 180.0:
                for ni in grp:
                    if not ln[ni]:
                        stream_rice.append(int(ni))
        rice_idx = np.flatnonzero(~ln)
        if len(stream_rice) >= 6:
            cand_idx = np.array(stream_rice, dtype=np.int64)
        elif rice_idx.size >= 4:
            cand_idx = rice_idx
        else:
            cand_idx = np.arange(s.size, dtype=np.int64)
        stub_frac = float(rng.uniform(0.025, 0.085))
        n_stub = max(6, min(cand_idx.size, int(round(stub_frac * max(1, s.size)))))
        picks = rng.choice(cand_idx, size=n_stub, replace=False)
        # Precompute next note time per lane so stub LNs never collapse under _cleanup_notes_arrays
        next_same_lane = np.full(s.size, float("inf"), dtype=np.float64)
        for li in range(4):
            idx_l = np.flatnonzero(l == li)
            if idx_l.size > 1:
                next_same_lane[idx_l[:-1]] = s[idx_l[1:]]
        made = 0
        for idx_n in picks:
            ni = int(idx_n)
            t0 = float(s[ni])
            rl_i = max(0, int(np.searchsorted(rl_t, t0, side="right")) - 1)
            local_bl = float(grid.red_lines[rl_i].beat_length_ms)
            stub_dur = float(rng.uniform(0.15, 0.50)) * local_bl
            avail = float(next_same_lane[ni]) - t0 - 8.0
            dur_use = min(stub_dur, avail) if math.isfinite(avail) else stub_dur
            if dur_use >= 25.0 and dur_use < 0.80 * local_bl:
                ln[ni] = True
                e[ni] = t0 + dur_use
                made += 1
        if made == 0:
            # Fallback on ultra-dense charts: force shortest valid 25 ms stub LNs on ~8% of rows
            for ri in rng.choice(len(rows), size=max(6, len(rows) // 12), replace=False):
                ni = int(rows[int(ri)][0])
                avail = float(next_same_lane[ni]) - float(s[ni]) - 4.0
                if (not math.isfinite(avail)) or avail >= 22.0:
                    ln[ni] = True
                    e[ni] = float(s[ni]) + (min(45.0, avail) if math.isfinite(avail) else 45.0)
        neg = _rebuild_chart(chart, s, e, l, ln, hs, vol)
        return CorruptedSample(
            chart=neg, salience=salience, audio_ssm=audio_ssm, ssm_beat_grid=grid, meta={"sub_mode": sub_mode}
        )

    # Spec: sample across ~10-25% of bars/rows for unconditional structural flow defects (catches moderate ~10% spam too!)
    target_edit_rows = max(8, int(round(float(rng.uniform(0.10, 0.25)) * len(rows))))
    if sub_mode == "anchors":
        # Chord-preserving alternating anchors (dt <= 125ms so row_gap==2 strictly <= 250ms!) vs single-lane jack streaks
        r_times = np.array([float(s[grp[0]]) for grp in rows], dtype=np.float64)
        is_jack_style = bool(
            set(chart.effective_style_tokens)
            & {"major:jacks", "sub:chordjacks", "sub:minijacks", "sub:longjacks", "chordjack", "minijack"}
        )
        # Build fast spans (dt <= 125 ms -> 2-row gap <= 250 ms) for alternating anchors and general spans (dt <= 180 ms)
        alt_spans: list[tuple[int, int]] = []
        run_a = 0
        for ri in range(1, len(rows)):
            if (r_times[ri] - r_times[ri - 1]) > 125.0:
                if ri - run_a >= 16:
                    alt_spans.append((run_a, ri))
                run_a = ri
        if len(rows) - run_a >= 16:
            alt_spans.append((run_a, len(rows)))

        seg_spans: list[tuple[int, int]] = []
        run_s = 0
        for ri in range(1, len(rows)):
            if (r_times[ri] - r_times[ri - 1]) > 180.0:
                if ri - run_s >= 8:
                    seg_spans.append((run_s, ri))
                run_s = ri
        if len(rows) - run_s >= 8:
            seg_spans.append((run_s, len(rows)))

        # Never corrupt chordjack/minijack charts with row_gap==1 jacks when fast alt_spans exist;
        # on slow charts with zero dt<=125ms spans, fall back cleanly to consecutive single-lane streaks (never a g_alt=0 no-op!)
        want_alt = True if is_jack_style else bool(float(rng.random()) < 0.80)
        use_alt_anchor = bool(want_alt and len(alt_spans) > 0)
        cand_wins: list[tuple[int, int]] = []
        if use_alt_anchor:
            for a, b in alt_spans:
                pos = a
                while pos + 16 <= b:
                    w = min(b - pos, int(rng.integers(16, 25)))
                    cand_wins.append((pos, pos + w))
                    pos += w + 2
        else:
            for a, b in seg_spans:
                pos = a
                while pos + 10 <= b:
                    w = min(b - pos, int(rng.integers(12, 17)))
                    cand_wins.append((pos, pos + w))
                    pos += w + 2
            if not cand_wins:
                pos = 0
                while pos + 8 <= len(rows):
                    w = min(len(rows) - pos, int(rng.integers(10, 15)))
                    cand_wins.append((pos, pos + w))
                    pos += w + 2
        rng.shuffle(cand_wins)

        drop_note_idx: set[int] = set()
        edited = 0
        alt_target_rows = max(12, int(round(float(rng.uniform(0.20, 0.45)) * len(rows)))) if use_alt_anchor else target_edit_rows
        for w0, w1 in cand_wins:
            target_lane = np.uint8(int(rng.integers(0, 4)))
            other_lanes = [k for k in range(4) if k != int(target_lane)]
            if use_alt_anchor and (w1 - w0) >= 16:
                # Chord-preserving alternating anchor with randomized non-anchor lanes (matches real v3 chord-embedded spam!)
                prev_odd_single: int | None = None
                for k_off, grp in enumerate(rows[w0:w1]):
                    k_sz = len(grp)
                    if k_off % 2 == 0:
                        extra_k = max(0, min(k_sz - 1, 3))
                        extras = [int(x) for x in rng.choice(other_lanes, size=extra_k, replace=False)] if extra_k > 0 else []
                        chosen_l = [int(target_lane)] + extras
                    else:
                        pick_k = max(1, min(k_sz, 3))
                        if pick_k == 1 and prev_odd_single is not None:
                            cands_o = [x for x in other_lanes if x != prev_odd_single]
                            chosen_l = [int(cands_o[int(rng.integers(0, len(cands_o)))])]
                        else:
                            chosen_l = [int(x) for x in rng.choice(other_lanes, size=pick_k, replace=False)]
                        prev_odd_single = chosen_l[0] if len(chosen_l) == 1 else None
                    for idx_pos, ni in enumerate(grp):
                        if idx_pos < len(chosen_l):
                            l[ni] = np.uint8(chosen_l[idx_pos])
                            if ln[ni]:
                                ln[ni] = False
                                e[ni] = s[ni]
                        else:
                            drop_note_idx.add(ni)
            else:
                for grp in rows[w0:w1]:
                    keep_i = grp[0]
                    l[keep_i] = target_lane
                    if ln[keep_i]:
                        ln[keep_i] = False
                        e[keep_i] = s[keep_i]
                    for extra_i in grp[1:]:
                        drop_note_idx.add(extra_i)
            edited += w1 - w0
            if edited >= alt_target_rows:
                break

        if drop_note_idx:
            keep_mask = np.ones(s.size, dtype=bool)
            keep_mask[list(drop_note_idx)] = False
            s, e, l, ln, hs, vol = s[keep_mask], e[keep_mask], l[keep_mask], ln[keep_mask], hs[keep_mask], vol[keep_mask]
    elif sub_mode == "wrist_degen":
        # Replace fast consecutive-row bursts (dt <= 120 ms) across ~18% of rows with exact 2-key {0,1}/{2,3} jumps!
        r_times = np.array([float(s[grp[0]]) for grp in rows], dtype=np.float64)
        fast_spans: list[tuple[int, int]] = []
        run_s = 0
        for ri in range(1, len(rows)):
            if (r_times[ri] - r_times[ri - 1]) > 120.0:
                if ri - run_s >= 5:
                    fast_spans.append((run_s, ri))
                run_s = ri
        if len(rows) - run_s >= 5:
            fast_spans.append((run_s, len(rows)))

        cand_wins_w: list[tuple[int, int]] = []
        for a, b in fast_spans:
            pos = a
            while pos + 8 <= b:
                w = min(b - pos, int(rng.integers(8, 13)))
                cand_wins_w.append((pos, pos + w))
                pos += w + 2

        drop_note_idx_w: set[int] = set()
        repl_s: list[float] = []
        repl_l: list[int] = []
        target_w_rows = max(6, int(round(0.18 * len(rows))))
        if cand_wins_w:
            rng.shuffle(cand_wins_w)
            edited_w = 0
            for w0, w1 in cand_wins_w:
                pair = (0, 1) if float(rng.random()) < 0.5 else (2, 3)
                for grp in rows[w0:w1]:
                    t_row = float(s[grp[0]])
                    drop_note_idx_w.update(grp)
                    for p_lane in pair:
                        repl_s.append(t_row)
                        repl_l.append(p_lane)
                edited_w += w1 - w0
                if edited_w >= target_w_rows:
                    break
        else:
            # Fallback when no dt <= 120 ms run exists: clear notes over grid-aligned fast burst windows
            n_fb = max(2, min(6, len(rows) // 20))
            rl_t = np.array([rl.time_ms for rl in grid.red_lines], dtype=np.float64)
            step_r = max(8, len(rows) // max(1, n_fb))
            for k_b in range(n_fb):
                run_len = int(rng.integers(6, 9))
                lo_r = min(max(0, k_b * step_r), max(0, len(rows) - run_len))
                hi_r = min(max(lo_r + 1, (k_b + 1) * step_r - run_len), max(1, len(rows) - run_len + 1))
                r0 = int(rng.integers(lo_r, max(lo_r + 1, hi_r)))
                pair = (0, 1) if float(rng.random()) < 0.5 else (2, 3)
                t_start = float(s[rows[r0][0]])
                b_start = float(grid.ms_to_beat(t_start))
                rl_idx = max(0, int(np.searchsorted(rl_t, t_start, side="right")) - 1)
                local_bl = float(grid.red_lines[rl_idx].beat_length_ms)
                step_b = 0.25 if (0.25 * local_bl <= 120.0) else (0.125 if (0.125 * local_bl <= 120.0) else 0.0625)
                t_win_end = float(grid.beat_to_ms(b_start + (run_len - 1) * step_b)) + 5.0
                for idx_n in range(s.size):
                    if (t_start - 5.0) <= float(s[idx_n]) <= t_win_end:
                        drop_note_idx_w.add(idx_n)
                for k in range(run_len):
                    tk = max(0.0, float(grid.beat_to_ms(b_start + k * step_b)))
                    for p_lane in pair:
                        repl_s.append(tk)
                        repl_l.append(p_lane)

        keep_mask = np.ones(s.size, dtype=bool)
        if drop_note_idx_w:
            keep_mask[list(drop_note_idx_w)] = False
        es = np.array(repl_s, dtype=np.float64)
        el = np.array(repl_l, dtype=np.uint8)
        s = np.concatenate([s[keep_mask], es])
        e = np.concatenate([e[keep_mask], es])
        l = np.concatenate([l[keep_mask], el])
        ln = np.concatenate([ln[keep_mask], np.zeros(es.size, dtype=bool)])
        hs = np.concatenate([hs[keep_mask], np.zeros(es.size, dtype=np.uint8)])
        vol = np.concatenate([vol[keep_mask], np.full(es.size, 80, dtype=np.uint8)])
    else:
        # snap_thrash: alternate 1/6 and 1/8 beat quantization strictly inside each contiguous 0.5-beat window (35% of rows)
        n_rows_edit = max(8, int(round(0.35 * len(rows))))
        r0 = int(rng.integers(0, max(1, len(rows) - n_rows_edit + 1)))
        for grp in rows[r0 : min(len(rows), r0 + n_rows_edit)]:
            t0 = float(s[grp[0]])
            b_val = float(grid.ms_to_beat(t0))
            w = int(math.floor(b_val * 2.0))
            w_lo = 0.5 * float(w)
            w_hi = 0.5 * float(w + 1)
            sub_grid = (1.0 / 6.0) if (w % 2 == 0) else (1.0 / 8.0)
            q_b = round(b_val / sub_grid) * sub_grid
            # Keep strictly inside (w_lo, w_hi) without crossing into w + 1 or landing on 0.0/0.5 shared lines!
            if q_b >= w_hi - 1e-6:
                q_b = w_hi - sub_grid
            elif q_b <= w_lo + 1e-6:
                q_b = w_lo + sub_grid
            new_t = max(0.0, float(grid.beat_to_ms(q_b)))
            for idx in grp:
                dur = max(0.0, float(e[idx] - s[idx]))
                s[idx] = new_t
                e[idx] = new_t + dur if ln[idx] else new_t

    neg = _rebuild_chart(chart, s, e, l, ln, hs, vol)
    return CorruptedSample(
        chart=neg, salience=salience, audio_ssm=audio_ssm, ssm_beat_grid=grid, meta={"sub_mode": sub_mode}
    )


def _corrupt_mechanical_loop(
    chart: EvalChart,
    salience: AudioSalience,
    audio_ssm: AudioSSMResult,
    rng: np.random.Generator,
) -> CorruptedSample:
    grid = chart.beat_grid
    n_bars = int(audio_ssm.adjacent_bar_sim.size)
    if n_bars < 4 or chart.start_ms.size < 4:
        return _corrupt_time_shift(chart, salience, audio_ssm, rng)

    s = chart.start_ms.astype(np.float64)
    e = chart.end_ms.astype(np.float64)
    bar_ids = grid.bar_index(s)
    in_bounds = (bar_ids >= 0) & (bar_ids < n_bars)
    bar_counts = np.bincount(bar_ids[in_bounds], minlength=n_bars)
    src_cands = np.flatnonzero(bar_counts >= 4)
    if src_cands.size == 0:
        src_cands = np.flatnonzero(bar_counts >= 1)
    if src_cands.size == 0:
        return _corrupt_time_shift(chart, salience, audio_ssm, rng)

    src_bar = int(src_cands[int(rng.integers(0, src_cands.size))])
    src_t0, src_t1 = grid.bar_bounds_ms(src_bar)
    src_dur = max(src_t1 - src_t0, 1.0)
    src_mask = bar_ids == src_bar
    src_rel_s = (s[src_mask] - src_t0) / src_dur
    src_rel_e = np.minimum(1.0, (e[src_mask] - src_t0) / src_dur)
    src_l = chart.lane[src_mask]
    src_ln = chart.is_ln[src_mask]
    src_hs = chart.hitsound[src_mask]
    src_v = chart.volume[src_mask]

    loop_len = min(n_bars, int(rng.integers(4, min(13, max(5, n_bars + 1)))))
    adj = audio_ssm.adjacent_bar_sim
    # Find contiguous runs of length >= loop_len where adjacent_bar_sim < 0.80
    valid_starts: list[int] = []
    for b0 in range(0, n_bars - loop_len + 1):
        if np.all(adj[b0 + 1 : b0 + loop_len] < 0.80):
            valid_starts.append(b0)

    if valid_starts:
        dst_b0 = valid_starts[int(rng.integers(0, len(valid_starts)))]
    else:
        # Fallback: lowest-adjacent_bar_sim 4-bar run
        loop_len = min(4, n_bars)
        best_b0 = 0
        best_score = float("inf")
        for b0 in range(0, n_bars - loop_len + 1):
            sc = float(np.mean(adj[b0 + 1 : b0 + loop_len])) if loop_len > 1 else 0.0
            if sc < best_score:
                best_score = sc
                best_b0 = b0
        dst_b0 = best_b0
    dst_b1 = dst_b0 + loop_len  # exclusive

    keep_mask = (bar_ids < dst_b0) | (bar_ids >= dst_b1)
    out_s = [s[keep_mask]]
    out_e = [e[keep_mask]]
    out_l = [chart.lane[keep_mask]]
    out_ln = [chart.is_ln[keep_mask]]
    out_hs = [chart.hitsound[keep_mask]]
    out_v = [chart.volume[keep_mask]]

    for b in range(dst_b0, dst_b1):
        bt0, bt1 = grid.bar_bounds_ms(b)
        bdur = max(bt1 - bt0, 1.0)
        # Preserve raw timestamps (do not clamp negative pre-0 times to 0.0; _cleanup_notes_arrays drops < 0)
        ns = bt0 + src_rel_s * bdur
        ne = np.where(src_ln, np.minimum(bt1 - 1.0, bt0 + src_rel_e * bdur), ns)
        nln = src_ln & (ne > ns + 1.0)
        ne = np.where(nln, ne, ns)
        out_s.append(ns)
        out_e.append(ne)
        out_l.append(src_l.copy())
        out_ln.append(nln)
        out_hs.append(src_hs.copy())
        out_v.append(src_v.copy())

    neg = _rebuild_chart(
        chart,
        np.concatenate(out_s),
        np.concatenate(out_e),
        np.concatenate(out_l),
        np.concatenate(out_ln),
        np.concatenate(out_hs),
        np.concatenate(out_v),
    )
    return CorruptedSample(
        chart=neg, salience=salience, audio_ssm=audio_ssm, ssm_beat_grid=grid, meta={"loop_bars": loop_len}
    )


def _corrupt_layer_flip(
    chart: EvalChart,
    salience: AudioSalience,
    audio_ssm: AudioSSMResult,
    rng: np.random.Generator,
) -> CorruptedSample:
    grid = chart.beat_grid
    s = chart.start_ms.astype(np.float64).copy()
    e = chart.end_ms.astype(np.float64).copy()
    rows = _group_row_indices_2ms(s)
    if len(rows) < 4 or salience.times_ms.size == 0:
        return _corrupt_time_shift(chart, salience, audio_ssm, rng)

    t_frames = salience.times_ms
    n_t = int(t_frames.size)
    dur_ms = float(t_frames[-1])

    # Vectorized per-row timing, beats, bars, and +/-18 ms band_flux max (150x faster than scalar loop!)
    r_times = np.array([float(s[g[0]]) for g in rows], dtype=np.float64)
    r_beats = grid.ms_to_beat(r_times)
    r_slots = np.rint(r_beats * 8.0).astype(np.int64)
    occ_slots: set[int] = set(r_slots.tolist())
    r_bars = grid.bar_index(r_times)

    # 75% musicality breakdown split cleanly: 30% pure section_amnesia + 30% realistic section_flatten
    # (fills quiet/sparse/unmapped active bars to chorus density without fake chorus-hole shortcuts!) + 15% chord_bloat
    n_bars_ssm = int(audio_ssm.adjacent_bar_sim.size)
    if n_bars_ssm >= 12 and len(rows) >= 24:
        sub_roll = float(rng.random())
        r_b_clip = np.clip(r_bars, 0, n_bars_ssm - 1)
        in_b_range = (r_bars >= 0) & (r_bars < n_bars_ssm)
        mp_sim = np.asarray(audio_ssm.matched_prior_sim, dtype=np.float32)

        if sub_roll < 0.30 and mp_sim.size == n_bars_ssm:
            # Pure section_amnesia: scramble lanes + rhythm slots on repeated audio sections (matched_prior_sim >= 0.65)
            rep_rows = np.flatnonzero(in_b_range & (mp_sim[r_b_clip] >= 0.65))
            if rep_rows.size >= 12:
                nl_work = chart.lane.astype(np.uint8).copy()
                ns_work = s.copy()
                ne_work = e.copy()
                occ_am = set(occ_slots)
                for ri in rep_rows:
                    grp = rows[int(ri)]
                    k_sz = len(grp)
                    # Permute lanes strictly away from original mask when possible
                    orig_l = [int(nl_work[idx_n]) for idx_n in grp]
                    new_lanes = [int(x) for x in rng.choice(4, size=min(4, k_sz), replace=False)]
                    if sorted(new_lanes) == sorted(orig_l) and k_sz < 4:
                        new_lanes = [(x + 1) % 4 for x in orig_l]
                    for idx_n, nl_i in zip(grp, new_lanes):
                        nl_work[idx_n] = np.uint8(nl_i)
                    # Shift 65% of repeated-section rows across 16th-note bins (+/-2 = +/-1/4 beat first!) to break 16-slot rhythm echo
                    if float(rng.random()) < 0.65:
                        cur_sl = int(r_slots[int(ri)])
                        for off_sl in (2, -2, 1, -1, 3, -3):
                            cand_sl = cur_sl + off_sl
                            if cand_sl >= 0 and cand_sl not in occ_am:
                                nt_f = float(grid.beat_to_ms(cand_sl / 8.0))
                                if 0.0 <= nt_f <= dur_ms:
                                    occ_am.discard(cur_sl)
                                    occ_am.add(cand_sl)
                                    for idx_n in grp:
                                        dur_n = max(0.0, float(ne_work[idx_n] - ns_work[idx_n]))
                                        ns_work[idx_n] = nt_f
                                        ne_work[idx_n] = nt_f + dur_n if chart.is_ln[idx_n] else nt_f
                                break
                neg_am = _rebuild_chart(chart, ns_work, ne_work, nl_work, chart.is_ln, chart.hitsound, chart.volume)
                return CorruptedSample(
                    chart=neg_am,
                    salience=salience,
                    audio_ssm=audio_ssm,
                    ssm_beat_grid=grid,
                    meta={"sub_mode": "section_amnesia"},
                )

        if sub_roll < 0.60:
            # Realistic wall-to-wall section_flatten: preserve loud chorus (drop <=12% so local ConvNeXt cannot cheat
            # via fake chorus holes!) and inflate sparse/quiet/empty active bars toward peak density -> collapses contrast & dstd!
            f_bars = np.clip(grid.bar_index(t_frames), 0, n_bars_ssm - 1)
            lin_e = np.power(10.0, np.clip(salience.frame_rms_db.astype(np.float64), -120.0, 6.0) / 10.0)
            bar_e_sum = np.bincount(f_bars, weights=lin_e, minlength=n_bars_ssm)
            f_cnt = np.bincount(f_bars, minlength=n_bars_ssm).astype(np.float64)
            bar_rms = np.sqrt(bar_e_sum / np.maximum(f_cnt, 1.0))
            act_b = np.flatnonzero((f_cnt > 0) & (bar_rms > 1e-3))
            if act_b.size >= 8:
                hi_thr = float(np.percentile(bar_rms[act_b], 75))
                lo_thr = float(np.percentile(bar_rms[act_b], 55))
                hi_rows = np.flatnonzero(in_b_range & (bar_rms[r_b_clip] >= hi_thr))
                lo_rows = np.flatnonzero(in_b_range & (bar_rms[r_b_clip] <= lo_thr))
                bar_note_cnt = np.bincount(
                    np.clip(grid.bar_index(s), 0, n_bars_ssm - 1),
                    minlength=n_bars_ssm,
                ).astype(np.float64)
                act_mapped = bar_note_cnt[act_b]
                target_bar_notes = max(8.0, float(np.percentile(act_mapped[act_mapped > 0], 80)) if np.any(act_mapped > 0) else 12.0)
                if hi_rows.size >= 8 and (lo_rows.size >= 6 or np.any(bar_note_cnt[act_b] < 0.5 * target_bar_notes)):
                    drop_idx: set[int] = set()
                    n_drop_r = int(round(0.12 * hi_rows.size))
                    if n_drop_r > 0:
                        for ri in rng.choice(hi_rows, size=min(hi_rows.size, n_drop_r), replace=False):
                            drop_idx.update(rows[int(ri)])
                    add_s_l: list[float] = []
                    add_l_l: list[int] = []
                    # Thicken existing quiet-bar rows
                    n_thick_r = max(1, int(round(0.65 * lo_rows.size))) if lo_rows.size > 0 else 0
                    if n_thick_r > 0:
                        for ri in rng.choice(lo_rows, size=min(lo_rows.size, n_thick_r), replace=False):
                            grp = rows[int(ri)]
                            occ_l = {int(chart.lane[idx]) for idx in grp}
                            free_l = [k for k in range(4) if k not in occ_l]
                            if free_l:
                                add_s_l.append(float(s[grp[0]]))
                                add_l_l.append(int(free_l[int(rng.integers(0, len(free_l)))]))
                    # Inflate sparse & unmapped active bars (intro/outro/verse/breaks) with clean grid-aligned filler rows!
                    sparse_act_bars = [int(b_k) for b_k in act_b if bar_note_cnt[int(b_k)] < 0.65 * target_bar_notes]
                    if sparse_act_bars:
                        step_b = 0.25 if target_bar_notes >= 14.0 else 0.5
                        for b_k in sparse_act_bars:
                            t_b0, t_b1 = grid.bar_bounds_ms(b_k)
                            b0_v = float(grid.ms_to_beat(t_b0))
                            b1_v = float(grid.ms_to_beat(t_b1))
                            need = max(2, int(round(0.80 * target_bar_notes - bar_note_cnt[b_k])))
                            added_b = 0
                            cur_b = b0_v
                            prev_l = int(rng.integers(0, 4))
                            while cur_b < b1_v - 1e-4 and added_b < need:
                                t_ins = float(grid.beat_to_ms(cur_b))
                                if 0.0 <= t_ins <= dur_ms:
                                    cand_l = [k for k in range(4) if k != prev_l]
                                    nl1 = int(cand_l[int(rng.integers(0, len(cand_l)))])
                                    add_s_l.append(t_ins)
                                    add_l_l.append(nl1)
                                    prev_l = nl1
                                    added_b += 1
                                    if added_b < need and float(rng.random()) < 0.35:
                                        c2 = [k for k in range(4) if k != nl1]
                                        add_s_l.append(t_ins)
                                        add_l_l.append(int(c2[int(rng.integers(0, len(c2)))]))
                                        added_b += 1
                                cur_b += step_b
                    keep_m = np.ones(s.size, dtype=bool)
                    if drop_idx:
                        keep_m[list(drop_idx)] = False
                    if np.any(keep_m) and (len(drop_idx) > 0 or len(add_s_l) > 0):
                        ns = s[keep_m]
                        ne = e[keep_m]
                        nl = chart.lane[keep_m]
                        nln = chart.is_ln[keep_m]
                        nhs = chart.hitsound[keep_m]
                        nv = chart.volume[keep_m]
                        if add_s_l:
                            as_arr = np.array(add_s_l, dtype=np.float64)
                            al_arr = np.array(add_l_l, dtype=np.uint8)
                            ns = np.concatenate([ns, as_arr])
                            ne = np.concatenate([ne, as_arr])
                            nl = np.concatenate([nl, al_arr])
                            nln = np.concatenate([nln, np.zeros(as_arr.size, dtype=bool)])
                            nhs = np.concatenate([nhs, np.zeros(as_arr.size, dtype=np.uint8)])
                            nv = np.concatenate([nv, np.full(as_arr.size, 80, dtype=np.uint8)])
                        neg_flat = _rebuild_chart(chart, ns, ne, nl, nln, nhs, nv)
                        return CorruptedSample(
                            chart=neg_flat,
                            salience=salience,
                            audio_ssm=audio_ssm,
                            ssm_beat_grid=grid,
                            meta={"sub_mode": "section_flatten"},
                        )

        if sub_roll < 0.75:
            # Pure accent-destroying chord_bloat: stuff extra simultaneous taps onto unaccented (<= p65 band-flux) rows!
            r_fidx_cb = np.clip(np.searchsorted(t_frames, r_times, side="left"), 0, n_t - 1)
            sal_cb = np.asarray(salience.band_flux, dtype=np.float32).sum(axis=1)
            if n_t >= 5:
                sal_cb = maximum_filter1d(sal_cb, size=5, mode="nearest")
            r_sal = sal_cb[r_fidx_cb]
            sal_thr = float(np.percentile(r_sal, 65))
            cand_cb = [
                ri
                for ri in range(len(rows))
                if len(rows[ri]) <= 2 and float(r_sal[ri]) <= sal_thr
            ]
            if len(cand_cb) >= 8:
                bloat_frac = float(rng.uniform(0.35, 0.55))
                n_pick = max(4, int(round(bloat_frac * len(cand_cb))))
                add_s_cb: list[float] = []
                add_l_cb: list[int] = []
                for ri in rng.choice(cand_cb, size=min(len(cand_cb), n_pick), replace=False):
                    grp = rows[int(ri)]
                    occ_l = {int(chart.lane[idx]) for idx in grp}
                    free_l = [k for k in range(4) if k not in occ_l]
                    if free_l:
                        k_add = 2 if (len(grp) == 1 and len(free_l) >= 2 and float(rng.random()) < 0.30) else 1
                        picked = [int(x) for x in rng.choice(free_l, size=k_add, replace=False)]
                        t_r = float(s[grp[0]])
                        for lk in picked:
                            add_s_cb.append(t_r)
                            add_l_cb.append(lk)
                if add_s_cb:
                    as_arr = np.array(add_s_cb, dtype=np.float64)
                    al_arr = np.array(add_l_cb, dtype=np.uint8)
                    neg_cb = _rebuild_chart(
                        chart,
                        np.concatenate([s, as_arr]),
                        np.concatenate([e, as_arr]),
                        np.concatenate([chart.lane, al_arr]),
                        np.concatenate([chart.is_ln, np.zeros(as_arr.size, dtype=bool)]),
                        np.concatenate([chart.hitsound, np.zeros(as_arr.size, dtype=np.uint8)]),
                        np.concatenate([chart.volume, np.full(as_arr.size, 80, dtype=np.uint8)]),
                    )
                    return CorruptedSample(
                        chart=neg_cb,
                        salience=salience,
                        audio_ssm=audio_ssm,
                        ssm_beat_grid=grid,
                        meta={"sub_mode": "chord_bloat"},
                    )

    bf = salience.band_flux
    bf_win = maximum_filter1d(bf, size=5, axis=0, mode="nearest") if n_t >= 5 else bf
    r_fidx = np.clip(np.searchsorted(t_frames, r_times, side="left"), 0, n_t - 1)
    bf_rows = bf_win[r_fidx]
    qual_mask = np.max(bf_rows, axis=1) >= 0.05
    row_dom_band = np.argmax(bf_rows, axis=1)

    phrase_rows: dict[int, list[int]] = {}
    for r_i in np.flatnonzero(qual_mask):
        ri = int(r_i)
        p_idx = int(r_bars[ri]) // 4
        phrase_rows.setdefault(p_idx, []).append(ri)

    # Precompute max over the 3 non-dominant bands for each candidate dominant band 0..3
    alt_max_by_dom = np.empty((4, n_t), dtype=np.float32)
    for b_dom in range(4):
        others = [k for k in range(4) if k != b_dom]
        alt_max_by_dom[b_dom] = np.max(bf[:, others], axis=1)

    # Collect chosen rows & candidate peak frames vectorized
    chosen_rows: list[int] = []
    chosen_doms: list[int] = []
    for r_indices in phrase_rows.values():
        if len(r_indices) < 2:
            continue
        dom_b = Counter(int(row_dom_band[i]) for i in r_indices).most_common(1)[0][0]
        n_flip = max(1, int(round(0.40 * len(r_indices))))
        picks = rng.choice(r_indices, size=min(len(r_indices), n_flip), replace=False)
        for ri in picks:
            chosen_rows.append(int(ri))
            chosen_doms.append(dom_b)

    if not chosen_rows:
        return _corrupt_time_shift(chart, salience, audio_ssm, rng)

    ch_arr = np.array(chosen_rows, dtype=np.int64)
    ch_times = r_times[ch_arr]
    f0s = np.searchsorted(t_frames, np.maximum(0.0, ch_times - 250.0), side="left")
    f1s = np.searchsorted(t_frames, np.minimum(dur_ms, ch_times + 250.0), side="right")

    best_t_cands = np.empty(ch_arr.size, dtype=np.float64)
    has_cand = np.zeros(ch_arr.size, dtype=bool)
    for k_i in range(ch_arr.size):
        a = int(f0s[k_i])
        b = int(f1s[k_i])
        if b > a:
            dom_b = chosen_doms[k_i]
            best_t_cands[k_i] = float(t_frames[a + int(np.argmax(alt_max_by_dom[dom_b, a:b]))])
            has_cand[k_i] = True

    cand_slots = np.rint(grid.ms_to_beat(np.where(has_cand, best_t_cands, 0.0)) * 8.0).astype(np.int64)
    target_rows: list[int] = []
    target_slots: list[int] = []
    for k_i in range(ch_arr.size):
        ri = int(ch_arr[k_i])
        cur_slot = int(r_slots[ri])
        t_slot: int | None = None
        if has_cand[k_i]:
            cs = int(cand_slots[k_i])
            if cs != cur_slot and cs not in occ_slots:
                t_slot = cs
        if t_slot is None:
            for off in (1, -1, 2, -2, 3, -3):
                cs = cur_slot + off
                if cs >= 0 and cs not in occ_slots:
                    t_slot = cs
                    break
        if t_slot is not None:
            occ_slots.discard(cur_slot)
            occ_slots.add(t_slot)
            target_rows.append(ri)
            target_slots.append(t_slot)

    if not target_rows:
        return _corrupt_time_shift(chart, salience, audio_ssm, rng)

    new_times = grid.beat_to_ms(np.array(target_slots, dtype=np.float64) / 8.0)
    shifted_any = False
    for ri, nt in zip(target_rows, new_times):
        nt_f = float(nt)
        if 0.0 <= nt_f <= dur_ms:
            for idx in rows[ri]:
                dur = max(0.0, float(e[idx] - s[idx]))
                s[idx] = nt_f
                e[idx] = nt_f + dur if chart.is_ln[idx] else nt_f
            shifted_any = True

    if not shifted_any:
        return _corrupt_time_shift(chart, salience, audio_ssm, rng)

    neg = _rebuild_chart(chart, s, e, chart.lane, chart.is_ln, chart.hitsound, chart.volume)
    return CorruptedSample(chart=neg, salience=salience, audio_ssm=audio_ssm, ssm_beat_grid=grid)


def _strongly_absent_style_candidates(
    chart: EvalChart,
    *,
    pr_corr: float | None = None,
    source_tier: str | None = None,
    raw_mma: Mapping[str, Any] | None = None,
) -> list[str]:
    present = set(chart.style_tags)
    excluded = set(present)
    if source_tier == "tech_pack":
        excluded.add("tech")
    if raw_mma is None:
        for t in present:
            excluded.update(_STYLE_SIBLINGS.get(t, ()))
    cands: list[str] = []
    core_6d = (raw_mma.get("core_6d") or {}) if raw_mma else {}
    sub_20d = (raw_mma.get("subtype_20d") or {}) if raw_mma else {}
    ett_8d = (raw_mma.get("etterna_8d") or {}) if raw_mma else {}

    for tag in STYLE_TAGS:
        if tag in excluded:
            continue
        if tag == "pitch_relevant":
            if pr_corr is None or abs(float(pr_corr)) >= 0.15:
                continue
        elif raw_mma is not None:
            if tag == "tech" and float(ett_8d.get("Technical", 0.0) or 0.0) >= 12.0:
                continue
            if tag == "stream" and float(core_6d.get("Stream", 0.0) or 0.0) >= 0.05:
                continue
            if tag == "jumpstream" and float(sub_20d.get("Jumpstream", 0.0) or 0.0) >= 0.05:
                continue
            if tag == "handstream" and float(sub_20d.get("Handstream", 0.0) or 0.0) >= 0.05:
                continue
            if tag == "chordjack" and float(sub_20d.get("Chordjacks", 0.0) or 0.0) >= 0.05:
                continue
            if tag == "broken" and float(core_6d.get("Coordination", 0.0) or 0.0) >= 0.05:
                continue
            if tag == "minijack" and float(sub_20d.get("Minijacks", 0.0) or 0.0) >= 0.05:
                continue
            if tag == "polystream" and float(core_6d.get("Chordstream", 0.0) or 0.0) >= 0.05:
                continue
        cands.append(tag)
    return cands


_V43_SUBTYPE_MMA_KEYS: dict[str, tuple[str, ...]] = {
    "rolls": ("Rolls",),
    "minitrills": ("Minitrills", "Trills"),
    "jumpstream": ("Jumpstream",),
    "handstream": ("Handstream",),
    "jumptrill": ("Jumptrill", "Split Trill"),
    "chordjacks": ("Chordjacks", "Gluts", "Quadstream"),
    "minijacks": ("Minijacks",),
    "longjacks": ("Longjacks",),
}


def _chart_pattern_ratios(chart: EvalChart) -> tuple[float, float, int]:
    """Compute sanitized geometric (chord_frac, jack_frac, n_rows) directly from EvalChart notes."""
    s = np.asarray(chart.start_ms, dtype=np.float64)
    l = np.asarray(chart.lane, dtype=np.int64)
    n_min = min(int(s.size), int(l.size))
    if n_min == 0:
        return 0.0, 0.0, 0
    s = s[:n_min]
    l = l[:n_min]
    valid = np.isfinite(s) & (s >= 0.0)
    if not np.any(valid):
        return 0.0, 0.0, 0
    s = s[valid]
    l = l[valid]
    order = np.argsort(s, kind="mergesort")
    s = s[order]
    l = l[order]
    row_times: list[float] = []
    row_masks: list[int] = []
    cur_t = float(s[0])
    cur_m = 1 << (int(l[0]) & 0x3)
    for i in range(1, int(s.size)):
        ti = float(s[i])
        bit = 1 << (int(l[i]) & 0x3)
        if ti - cur_t <= 2.0:
            cur_m |= bit
        else:
            row_times.append(cur_t)
            row_masks.append(cur_m)
            cur_t = ti
            cur_m = bit
    row_times.append(cur_t)
    row_masks.append(cur_m)
    n_rows = len(row_masks)
    if n_rows == 0:
        return 0.0, 0.0, 0
    n_chords = sum(1 for m in row_masks if (m & (m - 1)) != 0)
    n_jacks = 0
    for i in range(n_rows - 1):
        if (row_masks[i] & row_masks[i + 1]) != 0 and (row_times[i + 1] - row_times[i]) <= 220.0:
            n_jacks += 1
    chord_frac = float(n_chords) / float(n_rows)
    jack_frac = float(n_jacks) / float(max(1, n_rows - 1))
    return chord_frac, jack_frac, n_rows


def _strongly_absent_v43_style_candidates(
    chart: EvalChart,
    *,
    raw_mma: Mapping[str, Any] | None = None,
) -> list[tuple[str, tuple[str, ...]]]:
    """Return disjoint (new_major, eligible_subtypes) genuinely absent in the chart (MMA-grounded + geometry fallback)."""
    cur_maj = chart.style_major
    if cur_maj is None:
        return []
    chord_frac, jack_frac, n_rows = _chart_pattern_ratios(chart)
    if n_rows < 8:
        return []

    core_6d = (raw_mma.get("core_6d") or {}) if isinstance(raw_mma, Mapping) else {}
    sub_20d = (raw_mma.get("subtype_20d") or {}) if isinstance(raw_mma, Mapping) else {}
    has_mma = bool(core_6d) or bool(sub_20d)

    def _sub_absent(sub_name: str) -> bool:
        if not sub_20d:
            return True
        keys = _V43_SUBTYPE_MMA_KEYS.get(sub_name, ())
        return all(float(sub_20d.get(k, 0.0) or 0.0) < 0.05 for k in keys)

    def _filter_subs(maj: str) -> tuple[str, ...]:
        subs = STYLE_SUBTYPES_BY_MAJOR[maj]
        if not sub_20d:
            return subs
        return tuple(s for s in subs if _sub_absent(s))

    def _all_child_subs_absent(maj: str) -> bool:
        if not sub_20d:
            return True
        return all(_sub_absent(s) for s in STYLE_SUBTYPES_BY_MAJOR[maj])

    require_sub = chart.style_subtype is not None

    if has_mma:
        # Exact MMA core_6d + complete child subtype_20d absence checks (zero geometric distortion on chordjacks/streams!)
        out: list[tuple[str, tuple[str, ...]]] = []
        for cand_maj, core_key in (
            ("stream", "Stream"),
            ("chordstream", "Chordstream"),
            ("jacks", "Jacks"),
        ):
            if cur_maj == cand_maj:
                continue
            if core_6d and float(core_6d.get(core_key, 0.0) or 0.0) >= 0.08:
                continue
            if not _all_child_subs_absent(cand_maj):
                continue
            elig_subs = _filter_subs(cand_maj)
            if require_sub and not elig_subs:
                continue
            out.append((cand_maj, elig_subs))
        return out

    # Geometry-only fallback (when mma_raw_v4.parquet is absent, e.g. synthetic fixtures):
    # First confirm the chart cleanly exhibits its own positive major so ambiguous hybrids fall back to diff.
    if cur_maj == "jacks" and jack_frac < 0.18:
        return []
    if cur_maj == "chordstream" and chord_frac < 0.20:
        return []
    if cur_maj == "stream" and (chord_frac > 0.25 or jack_frac > 0.12):
        return []

    out_geom: list[tuple[str, tuple[str, ...]]] = []
    if cur_maj != "stream" and ((chord_frac >= 0.45) or (jack_frac >= 0.28)):
        out_geom.append(("stream", STYLE_SUBTYPES_BY_MAJOR["stream"]))
    if cur_maj != "chordstream" and chord_frac <= 0.08:
        out_geom.append(("chordstream", STYLE_SUBTYPES_BY_MAJOR["chordstream"]))
    if cur_maj != "jacks" and jack_frac <= 0.06:
        out_geom.append(("jacks", STYLE_SUBTYPES_BY_MAJOR["jacks"]))
    return out_geom


_ETT_TECH_REL_MU: float = -4.216
_ETT_TECH_REL_SD: float = 3.997


def _compute_z_tech_from_raw_mma(raw_mma: Mapping[str, Any] | None) -> float | None:
    """Compute shift-invariant Etterna Technical relative Z-score from raw_mma dict (or None)."""
    if not isinstance(raw_mma, Mapping):
        return None
    ett = raw_mma.get("etterna_8d")
    if isinstance(ett, Mapping):
        try:
            ov = float(ett.get("Overall", 0.0) or 0.0)
            tech = float(ett.get("Technical", 0.0) or 0.0)
        except (TypeError, ValueError):
            ov = 0.0
            tech = 0.0
        if math.isfinite(ov) and math.isfinite(tech) and ov > 0.0:
            return float(((tech - ov) - _ETT_TECH_REL_MU) / _ETT_TECH_REL_SD)
    z_direct = raw_mma.get("z_tech")
    if z_direct is not None:
        try:
            zf = float(z_direct)
            if math.isfinite(zf):
                return zf
        except (TypeError, ValueError):
            pass
    return None


def _corrupt_condition_mismatch(
    chart: EvalChart,
    salience: AudioSalience,
    audio_ssm: AudioSSMResult,
    rng: np.random.Generator,
    *,
    pr_corr: float | None = None,
    source_tier: str | None = None,
    raw_mma: Mapping[str, Any] | None = None,
    tag_frequencies: Mapping[str, float] | None = None,
    style_vocab_version: str = "v4.2",
) -> CorruptedSample:
    is_v44_style = str(style_vocab_version) == "v4.4"
    is_v43_style = str(style_vocab_version) in ("v4.3", "v4.4") or chart.style_major is not None
    if is_v43_style:
        # v4.4 Orthogonal Tech Precision: allocate ~25% of eligible condition_mismatch negatives to
        # high-confidence style_tech flips strictly on unambiguous z_tech extremes (never borderline!).
        if is_v44_style and chart.style_major is not None:
            z_tech_val = _compute_z_tech_from_raw_mma(raw_mma)
            can_tech_flip = False
            if z_tech_val is not None and math.isfinite(z_tech_val):
                tier_l = str(source_tier or "").strip().lower()
                if bool(chart.style_tech):
                    if z_tech_val >= 0.75 or (tier_l == "tech_pack" and z_tech_val >= 0.50):
                        can_tech_flip = True
                else:
                    if z_tech_val <= -0.50:
                        can_tech_flip = True
            if can_tech_flip and float(rng.random()) < 0.25:
                new_tech = not bool(chart.style_tech)
                new_toks = [f"major:{chart.style_major}"]
                if chart.style_subtype is not None:
                    new_toks.append(f"sub:{chart.style_subtype}")
                if new_tech:
                    new_toks.append("style:tech")
                neg = replace(
                    chart,
                    style_major=chart.style_major,
                    style_subtype=chart.style_subtype,
                    style_tech=new_tech,
                    style_tags=tuple(new_toks),
                )
                return CorruptedSample(
                    chart=neg,
                    salience=salience,
                    audio_ssm=audio_ssm,
                    ssm_beat_grid=chart.beat_grid,
                    disable_dropout_slot="style",
                    meta={
                        "corrupted_slot": "style",
                        "tech_mismatch": True,
                        "old_tech": bool(chart.style_tech),
                        "new_tech": new_tech,
                        "z_tech": float(z_tech_val),
                        "new_major": chart.style_major,
                        "new_subtype": chart.style_subtype,
                    },
                )

        v43_cands = _strongly_absent_v43_style_candidates(chart, raw_mma=raw_mma)
        can_style = len(v43_cands) > 0
        # Balance overall diff/style ratio near 50/50 (~29% hybrid charts have can_style=False -> diff=100%,
        # so 30% diff on the ~71% eligible charts yields 0.29 + 0.71*0.30 ~= 50.3% diff / 49.7% style).
        corrupt_diff = (not can_style) or (float(rng.random()) < 0.30)
        if not corrupt_diff and can_style:
            # Weight multi-candidate majors by positive train major frequency to prevent marginal-prior shortcuts
            if len(v43_cands) > 1 and tag_frequencies:
                m_weights = np.array(
                    [max(1.0, float(tag_frequencies.get(f"major:{m}", 1.0))) for m, _ in v43_cands],
                    dtype=np.float64,
                )
                m_probs = m_weights / float(np.sum(m_weights))
                pick_i = int(rng.choice(len(v43_cands), p=m_probs))
            else:
                pick_i = int(rng.integers(0, len(v43_cands)))
            new_maj, sub_choices = v43_cands[pick_i]
            # Strict symmetric subtype cardinality (zero 2-token vs 1-token shortcut!)
            if chart.style_subtype is not None:
                new_sub = sub_choices[int(rng.integers(0, len(sub_choices)))]
            else:
                new_sub = None
            # Preserve style_tech so we never inject unverified tech flips on borderline charts
            new_tech = bool(chart.style_tech)
            new_toks = [f"major:{new_maj}"]
            if new_sub is not None:
                new_toks.append(f"sub:{new_sub}")
            if new_tech:
                new_toks.append("style:tech")
            neg = replace(
                chart,
                style_major=new_maj,
                style_subtype=new_sub,
                style_tech=new_tech,
                style_tags=tuple(new_toks),
            )
            return CorruptedSample(
                chart=neg,
                salience=salience,
                audio_ssm=audio_ssm,
                ssm_beat_grid=chart.beat_grid,
                disable_dropout_slot="style",
                meta={"corrupted_slot": "style", "new_major": new_maj, "new_subtype": new_sub},
            )

    if is_v43_style:
        cands: list[str] = []
        can_style = False
    else:
        cands = _strongly_absent_style_candidates(
            chart, pr_corr=pr_corr, source_tier=source_tier, raw_mma=raw_mma
        )
        if tag_frequencies is not None:
            # Exclude tags with zero positive support in train (prevents trivial zero-support tag shortcut!)
            cands = [t for t in cands if float(tag_frequencies.get(t, 0.0)) > 0.0]
        can_style = len(chart.style_tags) > 0 and len(cands) > 0
    corrupt_diff = (not can_style) or (float(rng.random()) < 0.5)

    if corrupt_diff:
        base_sr = float(chart.target_sunny_sr) if chart.target_sunny_sr is not None else 6.0
        base_sr = float(np.clip(base_sr, _DIFF_MIN_SR, _DIFF_MAX_SR))
        up_room = _DIFF_MAX_SR - base_sr
        down_room = base_sr - _DIFF_MIN_SR
        dirs: list[int] = []
        if up_room >= 2.0:
            dirs.append(1)
        if down_room >= 2.0:
            dirs.append(-1)
        d_sign = dirs[int(rng.integers(0, len(dirs)))] if dirs else (1 if up_room >= down_room else -1)
        max_shift = up_room if d_sign > 0 else down_room
        shift = float(rng.uniform(2.0, max(2.0, min(4.5, max_shift))))
        new_sr = float(np.clip(base_sr + d_sign * shift, _DIFF_MIN_SR, _DIFF_MAX_SR))
        neg = replace(chart, target_sunny_sr=new_sr)
        return CorruptedSample(
            chart=neg,
            salience=salience,
            audio_ssm=audio_ssm,
            ssm_beat_grid=chart.beat_grid,
            disable_dropout_slot="diff",
            meta={"corrupted_slot": "diff", "old_sr": base_sr, "new_sr": new_sr},
        )

    k = min(len(chart.style_tags), len(cands))
    weights = np.array([max(1.0, float((tag_frequencies or {}).get(t, 1.0))) for t in cands], dtype=np.float64)
    probs = weights / float(np.sum(weights))
    picked_idx = rng.choice(len(cands), size=k, replace=False, p=probs)
    picked = tuple(cands[int(i)] for i in sorted(picked_idx))
    neg = replace(chart, style_tags=picked)
    return CorruptedSample(
        chart=neg,
        salience=salience,
        audio_ssm=audio_ssm,
        ssm_beat_grid=chart.beat_grid,
        disable_dropout_slot="style",
        meta={"corrupted_slot": "style", "new_tags": picked},
    )


def _corrupt_wrong_song(
    chart: EvalChart,
    salience: AudioSalience,
    audio_ssm: AudioSSMResult,
    rng: np.random.Generator,
    *,
    cluster_id: str | None = None,
    wrong_song_pool: Sequence[Mapping[str, Any]] | None = None,
) -> CorruptedSample:
    cands = [
        item
        for item in (wrong_song_pool or ())
        if cluster_id is None or str(item.get("cluster_id")) != str(cluster_id)
    ]
    if not cands:
        return _corrupt_time_shift(chart, salience, audio_ssm, rng)

    other = cands[int(rng.integers(0, len(cands)))]
    sal_b: AudioSalience = other["salience"]
    ssm_b: AudioSSMResult = other["audio_ssm"]
    grid_b: BeatGrid = other["beat_grid"]

    t_a = int(salience.times_ms.size)
    t_b = int(sal_b.times_ms.size)
    n_bars_b = int(ssm_b.adjacent_bar_sim.size)

    if t_b == 0:
        return _corrupt_time_shift(chart, salience, audio_ssm, rng)

    # Tile Song B frames AND SSM bars over whole bar boundaries when T_B < T_A
    if t_b < t_a:
        dur_b_ms = float(sal_b.times_ms[-1]) if t_b > 0 else 0.0
        if n_bars_b > 0:
            t_b0_raw, _ = grid_b.bar_bounds_ms(0)
            t_b0 = max(0.0, float(t_b0_raw))
            k_bars = 1
            t_loop_end = dur_b_ms
            for bk in range(n_bars_b, 0, -1):
                _, te = grid_b.bar_bounds_ms(bk - 1)
                if float(te) <= dur_b_ms + 10.0:
                    k_bars = bk
                    t_loop_end = float(te)
                    break
            f0 = max(0, min(t_b - 1, int(round(t_b0 / 10.0))))
            f1 = max(f0 + 1, min(t_b, int(round(t_loop_end / 10.0))))
        else:
            t_b0 = 0.0
            k_bars = 0
            f0 = 0
            f1 = t_b

        seg_len = f1 - f0
        reps = int(math.ceil(float(t_a) / float(seg_len))) + 1
        bf_tiled = np.tile(sal_b.band_flux[f0:f1], (reps, 1))
        sal_tiled = np.tile(sal_b.salience[f0:f1], reps)
        rms_tiled = np.tile(sal_b.frame_rms_db[f0:f1], reps)
        act_tiled = np.tile(sal_b.active_mask[f0:f1], reps)
        pit_tiled = np.tile(sal_b.melody_pitch_hz[f0:f1], reps)
        d3_tiled = (
            np.tile(_align_3band_length(sal_b.drums_3band_100hz, t_b)[f0:f1], (reps, 1))
            if sal_b.drums_3band_100hz is not None
            else None
        )
        cycle_ms = float(seg_len) * 10.0

        if k_bars > 0:
            adj_tiled = np.tile(ssm_b.adjacent_bar_sim[:k_bars], reps)
            mp_sim_tiled = np.tile(ssm_b.matched_prior_sim[:k_bars], reps)
            nov_tiled = np.tile(ssm_b.novelty[:k_bars], reps)
        else:
            adj_tiled = np.zeros(0, dtype=np.float32)
            mp_sim_tiled = np.zeros(0, dtype=np.float32)
            nov_tiled = np.zeros(0, dtype=np.float32)

        def _tiled_bar_index(t_ms: float) -> int:
            if k_bars == 0:
                return 0
            cyc = max(0, int(math.floor(t_ms / max(cycle_ms, 1e-6))))
            rem = t_ms - float(cyc) * cycle_ms
            b_local = min(k_bars - 1, max(0, int(grid_b.bar_index(t_b0 + rem))))
            return min(adj_tiled.size - 1, cyc * k_bars + b_local)
    else:
        bf_tiled = sal_b.band_flux
        sal_tiled = sal_b.salience
        rms_tiled = sal_b.frame_rms_db
        act_tiled = sal_b.active_mask
        pit_tiled = sal_b.melody_pitch_hz
        d3_tiled = (
            _align_3band_length(sal_b.drums_3band_100hz, t_b)
            if sal_b.drums_3band_100hz is not None
            else None
        )
        adj_tiled = ssm_b.adjacent_bar_sim
        mp_sim_tiled = ssm_b.matched_prior_sim
        nov_tiled = ssm_b.novelty

        def _tiled_bar_index(t_ms: float) -> int:
            if adj_tiled.size == 0:
                return 0
            return min(adj_tiled.size - 1, max(0, int(grid_b.bar_index(t_ms))))

    max_crop = max(0, int(bf_tiled.shape[0]) - t_a)
    crop_f = int(rng.integers(0, max_crop + 1)) if max_crop > 0 else 0
    crop_ms = float(crop_f) * 10.0

    neg_bf = bf_tiled[crop_f : crop_f + t_a].copy()
    neg_sal_arr = sal_tiled[crop_f : crop_f + t_a].copy()
    neg_d3 = d3_tiled[crop_f : crop_f + t_a].copy() if d3_tiled is not None else None
    # Enforce exact real-song t=0 flux/salience boundary invariant (zero frame-0 shortcut!)
    if t_a > 0:
        neg_bf[0, :] = 0.0
        neg_sal_arr[0] = 0.0
        if neg_d3 is not None:
            neg_d3[0, :] = 0.0

    def _slice_stem_10hz(arr: np.ndarray | None) -> np.ndarray | None:
        if arr is None or arr.size == 0:
            return None
        t_a_10 = max(1, t_a // 10)
        reps = int(math.ceil(float(t_a_10 + (crop_f // 10) + 1) / float(arr.size)))
        tiled = np.tile(arr, max(1, reps))
        c10 = crop_f // 10
        return tiled[c10 : c10 + t_a_10].astype(np.float32, copy=True)

    neg_sal = AudioSalience(
        times_ms=np.arange(t_a, dtype=np.float64) * 10.0,
        band_flux=neg_bf,
        salience=neg_sal_arr,
        frame_rms_db=rms_tiled[crop_f : crop_f + t_a].copy(),
        active_mask=act_tiled[crop_f : crop_f + t_a].copy(),
        peak_times_ms=np.zeros(0, dtype=np.float64),
        skeleton_times_ms=np.zeros(0, dtype=np.float64),
        melody_pitch_hz=pit_tiled[crop_f : crop_f + t_a].copy(),
        drums_rms_db_10hz=_slice_stem_10hz(sal_b.drums_rms_db_10hz),
        bass_rms_db_10hz=_slice_stem_10hz(sal_b.bass_rms_db_10hz),
        drums_3band_100hz=neg_d3,
    )

    # Project Song B's AudioSSMResult onto BeatGrid_A's bar grid (zero barline-mismatch shortcut!)
    n_bars_a = int(audio_ssm.adjacent_bar_sim.size)
    if n_bars_a > 0 and adj_tiled.size > 0:
        proj_adj = np.zeros(n_bars_a, dtype=np.float32)
        proj_mp_sim = np.zeros(n_bars_a, dtype=np.float32)
        proj_nov = np.zeros(n_bars_a, dtype=np.float32)
        for b_a in range(n_bars_a):
            ta0, ta1 = chart.beat_grid.bar_bounds_ms(b_a)
            t_mid_a = 0.5 * float(ta0 + ta1)
            b_b = _tiled_bar_index(max(0.0, t_mid_a) + crop_ms)
            proj_adj[b_a] = adj_tiled[b_b]
            proj_mp_sim[b_a] = mp_sim_tiled[b_b]
            proj_nov[b_a] = nov_tiled[b_b]
        # Enforce exact real-song bar 0..3 SSM boundary invariants (zero start-bar shortcut!)
        proj_adj[0] = 0.0
        proj_nov[0] = 0.0
        proj_mp_sim[: min(4, n_bars_a)] = 0.0
        proj_ssm = AudioSSMResult(
            matched_prior_bar=np.full(n_bars_a, -1, dtype=np.int32),
            matched_prior_sim=proj_mp_sim,
            adjacent_bar_sim=proj_adj,
            novelty=proj_nov,
        )
    else:
        proj_ssm = AudioSSMResult(
            matched_prior_bar=np.full(n_bars_a, -1, dtype=np.int32),
            matched_prior_sim=np.zeros(n_bars_a, dtype=np.float32),
            adjacent_bar_sim=np.zeros(n_bars_a, dtype=np.float32),
            novelty=np.zeros(n_bars_a, dtype=np.float32),
        )

    # Tile/crop Song B's StructureFeatures identically to sal_b so Audio B + Structure B stay consistent (zero shortcut!)
    sf_b: StructureFeatures | None = other.get("structure")
    neg_sf: StructureFeatures | None = None
    n_sf_b = int(sf_b.section_probs.shape[0]) if sf_b is not None else 0
    if sf_b is not None and n_sf_b > 0 and t_a > 0:
        fps_b = float(sf_b.frame_rate_hz)
        target_dur_s = max(float(t_a - 1) * 0.01, 1.0 / max(fps_b, 1e-6))
        n_out_sf = max(1, int(round(target_dur_s * fps_b)) + 1)
        out_t_ms = (np.arange(n_out_sf, dtype=np.float64) / max(fps_b, 1e-6)) * 1000.0
        if t_b < t_a:
            src_t_ms = t_b0 + np.mod(out_t_ms + crop_ms, max(cycle_ms, 10.0))
        else:
            src_t_ms = out_t_ms + crop_ms
        src_t_s = np.clip(src_t_ms / 1000.0, 0.0, max(0.0, float(sf_b.duration_sec)))
        src_idx = np.clip(np.rint(src_t_s * fps_b).astype(np.int64), 0, n_sf_b - 1)
        neg_probs = sf_b.section_probs[src_idx].astype(np.float32, copy=True)
        neg_bprob = sf_b.boundary_prob[src_idx].astype(np.float32, copy=True)
        neg_bprob[0] = 0.0
        neg_sf = StructureFeatures(
            duration_sec=float(target_dur_s),
            frame_rate_hz=float(fps_b),
            section_probs=neg_probs,
            boundary_prob=neg_bprob,
            segments=(),
        )

    return CorruptedSample(
        chart=chart,
        salience=neg_sal,
        audio_ssm=proj_ssm,
        ssm_beat_grid=chart.beat_grid,
        ssm_crop_offset_ms=0.0,
        meta={"wrong_cluster_id": str(other.get("cluster_id")), "crop_ms": crop_ms},
        structure=neg_sf,
    )


def _corrupt_single_lane_vibro(
    chart: EvalChart,
    salience: AudioSalience,
    audio_ssm: AudioSSMResult,
    rng: np.random.Generator,
) -> CorruptedSample:
    """v4.2 Family #9: inject 65-75ms single-lane rapid vibro collapse (reproduces 07:52 bug)."""
    s = np.asarray(chart.start_ms, dtype=np.float64)
    e = np.asarray(chart.end_ms, dtype=np.float64)
    l = np.asarray(chart.lane, dtype=np.uint8)
    ln = np.asarray(chart.is_ln, dtype=bool)
    hs = np.asarray(chart.hitsound, dtype=np.uint8)
    vol = np.asarray(chart.volume, dtype=np.uint8)
    if s.size == 0:
        return CorruptedSample(chart=chart, salience=salience, audio_ssm=audio_ssm, ssm_beat_grid=chart.beat_grid)

    t_min = float(np.min(s))
    t_max = float(np.max(s))
    span_ms = max(2000.0, min(4200.0, 0.25 * max(t_max - t_min, 2000.0)))
    lo = t_min + 0.15 * max(0.0, t_max - t_min - span_ms)
    hi = max(lo + 1.0, t_max - span_ms)
    w0 = float(rng.uniform(lo, hi))
    w1 = w0 + span_ms

    keep = (s < w0) | (s > w1)
    dt_v = float(rng.uniform(64.0, 73.0))
    n_v = max(12, int(span_ms // dt_v))
    lane_a = int(rng.integers(0, 4))
    lane_b = (lane_a + int(rng.integers(1, 4))) % 4
    split_k = max(10, n_v // 2)
    vs = np.array([w0 + k * dt_v for k in range(n_v)], dtype=np.float64)
    vl = np.array([lane_a if k < split_k else lane_b for k in range(n_v)], dtype=np.uint8)
    vln = np.zeros(n_v, dtype=bool)
    vhs = np.zeros(n_v, dtype=np.uint8)
    vvol = np.full(n_v, 80, dtype=np.uint8)

    ns, ne, nl, nln, nhs, nvol = _cleanup_notes_arrays(
        np.concatenate([s[keep], vs]),
        np.concatenate([e[keep], vs]),
        np.concatenate([l[keep], vl]),
        np.concatenate([ln[keep], vln]),
        np.concatenate([hs[keep], vhs]),
        np.concatenate([vol[keep], vvol]),
    )
    cor = replace(chart, start_ms=ns, end_ms=ne, lane=nl, is_ln=nln, hitsound=nhs, volume=nvol)
    return CorruptedSample(
        chart=cor,
        salience=salience,
        audio_ssm=audio_ssm,
        ssm_beat_grid=chart.beat_grid,
        meta={"vibro_dt_ms": dt_v, "vibro_notes": n_v},
    )


def _corrupt_drumless_interlude_4k(
    chart: EvalChart,
    salience: AudioSalience,
    audio_ssm: AudioSSMResult,
    rng: np.random.Generator,
) -> CorruptedSample:
    """v4.2 Family #10: blast 4K quad anchors on the quietest/most-drumless active window (reproduces 22:05)."""
    s = np.asarray(chart.start_ms, dtype=np.float64)
    e = np.asarray(chart.end_ms, dtype=np.float64)
    l = np.asarray(chart.lane, dtype=np.uint8)
    ln = np.asarray(chart.is_ln, dtype=bool)
    hs = np.asarray(chart.hitsound, dtype=np.uint8)
    vol = np.asarray(chart.volume, dtype=np.uint8)
    if s.size == 0 or salience.times_ms.size < 400:
        return CorruptedSample(chart=chart, salience=salience, audio_ssm=audio_ssm, ssm_beat_grid=chart.beat_grid)

    dur_ms = float(salience.times_ms[-1])
    win_ms = min(12000.0, max(6000.0, 0.25 * dur_ms))
    drums_10 = salience.drums_rms_db_10hz
    best_w0 = 0.0
    best_score = 1e9
    cand_w0 = 0.0
    while cand_w0 + win_ms <= dur_ms + 1.0:
        f0 = int(np.searchsorted(salience.times_ms, cand_w0, side="left"))
        f1 = int(np.searchsorted(salience.times_ms, cand_w0 + win_ms, side="left"))
        if f1 - f0 >= 200 and float(np.median(salience.frame_rms_db[f0:f1])) > -22.0:
            if drums_10 is not None and drums_10.size > 0:
                d0 = max(0, int(cand_w0 // 100.0))
                d1 = min(int(drums_10.size), int((cand_w0 + win_ms) // 100.0))
                sc = float(np.median(drums_10[d0:d1])) if d1 > d0 else 0.0
            else:
                sc = float(np.mean(salience.band_flux[f0:f1, :2]))
            if sc < best_score:
                best_score = sc
                best_w0 = cand_w0
        cand_w0 += 2000.0
    w0, w1 = best_w0, best_w0 + win_ms

    keep = (s < w0) | (s > w1)
    dt_q = float(rng.uniform(62.5, 95.0))
    ts_q = np.arange(w0 + 50.0, w1 - 50.0, dt_q, dtype=np.float64)
    qs: list[float] = []
    ql: list[int] = []
    for k_i, t_q in enumerate(ts_q):
        if k_i % 3 != 2:
            for lane_i in range(4):
                qs.append(float(t_q))
                ql.append(lane_i)
        else:
            drop_l = int(rng.integers(0, 4))
            for lane_i in range(4):
                if lane_i != drop_l:
                    qs.append(float(t_q))
                    ql.append(lane_i)
    n_q = len(qs)
    qs_a = np.asarray(qs, dtype=np.float64)
    ns, ne, nl, nln, nhs, nvol = _cleanup_notes_arrays(
        np.concatenate([s[keep], qs_a]),
        np.concatenate([e[keep], qs_a]),
        np.concatenate([l[keep], np.asarray(ql, dtype=np.uint8)]),
        np.concatenate([ln[keep], np.zeros(n_q, dtype=bool)]),
        np.concatenate([hs[keep], np.zeros(n_q, dtype=np.uint8)]),
        np.concatenate([vol[keep], np.full(n_q, 80, dtype=np.uint8)]),
    )
    cor = replace(chart, start_ms=ns, end_ms=ne, lane=nl, is_ln=nln, hitsound=nhs, volume=nvol)
    return CorruptedSample(
        chart=cor,
        salience=salience,
        audio_ssm=audio_ssm,
        ssm_beat_grid=chart.beat_grid,
        meta={"drumless_4k_w0": w0, "drumless_4k_w1": w1},
    )


def _corrupt_climax_light_stream_collapse(
    chart: EvalChart,
    salience: AudioSalience,
    audio_ssm: AudioSSMResult,
    rng: np.random.Generator,
) -> CorruptedSample:
    """v4.2 Family #11: strip chords in loudest drum climax to 1K light stream or 1/1 jumps (14:31/19:05/21:08)."""
    s = np.asarray(chart.start_ms, dtype=np.float64)
    e = np.asarray(chart.end_ms, dtype=np.float64)
    l = np.asarray(chart.lane, dtype=np.uint8)
    ln = np.asarray(chart.is_ln, dtype=bool)
    hs = np.asarray(chart.hitsound, dtype=np.uint8)
    vol = np.asarray(chart.volume, dtype=np.uint8)
    if s.size == 0 or salience.times_ms.size < 400:
        return CorruptedSample(chart=chart, salience=salience, audio_ssm=audio_ssm, ssm_beat_grid=chart.beat_grid)

    dur_ms = float(salience.times_ms[-1])
    win_ms = min(14000.0, max(8000.0, 0.30 * dur_ms))
    drums_10 = salience.drums_rms_db_10hz
    best_w0 = 0.0
    best_score = -1e9
    cand_w0 = 0.0
    while cand_w0 + win_ms <= dur_ms + 1.0:
        f0 = int(np.searchsorted(salience.times_ms, cand_w0, side="left"))
        f1 = int(np.searchsorted(salience.times_ms, cand_w0 + win_ms, side="left"))
        if f1 - f0 >= 200:
            if drums_10 is not None and drums_10.size > 0:
                d0 = max(0, int(cand_w0 // 100.0))
                d1 = min(int(drums_10.size), int((cand_w0 + win_ms) // 100.0))
                sc = float(np.median(drums_10[d0:d1])) if d1 > d0 else -120.0
            else:
                sc = float(np.median(salience.frame_rms_db[f0:f1]))
            if sc > best_score:
                best_score = sc
                best_w0 = cand_w0
        cand_w0 += 2000.0
    w0, w1 = best_w0, best_w0 + win_ms

    keep = (s < w0) | (s > w1)
    mode = "whole_beat_jumps" if float(rng.random()) < 0.5 else "light_1k_stream"
    cs: list[float] = []
    cl: list[int] = []
    if mode == "whole_beat_jumps":
        dt_c = float(rng.uniform(240.0, 320.0))
        ts_c = np.arange(w0 + 50.0, w1 - 50.0, dt_c, dtype=np.float64)
        for k_i, t_c in enumerate(ts_c):
            pair = (0, 1) if (k_i % 2 == 0) else (2, 3)
            for ln_i in pair:
                cs.append(float(t_c))
                cl.append(ln_i)
    else:
        dt_c = float(rng.uniform(110.0, 150.0))
        ts_c = np.arange(w0 + 50.0, w1 - 50.0, dt_c, dtype=np.float64)
        for k_i, t_c in enumerate(ts_c):
            cs.append(float(t_c))
            cl.append(k_i % 4)
    n_c = len(cs)
    cs_a = np.asarray(cs, dtype=np.float64)
    ns, ne, nl, nln, nhs, nvol = _cleanup_notes_arrays(
        np.concatenate([s[keep], cs_a]),
        np.concatenate([e[keep], cs_a]),
        np.concatenate([l[keep], np.asarray(cl, dtype=np.uint8)]),
        np.concatenate([ln[keep], np.zeros(n_c, dtype=bool)]),
        np.concatenate([hs[keep], np.zeros(n_c, dtype=np.uint8)]),
        np.concatenate([vol[keep], np.full(n_c, 80, dtype=np.uint8)]),
    )
    cor = replace(chart, start_ms=ns, end_ms=ne, lane=nl, is_ln=nln, hitsound=nhs, volume=nvol)
    return CorruptedSample(
        chart=cor,
        salience=salience,
        audio_ssm=audio_ssm,
        ssm_beat_grid=chart.beat_grid,
        meta={"collapse_mode": mode, "w0": w0, "w1": w1},
    )


def _corrupt_boundary_lag_smear(
    chart: EvalChart,
    salience: AudioSalience,
    audio_ssm: AudioSSMResult,
    rng: np.random.Generator,
    *,
    structure: StructureFeatures | None = None,
) -> CorruptedSample:
    """v4.3 Family #12: shift section climax density transition 2-4 bars off true SongFormer boundary."""
    s = np.asarray(chart.start_ms, dtype=np.float64)
    e = np.asarray(chart.end_ms, dtype=np.float64)
    l = np.asarray(chart.lane, dtype=np.uint8)
    ln = np.asarray(chart.is_ln, dtype=bool)
    hs = np.asarray(chart.hitsound, dtype=np.uint8)
    vol = np.asarray(chart.volume, dtype=np.uint8)
    n_bars = int(audio_ssm.novelty.size)
    if s.size < 20 or n_bars < 8:
        return CorruptedSample(chart=chart, salience=salience, audio_ssm=audio_ssm, ssm_beat_grid=chart.beat_grid)

    # Locate strongest interior boundary bar from SongFormer (or fallback Audio-SSM novelty)
    bar_starts = np.array([chart.beat_grid.bar_bounds_ms(b)[0] for b in range(n_bars)], dtype=np.float64)
    bnd_bar: int | None = None
    if structure is not None and len(structure.segments) >= 2:
        cand_b: list[tuple[float, int]] = []
        sf_t_ms = structure.frame_times_sec * 1000.0
        for seg in structure.segments[1:]:
            t_ms = float(seg.start_sec) * 1000.0
            b_idx = int(np.argmin(np.abs(bar_starts - t_ms)))
            if 3 <= b_idx <= n_bars - 4:
                j0 = int(np.searchsorted(sf_t_ms, t_ms - 500.0, side="left"))
                j1 = int(np.searchsorted(sf_t_ms, t_ms + 500.0, side="right"))
                p_b = float(np.max(structure.boundary_prob[j0:j1])) if j1 > j0 else 0.5
                cand_b.append((p_b + 0.3 * float(audio_ssm.novelty[b_idx]), b_idx))
        if cand_b:
            cand_b.sort(reverse=True)
            bnd_bar = cand_b[int(rng.integers(0, min(3, len(cand_b))))][1]
    if bnd_bar is None:
        interior = audio_ssm.novelty[3 : n_bars - 3]
        bnd_bar = 3 + int(np.argmax(interior))

    lag_bars = min(int(rng.integers(2, 5)), bnd_bar, n_bars - bnd_bar)  # 2..4 bars smear (strictly symmetric!)
    b0 = max(0, bnd_bar - lag_bars)
    b1 = min(n_bars - 1, bnd_bar + lag_bars - 1)
    t_pre0 = float(chart.beat_grid.bar_bounds_ms(b0)[0])
    t_bnd = float(chart.beat_grid.bar_bounds_ms(bnd_bar)[0])
    t_post1 = float(chart.beat_grid.bar_bounds_ms(b1)[1])

    # Swap/smear density across boundary strictly ON-BEAT (zero off-grid +45ms lag bias!)
    in_pre = (s >= t_pre0) & (s < t_bnd)
    in_post = (s >= t_bnd) & (s < t_post1)
    n_pre = int(np.sum(in_pre))
    n_post = int(np.sum(in_post))
    keep = ~(in_pre | in_post)

    pre_s, pre_e, pre_l, pre_ln, pre_hs, pre_v = s[in_pre], e[in_pre], l[in_pre], ln[in_pre], hs[in_pre], vol[in_pre]
    post_s, post_e, post_l, post_ln, post_hs, post_v = s[in_post], e[in_post], l[in_post], ln[in_post], hs[in_post], vol[in_post]

    if abs(n_post - n_pre) >= max(12, int(0.25 * max(n_pre, n_post, 1))):
        # True density contrast exists across boundary -> beat-preserving swap of pre & post bars!
        b_pre0 = float(chart.beat_grid.ms_to_beat(t_pre0))
        b_bnd = float(chart.beat_grid.ms_to_beat(t_bnd))
        b_post1 = float(chart.beat_grid.ms_to_beat(t_post1))
        pre_beats_span = max(1.0, b_bnd - b_pre0)
        post_beats_span = max(1.0, b_post1 - b_bnd)
        post_rel_b = chart.beat_grid.ms_to_beat(post_s) - b_bnd
        pre_rel_b = chart.beat_grid.ms_to_beat(pre_s) - b_pre0
        new_pre_s = np.clip(chart.beat_grid.beat_to_ms(b_pre0 + np.minimum(post_rel_b, pre_beats_span - 0.125)), t_pre0, t_bnd - 5.0)
        new_pre_e = new_pre_s + np.maximum(0.0, post_e - post_s)
        new_post_s = np.clip(chart.beat_grid.beat_to_ms(b_bnd + np.minimum(pre_rel_b, post_beats_span - 0.125)), t_bnd, t_post1 - 5.0)
        new_post_e = new_post_s + np.maximum(0.0, pre_e - pre_s)
        add_s = np.concatenate([new_pre_s, new_post_s])
        add_e = np.concatenate([new_pre_e, new_post_e])
        add_l = np.concatenate([post_l, pre_l])
        add_ln = np.concatenate([post_ln, pre_ln])
        add_hs = np.concatenate([post_hs, pre_hs])
        add_v = np.concatenate([post_v, pre_v])
    else:
        # Densities were flat around boundary -> hollow post-boundary bars & double pre-boundary on exact same beat timestamps (chords, zero ms shift!)
        thin_mask = (np.arange(post_s.size) % 4) == 0
        dup_l = ((pre_l.astype(np.int64) + 1) % 4).astype(np.uint8)
        add_s = np.concatenate([pre_s, pre_s, post_s[thin_mask]])
        add_e = np.concatenate([pre_e, pre_s, post_e[thin_mask]])
        add_l = np.concatenate([pre_l, dup_l, post_l[thin_mask]])
        add_ln = np.concatenate([pre_ln, np.zeros(pre_s.size, dtype=bool), post_ln[thin_mask]])
        add_hs = np.concatenate([pre_hs, np.zeros(pre_s.size, dtype=np.uint8), post_hs[thin_mask]])
        add_v = np.concatenate([pre_v, np.full(pre_s.size, 80, dtype=np.uint8), post_v[thin_mask]])

    ns, ne, nl, nln, nhs, nvol = _cleanup_notes_arrays(
        np.concatenate([s[keep], add_s]),
        np.concatenate([e[keep], add_e]),
        np.concatenate([l[keep], add_l]),
        np.concatenate([ln[keep], add_ln]),
        np.concatenate([hs[keep], add_hs]),
        np.concatenate([vol[keep], add_v]),
    )
    cor = replace(chart, start_ms=ns, end_ms=ne, lane=nl, is_ln=nln, hitsound=nhs, volume=nvol)
    return CorruptedSample(
        chart=cor,
        salience=salience,
        audio_ssm=audio_ssm,
        ssm_beat_grid=chart.beat_grid,
        meta={"bnd_bar": bnd_bar, "lag_bars": lag_bars},
    )


def _corrupt_style_minijack_collapse(
    chart: EvalChart,
    salience: AudioSalience,
    audio_ssm: AudioSSMResult,
    rng: np.random.Generator,
) -> CorruptedSample:
    """v4.3 Family #13: strip rapid <=125ms minijacks (or collapse chords/1K stream) while preserving s_pos == s_neg."""
    s = np.asarray(chart.start_ms, dtype=np.float64)
    e = np.asarray(chart.end_ms, dtype=np.float64)
    l = np.asarray(chart.lane, dtype=np.uint8)
    ln = np.asarray(chart.is_ln, dtype=bool)
    hs = np.asarray(chart.hitsound, dtype=np.uint8)
    vol = np.asarray(chart.volume, dtype=np.uint8)
    if s.size < 12:
        return CorruptedSample(chart=chart, salience=salience, audio_ssm=audio_ssm, ssm_beat_grid=chart.beat_grid)

    row_groups = _group_row_indices_2ms(s)
    # Count rapid minijacks (shared lane with dt <= 125 ms)
    n_mj_rows = 0
    prev_t = -1e9
    prev_lanes: set[int] = set()
    mj_row_flags: list[bool] = []
    for grp in row_groups:
        t_r = float(np.mean(s[grp]))
        cur_lanes = {int(l[idx]) for idx in grp}
        is_mj = (0.0 < (t_r - prev_t) <= 125.0) and bool(cur_lanes & prev_lanes)
        mj_row_flags.append(is_mj)
        if is_mj:
            n_mj_rows += 1
        prev_t = t_r
        prev_lanes = cur_lanes

    # Collapse rows into monotonous lane-alternating 1K stream (zero minijacks, zero chords on collapsed rows)
    out_s: list[float] = []
    out_e: list[float] = []
    out_l: list[int] = []
    out_ln: list[bool] = []
    out_hs: list[int] = []
    out_vol: list[int] = []
    alt_lane = int(rng.integers(0, 4))
    collapse_all_jacks = (chart.style_subtype != "minijacks") or (
        n_mj_rows < max(16, int(0.08 * len(row_groups)))
    )
    n_chord_rows = sum(1 for grp in row_groups if len(grp) >= 2)
    is_pure_1k_stream = collapse_all_jacks and (
        n_chord_rows < max(8, int(0.12 * len(row_groups)))
        and n_mj_rows < max(8, int(0.06 * len(row_groups)))
    )
    trill_a = int(rng.integers(0, 3))
    trill_b = trill_a + 1
    trill_step = 0
    for grp, is_mj in zip(row_groups, mj_row_flags):
        if is_mj or (collapse_all_jacks and len(grp) >= 2) or (collapse_all_jacks and float(rng.random()) < 0.85):
            i0 = int(grp[0])
            out_s.append(float(s[i0]))
            out_e.append(float(s[i0]))
            if is_pure_1k_stream:
                out_l.append(trill_a if (trill_step % 2 == 0) else trill_b)
                trill_step += 1
            else:
                out_l.append(alt_lane)
                alt_lane = (alt_lane + 1) % 4
            out_ln.append(False)
            out_hs.append(int(hs[i0]))
            out_vol.append(int(vol[i0]))
        else:
            cur_lanes: set[int] = set()
            for idx in grp:
                ln_i = int(l[idx])
                cur_lanes.add(ln_i)
                out_s.append(float(s[idx]))
                out_e.append(float(e[idx]))
                out_l.append(ln_i)
                out_ln.append(bool(ln[idx]))
                out_hs.append(int(hs[idx]))
                out_vol.append(int(vol[idx]))
            free_lanes = [k for k in range(4) if k not in cur_lanes]
            alt_lane = (
                free_lanes[int(rng.integers(0, len(free_lanes)))]
                if free_lanes
                else (alt_lane + 1) % 4
            )

    ns, ne, nl, nln, nhs, nvol = _cleanup_notes_arrays(
        np.asarray(out_s, dtype=np.float64),
        np.asarray(out_e, dtype=np.float64),
        np.asarray(out_l, dtype=np.uint8),
        np.asarray(out_ln, dtype=bool),
        np.asarray(out_hs, dtype=np.uint8),
        np.asarray(out_vol, dtype=np.uint8),
    )
    # CRITICAL ANTI-SHORTCUT INVARIANT: NEVER mutate neg's style tokens away from pos!
    # Keep s_pos == s_neg identically so Critic never learns an anti-jacks/anti-minijacks token prior.
    cor = replace(chart, start_ms=ns, end_ms=ne, lane=nl, is_ln=nln, hitsound=nhs, volume=nvol)
    return CorruptedSample(
        chart=cor,
        salience=salience,
        audio_ssm=audio_ssm,
        ssm_beat_grid=chart.beat_grid,
        disable_dropout_slot="style",
        meta={"n_mj_stripped": n_mj_rows, "collapsed_all_patterns": bool(collapse_all_jacks)},
    )


def _resize_row_notes(
    grp: Sequence[int],
    target_sz: int,
    s: np.ndarray,
    e: np.ndarray,
    l: np.ndarray,
    ln: np.ndarray,
    hs: np.ndarray,
    vol: np.ndarray,
    rng: np.random.Generator,
) -> list[tuple[float, float, int, bool, int, int]]:
    """Resize a single 2ms chord row to target_sz in [1, 4], preserving existing timing & hitsounds."""
    tgt = max(1, min(4, int(target_sz)))
    old_sz = len(grp)
    if old_sz == 0:
        return []
    if tgt == old_sz:
        return [
            (float(s[idx]), float(e[idx]), int(l[idx]), bool(ln[idx]), int(hs[idx]), int(vol[idx]))
            for idx in grp
        ]
    if tgt < old_sz:
        # Prefer dropping non-LN notes first to avoid unnecessary hold truncation
        ln_idxs = [idx for idx in grp if bool(ln[idx])]
        rice_idxs = [idx for idx in grp if not bool(ln[idx])]
        if len(ln_idxs) >= tgt:
            chosen = [ln_idxs[int(k)] for k in rng.choice(len(ln_idxs), size=tgt, replace=False)]
        else:
            need_r = tgt - len(ln_idxs)
            pick_r = [rice_idxs[int(k)] for k in rng.choice(len(rice_idxs), size=need_r, replace=False)]
            chosen = ln_idxs + pick_r
        return [
            (float(s[idx]), float(e[idx]), int(l[idx]), bool(ln[idx]), int(hs[idx]), int(vol[idx]))
            for idx in chosen
        ]
    # tgt > old_sz: keep existing notes and add free-lane rice notes at the row anchor time
    out = [
        (float(s[idx]), float(e[idx]), int(l[idx]), bool(ln[idx]), int(hs[idx]), int(vol[idx]))
        for idx in grp
    ]
    used_lanes = {int(l[idx]) & 3 for idx in grp}
    free_lanes = [k for k in range(4) if k not in used_lanes]
    add_n = min(tgt - old_sz, len(free_lanes))
    if add_n > 0:
        i0 = int(grp[0])
        t_row = float(s[i0])
        hs0 = int(hs[i0])
        vol0 = int(vol[i0])
        picked = [free_lanes[int(k)] for k in rng.choice(len(free_lanes), size=add_n, replace=False)]
        for pl in picked:
            out.append((t_row, t_row, int(pl), False, hs0, vol0))
    return out


def _corrupt_fill_accent_inversion(
    chart: EvalChart,
    salience: AudioSalience,
    audio_ssm: AudioSSMResult,
    rng: np.random.Generator,
    *,
    force_variant: Literal["auto", "fill_inversion", "brake_overrun"] = "auto",
) -> CorruptedSample:
    """v4.4 Family #14: invert sub-beat fill accents (42334->42244 / 42444->44244) OR inject brake overrun ghosts."""
    s = np.asarray(chart.start_ms, dtype=np.float64)
    e = np.asarray(chart.end_ms, dtype=np.float64)
    l = np.asarray(chart.lane, dtype=np.uint8)
    ln = np.asarray(chart.is_ln, dtype=bool)
    hs = np.asarray(chart.hitsound, dtype=np.uint8)
    vol = np.asarray(chart.volume, dtype=np.uint8)
    if s.size < 8:
        return CorruptedSample(chart=chart, salience=salience, audio_ssm=audio_ssm, ssm_beat_grid=chart.beat_grid)

    row_groups = _group_row_indices_2ms(s)
    n_rows = len(row_groups)
    if n_rows < 6:
        return CorruptedSample(chart=chart, salience=salience, audio_ssm=audio_ssm, ssm_beat_grid=chart.beat_grid)

    r_times = np.array([float(np.mean(s[g])) for g in row_groups], dtype=np.float64)
    r_sizes = np.array([len(g) for g in row_groups], dtype=np.int32)
    beat_grid = chart.beat_grid
    t_frames = np.asarray(salience.times_ms, dtype=np.float64)
    kick, snare, _, _ = _resolve_drum_3band_curves(salience)
    drum_imp = 0.55 * kick + 0.45 * snare

    # Local quarter-beat duration and per-row +/-15 ms drum impulse
    r_beats = beat_grid.ms_to_beat(r_times)
    r_bars = beat_grid.bar_index(r_times)
    r_bibs = beat_grid.beat_in_bar(r_times)
    r_meters = beat_grid.meter_at(r_times)
    bl_arr = np.maximum(
        np.array([float(beat_grid.beat_to_ms(b + 1.0) - beat_grid.beat_to_ms(b)) for b in r_beats], dtype=np.float64),
        60.0,
    )
    q_arr = bl_arr * 0.25

    row_imp = np.zeros(n_rows, dtype=np.float64)
    if t_frames.size > 0:
        f_lo = np.searchsorted(t_frames, r_times - 15.0, side="left")
        f_hi = np.searchsorted(t_frames, r_times + 15.0, side="right")
        for ri in range(n_rows):
            i0 = int(f_lo[ri])
            i1 = int(f_hi[ri])
            if i1 > i0:
                row_imp[ri] = float(np.max(drum_imp[i0:i1]))

    # 1) Identify abrupt musical brakes / stops (gap >= 2.2*q and >= 220 ms with post-note energy drop)
    brake_candidates: list[tuple[int, float, float]] = []
    rms_db = np.asarray(salience.frame_rms_db, dtype=np.float64)
    sal_arr = np.asarray(salience.salience, dtype=np.float64)
    for ri in range(n_rows - 1):
        dt = float(r_times[ri + 1] - r_times[ri])
        q_i = float(q_arr[ri])
        if dt < max(2.2 * q_i, 220.0):
            continue
        if t_frames.size > 0:
            p0 = int(np.searchsorted(t_frames, r_times[ri] - 120.0, side="left"))
            p1 = int(np.searchsorted(t_frames, r_times[ri] + 15.0, side="right"))
            a0 = int(np.searchsorted(t_frames, r_times[ri] + 40.0, side="left"))
            a1 = int(np.searchsorted(t_frames, min(r_times[ri] + 320.0, r_times[ri + 1] - 30.0), side="right"))
            if p1 > p0 and a1 > a0:
                pre_rms = float(np.mean(rms_db[p0:p1]))
                post_rms = float(np.mean(rms_db[a0:a1]))
                pre_sal = float(np.max(sal_arr[p0:p1]))
                post_sal = float(np.mean(sal_arr[a0:a1]))
                pre_di = float(np.max(drum_imp[p0:p1]))
                post_di = float(np.mean(drum_imp[a0:a1]))
                is_brake = (
                    (post_rms <= pre_rms - 3.5)
                    or (pre_sal > 0.10 and post_sal <= 0.40 * pre_sal)
                    or (pre_di > 0.10 and post_di <= 0.35 * pre_di)
                )
                if is_brake:
                    brake_candidates.append((ri, dt, q_i))

    # 2) Identify 1/4th-beat fill / accented beat windows
    beat_rows_map: dict[tuple[int, int], list[int]] = {}
    for ri in range(n_rows):
        b_i = int(r_bars[ri])
        m_i = max(1, int(r_meters[ri]))
        q_slot = int(math.floor(float(r_bibs[ri]) * 4.0 + 0.5))
        if q_slot >= m_i * 4:
            b_i += 1
            q_slot = 0
        elif q_slot < 0:
            q_slot = 0
        beat_i = q_slot // 4
        beat_rows_map.setdefault((b_i, beat_i), []).append(ri)

    fill_beats: list[tuple[float, tuple[int, int], list[int]]] = []
    for (b_i, beat_i), r_list in beat_rows_map.items():
        if len(r_list) < 3:
            continue
        ts_b = r_times[r_list]
        dts_b = np.diff(ts_b)
        q_b = float(np.median(q_arr[r_list]))
        q_frac = float(np.mean((dts_b >= 0.72 * q_b) & (dts_b <= 1.32 * q_b)))
        if q_frac < 0.60:
            continue
        sz_b = r_sizes[r_list]
        imp_b = row_imp[r_list]
        is_phrase_end = (beat_i >= 2) or ((b_i % 4) == 3)
        is_double_fill = len(r_list) >= 4 and int(sz_b[2]) >= 3 and int(sz_b[3]) >= 3
        contrast = float(np.ptp(sz_b)) + 2.0 * float(np.ptp(imp_b))
        prio = (4.0 if is_double_fill else 0.0) + (1.5 if is_phrase_end else 0.0) + contrast
        fill_beats.append((prio, (b_i, beat_i), r_list))
    fill_beats.sort(key=lambda item: (-item[0], item[1]))

    # Choose variant cleanly
    if force_variant == "brake_overrun" and brake_candidates:
        do_fill = False
        do_brake = True
        variant_name = "brake_overrun"
    elif force_variant == "fill_inversion" and fill_beats:
        do_fill = True
        do_brake = False
        variant_name = "fill_inversion"
    else:
        if brake_candidates and fill_beats:
            if len(brake_candidates) >= 4 and float(rng.random()) < 0.35:
                do_fill = False
                do_brake = True
                variant_name = "brake_overrun"
            elif float(rng.random()) < 0.35:
                do_fill = True
                do_brake = True
                variant_name = "fill_and_brake_overrun"
            else:
                do_fill = True
                do_brake = False
                variant_name = "fill_inversion"
        elif brake_candidates:
            do_fill = False
            do_brake = True
            variant_name = "brake_overrun"
        else:
            do_fill = True
            do_brake = False
            variant_name = "fill_inversion"

    row_target_sz: dict[int, int] = {}
    n_inverted_beats = 0
    if do_fill and fill_beats:
        n_pick = min(len(fill_beats), max(4, int(round(0.45 * len(fill_beats)))))
        n_pick = min(n_pick, 64)
        # Prioritize top phrase-ending double-snare fills, plus random sample of remaining accented 1/4th beats
        n_top = min(n_pick, max(2, n_pick // 2))
        selected = fill_beats[:n_top]
        if n_pick > n_top and len(fill_beats) > n_top:
            rem = fill_beats[n_top:]
            idxs = rng.choice(len(rem), size=min(n_pick - n_top, len(rem)), replace=False)
            selected.extend(rem[int(i)] for i in idxs)
        for _, _, r_list in selected:
            sz_b = [int(r_sizes[ri]) for ri in r_list]
            imp_b = np.array([row_imp[ri] for ri in r_list], dtype=np.float64)
            k_len = len(r_list)
            if max(sz_b) > min(sz_b):
                if k_len >= 4 and sz_b[2] >= 3 and sz_b[3] >= 3 and sz_b[1] <= 2:
                    # Exact double-snare inversion: 4233(4) -> 4224(4), 4244(4) -> 4424(4) (0 note-count delta!)
                    new_sz = list(sz_b)
                    if sz_b[2] == 3 and sz_b[3] == 3:
                        new_sz[2] = 2
                        new_sz[3] = 4
                    else:
                        new_sz[1] = sz_b[2]
                        new_sz[2] = sz_b[1]
                else:
                    # Anti-sort chord sizes against local drum impulse (exact same beat note count -> preserves SR!)
                    order_imp = np.argsort(imp_b, kind="stable")
                    desc_sz = sorted(sz_b, reverse=True)
                    new_sz = [0] * k_len
                    for pos_rank, loc_idx in enumerate(order_imp):
                        new_sz[int(loc_idx)] = desc_sz[pos_rank]
                    if new_sz == sz_b:
                        # Break tie deterministically by swapping strong/weak adjacent subdivisions
                        new_sz = sz_b[1:] + sz_b[:1]
                for ri, nsz in zip(r_list, new_sz):
                    row_target_sz[ri] = int(nsz)
                n_inverted_beats += 1
            else:
                # Flat chord-size beat (e.g., 1111 or 2222): spike lowest-impulse off-beat & thin peak slot
                k_val = sz_b[0]
                new_sz = list(sz_b)
                weak_idx = int(np.argmin(imp_b))
                strong_idx = int(np.argmax(imp_b))
                if weak_idx == strong_idx:
                    weak_idx = 1 if k_len > 1 else 0
                    strong_idx = 0
                if k_val == 1:
                    new_sz[weak_idx] = 3
                    if k_len >= 4:
                        other_weak = 3 if weak_idx != 3 else 1
                        new_sz[other_weak] = 2
                else:
                    new_sz[weak_idx] = min(4, k_val + 1)
                    new_sz[strong_idx] = max(1, k_val - 1)
                for ri, nsz in zip(r_list, new_sz):
                    row_target_sz[ri] = int(nsz)
                n_inverted_beats += 1

    # Fallback if chart had neither 1/4th runs nor detected brakes
    if (not row_target_sz) and (not do_brake):
        step_pick = max(1, n_rows // 16)
        for ri in range(1, n_rows, step_pick):
            cur_sz = int(r_sizes[ri])
            row_target_sz[ri] = 1 if cur_sz >= 3 else min(4, cur_sz + 2)
            n_inverted_beats += 1

    out_notes: list[tuple[float, float, int, bool, int, int]] = []
    for ri, grp in enumerate(row_groups):
        tgt = row_target_sz.get(ri, len(grp))
        out_notes.extend(_resize_row_notes(grp, tgt, s, e, l, ln, hs, vol, rng))

    # Inject 1-2 overrun ghost rows into abrupt musical brakes/stops
    n_overrun_notes = 0
    if do_brake and brake_candidates:
        pick_b = brake_candidates
        if len(pick_b) > 16:
            idxs = sorted(int(i) for i in rng.choice(len(pick_b), size=16, replace=False))
            pick_b = [pick_b[i] for i in idxs]
        for ri, dt, q_i in pick_b:
            t_base = float(r_times[ri])
            i0 = int(row_groups[ri][0])
            hs0 = int(hs[i0])
            vol0 = int(vol[i0])
            n_ghost_rows = 2 if (dt >= 3.2 * q_i and float(rng.random()) < 0.70) else 1
            for k_g in range(1, n_ghost_rows + 1):
                t_g = t_base + float(k_g) * q_i
                if t_g >= float(r_times[ri + 1]) - 0.5 * q_i:
                    break
                g_sz = min(4, max(2, int(r_sizes[ri]))) if int(r_sizes[ri]) >= 2 else int(rng.integers(1, 3))
                lanes_g = [int(k) for k in rng.choice(4, size=g_sz, replace=False)]
                for lg in lanes_g:
                    out_notes.append((t_g, t_g, lg, False, hs0, vol0))
                    n_overrun_notes += 1

    if not out_notes:
        return CorruptedSample(chart=chart, salience=salience, audio_ssm=audio_ssm, ssm_beat_grid=chart.beat_grid)

    cor = _rebuild_chart(
        chart,
        np.array([n[0] for n in out_notes], dtype=np.float64),
        np.array([n[1] for n in out_notes], dtype=np.float64),
        np.array([n[2] for n in out_notes], dtype=np.uint8),
        np.array([n[3] for n in out_notes], dtype=bool),
        np.array([n[4] for n in out_notes], dtype=np.uint8),
        np.array([n[5] for n in out_notes], dtype=np.uint8),
    )
    return CorruptedSample(
        chart=cor,
        salience=salience,
        audio_ssm=audio_ssm,
        ssm_beat_grid=chart.beat_grid,
        meta={
            "variant": variant_name,
            "n_inverted_beats": int(n_inverted_beats),
            "n_overrun_notes": int(n_overrun_notes),
        },
    )


def _corrupt_inconsistent_repeat_motif(
    chart: EvalChart,
    salience: AudioSalience,
    audio_ssm: AudioSSMResult,
    rng: np.random.Generator,
) -> CorruptedSample:
    """v4.4 Family #15: perturb chord-size contour on one occurrence of repeated beats (sim_beat >= 0.97)."""
    s = np.asarray(chart.start_ms, dtype=np.float64)
    e = np.asarray(chart.end_ms, dtype=np.float64)
    l = np.asarray(chart.lane, dtype=np.uint8)
    ln = np.asarray(chart.is_ln, dtype=bool)
    hs = np.asarray(chart.hitsound, dtype=np.uint8)
    vol = np.asarray(chart.volume, dtype=np.uint8)
    if s.size < 8:
        return CorruptedSample(chart=chart, salience=salience, audio_ssm=audio_ssm, ssm_beat_grid=chart.beat_grid)

    row_groups = _group_row_indices_2ms(s)
    n_rows = len(row_groups)
    if n_rows < 6:
        return CorruptedSample(chart=chart, salience=salience, audio_ssm=audio_ssm, ssm_beat_grid=chart.beat_grid)

    r_times = np.array([float(np.mean(s[g])) for g in row_groups], dtype=np.float64)
    r_sizes = np.array([len(g) for g in row_groups], dtype=np.int32)
    beat_grid = chart.beat_grid
    r_bars = beat_grid.bar_index(r_times)
    r_bibs = beat_grid.beat_in_bar(r_times)
    r_meters = beat_grid.meter_at(r_times)

    # Map rows into (bar, beat_in_bar) -> list of (row_idx, sub4)
    beat_rows: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for ri in range(n_rows):
        b_i = int(r_bars[ri])
        m_i = max(1, int(r_meters[ri]))
        q_slot = int(math.floor(float(r_bibs[ri]) * 4.0 + 0.5))
        if q_slot >= m_i * 4:
            b_i += 1
            q_slot = 0
        elif q_slot < 0:
            q_slot = 0
        beat_i = q_slot // 4
        sub_j = q_slot % 4
        beat_rows.setdefault((b_i, beat_i), []).append((ri, sub_j))

    mp_bar = np.asarray(audio_ssm.matched_prior_bar, dtype=np.int32)
    mp_sim = np.asarray(audio_ssm.matched_prior_sim, dtype=np.float32)
    beat_sim = getattr(audio_ssm, "matched_prior_beat_sim", None)
    beat_sim_arr = np.asarray(beat_sim, dtype=np.float32) if beat_sim is not None else None
    n_bars = int(mp_bar.size)

    def _collect_candidates(min_beat_sim: float | None, min_bar_sim: float | None) -> list[tuple[int, int, int]]:
        cands: list[tuple[int, int, int]] = []
        for b_i in range(n_bars):
            bp = int(mp_bar[b_i])
            if bp < 0 or bp >= n_bars:
                continue
            if min_bar_sim is not None and float(mp_sim[b_i]) < min_bar_sim:
                continue
            max_m = int(beat_sim_arr.shape[1]) if (beat_sim_arr is not None and beat_sim_arr.ndim == 2) else 4
            for beat_i in range(max_m):
                if min_beat_sim is not None:
                    if beat_sim_arr is None or beat_sim_arr.ndim != 2 or b_i >= beat_sim_arr.shape[0]:
                        continue
                    if not (beat_sim_arr[b_i, beat_i] >= np.float32(min_beat_sim)):
                        continue
                if len(beat_rows.get((b_i, beat_i), ())) >= 2 and len(beat_rows.get((bp, beat_i), ())) >= 1:
                    cands.append((b_i, bp, beat_i))
        return cands

    candidates = _collect_candidates(0.97, None)
    tier_used = "sim_beat_0.97"
    if not candidates:
        candidates = _collect_candidates(0.92, None)
        tier_used = "sim_beat_0.92"
    if not candidates:
        candidates = _collect_candidates(None, 0.78)
        tier_used = "sim_bar_0.78"
    if not candidates:
        # Synthetic fallback for songs without matched_prior_bar repeats
        adj = np.asarray(audio_ssm.adjacent_bar_sim, dtype=np.float32)
        for (b_i, beat_i), lst in sorted(beat_rows.items()):
            if len(lst) >= 2 and b_i > 0 and (b_i < adj.size and float(adj[b_i]) >= 0.75 or (b_i % 2 == 1)):
                candidates.append((b_i, max(0, b_i - 1), beat_i))
        tier_used = "fallback_adj"

    # Protect prior occurrences so every perturbed beat diverges strictly from its matched prior!
    protected_priors: set[tuple[int, int]] = set()
    selected_beats: list[tuple[int, int]] = []
    perm_idx = rng.permutation(len(candidates)) if candidates else np.zeros(0, dtype=np.int64)
    for pi in perm_idx:
        b_i, bp, beat_i = candidates[int(pi)]
        if (b_i, beat_i) in protected_priors:
            continue
        if (bp, beat_i) in set(selected_beats):
            continue
        selected_beats.append((b_i, beat_i))
        protected_priors.add((bp, beat_i))

    # Perturb ~75% of independent repeated beats (at least all if <= 8) so motif consistency drops cleanly
    if len(selected_beats) > 8:
        n_keep = max(8, int(round(0.75 * len(selected_beats))))
        selected_beats = selected_beats[:n_keep]

    row_target_sz: dict[int, int] = {}
    dropped_rows: set[int] = set()
    n_perturbed = 0

    for key in selected_beats:
        entries = beat_rows.get(key)
        if not entries or len(entries) < 2:
            continue
        r_list = [ri for ri, _ in entries]
        sz_list = [int(r_sizes[ri]) for ri in r_list]
        k_len = len(r_list)
        if max(sz_list) > min(sz_list):
            # Contour perturbation: strongly distort [n_0, n_1, n_2, n_3] while keeping note count nearly constant!
            old_v = np.zeros(4, dtype=np.float64)
            for ri, sj in entries:
                old_v[sj] += float(r_sizes[ri])
            old_norm = max(float(np.linalg.norm(old_v)), 1e-6)

            cand_patterns: list[list[int]] = []
            # 1) Direct Spec examples: 4233 -> 4224 / 2424, 4232 -> 4222 / 2414 / reversed contour
            cand_patterns.append(list(reversed(sz_list)))
            cand_patterns.append(sz_list[1:] + sz_list[:1])
            cand_patterns.append(sz_list[2:] + sz_list[:2])
            if k_len >= 4:
                p_inv = [min(4, max(1, 5 - x)) for x in sz_list]
                cand_patterns.append(p_inv)
                p_flat = list(sz_list)
                p_flat[2] = max(1, p_flat[2] - 1)
                p_flat[3] = min(4, p_flat[3] + 1)
                cand_patterns.append(p_flat)

            best_pat = cand_patterns[0]
            best_cos = 2.0
            for pat in cand_patterns:
                if pat == sz_list:
                    continue
                nv = np.zeros(4, dtype=np.float64)
                for (_, sj), val in zip(entries, pat):
                    nv[sj] += float(val)
                nn = max(float(np.linalg.norm(nv)), 1e-6)
                cos_val = float(np.dot(old_v, nv) / (old_norm * nn))
                if cos_val < best_cos:
                    best_cos = cos_val
                    best_pat = pat
            for ri, nsz in zip(r_list, best_pat):
                row_target_sz[ri] = int(nsz)
            n_perturbed += 1
        else:
            # Uniform chord-size beat (e.g., 1111 or 2222): break contour symmetry by thinning + spiking
            k_val = sz_list[0]
            if k_len >= 3:
                drop_pos = int(rng.integers(1, k_len))
                dropped_rows.add(r_list[drop_pos])
                bump_pos = 0 if drop_pos != 0 else 1
                row_target_sz[r_list[bump_pos]] = min(4, k_val + 2)
            else:
                row_target_sz[r_list[0]] = max(1, k_val - 1) if k_val > 1 else 1
                row_target_sz[r_list[1]] = min(4, k_val + 2)
            n_perturbed += 1

    out_notes: list[tuple[float, float, int, bool, int, int]] = []
    for ri, grp in enumerate(row_groups):
        if ri in dropped_rows:
            continue
        tgt = row_target_sz.get(ri, len(grp))
        out_notes.extend(_resize_row_notes(grp, tgt, s, e, l, ln, hs, vol, rng))

    if not out_notes:
        return CorruptedSample(chart=chart, salience=salience, audio_ssm=audio_ssm, ssm_beat_grid=chart.beat_grid)

    cor = _rebuild_chart(
        chart,
        np.array([n[0] for n in out_notes], dtype=np.float64),
        np.array([n[1] for n in out_notes], dtype=np.float64),
        np.array([n[2] for n in out_notes], dtype=np.uint8),
        np.array([n[3] for n in out_notes], dtype=bool),
        np.array([n[4] for n in out_notes], dtype=np.uint8),
        np.array([n[5] for n in out_notes], dtype=np.uint8),
    )
    return CorruptedSample(
        chart=cor,
        salience=salience,
        audio_ssm=audio_ssm,
        ssm_beat_grid=chart.beat_grid,
        meta={
            "tier_used": tier_used,
            "n_perturbed_beats": int(n_perturbed),
            "n_candidate_beats": int(len(candidates)),
        },
    )


def corrupt_chart(
    family: str,
    chart: EvalChart,
    salience: AudioSalience,
    audio_ssm: AudioSSMResult,
    *,
    rng: np.random.Generator,
    cluster_id: str | None = None,
    is_pitch_relevant: bool = False,
    pr_corr: float | None = None,
    source_tier: str | None = None,
    raw_mma: Mapping[str, Any] | None = None,
    tag_frequencies: Mapping[str, float] | None = None,
    wrong_song_pool: Sequence[Mapping[str, Any]] | None = None,
    structure: StructureFeatures | None = None,
    style_vocab_version: str = "v4.2",
) -> CorruptedSample:
    """Apply one of the deterministic Wave-2 (8), v4.2 (11), v4.3 (13), or v4.4 (15) corruption families."""
    if family == "time_shift":
        return _corrupt_time_shift(chart, salience, audio_ssm, rng)
    if family == "chorus_hole":
        return _corrupt_chorus_hole(chart, salience, audio_ssm, rng)
    if family == "air_stuffing":
        return _corrupt_air_stuffing(chart, salience, audio_ssm, rng)
    if family == "broken_flow":
        return _corrupt_broken_flow(chart, salience, audio_ssm, rng, is_pitch_relevant=is_pitch_relevant)
    if family == "mechanical_loop":
        return _corrupt_mechanical_loop(chart, salience, audio_ssm, rng)
    if family == "layer_flip":
        return _corrupt_layer_flip(chart, salience, audio_ssm, rng)
    if family == "condition_mismatch":
        return _corrupt_condition_mismatch(
            chart,
            salience,
            audio_ssm,
            rng,
            pr_corr=pr_corr,
            source_tier=source_tier,
            raw_mma=raw_mma,
            tag_frequencies=tag_frequencies,
            style_vocab_version=style_vocab_version,
        )
    if family == "wrong_song":
        return _corrupt_wrong_song(
            chart,
            salience,
            audio_ssm,
            rng,
            cluster_id=cluster_id,
            wrong_song_pool=wrong_song_pool,
        )
    if family == "single_lane_vibro":
        return _corrupt_single_lane_vibro(chart, salience, audio_ssm, rng)
    if family == "drumless_interlude_4k":
        return _corrupt_drumless_interlude_4k(chart, salience, audio_ssm, rng)
    if family == "climax_light_stream_collapse":
        return _corrupt_climax_light_stream_collapse(chart, salience, audio_ssm, rng)
    if family == "boundary_lag_smear":
        return _corrupt_boundary_lag_smear(chart, salience, audio_ssm, rng, structure=structure)
    if family == "style_minijack_collapse":
        return _corrupt_style_minijack_collapse(chart, salience, audio_ssm, rng)
    if family == "fill_accent_inversion":
        return _corrupt_fill_accent_inversion(chart, salience, audio_ssm, rng)
    if family == "inconsistent_repeat_motif":
        return _corrupt_inconsistent_repeat_motif(chart, salience, audio_ssm, rng)
    raise ValueError(f"Unknown corruption family {family!r}; expected one of {CORRUPTION_FAMILIES_V44}")


# ---------------------------------------------------------------------------
# Training Loop, Internal critic_dev Selection & Post-Training T_cal Fit
# ---------------------------------------------------------------------------


_V43_MAJOR_IDS: frozenset[int] = frozenset(STYLE_TO_IDX_V43[f"major:{m}"] for m in STYLE_MAJORS)
_V43_SUB_IDS: frozenset[int] = frozenset(STYLE_TO_IDX_V43[f"sub:{s}"] for s in STYLE_SUBTYPES)
_V43_TECH_ID: int = STYLE_TO_IDX_V43["style:tech"]


def _apply_hierarchical_style_dropout_v43(
    style_ids: list[int],
    rng: np.random.Generator,
) -> list[int]:
    """Hierarchical v4.3 Critic style dropout (NEVER emits orphan sub:* without major:*)."""
    if not style_ids or style_ids == [0]:
        return [0]
    maj = [t for t in style_ids if t in _V43_MAJOR_IDS]
    sub = [t for t in style_ids if t in _V43_SUB_IDS]
    has_tech = _V43_TECH_ID in style_ids
    r = float(rng.random())
    if r < 0.25:
        return [0]
    if r < 0.40 and has_tech:
        return [_V43_TECH_ID]
    out: list[int] = []
    if maj:
        out.extend(maj)
        if sub and float(rng.random()) >= 0.35:
            out.extend(sub)
    if has_tech and float(rng.random()) >= 0.30:
        out.append(_V43_TECH_ID)
    return out if out else [0]


def _apply_condition_dropout(
    diff_id: int,
    style_ids: list[int],
    rng: np.random.Generator,
    *,
    disable_slot: Literal["diff", "style"] | None = None,
) -> tuple[int, list[int]]:
    out_diff = diff_id
    out_style = list(style_ids)
    if disable_slot != "diff" and float(rng.random()) < 0.15:
        out_diff = 0
    if disable_slot != "style":
        if float(rng.random()) < 0.20:
            out_style = [0]
        elif out_style != [0]:
            kept = [t for t in out_style if float(rng.random()) >= 0.25]
            out_style = kept if kept else [0]
    return out_diff, out_style


_CUDA_PAD_TIERS: tuple[int, ...] = (12_288, 16_384, 20_480, 28_672, MAX_CRITIC_FRAMES)


def _collate_critic_batch_cpu(
    items: Sequence[tuple[np.ndarray, int, int, list[int]]],
    *,
    pad_tiers: Sequence[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz = len(items)
    raw_max_t = max(int(x[0].shape[0]) for x in items)
    max_t = raw_max_t
    if pad_tiers:
        for tier in pad_tiers:
            if raw_max_t <= int(tier):
                max_t = min(MAX_CRITIC_FRAMES, int(tier))
                break
        else:
            max_t = min(MAX_CRITIC_FRAMES, raw_max_t)
    max_s = max(len(x[3]) for x in items)
    in_c = int(items[0][0].shape[1]) if items else CRITIC_IN_CHANNELS
    x_arr = np.zeros((bsz, max_t, in_c), dtype=np.float32)
    m_arr = np.zeros((bsz, max_t), dtype=bool)
    d_arr = np.zeros(bsz, dtype=np.int64)
    mo_arr = np.zeros(bsz, dtype=np.int64)
    st_arr = np.full((bsz, max_s), -1, dtype=np.int64)
    for i, (feat, d_id, mo_id, s_ids) in enumerate(items):
        t = int(feat.shape[0])
        x_arr[i, :t, :] = feat
        m_arr[i, :t] = True
        d_arr[i] = d_id
        mo_arr[i] = mo_id
        st_arr[i, : len(s_ids)] = s_ids
    return (
        torch.from_numpy(x_arr),
        torch.from_numpy(m_arr),
        torch.from_numpy(d_arr),
        torch.from_numpy(mo_arr),
        torch.from_numpy(st_arr),
    )


def _collate_critic_batch(
    items: Sequence[tuple[np.ndarray, int, int, list[int]]],
    device: torch.device,
    *,
    pad_tiers: Sequence[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    x_c, m_c, d_c, mo_c, st_c = _collate_critic_batch_cpu(items, pad_tiers=pad_tiers)
    return (
        x_c.to(device=device, non_blocking=True),
        m_c.to(device=device, non_blocking=True),
        d_c.to(device=device, non_blocking=True),
        mo_c.to(device=device, non_blocking=True),
        st_c.to(device=device, non_blocking=True),
    )


def fit_temperature_nll(pos_logits: np.ndarray, neg_logits: np.ndarray) -> float:
    """Fit scalar temperature T_cal > 0 minimizing binary cross-entropy NLL on critic_dev."""
    z = np.concatenate([pos_logits.astype(np.float64), neg_logits.astype(np.float64)])
    y = np.concatenate([np.ones(pos_logits.size, dtype=np.float64), np.zeros(neg_logits.size, dtype=np.float64)])
    if z.size == 0:
        return 1.0

    def _nll(log_t: float) -> float:
        t_val = math.exp(log_t)
        s = np.clip(z / t_val, -40.0, 40.0)
        # Numerically stable softplus BCE: log(1 + exp(s)) - y * s
        loss = np.logaddexp(0.0, s) - y * s
        return float(np.mean(loss))

    res = minimize_scalar(_nll, bounds=(-2.5, 2.5), method="bounded")
    t_opt = math.exp(float(res.x)) if res.success and math.isfinite(float(res.x)) else 1.0
    return float(np.clip(t_opt, 0.08, 12.0))


@dataclass
class _LoadedEntry:
    meta: CorpusChartMetaRow
    chart: EvalChart
    salience: AudioSalience
    audio_ssm: AudioSSMResult
    n_frames: int
    structure: StructureFeatures | None = None
    raw_mma: Mapping[str, Any] | None = None


def _prebuild_critic_dev_pairs(
    dev_entries: Sequence[_LoadedEntry],
    *,
    tag_frequencies: Mapping[str, float],
    eval_seed: int,
    families: Sequence[str] = CORRUPTION_FAMILIES,
    style_vocab_version: str = "v4.2",
) -> list[tuple[int, int, str, EvalChart, AudioSalience, AudioSSMResult, BeatGrid, float, StructureFeatures | None]]:
    """Pre-generate the deterministic fixed-seed critic_dev positive & corrupted suite once."""
    wrong_pool = [
        {
            "cluster_id": e.meta.cluster_id,
            "salience": e.salience,
            "audio_ssm": e.audio_ssm,
            "beat_grid": e.chart.beat_grid,
            "structure": e.structure,
        }
        for e in dev_entries
    ]
    items: list[tuple[int, int, str, EvalChart, AudioSalience, AudioSSMResult, BeatGrid, float, StructureFeatures | None]] = []
    for idx_e, entry in enumerate(dev_entries):
        items.append((idx_e, -1, "pos", entry.chart, entry.salience, entry.audio_ssm, entry.chart.beat_grid, 0.0, entry.structure))
        for idx_f, fam in enumerate(families):
            rng = np.random.default_rng(eval_seed * 100_003 + idx_e * 31 + idx_f)
            cor = corrupt_chart(
                fam,
                entry.chart,
                entry.salience,
                entry.audio_ssm,
                rng=rng,
                cluster_id=entry.meta.cluster_id,
                is_pitch_relevant=entry.meta.is_pitch_relevant,
                pr_corr=entry.meta.pr_corr,
                source_tier=entry.meta.source_tier,
                raw_mma=entry.raw_mma,
                tag_frequencies=tag_frequencies,
                wrong_song_pool=wrong_pool,
                structure=entry.structure,
                style_vocab_version=style_vocab_version,
            )
            neg_sf = cor.structure if fam == "wrong_song" else entry.structure
            items.append(
                (idx_e, idx_f, fam, cor.chart, cor.salience, cor.audio_ssm, cor.ssm_beat_grid, cor.ssm_crop_offset_ms, neg_sf)
            )
    return items


def _ensure_v44_salience_and_ssm(
    sal: AudioSalience,
    ssm: AudioSSMResult,
    *,
    audio_sha256: str,
    beat_grid: BeatGrid,
    loader: AudioLoader | None,
    cache_dir: Path | None,
    structure: StructureFeatures | None = None,
    need_stems: bool = True,
    sample_rate: int = 48000,
) -> tuple[AudioSalience, AudioSSMResult]:
    """Attach v4.4 3-band drum curves & beat-level matched_prior_beat_sim with optional disk cache."""
    sha = str(audio_sha256).lower()
    grid_hash = beat_grid.base_beat_grid_hash()
    ssm_key = f"{grid_hash}_sf" if structure is not None else grid_hash
    wav5: np.ndarray | None = None
    wav_mono: np.ndarray | None = None
    has_demucs = loader is not None and getattr(loader, "demucs_dir", None) is not None

    # 1) 3-band 100 Hz drum curves [kick, snare, hat]
    if sal.drums_3band_100hz is None and need_stems and has_demucs:
        d3_arr: np.ndarray | None = None
        d3_path = (Path(cache_dir) / "drums_3band_v44" / f"{sha}.npz") if cache_dir is not None else None
        if d3_path is not None and d3_path.is_file():
            try:
                with np.load(d3_path, allow_pickle=False) as data:
                    if "drums_3band_100hz" in data:
                        d3_arr = np.asarray(data["drums_3band_100hz"], dtype=np.float32)
            except Exception:
                d3_arr = None
        if d3_arr is None and loader is not None:
            try:
                wav5 = loader.load_5ch_48k(sha)
                d3_arr = compute_drums_3band_100hz(
                    wav5[1], sample_rate=sample_rate, n_frames=int(sal.times_ms.size)
                )
                if d3_path is not None:
                    _atomic_savez_compressed(
                        d3_path,
                        drums_3band_100hz=np.asarray(d3_arr, dtype=np.float16),
                    )
            except Exception:
                d3_arr = None
        if d3_arr is not None:
            sal = attach_drums_3band_to_salience(sal, d3_arr)

    # 2) Beat-level matched_prior_beat_sim (stem-aware when stems available; consistent across cold/warm cache!)
    want_stem_ssm = bool(need_stems and has_demucs)
    ssm_has_beat_field = hasattr(ssm, "matched_prior_beat_sim")
    if ssm_has_beat_field:
        ssm_tag = f"{ssm_key}_stems" if want_stem_ssm else ssm_key
        ssm_path = (Path(cache_dir) / "ssm_v44" / f"{sha}_{ssm_tag}.npz") if cache_dir is not None else None
        need_v44_ssm = (getattr(ssm, "matched_prior_beat_sim", None) is None) or want_stem_ssm
        if need_v44_ssm:
            ssm_v44: AudioSSMResult | None = None
            if ssm_path is not None and ssm_path.is_file():
                try:
                    with np.load(ssm_path, allow_pickle=False) as data:
                        if "matched_prior_beat_sim" in data:
                            ssm_v44 = AudioSSMResult(
                                matched_prior_bar=np.asarray(data["matched_prior_bar"], dtype=np.int32),
                                matched_prior_sim=np.asarray(data["matched_prior_sim"], dtype=np.float32),
                                adjacent_bar_sim=np.asarray(data["adjacent_bar_sim"], dtype=np.float32),
                                novelty=np.asarray(data["novelty"], dtype=np.float32),
                                matched_prior_beat_sim=np.asarray(data["matched_prior_beat_sim"], dtype=np.float32),
                            )
                except Exception:
                    ssm_v44 = None
            if ssm_v44 is None and loader is not None:
                try:
                    drums_w: np.ndarray | None = None
                    if wav5 is None and want_stem_ssm:
                        try:
                            wav5 = loader.load_5ch_48k(sha)
                        except Exception:
                            wav5 = None
                    if wav5 is not None:
                        wav_mono = wav5[0]
                        drums_w = wav5[1]
                    else:
                        wav_mono = loader.load_mono_48k(sha)
                    ssm_cand = _call_compute_audio_ssm(
                        wav_mono,
                        beat_grid,
                        sample_rate=sample_rate,
                        structure=structure,
                        drums_waveform=drums_w,
                    )
                    bs = getattr(ssm_cand, "matched_prior_beat_sim", None)
                    if bs is not None:
                        ssm_v44 = ssm_cand
                        if ssm_path is not None:
                            _atomic_savez_compressed(
                                ssm_path,
                                matched_prior_bar=np.asarray(ssm_cand.matched_prior_bar, dtype=np.int32),
                                matched_prior_sim=np.asarray(ssm_cand.matched_prior_sim, dtype=np.float32),
                                adjacent_bar_sim=np.asarray(ssm_cand.adjacent_bar_sim, dtype=np.float32),
                                novelty=np.asarray(ssm_cand.novelty, dtype=np.float32),
                                matched_prior_beat_sim=np.asarray(bs, dtype=np.float32),
                            )
                except Exception:
                    ssm_v44 = None
            if ssm_v44 is not None:
                ssm = ssm_v44
        elif ssm_path is not None and not ssm_path.is_file():
            bs_cur = getattr(ssm, "matched_prior_beat_sim", None)
            if bs_cur is not None:
                try:
                    _atomic_savez_compressed(
                        ssm_path,
                        matched_prior_bar=np.asarray(ssm.matched_prior_bar, dtype=np.int32),
                        matched_prior_sim=np.asarray(ssm.matched_prior_sim, dtype=np.float32),
                        adjacent_bar_sim=np.asarray(ssm.adjacent_bar_sim, dtype=np.float32),
                        novelty=np.asarray(ssm.novelty, dtype=np.float32),
                        matched_prior_beat_sim=np.asarray(bs_cur, dtype=np.float32),
                    )
                except Exception:
                    pass

    return sal, ssm


def _evaluate_critic_dev(
    model: CraftCriticV4,
    dev_entries: Sequence[_LoadedEntry],
    *,
    tag_frequencies: Mapping[str, float],
    eval_seed: int,
    device: torch.device,
    prebuilt_items: Sequence[tuple[int, int, str, EvalChart, AudioSalience, AudioSSMResult, BeatGrid, float, StructureFeatures | None]] | None = None,
    batch_size: int = 16,
    amp_dtype: torch.dtype = torch.float32,
    use_amp: bool = False,
    families: Sequence[str] = CORRUPTION_FAMILIES,
) -> tuple[float, float, dict[str, float], np.ndarray, np.ndarray]:
    """Evaluate CraftCriticV4 on cluster-disjoint critic_dev via batched GPU/CPU inference (jitter/dropout OFF)."""
    model.eval()
    items = (
        prebuilt_items
        if prebuilt_items is not None
        else _prebuild_critic_dev_pairs(
            dev_entries,
            tag_frequencies=tag_frequencies,
            eval_seed=eval_seed,
            families=families,
            style_vocab_version=model.style_vocab_version,
        )
    )
    # Sort by frame length for minimal batch padding overhead during eval
    order = sorted(range(len(items)), key=lambda i: int(items[i][4].times_ms.size))
    scores_by_idx = np.zeros(len(items), dtype=np.float64)

    with torch.no_grad():
        need_g44 = int(model.global_align_dim) >= _GLOBAL_ALIGN_DIM_V44
        for b0 in range(0, len(order), max(1, int(batch_size))):
            chunk_idx = order[b0 : b0 + max(1, int(batch_size))]
            batch_feats: list[tuple[np.ndarray, int, int, list[int]]] = []
            g44_rows: list[tuple[float, float]] = []
            for gi in chunk_idx:
                _, _, _, ch, sal, ssm, ssm_g, crop_off, sf_e = items[gi]
                feat = build_critic_frame_features(
                    ch,
                    sal,
                    ssm,
                    ssm_beat_grid=ssm_g,
                    ssm_crop_offset_ms=crop_off,
                    structure=sf_e,
                    in_channels=model.in_channels,
                )
                s_toks = ch.effective_style_tokens if model.style_vocab_version in ("v4.3", "v4.4") else ch.style_tags
                batch_feats.append(
                    (
                        feat,
                        encode_sunny_diff_token(ch.target_sunny_sr),
                        encode_mode_token(ch.rc_ln_mode),
                        encode_style_tokens(s_toks, style_vocab_version=model.style_vocab_version),
                    )
                )
                if need_g44:
                    g44_rows.append(
                        (
                            compute_subbeat_accent_fidelity(ch, sal),
                            compute_beat_gated_motif_consistency(
                                ch, ssm, ssm_beat_grid=ssm_g, ssm_crop_offset_ms=crop_off
                            ),
                        )
                    )
            x_b, m_b, d_b, mo_b, st_b = _collate_critic_batch(batch_feats, device)
            g44_b = (
                torch.tensor(g44_rows, dtype=torch.float32, device=device)
                if need_g44
                else None
            )
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model(x_b, m_b, d_b, mo_b, st_b, extra_global_v44=g44_b).float().cpu().numpy()
            for gi, z_val in zip(chunk_idx, logits):
                scores_by_idx[gi] = float(z_val)

    pos_by_e: dict[int, float] = {}
    pos_logits: list[float] = []
    neg_logits: list[float] = []
    fam_wins: dict[str, list[int]] = {f: [] for f in families}

    for gi, (idx_e, idx_f, fam, *_rest) in enumerate(items):
        if idx_f < 0:
            pos_by_e[idx_e] = float(scores_by_idx[gi])
            pos_logits.append(float(scores_by_idx[gi]))
    for gi, (idx_e, idx_f, fam, *_rest) in enumerate(items):
        if idx_f >= 0:
            z_neg = float(scores_by_idx[gi])
            neg_logits.append(z_neg)
            fam_wins[fam].append(1 if pos_by_e[idx_e] > z_neg else 0)

    win_rates = {f: (float(np.mean(v)) if v else 0.0) for f, v in fam_wins.items()}
    min_wr = min(win_rates.values()) if win_rates else 0.0
    p_arr = np.array(pos_logits, dtype=np.float64)
    n_arr = np.array(neg_logits, dtype=np.float64)
    y_true = np.concatenate([np.ones(p_arr.size, dtype=np.int64), np.zeros(n_arr.size, dtype=np.int64)])
    y_score = np.concatenate([p_arr, n_arr])
    auc = compute_roc_auc(y_true, y_score)
    return min_wr, auc, win_rates, p_arr, n_arr


def train_craft_critic(
    *,
    config_path: Path,
    canonical_dir: Path,
    out_ckpt: Path,
    audio_mode: Literal["local_ref", "webdataset"] = "local_ref",
    lazer_dir: Path | None = None,
    webdataset_dir: Path | None = None,
    demucs_dir: Path | None = None,
    salience_cache_dir: Path | None = None,
    structure_dir: Path | None = None,
    sidecar_filename: str | None = None,
    init_ckpt: Path | None = None,
    device_str: str = "auto",
    max_steps_override: int | None = None,
) -> Path:
    """Train CraftCriticV4 strictly on split=='train' with cluster-disjoint internal critic_dev."""
    cdir = Path(canonical_dir)
    configure_off_c_temp(cdir)

    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    critic_version = str(cfg.get("critic_version", "v4.0"))
    is_v44 = critic_version == "v4.4"
    is_v43 = critic_version in ("v4.3", "v4.4")
    is_v42 = critic_version in ("v4.2", "v4.3", "v4.4")
    active_families: tuple[str, ...] = (
        CORRUPTION_FAMILIES_V44
        if is_v44
        else (CORRUPTION_FAMILIES_V43 if is_v43 else (CORRUPTION_FAMILIES_V42 if is_v42 else CORRUPTION_FAMILIES))
    )
    target_in_channels = int(
        cfg.get(
            "in_channels",
            CRITIC_IN_CHANNELS_V44
            if is_v44
            else (CRITIC_IN_CHANNELS_V43 if is_v43 else (CRITIC_IN_CHANNELS_V42 if is_v42 else CRITIC_IN_CHANNELS)),
        )
    )
    target_global_dim = int(
        cfg.get(
            "global_align_dim",
            _GLOBAL_ALIGN_DIM_V44
            if is_v44
            else (_GLOBAL_ALIGN_DIM_V43 if is_v43 else (_GLOBAL_ALIGN_DIM_V42 if is_v42 else _GLOBAL_ALIGN_DIM)),
        )
    )
    style_vocab_ver = "v4.4" if is_v44 else ("v4.3" if is_v43 else "v4.2")
    target_num_styles = NUM_STYLE_TOKENS_V43 if is_v43 else NUM_STYLE_TOKENS

    seed = int(cfg.get("seed", 42))
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    eff_sidecar = sidecar_filename or cfg.get("sidecar_name")
    if eff_sidecar is None:
        if is_v44 and (cdir / "sidecar_v4_4.parquet").is_file():
            eff_sidecar = "sidecar_v4_4.parquet"
        elif is_v43 and (cdir / "sidecar_v4_3.parquet").is_file():
            eff_sidecar = "sidecar_v4_3.parquet"

    # Strict: fail fast if audio_sidecar_v4.parquet is missing; read ONLY split=="train"!
    train_meta = load_corpus_metadata(
        cdir, splits=("train",), require_audio_sidecar=True, rc_only=True, sidecar_filename=eff_sidecar
    )
    if len(train_meta) < 4:
        raise RuntimeError(f"Insufficient eligible train RC charts ({len(train_meta)}) in {cdir}")

    cache_root = salience_cache_dir if salience_cache_dir is not None else (
        Path(cfg["salience_cache_dir"]) if cfg.get("salience_cache_dir") else None
    )
    eff_demucs_dir = demucs_dir
    if eff_demucs_dir is None and cfg.get("demucs_dir"):
        cand_demucs = Path(cfg["demucs_dir"])
        if cand_demucs.is_dir():
            eff_demucs_dir = cand_demucs
    eff_structure_dir = structure_dir
    if eff_structure_dir is None and cfg.get("structure_dir"):
        cand_struct = Path(cfg["structure_dir"])
        if cand_struct.is_dir():
            eff_structure_dir = cand_struct
    cache = FeatureCache(cache_root)
    loader = AudioLoader(
        mode=audio_mode,
        canonical_dir=cdir if audio_mode == "local_ref" else None,
        lazer_dir=lazer_dir,
        webdataset_dir=webdataset_dir,
        demucs_dir=eff_demucs_dir,
    )

    grids = load_beat_grids_for_charts(cdir, {r.chart_id for r in train_meta})
    charts_map = load_eval_charts(cdir, train_meta, grids=grids)
    raw_mma_map = load_raw_mma_map(cdir, chart_ids={r.chart_id for r in train_meta}) if is_v43 else {}

    # Preload (salience, ssm, optional structure) per unique song/grid from cache
    need_stems = is_v42 and eff_demucs_dir is not None
    sal_mem: dict[str, AudioSalience] = {}
    ssm_mem: dict[tuple[str, str], AudioSSMResult] = {}
    sf_mem: dict[str, StructureFeatures | None] = {}
    entries: list[_LoadedEntry] = []
    for meta in sorted(train_meta, key=lambda r: r.chart_id):
        chart = charts_map.get(meta.chart_id)
        if chart is None or chart.start_ms.size == 0:
            continue
        sha = meta.audio_sha256
        gh = chart.beat_grid.base_beat_grid_hash()
        if sha not in sf_mem:
            sf_mem[sha] = load_structure_for_audio(eff_structure_dir, sha) if is_v43 else None
        sf_e = sf_mem[sha]
        sal = sal_mem.get(sha)
        ssm = ssm_mem.get((sha, gh))
        if sal is None or ssm is None:
            sal, ssm = cache.get_or_compute(
                sha, chart.beat_grid, loader, need_stems=need_stems, structure=sf_e
            )
            if is_v44:
                sal, ssm = _ensure_v44_salience_and_ssm(
                    sal,
                    ssm,
                    audio_sha256=sha,
                    beat_grid=chart.beat_grid,
                    loader=loader,
                    cache_dir=cache_root,
                    structure=sf_e,
                    need_stems=need_stems,
                )
            sal_mem[sha] = sal
            ssm_mem[(sha, gh)] = ssm
        t_len = int(sal.times_ms.size)
        if 1 <= t_len <= MAX_CRITIC_FRAMES:
            entries.append(
                _LoadedEntry(
                    meta=meta,
                    chart=chart,
                    salience=sal,
                    audio_ssm=ssm,
                    n_frames=t_len,
                    structure=sf_e,
                    raw_mma=raw_mma_map.get(meta.chart_id),
                )
            )

    # Objective audio-sync & beatmap completeness hygiene (computed strictly on train; skipped on tiny synthetic fixtures!)
    if len(entries) >= 20:
        struct_ok: list[tuple[_LoadedEntry, float | None]] = []
        lags_t: list[float] = []
        for e in entries:
            ok_s, lag_e = is_chart_sync_healthy(e.chart, e.salience, ref_lag_ms=None)
            if ok_s:
                struct_ok.append((e, lag_e))
                if lag_e is not None:
                    lags_t.append(lag_e)
        ref_lag_train = float(np.median(lags_t)) if lags_t else None
        healthy_entries = [
            e
            for e, lag_e in struct_ok
            if ref_lag_train is None or lag_e is None or abs(lag_e - ref_lag_train) <= 20.0
        ]
        if len(healthy_entries) >= 20:
            print(
                f"[critic] sync hygiene: kept {len(healthy_entries)}/{len(entries)} train charts "
                f"(train_ref_lag_ms={ref_lag_train:.2f})" if ref_lag_train is not None
                else f"[critic] sync hygiene: kept {len(healthy_entries)}/{len(entries)} train charts"
            )
            entries = healthy_entries

    # Deterministic cluster-disjoint internal critic_dev split (val remains 100% untouched!)
    all_clusters = sorted({e.meta.cluster_id for e in entries})
    rng_split = np.random.default_rng(seed)
    perm_cl = list(all_clusters)
    rng_split.shuffle(perm_cl)
    min_dev = 2 if len(perm_cl) >= 3 else 1
    n_dev_cl = max(min_dev, int(round(float(cfg.get("internal_val_frac", 0.05)) * len(perm_cl))))
    dev_clusters = set(perm_cl[:n_dev_cl])

    dev_pool = [e for e in entries if e.meta.cluster_id in dev_clusters]
    dev_pool.sort(key=lambda e: e.meta.chart_id)
    val_max_charts = int(cfg.get("val_max_charts", 200))
    dev_entries = dev_pool[:val_max_charts]
    fit_entries = [e for e in entries if e.meta.cluster_id not in dev_clusters]
    if not fit_entries:
        fit_entries = entries
        dev_entries = entries[: min(len(entries), 4)]

    # Train tag frequencies for #7 condition_mismatch weighted sampling (0.0 excludes zero-support tags!)
    tag_counts: Counter[str] = Counter()
    for e in fit_entries:
        for t in e.meta.merged_style_tags:
            tag_counts[t] += 1
        if e.meta.style_major is not None:
            tag_counts[f"major:{e.meta.style_major}"] += 1
    tag_frequencies = {t: float(tag_counts.get(t, 0)) for t in STYLE_TAGS}
    for maj in STYLE_MAJORS:
        tag_frequencies[f"major:{maj}"] = float(tag_counts.get(f"major:{maj}", 0))

    # Fine length bucketing (up to 16 quantiles) + exact inverted-U (3*..Theta-) x Core 2.0x weighting
    use_buckets = bool(cfg.get("length_bucket", True))
    fit_sorted = sorted(fit_entries, key=lambda e: e.n_frames)
    if use_buckets and len(fit_sorted) >= 128:
        n_buckets = 16
    elif use_buckets and len(fit_sorted) >= 32:
        n_buckets = 4
    else:
        n_buckets = 1
    fit_weights = compute_rc_inverted_u_weights(
        [e.meta for e in fit_sorted], core_multiplier=2.0, max_oversample_cap=3.5
    )
    bucket_indices: list[np.ndarray] = [
        idx for idx in np.array_split(np.arange(len(fit_sorted)), n_buckets) if idx.size > 0
    ]
    buckets: list[list[_LoadedEntry]] = [[fit_sorted[int(i)] for i in idxs] for idxs in bucket_indices]
    bucket_item_probs: list[np.ndarray] = []
    bucket_w_sums: list[float] = []
    for idxs in bucket_indices:
        bw = fit_weights[idxs]
        s_bw = float(np.sum(bw))
        bucket_w_sums.append(s_bw)
        bucket_item_probs.append(
            (bw / s_bw) if s_bw > 0.0 else np.full(idxs.size, 1.0 / float(idxs.size), dtype=np.float64)
        )
    bucket_probs = np.array(bucket_w_sums, dtype=np.float64)
    bucket_probs /= float(np.sum(bucket_probs))

    fit_wrong_pool = [
        {
            "cluster_id": e.meta.cluster_id,
            "salience": e.salience,
            "audio_ssm": e.audio_ssm,
            "beat_grid": e.chart.beat_grid,
            "structure": e.structure,
        }
        for e in fit_entries
    ]

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    # AMP dtype: bf16 on Ampere+, fp16 fallback on older CUDA, fp32 on CPU
    use_amp = device.type == "cuda"
    amp_dtype = torch.float32
    use_scaler = False
    if use_amp:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        req_amp = str(cfg.get("amp_dtype", "bf16")).lower()
        if req_amp == "bf16" and torch.cuda.is_bf16_supported():
            amp_dtype = torch.bfloat16
        else:
            amp_dtype = torch.float16
            use_scaler = True

    base_grad_ckpt = bool(cfg.get("grad_checkpoint", True))
    model = CraftCriticV4(
        in_channels=target_in_channels,
        global_align_dim=target_global_dim,
        num_style_tokens=target_num_styles,
        style_vocab_version=style_vocab_ver,
        d_model=int(cfg.get("d_model", 256)),
        d_ff=int(cfg.get("d_ff", 768)),
        cond_dim=int(cfg.get("cond_dim", 128)),
        dilations=tuple(int(d) for d in cfg.get("dilations", [1, 2, 4, 8, 16, 32])),
        dropout=float(cfg.get("dropout", 0.05)),
        grad_checkpoint=base_grad_ckpt,
        temperature=1.0,
    ).to(device)
    if init_ckpt is not None:
        raw_init = torch.load(Path(init_ckpt), map_location="cpu", weights_only=True)
        init_weights = raw_init["weights"] if isinstance(raw_init, dict) and "weights" in raw_init else raw_init
        if is_v44:
            init_weights = expand_critic_to_v44(init_weights, num_style_tokens=target_num_styles)
        elif is_v43:
            init_weights = expand_critic_to_v43(init_weights, num_style_tokens=target_num_styles)
        elif is_v42:
            init_weights = expand_critic_v40_to_v42(init_weights)
        model.load_state_dict(init_weights, strict=True)
        print(f"[critic] Warm-started from {Path(init_ckpt).name} -> in_channels={target_in_channels}, global_align_dim={target_global_dim}")

    total_steps = int(max_steps_override) if max_steps_override is not None else int(cfg.get("total_steps", 15000))
    warmup_steps = min(int(cfg.get("warmup_steps", 500)), max(1, total_steps // 10))
    val_every = int(cfg.get("val_every", 1000))
    eval_seed = int(cfg.get("eval_seed", 42))
    batch_size = int(cfg.get("batch_size", 16))
    n_pairs = max(1, batch_size // 2)
    lr = float(cfg.get("lr", 3e-4))
    min_lr = float(cfg.get("min_lr", 1e-5))
    weight_decay = float(cfg.get("weight_decay", 0.01))
    grad_clip = float(cfg.get("grad_clip", 1.0))
    eps_ls = float(cfg.get("label_smoothing", 0.05))
    bce_w = float(cfg.get("bce_weight", 0.7))
    margin_w = float(cfg.get("margin_weight", 0.3))
    prob_margin = float(cfg.get("prob_margin", 0.35))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    rng = np.random.default_rng(seed + 1337)
    best_metric: tuple[int, float, float] = (-1, -1.0, -1.0)
    best_state: dict[str, torch.Tensor] | None = None
    top_states: list[tuple[tuple[int, float, float], dict[str, torch.Tensor]]] = []
    q_pos_buf: deque[torch.Tensor] = deque(maxlen=8)
    q_neg_buf: deque[torch.Tensor] = deque(maxlen=8)
    dev_suite = _prebuild_critic_dev_pairs(
        dev_entries,
        tag_frequencies=tag_frequencies,
        eval_seed=eval_seed,
        families=active_families,
        style_vocab_version=style_vocab_ver,
    )
    t_start = time.perf_counter()

    pad_tiers_used = _CUDA_PAD_TIERS if device.type == "cuda" else None

    need_g44 = int(target_global_dim) >= _GLOBAL_ALIGN_DIM_V44

    def _build_step_batch_cpu() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        b_idx = int(rng.choice(len(buckets), p=bucket_probs))
        bucket = buckets[b_idx]
        b_probs = bucket_item_probs[b_idx]
        # Balanced family assignment across active families, with hard-craft focus on saturated slots
        fam_order = list(active_families)
        if n_pairs >= len(fam_order):
            slot_roll = float(rng.random())
            if slot_roll < 0.65:
                sat_fams = (
                    (
                        "wrong_song",
                        "air_stuffing",
                        "chorus_hole",
                        "single_lane_vibro",
                        "drumless_interlude_4k",
                        "climax_light_stream_collapse",
                        "style_minijack_collapse",
                    )
                    if is_v43
                    else (
                        ("wrong_song", "air_stuffing", "chorus_hole", "single_lane_vibro", "drumless_interlude_4k")
                        if is_v42
                        else ("wrong_song", "air_stuffing", "chorus_hole")
                    )
                )
                drop_fam = sat_fams[int(rng.integers(0, len(sat_fams)))]
                if slot_roll < 0.25:
                    fam_order[fam_order.index(drop_fam)] = "broken_flow"
                elif slot_roll < 0.45:
                    fam_order[fam_order.index(drop_fam)] = "layer_flip"
                else:
                    fam_order[fam_order.index(drop_fam)] = "time_shift"
                if is_v42 and float(rng.random()) < 0.50:
                    rem_sat = [f for f in sat_fams if f != drop_fam]
                    drop2 = rem_sat[int(rng.integers(0, len(rem_sat)))]
                    r2 = float(rng.random())
                    if is_v44 and r2 < 0.35:
                        fam_order[fam_order.index(drop2)] = (
                            "fill_accent_inversion" if float(rng.random()) < 0.50 else "inconsistent_repeat_motif"
                        )
                    else:
                        fam_order[fam_order.index(drop2)] = (
                            "broken_flow" if r2 < 0.55 else ("layer_flip" if r2 < 0.80 else "time_shift")
                        )
        rng.shuffle(fam_order)

        batch_items: list[tuple[np.ndarray, int, int, list[int]]] = []
        g44_items: list[tuple[float, float]] = []
        for p_i in range(n_pairs):
            entry = bucket[int(rng.choice(len(bucket), p=b_probs))]
            fam = fam_order[p_i % len(fam_order)]

            pos_c = entry.chart
            base_grid = pos_c.beat_grid
            # 4K horizontal lane-mirror augmentation (exact symmetry on non-pitch-relevant charts!)
            do_mirror = (not entry.meta.is_pitch_relevant) and (float(rng.random()) < 0.5)
            # For #1 time_shift, apply symmetric jitter BEFORE note-only shift; for others AFTER grid-snapped corruption.
            # Always evaluate bar_broadcast_ssm on base_grid with negative shift offset to prevent BeatGrid t_bar0 +/-1 wrap!
            if fam == "time_shift":
                pos_j, _, jitter_d = apply_symmetric_beatgrid_jitter(pos_c, pos_c, rng=rng, p=0.5, max_jitter_ms=5.0)
                cor = corrupt_chart(
                    fam,
                    pos_j,
                    entry.salience,
                    entry.audio_ssm,
                    rng=rng,
                    cluster_id=entry.meta.cluster_id,
                    is_pitch_relevant=entry.meta.is_pitch_relevant,
                    pr_corr=entry.meta.pr_corr,
                    source_tier=entry.meta.source_tier,
                    raw_mma=entry.raw_mma,
                    tag_frequencies=tag_frequencies,
                    wrong_song_pool=fit_wrong_pool,
                    structure=entry.structure,
                    style_vocab_version=style_vocab_ver,
                )
                pos_used = pos_j
                neg_used = cor.chart
                pos_ssm_offset = -jitter_d
                neg_ssm_grid = base_grid
                neg_ssm_offset = -(jitter_d + float(cor.meta.get("delta_ms", 0.0))) if cor.meta.get("joint_shift") else -jitter_d
            else:
                cor = corrupt_chart(
                    fam,
                    pos_c,
                    entry.salience,
                    entry.audio_ssm,
                    rng=rng,
                    cluster_id=entry.meta.cluster_id,
                    is_pitch_relevant=entry.meta.is_pitch_relevant,
                    pr_corr=entry.meta.pr_corr,
                    source_tier=entry.meta.source_tier,
                    raw_mma=entry.raw_mma,
                    tag_frequencies=tag_frequencies,
                    wrong_song_pool=fit_wrong_pool,
                    structure=entry.structure,
                    style_vocab_version=style_vocab_ver,
                )
                pos_used, neg_used, jitter_d = apply_symmetric_beatgrid_jitter(
                    pos_c, cor.chart, rng=rng, p=0.5, max_jitter_ms=5.0
                )
                pos_ssm_offset = -jitter_d
                neg_ssm_grid = base_grid
                neg_ssm_offset = float(cor.ssm_crop_offset_ms) - jitter_d

            if do_mirror:
                pos_used = replace(pos_used, lane=(3 - pos_used.lane).astype(np.uint8))
                neg_used = replace(neg_used, lane=(3 - neg_used.lane).astype(np.uint8))

            # Symmetric structure dropout (p=0.15; disabled on boundary_lag_smear so Critic sees true boundary!)
            drop_struct = is_v43 and (fam != "boundary_lag_smear") and (float(rng.random()) < 0.15)
            sf_pos_use = None if drop_struct else entry.structure
            sf_neg_raw = cor.structure if fam == "wrong_song" else entry.structure
            sf_neg_use = None if drop_struct else sf_neg_raw
            f_pos = build_critic_frame_features(
                pos_used,
                entry.salience,
                entry.audio_ssm,
                ssm_beat_grid=base_grid,
                ssm_crop_offset_ms=pos_ssm_offset,
                structure=sf_pos_use,
                in_channels=target_in_channels,
            )
            f_neg = build_critic_frame_features(
                neg_used,
                cor.salience,
                cor.audio_ssm,
                ssm_beat_grid=neg_ssm_grid,
                ssm_crop_offset_ms=neg_ssm_offset,
                structure=sf_neg_use,
                in_channels=target_in_channels,
            )

            # Symmetric condition dropout (share random draw on uncorrupted slots; disabled on corrupted slot!)
            drop_diff = cor.disable_dropout_slot != "diff" and float(rng.random()) < 0.15
            drop_all_style = cor.disable_dropout_slot != "style" and float(rng.random()) < 0.25
            d_pos = 0 if drop_diff else encode_sunny_diff_token(pos_used.target_sunny_sr)
            d_neg = 0 if drop_diff else encode_sunny_diff_token(neg_used.target_sunny_sr)
            # Symmetric +/-0.25* (+/-1 bin) SR smoothing strictly on non-condition_mismatch pairs (smooths rare SR bins!)
            if fam != "condition_mismatch" and d_pos > 0 and d_pos == d_neg and float(rng.random()) < 0.40:
                d_shift = -1 if float(rng.random()) < 0.50 else 1
                d_smooth = max(1, min(_NUM_DIFF_BINS, d_pos + d_shift))
                d_pos = d_smooth
                d_neg = d_smooth
            pos_st_toks = pos_used.effective_style_tokens if is_v43 else pos_used.style_tags
            neg_st_toks = neg_used.effective_style_tokens if is_v43 else neg_used.style_tags
            if drop_all_style:
                s_pos = [0]
                s_neg = [0]
            elif cor.disable_dropout_slot == "style":
                s_pos = encode_style_tokens(pos_st_toks, style_vocab_version=style_vocab_ver)
                s_neg = encode_style_tokens(neg_st_toks, style_vocab_version=style_vocab_ver)
            else:
                # Per-tag dropout shared across identical tag sets (strictly hierarchical for v4.3!)
                raw_s_pos = encode_style_tokens(pos_st_toks, style_vocab_version=style_vocab_ver)
                raw_s_neg = encode_style_tokens(neg_st_toks, style_vocab_version=style_vocab_ver)
                if is_v43:
                    if raw_s_pos == raw_s_neg and raw_s_pos != [0]:
                        s_pos = _apply_hierarchical_style_dropout_v43(raw_s_pos, rng)
                        s_neg = list(s_pos)
                    else:
                        s_pos = _apply_hierarchical_style_dropout_v43(raw_s_pos, rng)
                        s_neg = _apply_hierarchical_style_dropout_v43(raw_s_neg, rng)
                elif raw_s_pos == raw_s_neg and raw_s_pos != [0]:
                    kept = [t for t in raw_s_pos if float(rng.random()) >= 0.35]
                    s_pos = kept if kept else [0]
                    s_neg = list(s_pos)
                else:
                    _, s_pos = _apply_condition_dropout(d_pos, raw_s_pos, rng, disable_slot="diff")
                    _, s_neg = _apply_condition_dropout(d_neg, raw_s_neg, rng, disable_slot="diff")
            m_pos = encode_mode_token(pos_used.rc_ln_mode)
            m_neg = encode_mode_token(neg_used.rc_ln_mode)
            batch_items.append((f_pos, d_pos, m_pos, s_pos))
            batch_items.append((f_neg, d_neg, m_neg, s_neg))
            if need_g44:
                g44_items.append(
                    (
                        compute_subbeat_accent_fidelity(pos_used, entry.salience),
                        compute_beat_gated_motif_consistency(
                            pos_used,
                            entry.audio_ssm,
                            ssm_beat_grid=base_grid,
                            ssm_crop_offset_ms=pos_ssm_offset,
                        ),
                    )
                )
                g44_items.append(
                    (
                        compute_subbeat_accent_fidelity(neg_used, cor.salience),
                        compute_beat_gated_motif_consistency(
                            neg_used,
                            cor.audio_ssm,
                            ssm_beat_grid=neg_ssm_grid,
                            ssm_crop_offset_ms=neg_ssm_offset,
                        ),
                    )
                )
        x_cc, m_cc, d_cc, mo_cc, st_cc = _collate_critic_batch_cpu(batch_items, pad_tiers=pad_tiers_used)
        g44_cc = torch.tensor(g44_items, dtype=torch.float32) if need_g44 else None
        return x_cc, m_cc, d_cc, mo_cc, st_cc, g44_cc

    print(
        f"[critic] start training: device={device}, amp={amp_dtype}, fit={len(fit_entries)}, "
        f"critic_dev={len(dev_entries)}, buckets={len(buckets)}, steps={total_steps}, pairs/step={n_pairs}"
    )

    total_vram = (
        int(torch.cuda.get_device_properties(device).total_memory)
        if device.type == "cuda"
        else 0
    )
    is_datacenter_gpu = device.type == "cuda" and total_vram >= 24_000_000_000
    eval_bsz = batch_size if is_datacenter_gpu else (min(batch_size, 8) if device.type == "cuda" else batch_size)
    vram_cap_bytes = int(total_vram * 0.80) if is_datacenter_gpu else 4_500_000_000

    with ThreadPoolExecutor(max_workers=1) as prefetch_pool:
        next_fut = prefetch_pool.submit(_build_step_batch_cpu) if total_steps > 0 else None
        for step in range(1, total_steps + 1):
            x_c, m_c, d_c, mo_c, st_c, g44_c = next_fut.result()  # type: ignore[union-attr]
            if step < total_steps:
                next_fut = prefetch_pool.submit(_build_step_batch_cpu)

            model.train()
            model.grad_checkpoint = base_grad_ckpt

            # LR schedule: linear warmup + cosine decay to min_lr
            if step <= warmup_steps:
                cur_lr = lr * float(step) / float(max(1, warmup_steps))
            else:
                prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
                cur_lr = min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * min(1.0, prog)))
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            optimizer.zero_grad(set_to_none=True)

            # Exact-gradient microbatching on long sequences (T > 20480) on <=16GB GPUs locks peak VRAM <= 3.0 GB
            t_cur = int(x_c.shape[1])
            if device.type == "cuda" and not is_datacenter_gpu and t_cur > 20_480 and n_pairs >= 2:
                mid_p = n_pairs // 2
                pair_slices = ((0, mid_p), (mid_p, n_pairs))
            else:
                pair_slices = ((0, n_pairs),)

            loss_val = 0.0
            bce_val = 0.0
            margin_val = 0.0
            step_z_pos: list[torch.Tensor] = []
            step_z_neg: list[torch.Tensor] = []
            for p0, p1 in pair_slices:
                i0, i1 = 2 * p0, 2 * p1
                weight = float(p1 - p0) / float(n_pairs)
                x_b = x_c[i0:i1].to(device=device, non_blocking=True)
                m_b = m_c[i0:i1].to(device=device, non_blocking=True)
                d_b = d_c[i0:i1].to(device=device, non_blocking=True)
                mo_b = mo_c[i0:i1].to(device=device, non_blocking=True)
                st_b = st_c[i0:i1].to(device=device, non_blocking=True)
                g44_b = g44_c[i0:i1].to(device=device, non_blocking=True) if g44_c is not None else None

                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    logits = model(x_b, m_b, d_b, mo_b, st_b, extra_global_v44=g44_b)
                    z_pos = logits[0::2].float()
                    z_neg = logits[1::2].float()
                    t_pos = torch.full_like(z_pos, 1.0 - eps_ls)
                    t_neg = torch.full_like(z_neg, eps_ls)
                    mb_bce = 0.5 * (
                        F.binary_cross_entropy_with_logits(z_pos, t_pos)
                        + F.binary_cross_entropy_with_logits(z_neg, t_neg)
                    )
                    p_pos = torch.sigmoid(z_pos)
                    p_neg = torch.sigmoid(z_neg)
                    # Matched pairwise margin + LIVE in-batch 8x8 AUC (sharp hard-pair gradients for broken_flow/v3)
                    # + detached cross-bucket/cross-length 64-slot queue AUC (global cross-length calibration, zero dilution!)
                    auc_mat = z_pos.unsqueeze(1) - z_neg.unsqueeze(0)
                    inbatch_auc = F.softplus(1.5 - auc_mat).mean()
                    if q_neg_buf and q_pos_buf:
                        q_neg = torch.cat(list(q_neg_buf), dim=0)
                        q_pos = torch.cat(list(q_pos_buf), dim=0)
                        queue_auc = 0.5 * (
                            F.softplus(1.5 - (z_pos.unsqueeze(1) - q_neg.unsqueeze(0))).mean()
                            + F.softplus(1.5 - (q_pos.unsqueeze(1) - z_neg.unsqueeze(0))).mean()
                        )
                    else:
                        queue_auc = inbatch_auc
                    mb_margin = (
                        F.relu(prob_margin - (p_pos - p_neg)).mean()
                        + 0.25 * inbatch_auc
                        + 0.25 * queue_auc
                    )
                    mb_loss = (bce_w * mb_bce + margin_w * mb_margin) * weight

                if use_scaler:
                    scaler.scale(mb_loss).backward()
                else:
                    mb_loss.backward()

                step_z_pos.append(z_pos.detach())
                step_z_neg.append(z_neg.detach())
                loss_val += float(mb_loss.item())
                bce_val += float(mb_bce.item()) * weight
                margin_val += float(mb_margin.item()) * weight

            if step_z_pos:
                q_pos_buf.append(torch.cat(step_z_pos, dim=0))
                q_neg_buf.append(torch.cat(step_z_neg, dim=0))

            if use_scaler:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            if device.type == "cuda" and torch.cuda.memory_reserved() > vram_cap_bytes:
                torch.cuda.empty_cache()

            if step % 250 == 0 or step == 1:
                elapsed = time.perf_counter() - t_start
                vram_gb = (torch.cuda.memory_reserved() / 1e9) if device.type == "cuda" else 0.0
                peak_gb = (torch.cuda.max_memory_reserved() / 1e9) if device.type == "cuda" else 0.0
                print(
                    f"[critic] step={step:5d}/{total_steps} lr={cur_lr:.2e} loss={loss_val:.4f} "
                    f"bce={bce_val:.4f} margin={margin_val:.4f} "
                    f"vram_cur={vram_gb:.2f}GB vram_peak={peak_gb:.2f}GB elapsed={elapsed:.1f}s"
                )

            if step % val_every == 0 or step == total_steps:
                min_wr, auc, fam_wr, p_arr, n_arr = _evaluate_critic_dev(
                    model,
                    dev_entries,
                    tag_frequencies=tag_frequencies,
                    eval_seed=eval_seed,
                    device=device,
                    prebuilt_items=dev_suite,
                    batch_size=eval_bsz,
                    amp_dtype=amp_dtype,
                    use_amp=use_amp,
                    families=active_families,
                )
                # Once all 8 families clear >= 0.96 on critic_dev, prioritize pooled ROC-AUC over 1-chart min_wr noise!
                metric = (1, auc, min_wr) if min_wr >= 0.96 else (0, min_wr, auc)
                print(
                    f"[critic_dev] step={step:5d} min_fam_wr={min_wr:.4f} roc_auc={auc:.4f} "
                    f"per_fam={ {k: round(v, 3) for k, v in fam_wr.items()} }"
                )
                cpu_state: dict[str, torch.Tensor] | None = None
                if metric > best_metric:
                    best_metric = metric
                    cpu_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    best_state = cpu_state
                    model.grad_checkpoint = base_grad_ckpt
                    model.save_checkpoint(out_ckpt)
                if min_wr >= 0.96:
                    if cpu_state is None:
                        cpu_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    top_states.append((metric, cpu_state))
                    top_states.sort(key=lambda item: item[0], reverse=True)
                    if len(top_states) > 3:
                        del top_states[3:]
                if device.type == "cuda" and torch.cuda.memory_reserved() > vram_cap_bytes:
                    torch.cuda.empty_cache()

    model.grad_checkpoint = base_grad_ckpt
    # Optional Top-3 Model Soup evaluated strictly on critic_dev (zero val leakage, zero inference cost!)
    if len(top_states) >= 2:
        soup_state: dict[str, torch.Tensor] = {}
        k_soup = float(len(top_states))
        for k_w, ref_v in top_states[0][1].items():
            if ref_v.is_floating_point():
                acc = torch.zeros_like(ref_v, dtype=torch.float32)
                for _, st_i in top_states:
                    acc.add_(st_i[k_w].float())
                soup_state[k_w] = (acc / k_soup).to(dtype=ref_v.dtype)
            else:
                soup_state[k_w] = ref_v.clone()
        model.load_state_dict(soup_state, strict=True)
        s_min_wr, s_auc, s_fam_wr, _, _ = _evaluate_critic_dev(
            model,
            dev_entries,
            tag_frequencies=tag_frequencies,
            eval_seed=eval_seed,
            device=device,
            prebuilt_items=dev_suite,
            batch_size=eval_bsz,
            amp_dtype=amp_dtype,
            use_amp=use_amp,
            families=active_families,
        )
        soup_metric = (1, s_auc, s_min_wr) if s_min_wr >= 0.96 else (0, s_min_wr, s_auc)
        print(
            f"[critic_dev:soup] k={len(top_states)} min_fam_wr={s_min_wr:.4f} roc_auc={s_auc:.4f} "
            f"per_fam={ {k: round(v, 3) for k, v in s_fam_wr.items()} }"
        )
        if soup_metric >= best_metric or (
            s_min_wr >= 0.96
            and best_metric[0] == 1
            and s_min_wr >= best_metric[2]
            and s_auc >= best_metric[1] - 0.0015
        ):
            best_metric = soup_metric
            best_state = soup_state
            print("[critic_dev:soup] ADOPTED Top-k Model Soup checkpoint!")
    if best_state is not None:
        model.load_state_dict(best_state, strict=True)

    # Post-training scalar temperature calibration on critic_dev logits (fp32 for exact score_logit parity)
    _, _, _, p_arr_final, n_arr_final = _evaluate_critic_dev(
        model,
        dev_entries,
        tag_frequencies=tag_frequencies,
        eval_seed=eval_seed,
        device=device,
        prebuilt_items=dev_suite,
        batch_size=eval_bsz,
        amp_dtype=torch.float32,
        use_amp=False,
        families=active_families,
    )
    model.temperature = fit_temperature_nll(p_arr_final, n_arr_final)
    print(f"[critic] best critic_dev={best_metric}, fitted T_cal={model.temperature:.4f}")
    return model.save_checkpoint(out_ckpt)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train self-contained Wave-2 CraftCriticV4 strictly on train split.")
    parser.add_argument("--config", type=Path, default=Path("configs/v4/critic_v4.yaml"))
    parser.add_argument("--canonical-dir", type=Path, required=True)
    parser.add_argument("--audio-mode", choices=("local_ref", "webdataset"), default="local_ref")
    parser.add_argument("--lazer-dir", type=Path, default=None)
    parser.add_argument("--webdataset-dir", type=Path, default=None)
    parser.add_argument("--demucs-dir", type=Path, default=None)
    parser.add_argument("--salience-cache-dir", type=Path, default=None)
    parser.add_argument("--structure-dir", type=Path, default=None)
    parser.add_argument("--sidecar-name", type=str, default=None)
    parser.add_argument("--init-ckpt", type=Path, default=None)
    parser.add_argument("--out-ckpt", type=Path, required=True)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--max-steps", type=int, default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)

    out = train_craft_critic(
        config_path=args.config,
        canonical_dir=args.canonical_dir,
        out_ckpt=args.out_ckpt,
        audio_mode=args.audio_mode,
        lazer_dir=args.lazer_dir,
        webdataset_dir=args.webdataset_dir,
        demucs_dir=args.demucs_dir,
        salience_cache_dir=args.salience_cache_dir,
        structure_dir=args.structure_dir,
        sidecar_filename=args.sidecar_name,
        init_ckpt=args.init_ckpt,
        device_str=args.device,
        max_steps_override=args.max_steps,
    )
    print(f"[critic] saved checkpoint -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
