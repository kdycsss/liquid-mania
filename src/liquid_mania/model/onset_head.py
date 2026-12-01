"""Stage A dense prediction head (onset, density, continuous SV) and peak extraction."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..protocol.schema import TimingPoint
from .conditioning import FiLM
from .encoder import RMSNorm


class OnsetSVHead(nn.Module):
    """Predict 100Hz onset/beat/downbeat logits, density, log-SV, local diff, section & Sunny 5-axis heads."""

    def __init__(
        self,
        d_model: int,
        d_cond: int,
        dropout: float = 0.1,
        use_section_heads: bool = False,
        use_sunny_heads: bool = False,
    ) -> None:
        super().__init__()
        self.use_section_heads = bool(use_section_heads)
        self.use_sunny_heads = bool(use_sunny_heads)
        self.norm = RMSNorm(d_model)
        self.film = FiLM(d_cond, d_model)
        self.hidden = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.onset_proj = nn.Linear(d_model // 2, 1)
        self.density_proj = nn.Linear(d_model // 2, 1)
        self.sv_proj = nn.Linear(d_model // 2, 1)
        self.beat_proj = nn.Linear(d_model // 2, 1)
        self.downbeat_proj = nn.Linear(d_model // 2, 1)
        self.local_diff_proj = nn.Linear(d_model // 2, 1)
        if self.use_section_heads:
            self.section_energy_proj = nn.Linear(d_model // 2, 1)
            self.section_boundary_proj = nn.Linear(d_model // 2, 1)
        if self.use_sunny_heads:
            # 6 channels: [log1p(J), log1p(X), log1p(P), A, log1p(R), D/10]
            self.sunny_phys_proj = nn.Linear(d_model // 2, 6)

    def forward(self, enc_out: torch.Tensor, cond_emb: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.film(self.norm(enc_out), cond_emb)
        h = self.hidden(h)
        out = {
            "onset_logits": self.onset_proj(h).squeeze(-1),
            "density_pred": torch.sigmoid(self.density_proj(h).squeeze(-1)),
            "sv_pred": self.sv_proj(h).squeeze(-1),
            "beat_logits": self.beat_proj(h).squeeze(-1),
            "downbeat_logits": self.downbeat_proj(h).squeeze(-1),
            "local_diff_pred": F.softplus(self.local_diff_proj(h).squeeze(-1)),
        }
        if self.use_section_heads:
            out["section_energy_pred"] = torch.sigmoid(self.section_energy_proj(h).squeeze(-1))
            out["section_boundary_logits"] = self.section_boundary_proj(h).squeeze(-1)
        if self.use_sunny_heads:
            raw_s = self.sunny_phys_proj(h)
            # Channels 0,1,2,4,5 are non-negative (softplus); channel 3 (A_bar) in (0, 2)
            sp = F.softplus(raw_s)
            a_ch = 2.0 * torch.sigmoid(raw_s[..., 3:4])
            out["sunny_phys_pred"] = torch.cat([sp[..., :3], a_ch, sp[..., 4:]], dim=-1)
        return out


def extract_onset_peaks(
    onset_probs: torch.Tensor | np.ndarray,
    threshold: float = 0.35,
    min_gap_frames: int = 3,
    fps: float = 100.0,
    bpm: float | None = None,
    offset_ms: float = 0.0,
    snap_divisor: int = 4,
    fallback_top_k: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract sorted unique event timestamps (ms) and frame indices from 100Hz onset probabilities."""
    probs = onset_probs.detach().cpu().numpy() if isinstance(onset_probs, torch.Tensor) else np.asarray(onset_probs)
    t_len = len(probs)
    if t_len == 0:
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32)

    # Local maxima above threshold
    candidates: list[tuple[float, int]] = []
    for f in range(t_len):
        p = float(probs[f])
        if p < threshold:
            continue
        left = float(probs[f - 1]) if f > 0 else -1.0
        right = float(probs[f + 1]) if f + 1 < t_len else -1.0
        if p >= left and p >= right:
            candidates.append((p, f))

    if not candidates:
        top_idx = np.argsort(probs)[::-1][: min(fallback_top_k, t_len)]
        candidates = [(float(probs[int(f)]), int(f)) for f in top_idx]

    # Greedy NMS by highest confidence
    candidates.sort(key=lambda x: x[0], reverse=True)
    selected_frames: list[int] = []
    for _, f in candidates:
        if all(abs(f - prev) >= min_gap_frames for prev in selected_frames):
            selected_frames.append(f)
    selected_frames.sort()

    ms_per_frame = 1000.0 / fps
    timestamps = [int(round(f * ms_per_frame)) for f in selected_frames]

    if bpm is not None and bpm > 0 and snap_divisor > 0:
        grid_ms = 60000.0 / (bpm * snap_divisor)
        snapped: list[int] = []
        for t_ms in timestamps:
            n_grid = round((t_ms - offset_ms) / grid_ms)
            t_snap = max(0, int(round(offset_ms + n_grid * grid_ms)))
            if not snapped or t_snap > snapped[-1]:
                snapped.append(t_snap)
        timestamps = snapped

    ts_arr = np.unique(np.array(timestamps, dtype=np.int32))
    frame_arr = np.clip(np.round(ts_arr.astype(np.float32) * fps / 1000.0).astype(np.int32), 0, t_len - 1)
    return ts_arr, frame_arr


def _smooth_and_baseline(
    probs: np.ndarray,
    smooth_kernel: tuple[float, ...],
    baseline_half_window: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Smooth 100Hz onset curve and compute local moving-average baseline."""
    k = np.asarray(smooth_kernel, dtype=np.float32)
    k_sum = float(k.sum())
    if k_sum > 0:
        k = k / k_sum
    pad = len(k) // 2
    if pad > 0 and len(probs) > 0:
        padded = np.pad(probs, (pad, pad), mode="edge")
        smooth = np.convolve(padded, k, mode="valid")[: len(probs)].astype(np.float32)
    else:
        smooth = probs.astype(np.float32, copy=True)

    win = max(1, 2 * int(baseline_half_window) + 1)
    b_pad = win // 2
    if b_pad > 0 and len(smooth) > 0:
        b_padded = np.pad(smooth, (b_pad, b_pad), mode="edge")
        baseline = np.convolve(b_padded, np.full(win, 1.0 / float(win), dtype=np.float32), mode="valid")[: len(smooth)]
    else:
        baseline = smooth.copy()
    return smooth, (smooth - baseline).astype(np.float32)


def extract_grid_aware_onsets(
    onset_probs: torch.Tensor | np.ndarray,
    timing_points: Sequence[TimingPoint],
    threshold: float = 0.50,
    snap_divisor: int = 24,
    min_gap_frames: int = 3,
    fps: float = 100.0,
    adaptive_delta: float = 0.02,
    smooth_kernel: tuple[float, ...] = (0.15, 0.70, 0.15),
    baseline_half_window: int = 25,
    fallback_top_k: int = 8,
    primary_tolerance: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract rhythmically aligned event timestamps preserving full song phrasing via tolerance-based hierarchical resnap."""
    _ = (adaptive_delta, baseline_half_window)
    probs = (
        onset_probs.detach().float().cpu().numpy()
        if isinstance(onset_probs, torch.Tensor)
        else np.asarray(onset_probs, dtype=np.float32)
    ).reshape(-1)
    t_len = len(probs)
    if t_len == 0:
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32)

    smooth, _ = _smooth_and_baseline(probs, smooth_kernel, baseline_half_window=1)
    ts_raw, _ = extract_onset_peaks(
        smooth,
        threshold=threshold,
        min_gap_frames=min_gap_frames,
        fps=fps,
        bpm=None,
        snap_divisor=0,
        fallback_top_k=fallback_top_k,
    )

    redlines = sorted(
        (tp for tp in timing_points if tp.uninherited and tp.beat_length > 0),
        key=lambda tp: tp.time_ms,
    )
    if not redlines or snap_divisor <= 0 or len(ts_raw) == 0:
        frame_arr = np.clip(np.round(ts_raw.astype(np.float32) * float(fps) / 1000.0).astype(np.int32), 0, t_len - 1)
        return ts_raw, frame_arr

    red_times = np.array([tp.time_ms for tp in redlines], dtype=np.float64)
    div = int(snap_divisor)
    max_ms = int(round(float(max(0, t_len - 1)) * 1000.0 / float(fps)))

    def _snap_sub(t_f: float, tp_start: float, beat_len: float, sub: int) -> tuple[float, float]:
        step = beat_len / float(sub)
        n_tick = round((t_f - tp_start) / step)
        cand = tp_start + n_tick * step
        return abs(t_f - cand), cand

    snapped: list[int] = []
    for t_val in ts_raw:
        t_f = float(t_val)
        idx = max(0, int(np.searchsorted(red_times, t_f, side="right")) - 1)
        tp = redlines[idx]
        beat_len = max(10.0, float(tp.beat_length))
        step4 = beat_len / 4.0
        step3 = beat_len / 3.0

        if div in (1, 2, 3, 4):
            _, t_best = _snap_sub(t_f, tp.time_ms, beat_len, div)
        elif div == 6:
            d2, c2 = _snap_sub(t_f, tp.time_ms, beat_len, 2)
            _, c6 = _snap_sub(t_f, tp.time_ms, beat_len, 6)
            t_best = c2 if d2 <= 0.30 * (beat_len / 2.0) else c6
        elif div == 8:
            d4, c4 = _snap_sub(t_f, tp.time_ms, beat_len, 4)
            _, c8 = _snap_sub(t_f, tp.time_ms, beat_len, 8)
            t_best = c4 if d4 <= primary_tolerance * step4 else c8
        elif div == 12:
            d4, c4 = _snap_sub(t_f, tp.time_ms, beat_len, 4)
            d3, c3 = _snap_sub(t_f, tp.time_ms, beat_len, 3)
            if d4 <= primary_tolerance * step4:
                t_best = c4
            elif d3 < d4 and d3 <= 0.25 * step3:
                t_best = c3
            else:
                t_best = c4
        else:
            d4, c4 = _snap_sub(t_f, tp.time_ms, beat_len, 4)
            d3, c3 = _snap_sub(t_f, tp.time_ms, beat_len, 3)
            d8, c8 = _snap_sub(t_f, tp.time_ms, beat_len, 8)
            if d4 <= primary_tolerance * step4:
                t_best = c4
            elif d3 <= d8 and d3 <= 0.20 * step3:
                t_best = c3
            elif d8 <= 0.22 * step4:
                t_best = c8
            else:
                t_best = c4

        if idx + 1 < len(redlines) and t_best >= redlines[idx + 1].time_ms:
            next_tp = redlines[idx + 1]
            next_sub = min(4, div) if div != 3 else 3
            _, t_best = _snap_sub(t_f, next_tp.time_ms, max(10.0, float(next_tp.beat_length)), next_sub)

        t_int = max(0, min(max_ms, int(round(t_best))))
        snapped.append(t_int)

    ts_arr = np.unique(np.array(snapped, dtype=np.int32))
    frame_arr = np.clip(np.round(ts_arr.astype(np.float32) * float(fps) / 1000.0).astype(np.int32), 0, t_len - 1)
    return ts_arr, frame_arr
