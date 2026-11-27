"""Stage A dense prediction head (onset, density, continuous SV) and peak extraction."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .conditioning import FiLM
from .encoder import RMSNorm


class OnsetSVHead(nn.Module):
    """Predict 100Hz onset/beat/downbeat logits, note density, continuous log-SV, and local difficulty."""

    def __init__(self, d_model: int, d_cond: int, dropout: float = 0.1) -> None:
        super().__init__()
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

    def forward(self, enc_out: torch.Tensor, cond_emb: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.film(self.norm(enc_out), cond_emb)
        h = self.hidden(h)
        return {
            "onset_logits": self.onset_proj(h).squeeze(-1),
            "density_pred": torch.sigmoid(self.density_proj(h).squeeze(-1)),
            "sv_pred": self.sv_proj(h).squeeze(-1),
            "beat_logits": self.beat_proj(h).squeeze(-1),
            "downbeat_logits": self.downbeat_proj(h).squeeze(-1),
            "local_diff_pred": F.softplus(self.local_diff_proj(h).squeeze(-1)),
        }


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
