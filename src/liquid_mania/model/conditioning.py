"""Conditioning encoder and zero-delta FiLM modulation layers (2D global & 3D time-varying)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConditionEncoder(nn.Module):
    """Encode continuous 57-dim (v1/v2) or 74-dim (v3) chart controls + discrete keycount.

    Supports both global 2D `(B, cond_dim) -> (B, d_cond)` and time-varying 3D
    `(B, L, cond_dim) -> (B, L, d_cond)` controls seamlessly.
    """

    def __init__(self, cond_dim: int = 57, max_keycount: int = 10, d_cond: int = 128) -> None:
        super().__init__()
        self.cond_dim = int(cond_dim)
        self.max_keycount = max_keycount
        self.keycount_emb = nn.Embedding(max_keycount + 1, d_cond // 2)
        self.cont_mlp = nn.Sequential(
            nn.Linear(cond_dim, d_cond),
            nn.SiLU(),
            nn.Linear(d_cond, d_cond),
        )
        self.out_proj = nn.Sequential(
            nn.Linear(d_cond + d_cond // 2, d_cond),
            nn.SiLU(),
            nn.Linear(d_cond, d_cond),
        )

    def forward(self, cond_vec: torch.Tensor, keycount: torch.Tensor) -> torch.Tensor:
        k_clamped = keycount.clamp(min=1, max=self.max_keycount).long()
        k_emb = self.keycount_emb(k_clamped)
        c_emb = self.cont_mlp(cond_vec)
        if cond_vec.ndim == 3:
            k_emb = k_emb.unsqueeze(1).expand(-1, cond_vec.shape[1], -1)
        return self.out_proj(torch.cat([c_emb, k_emb], dim=-1))


class FiLM(nn.Module):
    """Feature-wise Linear Modulation initialized to identity: x * (1 + scale) + shift.

    Supports both global `(B, d_cond)` and time-varying `(B, L, d_cond)` conditioning;
    if `L != x.shape[1]`, linearly interpolates `cond_emb` along the time dimension.
    """

    def __init__(self, d_cond: int, d_hidden: int) -> None:
        super().__init__()
        self.proj = nn.Linear(d_cond, d_hidden * 2)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(
        self,
        x: torch.Tensor,
        cond_emb: torch.Tensor,
        window_frames: int = 200,
    ) -> torch.Tensor:
        c = cond_emb
        if c.ndim == 3 and x.ndim == 3 and c.shape[1] != x.shape[1]:
            t_len = int(x.shape[1])
            l_cond = int(c.shape[1])
            if l_cond <= 1:
                c = c[:, :1].expand(-1, t_len, -1).to(x.dtype)
            else:
                wf = int(window_frames)
                # Anchor 2.0s window grids (`l_cond == ceil(t_len / wf)`) to exact fixed stride `wf`
                # so padded training batches and solo unpadded inference align frame-for-frame.
                is_grid = (wf > 0) and (l_cond == max(1, (t_len + wf - 1) // wf)) and (t_len > l_cond)
                interp_size = (l_cond * wf) if is_grid else t_len
                c_up = F.interpolate(
                    c.transpose(1, 2).float(),
                    size=interp_size,
                    mode="linear",
                    align_corners=False,
                )
                if is_grid and interp_size != t_len:
                    c_up = c_up[:, :, :t_len]
                c = c_up.transpose(1, 2).to(x.dtype)
        scale, shift = self.proj(c).chunk(2, dim=-1)
        while scale.ndim < x.ndim:
            scale = scale.unsqueeze(1)
            shift = shift.unsqueeze(1)
        return x * (1.0 + scale) + shift
