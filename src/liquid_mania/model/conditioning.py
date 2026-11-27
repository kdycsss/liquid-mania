"""Conditioning encoder and zero-delta FiLM modulation layers."""

from __future__ import annotations

import torch
import torch.nn as nn


class ConditionEncoder(nn.Module):
    """Encode continuous 57-dim chart controls + discrete keycount into cond_emb."""

    def __init__(self, cond_dim: int = 57, max_keycount: int = 10, d_cond: int = 128) -> None:
        super().__init__()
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
        return self.out_proj(torch.cat([c_emb, k_emb], dim=-1))


class FiLM(nn.Module):
    """Feature-wise Linear Modulation initialized to identity: x * (1 + scale) + shift."""

    def __init__(self, d_cond: int, d_hidden: int) -> None:
        super().__init__()
        self.proj = nn.Linear(d_cond, d_hidden * 2)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, cond_emb: torch.Tensor) -> torch.Tensor:
        scale, shift = self.proj(cond_emb).chunk(2, dim=-1)
        while scale.ndim < x.ndim:
            scale = scale.unsqueeze(1)
            shift = shift.unsqueeze(1)
        return x * (1.0 + scale) + shift
