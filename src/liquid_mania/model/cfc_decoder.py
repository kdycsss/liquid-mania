"""Stage B Event-Driven CfC Decoder, Causal Motif Retrieval, and Column-AR Head."""

from __future__ import annotations

import math
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from ncps.torch import CfC
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from ..protocol.events import PhysiologicalStateTracker, quantize_dt_beats_to_metrical_slot
from ..protocol.schema import (
    METRICAL_BREAK_CLASS,
    METRICAL_EOS_CLASS,
    METRICAL_NUM_CLASSES,
    METRICAL_SLOT_TICKS,
    METRICAL_TICKS_PER_BEAT,
    NUM_STATES,
    STATE_EMPTY,
    STATE_LN_HEAD,
    STATE_LN_TAIL,
    STATE_TAP,
    physiological_feat_dim,
)
from ..protocol.state_machine import apply_legality_mask, step_ln_state
from .conditioning import FiLM
from .encoder import RMSNorm, SwiGLU, _apply_rope
from .fast_cfc import can_use_fast_cfc, fast_cfc_forward


def gather_continuous(seq: torch.Tensor, frame_pos: torch.Tensor) -> torch.Tensor:
    """Linearly interpolate a (B, T, D) sequence at continuous fractional frame positions (B, ...)."""
    bsz, t_len, dim = seq.shape
    orig_tail = frame_pos.shape[1:]
    if t_len == 0:
        return torch.zeros(bsz, *orig_tail, dim, device=seq.device, dtype=seq.dtype)
    pos_dtype = torch.float64 if (seq.dtype == torch.float64 or frame_pos.dtype == torch.float64) else torch.float32
    pos_flat = frame_pos.reshape(bsz, -1).to(pos_dtype).clamp(0.0, float(max(0, t_len - 1)))
    f0 = pos_flat.floor().long()
    f1 = (f0 + 1).clamp(max=max(0, t_len - 1))
    alpha = (pos_flat - f0.to(pos_dtype)).unsqueeze(-1).to(seq.dtype)
    v0 = torch.gather(seq, 1, f0.unsqueeze(-1).expand(-1, -1, dim))
    v1 = torch.gather(seq, 1, f1.unsqueeze(-1).expand(-1, -1, dim))
    out = v0 + alpha * (v1 - v0)
    return out.view(bsz, *orig_tail, dim)


class CausalEventGQABlock(nn.Module):
    """Causal RoPE Grouped-Query Attention + SwiGLU over sparse event sequence with KV-Cache."""

    def __init__(
        self,
        d_model: int,
        d_cond: int,
        n_heads: int = 8,
        n_kv_heads: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        if n_heads % n_kv_heads != 0:
            raise ValueError(f"n_heads ({n_heads}) must be divisible by n_kv_heads ({n_kv_heads})")

        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.n_rep = n_heads // n_kv_heads

        self.norm1 = RMSNorm(d_model)
        self.film = FiLM(d_cond, d_model)
        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        cond_emb: torch.Tensor,
        event_mask: torch.Tensor | None = None,
        right_padded: bool = True,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        if seq_len == 0:
            return x
        h = self.film(self.norm1(x), cond_emb)
        q = self.q_proj(h).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q, k = _apply_rope(q, k, pos_offset=0)
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        drop_p = self.drop.p if self.training else 0.0
        if event_mask is None or right_padded:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=drop_p, is_causal=True)
        else:
            tril = torch.tril(torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool))
            eye = torch.eye(seq_len, device=x.device, dtype=torch.bool)
            allowed = (tril[None, None, :, :] & event_mask[:, None, None, :]) | eye[None, None, :, :]
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed, dropout_p=drop_p, is_causal=False)

        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        x = x + self.drop(self.o_proj(out))
        x = x + self.drop(self.mlp(self.norm2(x)))
        if event_mask is not None:
            x = x * event_mask.unsqueeze(-1).to(x.dtype)
        return x

    def step(
        self,
        x_i: torch.Tensor,
        cond_emb: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None,
        pos_offset: int,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Incremental single-step causal attention with KV-Cache for x_i (B, 1, D)."""
        bsz = x_i.shape[0]
        h = self.film(self.norm1(x_i), cond_emb)
        q_i = self.q_proj(h).view(bsz, 1, self.n_heads, self.head_dim).transpose(1, 2)
        k_i = self.k_proj(h).view(bsz, 1, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v_i = self.v_proj(h).view(bsz, 1, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q_i, k_i = _apply_rope(q_i, k_i, pos_offset=pos_offset)
        if kv_cache is None:
            k_all, v_all = k_i, v_i
        else:
            k_all = torch.cat([kv_cache[0], k_i], dim=2)
            v_all = torch.cat([kv_cache[1], v_i], dim=2)

        k_att = k_all.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else k_all
        v_att = v_all.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else v_all
        out = F.scaled_dot_product_attention(q_i, k_att, v_att, attn_mask=None, dropout_p=0.0, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(bsz, 1, -1)

        x_out = x_i + self.drop(self.o_proj(out))
        x_out = x_out + self.drop(self.mlp(self.norm2(x_out)))
        return x_out, (k_all, v_all)


class CausalMotifAttention(nn.Module):
    """Multi-head causal retrieval of Top-k acoustically similar past events (step & optional time gated).

    When `use_action_aware=True`, retrieved values combine past decoder hidden state with
    the past event's actually placed lane actions (strictly causal: j <= i - min_gap and
    t_i - t_j >= min_gap_sec) so repeating musical motifs recall consistent lane geometry.
    """

    def __init__(
        self,
        d_model: int,
        top_k: int = 8,
        min_gap: int = 16,
        n_heads: int = 4,
        dropout: float = 0.1,
        q_chunk_size: int = 128,
        use_action_aware: bool = False,
        max_keycount: int = 10,
        min_gap_sec: float = 0.0,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.top_k = top_k
        self.min_gap = min_gap
        self.min_gap_sec = float(min_gap_sec)
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_chunk_size = max(1, int(q_chunk_size))
        self.use_action_aware = bool(use_action_aware)
        self.max_keycount = int(max_keycount)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        if self.use_action_aware:
            self.action_emb = nn.Embedding(NUM_STATES, 12)
            self.action_v_proj = nn.Linear(self.max_keycount * 12, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm = RMSNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def _encode_past_actions(self, actions: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        cur_k = actions.shape[-1]
        if cur_k < self.max_keycount:
            pad = torch.zeros(
                *actions.shape[:-1],
                self.max_keycount - cur_k,
                device=actions.device,
                dtype=actions.dtype,
            )
            act_pad = torch.cat([actions, pad], dim=-1)
        else:
            act_pad = actions[..., : self.max_keycount]
        emb = self.action_emb(act_pad.long().clamp(0, NUM_STATES - 1))
        flat = emb.reshape(*actions.shape[:-1], self.max_keycount * 12).to(dtype)
        return self.action_v_proj(flat)

    def forward(
        self,
        audio_ctx: torch.Tensor,
        hidden: torch.Tensor,
        event_mask: torch.Tensor | None = None,
        past_actions: torch.Tensor | None = None,
        event_time_sec: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, n_len, dim = hidden.shape
        if n_len <= self.min_gap:
            return self.norm(hidden)

        q = F.normalize(
            self.q_proj(audio_ctx).view(bsz, n_len, self.n_heads, self.head_dim).transpose(1, 2),
            dim=-1,
            eps=1e-5,
        )  # (B, H, N, Dh)
        k = F.normalize(
            self.k_proj(audio_ctx).view(bsz, n_len, self.n_heads, self.head_dim).transpose(1, 2),
            dim=-1,
            eps=1e-5,
        )  # (B, H, N, Dh)
        v_src = hidden
        if self.use_action_aware and past_actions is not None:
            v_src = hidden + self._encode_past_actions(past_actions, hidden.dtype)
        v = self.v_proj(v_src).view(bsz, n_len, self.n_heads, self.head_dim).transpose(1, 2)  # (B, H, N, Dh)

        scale = math.sqrt(self.head_dim) * 0.25
        mask_val = -1e4 if q.dtype == torch.float16 else -1e9
        ret_chunks: list[torch.Tensor] = [
            torch.zeros(bsz, self.min_gap, dim, device=hidden.device, dtype=v.dtype)
        ]

        for start in range(self.min_gap, n_len, self.q_chunk_size):
            end = min(n_len, start + self.q_chunk_size)
            c_len = end - start
            max_k = end - self.min_gap

            q_c = q[:, :, start:end, :]  # (B, H, c_len, Dh)
            k_c = k[:, :, :max_k, :]  # (B, H, max_k, Dh)
            v_c = v[:, :, :max_k, :]  # (B, H, max_k, Dh)

            scores_c = torch.matmul(q_c, k_c.transpose(-2, -1)) * scale  # (B, H, c_len, max_k)
            q_idx = torch.arange(start, end, device=hidden.device)
            k_idx = torch.arange(max_k, device=hidden.device)
            causal_c = k_idx[None, :] <= q_idx[:, None] - self.min_gap  # (c_len, max_k)
            valid_c = causal_c.unsqueeze(0).expand(bsz, -1, -1)
            if self.min_gap_sec > 0.0 and event_time_sec is not None:
                t_q = event_time_sec[:, start:end].unsqueeze(-1)     # (B, c_len, 1)
                t_k = event_time_sec[:, :max_k].unsqueeze(1)         # (B, 1, max_k)
                valid_c = valid_c & ((t_q - t_k) >= self.min_gap_sec)
            if event_mask is not None:
                valid_c = valid_c & event_mask[:, :max_k].unsqueeze(1)

            scores_c = scores_c.masked_fill(~valid_c.unsqueeze(1), mask_val)
            k_sel = min(self.top_k, max_k)
            top_vals, top_idx = scores_c.topk(k_sel, dim=-1)  # (B, H, c_len, k_sel)
            attn = F.softmax(top_vals, dim=-1)  # (B, H, c_len, k_sel)

            v_bh = v_c.reshape(bsz * self.n_heads, max_k, self.head_dim)
            flat_idx = top_idx.reshape(bsz * self.n_heads, c_len * k_sel).unsqueeze(-1).expand(-1, -1, self.head_dim)
            gathered_v = torch.gather(v_bh, dim=1, index=flat_idx).view(bsz, self.n_heads, c_len, k_sel, self.head_dim)
            ret_c = (attn.unsqueeze(-1) * gathered_v).sum(dim=3).transpose(1, 2).contiguous().view(bsz, c_len, dim)

            has_past_c = valid_c.any(dim=-1, keepdim=True).to(ret_c.dtype)
            ret_chunks.append(ret_c * has_past_c)

        retrieved = torch.cat(ret_chunks, dim=1)
        return self.norm(hidden + self.drop(self.out_proj(retrieved)))

    def step(
        self,
        audio_ctx_i: torch.Tensor,
        hidden_i: torch.Tensor,
        past_audio_ctx: torch.Tensor,
        past_hidden: torch.Tensor,
        past_actions: torch.Tensor | None = None,
        cur_time_sec: float | None = None,
        past_times_sec: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Single-step multi-head causal motif retrieval during autoregressive decoding."""
        bsz, m_len, _ = past_audio_ctx.shape
        if m_len < self.min_gap:
            return self.norm(hidden_i)

        usable = m_len - self.min_gap + 1
        q = F.normalize(
            self.q_proj(audio_ctx_i).view(bsz, self.n_heads, 1, self.head_dim),
            dim=-1,
            eps=1e-5,
        )  # (B, H, 1, Dh)
        k_past = F.normalize(
            self.k_proj(past_audio_ctx[:, :usable]).view(bsz, usable, self.n_heads, self.head_dim).transpose(1, 2),
            dim=-1,
            eps=1e-5,
        )  # (B, H, U, Dh)
        v_src = past_hidden[:, :usable]
        if self.use_action_aware and past_actions is not None:
            v_src = v_src + self._encode_past_actions(past_actions[:, :usable], v_src.dtype)
        v_past = self.v_proj(v_src).view(bsz, usable, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k_past.transpose(-2, -1)).squeeze(2) * math.sqrt(self.head_dim) * 0.25  # (B, H, U)
        if self.min_gap_sec > 0.0 and cur_time_sec is not None and past_times_sec is not None:
            t_valid = (float(cur_time_sec) - past_times_sec[:usable]) >= self.min_gap_sec  # (U,)
            if not bool(t_valid.any().item()):
                return self.norm(hidden_i)
            mask_val = -1e4 if q.dtype == torch.float16 else -1e9
            scores = scores.masked_fill(~t_valid.view(1, 1, usable), mask_val)

        k_sel = min(self.top_k, usable)
        top_vals, top_idx = scores.topk(k_sel, dim=-1)  # (B, H, k_sel)
        attn = F.softmax(top_vals, dim=-1)  # (B, H, k_sel)
        gathered_v = torch.gather(
            v_past,
            dim=2,
            index=top_idx.unsqueeze(-1).expand(-1, -1, -1, self.head_dim),
        )  # (B, H, k_sel, Dh)
        retrieved = (attn.unsqueeze(-1) * gathered_v).sum(dim=2).reshape(bsz, -1)
        return self.norm(hidden_i + self.drop(self.out_proj(retrieved)))


def _split_lane_phys_features(
    phys_feat: torch.Tensor,
    max_k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split causal physiological tensor `(..., 5*K + (K-1) + 3)` into per-lane `(..., K, 6)` + global `(..., 3)`."""
    # Layout from PhysiologicalStateTracker.observe():
    # [cool_80(K), cool_150(K), cool_500(K), ln_zone(K), rel_cool(K), cross(K-1), hand(3)]
    k = max_k
    c80 = phys_feat[..., 0:k]
    c150 = phys_feat[..., k : 2 * k]
    c500 = phys_feat[..., 2 * k : 3 * k]
    lnz = phys_feat[..., 3 * k : 4 * k]
    rel = phys_feat[..., 4 * k : 5 * k]
    cross_pairs = phys_feat[..., 5 * k : 5 * k + max(1, k - 1)]
    hand_g = phys_feat[..., -3:]

    adj_cross = torch.zeros_like(c80)
    if k > 1:
        adj_cross[..., :-1] = adj_cross[..., :-1] + cross_pairs[..., : k - 1]
        adj_cross[..., 1:] = adj_cross[..., 1:] + cross_pairs[..., : k - 1]
    lane_p = torch.stack([c80, c150, c500, lnz, rel, adj_cross], dim=-1)
    return lane_p, hand_g


def _blend_guided_logits(
    logits: torch.Tensor,
    cfg_scale: float = 1.0,
    style_cfg_scale: float = 1.0,
) -> torch.Tensor:
    """Blend guided logits for bsz=1 (unguided), bsz=2 (CFG/Autoguidance), or bsz=3 (Dual: Quality + Style).

    Row conventions:
      - bsz == 1: [pos]
      - bsz == 2: [pos, neg]
      - bsz == 3: [pos, low_quality, uncond]
        eff = pos + (cfg_scale - 1)*(pos - low_quality) + (style_cfg_scale - 1)*(pos - uncond)
    """
    bsz = int(logits.shape[0])
    if bsz == 3:
        pos = logits[0:1]
        eff = pos
        if abs(float(cfg_scale) - 1.0) > 1e-4:
            eff = eff + (float(cfg_scale) - 1.0) * (pos - logits[1:2])
        if abs(float(style_cfg_scale) - 1.0) > 1e-4:
            eff = eff + (float(style_cfg_scale) - 1.0) * (pos - logits[2:3])
        return eff
    if bsz == 2 and abs(float(cfg_scale) - 1.0) > 1e-4:
        return logits[1:2] + float(cfg_scale) * (logits[0:1] - logits[1:2])
    return logits[0:1]


def build_metrical_slot_mask(
    snap_divisor: int = 48,
    forbid_triplets: bool = False,
) -> torch.Tensor:
    """Build boolean mask `(56,)` over `METRICAL_SLOT_TICKS` (48 ticks = 1 beat)."""
    div = int(snap_divisor)
    allowed: list[bool] = []
    for tick in METRICAL_SLOT_TICKS:
        t = int(tick)
        if forbid_triplets:
            if div == 1:
                ok = (t % 48 == 0)
            elif div == 2:
                ok = (t % 24 == 0)
            elif div == 4:
                ok = (t % 12 == 0)
            else:
                ok = (t % 6 == 0)
        elif div in (0, 48):
            ok = True
        elif div == 4:
            ok = (t % 12 == 0)
        elif div == 8:
            ok = (t % 6 == 0)
        elif div == 12:
            ok = (t % 12 == 0) or (t % 16 == 0)
        elif div == 24:
            ok = (t % 6 == 0) or (t % 8 == 0)
        elif div == 3:
            ok = (t % 16 == 0)
        elif div == 6:
            ok = (t % 8 == 0)
        elif div == 2:
            ok = (t % 24 == 0)
        elif div == 1:
            ok = (t % 48 == 0)
        else:
            ok = True
        allowed.append(ok)
    mask = torch.tensor(allowed, dtype=torch.bool)
    if not bool(mask.any().item()):
        mask[:] = True
    return mask


def build_metrical_phase_mask(
    snap_divisor: int = 48,
    forbid_triplets: bool = False,
) -> torch.Tensor:
    """Build boolean mask `(48,)` of legal absolute within-beat landing phases (0..47 ticks/beat).

    Unlike relative dt-only masking (where e.g. 1/6 + 1/8 = 14/48 drifts off all standard osu!mania
    beat grids for the rest of the chart), landing-phase masking guarantees algebraic closure on
    standard musical subdivisions (`1/1, 1/2, 1/3, 1/4, 1/6, 1/8, 1/12, 1/16`) with zero phase drift.
    """
    div = int(snap_divisor)
    allowed: list[bool] = []
    for p in range(METRICAL_TICKS_PER_BEAT):
        if forbid_triplets:
            if div == 1:
                ok = (p % 48 == 0)
            elif div == 2:
                ok = (p % 24 == 0)
            elif div == 4:
                ok = (p % 12 == 0)
            elif div == 8:
                ok = (p % 6 == 0)
            else:
                ok = (p % 3 == 0)
        elif div in (0, 48):
            # All standard osu!mania snaps: 1/1, 1/2, 1/3, 1/4, 1/6, 1/8, 1/12, 1/16
            ok = (p % 3 == 0) or (p % 4 == 0)
        elif div == 24:
            # 1/1, 1/2, 1/3, 1/4, 1/6, 1/8 (excludes non-musical 5/24, 7/24, 11/24)
            ok = (p % 6 == 0) or (p % 8 == 0)
        elif div == 12:
            # 1/1, 1/2, 1/3, 1/4
            ok = (p % 12 == 0) or (p % 16 == 0)
        elif div == 8:
            ok = (p % 6 == 0)
        elif div == 6:
            ok = (p % 8 == 0)
        elif div == 4:
            ok = (p % 12 == 0)
        elif div == 3:
            ok = (p % 16 == 0)
        elif div == 2:
            ok = (p % 24 == 0)
        elif div == 1:
            ok = (p % 48 == 0)
        else:
            ok = (p % 3 == 0) or (p % 4 == 0)
        allowed.append(ok)
    mask = torch.tensor(allowed, dtype=torch.bool)
    if not bool(mask.any().item()):
        mask[0] = True
    return mask


def sanitize_stitched_events(
    timestamps_ms: np.ndarray,
    lane_states: np.ndarray,
    keycount: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Guarantee 100% legal osu!mania LN state-machine invariants after inpainting/stitching.

    Fixes any orphaned LN_TAIL (whose head was removed), prevents TAP/LN_HEAD while a lane
    is already holding an LN, and closes any LN left open at the end of the sequence.
    """
    ts = np.asarray(timestamps_ms, dtype=np.int32).reshape(-1)
    ls = np.asarray(lane_states, dtype=np.int64).copy()
    if ts.size == 0 or ls.size == 0:
        return np.zeros(0, dtype=np.int32), np.zeros((0, keycount), dtype=np.int64)

    # Sort strictly by timestamp (merge any duplicate timestamps cleanly)
    order = np.argsort(ts, kind="stable")
    ts = ts[order]
    ls = ls[order]

    holding = [False] * keycount
    out_ts: list[int] = []
    out_ls: list[np.ndarray] = []

    for i in range(ts.size):
        t_i = int(ts[i])
        row = ls[i].copy()
        for k in range(keycount):
            act = int(row[k])
            if holding[k]:
                if act == STATE_LN_TAIL:
                    holding[k] = False
                elif act in (STATE_TAP, STATE_LN_HEAD):
                    # Convert colliding hit on held lane into clean release first? Keep safe EMPTY
                    row[k] = STATE_EMPTY
            else:
                if act == STATE_LN_HEAD:
                    holding[k] = True
                elif act == STATE_LN_TAIL:
                    # Orphaned tail from deleted middle segment -> drop
                    row[k] = STATE_EMPTY
        if not np.any(row != STATE_EMPTY):
            continue
        if out_ts and t_i <= out_ts[-1]:
            # Merge into previous row if distinct lanes, else nudge +1ms
            prev = out_ls[-1]
            can_merge = True
            for k in range(keycount):
                if row[k] != STATE_EMPTY and prev[k] != STATE_EMPTY:
                    can_merge = False
                    break
            if can_merge:
                for k in range(keycount):
                    if row[k] != STATE_EMPTY:
                        prev[k] = row[k]
                continue
            t_i = out_ts[-1] + 1
        out_ts.append(t_i)
        out_ls.append(row)

    # Close any still-open LNs cleanly +100ms after last event
    if any(holding) and out_ts:
        tail_row = np.zeros(keycount, dtype=np.int64)
        for k in range(keycount):
            if holding[k]:
                tail_row[k] = STATE_LN_TAIL
        out_ts.append(out_ts[-1] + 100)
        out_ls.append(tail_row)

    if not out_ts:
        return np.zeros(0, dtype=np.int32), np.zeros((0, keycount), dtype=np.int64)
    return np.asarray(out_ts, dtype=np.int32), np.stack(out_ls, axis=0).astype(np.int64)


class IntraStepLaneARHead(nn.Module):
    """Arbitrary-keycount intra-step column-autoregressive output head with optional Sunny/Interlude physiology."""

    def __init__(
        self,
        d_hidden: int,
        max_keycount: int = 10,
        d_lane_ar: int = 64,
        use_phys: bool = False,
    ) -> None:
        super().__init__()
        self.max_keycount = max_keycount
        self.d_lane_ar = d_lane_ar
        self.use_phys = bool(use_phys)
        self.lane_phys_dim = 6 if self.use_phys else 0
        self.global_phys_dim = 3 if self.use_phys else 0
        self.init_proj = nn.Linear(d_hidden + self.global_phys_dim, d_lane_ar)
        self.lane_id_emb = nn.Embedding(max_keycount, d_lane_ar)
        self.rel_pos_proj = nn.Linear(1, d_lane_ar)
        self.action_emb = nn.Embedding(NUM_STATES + 1, d_lane_ar)  # +1 for BOS token (index 4)
        self.bos_token = NUM_STATES
        self.gru_cell = nn.GRUCell(d_lane_ar * 2 + 2 + self.lane_phys_dim, d_lane_ar)
        self.out_proj = nn.Linear(d_lane_ar, NUM_STATES)

    def _lane_pos_feat(
        self,
        lane_idx: int,
        keycount: torch.Tensor,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        k_clamped = keycount.clamp(min=1).to(dtype)
        rel = torch.clamp(torch.full_like(k_clamped, float(lane_idx)) / (k_clamped - 1.0).clamp(min=1.0), 0.0, 1.0)
        id_e = self.lane_id_emb(torch.tensor(min(lane_idx, self.max_keycount - 1), device=device))
        rel_e = self.rel_pos_proj(rel.unsqueeze(-1))
        return id_e.unsqueeze(0) + rel_e  # (B, d_lane_ar)

    def forward_train(
        self,
        hidden: torch.Tensor,
        lane_states: torch.Tensor,
        active_ln_mask: torch.Tensor,
        ln_held_sec: torch.Tensor,
        keycount: torch.Tensor,
        phys_feat: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Teacher-forced intra-step column AR over K_max lanes."""
        bsz, n_len, max_k = lane_states.shape
        lane_phys: torch.Tensor | None = None
        if self.use_phys:
            if phys_feat is not None:
                lane_phys, hand_g = _split_lane_phys_features(phys_feat.to(hidden.dtype), max_k)
            else:
                lane_phys = torch.zeros(bsz, n_len, max_k, self.lane_phys_dim, device=hidden.device, dtype=hidden.dtype)
                hand_g = torch.zeros(bsz, n_len, self.global_phys_dim, device=hidden.device, dtype=hidden.dtype)
            init_in = torch.cat([hidden, hand_g], dim=-1)
        else:
            init_in = hidden

        h_lane = torch.tanh(self.init_proj(init_in)).reshape(bsz * n_len, self.d_lane_ar)
        logits_per_lane: list[torch.Tensor] = []

        for k in range(max_k):
            pos_b = self._lane_pos_feat(k, keycount, hidden.device, hidden.dtype)  # (B, d_lane_ar)
            pos_bn = pos_b.unsqueeze(1).expand(bsz, n_len, -1).reshape(bsz * n_len, self.d_lane_ar)

            if k == 0:
                prev_act = torch.full((bsz * n_len,), self.bos_token, device=hidden.device, dtype=torch.long)
            else:
                prev_act = lane_states[:, :, k - 1].reshape(bsz * n_len).clamp(0, NUM_STATES - 1)
            act_e = self.action_emb(prev_act)

            ln_feat = torch.stack(
                [active_ln_mask[:, :, k], ln_held_sec[:, :, k]],
                dim=-1,
            ).reshape(bsz * n_len, 2).to(hidden.dtype)

            parts = [pos_bn, act_e, ln_feat]
            if lane_phys is not None:
                parts.append(lane_phys[:, :, k].reshape(bsz * n_len, self.lane_phys_dim))
            gru_in = torch.cat(parts, dim=-1)
            h_lane = self.gru_cell(gru_in, h_lane)
            logits_k = self.out_proj(h_lane).view(bsz, n_len, NUM_STATES)
            logits_per_lane.append(logits_k)

        return torch.stack(logits_per_lane, dim=2)  # (B, N, K_max, 4)

    @torch.no_grad()
    def sample_step(
        self,
        hidden_i: torch.Tensor,
        active_ln_i: torch.Tensor,
        ln_held_i: torch.Tensor,
        keycount: int,
        temperature: float = 0.9,
        enforce_non_empty: bool = True,
        logit_bias: torch.Tensor | None = None,
        cfg_scale: float = 1.0,
        style_cfg_scale: float = 1.0,
        blocked_hit_mask: torch.Tensor | None = None,
        phys_feat_i: torch.Tensor | None = None,
        max_chord_size: int | None = None,
        forbid_ln: bool = False,
    ) -> torch.Tensor:
        """Autoregressively sample legal lane actions for all K lanes at one event step.

        Supports:
          - bsz=1 unguided
          - bsz=2 CFG (`[cond, uncond]`) or Quality Autoguidance (`[Core, Low]`)
          - bsz=3 Dual-Factor Guidance (`[Core+Style, Low+Style, Uncond]`)
          - Mapper hard constraints: `max_chord_size` (e.g. <=3 forbids 4K walls), `forbid_ln`.
        """
        bsz = hidden_i.shape[0]
        use_guided = (bsz == 3) or (bsz == 2 and abs(float(cfg_scale) - 1.0) > 1e-4)
        lane_phys_i: torch.Tensor | None = None
        if self.use_phys:
            if phys_feat_i is not None:
                lane_phys_i, hand_g_i = _split_lane_phys_features(phys_feat_i.to(hidden_i.dtype), keycount)
            else:
                lane_phys_i = torch.zeros(bsz, keycount, self.lane_phys_dim, device=hidden_i.device, dtype=hidden_i.dtype)
                hand_g_i = torch.zeros(bsz, self.global_phys_dim, device=hidden_i.device, dtype=hidden_i.dtype)
            init_in = torch.cat([hidden_i, hand_g_i], dim=-1)
        else:
            init_in = hidden_i

        h_lane = torch.tanh(self.init_proj(init_in))
        k_tensor = torch.full((bsz,), keycount, device=hidden_i.device, dtype=torch.long)

        chosen_list: list[torch.Tensor] = []
        masked_logits_list: list[torch.Tensor] = []
        prev_act = torch.full((bsz,), self.bos_token, device=hidden_i.device, dtype=torch.long)
        bias_t = logit_bias.to(device=hidden_i.device, dtype=hidden_i.dtype) if logit_bias is not None else None
        neg_val = -1e4 if hidden_i.dtype == torch.float16 else -1e9
        eff_rows = 1 if use_guided else bsz
        hits_in_row = torch.zeros(eff_rows, device=hidden_i.device, dtype=torch.long)
        max_ch = int(max_chord_size) if (max_chord_size is not None and int(max_chord_size) > 0) else None

        for k in range(keycount):
            pos_b = self._lane_pos_feat(k, k_tensor, hidden_i.device, hidden_i.dtype)
            act_e = self.action_emb(prev_act)
            ln_feat = torch.stack([active_ln_i[:, k], ln_held_i[:, k]], dim=-1).to(hidden_i.dtype)
            parts = [pos_b, act_e, ln_feat]
            if lane_phys_i is not None:
                parts.append(lane_phys_i[:, k])
            h_lane = self.gru_cell(torch.cat(parts, dim=-1), h_lane)

            raw_logits = self.out_proj(h_lane)  # (B, 4)
            if bias_t is not None:
                raw_logits = raw_logits + bias_t
            masked_logits = apply_legality_mask(raw_logits, active_ln_i[:, k])
            if use_guided:
                eff_logits = _blend_guided_logits(masked_logits, cfg_scale=cfg_scale, style_cfg_scale=style_cfg_scale)
                eff_logits = apply_legality_mask(eff_logits, active_ln_i[0:1, k])
            else:
                eff_logits = masked_logits

            # Apply mapper constraints & anti-bullet mask cleanly (preserving LN_TAIL & EMPTY)
            need_clone = False
            blk_hit = torch.zeros(eff_rows, device=hidden_i.device, dtype=torch.bool)
            if blocked_hit_mask is not None:
                blk_hit = blk_hit | (blocked_hit_mask[:eff_rows, k] & (active_ln_i[:eff_rows, k] < 0.5))
            if max_ch is not None:
                blk_hit = blk_hit | ((hits_in_row >= max_ch) & (active_ln_i[:eff_rows, k] < 0.5))
            if bool(blk_hit.any().item()) or forbid_ln:
                eff_logits = eff_logits.clone()
                need_clone = True
                if bool(blk_hit.any().item()):
                    eff_logits[blk_hit, STATE_TAP] = neg_val
                    eff_logits[blk_hit, STATE_LN_HEAD] = neg_val
                if forbid_ln:
                    not_holding = active_ln_i[:eff_rows, k] < 0.5
                    if bool(not_holding.any().item()):
                        eff_logits[not_holding, STATE_LN_HEAD] = neg_val
            _ = need_clone

            masked_logits_list.append(eff_logits)

            if temperature <= 0.0:
                act_k = eff_logits.argmax(dim=-1)
            else:
                probs = F.softmax(eff_logits.float() / temperature, dim=-1)
                act_k = torch.multinomial(probs, num_samples=1).squeeze(-1)

            hits_in_row = hits_in_row + ((act_k == STATE_TAP) | (act_k == STATE_LN_HEAD)).long()
            if use_guided:
                act_k = act_k.expand(bsz)
            chosen_list.append(act_k)
            prev_act = act_k

        actions = torch.stack(chosen_list, dim=-1)  # (B, K)
        if enforce_non_empty:
            check_actions = actions[:eff_rows]
            all_empty = (check_actions == STATE_EMPTY).all(dim=-1)
            if all_empty.any():
                stacked = torch.stack(masked_logits_list, dim=1)  # (eff_rows, K, 4)
                non_empty_scores = stacked[:, :, 1:]  # (eff_rows, K, 3)
                for b in range(eff_rows):
                    if all_empty[b]:
                        best_flat = int(non_empty_scores[b].reshape(-1).argmax().item())
                        best_k = best_flat // 3
                        best_act = (best_flat % 3) + 1
                        actions[b, best_k] = best_act
                        if use_guided:
                            actions[:, best_k] = best_act
        return actions


class LiquidMetricalTimeHead(nn.Module):
    """v3 Grid-Anchored Liquid Metrical Time Head (48-tick/beat: 56 future slots + BREAK_JUMP + EOS = 58 classes).

    Replaces unbounded Hawkes quadrature with exact positive bounded cross-entropy over
    48-tick metrical slots while retaining CfC closed-form continuous-time query evolution:
      q(tau_m) = sigmoid(-f_rate * tau_m) * g1 + (1 - sigmoid(-f_rate * tau_m)) * g2
      logit_m  = <q(tau_m), K(enc_out(t + tau_m * beat_len))> / sqrt(D) + slot_bias[m]
    """

    def __init__(
        self,
        d_cfc: int,
        d_model: int,
        d_cond: int,
        max_keycount: int = 10,
        slot_dim: int = 64,
        label_smoothing: float = 0.02,
    ) -> None:
        super().__init__()
        self.slot_dim = int(slot_dim)
        self.max_keycount = int(max_keycount)
        self.label_smoothing = float(label_smoothing)
        self.num_slots = len(METRICAL_SLOT_TICKS)  # 56
        self.num_classes = METRICAL_NUM_CLASSES    # 58

        slot_beats = torch.tensor(
            [float(t) / float(METRICAL_TICKS_PER_BEAT) for t in METRICAL_SLOT_TICKS],
            dtype=torch.float32,
        )
        self.register_buffer("slot_beats", slot_beats, persistent=False)
        self.register_buffer(
            "slot_ticks_long",
            torch.tensor(METRICAL_SLOT_TICKS, dtype=torch.long),
            persistent=False,
        )

        self.cur_lane_emb = nn.Embedding(NUM_STATES, 16)
        self.cur_pattern_proj = nn.Linear(max_keycount * 16, 48)
        self.cur_ln_proj = nn.Linear(max_keycount, 16)
        self.stem_proj = nn.Linear(4, 16)
        in_dim = d_cfc + 48 + 16 + 16 + d_cond
        self.state_mlp = nn.Sequential(
            nn.Linear(in_dim, d_cfc // 2),
            RMSNorm(d_cfc // 2),
            nn.SiLU(),
        )
        # f_rate (D), g1 (D), g2 (D), break_eos (2)
        self.param_proj = nn.Linear(d_cfc // 2, self.slot_dim * 3 + 2)
        self.k_proj = nn.Linear(d_model, self.slot_dim, bias=False)
        self.slot_bias = nn.Parameter(torch.zeros(self.num_slots))

    def _pad_to_max_k(self, t: torch.Tensor, pad_val: float = 0.0) -> torch.Tensor:
        cur_k = t.shape[-1]
        if cur_k >= self.max_keycount:
            return t[..., : self.max_keycount]
        pad = torch.full(list(t.shape[:-1]) + [self.max_keycount - cur_k], pad_val, device=t.device, dtype=t.dtype)
        return torch.cat([t, pad], dim=-1)

    def _compute_slot_logits_chunk(
        self,
        h_ev: torch.Tensor,
        cur_lanes: torch.Tensor,
        cur_active_ln: torch.Tensor,
        stem_probs: torch.Tensor,
        cond_ev: torch.Tensor,
        k_all: torch.Tensor,
        t_base_sec: torch.Tensor,
        beat_len_sec: torch.Tensor,
        fps: float,
    ) -> torch.Tensor:
        """Compute exact 58-class logits `(B, C, 58)` for a chunk of events."""
        bsz, c_len, _ = h_ev.shape
        lane_pad = self._pad_to_max_k(cur_lanes, pad_val=STATE_EMPTY).long()
        pat_e = self.cur_pattern_proj(self.cur_lane_emb(lane_pad).reshape(bsz, c_len, -1))
        ln_pad = self._pad_to_max_k(cur_active_ln, pad_val=0.0).to(h_ev.dtype)
        ln_e = self.cur_ln_proj(ln_pad)
        stem_e = self.stem_proj(stem_probs.to(h_ev.dtype))
        cond_c = cond_ev.to(h_ev.dtype)
        if cond_c.ndim == 2:
            cond_c = cond_c.unsqueeze(1).expand(bsz, c_len, -1)

        raw = self.param_proj(self.state_mlp(torch.cat([h_ev, pat_e, ln_e, stem_e, cond_c], dim=-1))).float()
        ds = self.slot_dim
        f_rate = F.softplus(raw[..., :ds]) + 0.05
        g1 = raw[..., ds : 2 * ds]
        g2 = raw[..., 2 * ds : 3 * ds]
        break_eos = raw[..., 3 * ds : 3 * ds + 2]  # (B, C, 2)

        tau_b = self.slot_beats.to(device=h_ev.device, dtype=torch.float32).view(1, 1, self.num_slots, 1)
        decay = torch.sigmoid((-f_rate.unsqueeze(2) * tau_b).clamp(-20.0, 20.0))
        q_slots = decay * g1.unsqueeze(2) + (1.0 - decay) * g2.unsqueeze(2)  # (B, C, 56, D)

        t_cand = t_base_sec.float().unsqueeze(-1) + tau_b.squeeze(-1) * beat_len_sec.float().unsqueeze(-1)  # (B, C, 56)
        t_len = k_all.shape[1]
        frame_pos = (t_cand * float(fps)).clamp(0.0, float(max(0, t_len - 1)))
        k_slots = gather_continuous(k_all, frame_pos)  # (B, C, 56, D)

        slot_scores = (q_slots * k_slots).sum(dim=-1) / math.sqrt(float(ds)) + self.slot_bias.view(1, 1, -1)
        return torch.cat([slot_scores, break_eos], dim=-1)  # (B, C, 58)

    def compute_loss(
        self,
        h_out: torch.Tensor,
        enc_out: torch.Tensor,
        event_time_sec: torch.Tensor,
        dt_sec: torch.Tensor,
        dt_beats: torch.Tensor,
        lane_states: torch.Tensor,
        active_ln_mask: torch.Tensor,
        stem_probs: torch.Tensor,
        cond_ev: torch.Tensor,
        event_mask: torch.Tensor | None = None,
        fps: float = 100.0,
        chunk_size: int = 128,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute chunked exact CE loss and top-1 slot accuracy over all valid events."""
        bsz, n_len, _ = h_out.shape
        if n_len < 1:
            z = h_out.sum().float() * 0.0
            return z, z.detach()

        # Local beat length per event: dt_sec / dt_beats clamped to musical range [0.15s, 2.0s]
        beat_len = (dt_sec.float() / dt_beats.float().clamp(min=1e-3)).clamp(0.15, 2.0)

        # Target classes: 0..56 for i < last_valid, 57 (EOS) for the last valid event.
        # Compute next_dt_b from unclipped inter-event timestamps divided by local beat_len[:, :-1]
        # so slow-BPM breaks (>4 beats even when shard dt_sec is clamped at 4.0s) and multi-BPM
        # redline boundaries receive exact 48-tick / BREAK_JUMP targets.
        targets = torch.full((bsz, n_len), METRICAL_EOS_CLASS, device=h_out.device, dtype=torch.long)
        if n_len > 1:
            true_dt_sec = (event_time_sec[:, 1:].float() - event_time_sec[:, :-1].float()).clamp(min=0.0)
            next_dt_b = torch.where(
                true_dt_sec > 1e-4,
                true_dt_sec / beat_len[:, :-1],
                dt_beats[:, 1:].float(),
            )
            slot_idx, _ = quantize_dt_beats_to_metrical_slot(next_dt_b)
            targets[:, :-1] = slot_idx.to(h_out.device)

        valid = event_mask if event_mask is not None else torch.ones((bsz, n_len), device=h_out.device, dtype=torch.bool)
        if n_len > 1 and event_mask is not None:
            # Last valid event in each padded row predicts EOS
            is_last = event_mask & (~torch.cat([event_mask[:, 1:], torch.zeros(bsz, 1, device=h_out.device, dtype=torch.bool)], dim=1))
            targets = torch.where(is_last, torch.full_like(targets, METRICAL_EOS_CLASS), targets)

        if not valid.any():
            z = h_out.sum().float() * 0.0
            return z, z.detach()

        k_all = self.k_proj(enc_out).float()
        total_loss = torch.zeros((), device=h_out.device, dtype=torch.float32)
        total_correct = torch.zeros((), device=h_out.device, dtype=torch.float32)
        total_cnt = torch.zeros((), device=h_out.device, dtype=torch.float32)
        use_ckpt = self.training and torch.is_grad_enabled() and (h_out.requires_grad or k_all.requires_grad)

        def _chunk_logits(
            h_ev_c: torch.Tensor,
            cur_lanes_c: torch.Tensor,
            cur_active_ln_c: torch.Tensor,
            stem_probs_c: torch.Tensor,
            cond_ev_c: torch.Tensor,
            k_all_c: torch.Tensor,
            t_base_sec_c: torch.Tensor,
            beat_len_sec_c: torch.Tensor,
        ) -> torch.Tensor:
            return self._compute_slot_logits_chunk(
                h_ev=h_ev_c,
                cur_lanes=cur_lanes_c,
                cur_active_ln=cur_active_ln_c,
                stem_probs=stem_probs_c,
                cond_ev=cond_ev_c,
                k_all=k_all_c,
                t_base_sec=t_base_sec_c,
                beat_len_sec=beat_len_sec_c,
                fps=fps,
            )

        for lo in range(0, n_len, chunk_size):
            hi = min(n_len, lo + chunk_size)
            v_c = valid[:, lo:hi]
            if not v_c.any():
                continue
            cond_slice = cond_ev[:, lo:hi] if cond_ev.ndim == 3 else cond_ev
            if use_ckpt:
                logits_c = grad_checkpoint(
                    _chunk_logits,
                    h_out[:, lo:hi],
                    lane_states[:, lo:hi],
                    active_ln_mask[:, lo:hi],
                    stem_probs[:, lo:hi],
                    cond_slice,
                    k_all,
                    event_time_sec[:, lo:hi],
                    beat_len[:, lo:hi],
                    use_reentrant=False,
                )  # (B, C, 58)
            else:
                logits_c = _chunk_logits(
                    h_out[:, lo:hi],
                    lane_states[:, lo:hi],
                    active_ln_mask[:, lo:hi],
                    stem_probs[:, lo:hi],
                    cond_slice,
                    k_all,
                    event_time_sec[:, lo:hi],
                    beat_len[:, lo:hi],
                )  # (B, C, 58)

            tgt_c = targets[:, lo:hi]
            loss_flat = F.cross_entropy(
                logits_c[v_c],
                tgt_c[v_c],
                label_smoothing=self.label_smoothing if self.training else 0.0,
                reduction="sum",
            )
            with torch.no_grad():
                pred_c = logits_c[v_c].argmax(dim=-1)
                total_correct = total_correct + (pred_c == tgt_c[v_c]).float().sum()
            total_loss = total_loss + loss_flat
            total_cnt = total_cnt + v_c.float().sum()

        denom = total_cnt.clamp(min=1.0)
        return total_loss / denom, (total_correct / denom).detach()

    @torch.no_grad()
    def sample_next_time_sec(
        self,
        h_i: torch.Tensor,
        cur_lanes_i: torch.Tensor,
        cur_active_ln_i: torch.Tensor,
        stem_probs_i: torch.Tensor,
        cond_i: torch.Tensor,
        k_all: torch.Tensor,
        t_cur_sec: float,
        beat_len_sec: float,
        max_time_sec: float,
        fps: float = 100.0,
        cfg_scale: float = 1.0,
        style_cfg_scale: float = 1.0,
        time_temperature: float = 0.5,
        min_step_sec: float = 0.005,
        stage_a_onset_sec: np.ndarray | None = None,
        allowed_slot_mask: torch.Tensor | None = None,
        song_end_sec: float | None = None,
        beat_anchor_sec: float | None = None,
        phase_valid_mask: torch.Tensor | None = None,
    ) -> float | None:
        """Sample next exact 48-tick metrical timestamp (or jump across break / terminate at EOS)."""
        min_dt = max(0.005, float(min_step_sec))
        if t_cur_sec + min_dt >= max_time_sec:
            return None

        bsz = h_i.shape[0]
        t_base = torch.full((bsz, 1), float(t_cur_sec), device=h_i.device, dtype=torch.float32)
        bl_t = torch.full((bsz, 1), float(beat_len_sec), device=h_i.device, dtype=torch.float32)

        logits = self._compute_slot_logits_chunk(
            h_ev=h_i.unsqueeze(1),
            cur_lanes=cur_lanes_i.unsqueeze(1),
            cur_active_ln=cur_active_ln_i.unsqueeze(1),
            stem_probs=stem_probs_i.unsqueeze(1),
            cond_ev=cond_i.unsqueeze(1) if cond_i.ndim == 2 else cond_i,
            k_all=k_all,
            t_base_sec=t_base,
            beat_len_sec=bl_t,
            fps=fps,
        )[:, 0, :]  # (B, 58)

        eff = _blend_guided_logits(logits, cfg_scale=cfg_scale, style_cfg_scale=style_cfg_scale)[0]

        # Mask slots that violate min_step_sec, overshoot max_time_sec, or land off musical beat phase
        slot_dts = self.slot_beats.to(device=h_i.device, dtype=torch.float32) * float(beat_len_sec)
        base_invalid = (slot_dts < min_dt) | ((float(t_cur_sec) + slot_dts) > float(max_time_sec))
        cur_tick_abs: int | None = None
        if beat_anchor_sec is not None and phase_valid_mask is not None and float(beat_len_sec) > 1e-4:
            cur_tick_abs = int(
                round(((float(t_cur_sec) - float(beat_anchor_sec)) / float(beat_len_sec)) * float(METRICAL_TICKS_PER_BEAT))
            )
            cur_phase = cur_tick_abs % METRICAL_TICKS_PER_BEAT
            land_phases = (cur_phase + self.slot_ticks_long.to(device=h_i.device)) % METRICAL_TICKS_PER_BEAT
            pm = phase_valid_mask.to(device=h_i.device, dtype=torch.bool)
            phase_invalid = base_invalid | (~pm[land_phases])
            if not bool(phase_invalid.all().item()):
                invalid_slots = phase_invalid
            elif allowed_slot_mask is not None:
                invalid_slots = base_invalid | (~allowed_slot_mask.to(device=h_i.device, dtype=torch.bool))
            else:
                invalid_slots = base_invalid
        else:
            invalid_slots = base_invalid
            if allowed_slot_mask is not None:
                invalid_slots = invalid_slots | (~allowed_slot_mask.to(device=h_i.device, dtype=torch.bool))
        eff = eff.clone()
        eff[: self.num_slots] = eff[: self.num_slots].masked_fill(invalid_slots, -1e9)
        eff_song_end = float(song_end_sec) if song_end_sec is not None else float(max_time_sec)
        # Prevent premature EOS well before true song end (including during bounded section inpainting)
        if t_cur_sec < max(0.0, eff_song_end - 4.0) and not bool(invalid_slots.all().item()):
            eff[METRICAL_EOS_CLASS] = eff[METRICAL_EOS_CLASS] - 4.0

        temp = max(0.0, float(time_temperature))
        if temp <= 1e-3:
            cls = int(eff.argmax().item())
        else:
            probs = F.softmax(eff / temp, dim=-1)
            cls = int(torch.multinomial(probs, num_samples=1).item())

        if cls == METRICAL_EOS_CLASS:
            return None
        if cls == METRICAL_BREAK_CLASS:
            # Jump cleanly across silent break (>4 beats) to next Stage A onset peak
            jump_floor = t_cur_sec + max(min_dt, 4.0 * float(beat_len_sec))
            if stage_a_onset_sec is not None and stage_a_onset_sec.size > 0:
                idx = int(np.searchsorted(stage_a_onset_sec, jump_floor, side="left"))
                if idx < stage_a_onset_sec.size:
                    nxt = float(stage_a_onset_sec[idx])
                    if nxt < max_time_sec:
                        return nxt
            # Fallback: never terminate mid-song on a quiet bridge when well before song end
            if jump_floor < max_time_sec and jump_floor < max(0.0, eff_song_end - 4.0):
                return jump_floor
            return None

        if cur_tick_abs is not None and beat_anchor_sec is not None:
            next_tick_abs = cur_tick_abs + int(self.slot_ticks_long[cls].item())
            t_exact = float(beat_anchor_sec) + (float(next_tick_abs) / float(METRICAL_TICKS_PER_BEAT)) * float(beat_len_sec)
            if t_exact > t_cur_sec + 1e-4:
                return min(max_time_sec, t_exact)
        dt_chosen = float(slot_dts[cls].item())
        return min(max_time_sec, t_cur_sec + dt_chosen)


class LiquidHawkesTimeHead(nn.Module):
    """Continuous-time closed-form Liquid Neural Hawkes head for sub-millisecond inter-event timing."""

    def __init__(
        self,
        d_cfc: int,
        d_model: int,
        d_cond: int,
        max_keycount: int = 10,
        hawkes_dim: int = 64,
        quad_points: int = 16,
    ) -> None:
        super().__init__()
        self.hawkes_dim = int(hawkes_dim)
        self.max_keycount = int(max_keycount)
        self.quad_points = max(4, int(quad_points))

        self.cur_lane_emb = nn.Embedding(NUM_STATES, 16)
        self.cur_pattern_proj = nn.Linear(max_keycount * 16, 48)
        self.cur_ln_proj = nn.Linear(max_keycount, 16)
        self.stem_proj = nn.Linear(4, 16)
        in_dim = d_cfc + 48 + 16 + 16 + d_cond
        self.state_mlp = nn.Sequential(
            nn.Linear(in_dim, d_cfc // 2),
            RMSNorm(d_cfc // 2),
            nn.SiLU(),
        )
        # f_raw (D_h), g1 (D_h), g2 (D_h), base_bias (1), refractory (1)
        self.param_proj = nn.Linear(d_cfc // 2, self.hawkes_dim * 3 + 2)
        self.k_proj = nn.Linear(d_model, self.hawkes_dim, bias=False)

        nodes, weights = np.polynomial.legendre.leggauss(self.quad_points)
        s_gl = torch.tensor(0.5 * (nodes + 1.0), dtype=torch.float32)
        w_gl = torch.tensor(0.5 * weights, dtype=torch.float32)
        self.register_buffer("gl_nodes", s_gl, persistent=False)
        self.register_buffer("gl_weights", w_gl, persistent=False)
        sample_first = np.concatenate([np.arange(0.005, 0.505, 0.005), np.arange(0.52, 2.02, 0.02)])
        sample_tail = np.arange(0.02, 2.02, 0.02)
        self.register_buffer("sample_grid_first", torch.tensor(sample_first, dtype=torch.float32), persistent=False)
        self.register_buffer("sample_grid_tail_base", torch.tensor(sample_tail, dtype=torch.float32), persistent=False)

    def _pad_to_max_k(self, t: torch.Tensor, pad_val: float = 0.0) -> torch.Tensor:
        cur_k = t.shape[-1]
        if cur_k >= self.max_keycount:
            return t[..., : self.max_keycount]
        pad = torch.full(list(t.shape[:-1]) + [self.max_keycount - cur_k], pad_val, device=t.device, dtype=t.dtype)
        return torch.cat([t, pad], dim=-1)

    def _project_state_params(
        self,
        h_ev: torch.Tensor,
        cur_lanes: torch.Tensor,
        cur_active_ln: torch.Tensor,
        stem_probs: torch.Tensor,
        cond_emb: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, n_len, _ = h_ev.shape
        lane_pad = self._pad_to_max_k(cur_lanes, pad_val=STATE_EMPTY).long()
        pat_e = self.cur_pattern_proj(self.cur_lane_emb(lane_pad).reshape(bsz, n_len, -1))
        ln_pad = self._pad_to_max_k(cur_active_ln, pad_val=0.0).to(h_ev.dtype)
        ln_e = self.cur_ln_proj(ln_pad)
        stem_e = self.stem_proj(stem_probs.to(h_ev.dtype))
        cond_exp = cond_emb.unsqueeze(1).expand(bsz, n_len, -1).to(h_ev.dtype)

        feats = torch.cat([h_ev, pat_e, ln_e, stem_e, cond_exp], dim=-1)
        work_dtype = torch.float64 if h_ev.dtype == torch.float64 else torch.float32
        raw = self.param_proj(self.state_mlp(feats)).to(work_dtype)
        dh = self.hawkes_dim
        f_rate = F.softplus(raw[..., :dh]) + 0.05
        g1 = raw[..., dh : 2 * dh]
        g2 = raw[..., 2 * dh : 3 * dh]
        base_bias = raw[..., 3 * dh]
        refractory = F.softplus(raw[..., 3 * dh + 1])
        return f_rate, g1, g2, base_bias, refractory

    def _eval_intensity(
        self,
        f_rate: torch.Tensor,
        g1: torch.Tensor,
        g2: torch.Tensor,
        base_bias: torch.Tensor,
        refractory: torch.Tensor,
        k_all_f32: torch.Tensor,
        t_base_sec: torch.Tensor,
        tau_sec: torch.Tensor,
        fps: float,
    ) -> torch.Tensor:
        """Evaluate positive hazard intensity lambda(t_base + tau) in float32/float64.

        f_rate, g1, g2: (B, C, D_h)
        base_bias, refractory, t_base_sec: (B, C)
        tau_sec: (B, C, Q)
        Returns: (B, C, Q) strictly > 0.
        """
        t_len = k_all_f32.shape[1]
        decay = torch.sigmoid((-f_rate.unsqueeze(2) * tau_sec.unsqueeze(-1)).clamp(-20.0, 20.0))
        h_tau = decay * g1.unsqueeze(2) + (1.0 - decay) * g2.unsqueeze(2)
        frame_pos = ((t_base_sec.unsqueeze(-1) + tau_sec) * float(fps)).clamp(0.0, float(max(0, t_len - 1)))
        k_tau = gather_continuous(k_all_f32, frame_pos)
        score = (h_tau * k_tau).sum(dim=-1) / math.sqrt(float(self.hawkes_dim))
        refr = refractory.unsqueeze(-1) * torch.exp((-tau_sec / 0.025).clamp(-30.0, 0.0))
        return F.softplus(score + base_bias.unsqueeze(-1) - refr) + 1e-5

    def compute_nll(
        self,
        h_out: torch.Tensor,
        enc_out: torch.Tensor,
        event_time_sec: torch.Tensor,
        lane_states: torch.Tensor,
        active_ln_mask: torch.Tensor,
        stem_probs: torch.Tensor,
        cond_emb: torch.Tensor,
        event_mask: torch.Tensor | None = None,
        fps: float = 100.0,
        chunk_size: int = 256,
    ) -> torch.Tensor:
        """Compute continuous-time TPP negative log-likelihood over consecutive event pairs."""
        bsz, n_len, _ = h_out.shape
        work_dtype = torch.float64 if h_out.dtype == torch.float64 else torch.float32
        if n_len < 2:
            return (h_out.sum() * 0.0).to(work_dtype)

        raw_diff = (event_time_sec[:, 1:] - event_time_sec[:, :-1]).to(work_dtype)
        dt_target = raw_diff.clamp(min=1e-4, max=8.0)
        valid = (raw_diff > 0.005) & (raw_diff <= 8.0)
        if event_mask is not None:
            valid = valid & event_mask[:, :-1] & event_mask[:, 1:]
        if not valid.any():
            return (h_out.sum() * 0.0).to(work_dtype)

        k_all_w = self.k_proj(enc_out).to(work_dtype)
        n_pairs = n_len - 1
        total_nll = torch.zeros((), device=h_out.device, dtype=work_dtype)
        total_cnt = torch.zeros((), device=h_out.device, dtype=work_dtype)

        for lo in range(0, n_pairs, chunk_size):
            hi = min(n_pairs, lo + chunk_size)
            v_c = valid[:, lo:hi]
            if not v_c.any():
                continue

            f_c, g1_c, g2_c, bias_c, refr_c = self._project_state_params(
                h_ev=h_out[:, lo:hi],
                cur_lanes=lane_states[:, lo:hi],
                cur_active_ln=active_ln_mask[:, lo:hi],
                stem_probs=stem_probs[:, lo:hi],
                cond_emb=cond_emb,
            )
            t_c = event_time_sec[:, lo:hi].to(work_dtype)
            tau_end = dt_target[:, lo:hi]  # (B, C)

            lam_end = self._eval_intensity(
                f_c, g1_c, g2_c, bias_c, refr_c, k_all_w, t_c, tau_end.unsqueeze(-1), fps=fps
            ).squeeze(-1)

            q = self.quad_points
            if self.training:
                u = torch.rand(bsz, hi - lo, q, device=h_out.device, dtype=work_dtype)
                strata = torch.arange(q, device=h_out.device, dtype=work_dtype).view(1, 1, q)
                s = (strata + u) / float(q)
                lam_q = self._eval_intensity(
                    f_c, g1_c, g2_c, bias_c, refr_c, k_all_w, t_c, s * tau_end.unsqueeze(-1), fps=fps
                )
                integral = tau_end * lam_q.mean(dim=-1)
            else:
                s = self.gl_nodes.view(1, 1, q).to(device=h_out.device, dtype=work_dtype)
                w = self.gl_weights.view(1, 1, q).to(device=h_out.device, dtype=work_dtype)
                lam_q = self._eval_intensity(
                    f_c, g1_c, g2_c, bias_c, refr_c, k_all_w, t_c, s * tau_end.unsqueeze(-1), fps=fps
                )
                integral = tau_end * (lam_q * w).sum(dim=-1)

            pair_nll = (integral - torch.log(lam_end)) * v_c.to(work_dtype)
            total_nll = total_nll + pair_nll.sum()
            total_cnt = total_cnt + v_c.to(work_dtype).sum()

        return total_nll / total_cnt.clamp(min=1.0)

    @torch.no_grad()
    def sample_next_time_sec(
        self,
        h_i: torch.Tensor,
        cur_lanes_i: torch.Tensor,
        cur_active_ln_i: torch.Tensor,
        stem_probs_i: torch.Tensor,
        cond_emb: torch.Tensor,
        k_all_f32: torch.Tensor,
        t_cur_sec: float,
        max_time_sec: float,
        fps: float = 100.0,
        cfg_scale: float = 1.0,
        time_temperature: float = 0.5,
        min_step_sec: float = 0.005,
    ) -> float | None:
        """Inverse-transform sample the continuous next event timestamp > t_cur_sec."""
        min_dt = max(0.005, float(min_step_sec))
        if t_cur_sec + min_dt >= max_time_sec:
            return None

        bsz = h_i.shape[0]
        use_cfg = bsz == 2 and abs(float(cfg_scale) - 1.0) > 1e-4
        f_r, g1, g2, bias, refr = self._project_state_params(
            h_ev=h_i.unsqueeze(1),
            cur_lanes=cur_lanes_i.unsqueeze(1),
            cur_active_ln=cur_active_ln_i.unsqueeze(1),
            stem_probs=stem_probs_i.unsqueeze(1),
            cond_emb=cond_emb,
        )
        t_base = torch.full((bsz, 1), float(t_cur_sec), device=h_i.device, dtype=torch.float32)

        temp = max(0.0, min(1.5, float(time_temperature)))
        if temp <= 1e-4:
            target_hazard = math.log(2.0)
        else:
            u = max(1e-6, float(torch.rand(1, device=h_i.device).item()))
            target_hazard = (1.0 - min(1.0, temp)) * math.log(2.0) + min(1.0, temp) * (-math.log(u))

        dev = h_i.device
        work_dtype = k_all_f32.dtype
        cum_hazard_t = torch.zeros((), device=dev, dtype=work_dtype)
        prev_tau_t = torch.zeros((), device=dev, dtype=work_dtype)
        prev_lam_t: torch.Tensor | None = None

        chunk_idx = 0
        while t_cur_sec + float(prev_tau_t.item()) < max_time_sec:
            if chunk_idx == 0:
                taus = self.sample_grid_first.to(device=dev, dtype=work_dtype)
            else:
                taus = self.sample_grid_tail_base.to(device=dev, dtype=work_dtype) + (2.0 * float(chunk_idx))
            chunk_idx += 1

            valid_mask = (float(t_cur_sec) + taus) <= float(max_time_sec)
            if not bool(valid_mask.any().item()):
                break
            if not bool(valid_mask.all().item()):
                taus = taus[valid_mask]

            tau_t = taus.view(1, 1, -1).expand(bsz, 1, -1)
            lam = self._eval_intensity(f_r, g1, g2, bias, refr, k_all_f32, t_base, tau_t, fps=fps)[:, 0, :]  # (B, M)
            if use_cfg:
                log0 = torch.log(lam[0])
                log1 = torch.log(lam[1])
                log_eff = log1 + float(cfg_scale) * (log0 - log1)
                max_log = torch.minimum(torch.full_like(log_eff, 3.7), torch.maximum(log0, log1) + 0.85)
                lam_eff = torch.exp(torch.minimum(log_eff, max_log).clamp(min=-11.5))
            else:
                lam_eff = lam[0]

            if min_dt > 0.005 + 1e-6:
                lam_eff = torch.where(taus >= min_dt, lam_eff, torch.zeros_like(lam_eff))

            tau_aug = torch.cat([prev_tau_t.view(1), taus], dim=0)
            lam_head = lam_eff[:1] if prev_lam_t is None else prev_lam_t.view(1)
            lam_aug = torch.cat([lam_head, lam_eff], dim=0)

            dt_steps = tau_aug[1:] - tau_aug[:-1]
            seg_haz = 0.5 * (lam_aug[:-1] + lam_aug[1:]) * dt_steps
            cum_vec = cum_hazard_t + torch.cumsum(seg_haz, dim=0)
            hit = cum_vec >= target_hazard
            if bool(hit.any().item()):
                idx = int(torch.nonzero(hit, as_tuple=False)[0, 0].item())
                before = float(cum_hazard_t.item()) if idx == 0 else float(cum_vec[idx - 1].item())
                seg_h = float(seg_haz[idx].item())
                rem = max(0.0, target_hazard - before)
                frac = rem / max(1e-9, seg_h)
                tau0 = float(tau_aug[idx].item())
                dt_val = float(dt_steps[idx].item())
                tau_star = tau0 + frac * dt_val
                return min(max_time_sec, t_cur_sec + max(min_dt, tau_star))

            cum_hazard_t = cum_vec[-1]
            prev_tau_t = taus[-1]
            prev_lam_t = lam_eff[-1]

        return None


def _build_blocked_hit_mask(
    t_ms: float,
    last_hit_ms: list[float],
    active_ln_row: torch.Tensor,
    keycount: int,
    min_same_lane_gap_ms: float,
    enforce_non_empty: bool,
    bsz: int,
    device: torch.device,
    *,
    anti_bullet_mode: str = "adaptive",
    beat_len_sec: float = 0.4,
    same_lane_streak: list[int] | None = None,
    target_is_jack: bool = False,
) -> torch.Tensor | None:
    """Compute per-lane anti-bullet hit mask.

    In `"adaptive"` mode (default for v3):
      - Hard-blocks sub-55ms Vibro bullets regardless of BPM/style.
      - Allows clean single 1/4-beat 2-note minijacks at high BPM (e.g. 170-210 BPM JS/Tech/HB)
        so normal human minijacks are not destroyed by a rigid 90ms wall.
      - Blocks 1/8-beat accidental same-lane double-taps (< 0.72 * quarter_beat) and blocks
        unintended 3+ consecutive rapid jack streaks on non-Jack charts.
    In `"strict"` mode: enforces `dt < min_same_lane_gap_ms` verbatim.
    """
    if min_same_lane_gap_ms <= 0.0:
        return None

    mode = (anti_bullet_mode or "adaptive").strip().lower()
    if mode != "adaptive":
        blocked = [(t_ms - last_hit_ms[l]) < min_same_lane_gap_ms for l in range(keycount)]
    else:
        quarter_ms = max(45.0, float(beat_len_sec) * 250.0)
        vibro_floor = min(55.0, float(min_same_lane_gap_ms))
        streaks = same_lane_streak or [0] * keycount
        blocked = []
        for l in range(keycount):
            dt = t_ms - last_hit_ms[l]
            if dt < vibro_floor:
                blocked.append(True)
            elif target_is_jack:
                # Jack charts: allow 1/4-beat jacks down to min_same_lane_gap_ms (e.g. 58-62ms)
                lim = min(float(min_same_lane_gap_ms), max(55.0, 0.72 * quarter_ms))
                blocked.append(dt < lim)
            elif streaks[l] >= 2:
                # Prevent 3rd+ consecutive rapid jack on non-Jack charts (Vibro/chordjack leak guard)
                lim = max(float(min_same_lane_gap_ms), 1.05 * quarter_ms)
                blocked.append(dt < lim)
            else:
                # Allow clean single 1/4-beat minijacks (>= max(62ms, 0.85*quarter_ms)), block 1/8 bullets
                lim = min(float(min_same_lane_gap_ms), max(62.0, 0.85 * quarter_ms))
                blocked.append(dt < lim)

    if not any(blocked):
        return None
    if enforce_non_empty and all(blocked) and not bool((active_ln_row > 0.5).any().item()):
        oldest_l = min(range(keycount), key=lambda idx: last_hit_ms[idx])
        blocked[oldest_l] = False
    return torch.tensor(blocked, device=device, dtype=torch.bool).unsqueeze(0).expand(bsz, -1)


class EventCfCDecoder(nn.Module):
    """Event-driven Closed-form Continuous-time (CfC) decoder with dual timescales,
    optional Liquid Hawkes (v2) or Grid-Anchored 48-tick Liquid Metrical Time Head (v3),
    causal Sunny+Interlude four-finger physiology, Anticipatory condition lookahead,
    and Action-Aware time-gated Motif retrieval.
    """

    def __init__(
        self,
        d_model: int = 256,
        d_cond: int = 128,
        d_cfc: int = 256,
        cfc_layers: int = 2,
        cfc_mixed_memory: bool = True,
        max_keycount: int = 10,
        lookahead_offsets: list[int] | None = None,
        beat_lookahead_offsets: list[float] | None = None,
        event_gqa_layers: int = 1,
        event_gqa_heads: int = 8,
        event_gqa_kv_heads: int = 2,
        motif_top_k: int = 8,
        motif_min_gap: int = 16,
        motif_min_gap_sec: float = 0.0,
        motif_heads: int = 4,
        d_lane_ar: int = 64,
        dropout: float = 0.1,
        use_continuous_time: bool = False,
        timing_head_type: str = "hawkes",
        use_section_heads: bool = False,
        use_physiological_state: bool = False,
        use_anticipatory_cond: bool = False,
        use_action_aware_motif: bool = False,
        hawkes_dim: int = 64,
        hawkes_quad_points: int = 16,
        fps: float = 100.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_cond = d_cond
        self.d_cfc = d_cfc
        self.max_keycount = max_keycount
        self.lookahead_offsets = lookahead_offsets if lookahead_offsets is not None else [0, 5, 15, 40]
        self.beat_lookahead_offsets = list(beat_lookahead_offsets) if beat_lookahead_offsets else []
        self.use_continuous_time = bool(use_continuous_time)
        self.timing_head_type = str(timing_head_type or "hawkes").strip().lower()
        self.use_section_heads = bool(use_section_heads)
        self.use_physiological_state = bool(use_physiological_state)
        self.use_anticipatory_cond = bool(use_anticipatory_cond)
        self.use_action_aware_motif = bool(use_action_aware_motif)
        self.fps = float(fps)

        n_look = len(self.lookahead_offsets) + len(self.beat_lookahead_offsets)
        self.audio_ctx_proj = nn.Sequential(
            nn.Linear(d_model * n_look, d_cfc),
            nn.SiLU(),
            nn.Linear(d_cfc, d_cfc),
        )
        self.prev_lane_emb = nn.Embedding(NUM_STATES, 16)
        self.prev_pattern_proj = nn.Linear(max_keycount * 16, 64)
        self.ln_state_proj = nn.Linear(max_keycount * 2, 32)
        self.dt_beat_proj = nn.Sequential(nn.Linear(1, 32), nn.SiLU())
        if self.use_section_heads:
            self.section_ctx_proj = nn.Linear(2, 32)
        if self.use_physiological_state:
            self.phys_in_dim = physiological_feat_dim(max_keycount)
            self.phys_proj = nn.Sequential(nn.Linear(self.phys_in_dim, 64), nn.SiLU())
        if self.use_anticipatory_cond:
            self.anticipatory_proj = nn.Sequential(nn.Linear(d_cond * 2, d_cond), nn.SiLU())

        step_in_dim = (
            d_cfc
            + 64
            + 32
            + 32
            + d_cond
            + (32 if self.use_section_heads else 0)
            + (64 if self.use_physiological_state else 0)
            + (d_cond if self.use_anticipatory_cond else 0)
        )
        self.step_in_proj = nn.Sequential(
            nn.Linear(step_in_dim, d_cfc),
            RMSNorm(d_cfc),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.in_film = FiLM(d_cond, d_cfc)

        self.cfc_stack = nn.ModuleList(
            [
                CfC(
                    input_size=d_cfc,
                    units=d_cfc,
                    return_sequences=True,
                    batch_first=True,
                    mixed_memory=cfc_mixed_memory,
                )
                for _ in range(cfc_layers)
            ]
        )
        self.cfc_norms = nn.ModuleList([RMSNorm(d_cfc) for _ in range(cfc_layers)])
        self.event_gqa_blocks = nn.ModuleList(
            [
                CausalEventGQABlock(
                    d_model=d_cfc,
                    d_cond=d_cond,
                    n_heads=event_gqa_heads,
                    n_kv_heads=event_gqa_kv_heads,
                    dropout=dropout,
                )
                for _ in range(event_gqa_layers)
            ]
        )
        self._gqa_after_cfc: dict[int, list[int]] = {}
        if cfc_layers > 0 and event_gqa_layers > 0:
            for g in range(event_gqa_layers):
                if self.timing_head_type == "metrical":
                    # Interleave evenly across all CfC layers (e.g. v3 cfc=2, gqa=4 -> {0: [0, 1], 1: [2, 3]})
                    idx = max(0, min(cfc_layers - 1, (g * cfc_layers) // event_gqa_layers))
                else:
                    # Preserve v1/v2 checkpoint layout bit-identically
                    idx = max(0, min(cfc_layers - 1, ((g + 1) * cfc_layers) // (event_gqa_layers + 1) - 1))
                self._gqa_after_cfc.setdefault(idx, []).append(g)

        self.motif_attn = CausalMotifAttention(
            d_model=d_cfc,
            top_k=motif_top_k,
            min_gap=motif_min_gap,
            n_heads=motif_heads,
            dropout=dropout,
            use_action_aware=self.use_action_aware_motif,
            max_keycount=max_keycount,
            min_gap_sec=motif_min_gap_sec,
        )
        self.lane_head = IntraStepLaneARHead(
            d_hidden=d_cfc,
            max_keycount=max_keycount,
            d_lane_ar=d_lane_ar,
            use_phys=self.use_physiological_state,
        )
        if self.use_continuous_time:
            self.stem_focus_head = nn.Linear(d_cfc, 4)
            if self.timing_head_type == "metrical":
                self.metrical_head = LiquidMetricalTimeHead(
                    d_cfc=d_cfc,
                    d_model=d_model,
                    d_cond=d_cond,
                    max_keycount=max_keycount,
                    slot_dim=hawkes_dim,
                )
            else:
                self.hawkes_head = LiquidHawkesTimeHead(
                    d_cfc=d_cfc,
                    d_model=d_model,
                    d_cond=d_cond,
                    max_keycount=max_keycount,
                    hawkes_dim=hawkes_dim,
                    quad_points=hawkes_quad_points,
                )

    def _gather_audio_context(
        self,
        enc_out: torch.Tensor,
        frame_idx: torch.Tensor,
        event_time_sec: torch.Tensor | None = None,
        dt_sec: torch.Tensor | None = None,
        dt_beats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Gather multi-offset lookahead encoder states via exact integer (v1) or continuous interpolation (v2)."""
        _, t_len, dim = enc_out.shape
        gathered: list[torch.Tensor] = []

        if self.use_continuous_time or event_time_sec is not None or self.beat_lookahead_offsets:
            base_time_sec = (
                event_time_sec.float()
                if event_time_sec is not None
                else frame_idx.to(torch.float32) / self.fps
            )
            base_frames = base_time_sec * self.fps
            for off in self.lookahead_offsets:
                gathered.append(gather_continuous(enc_out, base_frames + float(off)))
            if self.beat_lookahead_offsets:
                if dt_sec is not None and dt_beats is not None:
                    sec_per_beat = (dt_sec.float() / dt_beats.float().clamp(min=1e-3)).clamp(0.15, 2.0)
                else:
                    sec_per_beat = torch.full_like(base_time_sec, 0.5)
                for b_off in self.beat_lookahead_offsets:
                    pos = (base_time_sec + float(b_off) * sec_per_beat) * self.fps
                    gathered.append(gather_continuous(enc_out, pos))
        else:
            for off in self.lookahead_offsets:
                idx = (frame_idx.long() + off).clamp(0, max(0, t_len - 1))
                feat = torch.gather(enc_out, dim=1, index=idx.unsqueeze(-1).expand(-1, -1, dim))
                gathered.append(feat)
        return self.audio_ctx_proj(torch.cat(gathered, dim=-1))

    def _pad_to_max_k(self, t: torch.Tensor, pad_val: float = 0.0) -> torch.Tensor:
        cur_k = t.shape[-1]
        if cur_k >= self.max_keycount:
            return t[..., : self.max_keycount]
        pad_shape = list(t.shape[:-1]) + [self.max_keycount - cur_k]
        pad = torch.full(pad_shape, pad_val, device=t.device, dtype=t.dtype)
        return torch.cat([t, pad], dim=-1)

    def _pad_phys_to_max_k(self, phys_feat: torch.Tensor) -> torch.Tensor:
        """Pad physiological feature vector from keycount K to `self.phys_in_dim`."""
        cur_d = phys_feat.shape[-1]
        if cur_d == self.phys_in_dim:
            return phys_feat
        if cur_d > self.phys_in_dim:
            return phys_feat[..., : self.phys_in_dim]
        pad = torch.zeros(
            *phys_feat.shape[:-1],
            self.phys_in_dim - cur_d,
            device=phys_feat.device,
            dtype=phys_feat.dtype,
        )
        return torch.cat([phys_feat, pad], dim=-1)

    def _gather_cond_at_events(
        self,
        cond_emb: torch.Tensor,
        t_sec: torch.Tensor,
        dt_sec: torch.Tensor | None,
        dt_beats: torch.Tensor | None,
        t_len_frames: int,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Resolve per-event condition `(B, N, d_cond)` and optional anticipatory `(t+2b, t+4b)`."""
        bsz, n_len = t_sec.shape
        if cond_emb.ndim == 2:
            cond_ev = cond_emb.unsqueeze(1).expand(bsz, n_len, -1)
            if not self.use_anticipatory_cond:
                return cond_ev, None
            return cond_ev, torch.cat([cond_ev, cond_ev], dim=-1)

        # Time-varying cond_emb: (B, L_cond, d_cond) anchored to exact 2.0s window centers (matching FiLM)
        l_cond = int(cond_emb.shape[1])
        if l_cond <= 1:
            cond_ev = cond_emb[:, :1].expand(bsz, n_len, -1)
            if not self.use_anticipatory_cond:
                return cond_ev, None
            return cond_ev, torch.cat([cond_ev, cond_ev], dim=-1)

        win_frames = max(1, int(round(2.0 * self.fps)))
        is_2s_grid = (l_cond == max(1, (t_len_frames + win_frames - 1) // win_frames)) and (t_len_frames > l_cond)
        max_pos = float(l_cond - 1)
        if is_2s_grid:
            def _to_pos(t_q: torch.Tensor) -> torch.Tensor:
                return ((t_q * self.fps) / float(win_frames) - 0.5).clamp(0.0, max_pos)
        else:
            ratio = float(l_cond) / float(max(1, t_len_frames))

            def _to_pos(t_q: torch.Tensor) -> torch.Tensor:
                return ((t_q * self.fps + 0.5) * ratio - 0.5).clamp(0.0, max_pos)

        pos0 = _to_pos(t_sec.float())
        cond_ev = gather_continuous(cond_emb, pos0)
        if not self.use_anticipatory_cond:
            return cond_ev, None

        if dt_sec is not None and dt_beats is not None:
            sec_per_beat = (dt_sec.float() / dt_beats.float().clamp(min=1e-3)).clamp(0.15, 2.0)
        else:
            sec_per_beat = torch.full_like(t_sec.float(), 0.5)
        pos2 = _to_pos(t_sec.float() + 2.0 * sec_per_beat)
        pos4 = _to_pos(t_sec.float() + 4.0 * sec_per_beat)
        c2 = gather_continuous(cond_emb, pos2)
        c4 = gather_continuous(cond_emb, pos4)
        return cond_ev, torch.cat([c2, c4], dim=-1)

    def _build_step_features(
        self,
        audio_ctx: torch.Tensor,
        prev_lanes: torch.Tensor,
        active_ln_mask: torch.Tensor,
        ln_held_sec: torch.Tensor,
        dt_beats: torch.Tensor,
        cond_ev: torch.Tensor,
        section_at_ev: torch.Tensor | None = None,
        phys_feat: torch.Tensor | None = None,
        anticipatory_cond: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, n_len, _ = audio_ctx.shape
        prev_pad = self._pad_to_max_k(prev_lanes, pad_val=STATE_EMPTY).long()
        prev_e = self.prev_pattern_proj(self.prev_lane_emb(prev_pad).reshape(bsz, n_len, -1))

        ln_pad = self._pad_to_max_k(active_ln_mask, pad_val=0.0).float()
        held_pad = self._pad_to_max_k(ln_held_sec, pad_val=0.0).float()
        ln_e = self.ln_state_proj(torch.cat([ln_pad, held_pad], dim=-1).to(audio_ctx.dtype))

        dt_b_e = self.dt_beat_proj(torch.log1p(dt_beats.clamp(min=0.0)).unsqueeze(-1).to(audio_ctx.dtype))
        cond_exp = cond_ev.to(audio_ctx.dtype)
        if cond_exp.ndim == 2:
            cond_exp = cond_exp.unsqueeze(1).expand(bsz, n_len, -1)

        parts = [audio_ctx, prev_e, ln_e, dt_b_e, cond_exp]
        if self.use_section_heads:
            if section_at_ev is None:
                sec_in = torch.zeros(bsz, n_len, 2, device=audio_ctx.device, dtype=audio_ctx.dtype)
            else:
                sec_in = section_at_ev.to(audio_ctx.dtype)
            parts.append(self.section_ctx_proj(sec_in))
        if self.use_physiological_state:
            if phys_feat is None:
                p_in = torch.zeros(bsz, n_len, self.phys_in_dim, device=audio_ctx.device, dtype=audio_ctx.dtype)
            else:
                p_in = self._pad_phys_to_max_k(phys_feat.to(audio_ctx.dtype))
            parts.append(self.phys_proj(p_in))
        if self.use_anticipatory_cond:
            if anticipatory_cond is None:
                ant_in = torch.cat([cond_exp, cond_exp], dim=-1)
            else:
                ant_in = anticipatory_cond.to(audio_ctx.dtype)
            parts.append(self.anticipatory_proj(ant_in))
        x = torch.cat(parts, dim=-1)
        return self.in_film(self.step_in_proj(x), cond_exp)

    def _layer_timespan(self, layer_idx: int, dt_sec: torch.Tensor, dt_beats: torch.Tensor) -> torch.Tensor:
        if self.use_continuous_time and layer_idx == 1:
            return dt_beats.clamp(min=1e-3, max=16.0).unsqueeze(-1).expand(-1, -1, self.d_cfc).float()
        return dt_sec.clamp(min=1e-3, max=4.0).unsqueeze(-1).expand(-1, -1, self.d_cfc).float()

    def _forward_teacher_forced(
        self,
        enc_out_dtype: torch.dtype,
        audio_ctx: torch.Tensor,
        cond_ev: torch.Tensor,
        keycount: torch.Tensor,
        dt_sec: torch.Tensor,
        dt_beats: torch.Tensor,
        prev_lanes: torch.Tensor,
        lane_states: torch.Tensor,
        active_ln_mask: torch.Tensor,
        ln_held_sec: torch.Tensor,
        event_mask: torch.Tensor | None = None,
        section_at_ev: torch.Tensor | None = None,
        phys_feat: torch.Tensor | None = None,
        anticipatory_cond: torch.Tensor | None = None,
        event_time_sec: torch.Tensor | None = None,
        return_hidden: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        h = self._build_step_features(
            audio_ctx=audio_ctx,
            prev_lanes=prev_lanes,
            active_ln_mask=active_ln_mask,
            ln_held_sec=ln_held_sec,
            dt_beats=dt_beats,
            cond_ev=cond_ev,
            section_at_ev=section_at_ev,
            phys_feat=phys_feat,
            anticipatory_cond=anticipatory_cond,
        )

        # Run CfC stack in float32 for numerical ODE-like stability under bf16 autocast
        h_cfc = h.float()
        for layer_idx, (cfc, norm) in enumerate(zip(self.cfc_stack, self.cfc_norms)):
            ts_f = self._layer_timespan(layer_idx, dt_sec, dt_beats)
            with torch.amp.autocast(device_type=h_cfc.device.type, enabled=False):
                if can_use_fast_cfc(cfc):
                    out, _ = fast_cfc_forward(cfc, h_cfc, timespans=ts_f)
                else:
                    out, _ = cfc(h_cfc, timespans=ts_f)
                h_cfc = norm(h_cfc + out)
            if layer_idx in self._gqa_after_cfc:
                h_gqa = h_cfc.to(enc_out_dtype)
                for g_idx in self._gqa_after_cfc[layer_idx]:
                    h_gqa = self.event_gqa_blocks[g_idx](h_gqa, cond_ev, event_mask=event_mask)
                h_cfc = h_gqa.float() if (layer_idx + 1) < len(self.cfc_stack) else h_gqa

        h_out = h_cfc.to(enc_out_dtype)
        # Strictly causal: motif_attn only attends to j <= i - min_gap (so lane_states[:, j] is strictly in the past)
        h_out = self.motif_attn(
            audio_ctx,
            h_out,
            event_mask=event_mask,
            past_actions=lane_states if self.use_action_aware_motif else None,
            event_time_sec=event_time_sec,
        )

        logits = self.lane_head.forward_train(
            hidden=h_out,
            lane_states=lane_states,
            active_ln_mask=active_ln_mask,
            ln_held_sec=ln_held_sec,
            keycount=keycount,
            phys_feat=phys_feat,
        )
        if return_hidden:
            return logits, h_out
        return logits

    def forward_train(
        self,
        enc_out: torch.Tensor,
        cond_emb: torch.Tensor,
        keycount: torch.Tensor,
        frame_idx: torch.Tensor,
        dt_sec: torch.Tensor,
        dt_beats: torch.Tensor,
        lane_states: torch.Tensor,
        active_ln_mask: torch.Tensor,
        ln_held_sec: torch.Tensor,
        event_mask: torch.Tensor | None = None,
        scheduled_sampling_prob: float = 0.0,
        event_time_sec: torch.Tensor | None = None,
        section_ctx: torch.Tensor | None = None,
        phys_feat: torch.Tensor | None = None,
        ss_logit_bias: torch.Tensor | None = None,
        return_aux: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Parallel teacher-forced forward pass (v1/v2 Hawkes & v3 Liquid Metrical Time Head)."""
        bsz, n_len, _ = lane_states.shape
        t_sec = event_time_sec if event_time_sec is not None else (frame_idx.to(torch.float32) / self.fps)
        cond_ev, ant_cond = self._gather_cond_at_events(
            cond_emb, t_sec, dt_sec=dt_sec, dt_beats=dt_beats, t_len_frames=enc_out.shape[1]
        )
        audio_ctx = self._gather_audio_context(
            enc_out,
            frame_idx,
            event_time_sec=event_time_sec,
            dt_sec=dt_sec,
            dt_beats=dt_beats,
        )
        section_at_ev = (
            gather_continuous(section_ctx, t_sec * self.fps)
            if (self.use_section_heads and section_ctx is not None)
            else None
        )

        prev_lanes = torch.zeros_like(lane_states)
        if n_len > 1:
            prev_lanes[:, 1:] = lane_states[:, :-1]

        if self.training and scheduled_sampling_prob > 0.0 and n_len > 1:
            with torch.no_grad():
                ss_logits = self._forward_teacher_forced(
                    enc_out_dtype=enc_out.dtype,
                    audio_ctx=audio_ctx,
                    cond_ev=cond_ev,
                    keycount=keycount,
                    dt_sec=dt_sec,
                    dt_beats=dt_beats,
                    prev_lanes=prev_lanes,
                    lane_states=lane_states,
                    active_ln_mask=active_ln_mask,
                    ln_held_sec=ln_held_sec,
                    event_mask=event_mask,
                    section_at_ev=section_at_ev,
                    phys_feat=phys_feat,
                    anticipatory_cond=ant_cond,
                    event_time_sec=t_sec,
                )
                if ss_logit_bias is not None:
                    ss_logits = ss_logits + ss_logit_bias.to(device=ss_logits.device, dtype=ss_logits.dtype)
                pred_lanes = apply_legality_mask(ss_logits, active_ln_mask).argmax(dim=-1)
            mix_mask = (torch.rand(bsz, n_len - 1, device=lane_states.device) < scheduled_sampling_prob).unsqueeze(-1)
            prev_lanes = prev_lanes.clone()
            prev_lanes[:, 1:] = torch.where(mix_mask, pred_lanes[:, :-1], lane_states[:, :-1])

        out = self._forward_teacher_forced(
            enc_out_dtype=enc_out.dtype,
            audio_ctx=audio_ctx,
            cond_ev=cond_ev,
            keycount=keycount,
            dt_sec=dt_sec,
            dt_beats=dt_beats,
            prev_lanes=prev_lanes,
            lane_states=lane_states,
            active_ln_mask=active_ln_mask,
            ln_held_sec=ln_held_sec,
            event_mask=event_mask,
            section_at_ev=section_at_ev,
            phys_feat=phys_feat,
            anticipatory_cond=ant_cond,
            event_time_sec=t_sec,
            return_hidden=return_aux,
        )
        if not return_aux:
            return out

        lane_logits, h_out = out
        aux: dict[str, torch.Tensor] = {}
        if self.use_continuous_time:
            stem_logits = self.stem_focus_head(h_out)
            stem_probs = F.softmax(stem_logits.float(), dim=-1)
            aux["stem_focus_logits"] = stem_logits
            if self.timing_head_type == "metrical":
                m_loss, m_acc = self.metrical_head.compute_loss(
                    h_out=h_out,
                    enc_out=enc_out,
                    event_time_sec=t_sec,
                    dt_sec=dt_sec,
                    dt_beats=dt_beats,
                    lane_states=lane_states,
                    active_ln_mask=active_ln_mask,
                    stem_probs=stem_probs,
                    cond_ev=cond_ev,
                    event_mask=event_mask,
                    fps=self.fps,
                )
                aux["metrical_time_loss"] = m_loss
                aux["metrical_slot_acc"] = m_acc
            else:
                # Backward-compatible v2 Hawkes expects 2D cond_emb (pool if 3D)
                cond_2d = cond_emb.mean(dim=1) if cond_emb.ndim == 3 else cond_emb
                tpp_nll = self.hawkes_head.compute_nll(
                    h_out=h_out,
                    enc_out=enc_out,
                    event_time_sec=t_sec,
                    lane_states=lane_states,
                    active_ln_mask=active_ln_mask,
                    stem_probs=stem_probs,
                    cond_emb=cond_2d,
                    event_mask=event_mask,
                    fps=self.fps,
                )
                aux["tpp_nll"] = tpp_nll
        return lane_logits, aux

    @torch.no_grad()
    def autoregressive_decode(
        self,
        enc_out: torch.Tensor,
        cond_emb: torch.Tensor,
        keycount: int,
        frame_idx: torch.Tensor,
        dt_sec: torch.Tensor,
        dt_beats: torch.Tensor,
        temperature: float = 0.9,
        enforce_non_empty: bool = True,
        logit_bias: torch.Tensor | None = None,
        event_time_sec: torch.Tensor | None = None,
        section_ctx: torch.Tensor | None = None,
        cfg_scale: float = 1.0,
        min_same_lane_gap_ms: float = 0.0,
        cond_emb_fn: Callable[[float], torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Step-by-step stateful CfC decoding over fixed event timestamps."""
        bsz, n_len = frame_idx.shape
        device = enc_out.device
        if n_len == 0:
            return (
                torch.zeros(bsz, 0, keycount, device=device, dtype=torch.long),
                torch.zeros(bsz, 0, keycount, device=device, dtype=torch.float32),
            )

        t_sec = event_time_sec if event_time_sec is not None else (frame_idx.to(torch.float32) / self.fps)
        t_sec_list = [float(v) for v in t_sec[0].detach().cpu().tolist()]
        audio_ctx_all = self._gather_audio_context(
            enc_out, frame_idx, event_time_sec=event_time_sec, dt_sec=dt_sec, dt_beats=dt_beats
        )
        section_at_ev = (
            gather_continuous(section_ctx, t_sec * self.fps)
            if (self.use_section_heads and section_ctx is not None)
            else None
        )
        prev_actions = torch.zeros(bsz, keycount, device=device, dtype=torch.long)
        active_ln = torch.zeros(bsz, keycount, device=device, dtype=torch.float32)
        ln_held = torch.zeros(bsz, keycount, device=device, dtype=torch.float32)
        last_hit_ms = [-1e9] * keycount
        phys_tracker = PhysiologicalStateTracker(keycount=keycount) if self.use_physiological_state else None

        hx_list: list[object | None] = [None] * len(self.cfc_stack)
        kv_caches: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(self.event_gqa_blocks)
        out_actions: list[torch.Tensor] = []
        out_masks: list[torch.Tensor] = []
        past_audio: list[torch.Tensor] = []
        past_hidden: list[torch.Tensor] = []
        past_actions_buf: list[torch.Tensor] = []
        past_times_buf: list[float] = []

        for i in range(n_len):
            t_cur_s = t_sec_list[i]
            t_cur_ms = t_cur_s * 1000.0
            if cond_emb_fn is not None:
                step_cond = cond_emb_fn(t_cur_s)
                ant_c = (
                    torch.cat([cond_emb_fn(t_cur_s + 1.0), cond_emb_fn(t_cur_s + 2.0)], dim=-1).unsqueeze(1)
                    if self.use_anticipatory_cond
                    else None
                )
            elif cond_emb.ndim == 3:
                t_one = torch.full((bsz, 1), t_cur_s, device=device, dtype=torch.float32)
                step_cond_3d, ant_c = self._gather_cond_at_events(
                    cond_emb, t_one, dt_sec=dt_sec[:, i : i + 1], dt_beats=dt_beats[:, i : i + 1], t_len_frames=enc_out.shape[1]
                )
                step_cond = step_cond_3d[:, 0, :]
            else:
                step_cond = cond_emb
                ant_c = torch.cat([step_cond, step_cond], dim=-1).unsqueeze(1) if self.use_anticipatory_cond else None

            phys_i_t: torch.Tensor | None = None
            if phys_tracker is not None:
                p_np = phys_tracker.observe(
                    t_cur_ms,
                    active_ln[0].detach().cpu().numpy(),
                    ln_held[0].detach().cpu().numpy(),
                )
                phys_i_t = torch.from_numpy(p_np).to(device=device, dtype=enc_out.dtype).unsqueeze(0).expand(bsz, -1)

            out_masks.append(active_ln.clone())
            audio_i = audio_ctx_all[:, i : i + 1, :]
            sec_i = section_at_ev[:, i : i + 1, :] if section_at_ev is not None else None
            step_in = self._build_step_features(
                audio_ctx=audio_i,
                prev_lanes=prev_actions.unsqueeze(1),
                active_ln_mask=active_ln.unsqueeze(1),
                ln_held_sec=ln_held.unsqueeze(1),
                dt_beats=dt_beats[:, i : i + 1],
                cond_ev=step_cond,
                section_at_ev=sec_i,
                phys_feat=phys_i_t.unsqueeze(1) if phys_i_t is not None else None,
                anticipatory_cond=ant_c,
            )

            h_cfc = step_in.float()
            for layer_idx, (cfc, norm) in enumerate(zip(self.cfc_stack, self.cfc_norms)):
                ts_f = self._layer_timespan(layer_idx, dt_sec[:, i : i + 1], dt_beats[:, i : i + 1])
                with torch.amp.autocast(device_type=h_cfc.device.type, enabled=False):
                    out_i, new_hx = cfc(h_cfc, hx=hx_list[layer_idx], timespans=ts_f)
                    hx_list[layer_idx] = new_hx
                    h_cfc = norm(h_cfc + out_i)
                if layer_idx in self._gqa_after_cfc:
                    h_gqa = h_cfc.to(enc_out.dtype)
                    for g_idx in self._gqa_after_cfc[layer_idx]:
                        h_gqa, kv_caches[g_idx] = self.event_gqa_blocks[g_idx].step(
                            h_gqa, step_cond, kv_caches[g_idx], pos_offset=i
                        )
                    h_cfc = h_gqa.float() if (layer_idx + 1) < len(self.cfc_stack) else h_gqa

            h_pre_motif = h_cfc.squeeze(1).to(enc_out.dtype)
            if past_audio:
                h_i = self.motif_attn.step(
                    audio_ctx_i=audio_i.squeeze(1),
                    hidden_i=h_pre_motif,
                    past_audio_ctx=torch.stack(past_audio, dim=1),
                    past_hidden=torch.stack(past_hidden, dim=1),
                    past_actions=torch.stack(past_actions_buf, dim=1) if (self.use_action_aware_motif and past_actions_buf) else None,
                    cur_time_sec=t_cur_s,
                    past_times_sec=torch.tensor(past_times_buf, device=device, dtype=torch.float32),
                )
            else:
                h_i = self.motif_attn.norm(h_pre_motif)

            blocked_mask = _build_blocked_hit_mask(
                t_cur_ms,
                last_hit_ms,
                active_ln[0],
                keycount,
                float(min_same_lane_gap_ms),
                enforce_non_empty,
                bsz,
                device,
            )
            actions_i = self.lane_head.sample_step(
                hidden_i=h_i,
                active_ln_i=active_ln,
                ln_held_i=ln_held,
                keycount=keycount,
                temperature=temperature,
                enforce_non_empty=enforce_non_empty,
                logit_bias=logit_bias,
                cfg_scale=cfg_scale,
                blocked_hit_mask=blocked_mask,
                phys_feat_i=phys_i_t,
            )
            act0 = actions_i[0].tolist()
            for l in range(keycount):
                if act0[l] in (STATE_TAP, STATE_LN_HEAD):
                    last_hit_ms[l] = t_cur_ms
            if phys_tracker is not None:
                phys_tracker.update(t_cur_ms, np.asarray(act0, dtype=np.int64))

            past_audio.append(audio_i.squeeze(1))
            past_hidden.append(h_pre_motif)
            past_actions_buf.append(actions_i)
            past_times_buf.append(t_cur_s)

            out_actions.append(actions_i)
            prev_actions = actions_i

            dt_next = dt_sec[:, i + 1] if (i + 1) < n_len else torch.full((bsz,), 0.1, device=device)
            active_ln, ln_held = step_ln_state(active_ln, ln_held, actions_i, dt_next)

        return torch.stack(out_actions, dim=1), torch.stack(out_masks, dim=1)

    @torch.no_grad()
    def autoregressive_decode_continuous(
        self,
        enc_out: torch.Tensor,
        cond_emb: torch.Tensor,
        keycount: int,
        t_start_sec: float,
        max_time_sec: float,
        beat_lengths_fn: object | None = None,
        beat_anchor_fn: object | None = None,
        section_ctx: torch.Tensor | None = None,
        temperature: float = 0.85,
        time_temperature: float = 0.5,
        cfg_scale: float = 1.5,
        style_cfg_scale: float = 1.0,
        enforce_non_empty: bool = False,
        logit_bias: torch.Tensor | None = None,
        max_events: int = 8000,
        min_event_gap_ms: float = 25.0,
        min_same_lane_gap_ms: float = 90.0,
        anti_bullet_mode: str = "adaptive",
        target_is_jack: bool = False,
        snap_divisor: int = 48,
        forbid_triplets: bool = False,
        max_chord_size: int | None = None,
        forbid_ln: bool = False,
        cond_emb_fn: Callable[[float], torch.Tensor] | None = None,
        stage_a_onset_sec: np.ndarray | None = None,
        redline_snap_fn: Callable[[float, float], float] | None = None,
        prefix_timestamps_ms: np.ndarray | torch.Tensor | None = None,
        prefix_lane_states: np.ndarray | torch.Tensor | None = None,
        inpaint_end_sec: float | None = None,
    ) -> dict[str, torch.Tensor]:
        """Jointly decode timestamps & 4K actions via Liquid Hawkes (v2) or 48-tick Liquid Metrical Time Head (v3).

        Supports:
          - Dual-Factor Guidance (`bsz=3`: Quality Autoguidance + Style CFG) as well as CFG/Autoguidance (`bsz=2`).
          - Exact 48-tick metrical slot masking (`snap_divisor`, `forbid_triplets`) preserving 1/6 & 1/12 subdivisions.
          - BPM & streak-aware adaptive anti-bullet guard (`anti_bullet_mode="adaptive"`).
          - Hard mapper constraints (`max_chord_size`, `forbid_ln`).
          - Causal prefix replay + bounded section inpainting (`prefix_timestamps_ms`, `prefix_lane_states`, `inpaint_end_sec`).
        """
        if not self.use_continuous_time:
            raise RuntimeError("autoregressive_decode_continuous requires use_continuous_time=True")

        bsz = enc_out.shape[0]
        device = enc_out.device
        use_guided = (bsz == 3) or (bsz == 2 and abs(float(cfg_scale) - 1.0) > 1e-4)
        use_metrical = self.timing_head_type == "metrical"

        allowed_slot_mask = (
            build_metrical_slot_mask(snap_divisor=snap_divisor, forbid_triplets=forbid_triplets).to(device=device)
            if use_metrical
            else None
        )
        phase_valid_mask = (
            build_metrical_phase_mask(snap_divisor=snap_divisor, forbid_triplets=forbid_triplets).to(device=device)
            if use_metrical
            else None
        )

        k_all_f32 = (
            self.metrical_head.k_proj(enc_out).float()
            if use_metrical
            else self.hawkes_head.k_proj(enc_out).float()
        )
        prev_actions = torch.zeros(bsz, keycount, device=device, dtype=torch.long)
        active_ln = torch.zeros(bsz, keycount, device=device, dtype=torch.float32)
        ln_held = torch.zeros(bsz, keycount, device=device, dtype=torch.float32)
        last_hit_ms = [-1e9] * keycount
        same_lane_streak = [0] * keycount
        phys_tracker = PhysiologicalStateTracker(keycount=keycount) if self.use_physiological_state else None

        hx_list: list[object | None] = [None] * len(self.cfc_stack)
        kv_caches: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(self.event_gqa_blocks)
        past_audio: list[torch.Tensor] = []
        past_hidden: list[torch.Tensor] = []
        past_actions_buf: list[torch.Tensor] = []
        past_times_buf: list[float] = []

        def _resolve_cond(t_s: float, dt_s_t: torch.Tensor, dt_b_t: torch.Tensor, bl_s: float) -> tuple[torch.Tensor, torch.Tensor | None]:
            if cond_emb_fn is not None:
                sc = cond_emb_fn(t_s)
                ac = (
                    torch.cat(
                        [cond_emb_fn(t_s + 2.0 * bl_s), cond_emb_fn(t_s + 4.0 * bl_s)],
                        dim=-1,
                    ).unsqueeze(1)
                    if self.use_anticipatory_cond
                    else None
                )
                return sc, ac
            if cond_emb.ndim == 3:
                t_one = torch.full((bsz, 1), t_s, device=device, dtype=torch.float32)
                sc_3d, ac = self._gather_cond_at_events(
                    cond_emb, t_one, dt_sec=dt_s_t, dt_beats=dt_b_t, t_len_frames=enc_out.shape[1]
                )
                return sc_3d[:, 0, :], ac
            sc = cond_emb
            ac = torch.cat([sc, sc], dim=-1).unsqueeze(1) if self.use_anticipatory_cond else None
            return sc, ac

        def _run_step_backbone(
            t_s: float,
            dt_s_val: float,
            bl_s: float,
            pos_idx: int,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
            dt_b_val = dt_s_val / bl_s
            t_cur_t = torch.full((bsz, 1), t_s, device=device, dtype=torch.float32)
            dt_sec_t = torch.full((bsz, 1), dt_s_val, device=device, dtype=torch.float32)
            dt_beats_t = torch.full((bsz, 1), dt_b_val, device=device, dtype=torch.float32)
            dummy_frame = (t_cur_t * self.fps).long()

            step_cond, ant_c = _resolve_cond(t_s, dt_sec_t, dt_beats_t, bl_s)

            t_cur_ms_loc = float(round(t_s * 1000.0))
            phys_i_t: torch.Tensor | None = None
            if phys_tracker is not None:
                p_np = phys_tracker.observe(
                    t_cur_ms_loc,
                    active_ln[0].detach().cpu().numpy(),
                    ln_held[0].detach().cpu().numpy(),
                )
                phys_i_t = torch.from_numpy(p_np).to(device=device, dtype=enc_out.dtype).unsqueeze(0).expand(bsz, -1)

            audio_i = self._gather_audio_context(
                enc_out, dummy_frame, event_time_sec=t_cur_t, dt_sec=dt_sec_t, dt_beats=dt_beats_t
            )
            sec_i = (
                gather_continuous(section_ctx, t_cur_t * self.fps)
                if (self.use_section_heads and section_ctx is not None)
                else None
            )
            step_in = self._build_step_features(
                audio_ctx=audio_i,
                prev_lanes=prev_actions.unsqueeze(1),
                active_ln_mask=active_ln.unsqueeze(1),
                ln_held_sec=ln_held.unsqueeze(1),
                dt_beats=dt_beats_t,
                cond_ev=step_cond,
                section_at_ev=sec_i,
                phys_feat=phys_i_t.unsqueeze(1) if phys_i_t is not None else None,
                anticipatory_cond=ant_c,
            )

            h_cfc = step_in.float()
            for layer_idx, (cfc, norm) in enumerate(zip(self.cfc_stack, self.cfc_norms)):
                ts_f = self._layer_timespan(layer_idx, dt_sec_t, dt_beats_t)
                with torch.amp.autocast(device_type=h_cfc.device.type, enabled=False):
                    out_i, new_hx = cfc(h_cfc, hx=hx_list[layer_idx], timespans=ts_f)
                    hx_list[layer_idx] = new_hx
                    h_cfc = norm(h_cfc + out_i)
                if layer_idx in self._gqa_after_cfc:
                    h_gqa = h_cfc.to(enc_out.dtype)
                    for g_idx in self._gqa_after_cfc[layer_idx]:
                        h_gqa, kv_caches[g_idx] = self.event_gqa_blocks[g_idx].step(
                            h_gqa, step_cond, kv_caches[g_idx], pos_offset=pos_idx
                        )
                    h_cfc = h_gqa.float() if (layer_idx + 1) < len(self.cfc_stack) else h_gqa

            h_pre_motif = h_cfc.squeeze(1).to(enc_out.dtype)
            if past_audio:
                h_i = self.motif_attn.step(
                    audio_ctx_i=audio_i.squeeze(1),
                    hidden_i=h_pre_motif,
                    past_audio_ctx=torch.stack(past_audio, dim=1),
                    past_hidden=torch.stack(past_hidden, dim=1),
                    past_actions=torch.stack(past_actions_buf, dim=1) if (self.use_action_aware_motif and past_actions_buf) else None,
                    cur_time_sec=t_s,
                    past_times_sec=torch.tensor(past_times_buf, device=device, dtype=torch.float32),
                )
            else:
                h_i = self.motif_attn.norm(h_pre_motif)
            return h_i, h_pre_motif, audio_i, step_cond, phys_i_t

        def _update_lane_streaks(act_list: list[int], t_ms_val: float, bl_s: float) -> None:
            rapid_thresh = max(135.0, bl_s * 300.0)
            for l in range(keycount):
                if act_list[l] in (STATE_TAP, STATE_LN_HEAD):
                    if (t_ms_val - last_hit_ms[l]) <= rapid_thresh:
                        same_lane_streak[l] += 1
                    else:
                        same_lane_streak[l] = 1
                    last_hit_ms[l] = t_ms_val

        # Optional causal prefix replay for seamless section inpainting
        pos_offset_base = 0
        t_prev = 0.0
        t_cur = max(0.0, float(t_start_sec))
        if prefix_timestamps_ms is not None and prefix_lane_states is not None:
            p_ts = (
                prefix_timestamps_ms.detach().cpu().numpy()
                if isinstance(prefix_timestamps_ms, torch.Tensor)
                else np.asarray(prefix_timestamps_ms)
            ).astype(np.float64).reshape(-1)
            p_ls = (
                prefix_lane_states.detach().cpu().numpy()
                if isinstance(prefix_lane_states, torch.Tensor)
                else np.asarray(prefix_lane_states)
            ).astype(np.int64)
            n_pre = int(min(p_ts.size, p_ls.shape[0] if p_ls.ndim >= 2 else 0))
            last_pre_h: torch.Tensor | None = None
            last_pre_act: torch.Tensor | None = None
            last_pre_cond: torch.Tensor | None = None
            last_pre_stem: torch.Tensor | None = None
            last_pre_bl = 0.5
            for p_idx in range(n_pre):
                t_p = max(0.0, float(p_ts[p_idx]) / 1000.0)
                bl_p = float(beat_lengths_fn(t_p)) if callable(beat_lengths_fn) else 0.5
                bl_p = max(0.15, min(2.0, bl_p))
                dt_p = max(0.005, min(2.0 if p_idx == 0 else 4.0, t_p - t_prev))
                h_i, h_pre_motif, audio_i, step_cond, _ = _run_step_backbone(t_p, dt_p, bl_p, p_idx)
                act_row = torch.tensor(p_ls[p_idx, :keycount], device=device, dtype=torch.long)
                actions_p = act_row.unsqueeze(0).expand(bsz, -1)
                act0_p = act_row.tolist()
                _update_lane_streaks(act0_p, float(p_ts[p_idx]), bl_p)
                if phys_tracker is not None:
                    phys_tracker.update(float(p_ts[p_idx]), np.asarray(act0_p, dtype=np.int64))
                past_audio.append(audio_i.squeeze(1))
                past_hidden.append(h_pre_motif)
                past_actions_buf.append(actions_p)
                past_times_buf.append(t_p)
                prev_actions = actions_p
                last_pre_h = h_i
                last_pre_act = actions_p
                last_pre_cond = step_cond
                last_pre_stem = F.softmax(self.stem_focus_head(h_i).float(), dim=-1)
                last_pre_bl = bl_p

                if p_idx + 1 < n_pre:
                    dt_next_p = max(0.005, min(4.0, (float(p_ts[p_idx + 1]) - float(p_ts[p_idx])) / 1000.0))
                    dt_next_t = torch.full((bsz,), dt_next_p, device=device, dtype=torch.float32)
                    active_ln, ln_held = step_ln_state(active_ln, ln_held, actions_p, dt_next_t)
                t_prev = t_p

            if n_pre > 0 and last_pre_h is not None and last_pre_act is not None and last_pre_cond is not None and last_pre_stem is not None:
                pos_offset_base = n_pre
                min_gap_s = max(0.005, float(min_event_gap_ms) / 1000.0)
                if use_metrical and (t_cur - t_prev) <= max(0.5, 1.5 * last_pre_bl):
                    cand_next = self.metrical_head.sample_next_time_sec(
                        h_i=last_pre_h,
                        cur_lanes_i=last_pre_act,
                        cur_active_ln_i=active_ln,
                        stem_probs_i=last_pre_stem,
                        cond_i=last_pre_cond,
                        k_all=k_all_f32,
                        t_cur_sec=t_prev,
                        beat_len_sec=last_pre_bl,
                        max_time_sec=min(max_time_sec, float(inpaint_end_sec)) if inpaint_end_sec is not None else max_time_sec,
                        fps=self.fps,
                        cfg_scale=cfg_scale,
                        style_cfg_scale=style_cfg_scale,
                        time_temperature=time_temperature,
                        min_step_sec=max(min_gap_s, max(0.005, t_cur - t_prev)),
                        stage_a_onset_sec=stage_a_onset_sec,
                        allowed_slot_mask=allowed_slot_mask,
                        song_end_sec=float(max_time_sec),
                        beat_anchor_sec=float(beat_anchor_fn(t_prev)) if callable(beat_anchor_fn) else None,
                        phase_valid_mask=phase_valid_mask,
                    )
                    if cand_next is not None and cand_next >= t_cur - 0.005:
                        t_cur = cand_next
                if t_cur <= t_prev + 0.005:
                    t_cur = t_prev + max(min_gap_s, last_pre_bl / 4.0)
                dt_bridge = torch.full((bsz,), max(0.005, min(4.0, t_cur - t_prev)), device=device, dtype=torch.float32)
                active_ln, ln_held = step_ln_state(active_ln, ln_held, last_pre_act, dt_bridge)

        eff_max_time = min(float(max_time_sec), float(inpaint_end_sec)) if inpaint_end_sec is not None else float(max_time_sec)

        out_ts_ms: list[int] = []
        out_actions: list[torch.Tensor] = []
        out_masks: list[torch.Tensor] = []
        out_stems: list[torch.Tensor] = []

        for step_idx in range(max_events):
            if t_cur >= eff_max_time - 1e-4:
                break

            beat_len_sec = float(beat_lengths_fn(t_cur)) if callable(beat_lengths_fn) else 0.5
            beat_len_sec = max(0.15, min(2.0, beat_len_sec))
            dt_sec_val = max(0.005, min(2.0 if (pos_offset_base + step_idx) == 0 else 4.0, t_cur - t_prev))

            h_i, h_pre_motif, audio_i, step_cond, phys_i_t = _run_step_backbone(
                t_cur, dt_sec_val, beat_len_sec, pos_offset_base + step_idx
            )

            t_cur_ms = float(round(t_cur * 1000.0))
            blocked_mask = _build_blocked_hit_mask(
                t_cur_ms,
                last_hit_ms,
                active_ln[0],
                keycount,
                float(min_same_lane_gap_ms),
                enforce_non_empty,
                bsz,
                device,
                anti_bullet_mode=anti_bullet_mode,
                beat_len_sec=beat_len_sec,
                same_lane_streak=same_lane_streak,
                target_is_jack=target_is_jack,
            )
            actions_i = self.lane_head.sample_step(
                hidden_i=h_i,
                active_ln_i=active_ln,
                ln_held_i=ln_held,
                keycount=keycount,
                temperature=temperature,
                enforce_non_empty=enforce_non_empty,
                logit_bias=logit_bias,
                cfg_scale=cfg_scale,
                style_cfg_scale=style_cfg_scale,
                blocked_hit_mask=blocked_mask,
                phys_feat_i=phys_i_t,
                max_chord_size=max_chord_size,
                forbid_ln=forbid_ln,
            )
            act0 = actions_i[0].tolist()
            _update_lane_streaks(act0, t_cur_ms, beat_len_sec)
            if phys_tracker is not None:
                phys_tracker.update(t_cur_ms, np.asarray(act0, dtype=np.int64))

            past_audio.append(audio_i.squeeze(1))
            past_hidden.append(h_pre_motif)
            past_actions_buf.append(actions_i)
            past_times_buf.append(t_cur)

            stem_probs_i = F.softmax(self.stem_focus_head(h_i).float(), dim=-1)
            stem_out_row = stem_probs_i[0]

            out_ts_ms.append(int(round(t_cur * 1000.0)))
            out_actions.append(actions_i[0])
            out_masks.append(active_ln[0].clone())
            out_stems.append(stem_out_row)
            prev_actions = actions_i[:1].expand(bsz, -1) if use_guided else actions_i

            # Adaptive minimum event step: preserve 1/6 & 1/8 subdivisions at high BPM and tight LN releases
            has_open_ln = bool(
                (active_ln[0] > 0.5).any().item()
                or any(a == STATE_LN_HEAD for a in act0)
            )
            base_min_s = max(0.005, float(min_event_gap_ms) / 1000.0)
            if use_metrical:
                beat_floor = beat_len_sec / 16.0 if min_event_gap_ms > 0 else 0.005
                step_min_sec = min(base_min_s, max(0.015, beat_floor)) if has_open_ln else max(base_min_s, beat_floor)
            else:
                step_min_sec = max(base_min_s, beat_len_sec / 12.0 if min_event_gap_ms > 0 else 0.005)

            if use_metrical:
                t_next = self.metrical_head.sample_next_time_sec(
                    h_i=h_i,
                    cur_lanes_i=actions_i,
                    cur_active_ln_i=active_ln,
                    stem_probs_i=stem_probs_i,
                    cond_i=step_cond,
                    k_all=k_all_f32,
                    t_cur_sec=t_cur,
                    beat_len_sec=beat_len_sec,
                    max_time_sec=eff_max_time,
                    fps=self.fps,
                    cfg_scale=cfg_scale,
                    style_cfg_scale=style_cfg_scale,
                    time_temperature=time_temperature,
                    min_step_sec=step_min_sec,
                    stage_a_onset_sec=stage_a_onset_sec,
                    allowed_slot_mask=allowed_slot_mask,
                    song_end_sec=float(max_time_sec),
                    beat_anchor_sec=float(beat_anchor_fn(t_cur)) if callable(beat_anchor_fn) else None,
                    phase_valid_mask=phase_valid_mask,
                )
            else:
                t_next = self.hawkes_head.sample_next_time_sec(
                    h_i=h_i,
                    cur_lanes_i=actions_i,
                    cur_active_ln_i=active_ln,
                    stem_probs_i=stem_probs_i,
                    cond_emb=step_cond,
                    k_all_f32=k_all_f32,
                    t_cur_sec=t_cur,
                    max_time_sec=eff_max_time,
                    fps=self.fps,
                    cfg_scale=cfg_scale,
                    time_temperature=time_temperature,
                    min_step_sec=step_min_sec,
                )
            if t_next is None:
                break
            if redline_snap_fn is not None:
                t_next = float(redline_snap_fn(t_cur, t_next))
                if t_next <= t_cur + 0.004 or t_next >= eff_max_time:
                    break

            dt_next_t = torch.full((bsz,), max(0.005, min(4.0, t_next - t_cur)), device=device, dtype=torch.float32)
            active_ln, ln_held = step_ln_state(active_ln, ln_held, actions_i, dt_next_t)
            t_prev = t_cur
            t_cur = t_next

        # Close any still-open LNs cleanly at/before the generation end boundary (inpaint_end_sec or max_time_sec)
        # without overflowing past end_ms or creating <60ms micro-LN boundary stubs.
        if out_ts_ms:
            end_bound_sec = float(inpaint_end_sec) if inpaint_end_sec is not None else float(max_time_sec)
            end_ms = int(round(end_bound_sec * 1000.0))
            pre_last_ln = out_masks[-1].to(device=device, dtype=torch.float32)
            last_act = out_actions[-1].clone()
            # If the final event sits within <60ms of end_ms and opens a brand-new LN, turn it into TAP
            if (end_ms - out_ts_ms[-1]) < 60:
                changed = False
                for k in range(keycount):
                    if float(pre_last_ln[k].item()) < 0.5 and int(last_act[k].item()) == STATE_LN_HEAD:
                        last_act[k] = STATE_TAP
                        changed = True
                if changed:
                    out_actions[-1] = last_act

            end_dt = max(0.01, min(0.25, max(0.01, float(end_ms - out_ts_ms[-1]) / 1000.0)))
            post_ln, _ = step_ln_state(
                pre_last_ln.unsqueeze(0),
                torch.zeros((1, keycount), device=device, dtype=torch.float32),
                last_act.unsqueeze(0),
                torch.full((1,), end_dt, device=device, dtype=torch.float32),
            )
            open_lanes = [k for k in range(keycount) if float(post_ln[0, k].item()) > 0.5]
            if open_lanes:
                if out_ts_ms[-1] < end_ms:
                    if inpaint_end_sec is not None:
                        close_t_ms = min(end_ms, max(out_ts_ms[-1] + 20, end_ms - 10))
                    else:
                        # Cap full-song trailing LN closure to <=250ms past the last event so early EOS
                        # before a silent outro does not create an artificially stretched LN.
                        close_t_ms = min(end_ms, max(out_ts_ms[-1] + 20, min(end_ms - 10, out_ts_ms[-1] + 250)))
                    tail_row = torch.zeros(keycount, device=device, dtype=torch.long)
                    for k in open_lanes:
                        tail_row[k] = STATE_LN_TAIL
                    out_ts_ms.append(close_t_ms)
                    out_actions.append(tail_row)
                    out_masks.append(post_ln[0].clone())
                    out_stems.append(out_stems[-1])
                else:
                    # Final event sits at/beyond end_ms: close already-held LNs in place (strictly <= end_ms)
                    for k in open_lanes:
                        if float(pre_last_ln[k].item()) > 0.5 and int(last_act[k].item()) == STATE_EMPTY:
                            last_act[k] = STATE_LN_TAIL
                    out_actions[-1] = last_act

        if not out_ts_ms:
            return {
                "timestamps_ms": torch.zeros(0, dtype=torch.int32),
                "lane_states": torch.zeros(0, keycount, dtype=torch.long),
                "active_ln_mask": torch.zeros(0, keycount, dtype=torch.float32),
                "stem_focus": torch.zeros(0, 4, dtype=torch.float32),
            }
        return {
            "timestamps_ms": torch.tensor(out_ts_ms, dtype=torch.int32),
            "lane_states": torch.stack(out_actions, dim=0).cpu(),
            "active_ln_mask": torch.stack(out_masks, dim=0).cpu(),
            "stem_focus": torch.stack(out_stems, dim=0).cpu(),
        }
