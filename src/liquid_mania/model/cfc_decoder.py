"""Stage B Event-Driven CfC Decoder, Causal Motif Retrieval, and Column-AR Head."""

from __future__ import annotations

import math
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from ncps.torch import CfC

from ..protocol.schema import NUM_STATES, STATE_EMPTY, STATE_LN_HEAD, STATE_LN_TAIL, STATE_TAP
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
    """Multi-head causal retrieval of Top-k acoustically similar past events (j <= i - min_gap)."""

    def __init__(
        self,
        d_model: int,
        top_k: int = 8,
        min_gap: int = 16,
        n_heads: int = 4,
        dropout: float = 0.1,
        q_chunk_size: int = 128,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.top_k = top_k
        self.min_gap = min_gap
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_chunk_size = max(1, int(q_chunk_size))
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm = RMSNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        audio_ctx: torch.Tensor,
        hidden: torch.Tensor,
        event_mask: torch.Tensor | None = None,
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
        v = self.v_proj(hidden).view(bsz, n_len, self.n_heads, self.head_dim).transpose(1, 2)  # (B, H, N, Dh)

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
        v_past = self.v_proj(past_hidden[:, :usable]).view(bsz, usable, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k_past.transpose(-2, -1)).squeeze(2) * math.sqrt(self.head_dim) * 0.25  # (B, H, U)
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


class IntraStepLaneARHead(nn.Module):
    """Arbitrary-keycount intra-step column-autoregressive output head with state-machine masking."""

    def __init__(self, d_hidden: int, max_keycount: int = 10, d_lane_ar: int = 64) -> None:
        super().__init__()
        self.max_keycount = max_keycount
        self.d_lane_ar = d_lane_ar
        self.init_proj = nn.Linear(d_hidden, d_lane_ar)
        self.lane_id_emb = nn.Embedding(max_keycount, d_lane_ar)
        self.rel_pos_proj = nn.Linear(1, d_lane_ar)
        self.action_emb = nn.Embedding(NUM_STATES + 1, d_lane_ar)  # +1 for BOS token (index 4)
        self.bos_token = NUM_STATES
        self.gru_cell = nn.GRUCell(d_lane_ar * 2 + 2, d_lane_ar)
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
    ) -> torch.Tensor:
        """Teacher-forced intra-step column AR over K_max lanes.

        Args:
            hidden: (B, N, D_hidden)
            lane_states: (B, N, K_max)
            active_ln_mask: (B, N, K_max)
            ln_held_sec: (B, N, K_max)
            keycount: (B,)
        Returns:
            logits: (B, N, K_max, 4)
        """
        bsz, n_len, max_k = lane_states.shape
        h_lane = torch.tanh(self.init_proj(hidden)).reshape(bsz * n_len, self.d_lane_ar)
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

            gru_in = torch.cat([pos_bn, act_e, ln_feat], dim=-1)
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
        blocked_hit_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Autoregressively sample legal lane actions for all K lanes at one event step.

        When cfg_scale != 1.0 and hidden_i.shape[0] == 2 (row 0 = cond, row 1 = uncond),
        logits are blended via uncond + cfg_scale * (cond - uncond) and the sampled
        action is broadcast to both rows so paired CFG states remain synchronized.
        """
        bsz = hidden_i.shape[0]
        use_cfg = bsz == 2 and abs(float(cfg_scale) - 1.0) > 1e-4
        h_lane = torch.tanh(self.init_proj(hidden_i))
        k_tensor = torch.full((bsz,), keycount, device=hidden_i.device, dtype=torch.long)

        chosen_list: list[torch.Tensor] = []
        masked_logits_list: list[torch.Tensor] = []
        prev_act = torch.full((bsz,), self.bos_token, device=hidden_i.device, dtype=torch.long)
        bias_t = logit_bias.to(device=hidden_i.device, dtype=hidden_i.dtype) if logit_bias is not None else None
        neg_val = -1e4 if hidden_i.dtype == torch.float16 else -1e9

        for k in range(keycount):
            pos_b = self._lane_pos_feat(k, k_tensor, hidden_i.device, hidden_i.dtype)
            act_e = self.action_emb(prev_act)
            ln_feat = torch.stack([active_ln_i[:, k], ln_held_i[:, k]], dim=-1).to(hidden_i.dtype)
            h_lane = self.gru_cell(torch.cat([pos_b, act_e, ln_feat], dim=-1), h_lane)

            raw_logits = self.out_proj(h_lane)  # (B, 4)
            if bias_t is not None:
                raw_logits = raw_logits + bias_t
            masked_logits = apply_legality_mask(raw_logits, active_ln_i[:, k])
            if use_cfg:
                eff_logits = masked_logits[1:2] + float(cfg_scale) * (masked_logits[0:1] - masked_logits[1:2])
                eff_logits = apply_legality_mask(eff_logits, active_ln_i[0:1, k])
            else:
                eff_logits = masked_logits

            if blocked_hit_mask is not None:
                eff_rows = 1 if use_cfg else bsz
                blk_k = blocked_hit_mask[:eff_rows, k] & (active_ln_i[:eff_rows, k] < 0.5)
                if bool(blk_k.any().item()):
                    eff_logits = eff_logits.clone()
                    eff_logits[blk_k, STATE_TAP] = neg_val
                    eff_logits[blk_k, STATE_LN_HEAD] = neg_val

            masked_logits_list.append(eff_logits)

            if temperature <= 0.0:
                act_k = eff_logits.argmax(dim=-1)
            else:
                probs = F.softmax(eff_logits.float() / temperature, dim=-1)
                act_k = torch.multinomial(probs, num_samples=1).squeeze(-1)

            if use_cfg:
                act_k = act_k.expand(2)
            chosen_list.append(act_k)
            prev_act = act_k

        actions = torch.stack(chosen_list, dim=-1)  # (B, K)
        if enforce_non_empty:
            eff_b = 1 if use_cfg else bsz
            check_actions = actions[:eff_b]
            all_empty = (check_actions == STATE_EMPTY).all(dim=-1)
            if all_empty.any():
                stacked = torch.stack(masked_logits_list, dim=1)  # (eff_b, K, 4)
                non_empty_scores = stacked[:, :, 1:]  # (eff_b, K, 3)
                for b in range(eff_b):
                    if all_empty[b]:
                        best_flat = int(non_empty_scores[b].reshape(-1).argmax().item())
                        best_k = best_flat // 3
                        best_act = (best_flat % 3) + 1
                        actions[b, best_k] = best_act
                        if use_cfg:
                            actions[1, best_k] = best_act
        return actions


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
) -> torch.Tensor | None:
    if min_same_lane_gap_ms <= 0.0:
        return None
    blocked = [(t_ms - last_hit_ms[l]) < min_same_lane_gap_ms for l in range(keycount)]
    if not any(blocked):
        return None
    if enforce_non_empty and all(blocked) and not bool((active_ln_row > 0.5).any().item()):
        oldest_l = min(range(keycount), key=lambda idx: last_hit_ms[idx])
        blocked[oldest_l] = False
    return torch.tensor(blocked, device=device, dtype=torch.bool).unsqueeze(0).expand(bsz, -1)


class EventCfCDecoder(nn.Module):
    """Event-driven Closed-form Continuous-time (CfC) decoder with dual timescales and optional Liquid Hawkes timing."""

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
        motif_heads: int = 4,
        d_lane_ar: int = 64,
        dropout: float = 0.1,
        use_continuous_time: bool = False,
        use_section_heads: bool = False,
        hawkes_dim: int = 64,
        hawkes_quad_points: int = 16,
        fps: float = 100.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_cfc = d_cfc
        self.max_keycount = max_keycount
        self.lookahead_offsets = lookahead_offsets if lookahead_offsets is not None else [0, 5, 15, 40]
        self.beat_lookahead_offsets = list(beat_lookahead_offsets) if beat_lookahead_offsets else []
        self.use_continuous_time = bool(use_continuous_time)
        self.use_section_heads = bool(use_section_heads)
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

        step_in_dim = d_cfc + 64 + 32 + 32 + d_cond + (32 if self.use_section_heads else 0)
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
                idx = max(0, min(cfc_layers - 1, ((g + 1) * cfc_layers) // (event_gqa_layers + 1) - 1))
                self._gqa_after_cfc.setdefault(idx, []).append(g)

        self.motif_attn = CausalMotifAttention(
            d_model=d_cfc,
            top_k=motif_top_k,
            min_gap=motif_min_gap,
            n_heads=motif_heads,
            dropout=dropout,
        )
        self.lane_head = IntraStepLaneARHead(
            d_hidden=d_cfc,
            max_keycount=max_keycount,
            d_lane_ar=d_lane_ar,
        )
        if self.use_continuous_time:
            self.stem_focus_head = nn.Linear(d_cfc, 4)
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

    def _build_step_features(
        self,
        audio_ctx: torch.Tensor,
        prev_lanes: torch.Tensor,
        active_ln_mask: torch.Tensor,
        ln_held_sec: torch.Tensor,
        dt_beats: torch.Tensor,
        cond_emb: torch.Tensor,
        section_at_ev: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, n_len, _ = audio_ctx.shape
        prev_pad = self._pad_to_max_k(prev_lanes, pad_val=STATE_EMPTY).long()
        prev_e = self.prev_pattern_proj(self.prev_lane_emb(prev_pad).reshape(bsz, n_len, -1))

        ln_pad = self._pad_to_max_k(active_ln_mask, pad_val=0.0).float()
        held_pad = self._pad_to_max_k(ln_held_sec, pad_val=0.0).float()
        ln_e = self.ln_state_proj(torch.cat([ln_pad, held_pad], dim=-1).to(audio_ctx.dtype))

        dt_b_e = self.dt_beat_proj(torch.log1p(dt_beats.clamp(min=0.0)).unsqueeze(-1).to(audio_ctx.dtype))
        cond_exp = cond_emb.unsqueeze(1).expand(bsz, n_len, -1).to(audio_ctx.dtype)

        parts = [audio_ctx, prev_e, ln_e, dt_b_e, cond_exp]
        if self.use_section_heads:
            if section_at_ev is None:
                sec_in = torch.zeros(bsz, n_len, 2, device=audio_ctx.device, dtype=audio_ctx.dtype)
            else:
                sec_in = section_at_ev.to(audio_ctx.dtype)
            parts.append(self.section_ctx_proj(sec_in))
        x = torch.cat(parts, dim=-1)
        return self.in_film(self.step_in_proj(x), cond_emb)

    def _layer_timespan(self, layer_idx: int, dt_sec: torch.Tensor, dt_beats: torch.Tensor) -> torch.Tensor:
        if self.use_continuous_time and layer_idx == 1:
            return dt_beats.clamp(min=1e-3, max=16.0).unsqueeze(-1).expand(-1, -1, self.d_cfc).float()
        return dt_sec.clamp(min=1e-3, max=4.0).unsqueeze(-1).expand(-1, -1, self.d_cfc).float()

    def _forward_teacher_forced(
        self,
        enc_out_dtype: torch.dtype,
        audio_ctx: torch.Tensor,
        cond_emb: torch.Tensor,
        keycount: torch.Tensor,
        dt_sec: torch.Tensor,
        dt_beats: torch.Tensor,
        prev_lanes: torch.Tensor,
        lane_states: torch.Tensor,
        active_ln_mask: torch.Tensor,
        ln_held_sec: torch.Tensor,
        event_mask: torch.Tensor | None = None,
        section_at_ev: torch.Tensor | None = None,
        return_hidden: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        h = self._build_step_features(
            audio_ctx=audio_ctx,
            prev_lanes=prev_lanes,
            active_ln_mask=active_ln_mask,
            ln_held_sec=ln_held_sec,
            dt_beats=dt_beats,
            cond_emb=cond_emb,
            section_at_ev=section_at_ev,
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
                    h_gqa = self.event_gqa_blocks[g_idx](h_gqa, cond_emb, event_mask=event_mask)
                h_cfc = h_gqa.float() if (layer_idx + 1) < len(self.cfc_stack) else h_gqa

        h_out = h_cfc.to(enc_out_dtype)
        h_out = self.motif_attn(audio_ctx, h_out, event_mask=event_mask)

        logits = self.lane_head.forward_train(
            hidden=h_out,
            lane_states=lane_states,
            active_ln_mask=active_ln_mask,
            ln_held_sec=ln_held_sec,
            keycount=keycount,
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
        ss_logit_bias: torch.Tensor | None = None,
        return_aux: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Parallel teacher-forced forward pass (with optional scheduled sampling and continuous TPP NLL)."""
        bsz, n_len, _ = lane_states.shape
        t_sec = event_time_sec if event_time_sec is not None else (frame_idx.to(torch.float32) / self.fps)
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
                    cond_emb=cond_emb,
                    keycount=keycount,
                    dt_sec=dt_sec,
                    dt_beats=dt_beats,
                    prev_lanes=prev_lanes,
                    lane_states=lane_states,
                    active_ln_mask=active_ln_mask,
                    ln_held_sec=ln_held_sec,
                    event_mask=event_mask,
                    section_at_ev=section_at_ev,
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
            cond_emb=cond_emb,
            keycount=keycount,
            dt_sec=dt_sec,
            dt_beats=dt_beats,
            prev_lanes=prev_lanes,
            lane_states=lane_states,
            active_ln_mask=active_ln_mask,
            ln_held_sec=ln_held_sec,
            event_mask=event_mask,
            section_at_ev=section_at_ev,
            return_hidden=return_aux,
        )
        if not return_aux:
            return out

        lane_logits, h_out = out
        aux: dict[str, torch.Tensor] = {}
        if self.use_continuous_time:
            stem_logits = self.stem_focus_head(h_out)
            stem_probs = F.softmax(stem_logits.float(), dim=-1)
            tpp_nll = self.hawkes_head.compute_nll(
                h_out=h_out,
                enc_out=enc_out,
                event_time_sec=t_sec,
                lane_states=lane_states,
                active_ln_mask=active_ln_mask,
                stem_probs=stem_probs,
                cond_emb=cond_emb,
                event_mask=event_mask,
                fps=self.fps,
            )
            aux["stem_focus_logits"] = stem_logits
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

        hx_list: list[object | None] = [None] * len(self.cfc_stack)
        kv_caches: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(self.event_gqa_blocks)
        out_actions: list[torch.Tensor] = []
        out_masks: list[torch.Tensor] = []
        past_audio: list[torch.Tensor] = []
        past_hidden: list[torch.Tensor] = []

        for i in range(n_len):
            t_cur_s = t_sec_list[i]
            t_cur_ms = t_cur_s * 1000.0
            step_cond = cond_emb_fn(t_cur_s) if cond_emb_fn is not None else cond_emb

            out_masks.append(active_ln.clone())
            audio_i = audio_ctx_all[:, i : i + 1, :]
            sec_i = section_at_ev[:, i : i + 1, :] if section_at_ev is not None else None
            step_in = self._build_step_features(
                audio_ctx=audio_i,
                prev_lanes=prev_actions.unsqueeze(1),
                active_ln_mask=active_ln.unsqueeze(1),
                ln_held_sec=ln_held.unsqueeze(1),
                dt_beats=dt_beats[:, i : i + 1],
                cond_emb=step_cond,
                section_at_ev=sec_i,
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
                )
            else:
                h_i = self.motif_attn.norm(h_pre_motif)

            past_audio.append(audio_i.squeeze(1))
            past_hidden.append(h_pre_motif)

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
            )
            act0 = actions_i[0].tolist()
            for l in range(keycount):
                if act0[l] in (STATE_TAP, STATE_LN_HEAD):
                    last_hit_ms[l] = t_cur_ms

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
        section_ctx: torch.Tensor | None = None,
        temperature: float = 0.85,
        time_temperature: float = 0.5,
        cfg_scale: float = 1.5,
        enforce_non_empty: bool = False,
        logit_bias: torch.Tensor | None = None,
        max_events: int = 8000,
        min_event_gap_ms: float = 45.0,
        min_same_lane_gap_ms: float = 0.0,
        cond_emb_fn: Callable[[float], torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Jointly decode continuous timestamps and 4K lane actions via Liquid Neural Hawkes sampling."""
        if not self.use_continuous_time:
            raise RuntimeError("autoregressive_decode_continuous requires use_continuous_time=True")

        bsz = enc_out.shape[0]
        device = enc_out.device
        use_cfg = bsz == 2 and abs(float(cfg_scale) - 1.0) > 1e-4

        k_all_f32 = self.hawkes_head.k_proj(enc_out).float()
        prev_actions = torch.zeros(bsz, keycount, device=device, dtype=torch.long)
        active_ln = torch.zeros(bsz, keycount, device=device, dtype=torch.float32)
        ln_held = torch.zeros(bsz, keycount, device=device, dtype=torch.float32)
        last_hit_ms = [-1e9] * keycount

        hx_list: list[object | None] = [None] * len(self.cfc_stack)
        kv_caches: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(self.event_gqa_blocks)
        past_audio: list[torch.Tensor] = []
        past_hidden: list[torch.Tensor] = []

        out_ts_ms: list[int] = []
        out_actions: list[torch.Tensor] = []
        out_masks: list[torch.Tensor] = []
        out_stems: list[torch.Tensor] = []

        t_cur = max(0.0, float(t_start_sec))
        t_prev = 0.0
        for step_idx in range(max_events):
            if t_cur >= max_time_sec:
                break

            step_cond = cond_emb_fn(t_cur) if cond_emb_fn is not None else cond_emb
            dt_sec_val = max(0.005, min(2.0 if step_idx == 0 else 4.0, t_cur - t_prev))
            beat_len_sec = float(beat_lengths_fn(t_cur)) if callable(beat_lengths_fn) else 0.5
            beat_len_sec = max(0.15, min(2.0, beat_len_sec))
            dt_beats_val = dt_sec_val / beat_len_sec

            t_cur_t = torch.full((bsz, 1), t_cur, device=device, dtype=torch.float32)
            dt_sec_t = torch.full((bsz, 1), dt_sec_val, device=device, dtype=torch.float32)
            dt_beats_t = torch.full((bsz, 1), dt_beats_val, device=device, dtype=torch.float32)
            dummy_frame = (t_cur_t * self.fps).long()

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
                cond_emb=step_cond,
                section_at_ev=sec_i,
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
                            h_gqa, step_cond, kv_caches[g_idx], pos_offset=step_idx
                        )
                    h_cfc = h_gqa.float() if (layer_idx + 1) < len(self.cfc_stack) else h_gqa

            h_pre_motif = h_cfc.squeeze(1).to(enc_out.dtype)
            if past_audio:
                h_i = self.motif_attn.step(
                    audio_ctx_i=audio_i.squeeze(1),
                    hidden_i=h_pre_motif,
                    past_audio_ctx=torch.stack(past_audio, dim=1),
                    past_hidden=torch.stack(past_hidden, dim=1),
                )
            else:
                h_i = self.motif_attn.norm(h_pre_motif)

            past_audio.append(audio_i.squeeze(1))
            past_hidden.append(h_pre_motif)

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
            )
            act0 = actions_i[0].tolist()
            for l in range(keycount):
                if act0[l] in (STATE_TAP, STATE_LN_HEAD):
                    last_hit_ms[l] = t_cur_ms

            stem_probs_i = F.softmax(self.stem_focus_head(h_i).float(), dim=-1)
            stem_out_row = stem_probs_i[0]

            out_ts_ms.append(int(round(t_cur * 1000.0)))
            out_actions.append(actions_i[0])
            out_masks.append(active_ln[0].clone())
            out_stems.append(stem_out_row)
            prev_actions = actions_i[:1].expand(bsz, -1) if use_cfg else actions_i

            step_min_sec = max(0.005, float(min_event_gap_ms) / 1000.0, beat_len_sec / 12.0 if min_event_gap_ms > 0 else 0.005)
            t_next = self.hawkes_head.sample_next_time_sec(
                h_i=h_i,
                cur_lanes_i=actions_i,
                cur_active_ln_i=active_ln,
                stem_probs_i=stem_probs_i,
                cond_emb=step_cond,
                k_all_f32=k_all_f32,
                t_cur_sec=t_cur,
                max_time_sec=max_time_sec,
                fps=self.fps,
                cfg_scale=cfg_scale,
                time_temperature=time_temperature,
                min_step_sec=step_min_sec,
            )
            if t_next is None:
                break

            dt_next_t = torch.full((bsz,), max(0.005, min(4.0, t_next - t_cur)), device=device, dtype=torch.float32)
            active_ln, ln_held = step_ln_state(active_ln, ln_held, actions_i, dt_next_t)
            t_prev = t_cur
            t_cur = t_next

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
