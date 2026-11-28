"""Stage B Event-Driven CfC Decoder, Causal Motif Retrieval, and Column-AR Head."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from ncps.torch import CfC

from ..protocol.schema import NUM_STATES, STATE_EMPTY
from ..protocol.state_machine import apply_legality_mask, step_ln_state
from .conditioning import FiLM
from .encoder import RMSNorm, SwiGLU, _apply_rope
from .fast_cfc import can_use_fast_cfc, fast_cfc_forward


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
    ) -> torch.Tensor:
        """Autoregressively sample legal lane actions for all K lanes at one event step.

        Args:
            hidden_i: (B, D_hidden)
            active_ln_i: (B, K)
            ln_held_i: (B, K)
        Returns:
            actions_i: (B, K) int64
        """
        bsz = hidden_i.shape[0]
        h_lane = torch.tanh(self.init_proj(hidden_i))
        k_tensor = torch.full((bsz,), keycount, device=hidden_i.device, dtype=torch.long)

        chosen_list: list[torch.Tensor] = []
        masked_logits_list: list[torch.Tensor] = []
        prev_act = torch.full((bsz,), self.bos_token, device=hidden_i.device, dtype=torch.long)

        for k in range(keycount):
            pos_b = self._lane_pos_feat(k, k_tensor, hidden_i.device, hidden_i.dtype)
            act_e = self.action_emb(prev_act)
            ln_feat = torch.stack([active_ln_i[:, k], ln_held_i[:, k]], dim=-1).to(hidden_i.dtype)
            h_lane = self.gru_cell(torch.cat([pos_b, act_e, ln_feat], dim=-1), h_lane)

            raw_logits = self.out_proj(h_lane)  # (B, 4)
            masked_logits = apply_legality_mask(raw_logits, active_ln_i[:, k])
            masked_logits_list.append(masked_logits)

            if temperature <= 0.0:
                act_k = masked_logits.argmax(dim=-1)
            else:
                probs = F.softmax(masked_logits.float() / temperature, dim=-1)
                act_k = torch.multinomial(probs, num_samples=1).squeeze(-1)

            chosen_list.append(act_k)
            prev_act = act_k

        actions = torch.stack(chosen_list, dim=-1)  # (B, K)
        if enforce_non_empty:
            all_empty = (actions == STATE_EMPTY).all(dim=-1)
            if all_empty.any():
                # Pick highest-scoring legal non-empty (lane, action) for any empty step
                stacked = torch.stack(masked_logits_list, dim=1)  # (B, K, 4)
                non_empty_scores = stacked[:, :, 1:]  # (B, K, 3) for TAP, LN_HEAD, LN_TAIL
                for b in range(bsz):
                    if all_empty[b]:
                        best_flat = int(non_empty_scores[b].reshape(-1).argmax().item())
                        best_k = best_flat // 3
                        best_act = (best_flat % 3) + 1
                        actions[b, best_k] = best_act
        return actions


class EventCfCDecoder(nn.Module):
    """Event-driven Closed-form Continuous-time (CfC) decoder with explicit physical timespans."""

    def __init__(
        self,
        d_model: int = 256,
        d_cond: int = 128,
        d_cfc: int = 256,
        cfc_layers: int = 2,
        cfc_mixed_memory: bool = True,
        max_keycount: int = 10,
        lookahead_offsets: list[int] | None = None,
        event_gqa_layers: int = 1,
        event_gqa_heads: int = 8,
        event_gqa_kv_heads: int = 2,
        motif_top_k: int = 8,
        motif_min_gap: int = 16,
        motif_heads: int = 4,
        d_lane_ar: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_cfc = d_cfc
        self.max_keycount = max_keycount
        self.lookahead_offsets = lookahead_offsets or [0, 5, 15, 40]

        n_look = len(self.lookahead_offsets)
        self.audio_ctx_proj = nn.Sequential(
            nn.Linear(d_model * n_look, d_cfc),
            nn.SiLU(),
            nn.Linear(d_cfc, d_cfc),
        )
        self.prev_lane_emb = nn.Embedding(NUM_STATES, 16)
        self.prev_pattern_proj = nn.Linear(max_keycount * 16, 64)
        self.ln_state_proj = nn.Linear(max_keycount * 2, 32)
        self.dt_beat_proj = nn.Sequential(nn.Linear(1, 32), nn.SiLU())

        step_in_dim = d_cfc + 64 + 32 + 32 + d_cond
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

    def _gather_audio_context(self, enc_out: torch.Tensor, frame_idx: torch.Tensor) -> torch.Tensor:
        """Gather multi-offset lookahead encoder states for event frame indices (B, N)."""
        bsz, t_len, dim = enc_out.shape
        gathered: list[torch.Tensor] = []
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
    ) -> torch.Tensor:
        bsz, n_len, _ = audio_ctx.shape
        prev_pad = self._pad_to_max_k(prev_lanes, pad_val=STATE_EMPTY).long()
        prev_e = self.prev_pattern_proj(self.prev_lane_emb(prev_pad).reshape(bsz, n_len, -1))

        ln_pad = self._pad_to_max_k(active_ln_mask, pad_val=0.0).float()
        held_pad = self._pad_to_max_k(ln_held_sec, pad_val=0.0).float()
        ln_e = self.ln_state_proj(torch.cat([ln_pad, held_pad], dim=-1).to(audio_ctx.dtype))

        dt_b_e = self.dt_beat_proj(torch.log1p(dt_beats.clamp(min=0.0)).unsqueeze(-1).to(audio_ctx.dtype))
        cond_exp = cond_emb.unsqueeze(1).expand(bsz, n_len, -1).to(audio_ctx.dtype)

        x = torch.cat([audio_ctx, prev_e, ln_e, dt_b_e, cond_exp], dim=-1)
        return self.in_film(self.step_in_proj(x), cond_emb)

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
    ) -> torch.Tensor:
        h = self._build_step_features(
            audio_ctx=audio_ctx,
            prev_lanes=prev_lanes,
            active_ln_mask=active_ln_mask,
            ln_held_sec=ln_held_sec,
            dt_beats=dt_beats,
            cond_emb=cond_emb,
        )

        # ncps==1.0.1 squeezes timespans[:, t], so expand to (B, N, d_cfc) to keep broadcasting safe for all B
        ts = dt_sec.clamp(min=1e-3, max=4.0).unsqueeze(-1).expand(-1, -1, self.d_cfc)
        # Run CfC stack in float32 for numerical ODE-like stability under bf16 autocast
        h_cfc = h.float()
        ts_f = ts.float()
        for layer_idx, (cfc, norm) in enumerate(zip(self.cfc_stack, self.cfc_norms)):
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

        return self.lane_head.forward_train(
            hidden=h_out,
            lane_states=lane_states,
            active_ln_mask=active_ln_mask,
            ln_held_sec=ln_held_sec,
            keycount=keycount,
        )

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
    ) -> torch.Tensor:
        """Parallel teacher-forced forward pass (with optional scheduled sampling) -> (B, N, K_max, 4)."""
        bsz, n_len, _ = lane_states.shape
        audio_ctx = self._gather_audio_context(enc_out, frame_idx)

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
                )
                pred_lanes = apply_legality_mask(ss_logits, active_ln_mask).argmax(dim=-1)
            mix_mask = (torch.rand(bsz, n_len - 1, device=lane_states.device) < scheduled_sampling_prob).unsqueeze(-1)
            prev_lanes = prev_lanes.clone()
            prev_lanes[:, 1:] = torch.where(mix_mask, pred_lanes[:, :-1], lane_states[:, :-1])

        return self._forward_teacher_forced(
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
        )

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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Step-by-step stateful CfC decoding guaranteeing 100% state-machine legality.

        Returns:
            lane_states: (B, N, K) int64
            active_ln_history: (B, N, K) float32
        """
        bsz, n_len = frame_idx.shape
        device = enc_out.device
        if n_len == 0:
            return (
                torch.zeros(bsz, 0, keycount, device=device, dtype=torch.long),
                torch.zeros(bsz, 0, keycount, device=device, dtype=torch.float32),
            )

        audio_ctx_all = self._gather_audio_context(enc_out, frame_idx)  # (B, N, d_cfc)
        prev_actions = torch.zeros(bsz, keycount, device=device, dtype=torch.long)
        active_ln = torch.zeros(bsz, keycount, device=device, dtype=torch.float32)
        ln_held = torch.zeros(bsz, keycount, device=device, dtype=torch.float32)

        hx_list: list[object | None] = [None] * len(self.cfc_stack)
        kv_caches: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(self.event_gqa_blocks)
        out_actions: list[torch.Tensor] = []
        out_masks: list[torch.Tensor] = []
        past_audio: list[torch.Tensor] = []
        past_hidden: list[torch.Tensor] = []

        for i in range(n_len):
            out_masks.append(active_ln.clone())
            audio_i = audio_ctx_all[:, i : i + 1, :]
            step_in = self._build_step_features(
                audio_ctx=audio_i,
                prev_lanes=prev_actions.unsqueeze(1),
                active_ln_mask=active_ln.unsqueeze(1),
                ln_held_sec=ln_held.unsqueeze(1),
                dt_beats=dt_beats[:, i : i + 1],
                cond_emb=cond_emb,
            )

            ts_i = dt_sec[:, i : i + 1].clamp(min=1e-3, max=4.0).unsqueeze(-1).expand(-1, 1, self.d_cfc)
            h_cfc = step_in.float()
            ts_f = ts_i.float()
            for layer_idx, (cfc, norm) in enumerate(zip(self.cfc_stack, self.cfc_norms)):
                with torch.amp.autocast(device_type=h_cfc.device.type, enabled=False):
                    out_i, new_hx = cfc(h_cfc, hx=hx_list[layer_idx], timespans=ts_f)
                    hx_list[layer_idx] = new_hx
                    h_cfc = norm(h_cfc + out_i)
                if layer_idx in self._gqa_after_cfc:
                    h_gqa = h_cfc.to(enc_out.dtype)
                    for g_idx in self._gqa_after_cfc[layer_idx]:
                        h_gqa, kv_caches[g_idx] = self.event_gqa_blocks[g_idx].step(
                            h_gqa, cond_emb, kv_caches[g_idx], pos_offset=i
                        )
                    h_cfc = h_gqa.float() if (layer_idx + 1) < len(self.cfc_stack) else h_gqa

            h_pre_motif = h_cfc.squeeze(1).to(enc_out.dtype)  # (B, d_cfc)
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

            actions_i = self.lane_head.sample_step(
                hidden_i=h_i,
                active_ln_i=active_ln,
                ln_held_i=ln_held,
                keycount=keycount,
                temperature=temperature,
                enforce_non_empty=enforce_non_empty,
            )
            out_actions.append(actions_i)
            prev_actions = actions_i

            dt_next = dt_sec[:, i + 1] if (i + 1) < n_len else torch.full((bsz,), 0.1, device=device)
            active_ln, ln_held = step_ln_state(active_ln, ln_held, actions_i, dt_next)

        return torch.stack(out_actions, dim=1), torch.stack(out_masks, dim=1)
