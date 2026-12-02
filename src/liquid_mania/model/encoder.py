"""Hybrid Liquid Audio Encoder: LFM2-style Gated Short Conv + 16x Downsampled Sparse RoPE-GQA."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from ncps.torch import CfC
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from .conditioning import FiLM
from .fast_cfc import can_use_fast_cfc, fast_cfc_forward


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(F, "rms_norm"):
            weight = self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)
            return F.rms_norm(x, (self.weight.shape[0],), weight, self.eps)
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * rms * self.weight


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int | None = None, dropout: float = 0.0) -> None:
        super().__init__()
        h = hidden_dim or int(dim * 8 / 3)
        self.w_gate_up = nn.Linear(dim, h * 2, bias=False)
        self.w_down = nn.Linear(h, dim, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(self.drop(F.silu(gate) * up))


def _apply_rope(q: torch.Tensor, k: torch.Tensor, pos_offset: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embeddings to q (B, Hq, L, Dh) and k (B, Hkv, L, Dh)."""
    seq_len = q.shape[-2]
    head_dim = q.shape[-1]
    half = head_dim // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=q.device, dtype=torch.float32) / max(1, half)))
    pos = torch.arange(pos_offset, pos_offset + seq_len, device=q.device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # (L, half)
    cos = freqs.cos().to(q.dtype)[None, None, :, :]
    sin = freqs.sin().to(q.dtype)[None, None, :, :]

    def rotate(t: torch.Tensor) -> torch.Tensor:
        t1 = t[..., :half]
        t2 = t[..., half : half * 2]
        rot = torch.cat([t1 * cos - t2 * sin, t1 * sin + t2 * cos], dim=-1)
        if head_dim > half * 2:
            rot = torch.cat([rot, t[..., half * 2 :]], dim=-1)
        return rot

    return rotate(q), rotate(k)


class GatedShortConvBlock(nn.Module):
    """LFM2-style bidirectional gated depthwise Conv1d + FiLM + SwiGLU block."""

    def __init__(
        self,
        d_model: int,
        d_cond: int,
        kernel_size: int = 5,
        dilation: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.film = FiLM(d_cond, d_model)
        self.in_proj = nn.Linear(d_model, d_model * 2, bias=False)
        self._needs_trim = kernel_size % 2 == 0
        padding = (kernel_size - 1) * dilation // 2
        self.dw_conv = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation,
            groups=d_model,
            bias=False,
        )
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        cond_emb: torch.Tensor,
        frame_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.film(self.norm1(x), cond_emb)
        gate, val = self.in_proj(h).chunk(2, dim=-1)
        gated = F.silu(gate) * val
        if frame_mask is not None:
            gated = gated * frame_mask.unsqueeze(-1).to(gated.dtype)
        conv_in = gated.transpose(1, 2)
        conv_out = self.dw_conv(conv_in).transpose(1, 2)
        if self._needs_trim and conv_out.shape[1] > x.shape[1]:
            conv_out = conv_out[:, : x.shape[1], :]
        x = x + self.drop(self.out_proj(conv_out))
        x = x + self.drop(self.mlp(self.norm2(x)))
        if frame_mask is not None:
            x = x * frame_mask.unsqueeze(-1).to(x.dtype)
        return x


class SparseGQABlock(nn.Module):
    """Bidirectional Grouped-Query Attention with RoPE on downsampled song-level tokens."""

    def __init__(
        self,
        d_model: int,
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
        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q, k = _apply_rope(q, k)
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        attn_mask = None
        if token_mask is not None:
            # token_mask: (B, L) -> (B, 1, 1, L) additive mask, safe when all false avoided
            key_valid = token_mask[:, None, None, :]
            attn_mask = torch.zeros(bsz, 1, 1, seq_len, device=x.device, dtype=x.dtype)
            mask_val = -1e4 if x.dtype == torch.float16 else -1e9
            attn_mask = attn_mask.masked_fill(~key_valid, mask_val)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.drop.p if self.training else 0.0,
            is_causal=False,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        x = x + self.drop(self.o_proj(attn_out))
        x = x + self.drop(self.mlp(self.norm2(x)))
        if token_mask is not None:
            x = x * token_mask.unsqueeze(-1).to(x.dtype)
        return x


class AcousticEnricher(nn.Module):
    """Parameter-free online +12D acoustic enricher for Pitch Relevance (PR) & 4-stem energy contrast.

    Derives 12 musicological channels directly from 128-dim or 192-dim 4-stem features
    with zero shard reprocessing:
      [0]  normalized spectral centroid (pitch height)
      [1]  first temporal derivative of spectral centroid (pitch contour -> PR)
      [2]  spectral spread / bandwidth
      [3]  total mel energy
      [4]  mel energy temporal derivative (rise/drop)
      [5]  chroma tonality / peak sharpness
      [6]  global onset flux mean
      [7]  global onset flux temporal derivative
      [8:12] normalized 4-stem energy ratios (drums, bass, vocals, other)
    """

    OUT_EXTRA_DIM: int = 12

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("mel_bins", torch.linspace(0.0, 1.0, 80, dtype=torch.float32), persistent=False)

    def forward(self, audio_feat: torch.Tensor) -> torch.Tensor:
        x = audio_feat.float()
        bsz, t_len, d_in = x.shape
        mel = x[..., : min(80, d_in)]
        # Shift mel to positive weights via softmax-like exp or rectified positive energy
        mel_w = F.softplus(mel)
        w_sum = mel_w.sum(dim=-1, keepdim=True).clamp(min=1e-4)
        p_mel = mel_w / w_sum
        bins = self.mel_bins[: mel.shape[-1]].to(device=x.device, dtype=torch.float32).view(1, 1, -1)

        centroid = (p_mel * bins).sum(dim=-1)  # (B, T) in [0, 1]
        d_cent = torch.zeros_like(centroid)
        if t_len > 1:
            d_cent[:, 1:] = (centroid[:, 1:] - centroid[:, :-1]).clamp(-1.0, 1.0) * 5.0

        spread = ((p_mel * ((bins - centroid.unsqueeze(-1)) ** 2)).sum(dim=-1).clamp(min=0.0)).sqrt()
        energy = mel.mean(dim=-1).clamp(-5.0, 5.0) * 0.25
        d_energy = torch.zeros_like(energy)
        if t_len > 1:
            d_energy[:, 1:] = (energy[:, 1:] - energy[:, :-1]).clamp(-2.0, 2.0)

        if d_in >= 104:
            chroma = F.softplus(x[..., 80:104])
            c_max = chroma.max(dim=-1).values
            c_mean = chroma.mean(dim=-1).clamp(min=1e-4)
            tonality = ((c_max / c_mean) - 1.0).clamp(0.0, 5.0) * 0.25
        else:
            tonality = torch.zeros_like(centroid)

        if d_in >= 128:
            flux = x[..., 104:128].mean(dim=-1).clamp(-5.0, 5.0) * 0.5
        else:
            flux = torch.zeros_like(centroid)
        d_flux = torch.zeros_like(flux)
        if t_len > 1:
            d_flux[:, 1:] = (flux[:, 1:] - flux[:, :-1]).clamp(-2.0, 2.0)

        if d_in >= 192:
            # 4 stems x 16 dims ([0:8] mel, [8:16] flux) starting at index 128
            s_e = torch.stack(
                [
                    F.softplus(x[..., 128:136]).mean(dim=-1),
                    F.softplus(x[..., 144:152]).mean(dim=-1),
                    F.softplus(x[..., 160:168]).mean(dim=-1),
                    F.softplus(x[..., 176:184]).mean(dim=-1),
                ],
                dim=-1,
            )
            stem_ratios = s_e / s_e.sum(dim=-1, keepdim=True).clamp(min=1e-4)
        else:
            stem_ratios = torch.full((bsz, t_len, 4), 0.25, device=x.device, dtype=torch.float32)

        extra = torch.cat(
            [
                torch.stack([centroid, d_cent, spread, energy, d_energy, tonality, flux, d_flux], dim=-1),
                stem_ratios,
            ],
            dim=-1,
        ).to(audio_feat.dtype)
        return torch.cat([audio_feat, extra], dim=-1)


class HybridLiquidEncoder(nn.Module):
    """Bidirectional LFM2-style Conv Backbone + optional Macro BiCfC + 16x Downsampled Sparse RoPE-GQA."""

    def __init__(
        self,
        audio_dim: int = 128,
        d_cond: int = 128,
        d_model: int = 256,
        n_conv_layers: int = 6,
        conv_dilations: list[int] | None = None,
        conv_kernel_size: int = 5,
        downsample_factor: int = 16,
        n_gqa_layers: int = 2,
        n_heads: int = 8,
        n_kv_heads: int = 2,
        dropout: float = 0.1,
        grad_checkpoint: bool = False,
        grad_checkpoint_layers: int | None = None,
        use_timing_input: bool = False,
        timing_in_dim: int = 3,
        use_acoustic_enricher: bool = False,
        encoder_bicfc: bool = False,
        encoder_macro_type: str = "gqa_only",
    ) -> None:
        super().__init__()
        self.downsample_factor = downsample_factor
        self.grad_checkpoint = bool(grad_checkpoint)
        self.grad_checkpoint_layers = grad_checkpoint_layers
        self.use_timing_input = bool(use_timing_input)
        self.timing_in_dim = int(timing_in_dim)
        self.use_acoustic_enricher = bool(use_acoustic_enricher)
        # Preserve backward compat: encoder_bicfc=True activates "bicfc" unless explicitly beat_bicfc
        macro_t = str(encoder_macro_type or "gqa_only").strip().lower()
        if encoder_bicfc and macro_t == "gqa_only":
            macro_t = "bicfc"
        self.encoder_macro_type = macro_t
        self.encoder_bicfc = macro_t in ("bicfc", "beat_bicfc")
        self._compiled_conv_blocks: Any = None
        dilations = conv_dilations or [2**i for i in range(n_conv_layers)]

        self.enricher = AcousticEnricher() if self.use_acoustic_enricher else None
        in_dim = (
            audio_dim
            + (AcousticEnricher.OUT_EXTRA_DIM if self.use_acoustic_enricher else 0)
            + (self.timing_in_dim if self.use_timing_input else 0)
        )
        self.stem_proj = nn.Linear(in_dim, d_model)
        self.stem_conv = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=d_model)
        self.stem_norm = RMSNorm(d_model)

        self.conv_blocks = nn.ModuleList(
            [
                GatedShortConvBlock(
                    d_model=d_model,
                    d_cond=d_cond,
                    kernel_size=conv_kernel_size,
                    dilation=dilations[i % len(dilations)],
                    dropout=dropout,
                )
                for i in range(n_conv_layers)
            ]
        )

        if self.encoder_bicfc:
            self.macro_cfc_fwd = CfC(
                input_size=d_model,
                units=d_model,
                return_sequences=True,
                batch_first=True,
                mixed_memory=True,
            )
            self.macro_cfc_bwd = CfC(
                input_size=d_model,
                units=d_model,
                return_sequences=True,
                batch_first=True,
                mixed_memory=True,
            )
            self.macro_cfc_proj = nn.Linear(d_model * 2, d_model)
            self.macro_cfc_norm = RMSNorm(d_model)
            self.macro_drop = nn.Dropout(dropout)

        self.gqa_blocks = nn.ModuleList(
            [
                SparseGQABlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    n_kv_heads=n_kv_heads,
                    dropout=dropout,
                )
                for _ in range(n_gqa_layers)
            ]
        )

        self.fusion_gate = nn.Linear(d_model * 2, d_model)
        self.out_norm = RMSNorm(d_model)

    def _forward_conv_blocks(
        self,
        local_feat: torch.Tensor,
        cond_emb: torch.Tensor,
        frame_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        use_ckpt = self.grad_checkpoint and self.training and torch.is_grad_enabled()
        ckpt_limit = (
            len(self.conv_blocks) if self.grad_checkpoint_layers is None else int(self.grad_checkpoint_layers)
        )
        for idx, block in enumerate(self.conv_blocks):
            if use_ckpt and idx < ckpt_limit:
                local_feat = grad_checkpoint(block, local_feat, cond_emb, frame_mask, use_reentrant=False)
            else:
                local_feat = block(local_feat, cond_emb, frame_mask)
        return local_feat

    def compile_conv_blocks(self, **compile_kwargs: Any) -> None:
        """Compile the full conv_blocks stack as one graph with checkpointing inside."""
        try:
            torch._dynamo.config.cache_size_limit = max(int(torch._dynamo.config.cache_size_limit), 64)
        except Exception:
            pass
        self._compiled_conv_blocks = torch.compile(self._forward_conv_blocks, **compile_kwargs)

    def _forward_macro_bicfc(
        self,
        global_feat: torch.Tensor,
        ds_mask: torch.Tensor | None,
        ds_timespan: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run bidirectional continuous-time CfC along the 16x macro sequence."""
        bsz, t_ds, d_model = global_feat.shape
        if t_ds == 0:
            return global_feat
        orig_dtype = global_feat.dtype
        if ds_timespan is not None:
            ts = ds_timespan.clamp(0.04, 2.0).unsqueeze(-1).expand(bsz, t_ds, d_model).float()
        else:
            step_sec = float(self.downsample_factor) / 100.0
            ts = torch.full((bsz, t_ds, d_model), step_sec, device=global_feat.device, dtype=torch.float32)

        def _run_cfc(mod: CfC, seq: torch.Tensor, ts_in: torch.Tensor) -> torch.Tensor:
            if can_use_fast_cfc(mod):
                out, _ = fast_cfc_forward(mod, seq, timespans=ts_in)
            else:
                out, _ = mod(seq, timespans=ts_in)
            return out

        h_f32 = global_feat.float()
        with torch.amp.autocast(device_type=h_f32.device.type, enabled=False):
            out_f = _run_cfc(self.macro_cfc_fwd, h_f32, ts)
            if ds_mask is None:
                rev_in = torch.flip(h_f32, dims=[1])
                ts_rev = torch.flip(ts, dims=[1])
                out_b = torch.flip(_run_cfc(self.macro_cfc_bwd, rev_in, ts_rev), dims=[1])
            else:
                lengths = ds_mask.long().sum(dim=1).clamp(min=1)
                pos = torch.arange(t_ds, device=h_f32.device).unsqueeze(0)
                rev_idx = (lengths.unsqueeze(1) - 1 - pos).clamp(min=0, max=t_ds - 1)
                valid = pos < lengths.unsqueeze(1)
                rev_exp = rev_idx.unsqueeze(-1).expand(-1, -1, d_model)
                rev_in = torch.gather(h_f32, 1, rev_exp) * valid.unsqueeze(-1).to(h_f32.dtype)
                ts_rev = torch.gather(ts, 1, rev_exp)
                out_b_rev = _run_cfc(self.macro_cfc_bwd, rev_in, ts_rev)
                out_b = torch.gather(out_b_rev, 1, rev_exp)
                out_b = out_b * ds_mask.unsqueeze(-1).to(out_b.dtype)

        fused = self.macro_cfc_proj(torch.cat([out_f.to(orig_dtype), out_b.to(orig_dtype)], dim=-1))
        out = self.macro_cfc_norm(global_feat + self.macro_drop(fused))
        if ds_mask is not None:
            out = out * ds_mask.unsqueeze(-1).to(orig_dtype)
        return out

    def forward(
        self,
        audio_feat: torch.Tensor,
        cond_emb: torch.Tensor,
        frame_mask: torch.Tensor | None = None,
        timing_in: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = audio_feat.shape
        x_audio = self.enricher(audio_feat) if self.enricher is not None else audio_feat
        if self.use_timing_input:
            t_dim = self.timing_in_dim
            if timing_in is None:
                t_feat = torch.zeros(bsz, seq_len, t_dim, device=audio_feat.device, dtype=audio_feat.dtype)
            else:
                t_raw = timing_in[:, :seq_len].to(device=audio_feat.device, dtype=audio_feat.dtype)
                if t_raw.shape[-1] == t_dim:
                    t_feat = t_raw
                elif t_raw.shape[-1] > t_dim:
                    t_feat = t_raw[..., :t_dim]
                else:
                    pad_t = torch.zeros(
                        bsz, seq_len, t_dim - t_raw.shape[-1], device=audio_feat.device, dtype=audio_feat.dtype
                    )
                    t_feat = torch.cat([t_raw, pad_t], dim=-1)
            proj_in = torch.cat([x_audio, t_feat], dim=-1)
        else:
            proj_in = x_audio

        x = self.stem_proj(proj_in)
        if frame_mask is not None:
            x = x * frame_mask.unsqueeze(-1).to(x.dtype)
        x = x + self.stem_conv(x.transpose(1, 2)).transpose(1, 2)
        x = self.stem_norm(x)
        if frame_mask is not None:
            x = x * frame_mask.unsqueeze(-1).to(x.dtype)

        if self._compiled_conv_blocks is not None:
            maybe_mark = getattr(torch._dynamo, "maybe_mark_dynamic", None)
            if maybe_mark is not None:
                try:
                    if bsz > 1:
                        maybe_mark(x, 0)
                        maybe_mark(cond_emb, 0)
                        if frame_mask is not None:
                            maybe_mark(frame_mask, 0)
                    if seq_len > 1:
                        maybe_mark(x, 1)
                        if frame_mask is not None:
                            maybe_mark(frame_mask, 1)
                    if cond_emb.ndim == 3 and cond_emb.shape[1] > 1:
                        maybe_mark(cond_emb, 1)
                except Exception:
                    pass
            local_feat = self._compiled_conv_blocks(x, cond_emb, frame_mask)
        else:
            local_feat = self._forward_conv_blocks(x, cond_emb, frame_mask)

        # Downsample for global structure BiCfC + GQA
        ds = self.downsample_factor
        if seq_len >= ds:
            pad_len = (ds - (seq_len % ds)) % ds
            pooled_in = F.pad(local_feat, (0, 0, 0, pad_len)) if pad_len > 0 else local_feat
            global_feat = F.avg_pool1d(pooled_in.transpose(1, 2), kernel_size=ds, stride=ds).transpose(1, 2)
            if frame_mask is not None:
                m_pad = F.pad(frame_mask.float(), (0, pad_len)) if pad_len > 0 else frame_mask.float()
                ds_mask = F.max_pool1d(m_pad.unsqueeze(1), kernel_size=ds, stride=ds).squeeze(1) > 0.5
            else:
                ds_mask = None
        else:
            global_feat = local_feat.mean(dim=1, keepdim=True)
            ds_mask = torch.ones(bsz, 1, device=audio_feat.device, dtype=torch.bool)

        if self.encoder_bicfc:
            ds_ts = None
            if self.encoder_macro_type == "beat_bicfc" and timing_in is not None and timing_in.shape[-1] >= 11:
                # Convert tempo channel timing_in[..., 10] = log(bpm/120) -> beats per 160ms macro token
                log_bpm_rel = timing_in[:, :seq_len, 10].float()
                bpm_cur = 120.0 * torch.exp(log_bpm_rel.clamp(-2.0, 2.0))
                beats_per_token = (float(ds) / 100.0) * (bpm_cur / 60.0)
                if seq_len >= ds:
                    if frame_mask is not None:
                        bpt_pad = F.pad(beats_per_token, (0, pad_len)) if pad_len > 0 else beats_per_token
                        m_f = F.pad(frame_mask.float(), (0, pad_len)) if pad_len > 0 else frame_mask.float()
                        bpt_sum = F.avg_pool1d((bpt_pad * m_f).unsqueeze(1), kernel_size=ds, stride=ds).squeeze(1)
                        m_avg = F.avg_pool1d(m_f.unsqueeze(1), kernel_size=ds, stride=ds).squeeze(1).clamp(min=1e-4)
                        ds_ts = bpt_sum / m_avg
                    else:
                        bpt_in = (
                            F.pad(beats_per_token.unsqueeze(1), (0, pad_len), mode="replicate")
                            if pad_len > 0
                            else beats_per_token.unsqueeze(1)
                        )
                        ds_ts = F.avg_pool1d(bpt_in, kernel_size=ds, stride=ds).squeeze(1)
                else:
                    ds_ts = beats_per_token.mean(dim=1, keepdim=True)
            global_feat = self._forward_macro_bicfc(global_feat, ds_mask, ds_timespan=ds_ts)

        for gqa in self.gqa_blocks:
            global_feat = gqa(global_feat, ds_mask)

        if seq_len >= ds:
            gf_up = global_feat
            if ds_mask is not None and gf_up.shape[1] > 1:
                # Replicate the last valid macro token into the first padded slot so linear upsampling
                # across the final half-stride (<=80ms) matches solo unpadded inference identically.
                prev_tok = torch.cat([gf_up[:, :1], gf_up[:, :-1]], dim=1)
                prev_valid = torch.cat(
                    [torch.zeros(bsz, 1, device=ds_mask.device, dtype=torch.bool), ds_mask[:, :-1]],
                    dim=1,
                )
                edge_pad = (~ds_mask) & prev_valid
                gf_up = torch.where(edge_pad.unsqueeze(-1), prev_tok, gf_up)
            upsampled = F.interpolate(
                gf_up.transpose(1, 2),
                size=gf_up.shape[1] * ds,
                mode="linear",
                align_corners=False,
            )[:, :, :seq_len].transpose(1, 2)
        else:
            upsampled = F.interpolate(
                global_feat.transpose(1, 2),
                size=seq_len,
                mode="linear",
                align_corners=False,
            ).transpose(1, 2)

        gate = torch.sigmoid(self.fusion_gate(torch.cat([local_feat, upsampled], dim=-1)))
        out = self.out_norm(local_feat + gate * upsampled)
        if frame_mask is not None:
            out = out * frame_mask.unsqueeze(-1).to(out.dtype)
        return out
