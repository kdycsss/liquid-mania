"""Main HybridLiquidManiaNet model combining Stage A encoder/onset head and Stage B Event-CfC."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from ..config import ModelConfig, ProtocolConfig
from .cfc_decoder import EventCfCDecoder
from .conditioning import ConditionEncoder
from .encoder import HybridLiquidEncoder
from .onset_head import OnsetSVHead, extract_onset_peaks


class HybridLiquidManiaNet(nn.Module):
    """End-to-end Hybrid Liquid Neural Network for osu!mania beatmap generation."""

    def __init__(
        self,
        protocol_cfg: ProtocolConfig | None = None,
        model_cfg: ModelConfig | None = None,
    ) -> None:
        super().__init__()
        self.pcfg = protocol_cfg or ProtocolConfig()
        self.mcfg = model_cfg or ModelConfig()

        self.cond_encoder = ConditionEncoder(
            cond_dim=self.pcfg.cond_dim,
            max_keycount=self.mcfg.max_keycount,
            d_cond=self.mcfg.d_cond,
        )
        self.encoder = HybridLiquidEncoder(
            audio_dim=self.pcfg.audio_dim,
            d_cond=self.mcfg.d_cond,
            d_model=self.mcfg.d_model,
            n_conv_layers=self.mcfg.n_conv_layers,
            conv_dilations=self.mcfg.conv_dilations,
            conv_kernel_size=self.mcfg.conv_kernel_size,
            downsample_factor=self.mcfg.downsample_factor,
            n_gqa_layers=self.mcfg.n_gqa_layers,
            n_heads=self.mcfg.n_heads,
            n_kv_heads=self.mcfg.n_kv_heads,
            dropout=self.mcfg.dropout,
        )
        self.onset_head = OnsetSVHead(
            d_model=self.mcfg.d_model,
            d_cond=self.mcfg.d_cond,
            dropout=self.mcfg.dropout,
        )
        self.decoder = EventCfCDecoder(
            d_model=self.mcfg.d_model,
            d_cond=self.mcfg.d_cond,
            d_cfc=self.mcfg.d_cfc,
            cfc_layers=self.mcfg.cfc_layers,
            cfc_mixed_memory=self.mcfg.cfc_mixed_memory,
            max_keycount=self.mcfg.max_keycount,
            lookahead_offsets=self.mcfg.lookahead_offsets,
            motif_top_k=self.mcfg.motif_top_k,
            motif_min_gap=self.mcfg.motif_min_gap,
            d_lane_ar=self.mcfg.d_lane_ar,
            dropout=self.mcfg.dropout,
        )

    def count_parameters(self, trainable_only: bool = True) -> int:
        return sum(p.numel() for p in self.parameters() if (not trainable_only or p.requires_grad))

    def forward(
        self,
        audio_feat: torch.Tensor,
        frame_mask: torch.Tensor | None,
        cond_vec: torch.Tensor,
        keycount: torch.Tensor,
        frame_idx: torch.Tensor,
        dt_sec: torch.Tensor,
        dt_beats: torch.Tensor,
        lane_states: torch.Tensor,
        active_ln_mask: torch.Tensor,
        ln_held_sec: torch.Tensor,
        event_mask: torch.Tensor | None = None,
        scheduled_sampling_prob: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        cond_emb = self.cond_encoder(cond_vec, keycount)
        enc_out = self.encoder(audio_feat, cond_emb, frame_mask=frame_mask)
        stage_a = self.onset_head(enc_out, cond_emb)
        lane_logits = self.decoder.forward_train(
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
            scheduled_sampling_prob=scheduled_sampling_prob,
        )
        return {
            **stage_a,
            "lane_logits": lane_logits,
        }

    @torch.no_grad()
    def generate_from_features(
        self,
        audio_feat: torch.Tensor,
        cond_vec: torch.Tensor,
        keycount: int,
        onset_threshold: float = 0.35,
        min_gap_frames: int = 3,
        temperature: float = 0.9,
        bpm: float | None = 140.0,
        offset_ms: float = 0.0,
        snap_divisor: int = 4,
        enforce_non_empty: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Run two-stage inference from a single song's (T, 128) or (1, T, 128) feature tensor."""
        was_training = self.training
        self.eval()
        try:
            if audio_feat.ndim == 2:
                audio_in = audio_feat.unsqueeze(0)
            else:
                audio_in = audio_feat
            if cond_vec.ndim == 1:
                cond_in = cond_vec.unsqueeze(0)
            else:
                cond_in = cond_vec

            device = audio_in.device
            k_tensor = torch.tensor([keycount], device=device, dtype=torch.long)
            cond_emb = self.cond_encoder(cond_in.float(), k_tensor)
            enc_out = self.encoder(audio_in.float(), cond_emb, frame_mask=None)
            stage_a = self.onset_head(enc_out, cond_emb)

            onset_probs = torch.sigmoid(stage_a["onset_logits"][0])
            ts_np, frame_np = extract_onset_peaks(
                onset_probs=onset_probs,
                threshold=onset_threshold,
                min_gap_frames=min_gap_frames,
                fps=self.pcfg.fps,
                bpm=bpm,
                offset_ms=offset_ms,
                snap_divisor=snap_divisor,
            )

            n_events = len(ts_np)
            if n_events == 0:
                return {
                    "timestamps_ms": torch.zeros(0, dtype=torch.int32),
                    "lane_states": torch.zeros(0, keycount, dtype=torch.long),
                    "active_ln_mask": torch.zeros(0, keycount, dtype=torch.float32),
                    "sv_pred": stage_a["sv_pred"][0].cpu(),
                    "onset_probs": onset_probs.cpu(),
                }

            dt_sec_np = np.empty(n_events, dtype=np.float32)
            dt_sec_np[0] = float(np.clip(ts_np[0] / 1000.0, self.pcfg.min_dt_sec, 2.0))
            if n_events > 1:
                dt_sec_np[1:] = np.clip((ts_np[1:] - ts_np[:-1]) / 1000.0, self.pcfg.min_dt_sec, self.pcfg.max_dt_sec)
            eff_bpm = bpm if (bpm is not None and bpm > 0) else 120.0
            dt_beats_np = dt_sec_np * (eff_bpm / 60.0)

            frame_t = torch.from_numpy(frame_np).to(device=device, dtype=torch.long).unsqueeze(0)
            dt_sec_t = torch.from_numpy(dt_sec_np).to(device=device, dtype=torch.float32).unsqueeze(0)
            dt_beats_t = torch.from_numpy(dt_beats_np).to(device=device, dtype=torch.float32).unsqueeze(0)

            lane_states, active_ln_mask = self.decoder.autoregressive_decode(
                enc_out=enc_out,
                cond_emb=cond_emb,
                keycount=keycount,
                frame_idx=frame_t,
                dt_sec=dt_sec_t,
                dt_beats=dt_beats_t,
                temperature=temperature,
                enforce_non_empty=enforce_non_empty,
            )

            return {
                "timestamps_ms": torch.from_numpy(ts_np).cpu(),
                "lane_states": lane_states[0].cpu(),
                "active_ln_mask": active_ln_mask[0].cpu(),
                "sv_pred": stage_a["sv_pred"][0].cpu(),
                "onset_probs": onset_probs.cpu(),
            }
        finally:
            if was_training:
                self.train()
