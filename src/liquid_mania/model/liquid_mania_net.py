"""Main HybridLiquidManiaNet model combining Stage A encoder/onset head and Stage B Event-CfC."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

from ..config import ModelConfig, ProtocolConfig
from ..protocol.events import _compute_beat_targets, compute_metrical_phase_features
from ..protocol.schema import COND_DIM_V3, TimingPoint
from ..protocol.timing import compute_dt_beats, estimate_timing_from_logits, snap_timestamps_to_timing_points
from .cfc_decoder import EventCfCDecoder
from .conditioning import ConditionEncoder
from .encoder import HybridLiquidEncoder
from .onset_head import OnsetSVHead, extract_grid_aware_onsets, extract_onset_peaks


def _local_beat_len_fn(timing_points: list[TimingPoint] | None):
    redlines = sorted((tp for tp in (timing_points or []) if tp.uninherited and tp.beat_length > 0), key=lambda tp: tp.time_ms)
    if not redlines:
        return lambda _t_sec: 0.5
    red_times_sec = np.array([tp.time_ms / 1000.0 for tp in redlines], dtype=np.float64)
    red_beat_sec = np.array([tp.beat_length / 1000.0 for tp in redlines], dtype=np.float64)

    def _fn(t_sec: float) -> float:
        idx = int(np.clip(np.searchsorted(red_times_sec, t_sec, side="right") - 1, 0, len(red_beat_sec) - 1))
        return float(red_beat_sec[idx])

    return _fn


def _resnap_preserving_events(
    ts_ms: np.ndarray,
    timing_points: list[TimingPoint],
    snap_divisor: int,
    fps: float = 100.0,
) -> np.ndarray:
    """Lightly align continuous timestamps to musical grid while preserving strict monotonicity and count."""
    if len(ts_ms) == 0 or snap_divisor <= 0 or not timing_points:
        return ts_ms
    redlines = sorted((tp for tp in timing_points if tp.uninherited and tp.beat_length > 0), key=lambda tp: tp.time_ms)
    if not redlines:
        return ts_ms
    red_times = np.array([tp.time_ms for tp in redlines], dtype=np.float64)
    div = int(snap_divisor)
    snapped: list[int] = []
    for raw_t in ts_ms.tolist():
        t_f = float(raw_t)
        idx = max(0, int(np.searchsorted(red_times, t_f, side="right")) - 1)
        tp = redlines[idx]
        beat_len = max(10.0, float(tp.beat_length))
        step4 = beat_len / 4.0
        step3 = beat_len / 3.0

        def _snap_sub(sub: int) -> tuple[float, float]:
            st = beat_len / float(sub)
            return abs(t_f - (tp.time_ms + round((t_f - tp.time_ms) / st) * st)), tp.time_ms + round((t_f - tp.time_ms) / st) * st

        if div in (1, 2, 3, 4):
            _, t_best = _snap_sub(div)
        elif div == 12:
            d4, c4 = _snap_sub(4)
            d3, c3 = _snap_sub(3)
            t_best = c4 if d4 <= 0.25 * step4 else (c3 if d3 <= 0.25 * step3 else c4)
        else:
            d4, c4 = _snap_sub(4)
            d3, c3 = _snap_sub(3)
            d8, c8 = _snap_sub(8)
            if d4 <= 0.25 * step4:
                t_best = c4
            elif d3 <= d8 and d3 <= 0.20 * step3:
                t_best = c3
            elif d8 <= 0.22 * step4:
                t_best = c8
            else:
                t_best = c4
        t_int = max(0, int(round(t_best)))
        if snapped and t_int <= snapped[-1]:
            # Snap forward onto the next strictly greater musical grid slot instead of pushing +10ms off-grid
            step_sub = float(div if div in (1, 2, 3, 4) else 8)
            min_step = max(5.0, beat_len / step_sub)
            n_next = math.floor((float(snapped[-1]) - float(tp.time_ms)) / min_step) + 1
            t_cand = max(0, int(round(float(tp.time_ms) + n_next * min_step)))
            if t_cand <= snapped[-1]:
                t_cand = snapped[-1] + max(1, int(math.ceil(min_step)))
            t_int = t_cand
        snapped.append(t_int)
    return np.array(snapped, dtype=np.int32)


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
            use_timing_input=self.mcfg.use_timing_input,
            timing_in_dim=self.mcfg.timing_in_dim,
            use_acoustic_enricher=self.mcfg.use_acoustic_enricher,
            encoder_bicfc=self.mcfg.encoder_bicfc,
            encoder_macro_type=self.mcfg.encoder_macro_type,
        )
        self.onset_head = OnsetSVHead(
            d_model=self.mcfg.d_model,
            d_cond=self.mcfg.d_cond,
            dropout=self.mcfg.dropout,
            use_section_heads=self.mcfg.use_section_heads,
            use_sunny_heads=self.mcfg.use_sunny_heads,
        )
        self.decoder = EventCfCDecoder(
            d_model=self.mcfg.d_model,
            d_cond=self.mcfg.d_cond,
            d_cfc=self.mcfg.d_cfc,
            cfc_layers=self.mcfg.cfc_layers,
            cfc_mixed_memory=self.mcfg.cfc_mixed_memory,
            max_keycount=self.mcfg.max_keycount,
            lookahead_offsets=self.mcfg.lookahead_offsets,
            beat_lookahead_offsets=self.mcfg.beat_lookahead_offsets,
            event_gqa_layers=self.mcfg.event_gqa_layers,
            event_gqa_heads=self.mcfg.event_gqa_heads,
            event_gqa_kv_heads=self.mcfg.event_gqa_kv_heads,
            motif_top_k=self.mcfg.motif_top_k,
            motif_min_gap=self.mcfg.motif_min_gap,
            motif_min_gap_sec=self.mcfg.motif_min_gap_sec,
            motif_heads=self.mcfg.motif_heads,
            d_lane_ar=self.mcfg.d_lane_ar,
            dropout=self.mcfg.dropout,
            use_continuous_time=self.mcfg.use_continuous_time,
            timing_head_type=self.mcfg.timing_head_type,
            use_section_heads=self.mcfg.use_section_heads,
            use_physiological_state=self.mcfg.use_physiological_state,
            use_anticipatory_cond=self.mcfg.use_anticipatory_cond,
            use_action_aware_motif=self.mcfg.use_action_aware_motif,
            hawkes_dim=self.mcfg.hawkes_dim,
            hawkes_quad_points=self.mcfg.hawkes_quad_points,
            fps=self.pcfg.fps,
        )

    def count_parameters(self, trainable_only: bool = True) -> int:
        return sum(p.numel() for p in self.parameters() if (not trainable_only or p.requires_grad))

    def _build_section_ctx(self, stage_a: dict[str, torch.Tensor]) -> torch.Tensor | None:
        if not self.mcfg.use_section_heads or "section_energy_pred" not in stage_a:
            return None
        return torch.stack(
            [stage_a["section_energy_pred"], torch.sigmoid(stage_a["section_boundary_logits"])],
            dim=-1,
        )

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
        event_time_sec: torch.Tensor | None = None,
        timing_in: torch.Tensor | None = None,
        phys_feat: torch.Tensor | None = None,
        ss_logit_bias: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        cond_emb = self.cond_encoder(cond_vec, keycount)
        enc_out = self.encoder(audio_feat, cond_emb, frame_mask=frame_mask, timing_in=timing_in)
        stage_a = self.onset_head(enc_out, cond_emb)
        section_ctx = self._build_section_ctx(stage_a)
        dec_out = self.decoder.forward_train(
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
            event_time_sec=event_time_sec,
            section_ctx=section_ctx,
            phys_feat=phys_feat,
            ss_logit_bias=ss_logit_bias,
            return_aux=self.mcfg.use_continuous_time,
        )
        if self.mcfg.use_continuous_time:
            lane_logits, aux = dec_out
            return {**stage_a, "lane_logits": lane_logits, **aux}
        return {**stage_a, "lane_logits": dec_out}

    @staticmethod
    def _make_negative_cond(cond_in: torch.Tensor, guidance_mode: str) -> torch.Tensor:
        """Build paired negative condition for CFG (all-zero) or Quality Autoguidance (Core vs Low)."""
        mode = str(guidance_mode or "cfg").strip().lower()
        if mode == "autoguidance" and cond_in.shape[-1] >= COND_DIM_V3:
            neg = cond_in.clone()
            neg[..., 65] = 0.20  # low quality_score
            neg[..., 66] = 0.0   # is_core = False
            neg[..., 67] = 0.10  # relaxed hand balance
            neg[..., 69] = 1.0   # has_quality = True
            return neg
        return torch.zeros_like(cond_in)

    @torch.no_grad()
    def generate_from_features(
        self,
        audio_feat: torch.Tensor,
        cond_vec: torch.Tensor,
        keycount: int,
        onset_threshold: float = 0.35,
        min_gap_frames: int = 3,
        temperature: float = 0.9,
        bpm: float | None = None,
        offset_ms: float = 0.0,
        snap_divisor: int = 4,
        timing_points: list[TimingPoint] | None = None,
        enforce_non_empty: bool = True,
        class_weights: Sequence[float] | None = None,
        debias_strength: float = 1.0,
        onset_mode: str = "grid",
        adaptive_delta: float = 0.02,
        cfg_scale: float = 1.5,
        guidance_mode: str = "cfg",
        time_temperature: float = 0.5,
        min_event_gap_ms: float = 45.0,
        min_same_lane_gap_ms: float = 0.0,
        section_cond_vecs: list[tuple[float, float, torch.Tensor]] | None = None,
        constant_bpm: bool = True,
    ) -> dict[str, Any]:
        """Run two-stage (v1), continuous Hawkes (v2), or Grid-Anchored 48-tick Metrical LNN (v3) inference."""
        was_training = self.training
        self.eval()
        try:
            audio_in = audio_feat.unsqueeze(0) if audio_feat.ndim == 2 else audio_feat
            cond_in = cond_vec.unsqueeze(0) if cond_vec.ndim == 1 else cond_vec
            device = audio_in.device
            t_len = int(audio_in.shape[1])

            known_tps: list[TimingPoint] | None = None
            if timing_points is not None:
                known_tps = list(timing_points)
            elif bpm is not None and bpm > 0:
                known_tps = [TimingPoint(time_ms=float(offset_ms), beat_length=60000.0 / float(bpm), meter=4, uninherited=True)]

            def _make_timing_in(tps: list[TimingPoint] | None, bsz: int) -> torch.Tensor | None:
                if not self.mcfg.use_timing_input:
                    return None
                t_dim = int(self.mcfg.timing_in_dim)
                if not tps:
                    return torch.zeros(bsz, t_len, t_dim, device=device, dtype=torch.float32)
                if t_dim >= 12:
                    one_song = compute_metrical_phase_features(tps, t_len, self.pcfg.fps).to(device=device, dtype=torch.float32)
                    if t_dim > 12:
                        pad = torch.zeros(t_len, t_dim - 12, device=device, dtype=torch.float32)
                        one_song = torch.cat([one_song, pad], dim=-1)
                else:
                    b_t, db_t = _compute_beat_targets(tps, t_len, self.pcfg.fps)
                    one_song = torch.stack([b_t, db_t, torch.ones_like(b_t)], dim=-1).to(device=device, dtype=torch.float32)
                return one_song.unsqueeze(0).expand(bsz, -1, -1)

            use_cfg = self.mcfg.use_continuous_time and abs(float(cfg_scale) - 1.0) > 1e-4
            if use_cfg:
                neg_cond = self._make_negative_cond(cond_in.float(), guidance_mode)
                cond_batch = torch.cat([cond_in.float(), neg_cond], dim=0)
                audio_batch = audio_in.float().expand(2, -1, -1)
                k_tensor = torch.full((2,), keycount, device=device, dtype=torch.long)
            else:
                cond_batch = cond_in.float()
                audio_batch = audio_in.float()
                k_tensor = torch.tensor([keycount], device=device, dtype=torch.long)

            cond_emb = self.cond_encoder(cond_batch, k_tensor)
            timing_in = _make_timing_in(known_tps, audio_batch.shape[0])
            enc_out = self.encoder(audio_batch, cond_emb, frame_mask=None, timing_in=timing_in)
            stage_a = self.onset_head(enc_out, cond_emb)

            if known_tps is not None:
                resolved_tps = known_tps
            else:
                resolved_tps = estimate_timing_from_logits(
                    beat_logits=stage_a["beat_logits"][0],
                    downbeat_logits=stage_a["downbeat_logits"][0],
                    fps=self.pcfg.fps,
                    constant_bpm=constant_bpm,
                    bpm_change_threshold=4.0,
                )
                if self.mcfg.use_timing_input and resolved_tps:
                    timing_in = _make_timing_in(resolved_tps, audio_batch.shape[0])
                    enc_out = self.encoder(audio_batch, cond_emb, frame_mask=None, timing_in=timing_in)
                    stage_a = self.onset_head(enc_out, cond_emb)

            cond_emb_fn = None
            if section_cond_vecs:
                compiled_sections: list[tuple[float, float, torch.Tensor]] = []
                for s_t0, s_t1, s_vec in section_cond_vecs:
                    sv = s_vec.to(device=device, dtype=torch.float32)
                    if sv.ndim == 1:
                        sv = sv.unsqueeze(0)
                    if use_cfg:
                        sv_batch = torch.cat([sv, self._make_negative_cond(sv, guidance_mode)], dim=0)
                    else:
                        sv_batch = sv
                    compiled_sections.append((float(s_t0), float(s_t1), self.cond_encoder(sv_batch, k_tensor)))

                def _resolve_sec_cond(t_sec: float, _secs=compiled_sections, _base=cond_emb) -> torch.Tensor:
                    for t0, t1, ce in _secs:
                        if t0 <= t_sec < t1:
                            return ce
                    return _base

                cond_emb_fn = _resolve_sec_cond

            if use_cfg:
                onset_logits_eff = stage_a["onset_logits"][1] + float(cfg_scale) * (
                    stage_a["onset_logits"][0] - stage_a["onset_logits"][1]
                )
            else:
                onset_logits_eff = stage_a["onset_logits"][0]
            onset_probs = torch.sigmoid(onset_logits_eff)

            logit_bias: torch.Tensor | None = None
            if class_weights is not None and debias_strength != 0.0:
                cw = torch.tensor(list(class_weights), device=device, dtype=torch.float32).clamp(min=1e-6)
                logit_bias = -float(debias_strength) * torch.log(cw)

            if self.mcfg.use_continuous_time:
                first_peaks, _ = extract_onset_peaks(
                    onset_probs=onset_probs,
                    threshold=max(0.15, float(onset_threshold) * 0.7),
                    min_gap_frames=min_gap_frames,
                    fps=self.pcfg.fps,
                    snap_divisor=0,
                )
                max_time_sec = float(max(1, t_len - 1)) / float(self.pcfg.fps)
                if len(first_peaks) > 0:
                    t_start_sec = float(first_peaks[0]) / 1000.0
                elif resolved_tps:
                    t_start_sec = max(0.0, min(max_time_sec * 0.5, float(resolved_tps[0].time_ms) / 1000.0))
                else:
                    t_start_sec = 0.0

                section_ctx = self._build_section_ctx(stage_a)
                cont = self.decoder.autoregressive_decode_continuous(
                    enc_out=enc_out,
                    cond_emb=cond_emb,
                    keycount=keycount,
                    t_start_sec=t_start_sec,
                    max_time_sec=max_time_sec,
                    beat_lengths_fn=_local_beat_len_fn(resolved_tps),
                    section_ctx=section_ctx,
                    temperature=temperature,
                    time_temperature=time_temperature,
                    cfg_scale=cfg_scale if use_cfg else 1.0,
                    enforce_non_empty=enforce_non_empty,
                    logit_bias=logit_bias,
                    min_event_gap_ms=min_event_gap_ms,
                    min_same_lane_gap_ms=min_same_lane_gap_ms,
                    cond_emb_fn=cond_emb_fn,
                    stage_a_onset_sec=(first_peaks.astype(np.float64) / 1000.0) if len(first_peaks) > 0 else None,
                )
                ts_np = cont["timestamps_ms"].numpy()
                if snap_divisor > 0 and len(ts_np) > 0 and resolved_tps:
                    ts_np = _resnap_preserving_events(ts_np, resolved_tps, snap_divisor=snap_divisor, fps=self.pcfg.fps)
                return {
                    "timestamps_ms": torch.from_numpy(ts_np),
                    "lane_states": cont["lane_states"],
                    "active_ln_mask": cont["active_ln_mask"],
                    "stem_focus": cont["stem_focus"],
                    "sv_pred": stage_a["sv_pred"][0].cpu(),
                    "onset_probs": onset_probs.cpu(),
                    "local_diff_pred": stage_a["local_diff_pred"][0].cpu(),
                    "section_energy_pred": stage_a["section_energy_pred"][0].cpu() if "section_energy_pred" in stage_a else None,
                    "sunny_phys_pred": stage_a["sunny_phys_pred"][0].cpu() if "sunny_phys_pred" in stage_a else None,
                    "timing_points": resolved_tps,
                }
            if onset_mode.strip().lower() == "grid" and snap_divisor > 0 and resolved_tps:
                ts_np, frame_np = extract_grid_aware_onsets(
                    onset_probs=onset_probs,
                    timing_points=resolved_tps,
                    threshold=onset_threshold,
                    snap_divisor=snap_divisor,
                    min_gap_frames=min_gap_frames,
                    fps=self.pcfg.fps,
                    adaptive_delta=adaptive_delta,
                )
            else:
                ts_raw_np, _ = extract_onset_peaks(
                    onset_probs=onset_probs,
                    threshold=onset_threshold,
                    min_gap_frames=min_gap_frames,
                    fps=self.pcfg.fps,
                    bpm=None,
                    snap_divisor=0,
                )
                ts_np = (
                    snap_timestamps_to_timing_points(ts_raw_np, resolved_tps, snap_divisor=snap_divisor)
                    if snap_divisor > 0 and len(ts_raw_np) > 0
                    else ts_raw_np
                )
                frame_np = (
                    np.clip(np.round(ts_np.astype(np.float32) * self.pcfg.fps / 1000.0).astype(np.int32), 0, max(0, t_len - 1))
                    if len(ts_np) > 0
                    else np.zeros(0, dtype=np.int32)
                )

            n_events = len(ts_np)
            if n_events == 0:
                return {
                    "timestamps_ms": torch.zeros(0, dtype=torch.int32),
                    "lane_states": torch.zeros(0, keycount, dtype=torch.long),
                    "active_ln_mask": torch.zeros(0, keycount, dtype=torch.float32),
                    "sv_pred": stage_a["sv_pred"][0].cpu(),
                    "onset_probs": onset_probs.cpu(),
                    "local_diff_pred": stage_a["local_diff_pred"][0].cpu(),
                    "timing_points": resolved_tps,
                }

            dt_sec_np, dt_beats_np = compute_dt_beats(
                timestamps_ms=ts_np,
                timing_points=resolved_tps,
                fallback_bpm=bpm or 120.0,
                min_dt_sec=self.pcfg.min_dt_sec,
                max_dt_sec=self.pcfg.max_dt_sec,
            )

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
                logit_bias=logit_bias,
                min_same_lane_gap_ms=min_same_lane_gap_ms,
                cond_emb_fn=cond_emb_fn,
            )

            return {
                "timestamps_ms": torch.from_numpy(ts_np).cpu(),
                "lane_states": lane_states[0].cpu(),
                "active_ln_mask": active_ln_mask[0].cpu(),
                "sv_pred": stage_a["sv_pred"][0].cpu(),
                "onset_probs": onset_probs.cpu(),
                "local_diff_pred": stage_a["local_diff_pred"][0].cpu(),
                "timing_points": resolved_tps,
            }
        finally:
            if was_training:
                self.train()
