"""Main HybridLiquidManiaNet model combining Stage A encoder/onset head and Stage B Event-CfC."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

from ..config import ModelConfig, ProtocolConfig
from ..protocol.events import _compute_beat_targets, compute_metrical_phase_features
from ..protocol.priors_v3 import compile_section_cond_sequence
from ..protocol.schema import COND_DIM_V3, TimingPoint
from ..protocol.timing import compute_dt_beats, estimate_timing_from_logits, snap_timestamps_to_timing_points
from .cfc_decoder import EventCfCDecoder, _blend_guided_logits, sanitize_stitched_events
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


def _local_beat_anchor_fn(timing_points: list[TimingPoint] | None):
    redlines = sorted((tp for tp in (timing_points or []) if tp.uninherited and tp.beat_length > 0), key=lambda tp: tp.time_ms)
    if not redlines:
        return None
    red_times_sec = np.array([tp.time_ms / 1000.0 for tp in redlines], dtype=np.float64)

    def _fn(t_sec: float) -> float:
        idx = int(np.clip(np.searchsorted(red_times_sec, t_sec, side="right") - 1, 0, len(red_times_sec) - 1))
        return float(red_times_sec[idx])

    return _fn


def _snap_single_ms(
    t_f: float,
    tp_start: float,
    beat_len: float,
    div: int,
    forbid_triplets: bool = False,
) -> float:
    """Snap one millisecond timestamp onto the active redline's allowed musical subdivision."""
    def _snap_sub(sub: int) -> tuple[float, float]:
        st = beat_len / float(sub)
        cand = tp_start + round((t_f - tp_start) / st) * st
        return abs(t_f - cand), cand

    step4 = beat_len / 4.0
    step3 = beat_len / 3.0
    if forbid_triplets:
        if div == 4:
            return _snap_sub(4)[1]
        d4, c4 = _snap_sub(4)
        d8, c8 = _snap_sub(8)
        return c4 if d4 <= 0.25 * step4 else (c8 if d8 <= 0.25 * step4 else c4)

    if div in (1, 2, 3, 4, 6, 8):
        return _snap_sub(div)[1]
    if div == 12:
        d4, c4 = _snap_sub(4)
        d3, c3 = _snap_sub(3)
        return c4 if d4 <= 0.25 * step4 else (c3 if d3 <= 0.25 * step3 else c4)
    if div == 24:
        d4, c4 = _snap_sub(4)
        d3, c3 = _snap_sub(3)
        d6, c6 = _snap_sub(6)
        d8, c8 = _snap_sub(8)
        if d4 <= 0.22 * step4:
            return c4
        if d3 <= 0.20 * step3 and d3 <= min(d6, d8):
            return c3
        if d6 <= d8 and d6 <= 0.22 * (beat_len / 6.0):
            return c6
        if d8 <= 0.22 * step4:
            return c8
        return min((d4, c4), (d3, c3), (d6, c6), (d8, c8), key=lambda x: x[0])[1]

    # Full 48-tick v3 grid: genuinely preserves 1/4, 1/3, 1/6, 1/8, 1/12, 1/16!
    cands = [
        (_snap_sub(4), 0.18 * step4),
        (_snap_sub(3), 0.16 * step3),
        (_snap_sub(6), 0.16 * (beat_len / 6.0)),
        (_snap_sub(8), 0.16 * (beat_len / 8.0)),
        (_snap_sub(12), 0.16 * (beat_len / 12.0)),
    ]
    for (dist, cand), tol in cands:
        if dist <= tol:
            return cand
    return _snap_sub(48)[1]


def _snap_time_to_grid_sec(
    t_sec: float,
    timing_points: list[TimingPoint] | None,
    snap_divisor: int = 48,
    forbid_triplets: bool = False,
) -> float:
    if not timing_points or snap_divisor <= 0:
        return max(0.0, float(t_sec))
    redlines = sorted((tp for tp in timing_points if tp.uninherited and tp.beat_length > 0), key=lambda tp: tp.time_ms)
    if not redlines:
        return max(0.0, float(t_sec))
    t_ms = float(t_sec) * 1000.0
    red_times = np.array([tp.time_ms for tp in redlines], dtype=np.float64)
    idx = max(0, int(np.searchsorted(red_times, t_ms, side="right")) - 1)
    tp = redlines[idx]
    snapped_ms = _snap_single_ms(t_ms, float(tp.time_ms), max(10.0, float(tp.beat_length)), int(snap_divisor), forbid_triplets)
    return max(0.0, snapped_ms / 1000.0)


def _make_redline_crossing_snap_fn(
    timing_points: list[TimingPoint] | None,
    snap_divisor: int = 48,
    forbid_triplets: bool = False,
):
    """When stepping across a multi-BPM redline boundary, anchor onto the new redline's grid cleanly."""
    redlines = sorted((tp for tp in (timing_points or []) if tp.uninherited and tp.beat_length > 0), key=lambda tp: tp.time_ms)
    if len(redlines) < 2 or snap_divisor <= 0:
        return None
    red_times_sec = np.array([tp.time_ms / 1000.0 for tp in redlines], dtype=np.float64)

    def _fn(t_prev_sec: float, t_next_sec: float) -> float:
        i0 = max(0, int(np.searchsorted(red_times_sec, t_prev_sec, side="right")) - 1)
        i1 = max(0, int(np.searchsorted(red_times_sec, t_next_sec, side="right")) - 1)
        if i1 != i0:
            tp = redlines[i1]
            s_ms = _snap_single_ms(
                t_next_sec * 1000.0,
                float(tp.time_ms),
                max(10.0, float(tp.beat_length)),
                int(snap_divisor),
                forbid_triplets,
            )
            return max(t_prev_sec + 0.005, s_ms / 1000.0)
        return t_next_sec

    return _fn


def _resnap_preserving_events(
    ts_ms: np.ndarray,
    timing_points: list[TimingPoint],
    snap_divisor: int,
    fps: float = 100.0,
    forbid_triplets: bool = False,
) -> np.ndarray:
    """Lightly align continuous timestamps to musical grid while preserving strict monotonicity and count."""
    _ = fps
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
        t_best = _snap_single_ms(t_f, float(tp.time_ms), beat_len, div, forbid_triplets=forbid_triplets)
        t_int = max(0, int(round(t_best)))
        if snapped and t_int <= snapped[-1]:
            step_sub = float(div if div in (1, 2, 3, 4, 6, 8) else (8 if forbid_triplets else 12))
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
        if mode in ("autoguidance", "dual") and cond_in.shape[-1] >= COND_DIM_V3:
            neg = cond_in.clone()
            neg[..., 65] = 0.45  # in-distribution low quality_score (Ext p5=0.40, support [0.21, 0.85])
            neg[..., 66] = 0.0   # is_core = False
            neg[..., 67] = 0.03  # relaxed in-distribution hand balance (dataset p95=0.021)
            neg[..., 69] = 1.0   # has_quality = True
            return neg
        return torch.zeros_like(cond_in)

    @classmethod
    def _build_guided_cond_batch(
        cls,
        cond_in: torch.Tensor,
        guidance_mode: str,
        cfg_scale: float,
        style_cfg_scale: float,
        use_continuous_time: bool,
    ) -> tuple[torch.Tensor, float, float]:
        """Build 1-, 2-, or 3-row condition batch for Unguided / CFG / Autoguidance / Dual-Factor Guidance."""
        if not use_continuous_time:
            return cond_in, 1.0, 1.0
        mode = str(guidance_mode or "cfg").strip().lower()
        has_q = abs(float(cfg_scale) - 1.0) > 1e-4
        has_s = abs(float(style_cfg_scale) - 1.0) > 1e-4
        is_v3_cond = cond_in.shape[-1] >= COND_DIM_V3

        if mode == "dual" and is_v3_cond and (has_q or has_s):
            low_qual = cls._make_negative_cond(cond_in, "autoguidance")
            uncond = torch.zeros_like(cond_in)
            return torch.cat([cond_in, low_qual, uncond], dim=0), float(cfg_scale), float(style_cfg_scale)
        if has_q:
            neg = cls._make_negative_cond(cond_in, mode)
            return torch.cat([cond_in, neg], dim=0), float(cfg_scale), 1.0
        return cond_in, 1.0, 1.0

    @staticmethod
    def _normalize_cond_input(
        cond_vec: torch.Tensor,
        t_len: int,
        fps: float,
        section_cond_vecs: list[tuple[float, float, torch.Tensor]] | None,
        device: torch.device,
    ) -> torch.Tensor:
        """Normalize condition into `(1, D)` global or `(1, S, D)` 3D trajectory (compiling sections into Encoder+StageA+Decoder)."""
        c = cond_vec.to(device=device, dtype=torch.float32)
        if c.ndim == 1:
            cond_in = c.unsqueeze(0)  # (1, D)
        elif c.ndim == 2:
            if c.shape[0] == 1:
                cond_in = c  # (1, D)
            else:
                cond_in = c.unsqueeze(0)  # (1, S, D)
        else:
            cond_in = c[:1]  # (1, S, D)

        if section_cond_vecs and cond_in.ndim == 2:
            dur_sec = max(2.0, float(t_len) / float(max(1.0, fps)))
            seq_2s = compile_section_cond_sequence(
                base_cond=cond_in[0].detach().cpu(),
                duration_sec=dur_sec,
                sections=[(float(a), float(b), v.detach().cpu()) for (a, b, v) in section_cond_vecs],
                window_sec=2.0,
                crossfade_windows=1,
            )
            cond_in = seq_2s.to(device=device, dtype=torch.float32).unsqueeze(0)  # (1, S, D)
        return cond_in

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
        snap_divisor: int = 48,
        timing_points: list[TimingPoint] | None = None,
        enforce_non_empty: bool = True,
        class_weights: Sequence[float] | None = None,
        debias_strength: float = 1.0,
        onset_mode: str = "grid",
        adaptive_delta: float = 0.02,
        cfg_scale: float = 1.5,
        style_cfg_scale: float = 1.0,
        guidance_mode: str = "cfg",
        time_temperature: float = 0.5,
        min_event_gap_ms: float = 25.0,
        min_same_lane_gap_ms: float = 90.0,
        anti_bullet_mode: str = "adaptive",
        target_is_jack: bool = False,
        forbid_triplets: bool = False,
        max_chord_size: int | None = None,
        forbid_ln: bool = False,
        section_cond_vecs: list[tuple[float, float, torch.Tensor]] | None = None,
        constant_bpm: bool = True,
        prefix_timestamps_ms: np.ndarray | torch.Tensor | None = None,
        prefix_lane_states: np.ndarray | torch.Tensor | None = None,
        inpaint_start_sec: float | None = None,
        inpaint_end_sec: float | None = None,
    ) -> dict[str, Any]:
        """Run two-stage (v1), continuous Hawkes (v2), or Grid-Anchored 48-tick Metrical LNN (v3) inference."""
        was_training = self.training
        self.eval()
        try:
            audio_in = audio_feat.unsqueeze(0) if audio_feat.ndim == 2 else audio_feat
            device = audio_in.device
            t_len = int(audio_in.shape[1])

            # Compile sections directly into unified 3D cond_seq BEFORE Encoder & Stage A (eliminates brain-hand split!)
            cond_in = self._normalize_cond_input(cond_vec, t_len, self.pcfg.fps, section_cond_vecs, device)

            known_tps: list[TimingPoint] | None = None
            if timing_points is not None:
                known_tps = list(timing_points)
            elif bpm is not None and bpm > 0:
                known_tps = [TimingPoint(time_ms=float(offset_ms), beat_length=60000.0 / float(bpm), meter=4, uninherited=True)]

            def _make_timing_in(tps: list[TimingPoint] | None, bsz_in: int) -> torch.Tensor | None:
                if not self.mcfg.use_timing_input:
                    return None
                t_dim = int(self.mcfg.timing_in_dim)
                if not tps:
                    return torch.zeros(bsz_in, t_len, t_dim, device=device, dtype=torch.float32)
                if t_dim >= 12:
                    one_song = compute_metrical_phase_features(tps, t_len, self.pcfg.fps).to(device=device, dtype=torch.float32)
                    if t_dim > 12:
                        pad = torch.zeros(t_len, t_dim - 12, device=device, dtype=torch.float32)
                        one_song = torch.cat([one_song, pad], dim=-1)
                else:
                    b_t, db_t = _compute_beat_targets(tps, t_len, self.pcfg.fps)
                    one_song = torch.stack([b_t, db_t, torch.ones_like(b_t)], dim=-1).to(device=device, dtype=torch.float32)
                return one_song.unsqueeze(0).expand(bsz_in, -1, -1)

            cond_batch, eff_q_scale, eff_s_scale = self._build_guided_cond_batch(
                cond_in=cond_in,
                guidance_mode=guidance_mode,
                cfg_scale=cfg_scale,
                style_cfg_scale=style_cfg_scale,
                use_continuous_time=self.mcfg.use_continuous_time,
            )
            bsz = int(cond_batch.shape[0])
            audio_batch = audio_in.float().expand(bsz, -1, -1)
            k_tensor = torch.full((bsz,), keycount, device=device, dtype=torch.long)

            cond_emb = self.cond_encoder(cond_batch, k_tensor)
            timing_in = _make_timing_in(known_tps, bsz)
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
                    timing_in = _make_timing_in(resolved_tps, bsz)
                    enc_out = self.encoder(audio_batch, cond_emb, frame_mask=None, timing_in=timing_in)
                    stage_a = self.onset_head(enc_out, cond_emb)

            onset_logits_eff = _blend_guided_logits(
                stage_a["onset_logits"], cfg_scale=eff_q_scale, style_cfg_scale=eff_s_scale
            )[0]
            onset_probs = torch.sigmoid(onset_logits_eff)

            logit_bias: torch.Tensor | None = None
            if class_weights is not None and debias_strength != 0.0:
                cw = torch.tensor(list(class_weights), device=device, dtype=torch.float32).clamp(min=1e-6)
                logit_bias = -float(debias_strength) * torch.log(cw)

            if self.mcfg.use_continuous_time:
                max_time_sec = float(max(1, t_len - 1)) / float(self.pcfg.fps)
                use_metrical = self.mcfg.timing_head_type == "metrical"

                first_peaks, _ = extract_onset_peaks(
                    onset_probs=onset_probs,
                    threshold=max(0.15, float(onset_threshold) * 0.7),
                    min_gap_frames=min_gap_frames,
                    fps=self.pcfg.fps,
                    snap_divisor=0,
                )

                def _snap_peaks_sec(peaks_ms: np.ndarray) -> np.ndarray | None:
                    if len(peaks_ms) == 0:
                        return None
                    raw_s = peaks_ms.astype(np.float64) / 1000.0
                    if use_metrical and resolved_tps and snap_divisor > 0:
                        return np.unique(
                            np.array(
                                [
                                    _snap_time_to_grid_sec(
                                        float(ts_s),
                                        resolved_tps,
                                        snap_divisor=snap_divisor,
                                        forbid_triplets=forbid_triplets,
                                    )
                                    for ts_s in raw_s
                                ],
                                dtype=np.float64,
                            )
                        )
                    return raw_s

                snapped_start_peaks_sec = _snap_peaks_sec(first_peaks)

                # For v3 Metrical BREAK_JUMP recovery, use a more sensitive onset threshold so quiet
                # bridges/verses after a silent break are never missed and cannot terminate the song early.
                if use_metrical:
                    break_thresh = min(0.20, max(0.12, float(onset_threshold) * 0.45))
                    if break_thresh < max(0.15, float(onset_threshold) * 0.7) - 1e-4:
                        break_peaks, _ = extract_onset_peaks(
                            onset_probs=onset_probs,
                            threshold=break_thresh,
                            min_gap_frames=min_gap_frames,
                            fps=self.pcfg.fps,
                            snap_divisor=0,
                        )
                        snapped_stage_a_sec = _snap_peaks_sec(break_peaks)
                    else:
                        snapped_stage_a_sec = snapped_start_peaks_sec
                else:
                    snapped_stage_a_sec = snapped_start_peaks_sec

                if inpaint_start_sec is not None:
                    t_start_sec = _snap_time_to_grid_sec(
                        float(inpaint_start_sec),
                        resolved_tps,
                        snap_divisor=snap_divisor if use_metrical else 0,
                        forbid_triplets=forbid_triplets,
                    )
                elif snapped_start_peaks_sec is not None and snapped_start_peaks_sec.size > 0:
                    t_start_sec = float(snapped_start_peaks_sec[0])
                elif snapped_stage_a_sec is not None and snapped_stage_a_sec.size > 0:
                    t_start_sec = float(snapped_stage_a_sec[0])
                elif resolved_tps:
                    t_start_sec = max(0.0, min(max_time_sec * 0.5, float(resolved_tps[0].time_ms) / 1000.0))
                else:
                    t_start_sec = 0.0

                section_ctx = self._build_section_ctx(stage_a)
                redline_snap = (
                    _make_redline_crossing_snap_fn(resolved_tps, snap_divisor=snap_divisor, forbid_triplets=forbid_triplets)
                    if use_metrical
                    else None
                )
                cont = self.decoder.autoregressive_decode_continuous(
                    enc_out=enc_out,
                    cond_emb=cond_emb,
                    keycount=keycount,
                    t_start_sec=t_start_sec,
                    max_time_sec=max_time_sec,
                    beat_lengths_fn=_local_beat_len_fn(resolved_tps),
                    beat_anchor_fn=_local_beat_anchor_fn(resolved_tps),
                    section_ctx=section_ctx,
                    temperature=temperature,
                    time_temperature=time_temperature,
                    cfg_scale=eff_q_scale,
                    style_cfg_scale=eff_s_scale,
                    enforce_non_empty=enforce_non_empty,
                    logit_bias=logit_bias,
                    min_event_gap_ms=min_event_gap_ms,
                    min_same_lane_gap_ms=min_same_lane_gap_ms,
                    anti_bullet_mode=anti_bullet_mode,
                    target_is_jack=target_is_jack,
                    snap_divisor=snap_divisor,
                    forbid_triplets=forbid_triplets,
                    max_chord_size=max_chord_size,
                    forbid_ln=forbid_ln,
                    cond_emb_fn=None,  # Already encoded smoothly in 3D cond_emb!
                    stage_a_onset_sec=snapped_stage_a_sec,
                    redline_snap_fn=redline_snap,
                    prefix_timestamps_ms=prefix_timestamps_ms,
                    prefix_lane_states=prefix_lane_states,
                    inpaint_end_sec=inpaint_end_sec,
                )
                ts_np = cont["timestamps_ms"].numpy()
                # For v3 Metrical Head, timestamps are ALREADY exact 48-tick anchored (preserve 1/6 & 1/12!).
                # Only run legacy post-resnap for v2 continuous Hawkes head.
                if (not use_metrical) and snap_divisor > 0 and len(ts_np) > 0 and resolved_tps:
                    ts_np = _resnap_preserving_events(
                        ts_np,
                        resolved_tps,
                        snap_divisor=snap_divisor,
                        fps=self.pcfg.fps,
                        forbid_triplets=forbid_triplets,
                    )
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
                cond_emb_fn=None,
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

    @torch.no_grad()
    def inpaint_range_from_features(
        self,
        audio_feat: torch.Tensor,
        cond_vec: torch.Tensor,
        orig_timestamps_ms: np.ndarray | torch.Tensor,
        orig_lane_states: np.ndarray | torch.Tensor,
        inpaint_start_sec: float,
        inpaint_end_sec: float,
        keycount: int = 4,
        **gen_kwargs: Any,
    ) -> dict[str, Any]:
        """Causally regenerate only `[inpaint_start_sec, inpaint_end_sec]` while keeping prefix & suffix intact.

        Replays all events `< inpaint_start_sec` through Event-CfC, KV-Cache, PhysiologicalStateTracker,
        and Action-Aware Motif memory, decodes the new middle segment under the updated condition/seed,
        and stitches `prefix + new_middle + suffix` through `sanitize_stitched_events` for 100% LN legality.
        """
        ts_orig = (
            orig_timestamps_ms.detach().cpu().numpy()
            if isinstance(orig_timestamps_ms, torch.Tensor)
            else np.asarray(orig_timestamps_ms)
        ).astype(np.int32).reshape(-1)
        ls_orig = (
            orig_lane_states.detach().cpu().numpy()
            if isinstance(orig_lane_states, torch.Tensor)
            else np.asarray(orig_lane_states)
        ).astype(np.int64)

        start_ms = int(round(max(0.0, float(inpaint_start_sec)) * 1000.0))
        end_ms = int(round(max(float(inpaint_start_sec) + 0.25, float(inpaint_end_sec)) * 1000.0))

        pre_mask = ts_orig < start_ms
        suf_mask = ts_orig > end_ms
        pre_ts, pre_ls = ts_orig[pre_mask], ls_orig[pre_mask]
        suf_ts, suf_ls = ts_orig[suf_mask], ls_orig[suf_mask]

        mid_gen = self.generate_from_features(
            audio_feat=audio_feat,
            cond_vec=cond_vec,
            keycount=keycount,
            prefix_timestamps_ms=pre_ts,
            prefix_lane_states=pre_ls,
            inpaint_start_sec=float(inpaint_start_sec),
            inpaint_end_sec=float(inpaint_end_sec),
            **gen_kwargs,
        )
        mid_ts = mid_gen["timestamps_ms"].detach().cpu().numpy().astype(np.int32)
        mid_ls = mid_gen["lane_states"].detach().cpu().numpy().astype(np.int64)

        # Stitch prefix + new_middle + suffix with strict LN state-machine hygiene
        ts_parts = [p for p in (pre_ts, mid_ts, suf_ts) if p.size > 0]
        ls_parts = [p for p in (pre_ls, mid_ls, suf_ls) if p.shape[0] > 0]
        if ts_parts and ls_parts:
            all_ts = np.concatenate(ts_parts, axis=0)
            all_ls = np.concatenate(ls_parts, axis=0)
            clean_ts, clean_ls = sanitize_stitched_events(all_ts, all_ls, keycount=keycount)
        else:
            clean_ts = np.zeros(0, dtype=np.int32)
            clean_ls = np.zeros((0, keycount), dtype=np.int64)

        mid_gen["timestamps_ms"] = torch.from_numpy(clean_ts)
        mid_gen["lane_states"] = torch.from_numpy(clean_ls)
        mid_gen["inpaint_stats"] = {
            "prefix_events": int(pre_ts.size),
            "new_middle_events": int(mid_ts.size),
            "suffix_events": int(suf_ts.size),
            "stitched_events": int(clean_ts.size),
            "start_sec": round(float(inpaint_start_sec), 2),
            "end_sec": round(float(inpaint_end_sec), 2),
        }
        return mid_gen
