"""Pillar C unit, parity, backward-compat, and AST isolation tests for Liquid-Mania v4.4.

Covers:
1. Stem-aware Audio-SSM (16-bin drums transient 0.35 + Mel 0.40 + Chroma 0.25),
   matched_prior_beat_sim (n_bars, max_meter), beat_recall_gate(low=0.92, high=0.98),
   and graceful fallback without drums stem.
2. M2 asymmetric 8-layer LiquidEncoder timescale schedule (3 Fast + 3 Mid + 2 Slow),
   enc_layers=6 backward compat, and full ~23.2M parameter count verification.
3. 441D D1 & 233D D0 v4.4 forward + backward gradient sanity (zero NaN/Inf).
4. Continuous sub-frame anchor interpolation (interpolate_encoder_anchor) exact parity
   across forward(), rollout_from_encoded(), generate(), and CUDA Graphs (when CUDA available).
5. BarGroupedSSMRecall v4.4: 208D KV (64D e_anc_prior + learned mirror 0123<->3210),
   strictly 0.0 perturbation when g_beat == 0.0, and [g_beat, sim_bar] query injection.
6. aux_future_size_head (B, N, 2, 4) train-only (zero inference calls) & emit_emb_prev
   dropout (p=0.12 train-only, strictly disabled under eval()).
7. encode_song() + decode_from_encoded() bit-for-bit parity with generate() on same seed
   for BOTH v4.4 and v4.3 configs (1x encode across multiple decodes + SR diff_token override).
8. v4.3 & v4.4 weights_only=True checkpoint loading backward compatibility.
9. Strict AST isolation across v4/model/ and audio_ssm.py.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from liquid_mania.v4.audio_ssm import (
    AudioSSMResult,
    beat_recall_gate,
    compute_audio_ssm,
    extract_shared_100hz_features,
)
from liquid_mania.v4.model import (
    ACOUSTIC_DIM_D0_V44,
    ACOUSTIC_DIM_D1_V44,
    CHORD_BOS_ID,
    CHORD_SKIP_ID,
    ENCODER_TIMESCALE_TIERS,
    ENCODER_TIMESCALE_TIERS_M2,
    N_CHORD_CLASSES,
    SSM_KV_DIM_V44,
    STEP_EOS,
    STEP_NOTE,
    STEP_SKIP,
    BarGroupedSSMRecall,
    EncodedSongContext,
    LiquidManiaV4Config,
    LiquidManiaV4Net,
    V4GenerationRequest,
    V4ModelConfig,
    chord_class_to_lane_mask,
    interpolate_encoder_anchor,
    mirror_chord_class,
)
from liquid_mania.v4.model.liquid_encoder import _TIER_SCHEDULE, _resolve_layer_timescales
from liquid_mania.v4.timing.interface import BeatGrid, RedLine

SR: int = 48000


def _synth_kick(n_samples: int, sr: int = SR) -> np.ndarray:
    t = np.arange(n_samples, dtype=np.float64) / float(sr)
    freq = 55.0 + 90.0 * np.exp(-t / 0.018)
    phase = 2.0 * np.pi * np.cumsum(freq) / float(sr)
    env = np.exp(-t / 0.055)
    return (0.8 * env * np.sin(phase)).astype(np.float32)


def _synth_snare(n_samples: int, sr: int = SR, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples, dtype=np.float64) / float(sr)
    noise = rng.standard_normal(n_samples)
    body = np.sin(2.0 * np.pi * 210.0 * t) * np.exp(-t / 0.025)
    wire = noise * np.exp(-t / 0.035)
    # Emphasize high-frequency transient (>300 Hz)
    wire_hp = np.diff(wire, prepend=0.0)
    return (0.45 * body + 0.85 * wire_hp).astype(np.float32)


def _place_hit(buf: np.ndarray, t_ms: float, hit: np.ndarray, gain: float = 1.0, sr: int = SR) -> None:
    i0 = int(round(t_ms * sr / 1000.0))
    if i0 < 0 or i0 >= buf.size:
        return
    i1 = min(buf.size, i0 + hit.size)
    buf[i0:i1] += np.float32(gain) * hit[: i1 - i0]


def _make_small_v44_config(**overrides: Any) -> V4ModelConfig:
    defaults: dict[str, Any] = {
        "trigger_variant": "A3",
        "demucs_variant": "D1",
        "frontend_version": "v4.4",
        "d_model": 64,
        "enc_layers": 2,
        "dec_layers": 2,
        "d_ff": 128,
        "n_heads": 4,
        "d_ptr": 32,
        "q_chunk_size": 16,
        "d_z": 16,
        "ssm_version": "v4.4",
        "use_subframe_anchor_lerp": True,
        "use_aux_future_size_head": True,
        "emit_drop_prob": 0.12,
        "ssm_bar_drop_prob": 0.15,
    }
    defaults.update(overrides)
    return V4ModelConfig(**defaults)


def _make_small_v43_config(**overrides: Any) -> V4ModelConfig:
    defaults: dict[str, Any] = {
        "trigger_variant": "A3",
        "demucs_variant": "D1",
        "frontend_version": "v4.3",
        "d_model": 64,
        "enc_layers": 2,
        "dec_layers": 2,
        "d_ff": 128,
        "n_heads": 4,
        "d_ptr": 32,
        "q_chunk_size": 16,
        "d_z": 16,
    }
    defaults.update(overrides)
    return V4ModelConfig(**defaults)


def _make_synthetic_batch(
    model: LiquidManiaV4Net,
    *,
    bsz: int = 2,
    seq_l: int = 60,
    n_steps: int = 20,
    n_bars: int = 12,
    max_meter: int = 4,
    seed: int = 123,
    matched_prior_beat_sim: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    ac_dim = model.config.acoustic_dim
    acoustic_u = torch.randn((bsz, seq_l, ac_dim), generator=g, dtype=torch.float32) * 0.25
    times_ms = torch.arange(seq_l, dtype=torch.float64).unsqueeze(0).expand(bsz, -1) * 20.0
    # 120 BPM => 500 ms/beat, 2000 ms/bar
    beats = times_ms / 500.0
    enc_lengths = torch.full((bsz,), seq_l, dtype=torch.long)

    # Hierarchical prefix batch
    if model.prefix_vocab.is_hierarchical:
        p_ids_list = [
            model.prefix_vocab.encode_tokens(
                model.prefix_vocab.build_hierarchical_prefix_tokens(
                    "sunny:8.00", "pure_rice", style_major="jacks", style_subtype="chordjacks"
                )
            )
            for _ in range(bsz)
        ]
    else:
        p_ids_list = [
            model.prefix_vocab.encode_tokens(
                model.prefix_vocab.build_prefix_tokens("sunny:8.00", "pure_rice")
            )
            for _ in range(bsz)
        ]
    prefix_ids, prefix_mask = model.prefix_vocab.pad_prefix_batch(p_ids_list)

    step_type = torch.full((bsz, n_steps), STEP_NOTE, dtype=torch.long)
    step_type[:, -1] = STEP_EOS

    # Strictly increasing sub-frame timestamps spanning bars 0..5
    t_after = torch.linspace(25.0, (seq_l - 2) * 20.0 - 5.0, n_steps, dtype=torch.float64).unsqueeze(0).expand(bsz, -1).clone()
    t_after[:, -1] = t_after[:, -2]
    t_before = torch.cat([torch.full((bsz, 1), -1.0, dtype=torch.float64), t_after[:, :-1]], dim=1)
    b_after = t_after / 500.0
    b_before = t_before / 500.0

    target_k = torch.floor(t_after / 20.0).to(dtype=torch.long).clamp(0, seq_l - 2)
    chord_class = torch.randint(0, N_CHORD_CLASSES, (bsz, n_steps), generator=g, dtype=torch.long)
    sustain_gate = torch.zeros((bsz, n_steps, 4), dtype=torch.bool)
    dur_beats = torch.zeros((bsz, n_steps, 4), dtype=torch.float32)

    # Place notes across bar 0 and bar 4 (matched to prior bar 0!) so SSM recall is active
    step_bars = torch.zeros((bsz, n_steps), dtype=torch.long)
    half = n_steps // 2
    step_bars[:, half:] = 4
    step_beat_in_bar = torch.linspace(0.0, 3.75, n_steps, dtype=torch.float32).unsqueeze(0).expand(bsz, -1).clone()
    step_beat_in_bar[:, :half] = torch.linspace(0.0, 3.5, half, dtype=torch.float32)
    step_beat_in_bar[:, half:] = torch.linspace(0.0, 3.5, n_steps - half, dtype=torch.float32)
    step_meter = torch.full((bsz, n_steps), float(max_meter), dtype=torch.float32)

    ssm_prior_bar = torch.full((bsz, n_bars), -1, dtype=torch.long)
    ssm_prior_bar[:, 4] = 0
    ssm_prior_sim = torch.zeros((bsz, n_bars), dtype=torch.float32)
    ssm_prior_sim[:, 4] = 0.98
    ssm_novelty = torch.zeros((bsz, n_bars), dtype=torch.float32)
    ssm_novelty[:, 4] = 1.6
    ssm_n_bars = torch.full((bsz,), n_bars, dtype=torch.long)

    if matched_prior_beat_sim is None:
        beat_sim = torch.zeros((bsz, n_bars, max_meter), dtype=torch.float32)
        beat_sim[:, 4, 0] = 0.99
        beat_sim[:, 4, 1] = 0.97
        beat_sim[:, 4, 2] = 0.90  # g_beat == 0.0
        beat_sim[:, 4, 3] = 0.85  # g_beat == 0.0
    else:
        beat_sim = matched_prior_beat_sim

    batch: dict[str, torch.Tensor] = {
        "acoustic_u": acoustic_u,
        "times_ms": times_ms,
        "beats": beats,
        "enc_lengths": enc_lengths,
        "prefix_ids": prefix_ids,
        "prefix_mask": prefix_mask,
        "step_type": step_type,
        "target_k": target_k,
        "k_anchor": target_k,
        "t_before_ms": t_before,
        "t_after_ms": t_after,
        "b_before": b_before,
        "b_after": b_after,
        "chord_class": chord_class,
        "sustain_gate": sustain_gate,
        "dur_beats": dur_beats,
        "step_bars": step_bars,
        "step_beat_in_bar": step_beat_in_bar,
        "step_meter": step_meter,
        "ssm_matched_prior_bar": ssm_prior_bar,
        "ssm_matched_prior_sim": ssm_prior_sim,
        "ssm_matched_prior_beat_sim": beat_sim,
        "ssm_novelty": ssm_novelty,
        "ssm_n_bars": ssm_n_bars,
    }
    if model.decoder.section_style_emb is not None:
        batch["step_section_ids"] = torch.zeros((bsz, n_steps, 3), dtype=torch.long)
    return batch


def _build_5ch_test_track(duration_sec: float = 4.0, sr: int = SR) -> tuple[np.ndarray, BeatGrid]:
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    bg = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=150.0, meter=4)])  # 400 ms/beat, 1600 ms/bar
    kick = _synth_kick(int(0.08 * sr), sr=sr)
    snare = _synth_snare(int(0.08 * sr), sr=sr)
    drums = np.zeros(n, dtype=np.float32)
    for beat_i in range(int(duration_sec * 150.0 / 60.0)):
        t_ms = beat_i * 400.0
        _place_hit(drums, t_ms, kick, gain=0.9, sr=sr)
        if beat_i % 2 == 1:
            _place_hit(drums, t_ms + 200.0, snare, gain=0.7, sr=sr)
    bass = (0.25 * np.sin(2.0 * np.pi * 80.0 * t)).astype(np.float32)
    other = (0.20 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    vocals = np.zeros(n, dtype=np.float32)
    mix = (drums + bass + other).astype(np.float32)
    wav_5ch = np.stack([mix, drums, bass, vocals, other], axis=0)
    return wav_5ch, bg


# ---------------------------------------------------------------------------
# 1. Stem-Aware Audio-SSM & Beat Recall Gate Tests
# ---------------------------------------------------------------------------


class TestAudioSSMV44:
    def test_beat_recall_gate_exact_piecewise_values(self) -> None:
        vals = np.array([0.0, 0.90, 0.92, 0.95, 0.98, 0.995, 1.0], dtype=np.float32)
        g = beat_recall_gate(vals, low=0.92, high=0.98)
        assert g.dtype == np.float32
        np.testing.assert_allclose(g, [0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0], atol=1e-6)

    def test_stem_aware_bar_matching_and_per_beat_fill_discrimination(self) -> None:
        # 12 bars at 180 BPM (333.33 ms/beat, 1333.33 ms/bar -> 16.0 s)
        bpm = 180.0
        beat_ms = 60000.0 / bpm
        bar_ms = 4.0 * beat_ms
        n_bars = 12
        dur_sec = (n_bars * bar_ms) / 1000.0
        n = int(round(dur_sec * SR))
        t = np.arange(n, dtype=np.float64) / float(SR)
        bg = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=bpm, meter=4)])

        kick = _synth_kick(int(0.07 * SR), sr=SR)
        snare = _synth_snare(int(0.07 * SR), sr=SR)

        # Constant harmonic pad across Bars 1..11 (Bar 0 is a distinct intro so Bar 9/10 match interior bars cleanly)
        pad = (
            0.25 * np.sin(2.0 * np.pi * 220.0 * t)
            + 0.20 * np.sin(2.0 * np.pi * 330.0 * t)
            + 0.15 * np.sin(2.0 * np.pi * 440.0 * t)
        ).astype(np.float32)
        n_bar0 = int(round((bar_ms / 1000.0) * SR))
        pad[:n_bar0] = (0.20 * np.sin(2.0 * np.pi * 587.33 * t[:n_bar0])).astype(np.float32)

        drums = np.zeros(n, dtype=np.float32)
        for b in range(n_bars):
            t0 = b * bar_ms
            for bi in range(4):
                _place_hit(drums, t0 + bi * beat_ms, kick, gain=0.85, sr=SR)
                _place_hit(drums, t0 + (bi + 0.5) * beat_ms, snare, gain=0.55, sr=SR)
            # Bar 10 gets subtle JUNE-style -6 dB .75 double-1/4th snare fills ONLY on Beats 2 & 3
            # while Beats 0 & 1 remain identical to prior bars -> bar still matches, but Beats 2-3 gate to 0!
            if b == 10:
                for sub_frac in (2.75, 3.75):
                    _place_hit(drums, t0 + sub_frac * beat_ms, snare, gain=0.45, sr=SR)

        mix = (pad + drums).astype(np.float32)
        ssm = compute_audio_ssm(mix, bg, sample_rate=SR, drums_waveform=drums)

        assert ssm.matched_prior_beat_sim is not None
        assert ssm.matched_prior_beat_sim.shape == (n_bars, 4)
        assert ssm.matched_prior_beat_sim.dtype == np.float32
        assert np.all((ssm.matched_prior_beat_sim >= 0.0) & (ssm.matched_prior_beat_sim <= 1.0))

        # Bar 9 is completely identical to earlier clean bars -> all 4 beats must score ~1.0 -> gate ~1.0
        assert int(ssm.matched_prior_bar[9]) >= 0
        assert np.all(ssm.matched_prior_beat_sim[9] >= 0.98)
        assert np.all(beat_recall_gate(ssm.matched_prior_beat_sim[9]) >= 0.95)

        # Bar 10 matches a clean prior bar (0..2), so Beats 0-1 are identical (~1.0)
        # while fill Beats 2-3 drop sharply (< 0.92 -> g_beat == 0.0!)
        assert int(ssm.matched_prior_bar[10]) >= 0
        b10_sim = ssm.matched_prior_beat_sim[10]
        assert float(b10_sim[0]) >= 0.98 and float(b10_sim[1]) >= 0.98
        assert float(b10_sim[2]) < 0.92 and float(b10_sim[3]) < 0.92
        g10 = beat_recall_gate(b10_sim)
        assert float(g10[0]) >= 0.95 and float(g10[1]) >= 0.95
        assert float(g10[2]) == 0.0 and float(g10[3]) == 0.0

    def test_drums_descriptor_prefers_matching_fill_bar_over_empty_bar(self) -> None:
        # 12 bars at 180 BPM: Bar 2 and Bar 10 BOTH share the same snare fill (rest are kick-only).
        # With drums_waveform (0.35 weight), Bar 10 MUST match Bar 2 (matching fill), not empty Bar 0/1!
        bpm = 180.0
        beat_ms = 60000.0 / bpm
        bar_ms = 4.0 * beat_ms
        n_bars = 12
        n = int(round((n_bars * bar_ms) / 1000.0 * SR))
        t = np.arange(n, dtype=np.float64) / float(SR)
        bg = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=bpm, meter=4)])
        kick = _synth_kick(int(0.07 * SR), sr=SR)
        snare = _synth_snare(int(0.07 * SR), sr=SR)
        pad = (0.30 * np.sin(2.0 * np.pi * 220.0 * t) + 0.25 * np.sin(2.0 * np.pi * 330.0 * t)).astype(np.float32)
        drums = np.zeros(n, dtype=np.float32)
        for b in range(n_bars):
            t0 = b * bar_ms
            for bi in range(4):
                _place_hit(drums, t0 + bi * beat_ms, kick, gain=0.85, sr=SR)
            if b in (2, 10):
                for sub_frac in (2.25, 2.50, 2.75, 3.25, 3.50, 3.75):
                    _place_hit(drums, t0 + sub_frac * beat_ms, snare, gain=0.95, sr=SR)
        mix = (pad + drums).astype(np.float32)
        ssm = compute_audio_ssm(mix, bg, sample_rate=SR, drums_waveform=drums)
        assert int(ssm.matched_prior_bar[10]) == 2, f"Expected Bar 10 to match fill Bar 2, got {ssm.matched_prior_bar[10]}"
        assert ssm.matched_prior_beat_sim is not None
        assert np.all(ssm.matched_prior_beat_sim[10] >= 0.98)

    def test_audio_ssm_graceful_fallback_without_drums_and_non44_meter(self) -> None:
        bpm = 160.0
        beat_ms = 60000.0 / bpm
        bar_ms = 5.0 * beat_ms  # 5/4 time signature
        n_bars = 10
        dur_sec = (n_bars * bar_ms) / 1000.0
        n = int(round(dur_sec * SR))
        t = np.arange(n, dtype=np.float64) / float(SR)
        bg = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=bpm, meter=5)])
        wav = (0.3 * np.sin(2.0 * np.pi * 260.0 * t) + 0.15 * np.sin(2.0 * np.pi * 520.0 * t)).astype(np.float32)

        ssm_mix = compute_audio_ssm(wav, bg, sample_rate=SR, drums_waveform=None)
        assert ssm_mix.matched_prior_beat_sim is not None
        assert ssm_mix.matched_prior_beat_sim.shape == (n_bars, 5)
        assert np.all(np.isfinite(ssm_mix.matched_prior_beat_sim))

        # Spectral-only fallback (waveform=None)
        spec = extract_shared_100hz_features(wav, sample_rate=SR)
        ssm_spec = compute_audio_ssm(None, bg, sample_rate=SR, spectral=spec)
        assert ssm_spec.matched_prior_beat_sim is not None
        assert ssm_spec.matched_prior_beat_sim.shape == (n_bars, 5)

        # Silent fallback
        ssm_sil = compute_audio_ssm(np.zeros(SR, dtype=np.float32), bg, sample_rate=SR, drums_waveform=np.zeros(SR, dtype=np.float32))
        assert ssm_sil.matched_prior_beat_sim is not None
        assert np.all(ssm_sil.matched_prior_beat_sim == 0.0)


# ---------------------------------------------------------------------------
# 2. M2 Encoder Timescale Schedule & ~23.2M Param Budget
# ---------------------------------------------------------------------------


class TestM2EncoderAndConfig:
    def test_m2_8_layer_timescale_schedule_and_6_layer_compat(self) -> None:
        sched_8 = _resolve_layer_timescales(8)
        assert tuple(sched_8) == ENCODER_TIMESCALE_TIERS_M2
        assert len(sched_8) == 8
        # 3 Fast (2-50 ms) + 3 Mid (0.1-1.5 s) + 2 Slow (2-30 s)
        assert sched_8[0:3] == [_TIER_SCHEDULE[0]] * 3
        assert sched_8[3:6] == [_TIER_SCHEDULE[1]] * 3
        assert sched_8[6:8] == [_TIER_SCHEDULE[2]] * 2

        # v4.3 6-layer schedule 100% preserved (2 Fast + 2 Mid + 2 Slow)
        sched_6 = _resolve_layer_timescales(6)
        assert tuple(sched_6) == ENCODER_TIMESCALE_TIERS
        assert sched_6[0:2] == [_TIER_SCHEDULE[0]] * 2
        assert sched_6[2:4] == [_TIER_SCHEDULE[1]] * 2
        assert sched_6[4:6] == [_TIER_SCHEDULE[2]] * 2

    def test_m2_param_count_and_config_alias(self) -> None:
        assert LiquidManiaV4Config is V4ModelConfig
        cfg_d1 = V4ModelConfig.v44_m2()
        assert cfg_d1.acoustic_dim == ACOUSTIC_DIM_D1_V44 == 441
        assert cfg_d1.enc_layers == 8
        assert cfg_d1.dec_layers == 3
        assert cfg_d1.d_model == 384
        assert cfg_d1.has_section_channel is True
        assert cfg_d1.resolved_ssm_version == "v4.4"
        assert cfg_d1.has_subframe_anchor_lerp is True
        assert cfg_d1.has_aux_future_size_head is True
        assert cfg_d1.resolved_emit_drop_prob == pytest.approx(0.12)
        assert cfg_d1.resolved_ssm_bar_drop_prob == pytest.approx(0.15)

        cfg_d0 = V4ModelConfig.v44_m2(demucs_variant="D0")
        assert cfg_d0.acoustic_dim == ACOUSTIC_DIM_D0_V44 == 233

        model = LiquidManiaV4Net(cfg_d1)
        assert model.prefix_vocab.is_hierarchical is True
        assert len(model.encoder.layers) == 8
        assert len(model.decoder.layers) == 3

        total_params = sum(p.numel() for p in model.parameters())
        enc_params = sum(p.numel() for p in model.encoder.parameters())
        dec_params = sum(p.numel() for p in model.decoder.parameters())
        assert 22_000_000 <= total_params <= 25_000_000, (
            f"M2 total params {total_params:,} outside [22M, 25M] (enc={enc_params:,}, dec={dec_params:,})"
        )
        assert 13_000_000 <= enc_params <= 16_000_000
        assert 8_000_000 <= dec_params <= 9_800_000


# ---------------------------------------------------------------------------
# 3. 441D / 233D Forward + Backward Gradient Flow
# ---------------------------------------------------------------------------


class TestV44ForwardBackward:
    @pytest.mark.parametrize("demucs_variant", ["D1", "D0"])
    def test_v44_forward_backward_gradients_finite(self, demucs_variant: str) -> None:
        torch.manual_seed(44)
        cfg = _make_small_v44_config(demucs_variant=demucs_variant, emit_drop_prob=0.35, ssm_bar_drop_prob=0.0)
        model = LiquidManiaV4Net(cfg).train()
        batch = _make_synthetic_batch(model, bsz=2, seq_l=64, n_steps=24, seed=44)

        out = model(batch)
        assert "aux_future_size_logits" in out
        assert tuple(out["aux_future_size_logits"].shape) == (2, 24, 2, 4)

        loss = (
            out["pointer_nll"].mean()
            + out["alpha_pred"].mean()
            + out["logits_chord"].mean()
            + out["logits_sustain_gate"].mean()
            + out["dur_beats_pred"].mean()
            + out["logits_hitsound"].mean()
            + out["logits_volume"].mean()
            + out["aux_future_size_logits"].mean()
        )
        assert torch.isfinite(loss)
        loss.backward()

        # Verify zero NaN/Inf across all parameters and non-zero grads on every new v4.4 module
        for name, param in model.named_parameters():
            if param.grad is not None:
                assert torch.isfinite(param.grad).all(), f"Non-finite grad in {name}"

        for attr_name, param in [
            ("aux_future_size_head.weight", model.decoder.aux_future_size_head.weight),  # type: ignore[union-attr]
            ("chord_drop_emb", model.decoder.chord_drop_emb),
            ("ssm_recall.enc_kv_proj.weight", model.decoder.ssm_recall.enc_kv_proj.weight),  # type: ignore[union-attr]
            ("ssm_recall.q_sim_proj.weight", model.decoder.ssm_recall.q_sim_proj.weight),  # type: ignore[union-attr]
            ("ssm_recall.mirror_toggle.weight", model.decoder.ssm_recall.mirror_toggle.weight),  # type: ignore[union-attr]
        ]:
            assert param is not None and param.grad is not None, f"Missing grad on {attr_name}"
            assert float(param.grad.abs().sum()) > 0.0, f"Zero grad on {attr_name}"


# ---------------------------------------------------------------------------
# 4. Sub-Frame Anchor Lerp & Forward vs Generate/Rollout/CUDA-Graph Parity
# ---------------------------------------------------------------------------


class TestSubframeAnchorLerpAndParity:
    def test_interpolate_encoder_anchor_exact_math(self) -> None:
        enc = torch.tensor(
            [[[0.0, 10.0], [10.0, 20.0], [30.0, 50.0]]], dtype=torch.float32
        )  # (1, 3, 2)
        times = torch.tensor([[0.0, 10.0, 20.0]], dtype=torch.float64)
        k_star = torch.tensor([[0, 0, 0, 1, 2]], dtype=torch.long)
        t_cur = torch.tensor([[0.0, 2.5, 10.0, 15.0, 25.0]], dtype=torch.float64)

        out = interpolate_encoder_anchor(enc, times, k_star, t_cur)
        expected = torch.tensor(
            [[[0.0, 10.0], [2.5, 12.5], [10.0, 20.0], [20.0, 35.0], [30.0, 50.0]]],
            dtype=torch.float32,
        )
        torch.testing.assert_close(out, expected, atol=1e-6, rtol=1e-6)

    def test_interpolate_encoder_anchor_padded_batch_invariance_and_forward_kwarg_override(self) -> None:
        # 1) Padded batch invariance: L_b=20 padded to L=40 with zeroed pad frames and replicated t_{L_b-1}
        torch.manual_seed(129)
        enc_unpad = torch.randn((1, 20, 64), dtype=torch.float32)
        times_unpad = torch.arange(20, dtype=torch.float64).unsqueeze(0) * 10.0
        k_q = torch.tensor([[0, 10, 19]], dtype=torch.long)
        t_q = torch.tensor([[5.0, 105.0, 210.0]], dtype=torch.float64)  # 210 ms > t[19] = 190 ms!

        enc_pad = torch.cat([enc_unpad, torch.zeros((1, 20, 64), dtype=torch.float32)], dim=1)
        times_pad = torch.cat([times_unpad, torch.full((1, 20), 190.0, dtype=torch.float64)], dim=1)
        lengths = torch.tensor([20], dtype=torch.long)

        anc_unpad = interpolate_encoder_anchor(enc_unpad, times_unpad, k_q, t_q)
        anc_pad = interpolate_encoder_anchor(enc_pad, times_pad, k_q, t_q, lengths=lengths)
        assert torch.equal(anc_pad, anc_unpad), "Padded frames must never bleed into interpolated anchor!"

        # End-to-end decoder pad invariance on late step past L_b-1
        cfg = _make_small_v44_config(demucs_variant="D0", emit_drop_prob=0.0, ssm_bar_drop_prob=0.0)
        model = LiquidManiaV4Net(cfg).eval()
        batch_u = _make_synthetic_batch(model, bsz=1, seq_l=20, n_steps=8, seed=129)
        batch_u["k_anchor"][0, -2:] = 19
        batch_u["t_after_ms"][0, -2:] = 420.0  # > t[19] = 380 ms

        batch_p = {k: v.clone() for k, v in batch_u.items()}
        batch_p["acoustic_u"] = torch.cat(
            [batch_u["acoustic_u"], torch.zeros((1, 20, cfg.acoustic_dim), dtype=torch.float32)], dim=1
        )
        batch_p["times_ms"] = torch.cat(
            [batch_u["times_ms"], batch_u["times_ms"][:, -1:].expand(1, 20)], dim=1
        )
        batch_p["beats"] = torch.cat(
            [batch_u["beats"], batch_u["beats"][:, -1:].expand(1, 20)], dim=1
        )
        batch_p["enc_lengths"] = torch.tensor([20], dtype=torch.long)

        with torch.no_grad():
            out_u = model(batch_u)
            out_p = model(batch_p)
        torch.testing.assert_close(out_p["logits_chord"], out_u["logits_chord"], atol=1e-5, rtol=1e-5)

        # 2) LiquidManiaV4Net.forward(..., matched_prior_beat_sim=...) explicit kwarg ALWAYS overrides batch key
        beat_sim_hi = torch.full_like(batch_u["ssm_matched_prior_beat_sim"], 0.99)
        beat_sim_lo = torch.zeros_like(batch_u["ssm_matched_prior_beat_sim"])
        batch_with_lo = dict(batch_u, ssm_matched_prior_beat_sim=beat_sim_lo)
        batch_with_none: dict[str, Any] = dict(batch_u, ssm_matched_prior_beat_sim=None)
        batch_with_hi = dict(batch_u, ssm_matched_prior_beat_sim=beat_sim_hi)
        with torch.no_grad():
            ref_hi = model(batch_with_hi)["logits_chord"]
            ref_lo = model(batch_with_lo)["logits_chord"]
            ovr_from_lo = model(batch_with_lo, matched_prior_beat_sim=beat_sim_hi)["logits_chord"]
            ovr_from_none = model(batch_with_none, matched_prior_beat_sim=beat_sim_hi)["logits_chord"]
        assert not torch.allclose(ref_hi, ref_lo), "Expected beat_sim=0.99 vs 0.0 to differ"
        assert torch.equal(ovr_from_lo, ref_hi), "Explicit matched_prior_beat_sim kwarg must override batch key!"
        assert torch.equal(ovr_from_none, ref_hi), "Explicit matched_prior_beat_sim kwarg must override None batch key!"

    def test_rollout_vs_forward_exact_parity_with_lerp_and_beat_gated_ssm(self) -> None:
        torch.manual_seed(99)
        cfg = _make_small_v44_config(demucs_variant="D1", ssm_bar_drop_prob=0.0, emit_drop_prob=0.0)
        model = LiquidManiaV4Net(cfg).eval()

        wav_5ch, bg = _build_5ch_test_track(duration_sec=8.0)
        req = V4GenerationRequest(
            waveform=wav_5ch,
            beat_grid=bg,
            diff_token="sunny:8.00",
            rc_ln_mode="pure_rice",
            style_major="jacks",
            cfg_scale=1.0,
            temperature=0.85,
            top_p=1.0,
            seed=77,
        )
        ctx = model.encode_song(req)
        # Ensure SSM has an active prior bar with mixed beat gates (some g_beat > 0, some g_beat == 0)
        n_bars = ctx.audio_ssm.matched_prior_bar.size
        prior_bar = np.full(n_bars, -1, dtype=np.int32)
        prior_sim = np.zeros(n_bars, dtype=np.float32)
        beat_sim = np.zeros((n_bars, 4), dtype=np.float32)
        for b in range(2, n_bars):
            prior_bar[b] = 0
            prior_sim[b] = 0.97
            beat_sim[b] = [0.99, 0.95, 0.90, 0.85]
        forced_ssm = AudioSSMResult(
            matched_prior_bar=prior_bar,
            matched_prior_sim=prior_sim,
            adjacent_bar_sim=ctx.audio_ssm.adjacent_bar_sim,
            novelty=ctx.audio_ssm.novelty,
            matched_prior_beat_sim=beat_sim,
        )

        trajs = model.rollout_from_encoded(
            enc_out=ctx.enc_out,
            times_ms_np=ctx.times_ms_np,
            beats_np=ctx.beats_np,
            t_song_ms=ctx.duration_ms,
            beat_grid=bg,
            audio_ssm=forced_ssm,
            diff_token="sunny:8.00",
            rc_ln_mode="pure_rice",
            style_major="jacks",
            num_rollouts=1,
            temperature=0.85,
            seeds=[123],
            max_steps=40,
            use_cuda_graphs=False,
        )
        tr = trajs[0]
        n_tr = tr.step_type.size
        assert n_tr >= 5

        # Replay exact trajectory through batched decoder.forward() in eval() mode!
        p_ids, p_mask = model.prefix_vocab.pad_prefix_batch(
            [
                model.prefix_vocab.encode_tokens(
                    model.prefix_vocab.build_hierarchical_prefix_tokens(
                        "sunny:8.00", "pure_rice", style_major="jacks"
                    )
                )
            ]
        )
        step_bars = bg.bar_index(tr.t_after_ms).astype(np.int64)
        step_bib = bg.beat_in_bar(tr.t_after_ms).astype(np.float32)
        step_meter = bg.meter_at(tr.t_after_ms).astype(np.float32)

        replay_batch: dict[str, torch.Tensor] = {
            "times_ms": torch.from_numpy(ctx.times_ms_np).unsqueeze(0),
            "beats": torch.from_numpy(ctx.beats_np).unsqueeze(0),
            "enc_lengths": torch.tensor([ctx.times_ms_np.size], dtype=torch.long),
            "prefix_ids": p_ids,
            "prefix_mask": p_mask,
            "step_type": torch.from_numpy(tr.step_type).unsqueeze(0),
            "target_k": torch.from_numpy(tr.target_k).unsqueeze(0),
            "k_anchor": torch.from_numpy(tr.anchor_k).unsqueeze(0),
            "t_before_ms": torch.from_numpy(tr.t_before_ms).unsqueeze(0),
            "t_after_ms": torch.from_numpy(tr.t_after_ms).unsqueeze(0),
            "b_before": torch.from_numpy(tr.b_before).unsqueeze(0),
            "b_after": torch.from_numpy(tr.b_after).unsqueeze(0),
            "chord_class": torch.from_numpy(tr.chord_class).unsqueeze(0),
            "sustain_gate": torch.from_numpy(tr.final_sustain_gate).unsqueeze(0),
            "dur_beats": torch.from_numpy(tr.final_dur_beats).unsqueeze(0),
            "ln_end_beats": torch.from_numpy(tr.final_end_beats).unsqueeze(0),
            "step_bars": torch.from_numpy(step_bars).unsqueeze(0),
            "step_beat_in_bar": torch.from_numpy(step_bib).unsqueeze(0),
            "step_meter": torch.from_numpy(step_meter).unsqueeze(0),
            "ssm_matched_prior_bar": torch.from_numpy(prior_bar.astype(np.int64)).unsqueeze(0),
            "ssm_matched_prior_sim": torch.from_numpy(prior_sim).unsqueeze(0),
            "ssm_matched_prior_beat_sim": torch.from_numpy(beat_sim).unsqueeze(0),
            "ssm_novelty": torch.from_numpy(forced_ssm.novelty).unsqueeze(0),
            "ssm_n_bars": torch.tensor([n_bars], dtype=torch.long),
            "step_section_ids": torch.from_numpy(tr.step_section_ids).unsqueeze(0),  # type: ignore[arg-type]
        }

        with torch.no_grad():
            fwd = model.decoder(ctx.enc_out, replay_batch)

        note_mask = tr.step_type == STEP_NOTE
        if np.any(note_mask):
            # Exact sub-interval time parity
            t_hat_np = fwd["t_hat_ms"][0].cpu().numpy()
            np.testing.assert_allclose(t_hat_np[note_mask], tr.t_after_ms[note_mask], atol=1e-4)

            # Exact chord log-prob parity on non-refractory-masked steps (or hitsound/volume parity across ALL note steps!)
            hs_logp = torch.log_softmax(fwd["logits_hitsound"][0] / 0.85, dim=-1)
            vol_logp = torch.log_softmax(fwd["logits_volume"][0] / 0.85, dim=-1)
            idx_n = torch.from_numpy(np.flatnonzero(note_mask)).long()
            hs_sel = hs_logp[idx_n, torch.from_numpy(tr.target_hitsound[note_mask]).long()].cpu().numpy()
            vol_sel = vol_logp[idx_n, torch.from_numpy(tr.target_volume[note_mask]).long()].cpu().numpy()
            np.testing.assert_allclose(hs_sel, tr.old_logp_hs[note_mask], atol=2e-4)
            np.testing.assert_allclose(vol_sel, tr.old_logp_vol[note_mask], atol=2e-4)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for CUDA Graph parity check")
    def test_cuda_graphs_parity_with_eager_v44(self) -> None:
        torch.manual_seed(404)
        cfg = _make_small_v44_config(demucs_variant="D1")
        model = LiquidManiaV4Net(cfg).to("cuda").eval()
        wav_5ch, bg = _build_5ch_test_track(duration_sec=5.0)
        req = V4GenerationRequest(
            waveform=wav_5ch,
            beat_grid=bg,
            diff_token="sunny:8.00",
            rc_ln_mode="pure_rice",
            style_major="jacks",
            cfg_scale=1.5,
            temperature=0.70,
            seed=2026,
        )
        ctx = model.encode_song(req)
        c_eager = model.decode_from_encoded(ctx, seed=2026, max_steps=48, use_cuda_graphs=False)
        c_graph = model.decode_from_encoded(ctx, seed=2026, max_steps=48, use_cuda_graphs=True)
        c_graph2 = model.decode_from_encoded(ctx, seed=2026, max_steps=48, use_cuda_graphs=True)

        np.testing.assert_allclose(c_graph.note_start_ms, c_eager.note_start_ms, atol=1e-4)
        np.testing.assert_array_equal(c_graph.lanes, c_eager.lanes)
        np.testing.assert_array_equal(c_graph.note_start_ms, c_graph2.note_start_ms)
        np.testing.assert_array_equal(c_graph.lanes, c_graph2.lanes)

        # Regression test (#136): repeated diff_token override (non-base prefix_key) across GC + GPU
        # allocations must keep captured cached_prefix_kv/prefix_mask alive and match eager bit-for-bit!
        import gc

        _ = model.decode_from_encoded(ctx, diff_token="sunny:8.50", seed=101, max_steps=48, use_cuda_graphs=True)
        gc.collect()
        # Overwrite freed CUDA allocator blocks to catch any dangling pointer use-after-free immediately
        _junk = [torch.full((256, 256), 999.0, device="cuda", dtype=torch.float32) for _ in range(16)]
        torch.cuda.synchronize()
        del _junk

        c_ovr_cg = model.decode_from_encoded(
            ctx, diff_token="sunny:8.50", seed=102, max_steps=48, use_cuda_graphs=True
        )
        c_ovr_eg = model.decode_from_encoded(
            ctx, diff_token="sunny:8.50", seed=102, max_steps=48, use_cuda_graphs=False
        )
        np.testing.assert_array_equal(c_ovr_cg.note_start_ms, c_ovr_eg.note_start_ms)
        np.testing.assert_array_equal(c_ovr_cg.note_end_ms, c_ovr_eg.note_end_ms)
        np.testing.assert_array_equal(c_ovr_cg.lanes, c_ovr_eg.lanes)
        np.testing.assert_array_equal(c_ovr_cg.hitsound, c_ovr_eg.hitsound)
        np.testing.assert_array_equal(c_ovr_cg.volume, c_ovr_eg.volume)


# ---------------------------------------------------------------------------
# 5. BarGroupedSSMRecall v4.4: Zero Perturbation @ g_beat == 0 & Mirror 0123<->3210
# ---------------------------------------------------------------------------


class TestBeatGatedSSMAndMirror:
    def test_mirror_chord_class_0123_to_3210_involution(self) -> None:
        for cid in range(N_CHORD_CLASSES):
            lanes = chord_class_to_lane_mask(torch.tensor(cid)).tolist()
            mir_cid = mirror_chord_class(cid)
            assert isinstance(mir_cid, int)
            mir_lanes = chord_class_to_lane_mask(torch.tensor(mir_cid)).tolist()
            assert mir_lanes == list(reversed(lanes)), f"cid={cid}: {lanes} vs {mir_lanes}"
            assert mirror_chord_class(mir_cid) == cid
        assert mirror_chord_class(CHORD_BOS_ID) == CHORD_BOS_ID
        assert mirror_chord_class(CHORD_SKIP_ID) == CHORD_SKIP_ID

        t_in = torch.arange(N_CHORD_CLASSES + 2, dtype=torch.long)
        t_out = mirror_chord_class(t_in)
        assert isinstance(t_out, torch.Tensor)
        assert torch.equal(mirror_chord_class(t_out), t_in)

    def test_g_beat_zero_strict_zero_perturbation_and_query_injection(self) -> None:
        torch.manual_seed(55)
        ssm = BarGroupedSSMRecall(d_model=64, n_heads=4, dropout_p=0.0, ssm_version="v4.4").eval()
        assert ssm.kv_dim == SSM_KV_DIM_V44 == 208

        # 1) recall_step: g_beat == 0.0 -> exact 0.0 perturbation
        h = torch.randn(2, 64)
        em = torch.randn(1, 5, 144)
        em_mir = torch.randn(1, 5, 144)
        e_anc = torch.randn(1, 5, 64)
        bib = torch.tensor([[0.0, 0.5, 1.0, 2.0, 3.0]])
        meter = torch.full((1, 5), 4.0)
        kv_src = ssm.build_kv_source(em, bib, meter, e_anc_prior=e_anc, emit_emb_mirror=em_mir)
        assert tuple(kv_src.shape) == (1, 5, 2, 208)
        cached_kv = ssm.project_kv(kv_src)
        assert len(cached_kv) == 4

        out_zero = ssm.recall_step(h, cached_kv, sim_weight=0.99, g_beat=0.0)
        assert torch.equal(out_zero, h), "g_beat == 0.0 MUST produce strictly 0.0 perturbation!"

        # Varying sim_bar with g_beat == 1.0 changes output via [g_beat, sim_bar] query injection
        out_s1 = ssm.recall_step(h, cached_kv, sim_weight=0.95, g_beat=1.0)
        out_s2 = ssm.recall_step(h, cached_kv, sim_weight=0.50, g_beat=1.0)
        assert not torch.allclose(out_s1, h)
        assert not torch.allclose(out_s1, out_s2), "[g_beat, sim_bar] query injection must influence output!"

        # Mirror channel affects output when emit_emb_mirror changes
        kv_src_alt = ssm.build_kv_source(em, bib, meter, e_anc_prior=e_anc, emit_emb_mirror=-em_mir)
        out_alt = ssm.recall_step(h, ssm.project_kv(kv_src_alt), sim_weight=0.95, g_beat=1.0)
        assert not torch.allclose(out_s1, out_alt), "Mirror channel must contribute to v4.4 recall!"

        # 2) Parallel forward(): beats with beat_sim <= 0.92 (g_beat == 0.0) get EXACT 0.0 delta,
        # while beats with beat_sim >= 0.98 (g_beat == 1.0) receive non-zero recall!
        bsz, n_steps = 1, 8
        h_seq = torch.randn(bsz, n_steps, 64)
        emit_seq = torch.randn(bsz, n_steps, 144)
        emit_mir_seq = torch.randn(bsz, n_steps, 144)
        e_anc_seq = torch.randn(bsz, n_steps, 64)
        is_note = torch.ones((bsz, n_steps), dtype=torch.bool)
        step_bars = torch.tensor([[0, 0, 0, 0, 4, 4, 4, 4]], dtype=torch.long)
        step_bib = torch.tensor([[0.1, 1.1, 2.1, 3.1, 0.1, 1.1, 2.1, 3.1]], dtype=torch.float32)
        step_meter = torch.full((bsz, n_steps), 4.0)
        prior_bar = torch.tensor([[-1, -1, -1, -1, 0]], dtype=torch.long)
        prior_sim = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.99]], dtype=torch.float32)
        beat_sim = torch.zeros((bsz, 5, 4), dtype=torch.float32)
        beat_sim[0, 4] = torch.tensor([0.99, 0.97, 0.92, 0.85])  # Beats 2 & 3 => g_beat == 0.0!
        n_bars_t = torch.tensor([5], dtype=torch.long)

        out_seq = ssm(
            h_seq,
            emit_seq,
            is_note,
            step_bars,
            step_bib,
            step_meter,
            prior_bar,
            prior_sim,
            n_bars_t,
            e_anchor=e_anc_seq,
            emit_emb_mirror=emit_mir_seq,
            ssm_matched_prior_beat_sim=beat_sim,
        )
        # Bar 0 (no prior): unchanged
        assert torch.equal(out_seq[:, :4], h_seq[:, :4])
        # Bar 4 Beats 0-1 (g_beat > 0): changed!
        assert not torch.allclose(out_seq[:, 4], h_seq[:, 4])
        assert not torch.allclose(out_seq[:, 5], h_seq[:, 5])
        # Bar 4 Beats 2-3 (g_beat == 0.0): STRICTLY 0.0 perturbation!
        assert torch.equal(out_seq[:, 6], h_seq[:, 6])
        assert torch.equal(out_seq[:, 7], h_seq[:, 7])


# ---------------------------------------------------------------------------
# 6. aux_future_size_head & emit_emb_prev Dropout Train-Only Behavior
# ---------------------------------------------------------------------------


class TestAuxHeadAndEmitDrop:
    def test_emit_drop_train_only_and_disabled_in_eval(self) -> None:
        torch.manual_seed(66)
        cfg = _make_small_v44_config(emit_drop_prob=0.50, ssm_bar_drop_prob=0.0)
        model = LiquidManiaV4Net(cfg)
        batch = _make_synthetic_batch(model, bsz=2, seq_l=48, n_steps=24, seed=66)

        # In eval(): mutating chord_drop_emb MUST have ZERO effect!
        model.eval()
        with torch.no_grad():
            out_e1 = model(batch)["logits_chord"].clone()
            assert model.decoder.chord_drop_emb is not None
            model.decoder.chord_drop_emb.add_(50.0)
            out_e2 = model(batch)["logits_chord"].clone()
        assert torch.equal(out_e1, out_e2), "emit_drop MUST be strictly disabled in eval()!"

        # In train(): emit_drop IS active -> perturbing chord_drop_emb changes logits on dropped steps!
        model.train()
        torch.manual_seed(1001)
        out_t1 = model(batch)["logits_chord"].detach().clone()
        with torch.no_grad():
            model.decoder.chord_drop_emb.add_(50.0)
        torch.manual_seed(1001)
        out_t2 = model(batch)["logits_chord"].detach().clone()
        assert not torch.allclose(out_t1, out_t2), "emit_drop MUST be active in train()!"

    def test_aux_future_size_head_zero_inference_overhead(self) -> None:
        torch.manual_seed(77)
        cfg = _make_small_v44_config()
        model = LiquidManiaV4Net(cfg).eval()
        assert model.decoder.aux_future_size_head is not None

        calls = 0

        def _hook(_mod: Any, _inp: Any, _out: Any) -> None:
            nonlocal calls
            calls += 1

        handle = model.decoder.aux_future_size_head.register_forward_hook(_hook)
        try:
            wav_5ch, bg = _build_5ch_test_track(duration_sec=3.0)
            req = V4GenerationRequest(
                waveform=wav_5ch,
                beat_grid=bg,
                diff_token="sunny:8.00",
                rc_ln_mode="pure_rice",
                style_major="stream",
                seed=7,
            )
            _ = model.generate(req, max_steps=16)
            assert calls == 0, f"aux_future_size_head must NOT run during inference (got {calls} calls)"

            batch = _make_synthetic_batch(model, bsz=1, seq_l=32, n_steps=12)
            out = model(batch)
            assert calls == 1
            assert tuple(out["aux_future_size_logits"].shape) == (1, 12, 2, 4)
        finally:
            handle.remove()


# ---------------------------------------------------------------------------
# 7. encode_song() + decode_from_encoded() Bit-for-Bit Parity & 1x Encode
# ---------------------------------------------------------------------------


class TestEncodeDecodeSplitParity:
    @pytest.mark.parametrize("version", ["v4.4", "v4.3"])
    def test_encode_decode_matches_generate_bit_for_bit_and_encodes_once(
        self, version: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        torch.manual_seed(88)
        cfg = _make_small_v44_config() if version == "v4.4" else _make_small_v43_config()
        model = LiquidManiaV4Net(cfg).eval()
        wav_5ch, bg = _build_5ch_test_track(duration_sec=4.0)
        req = V4GenerationRequest(
            waveform=wav_5ch,
            beat_grid=bg,
            diff_token="sunny:8.50",
            rc_ln_mode="pure_rice",
            style_major="jacks",
            style_subtype="chordjacks",
            cfg_scale=1.5,
            temperature=0.70,
            seed=42,
        )

        # Reference generate()
        c_gen = model.generate(req, max_steps=32)

        # Spy encode() count across 1x encode_song + 3x decode_from_encoded (incl. diff_token override!)
        encode_calls = 0
        orig_encode = model.encode

        def _spy_encode(*args: Any, **kwargs: Any) -> torch.Tensor:
            nonlocal encode_calls
            encode_calls += 1
            return orig_encode(*args, **kwargs)

        monkeypatch.setattr(model, "encode", _spy_encode)

        ctx = model.encode_song(req)
        assert isinstance(ctx, EncodedSongContext)
        assert encode_calls == 1
        assert ctx.audio_ssm.matched_prior_beat_sim is not None

        c_dec1 = model.decode_from_encoded(ctx, seed=42, temperature=0.70, max_steps=32)
        c_dec2 = model.decode_from_encoded(ctx, seed=42, temperature=0.70, max_steps=32)
        c_comp = model.decode_from_encoded(ctx, diff_token="sunny:9.00", seed=99, temperature=0.45, max_steps=32)

        assert encode_calls == 1, f"encode() MUST be called exactly 1x, got {encode_calls}"

        # Bit-for-bit parity with generate() across repeated decodes from same ctx
        for c_test in (c_dec1, c_dec2):
            np.testing.assert_array_equal(c_test.note_start_ms, c_gen.note_start_ms)
            np.testing.assert_array_equal(c_test.note_end_ms, c_gen.note_end_ms)
            np.testing.assert_array_equal(c_test.lanes, c_gen.lanes)
            np.testing.assert_array_equal(c_test.hitsound, c_gen.hitsound)
            np.testing.assert_array_equal(c_test.volume, c_gen.volume)
            assert c_test.metadata == c_gen.metadata

        assert c_comp.metadata["diff_token"] == "sunny:9.00"
        assert c_comp.metadata["temperature"] == pytest.approx(0.45)


# ---------------------------------------------------------------------------
# 8. v4.3 & v4.4 Checkpoint Compatibility
# ---------------------------------------------------------------------------


class TestCheckpointBackwardCompat:
    def test_v43_legacy_checkpoint_and_v44_checkpoint_roundtrip(self, tmp_path: Path) -> None:
        torch.manual_seed(303)
        # 1) Simulate a strict legacy v4.3 checkpoint whose model_config dict has ZERO v4.4 keys!
        cfg43 = _make_small_v43_config()
        m43 = LiquidManiaV4Net(cfg43).eval()
        assert m43.decoder.aux_future_size_head is None
        assert m43.decoder.chord_drop_emb is None
        assert m43.decoder.ssm_recall.is_v44 is False
        assert m43.decoder.use_subframe_anchor_lerp is False

        legacy_ckpt_path = tmp_path / "legacy_v43.pt"
        m43.save_checkpoint(legacy_ckpt_path)
        payload = torch.load(legacy_ckpt_path, map_location="cpu", weights_only=True)
        for v44_key in (
            "ssm_version",
            "use_subframe_anchor_lerp",
            "use_aux_future_size_head",
            "emit_drop_prob",
            "ssm_bar_drop_prob",
        ):
            payload["model_config"].pop(v44_key, None)
        torch.save(payload, legacy_ckpt_path)

        m43_reloaded = LiquidManiaV4Net.from_checkpoint(legacy_ckpt_path, device="cpu", use_ema=False).eval()
        assert m43_reloaded.decoder.ssm_recall.is_v44 is False
        assert m43_reloaded.decoder.aux_future_size_head is None

        wav_5ch, bg = _build_5ch_test_track(duration_sec=2.5)
        req = V4GenerationRequest(
            waveform=wav_5ch, beat_grid=bg, diff_token="sunny:7.50", rc_ln_mode="pure_rice", seed=17
        )
        c_orig = m43.generate(req, max_steps=16)
        c_rel = m43_reloaded.generate(req, max_steps=16)
        np.testing.assert_array_equal(c_orig.note_start_ms, c_rel.note_start_ms)
        np.testing.assert_array_equal(c_orig.lanes, c_rel.lanes)

        # 2) v4.4 checkpoint round-trip (weights_only=True)
        cfg44 = _make_small_v44_config()
        m44 = LiquidManiaV4Net(cfg44).eval()
        v44_ckpt_path = tmp_path / "model_v44.pt"
        m44.save_checkpoint(v44_ckpt_path)
        m44_rel = LiquidManiaV4Net.from_checkpoint(v44_ckpt_path, device="cpu", use_ema=False).eval()
        assert m44_rel.decoder.ssm_recall.is_v44 is True
        assert m44_rel.decoder.aux_future_size_head is not None
        assert m44_rel.decoder.use_subframe_anchor_lerp is True
        c44_a = m44.generate(req, max_steps=16)
        c44_b = m44_rel.generate(req, max_steps=16)
        np.testing.assert_array_equal(c44_a.note_start_ms, c44_b.note_start_ms)
        np.testing.assert_array_equal(c44_a.lanes, c44_b.lanes)

        # 3) Optional read-only real v4.3.1 checkpoint check when present locally
        real_v43 = Path(r"E:\liquid_mania_v4\checkpoints\v4_3_1_grpo_best.pt")
        if real_v43.exists():
            m_real = LiquidManiaV4Net.from_checkpoint(real_v43, device="cpu", use_ema=True).eval()
            assert m_real.config.frontend_version == "v4.3"
            assert m_real.decoder.ssm_recall.is_v44 is False
            assert m_real.decoder.aux_future_size_head is None


# ---------------------------------------------------------------------------
# 9. Strict AST Isolation
# ---------------------------------------------------------------------------


class TestStrictASTIsolation:
    def test_zero_forbidden_imports_in_model_and_audio_ssm(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        targets = sorted((repo_root / "src" / "liquid_mania" / "v4" / "model").glob("*.py"))
        targets.append(repo_root / "src" / "liquid_mania" / "v4" / "audio_ssm.py")

        forbidden_roots = {
            "demucs",
            "transformers",
            "songformer",
            "torchaudio",
            "audio_separator",
        }
        forbidden_prefixes = ("liquid_mania.inference", "liquid_mania.v4.inference")

        violations: list[str] = []
        for fpath in targets:
            tree = ast.parse(fpath.read_text(encoding="utf-8"), filename=str(fpath))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        mod = alias.name
                        root = mod.split(".")[0]
                        if root in forbidden_roots or mod.startswith(forbidden_prefixes):
                            violations.append(f"{fpath.name}:{node.lineno}: import {mod}")
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    root = mod.split(".")[0]
                    if root in forbidden_roots or mod.startswith(forbidden_prefixes):
                        violations.append(f"{fpath.name}:{node.lineno}: from {mod} import ...")

        assert not violations, f"AST isolation violations: {violations}"
