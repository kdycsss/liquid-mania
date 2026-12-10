"""Fast CPU unit & E2E tests for Liquid-Mania v4.4 training pipeline (Pillar D-Train).

Covers:
1. Transient & fill-focused SFT chord weighting (strictly in [1.0, 2.0], flat 4222 == 1.0,
   upweights off-beat fills, transition+transient onsets, and abrupt brake edges; scale-stable; zero NaN).
2. 2-step lookahead auxiliary horizon loss (masks dt > 350 ms, SKIP/EOS/PAD, sequence end;
   flows finite gradients into aux_future_size_head).
3. SFT corpus musicality hygiene downweighting (bottom-10% -> 0.4x; graceful fallback to 1.0).
4. Expanded high-SR eligibility & varispeed oversampling (max_sunny_sr=11.5, 8.0-9.5* upspeed bias).
5. matched_prior_beat_sim batch collation (mixed meters + legacy zero fallback), v4.4 SSM npz cache,
   Stage-1 u8z 429D/221D cache round-trip with locked v4.4 cfg_hash, and target_zero_lag_ms=0.0 sync index.
6. YAML config parsing & spec validation for train_v4_4_sft.yaml and train_v4_4_grpo.yaml (zero C: paths,
   v4.3 configs untouched).
7. End-to-end 1-step tiny-model v4.4 SFT + GRPO + val rollout smoke tests (441D D1, aux_future_size_head,
   matched_prior_beat_sim, 37ch/37d Critic v4.4, reward_profile="v4.4", note_vs_drum_attack_median_ms).
"""

from __future__ import annotations

import inspect
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import yaml

from liquid_mania.v4.audio_ssm import AudioSSMResult, compute_audio_ssm, extract_shared_100hz_features
from liquid_mania.v4.dataset.build_sidecar import SUNNY_RATE_ANCHORS
from liquid_mania.v4.eval._corpus_io import sha256_file
from liquid_mania.v4.eval.audio_salience import compute_audio_salience
from liquid_mania.v4.eval.critic import CraftCriticV4
from liquid_mania.v4.eval.diagnostics import compute_drums_3band_100hz
from liquid_mania.v4.eval.grpo_reward import GrpoRewardEngine
from liquid_mania.v4.eval.schema import AudioSalience, CalibrationConfig, EvalChart
from liquid_mania.v4.model.cochlear_async import (
    ACOUSTIC_DIM_D0_V44,
    ACOUSTIC_DIM_D0_V44_STAGE1,
    ACOUSTIC_DIM_D1_V44,
    ACOUSTIC_DIM_D1_V44_STAGE1,
    CochlearFrontendConfig,
    extract_cochlear_events,
    frontend_cfg_hash,
)
from liquid_mania.v4.model.liquid_decoder import (
    N_CHORD_CLASSES,
    STEP_EOS,
    STEP_NOTE,
    STEP_PAD,
    STEP_SKIP,
    lanes_to_chord_class,
)
from liquid_mania.v4.model.liquid_v4_net import LiquidManiaV4Net, V4ModelConfig
from liquid_mania.v4.structure import evaluate_structure_at_events
from liquid_mania.v4.timing.interface import BeatGrid, RedLine
from liquid_mania.v4.training.dataset import (
    RC_V44_SR_BINS,
    TARGET_ZERO_LAG_MS,
    TARGET_ZERO_LAG_MS_V44,
    Stage1FeatureCache,
    SyncIndexEntry,
    V4ChartMeta,
    V4SFTDataset,
    build_or_load_sync_index,
    collate_v4_sft_batch,
    compute_audio_ssm_v44,
    compute_musicality_hygiene_multipliers,
    compute_v4_sampling_weights,
    estimate_discrete_lame_lag_ms,
    is_v4_rc_eligible,
    load_musicality_scores_map,
    load_v44_ssm_npz,
    resolve_prefix_vocab,
    save_v44_ssm_npz,
)
from liquid_mania.v4.training.losses import (
    compute_lookahead_horizon_loss,
    compute_transient_fill_chord_weights,
    compute_v4_sft_losses,
)
from liquid_mania.v4.training.trainer_grpo import (
    _normalize_cochlear_drums_3band_fallback,
    collate_grpo_trajectories,
    evaluate_grpo_policy_and_kl,
    freeze_non_grpo_parameters,
    load_drums_3band_v44_npz,
    make_grpo_optimizer,
    resolve_prompt_drums_3band_100hz,
    run_grpo_step_on_song,
    save_drums_3band_v44_npz,
)
from liquid_mania.v4.training.trainer_sft import evaluate_val_rollouts, evaluate_val_teacher_forced

REPO_ROOT = Path(__file__).resolve().parents[2]
SR = 48000

# Helper chord classes by exact size (1..4)
_CHORD_BY_SIZE = {
    1: lanes_to_chord_class(np.array([True, False, False, False])),  # size 1
    2: lanes_to_chord_class(np.array([True, True, False, False])),  # size 2
    3: lanes_to_chord_class(np.array([True, True, True, False])),  # size 3
    4: lanes_to_chord_class(np.array([True, True, True, True])),  # size 4
}


def _make_meta(
    idx: int,
    *,
    sunny_sr: float = 6.5,
    source_tier: str = "ranked",
    cluster_id: str | None = None,
    subbeat_accent_fidelity: float | None = None,
    style_major: str | None = "jacks",
    style_subtype: str | None = "chordjacks",
) -> V4ChartMeta:
    rates = tuple(float(sunny_sr * r) for r in SUNNY_RATE_ANCHORS)
    return V4ChartMeta(
        chart_id=f"c_{idx:03d}",
        audio_sha256=f"{idx:064x}",
        cluster_id=cluster_id or f"cl_{idx:03d}",
        split="train",
        source_tier=source_tier,
        note_count=500,
        grouped_rows_1ms=300,
        duration_sec=90.0,
        audio_filename=f"song_{idx}.ogg",
        has_nontrivial_hitsounds=False,
        chart_mode_v4="PURE_RC",
        is_vibro_spam=False,
        sunny_sr=float(sunny_sr),
        sunny_sr_rates=rates,
        dan_tier=None,
        tags=("chordjack",),
        dominant_bpm=180.0,
        style_major=style_major,
        style_subtype=style_subtype,
        style_tech=False,
        subbeat_accent_fidelity=subbeat_accent_fidelity,
    )


def _synth_5ch_audio(duration_sec: float = 4.0, bpm: float = 150.0) -> np.ndarray:
    """Deterministic 5-channel (mix, drums, bass, vocals, other) 48 kHz waveform."""
    n = int(round(duration_sec * SR))
    drums = np.zeros(n, dtype=np.float32)
    bass = np.zeros(n, dtype=np.float32)
    vocals = np.zeros(n, dtype=np.float32)
    other = np.zeros(n, dtype=np.float32)
    t_ax = np.arange(n, dtype=np.float32) / float(SR)

    beat_s = 60.0 / bpm
    step_s = beat_s / 4.0
    t = 0.2
    idx = 0
    while t < duration_sec - 0.2:
        i0 = int(round(t * SR))
        i1 = min(n, i0 + 960)
        tt = np.arange(i1 - i0, dtype=np.float32) / float(SR)
        sub = idx % 4
        if sub == 0:
            # Kick at 70 Hz
            drums[i0:i1] += 0.65 * np.exp(-tt * 35.0) * np.sin(2.0 * math.pi * 70.0 * tt)
        elif sub in (2, 3) and ((idx // 4) % 4 == 3):
            # Snare fill at 1 kHz on beats 3.50 / 3.75
            drums[i0:i1] += 0.50 * np.exp(-tt * 55.0) * np.sin(2.0 * math.pi * 1000.0 * tt)
        else:
            # Soft hat at 6 kHz
            drums[i0:i1] += 0.15 * np.exp(-tt * 90.0) * np.sin(2.0 * math.pi * 6000.0 * tt)
        other[i0:i1] += 0.20 * np.exp(-tt * 20.0) * np.sin(2.0 * math.pi * 440.0 * tt)
        t += step_s
        idx += 1

    bass[:] = 0.25 * np.sin(2.0 * math.pi * 110.0 * t_ax)
    vocals[:] = 0.05 * np.sin(2.0 * math.pi * 660.0 * t_ax) * (t_ax > 1.0)
    mix = drums + bass + vocals + other
    return np.stack([mix, drums, bass, vocals, other], axis=0).astype(np.float32)


def _make_minimal_loss_io(
    chord_sizes: list[int],
    beats_list: list[float],
    times_ms_list: list[float],
    *,
    is_note_list: list[bool] | None = None,
    acoustic_u: torch.Tensor | None = None,
    k_anchor: list[int] | None = None,
    bar_boundary: list[float] | None = None,
    v_nov_crossed: list[float] | None = None,
    step_type_list: list[int] | None = None,
    aux_logits: torch.Tensor | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    n = len(chord_sizes)
    chord_cls = torch.tensor([[_CHORD_BY_SIZE[s] for s in chord_sizes]], dtype=torch.long)
    is_note = torch.tensor(
        [is_note_list if is_note_list is not None else [True] * n], dtype=torch.bool
    )
    is_valid = is_note.clone()
    t_after = torch.tensor([times_ms_list], dtype=torch.float64)
    b_after = torch.tensor([beats_list], dtype=torch.float64)
    step_type = torch.tensor(
        [step_type_list if step_type_list is not None else [STEP_NOTE if f else STEP_PAD for f in is_note[0].tolist()]],
        dtype=torch.long,
    )

    torch.manual_seed(1234)
    outputs: dict[str, torch.Tensor] = {
        "pointer_nll": torch.full((1, n), 0.5, dtype=torch.float32),
        "t_hat_ms": t_after.clone(),
        "logits_chord": torch.randn((1, n, N_CHORD_CLASSES), dtype=torch.float32, requires_grad=True),
        "logits_sustain_gate": torch.zeros((1, n, 4), dtype=torch.float32),
        "dur_beats_pred": torch.ones((1, n, 4), dtype=torch.float32),
        "logits_hitsound": torch.zeros((1, n, 8), dtype=torch.float32),
        "logits_volume": torch.zeros((1, n, 5), dtype=torch.float32),
        "is_valid_step": is_valid,
        "is_note_step": is_note,
    }
    if aux_logits is not None:
        outputs["aux_future_size_logits"] = aux_logits

    batch: dict[str, torch.Tensor] = {
        "t_after_ms": t_after,
        "b_after": b_after,
        "chord_class": chord_cls,
        "step_type": step_type,
        "sustain_gate": torch.zeros((1, n, 4), dtype=torch.bool),
        "dur_beats": torch.zeros((1, n, 4), dtype=torch.float32),
        "is_deco_ln": torch.zeros((1,), dtype=torch.bool),
        "has_nontrivial_hitsounds": torch.zeros((1,), dtype=torch.bool),
    }
    if acoustic_u is not None:
        batch["acoustic_u"] = acoustic_u
        batch["k_anchor"] = torch.tensor(
            [k_anchor if k_anchor is not None else [min(int(t // 10), acoustic_u.shape[1] - 1) for t in times_ms_list]],
            dtype=torch.long,
        )
    if bar_boundary is not None:
        batch["bar_boundary"] = torch.tensor([bar_boundary], dtype=torch.float32)
    if v_nov_crossed is not None:
        batch["v_nov_crossed"] = torch.tensor([v_nov_crossed], dtype=torch.float32)
    return outputs, batch


# ---------------------------------------------------------------------------
# 1. Transient & Fill-Focused SFT Chord Weighting (losses.py)
# ---------------------------------------------------------------------------


class TestTransientFillChordWeighting:
    def test_flat_4222_stays_at_1_and_offbeat_fills_upweighted_within_bounds(self) -> None:
        # 4 beats of flat 4222 (16 steps, 100 ms per 1/4-beat @ 150 BPM)
        sizes_flat = [4, 2, 2, 2] * 4
        beats = [i * 0.25 for i in range(16)]
        times = [i * 100.0 for i in range(16)]
        _, b_flat = _make_minimal_loss_io(sizes_flat, beats, times)
        w_flat = compute_transient_fill_chord_weights(b_flat, torch.ones((1, 16), dtype=torch.bool), max_weight=2.0)

        assert w_flat.shape == (1, 16)
        assert torch.all(torch.isfinite(w_flat))
        assert float(w_flat.min().item()) >= 1.0
        assert float(w_flat.max().item()) <= 2.0
        assert torch.allclose(w_flat, torch.ones_like(w_flat), atol=1e-6), f"Flat 4222 drifted: {w_flat}"

        # Replace beat 3 with 42334 double-1/4th fill (steps 12..15: .00=4, .25=2, .50=3, .75=3)
        sizes_fill = [4, 2, 2, 2] * 3 + [4, 2, 3, 3]
        _, b_fill = _make_minimal_loss_io(sizes_fill, beats, times)
        w_fill = compute_transient_fill_chord_weights(b_fill, torch.ones((1, 16), dtype=torch.bool), max_weight=2.0)

        assert float(w_fill.min().item()) >= 1.0
        assert float(w_fill.max().item()) <= 2.0
        # Fill off-beats (.50 at idx 14, .75 at idx 15) MUST be strictly > 1.0 and > baseline
        assert float(w_fill[0, 14].item()) > 1.3
        assert float(w_fill[0, 15].item()) > 1.2
        assert float(w_fill[0, :12].max().item()) == pytest.approx(1.0, abs=1e-6)
        assert float(w_fill.mean().item()) > float(w_flat.mean().item())

    def test_transition_transient_and_brake_edges_upweighted_and_loss_scale_stable(self) -> None:
        # 10 notes at 150 BPM (q = 100 ms), with a 400 ms brake gap between step 4 (400 ms) and step 5 (800 ms)
        # and a strong section transition + drum transient at step 8 (1100 ms).
        sizes = [4, 2, 2, 2, 4, 4, 2, 2, 4, 2]
        beats = [0.0, 0.25, 0.50, 0.75, 1.0, 2.0, 2.25, 2.50, 3.0, 3.25]
        times = [b * 400.0 for b in beats]  # step 4->5 dt=400 ms > 1.5*100 ms

        enc_l = 160  # 0..1590 ms @ 10 ms
        ac_u = torch.zeros((1, enc_l, ACOUSTIC_DIM_D1_V44), dtype=torch.float32)
        # Active high energy everywhere EXCEPT silence brake [420 ms .. 780 ms] (frames 42..78)
        ac_u[:, :, :64] = 1.5
        ac_u[:, 42:78, :64] = -1.5
        # Strong drum snare transient spike at step 8 (1200 ms -> frame 120)
        ac_u[:, 120, 421] = 4.0

        bar_b = [0.0] * 10
        v_nov = [0.0] * 10
        bar_b[8] = 1.0
        v_nov[8] = 2.5

        out, batch = _make_minimal_loss_io(
            sizes,
            beats,
            times,
            acoustic_u=ac_u,
            bar_boundary=bar_b,
            v_nov_crossed=v_nov,
        )
        w = compute_transient_fill_chord_weights(batch, out["is_note_step"], max_weight=2.0)

        assert torch.all(torch.isfinite(w))
        assert float(w.min().item()) >= 1.0 and float(w.max().item()) <= 2.0
        # Brake edges: step 4 (immediately preceding stop) and step 5 (immediately following stop)
        assert float(w[0, 4].item()) > 1.4, f"Pre-brake step not upweighted: {w[0, 4].item()}"
        assert float(w[0, 5].item()) > 1.4, f"Post-brake step not upweighted: {w[0, 5].item()}"
        # Section transition + strong drum transient at step 8
        assert float(w[0, 8].item()) > 1.4, f"Transition+transient step not upweighted: {w[0, 8].item()}"
        # Plain steady baseline steps (1, 2, 3) stay at 1.0
        assert float(w[0, 1].item()) == pytest.approx(1.0, abs=1e-6)
        assert float(w[0, 2].item()) == pytest.approx(1.0, abs=1e-6)

        # Scale stability: uniform logits -> identical l_chord with/without transient weighting
        out_unif = dict(out)
        out_unif["logits_chord"] = torch.zeros((1, 10, N_CHORD_CLASSES), dtype=torch.float32)
        bd_off = compute_v4_sft_losses(out_unif, batch, use_transient_chord_weighting=False)
        bd_on = compute_v4_sft_losses(out_unif, batch, use_transient_chord_weighting=True)
        assert float(bd_on.l_chord.item()) == pytest.approx(float(bd_off.l_chord.item()), abs=1e-5)
        assert float(bd_on.chord_weight_mean.item()) > 1.05
        assert float(bd_off.chord_weight_mean.item()) == pytest.approx(1.0, abs=1e-6)

        # Edge case: 0 notes / empty steps -> zero NaN, weight mean 1.0
        out_empty = dict(out)
        out_empty["is_note_step"] = torch.zeros_like(out["is_note_step"])
        out_empty["is_valid_step"] = torch.zeros_like(out["is_valid_step"])
        bd_empty = compute_v4_sft_losses(out_empty, batch, use_transient_chord_weighting=True)
        assert torch.isfinite(bd_empty.total) and torch.isfinite(bd_empty.l_chord)
        assert float(bd_empty.chord_weight_mean.item()) == pytest.approx(1.0, abs=1e-6)


# ---------------------------------------------------------------------------
# 2. 2-Step Lookahead Auxiliary Horizon Loss (losses.py)
# ---------------------------------------------------------------------------


class TestLookaheadHorizonLoss:
    def test_lookahead_masks_long_rests_and_trains_gradients(self) -> None:
        # Steps 0,1,2 are consecutive (dt=100 ms <= 350 ms); step 2->3 has dt=500 ms (> 350 ms, masked!);
        # step 3->4 is consecutive (dt=100 ms <= 350 ms); step 5 is PAD (masked!).
        sizes = [4, 2, 3, 1, 4, 2]
        beats = [0.0, 0.25, 0.50, 1.75, 2.00, 2.25]
        times = [0.0, 100.0, 200.0, 700.0, 800.0, 900.0]
        is_note = [True, True, True, True, True, False]

        aux = torch.randn((1, 6, 2, 4), dtype=torch.float32, requires_grad=True)
        out, batch = _make_minimal_loss_io(sizes, beats, times, is_note_list=is_note, aux_logits=aux)

        bd = compute_v4_sft_losses(out, batch, w_lookahead=0.15, lookahead_max_dt_ms=350.0)
        assert torch.isfinite(bd.l_lookahead)
        assert float(bd.l_lookahead.item()) > 0.0
        assert "l_lookahead" in bd.metrics_dict()
        assert "chord_weight_mean" in bd.metrics_dict()

        bd.total.backward()
        assert aux.grad is not None and torch.all(torch.isfinite(aux.grad))
        # Valid h=0 (t+1): steps 0, 1, 3 -> nonzero grad; steps 2 (dt=500>350), 4 (next is PAD), 5 (end) -> ZERO grad!
        assert float(aux.grad[0, 0, 0].abs().sum().item()) > 0.0
        assert float(aux.grad[0, 1, 0].abs().sum().item()) > 0.0
        assert float(aux.grad[0, 2, 0].abs().sum().item()) == 0.0
        assert float(aux.grad[0, 3, 0].abs().sum().item()) > 0.0
        assert float(aux.grad[0, 4, 0].abs().sum().item()) == 0.0
        assert float(aux.grad[0, 5, 0].abs().sum().item()) == 0.0

        # Valid h=1 (t+2): ONLY step 0 (0->1=100ms, 1->2=100ms)!
        # Step 1 crosses 2->3 (500ms), step 2 crosses 2->3, step 3 crosses 4->5 (PAD) -> ALL ZERO!
        assert float(aux.grad[0, 0, 1].abs().sum().item()) > 0.0
        assert float(aux.grad[0, 1:, 1].abs().sum().item()) == 0.0

        # All gaps > 350 ms -> exact 0.0 loss, zero NaN
        times_sparse = [0.0, 400.0, 900.0, 1500.0, 2100.0, 2700.0]
        aux2 = torch.randn((1, 6, 2, 4), dtype=torch.float32, requires_grad=True)
        out2, batch2 = _make_minimal_loss_io(sizes, beats, times_sparse, is_note_list=is_note, aux_logits=aux2)
        loss_sparse = compute_lookahead_horizon_loss(
            aux2, batch2["chord_class"], out2["is_note_step"], batch2["t_after_ms"], max_dt_ms=350.0
        )
        assert float(loss_sparse.item()) == 0.0
        loss_sparse.backward()
        assert aux2.grad is not None and float(aux2.grad.abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 3. Musicality Hygiene & High-SR Varispeed Oversampling (dataset.py)
# ---------------------------------------------------------------------------


class TestDatasetHygieneAndHighSR:
    def test_musicality_bottom_10pct_downweighted_to_0_4x_and_graceful_fallback(self, tmp_path: Path) -> None:
        # 20 identical-SR, identical-tier charts with distinct subbeat_accent_fidelity in [0.05..1.00]
        rows = [_make_meta(i, sunny_sr=6.5, subbeat_accent_fidelity=0.05 * (i + 1)) for i in range(20)]
        mult = compute_musicality_hygiene_multipliers(rows, musicality_low_pct=0.10, musicality_low_weight=0.40)
        assert mult.shape == (20,)
        # Bottom 2 (10% of 20: idx 0 & 1) -> 0.40; remaining 18 -> 1.00
        assert np.allclose(mult[:2], 0.40)
        assert np.allclose(mult[2:], 1.00)

        w = compute_v4_sampling_weights(
            rows,
            musicality_low_pct=0.10,
            musicality_low_weight=0.40,
            max_oversample_cap=3.5,
        )
        assert math.isclose(float(w.sum()), 1.0, abs_tol=1e-9)
        assert float(w[0] / w[10]) == pytest.approx(0.40, rel=1e-5)
        assert float(w[1] / w[19]) == pytest.approx(0.40, rel=1e-5)

        # Graceful fallback when disabled or unavailable
        rows_no_score = [_make_meta(i, sunny_sr=6.5, subbeat_accent_fidelity=None) for i in range(10)]
        assert np.allclose(
            compute_musicality_hygiene_multipliers(rows_no_score, musicality_low_pct=0.10, musicality_low_weight=0.40),
            1.0,
        )
        assert np.allclose(
            compute_musicality_hygiene_multipliers(rows, musicality_low_pct=0.0, musicality_low_weight=0.40),
            1.0,
        )

        # Sidecar JSON & Parquet loader round-trip + missing file fallback
        assert load_musicality_scores_map(tmp_path / "does_not_exist.parquet") == {}
        jp = tmp_path / "mus.json"
        jp.write_text(json.dumps({"c_000": 0.12, "c_001": 0.88}), encoding="utf-8")
        assert load_musicality_scores_map(jp) == {"c_000": pytest.approx(0.12), "c_001": pytest.approx(0.88)}

        pp = tmp_path / "mus.parquet"
        pq.write_table(
            pa.table({"chart_id": ["c_000", "c_001"], "subbeat_accent_fidelity": [0.15, 0.91]}),
            pp,
        )
        loaded_p = load_musicality_scores_map(pp)
        assert loaded_p["c_000"] == pytest.approx(0.15)
        assert loaded_p["c_001"] == pytest.approx(0.91)

    def test_expanded_high_sr_11_5_eligibility_and_sampling_weights(self) -> None:
        assert not is_v4_rc_eligible(
            chart_mode_v4="PURE_RC",
            is_vibro_spam=False,
            sunny_sr=11.0,
            dan_tier="eta",
            note_count=500,
            grouped_rows_1ms=300,
            max_sunny_sr=10.5,
        )
        assert is_v4_rc_eligible(
            chart_mode_v4="PURE_RC",
            is_vibro_spam=False,
            sunny_sr=11.0,
            dan_tier="eta",
            note_count=500,
            grouped_rows_1ms=300,
            max_sunny_sr=11.5,
        )
        assert sum(w for _, _, _, w in RC_V44_SR_BINS) == pytest.approx(1.0, abs=1e-9)

        # Build charts spanning 3.5..11.2*; verify v4.4 weights allocate strictly more mass to >= 8.0*
        srs = [3.5, 4.5, 5.5, 6.5, 7.5, 8.2, 8.8, 9.3, 9.8, 10.6, 11.2]
        rows = [_make_meta(i, sunny_sr=sr) for i, sr in enumerate(srs)]
        w_v43 = compute_v4_sampling_weights(rows, max_sunny_sr=10.5, high_sr_base_mult=1.0)
        w_v44 = compute_v4_sampling_weights(rows, max_sunny_sr=11.5, high_sr_base_mult=1.5)
        hi_mask = np.array([sr >= 8.0 for sr in srs], dtype=bool)
        assert float(w_v44[hi_mask].sum()) > float(w_v43[hi_mask].sum())
        assert float(w_v44.max()) <= 3.5 / len(rows) + 1e-9


# ---------------------------------------------------------------------------
# 4. matched_prior_beat_sim Collation, v4.4 Cache & target_zero_lag_ms=0.0
# ---------------------------------------------------------------------------


class TestCollationSyncAndStage1Cache:
    def test_matched_prior_beat_sim_batch_collation_mixed_meter_and_legacy_fallback(self) -> None:
        def _fake_item(cid: str, n_bars: int, beat_sim: np.ndarray | None) -> dict[str, Any]:
            n_enc, n_dec = 12, 4
            item: dict[str, Any] = {
                "chart_id": cid,
                "enc_len": n_enc,
                "dec_len": n_dec,
                "acoustic_u": np.zeros((n_enc, ACOUSTIC_DIM_D1_V44), dtype=np.float32),
                "times_ms": np.arange(n_enc, dtype=np.float64) * 10.0,
                "beats": np.arange(n_enc, dtype=np.float64) * 0.025,
                "prefix_ids": [1, 2, 3],
                "step_type": np.full(n_dec, STEP_NOTE, dtype=np.int64),
                "target_k": np.arange(n_dec, dtype=np.int64),
                "k_anchor": np.arange(n_dec, dtype=np.int64),
                "t_before_ms": np.arange(n_dec, dtype=np.float64) * 20.0,
                "b_before": np.arange(n_dec, dtype=np.float64) * 0.05,
                "t_after_ms": (np.arange(n_dec, dtype=np.float64) + 1.0) * 20.0,
                "b_after": (np.arange(n_dec, dtype=np.float64) + 1.0) * 0.05,
                "chord_class": np.zeros(n_dec, dtype=np.int64),
                "sustain_gate": np.zeros((n_dec, 4), dtype=bool),
                "dur_beats": np.zeros((n_dec, 4), dtype=np.float32),
                "step_bars": np.zeros(n_dec, dtype=np.int64),
                "step_beat_in_bar": np.zeros(n_dec, dtype=np.float32),
                "step_meter": np.full(n_dec, 4.0, dtype=np.float32),
                "ln_end_beats": np.full((n_dec, 4), -math.inf, dtype=np.float64),
                "target_hitsound": np.zeros(n_dec, dtype=np.int64),
                "target_volume": np.zeros(n_dec, dtype=np.int64),
                "active_lanes": np.ones((n_dec, 4), dtype=bool),
                "is_deco_ln": False,
                "has_nontrivial_hitsounds": False,
                "ssm_matched_prior_bar": np.arange(n_bars, dtype=np.int64) - 1,
                "ssm_matched_prior_sim": np.linspace(0.0, 0.99, n_bars, dtype=np.float32),
                "ssm_novelty": np.zeros(n_bars, dtype=np.float32),
                "ssm_n_bars": n_bars,
                "ssm_disabled": False,
                "rate": 1.0,
                "shift_ms": 0.0,
                "duration_ms": 120.0,
            }
            if beat_sim is not None:
                item["ssm_matched_prior_beat_sim"] = beat_sim
            return item

        bs0 = np.full((3, 4), 0.97, dtype=np.float32)
        bs1 = np.full((5, 6), 0.91, dtype=np.float32)
        # Item 2 simulates a legacy cache item missing matched_prior_beat_sim
        batch = collate_v4_sft_batch([_fake_item("a", 3, bs0), _fake_item("b", 5, bs1), _fake_item("c", 2, None)])

        assert "ssm_matched_prior_beat_sim" in batch
        assert "matched_prior_beat_sim" in batch
        t_bs = batch["ssm_matched_prior_beat_sim"]
        assert t_bs.shape == (3, 5, 6)
        assert t_bs.dtype == torch.float32
        assert torch.allclose(t_bs[0, :3, :4], torch.full((3, 4), 0.97))
        assert float(t_bs[0, 3:, :].abs().max().item()) == 0.0
        assert float(t_bs[0, :, 4:].abs().max().item()) == 0.0
        assert torch.allclose(t_bs[1, :5, :6], torch.full((5, 6), 0.91))
        assert float(t_bs[2].abs().max().item()) == 0.0

    def test_target_zero_lag_ms_0_and_sync_index_isolation(self, tmp_path: Path) -> None:
        bg = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=150.0, meter=4)])
        # Build synthetic salience with sharp peaks exactly at +6.0 ms after each beat
        t_sal = np.arange(0.0, 8000.0, 1.0, dtype=np.float64)
        sal_v = np.zeros_like(t_sal, dtype=np.float32)
        note_times = np.arange(400.0, 7200.0, 400.0, dtype=np.float64)
        for nt in note_times:
            peak_idx = int(round(nt + 6.0))
            for off in range(-4, 5):
                if 0 <= peak_idx + off < sal_v.size:
                    sal_v[peak_idx + off] = max(sal_v[peak_idx + off], math.exp(-0.5 * (off / 1.5) ** 2))

        sal = AudioSalience(
            times_ms=t_sal,
            band_flux=np.zeros((t_sal.size, 4), dtype=np.float32),
            salience=sal_v,
            frame_rms_db=np.full(t_sal.size, -12.0, dtype=np.float32),
            active_mask=np.ones(t_sal.size, dtype=bool),
            peak_times_ms=note_times + 6.0,
            skeleton_times_ms=note_times + 6.0,
            melody_pitch_hz=np.full(t_sal.size, 440.0, dtype=np.float32),
        )
        chart = EvalChart(
            start_ms=note_times,
            end_ms=note_times,
            lane=np.zeros(note_times.size, dtype=np.uint8),
            is_ln=np.zeros(note_times.size, dtype=bool),
            hitsound=np.zeros(note_times.size, dtype=np.uint8),
            volume=np.full(note_times.size, 80, dtype=np.uint8),
            beat_grid=bg,
            rc_ln_mode="pure_rice",
        )
        e_v44 = estimate_discrete_lame_lag_ms(
            chart, sal, "song.ogg", chart_id="c0", audio_sha256="a" * 64, target_zero_lag_ms=TARGET_ZERO_LAG_MS_V44
        )
        e_v43 = estimate_discrete_lame_lag_ms(
            chart, sal, "song.ogg", chart_id="c0", audio_sha256="a" * 64, target_zero_lag_ms=TARGET_ZERO_LAG_MS
        )
        assert e_v44.is_synced and e_v43.is_synced
        assert e_v44.lag_ms == pytest.approx(6.0, abs=0.5)
        assert e_v44.shift_ms == pytest.approx(e_v44.lag_ms, abs=1e-6)
        assert e_v43.shift_ms == pytest.approx(e_v43.lag_ms - 3.0, abs=1e-6)

        # Build a clean 2-file sync index test proving target_zero_lag_ms=0.0 isolates sync_index_v4_lag0.parquet
        from liquid_mania.v4.eval._corpus_io import FeatureCache

        sal_dir = tmp_path / "sal_cache"
        fc = FeatureCache(sal_dir)
        sha_s = "a" * 64
        fc.save_salience(sha_s, sal)
        meta_s = _make_meta(0, sunny_sr=8.5)
        meta_s = V4ChartMeta(**{**meta_s.__dict__, "chart_id": "c0", "audio_sha256": sha_s})
        sync_cache_dir = tmp_path / "sync_cache"
        idx_v44 = build_or_load_sync_index(
            [meta_s],
            canonical_dir=tmp_path,
            salience_cache_dir=sal_dir,
            cache_dir=sync_cache_dir,
            grids={"c0": bg},
            charts={"c0": chart},
            target_zero_lag_ms=0.0,
        )
        idx_v43 = build_or_load_sync_index(
            [meta_s],
            canonical_dir=tmp_path,
            salience_cache_dir=sal_dir,
            cache_dir=sync_cache_dir,
            grids={"c0": bg},
            charts={"c0": chart},
            target_zero_lag_ms=3.0,
        )
        assert (sync_cache_dir / "sync_index_v4_lag0.parquet").is_file()
        assert (sync_cache_dir / "sync_index_v4.parquet").is_file()
        assert idx_v44["c0"].shift_ms == pytest.approx(idx_v44["c0"].lag_ms, abs=1e-6)
        assert idx_v43["c0"].shift_ms == pytest.approx(idx_v43["c0"].lag_ms - 3.0, abs=1e-6)

        # PrefixVocab resolves 78-token hierarchical vocab for v4.4
        assert resolve_prefix_vocab("v4.4").is_hierarchical is True
        assert resolve_prefix_vocab("v4.2").is_hierarchical is False

    def test_v44_stage1_u8z_cache_and_ssm_v44_npz_roundtrip(self, tmp_path: Path) -> None:
        cfg_d1 = CochlearFrontendConfig(
            sample_rate=SR, trigger_variant="A3", demucs_variant="D1", frontend_version="v4.4"
        )
        cfg_d0 = CochlearFrontendConfig(
            sample_rate=SR, trigger_variant="A2", demucs_variant="D0", frontend_version="v4.4"
        )
        h_d1 = frontend_cfg_hash(cfg_d1)
        h_d0 = frontend_cfg_hash(cfg_d0)
        assert h_d1 == "4b63bc9be9a53d2b"
        assert h_d0 == "a80e1b94eec112ff"

        cache = Stage1FeatureCache(tmp_path / "s1", max_gb=1.0, storage_mode="u8z")
        t_ms = np.arange(0.0, 200.0, 10.0, dtype=np.float64)
        u_d1 = np.random.default_rng(44).standard_normal((t_ms.size, ACOUSTIC_DIM_D1_V44_STAGE1)).astype(np.float32)
        u_d0 = np.random.default_rng(45).standard_normal((t_ms.size, ACOUSTIC_DIM_D0_V44_STAGE1)).astype(np.float32)
        assert cache.save("a" * 64, 100, h_d1, t_ms, u_d1, 200.0)
        assert cache.save("a" * 64, 100, h_d0, t_ms, u_d0, 200.0)
        ld1 = cache.load("a" * 64, 100, h_d1)
        ld0 = cache.load("a" * 64, 100, h_d0)
        assert ld1 is not None and ld1[1].shape == (t_ms.size, ACOUSTIC_DIM_D1_V44_STAGE1)
        assert ld0 is not None and ld0[1].shape == (t_ms.size, ACOUSTIC_DIM_D0_V44_STAGE1)
        assert np.allclose(ld1[1], u_d1, atol=0.05)

        # v4.4 SSM .npz cache round-trip (preserving matched_prior_beat_sim when present)
        wav5 = _synth_5ch_audio(duration_sec=4.0, bpm=150.0)
        bg = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=150.0, meter=4)])
        ssm = compute_audio_ssm_v44(wav5[0], bg, sample_rate=SR, drums_waveform=wav5[1])
        ssm_p = tmp_path / "ssm_v44.npz"
        save_v44_ssm_npz(ssm_p, ssm)
        loaded_ssm = load_v44_ssm_npz(ssm_p)
        assert loaded_ssm is not None
        assert np.array_equal(loaded_ssm.matched_prior_bar, ssm.matched_prior_bar)
        if getattr(ssm, "matched_prior_beat_sim", None) is not None:
            assert getattr(loaded_ssm, "matched_prior_beat_sim", None) is not None
            assert np.allclose(loaded_ssm.matched_prior_beat_sim, ssm.matched_prior_beat_sim, atol=1e-5)


# ---------------------------------------------------------------------------
# 5. YAML Config Validation (train_v4_4_sft.yaml & train_v4_4_grpo.yaml)
# ---------------------------------------------------------------------------


class TestV44TrainingConfigs:
    def test_v44_sft_and_grpo_yaml_configs_and_v43_untouched(self) -> None:
        sft_path = REPO_ROOT / "configs" / "v4" / "train_v4_4_sft.yaml"
        grpo_path = REPO_ROOT / "configs" / "v4" / "train_v4_4_grpo.yaml"
        assert sft_path.is_file() and grpo_path.is_file()

        sft_txt = sft_path.read_text(encoding="utf-8")
        grpo_txt = grpo_path.read_text(encoding="utf-8")
        assert "C:\\" not in sft_txt and "C:/" not in sft_txt
        assert "C:\\" not in grpo_txt and "C:/" not in grpo_txt

        sft = yaml.safe_load(sft_txt)
        grpo = yaml.safe_load(grpo_txt)

        # SFT v4.4 locked M2 + v4.4 training/data parameters
        m = sft["model"]
        assert m["frontend_version"] == "v4.4"
        assert m["trigger_variant"] == "A3" and m["demucs_variant"] == "D1"
        assert m["d_model"] == 384 and m["enc_layers"] == 8 and m["dec_layers"] == 3
        assert m["ssm_version"] == "v4.4"
        assert m["use_subframe_anchor_lerp"] is True
        assert m["use_aux_future_size_head"] is True
        assert m["emit_drop_prob"] == pytest.approx(0.12)
        assert m["ssm_bar_drop_prob"] == pytest.approx(0.15)

        t = sft["training"]
        assert t["w_lookahead"] == pytest.approx(0.15)
        assert t["p_emit_drop"] == pytest.approx(0.12)
        assert t["ssm_bar_drop_prob"] == pytest.approx(0.15)
        assert t["use_transient_chord_weighting"] is True
        assert t["transient_chord_max_weight"] == pytest.approx(2.0)

        d = sft["data"]
        assert d["target_zero_lag_ms"] == pytest.approx(0.0)
        assert d["max_sunny_sr"] == pytest.approx(11.5)
        assert d["musicality_low_pct"] == pytest.approx(0.10)
        assert d["musicality_low_weight"] == pytest.approx(0.40)
        assert d["canonical_dir"] == "/content/data/canonical"
        assert d["webdataset_dir"] == "/content/data/webdataset"
        assert d["demucs_dir"] == "/content/data/demucs_ft_v4_4"
        assert d["structure_dir"] == "/content/data/structure_v4_3"
        assert d["cache_storage_mode"] == "u8z"

        # GRPO v4.4 locked parameters
        g = grpo["grpo"]
        gd = grpo["data"]
        assert g["reward_profile"] == "v4.4"
        assert g["balance_style_major"] is True
        assert gd["max_sunny_sr"] == pytest.approx(11.5)
        assert gd["target_zero_lag_ms"] == pytest.approx(0.0)
        assert gd["demucs_dir"] == "/content/data/demucs_ft_v4_4"
        assert "nps" not in grpo_txt.lower().replace("zero nps", "")

        # Verify V4ModelConfig parses SFT model dict cleanly and matches locked G0.5 cfg_hash
        m_fields = set(inspect.signature(V4ModelConfig).parameters.keys())
        if "ssm_version" in m_fields:
            mcfg = V4ModelConfig(**m)
            assert mcfg.acoustic_dim == ACOUSTIC_DIM_D1_V44
            assert mcfg.enc_layers == 8 and mcfg.dec_layers == 3 and mcfg.d_model == 384
            assert frontend_cfg_hash(mcfg.to_frontend_config()) == "4b63bc9be9a53d2b"

        # Verify v4.3 configs are completely untouched
        v43_sft = yaml.safe_load((REPO_ROOT / "configs" / "v4" / "train_v4_3_sft.yaml").read_text(encoding="utf-8"))
        v43_grpo = yaml.safe_load((REPO_ROOT / "configs" / "v4" / "train_v4_3_1_grpo.yaml").read_text(encoding="utf-8"))
        assert v43_sft["model"]["frontend_version"] == "v4.3"
        assert v43_sft["model"]["enc_layers"] == 6
        assert v43_sft["data"]["target_zero_lag_ms"] == pytest.approx(3.0)
        assert v43_grpo["grpo"]["reward_profile"] == "v4.3.1"
        assert v43_grpo["data"]["max_sunny_sr"] == pytest.approx(10.5)


# ---------------------------------------------------------------------------
# 6. End-to-End 1-Step Tiny-Model v4.4 SFT + GRPO Smoke Tests
# ---------------------------------------------------------------------------


class _InMemory5ChAudioLoader:
    """Lightweight AudioLoader duck-type backed by an in-memory 5-channel 48 kHz waveform."""

    def __init__(self, wav5_by_sha: dict[str, np.ndarray]) -> None:
        self._wav5 = {k.lower(): np.asarray(v, dtype=np.float32) for k, v in wav5_by_sha.items()}
        self.demucs_dir = Path("in_memory")

    def has_audio(self, sha: str) -> bool:
        return sha.lower() in self._wav5

    def has_demucs(self, sha: str) -> bool:
        return sha.lower() in self._wav5

    def load_mono_48k(self, sha: str) -> np.ndarray:
        return np.ascontiguousarray(self._wav5[sha.lower()][0], dtype=np.float32)

    def load_5ch_48k(self, sha: str) -> np.ndarray:
        return np.ascontiguousarray(self._wav5[sha.lower()], dtype=np.float32)


class TestV44EndToEndSmoke:
    def test_v44_dataset_getitem_varispeed_boost_and_val_eval_logging(self, tmp_path: Path) -> None:
        torch.manual_seed(4401)
        wav5 = _synth_5ch_audio(duration_sec=4.0, bpm=150.0)
        bg = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=150.0, meter=4)])
        note_times = np.arange(400.0, 3200.0, 100.0, dtype=np.float64)
        chart = EvalChart(
            start_ms=note_times,
            end_ms=note_times,
            lane=np.array([i % 4 for i in range(note_times.size)], dtype=np.uint8),
            is_ln=np.zeros(note_times.size, dtype=bool),
            hitsound=np.zeros(note_times.size, dtype=np.uint8),
            volume=np.full(note_times.size, 80, dtype=np.uint8),
            beat_grid=bg,
            rc_ln_mode="pure_rice",
        )
        sha_hi = "1" * 64
        sha_mid = "2" * 64
        meta_hi = V4ChartMeta(
            **{
                **_make_meta(1, sunny_sr=8.8).__dict__,
                "chart_id": "hi_chart",
                "audio_sha256": sha_hi,
                "split": "train",
            }
        )
        meta_mid = V4ChartMeta(
            **{
                **_make_meta(2, sunny_sr=6.0).__dict__,
                "chart_id": "mid_chart",
                "audio_sha256": sha_mid,
                "split": "train",
            }
        )
        sync_idx = {
            cid: SyncIndexEntry(
                chart_id=cid,
                audio_sha256=sha,
                is_synced=True,
                sync_reason="ok",
                coverage=1.0,
                offgrid_ratio=0.0,
                lame_mode="0x",
                lag_ms=0.0,
                shift_ms=0.0,
                contrast=10.0,
            )
            for cid, sha in (("hi_chart", sha_hi), ("mid_chart", sha_mid))
        }
        mcfg = V4ModelConfig(
            sample_rate=SR,
            trigger_variant="A3",
            demucs_variant="D1",
            frontend_version="v4.4",
            use_section_channel=True,
            d_model=64,
            enc_layers=8,
            dec_layers=3,
            d_ff=128,
            n_heads=4,
            d_ptr=32,
            q_chunk_size=16,
            w_look_sec=2.0,
            w_stride_sec=1.5,
            d_z=16,
            ssm_version="v4.4",
            use_subframe_anchor_lerp=True,
            use_aux_future_size_head=True,
            emit_drop_prob=0.12,
            ssm_bar_drop_prob=0.15,
        )
        loader = _InMemory5ChAudioLoader({sha_hi: wav5, sha_mid: wav5})
        ds_train = V4SFTDataset(
            [meta_hi, meta_mid],
            sync_index=sync_idx,
            canonical_dir=tmp_path,
            audio_loader=loader,  # type: ignore[arg-type]
            salience_cache_dir=None,
            cache_dir=tmp_path / "ds_cache",
            model_config=mcfg,
            is_train=True,
            cache_storage_mode="u8z",
            p_varispeed=0.50,
            high_sr_varispeed_boost=True,
            high_sr_p_varispeed=0.80,
            high_sr_upspeed_bias=0.90,
            max_sunny_sr=11.5,
            seed=77,
            grids={"hi_chart": bg, "mid_chart": bg},
            charts={"hi_chart": chart, "mid_chart": chart},
        )
        # Verify 441D D1 output, matched_prior_beat_sim, and high-SR upspeed rate boost
        up_hi = 0
        up_mid = 0
        n_trials = 24
        for _ in range(n_trials):
            it_hi = ds_train[0]
            it_mid = ds_train[1]
            assert it_hi["acoustic_u"].shape[1] == ACOUSTIC_DIM_D1_V44
            assert it_hi["ssm_matched_prior_beat_sim"].ndim == 2
            assert it_hi["ssm_matched_prior_beat_sim"].shape[0] == it_hi["ssm_n_bars"]
            if it_hi["rate"] > 1.0:
                up_hi += 1
            if it_mid["rate"] > 1.0:
                up_mid += 1
        assert up_hi > up_mid, f"Expected 8.8* high-SR upspeed count ({up_hi}) > 6.0* ({up_mid})"

        # Verify evaluate_val_teacher_forced and evaluate_val_rollouts log v4.4 metrics cleanly
        ds_val = V4SFTDataset(
            [meta_hi],
            sync_index=sync_idx,
            canonical_dir=tmp_path,
            audio_loader=loader,  # type: ignore[arg-type]
            salience_cache_dir=None,
            cache_dir=tmp_path / "ds_val_cache",
            model_config=mcfg,
            is_train=False,
            seed=99,
            grids={"hi_chart": bg},
            charts={"hi_chart": chart},
        )
        net = LiquidManiaV4Net(mcfg).eval()
        tf_m = evaluate_val_teacher_forced(
            net,
            None,
            ds_val,
            device=torch.device("cpu"),
            amp_dtype=None,
            w_lookahead=0.15,
            use_transient_chord_weighting=True,
        )
        assert math.isfinite(tf_m["val_l_lookahead"]) and tf_m["val_l_lookahead"] > 0.0
        assert 1.0 <= tf_m["val_chord_weight_mean"] <= 2.0

        rep = evaluate_val_rollouts(
            net,
            val_ds=ds_val,
            eval_val_limit=1,
            seed=44,
            temperature=0.70,
            max_steps=25,
            target_zero_lag_ms=0.0,
            reward_profile="v4.4",
        )
        assert rep["n_evaluated"] == 1
        assert "note_vs_drum_attack_median_ms" in rep
        assert "subbeat_accent_fidelity" in rep
        assert "beat_gated_motif_consistency" in rep
        assert math.isfinite(rep["note_vs_drum_attack_median_ms"])
        assert 0.0 <= rep["subbeat_accent_fidelity"] <= 1.0
        assert 0.0 <= rep["beat_gated_motif_consistency"] <= 1.0

    def test_v44_tiny_model_sft_and_grpo_1step_e2e_smoke(self, tmp_path: Path) -> None:
        torch.manual_seed(44)
        mcfg = V4ModelConfig(
            sample_rate=SR,
            trigger_variant="A3",
            demucs_variant="D1",
            frontend_version="v4.4",
            use_section_channel=True,
            d_model=64,
            enc_layers=8,
            dec_layers=3,
            d_ff=128,
            n_heads=4,
            d_ptr=32,
            q_chunk_size=16,
            w_look_sec=2.0,
            w_stride_sec=1.5,
            d_z=16,
            sustain_pos_weight=4.0,
            residual_dropout=0.10,
            ssm_version="v4.4",
            use_subframe_anchor_lerp=True,
            use_aux_future_size_head=True,
            emit_drop_prob=0.12,
            ssm_bar_drop_prob=0.15,
        )
        assert mcfg.acoustic_dim == ACOUSTIC_DIM_D1_V44

        # Extract genuine v4.4 429D Stage-1 + 12D Structure -> 441D acoustic tensor
        wav5 = _synth_5ch_audio(duration_sec=4.0, bpm=150.0)
        bg = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=150.0, meter=4)])
        coch = extract_cochlear_events(wav5, mcfg.to_frontend_config(), max_workers=1)
        assert coch.acoustic_u.shape[1] == ACOUSTIC_DIM_D1_V44_STAGE1
        struct_12 = evaluate_structure_at_events(None, coch.times_ms, beat_grid=bg)
        ac_441 = np.concatenate([coch.acoustic_u, struct_12], axis=1)
        assert ac_441.shape[1] == ACOUSTIC_DIM_D1_V44

        ssm = compute_audio_ssm_v44(wav5[0], bg, sample_rate=SR, drums_waveform=wav5[1])
        assert getattr(ssm, "matched_prior_beat_sim", None) is not None

        # Build a clean 1-item SFT batch with off-beat fill rows
        from liquid_mania.v4.model.liquid_decoder import build_decoder_step_targets

        row_times = np.arange(400.0, 3200.0, 100.0, dtype=np.float64)
        n_rows = row_times.size
        chord_sizes_seq = [4, 2, 3, 3] * (n_rows // 4) + [4] * (n_rows % 4)
        chord_classes = np.array([_CHORD_BY_SIZE[s] for s in chord_sizes_seq], dtype=np.int64)
        sustain_gate = np.zeros((n_rows, 4), dtype=bool)
        dur_beats = np.zeros((n_rows, 4), dtype=np.float32)

        targets = build_decoder_step_targets(
            row_times_ms=row_times,
            chord_classes=chord_classes,
            sustain_gate=sustain_gate,
            dur_beats=dur_beats,
            times_ms=coch.times_ms,
            beat_grid=bg,
            raw_beat_grid=bg,
            rate=1.0,
            shift_ms=0.0,
            w_look_ms=mcfg.w_look_sec * 1000.0,
            w_stride_ms=mcfg.w_stride_sec * 1000.0,
        )
        n_steps = int(targets["step_type"].size)
        item = {
            "chart_id": "v44_smoke_0",
            "enc_len": int(coch.times_ms.size),
            "dec_len": n_steps,
            "acoustic_u": ac_441,
            "times_ms": coch.times_ms,
            "beats": bg.ms_to_beat(coch.times_ms).astype(np.float64),
            "prefix_ids": resolve_prefix_vocab("v4.4").encode_tokens(
                resolve_prefix_vocab("v4.4").build_hierarchical_prefix_tokens(
                    "sunny:8.50", "pure_rice", style_major="jacks", style_subtype="chordjacks"
                )
            ),
            "step_type": targets["step_type"],
            "target_k": targets["target_k"],
            "k_anchor": targets["k_anchor"],
            "t_before_ms": targets["t_before_ms"],
            "b_before": targets["b_before"],
            "t_after_ms": targets["t_after_ms"],
            "b_after": targets["b_after"],
            "chord_class": targets["chord_class"],
            "sustain_gate": targets["sustain_gate"],
            "dur_beats": targets["dur_beats"],
            "step_bars": targets["step_bars"],
            "step_beat_in_bar": targets["step_beat_in_bar"],
            "step_meter": targets["step_meter"],
            "step_section_ids": np.zeros((n_steps, 3), dtype=np.int64),
            "ln_end_beats": np.full((n_steps, 4), -math.inf, dtype=np.float64),
            "target_hitsound": np.zeros(n_steps, dtype=np.int64),
            "target_volume": np.zeros(n_steps, dtype=np.int64),
            "active_lanes": np.ones((n_steps, 4), dtype=bool),
            "is_deco_ln": False,
            "has_nontrivial_hitsounds": False,
            "ssm_matched_prior_bar": np.asarray(ssm.matched_prior_bar, dtype=np.int64),
            "ssm_matched_prior_sim": np.asarray(ssm.matched_prior_sim, dtype=np.float32),
            "ssm_matched_prior_beat_sim": np.asarray(ssm.matched_prior_beat_sim, dtype=np.float32),
            "ssm_novelty": np.asarray(ssm.novelty, dtype=np.float32),
            "ssm_n_bars": int(ssm.matched_prior_bar.size),
            "ssm_disabled": False,
            "rate": 1.0,
            "shift_ms": 0.0,
            "duration_ms": float(coch.duration_ms),
        }
        batch = collate_v4_sft_batch([item], q_chunk_size=mcfg.q_chunk_size, w_look_ms=mcfg.w_look_sec * 1000.0)

        # 1) 1-step SFT forward + backward verifying aux_future_size_head gradients & transient chord weights
        net = LiquidManiaV4Net(mcfg).train()
        opt_sft = torch.optim.AdamW(net.parameters(), lr=1e-3)
        opt_sft.zero_grad(set_to_none=True)
        out = net(batch)
        assert "aux_future_size_logits" in out
        assert tuple(out["aux_future_size_logits"].shape) == (1, n_steps, 2, 4)

        bd = compute_v4_sft_losses(
            out,
            batch,
            w_lookahead=0.15,
            use_transient_chord_weighting=True,
            transient_chord_max_weight=2.0,
        )
        assert torch.isfinite(bd.total) and torch.isfinite(bd.l_lookahead)
        assert float(bd.l_lookahead.item()) > 0.0
        assert 1.0 < float(bd.chord_weight_mean.item()) <= 2.0
        bd.total.backward()
        aux_head = getattr(net.decoder, "aux_future_size_head", None)
        assert aux_head is not None
        assert aux_head.weight.grad is not None and float(aux_head.weight.grad.abs().sum().item()) > 0.0
        opt_sft.step()

        # 2) 1-step v4.4 GRPO smoke with 37ch/37d Critic v4.4 + reward_profile="v4.4"
        cal = CalibrationConfig(
            calibration_split="train",
            active_hole_p99_beats=32.0,
            boundary_uncovered_p99_beats=120.0,
            mechanical_loop_p99_bars=4,
            dan_median_sunny_sr={"alpha": 6.5},
            layer_a_quantiles={
                "prec_no_air": {"p10": 0.1, "p50": 0.3, "p90": 0.6, "p99": 0.8},
                "anchor_excess_ratio": {"p10": 0.0, "p50": 0.1, "p90": 0.4, "p99": 0.8},
                "wrist_degen_ratio": {"p10": 0.0, "p50": 0.0, "p90": 0.0, "p99": 0.01},
                "max_active_gap_beats": {"p10": 1.0, "p50": 3.0, "p90": 12.0, "p99": 32.0},
            },
            train_ref_lag_ms=0.0,
            reward_version="v4.4",
        )
        cal_p = tmp_path / "cal_v44.json"
        cal.to_json(cal_p)

        critic = CraftCriticV4(
            in_channels=37,
            global_align_dim=37,
            d_model=32,
            d_ff=64,
            cond_dim=16,
            style_vocab_version="v4.3",
            grad_checkpoint=False,
        ).eval()
        crit_p = tmp_path / "critic_v44.pt"
        critic.save_checkpoint(crit_p)

        gate_p = tmp_path / "gate_v44.json"
        gate_p.write_text(
            json.dumps(
                {
                    "schema_version": "v4.0",
                    "gate_passed": True,
                    "critic_ckpt_sha256": sha256_file(crit_p),
                    "calibration_config_sha256": sha256_file(cal_p),
                }
            ),
            encoding="utf-8",
        )
        engine = GrpoRewardEngine.from_verified_gate(gate_p, crit_p, cal_p, device="cpu")

        ref = LiquidManiaV4Net(mcfg).eval()
        ref.load_state_dict(net.state_dict())
        freeze_non_grpo_parameters(net)
        # Verify aux_future_size_head is frozen during GRPO!
        assert all(not p.requires_grad for p in net.decoder.aux_future_size_head.parameters())
        aux_snap = net.decoder.aux_future_size_head.weight.detach().clone()

        opt_grpo = make_grpo_optimizer(net, lr=1e-4, weight_decay=0.01)
        spec = extract_shared_100hz_features(wav5[0], sample_rate=SR)
        sal = compute_audio_salience(wav5, sample_rate=SR, spectral=spec)

        # Verify pure-DSP drums_3band_v44 cache & exact parity with compute_drums_3band_100hz(wav5[1])
        d3_ref = compute_drums_3band_100hz(wav5[1], sample_rate=SR, n_frames=sal.times_ms.shape[0])
        d3_cache_dir = tmp_path / "drums_3band_v44"
        sal_attached, d3 = resolve_prompt_drums_3band_100hz(
            sal=sal,
            sal_key="smoke_sha",
            drums_3band_cache_dir=d3_cache_dir,
            wav5=wav5,
            sample_rate=SR,
            acoustic_u_np=ac_441,
            times_ms_np=coch.times_ms,
            is_v44_d1=True,
        )
        assert d3 is not None and np.allclose(d3, d3_ref, atol=1e-6)
        assert (d3_cache_dir / "smoke_sha.npz").is_file()
        assert load_drums_3band_v44_npz(d3_cache_dir / "smoke_sha.npz") is not None

        # Cached hit with wav5=None (simulating cached salience!) STILL returns exact pure-DSP d3 (never None!)
        sal_hit, d3_hit = resolve_prompt_drums_3band_100hz(
            sal=sal,
            sal_key="smoke_sha",
            drums_3band_cache_dir=d3_cache_dir,
            wav5=None,
            sample_rate=SR,
            acoustic_u_np=None,
            times_ms_np=None,
            is_v44_d1=False,
        )
        assert d3_hit is not None and np.allclose(d3_hit, d3_ref, atol=1e-6)
        assert sal_hit.drums_3band_100hz is not None and np.allclose(sal_hit.drums_3band_100hz, d3_ref, atol=1e-6)

        # Cochlear-only fallback (when wav5 unavailable & no disk cache) active-P95 normalizes into [0, 4.0]
        _, d3_fb = resolve_prompt_drums_3band_100hz(
            sal=sal,
            sal_key="uncached_sha",
            drums_3band_cache_dir=None,
            wav5=None,
            sample_rate=SR,
            acoustic_u_np=ac_441,
            times_ms_np=coch.times_ms,
            is_v44_d1=True,
        )
        assert d3_fb is not None
        assert float(d3_fb.min()) >= 0.0 and float(d3_fb.max()) <= 4.0
        for bi in range(3):
            pos = d3_fb[:, bi][d3_fb[:, bi] > 1e-4]
            if pos.size > 0:
                assert float(np.percentile(pos, 95)) <= 1.05
        sal = sal_attached

        gm = run_grpo_step_on_song(
            policy=net,
            ref_decoder=ref.decoder,
            engine=engine,
            times_ms_np=coch.times_ms,
            acoustic_u_np=ac_441,
            duration_ms=float(coch.duration_ms),
            beat_grid=bg,
            salience=sal,
            audio_ssm=ssm,
            diff_token="sunny:8.50",
            dan_tier=None,
            target_sunny_sr=8.5,
            rc_ln_mode="pure_rice",
            style_major="jacks",
            style_subtype="chordjacks",
            group_size=2,
            temperature=0.85,
            ppo_epochs=1,
            max_steps=30,
            seed=44,
            optimizer=opt_grpo,
            target_zero_lag_ms=0.0,
            use_cuda_graphs=False,
            reward_profile="v4.4",
            matched_prior_beat_sim=ssm.matched_prior_beat_sim,
            drums_3band_100hz=d3,
        )
        assert math.isfinite(gm["loss_total"])
        assert math.isfinite(gm["mean_r_env"])
        assert math.isfinite(gm["mean_r_craft"])
        assert 0.0 <= gm["mean_subbeat_accent_fidelity"] <= 1.0
        assert 0.0 <= gm["mean_beat_gated_motif_consistency"] <= 1.0
        assert torch.equal(net.decoder.aux_future_size_head.weight, aux_snap)

        # 3) v4.4 GRPO rollout-vs-parallel logp & KL exact parity with active matched_prior_beat_sim
        ref_p = LiquidManiaV4Net(mcfg).eval()
        ref_p.load_state_dict(net.state_dict())
        beats_np = bg.ms_to_beat(coch.times_ms).astype(np.float64)
        with torch.no_grad():
            enc_out = net.encode(
                torch.from_numpy(ac_441).unsqueeze(0),
                torch.from_numpy(coch.times_ms).unsqueeze(0),
                torch.from_numpy(beats_np).unsqueeze(0),
                torch.tensor([coch.times_ms.size], dtype=torch.long),
            )
        # Construct non-trivial matched_prior_beat_sim (mix of >=0.98 identical beats and <0.90 fill beats)
        n_b = int(ssm.matched_prior_bar.size)
        custom_bsim = np.zeros((n_b, 4), dtype=np.float32)
        for bi in range(n_b):
            custom_bsim[bi] = [0.99, 0.97, 0.88, 0.99]
        ssm_custom = AudioSSMResult(
            matched_prior_bar=np.array([-1] + [0] * max(0, n_b - 1), dtype=np.int32),
            matched_prior_sim=np.array([0.0] + [0.98] * max(0, n_b - 1), dtype=np.float32),
            adjacent_bar_sim=ssm.adjacent_bar_sim,
            novelty=ssm.novelty,
            matched_prior_beat_sim=custom_bsim,
        )
        trajs = net.rollout_from_encoded(
            enc_out=enc_out,
            times_ms_np=coch.times_ms,
            beats_np=beats_np,
            t_song_ms=float(coch.duration_ms),
            beat_grid=bg,
            audio_ssm=ssm_custom,
            diff_token="sunny:8.50",
            rc_ln_mode="pure_rice",
            style_major="jacks",
            style_subtype="chordjacks",
            num_rollouts=2,
            temperature=0.85,
            seeds=(101, 102),
            max_steps=30,
            use_cuda_graphs=False,
            matched_prior_beat_sim=custom_bsim,
        )
        g_batch = collate_grpo_trajectories(
            trajs,
            times_ms_np=coch.times_ms,
            beats_np=beats_np,
            beat_grid=bg,
            audio_ssm=ssm_custom,
            prefix_vocab=net.prefix_vocab,
            diff_token="sunny:8.50",
            rc_ln_mode="pure_rice",
            style_major="jacks",
            style_subtype="chordjacks",
            q_chunk_size=mcfg.q_chunk_size,
            w_look_ms=mcfg.w_look_sec * 1000.0,
            matched_prior_beat_sim=custom_bsim,
        )
        assert g_batch["ssm_matched_prior_beat_sim"].shape == (2, n_b, 4)
        ev = evaluate_grpo_policy_and_kl(
            net.decoder,
            ref_p.decoder,
            enc_out.expand(2, -1, -1),
            g_batch,
            temperature=0.85,
            sustain_pos_weight=mcfg.sustain_pos_weight,
        )
        valid = ev["is_valid_step"]
        note = ev["is_note_step"]
        assert torch.allclose(ev["logp_ptr"][valid], g_batch["old_logp_ptr"][valid], atol=1e-4, rtol=1e-4)
        if bool(note.any()):
            assert torch.allclose(ev["logp_chord"][note], g_batch["old_logp_chord"][note], atol=1e-4, rtol=1e-4)
        for k in ("kl_ptr", "kl_chord", "kl_sg", "kl_hs", "kl_vol"):
            assert float(ev[k].abs().max().item()) < 1e-5

        # 4) v4.4 GRPO rollout-vs-PPO parity when audio_ssm.matched_prior_beat_sim is None (fallback g_beat == sim_bar)
        ssm_no_bsim = AudioSSMResult(
            matched_prior_bar=np.array([-1] + [0] * max(0, n_b - 1), dtype=np.int32),
            matched_prior_sim=np.array([0.0] + [0.98] * max(0, n_b - 1), dtype=np.float32),
            adjacent_bar_sim=ssm.adjacent_bar_sim,
            novelty=ssm.novelty,
            matched_prior_beat_sim=None,
        )
        trajs_none = net.rollout_from_encoded(
            enc_out=enc_out,
            times_ms_np=coch.times_ms,
            beats_np=beats_np,
            t_song_ms=float(coch.duration_ms),
            beat_grid=bg,
            audio_ssm=ssm_no_bsim,
            diff_token="sunny:8.50",
            rc_ln_mode="pure_rice",
            style_major="jacks",
            style_subtype="chordjacks",
            num_rollouts=2,
            temperature=0.85,
            seeds=(201, 202),
            max_steps=30,
            use_cuda_graphs=False,
            matched_prior_beat_sim=None,
        )
        g_batch_none = collate_grpo_trajectories(
            trajs_none,
            times_ms_np=coch.times_ms,
            beats_np=beats_np,
            beat_grid=bg,
            audio_ssm=ssm_no_bsim,
            prefix_vocab=net.prefix_vocab,
            diff_token="sunny:8.50",
            rc_ln_mode="pure_rice",
            style_major="jacks",
            style_subtype="chordjacks",
            q_chunk_size=mcfg.q_chunk_size,
            w_look_ms=mcfg.w_look_sec * 1000.0,
        )
        assert "ssm_matched_prior_beat_sim" not in g_batch_none
        assert "matched_prior_beat_sim" not in g_batch_none
        ev_none = evaluate_grpo_policy_and_kl(
            net.decoder,
            ref_p.decoder,
            enc_out.expand(2, -1, -1),
            g_batch_none,
            temperature=0.85,
            sustain_pos_weight=mcfg.sustain_pos_weight,
        )
        valid_n = ev_none["is_valid_step"]
        note_n = ev_none["is_note_step"]
        assert torch.allclose(ev_none["logp_ptr"][valid_n], g_batch_none["old_logp_ptr"][valid_n], atol=1e-4, rtol=1e-4)
        if bool(note_n.any()):
            assert torch.allclose(ev_none["logp_chord"][note_n], g_batch_none["old_logp_chord"][note_n], atol=1e-4, rtol=1e-4)
        for k in ("kl_ptr", "kl_chord", "kl_sg", "kl_hs", "kl_vol"):
            assert float(ev_none[k].abs().max().item()) < 1e-5
