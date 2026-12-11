"""Unit, numerical equivalence, cache-hit, and AST isolation tests for Liquid-Mania v4.4 training speedups.

Verifies all 6 Blackwell G4 throughput optimizations with ZERO quality degradation:
  1. TF32 enablement + 0-D GPU tensor SFT accumulators (zero per-microbatch .item() syncs) + NaN/Inf skip parity.
  2. Fused ``torch._foreach_lerp_`` in ``ModelEMA.update()`` (<1e-6 max_abs_diff vs reference on CPU & CUDA,
     including frozen params, buffers, ``_orig_mod`` wrapper, requires_grad toggle, and state_dict roundtrip).
  3. SFT config saturation (``eff_batch_size=32``, ``bucket_batch_size=16``, ``max_n_budget=72000``,
     ``max_l_budget=384000``, ``bucket_window_size=256``, ``num_workers=20``, ``prefetch_factor=4``) +
     worker BLAS/OpenMP single-thread pinning.
  4. Single-decode waveform sharing in ``V4SFTDataset.__getitem__`` (``load_5ch_48k`` called ONCE on dual miss)
     + crash-safe ``prewarm_v44_cache.py`` end-to-end smoke & idempotent skip verification.
  5. Reusable in-RAM ``val_precomputed_cache`` in ``evaluate_val_rollouts`` producing BIT-EXACT identical
     generated charts & metrics with 0 audio decodes and 0 Stage-1 DSP calls on warm pass.
  6. Parallel CPU diagnostics in ``collect_song_grpo_group`` (bit-exact rewards/advantages vs serial) +
     fused multi-group GPU PPO batching (``micro_batch_rollouts=16``) matching ``mb=4`` loss/KL/gradients.
  7. YAML config validation with locked Stage-1 hash ``4b63bc9be9a53d2b`` and zero ``C:`` paths.
  8. Strict AST isolation across all 25 restricted files (0 violations).
"""

from __future__ import annotations

import ast
import copy
from dataclasses import replace
import gc
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn
import yaml

from liquid_mania.v4.audio_ssm import AudioSSMResult, compute_audio_ssm, extract_shared_100hz_features
from liquid_mania.v4.eval.audio_salience import (
    attach_stem_envelopes_to_salience,
    compute_audio_salience,
)
from liquid_mania.v4.eval.critic import NUM_STYLE_TOKENS_V43, CraftCriticV4
from liquid_mania.v4.eval.diagnostics import (
    attach_drums_3band_to_salience,
    compute_drums_3band_100hz,
)
from liquid_mania.v4.eval.grpo_reward import GrpoRewardEngine
from liquid_mania.v4.eval.schema import CalibrationConfig, EvalChart
from liquid_mania.v4.model.cochlear_async import (
    ACOUSTIC_DIM_D1_V44,
    ACOUSTIC_DIM_D1_V44_STAGE1,
    extract_cochlear_events,
    frontend_cfg_hash,
)
from liquid_mania.v4.model.liquid_v4_net import (
    LiquidManiaV4Net,
    V4GenerationRequest,
    V4ModelConfig,
)
from liquid_mania.v4.structure import evaluate_structure_at_events
from liquid_mania.v4.timing.interface import BeatGrid, RedLine
from liquid_mania.v4.training.dataset import (
    Stage1FeatureCache,
    SyncIndexEntry,
    V4ChartMeta,
    V4SFTDataset,
    compute_audio_ssm_v44,
    load_drums_3band_v44_npz,
    load_v44_ssm_npz,
)
from liquid_mania.v4.training.losses import V4LossBreakdown
from liquid_mania.v4.training.prewarm_v44_cache import prewarm_v44_cache
from liquid_mania.v4.training.trainer_grpo import (
    _merge_grpo_group_batches,
    apply_grpo_ppo_updates,
    collect_song_grpo_group,
    freeze_non_grpo_parameters,
    make_grpo_optimizer,
)
from liquid_mania.v4.training.trainer_sft import (
    ModelEMA,
    SftMetricAccumulator,
    _configure_cuda_throughput,
    _sft_dataloader_worker_init,
    _strip_orig_mod_prefix,
    evaluate_val_rollouts,
    make_fused_adamw,
    make_grad_scaler,
    step_optimizer_and_ema,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SR = 48000
LOCKED_V44_CFG_HASH = "4b63bc9be9a53d2b"


# ---------------------------------------------------------------------------
# Shared Synthetic Fixtures
# ---------------------------------------------------------------------------


def _synth_5ch_audio(duration_sec: float = 4.0, bpm: float = 160.0, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(round(duration_sec * SR))
    t = np.arange(n, dtype=np.float64) / float(SR)
    beat_sec = 60.0 / bpm
    drums = np.zeros(n, dtype=np.float32)
    bt = 0.05
    b_idx = 0
    while bt < duration_sec - 0.05:
        i0 = int(round(bt * SR))
        ln = min(int(0.03 * SR), n - i0)
        if ln > 0:
            env = np.exp(-np.linspace(0.0, 6.0, ln, dtype=np.float32))
            freq = 90.0 if (b_idx % 2 == 0) else 950.0
            drums[i0 : i0 + ln] += 0.65 * env * np.sin(2.0 * np.pi * freq * np.arange(ln) / SR).astype(np.float32)
        bt += beat_sec * 0.5
        b_idx += 1
    bass = (0.18 * np.sin(2.0 * np.pi * 110.0 * t)).astype(np.float32)
    vocals = (0.12 * np.sin(2.0 * np.pi * 440.0 * t) * (0.5 + 0.5 * np.sin(2.0 * np.pi * 0.5 * t))).astype(np.float32)
    other = (0.10 * np.sin(2.0 * np.pi * 660.0 * t) + 0.01 * rng.standard_normal(n)).astype(np.float32)
    mix = np.clip(drums + bass + vocals + other, -1.0, 1.0).astype(np.float32)
    return np.stack([mix, drums, bass, vocals, other], axis=0).astype(np.float32)


def _make_meta(
    chart_id: str,
    sha: str,
    *,
    split: str = "val",
    sunny_sr: float = 6.5,
    duration_sec: float = 4.0,
) -> V4ChartMeta:
    return V4ChartMeta(
        chart_id=chart_id,
        audio_sha256=sha,
        cluster_id=f"cl_{sha[:8]}",
        split=split,
        source_tier="ranked",
        note_count=120,
        grouped_rows_1ms=120,
        duration_sec=duration_sec,
        audio_filename=f"{sha[:8]}.ogg",
        has_nontrivial_hitsounds=False,
        chart_mode_v4="PURE_RC",
        is_vibro_spam=False,
        sunny_sr=sunny_sr,
        sunny_sr_rates=(sunny_sr * 0.75, sunny_sr * 0.85, sunny_sr, sunny_sr * 1.1, sunny_sr * 1.2, sunny_sr * 1.3),
        dan_tier=None,
        tags=("stream",),
        style_major="stream",
        style_subtype="rolls",
        style_tech=False,
    )


def _make_sync_entry(chart_id: str, sha: str, *, shift_ms: float = 0.0) -> SyncIndexEntry:
    return SyncIndexEntry(
        chart_id=chart_id,
        audio_sha256=sha,
        is_synced=True,
        sync_reason="ok",
        coverage=0.95,
        offgrid_ratio=0.05,
        lame_mode="0x",
        lag_ms=0.0,
        shift_ms=shift_ms,
        contrast=10.0,
    )


def _make_eval_chart(grid: BeatGrid, n_notes: int = 32) -> EvalChart:
    starts = np.linspace(100.0, 3500.0, n_notes, dtype=np.float64)
    lanes = (np.arange(n_notes, dtype=np.uint8) % 4).astype(np.uint8)
    return EvalChart(
        start_ms=starts,
        end_ms=starts.copy(),
        lane=lanes,
        is_ln=np.zeros(n_notes, dtype=bool),
        hitsound=np.zeros(n_notes, dtype=np.uint8),
        volume=np.full(n_notes, 75, dtype=np.uint8),
        beat_grid=grid,
        rc_ln_mode="pure_rice",
        is_generated_v4_rc=False,
        dan_tier=None,
        target_sunny_sr=6.5,
        style_tags=(),
        has_nontrivial_hitsounds=False,
        style_major="stream",
        style_subtype="rolls",
        style_tech=False,
    )


def _make_small_v44_config(demucs_variant: str = "D1") -> V4ModelConfig:
    return V4ModelConfig(
        trigger_variant="A3",
        demucs_variant=demucs_variant,  # type: ignore[arg-type]
        frontend_version="v4.4",
        use_section_channel=True,
        d_model=32,
        enc_layers=4,
        dec_layers=2,
        d_ff=64,
        n_heads=2,
        d_ptr=16,
        q_chunk_size=16,
        d_z=8,
        residual_dropout=0.0,
        ssm_version="v4.4",
        use_subframe_anchor_lerp=True,
        use_aux_future_size_head=True,
        emit_drop_prob=0.12,
        ssm_bar_drop_prob=0.15,
    )


class _Counting5ChAudioLoader:
    """In-memory 5-channel audio loader tracking exact decode call counts per sha."""

    def __init__(self, wav_map: dict[str, np.ndarray]) -> None:
        self._wavs = {k.lower(): np.ascontiguousarray(v, dtype=np.float32) for k, v in wav_map.items()}
        self.load_5ch_calls: dict[str, int] = {}
        self.load_mono_calls: dict[str, int] = {}

    def has_audio(self, sha: str) -> bool:
        return sha.lower() in self._wavs

    def has_demucs(self, sha: str) -> bool:
        k = sha.lower()
        return k in self._wavs and self._wavs[k].ndim == 2 and self._wavs[k].shape[0] >= 5

    def load_mono_48k(self, sha: str) -> np.ndarray:
        k = sha.lower()
        self.load_mono_calls[k] = self.load_mono_calls.get(k, 0) + 1
        w = self._wavs[k]
        return np.ascontiguousarray(w[0] if w.ndim == 2 else w, dtype=np.float32)

    def load_5ch_48k(self, sha: str) -> np.ndarray:
        k = sha.lower()
        self.load_5ch_calls[k] = self.load_5ch_calls.get(k, 0) + 1
        return self._wavs[k].copy()

    @property
    def total_5ch_calls(self) -> int:
        return sum(self.load_5ch_calls.values())


def _reference_ema_update(
    shadow: dict[str, torch.Tensor],
    model: nn.Module,
    d: float,
) -> None:
    """Exact pre-optimization reference loop implementation of ModelEMA.update."""
    src = _strip_orig_mod_prefix(model.state_dict())
    frozen_names = {
        k.replace("._orig_mod.", ".").removeprefix("_orig_mod.")
        for k, p in getattr(model, "_orig_mod", model).named_parameters()
        if not p.requires_grad
    }
    for k, v in src.items():
        if k in frozen_names and k in shadow:
            continue
        if k not in shadow:
            shadow[k] = v.detach().clone().to(dtype=torch.float32) if v.is_floating_point() else v.detach().clone()
            continue
        sh = shadow[k]
        if sh.is_floating_point():
            sh.mul_(d).add_(v.detach().to(device=sh.device, dtype=sh.dtype), alpha=1.0 - d)
        else:
            sh.copy_(v.detach().to(device=sh.device))


# ---------------------------------------------------------------------------
# 1. Fused ModelEMA._foreach_lerp_ Numerical Equivalence (CPU & CUDA)
# ---------------------------------------------------------------------------


class TestFusedModelEMA:
    @pytest.mark.parametrize("device_str", ["cpu", "cuda"])
    def test_fused_foreach_lerp_matches_reference_across_10_steps_and_edge_cases(
        self, device_str: str
    ) -> None:
        if device_str == "cuda" and not torch.cuda.is_available():
            pytest.skip("CUDA unavailable")
        device = torch.device(device_str)
        torch.manual_seed(2044)

        class _ToyNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.fc1 = nn.Linear(16, 32)
                self.bn = nn.BatchNorm1d(32)
                self.frozen = nn.Linear(32, 16)
                self.fc2 = nn.Linear(16, 8)
                self.register_buffer("step_counter", torch.tensor(0, dtype=torch.int64))

        net = _ToyNet().to(device)
        net.frozen.requires_grad_(False)

        ema = ModelEMA(net, decay=0.995, warmup_steps=5)
        ref_shadow = {k: v.detach().clone() for k, v in ema.shadow.items()}

        # Wrap with _orig_mod like torch.compile
        class _Wrap(nn.Module):
            def __init__(self, inner: nn.Module) -> None:
                super().__init__()
                self._orig_mod = inner

        wrapped = _Wrap(net)

        for step_i in range(1, 11):
            with torch.no_grad():
                for p in net.parameters():
                    p.add_(torch.randn_like(p) * 0.05)
                net.bn.running_mean.add_(0.01 * step_i)
                net.step_counter.add_(1)
            # Toggle requires_grad mid-run on step 6 to verify cache invalidation!
            if step_i == 6:
                net.frozen.weight.requires_grad_(True)
            if step_i == 8:
                net.frozen.weight.requires_grad_(False)

            d_fast = ema.update(wrapped if step_i % 2 == 0 else net)
            _reference_ema_update(ref_shadow, net, d_fast)

            assert ema.num_updates == step_i
            for k, ref_v in ref_shadow.items():
                got_v = ema.shadow[k]
                if ref_v.is_floating_point():
                    diff = float((got_v - ref_v).abs().max().item())
                    assert diff < 1e-6, f"EMA drift on {k} step={step_i}: max_abs_diff={diff}"
                else:
                    assert torch.equal(got_v, ref_v), f"Non-float buffer mismatch on {k}"

        # state_dict / load_state_dict roundtrip invalidates cache and stays exact
        sd = ema.state_dict()
        ema2 = ModelEMA(net, decay=0.995, warmup_steps=5)
        ema2.load_state_dict(sd, device=device)
        assert ema2.num_updates == 10
        with torch.no_grad():
            for p in net.parameters():
                p.add_(0.1)
        d1 = ema.update(net)
        d2 = ema2.update(net)
        assert d1 == pytest.approx(d2)
        for k in ema.shadow:
            if ema.shadow[k].is_floating_point():
                assert float((ema.shadow[k] - ema2.shadow[k]).abs().max().item()) < 1e-6
            else:
                assert torch.equal(ema.shadow[k], ema2.shadow[k])

    @pytest.mark.parametrize("device_str", ["cpu", "cuda"])
    def test_ema_bf16_fp16_mixed_dtype_midrun_cast_and_weakref_finalizer(self, device_str: str) -> None:
        if device_str == "cuda" and not torch.cuda.is_available():
            pytest.skip("CUDA unavailable")
        device = torch.device(device_str)
        torch.manual_seed(3044)

        net = nn.Sequential(nn.Linear(16, 24), nn.LayerNorm(24), nn.Linear(24, 8)).to(device)
        ema = ModelEMA(net, decay=0.99, warmup_steps=5)
        ref_shadow = {k: v.detach().clone() for k, v in ema.shadow.items()}

        # 3 steps in FP32 (populates fast foreach cache)
        for _ in range(3):
            with torch.no_grad():
                for p in net.parameters():
                    p.add_(torch.randn_like(p) * 0.05)
            d = ema.update(net)
            _reference_ema_update(ref_shadow, net, d)

        # Mid-run cast to BF16 -> cache MUST invalidate cleanly and match reference fp32 shadow!
        net.to(dtype=torch.bfloat16)
        for _ in range(4):
            with torch.no_grad():
                for p in net.parameters():
                    p.add_(torch.randn_like(p) * 0.05)
            d = ema.update(net)
            _reference_ema_update(ref_shadow, net, d)
            for k, ref_v in ref_shadow.items():
                got_v = ema.shadow[k]
                assert got_v.dtype == torch.float32
                assert float((got_v - ref_v).abs().max().item()) < 1e-5

        # Mid-run cast to FP16 on CUDA (or CPU float16) -> also matches reference fp32 shadow!
        net.to(dtype=torch.float16)
        for _ in range(3):
            with torch.no_grad():
                for p in net.parameters():
                    p.add_(torch.randn_like(p) * 0.05)
            d = ema.update(net)
            _reference_ema_update(ref_shadow, net, d)
            for k, ref_v in ref_shadow.items():
                got_v = ema.shadow[k]
                assert got_v.dtype == torch.float32
                assert float((got_v - ref_v).abs().max().item()) < 1e-5

        # weakref.finalize clears cached parameter references when raw_model is garbage-collected
        assert len(ema._cache_params) > 0
        del net
        gc.collect()
        assert len(ema._cache_params) == 0
        assert len(ema._cache_fp_groups) == 0 and len(ema._cache_fp_cast) == 0


# ---------------------------------------------------------------------------
# 2. Zero-Sync GPU SFT Accumulator, TF32, Worker Init & NaN/Inf Guard
# ---------------------------------------------------------------------------


class TestZeroSyncAccumulatorAndGuards:
    @pytest.mark.parametrize("device_str", ["cpu", "cuda"])
    def test_gpu_metric_accumulator_exact_sums_and_rescale(self, device_str: str) -> None:
        if device_str == "cuda" and not torch.cuda.is_available():
            pytest.skip("CUDA unavailable")
        device = torch.device(device_str)
        accum = SftMetricAccumulator(device)

        ref_win = [0.0] * 7
        ref_gnorm = 0.0
        rng = np.random.default_rng(99)

        for step_idx in range(4):
            step_ref = [0.0] * 7
            scales = [0.5, 0.5] if step_idx != 2 else [0.25, 0.5, 0.5]  # step 2 tests acc_charts != eff_batch_size
            for sc in scales:
                vals = [float(v) for v in rng.uniform(0.1, 5.0, size=7)]
                z = torch.zeros((), dtype=torch.float32, device=device)
                bd = V4LossBreakdown(
                    total=torch.tensor(vals[0], dtype=torch.float32, device=device),
                    l_time=torch.tensor(vals[1], dtype=torch.float32, device=device),
                    l_pointer=z,
                    l_offset=z,
                    l_note=torch.tensor(vals[2], dtype=torch.float32, device=device),
                    l_chord=z,
                    l_sustain_gate=z,
                    l_sustain_dur=z,
                    l_hitsound=torch.tensor(vals[3], dtype=torch.float32, device=device),
                    l_hs_class=z,
                    l_volume=z,
                    offset_mae_ms=torch.tensor(vals[6], dtype=torch.float32, device=device),
                    l_lookahead=torch.tensor(vals[4], dtype=torch.float32, device=device),
                    chord_weight_mean=torch.tensor(vals[5], dtype=torch.float32, device=device),
                )
                accum.add_microbatch(bd, sc)
                for j in range(7):
                    step_ref[j] += vals[j] * sc
            if step_idx == 2:
                corr = 1.0 / sum(scales)
                accum.scale_microbatch(corr)
                step_ref = [v * corr for v in step_ref]

            gn = 0.75 + 0.1 * step_idx
            accum.commit_step(gn)
            for j in range(7):
                ref_win[j] += step_ref[j]
            ref_gnorm += gn

        flushed = accum.flush_window()
        assert flushed["window_steps"] == 4
        keys = ("mean_loss", "mean_time", "mean_note", "mean_hs", "mean_la", "mean_cw", "mean_mae")
        for j, k in enumerate(keys):
            assert float(flushed[k]) == pytest.approx(ref_win[j] / 4.0, abs=1e-5)
        assert float(flushed["mean_gnorm"]) == pytest.approx(ref_gnorm / 4.0, abs=1e-6)
        assert accum.win_steps == 0

    def test_nan_inf_skip_guard_cuda_bf16_and_tf32_and_worker_init(self) -> None:
        if torch.cuda.is_available():
            dev = torch.device("cuda")
            _configure_cuda_throughput(dev)
            assert torch.backends.cuda.matmul.allow_tf32 is True
            assert torch.backends.cudnn.allow_tf32 is True
        else:
            dev = torch.device("cpu")

        lin = nn.Linear(8, 4).to(dev)
        ema = ModelEMA(lin, decay=0.99, warmup_steps=5)
        opt = make_fused_adamw(lin, lr=1e-3, device_type=dev.type)
        scaler = make_grad_scaler(enabled=False, device_type=dev.type)

        w_snap = lin.weight.detach().clone()
        sh_snap = ema.shadow["weight"].detach().clone()

        # Inject Inf gradient under BF16 path (use_scaler=False) -> MUST skip & preserve weights/EMA!
        for p in lin.parameters():
            p.grad = torch.ones_like(p) * 0.1
        lin.weight.grad.view(-1)[0] = float("inf")
        applied, gnorm = step_optimizer_and_ema(
            raw_model=lin, optimizer=opt, ema=ema, scaler=scaler, use_scaler=False, grad_clip=1.0, step=1
        )
        assert applied is False
        assert not math.isfinite(gnorm)
        assert ema.num_updates == 0
        assert torch.equal(lin.weight, w_snap)
        assert torch.equal(ema.shadow["weight"], sh_snap)

        # Finite step succeeds cleanly
        for p in lin.parameters():
            p.grad = torch.ones_like(p) * 0.1
        applied_ok, gnorm_ok = step_optimizer_and_ema(
            raw_model=lin, optimizer=opt, ema=ema, scaler=scaler, use_scaler=False, grad_clip=1.0, step=2
        )
        assert applied_ok is True
        assert math.isfinite(gnorm_ok) and gnorm_ok > 0.0
        assert ema.num_updates == 1

        # DataLoader worker init pins BLAS/OpenMP & torch threads to 1
        old_omp = os.environ.get("OMP_NUM_THREADS")
        old_threads = torch.get_num_threads()
        try:
            _sft_dataloader_worker_init(0)
            assert os.environ.get("OMP_NUM_THREADS") == "1"
            assert os.environ.get("MKL_NUM_THREADS") == "1"
            assert os.environ.get("OPENBLAS_NUM_THREADS") == "1"
            assert torch.get_num_threads() == 1
        finally:
            if old_omp is None:
                os.environ.pop("OMP_NUM_THREADS", None)
            else:
                os.environ["OMP_NUM_THREADS"] = old_omp
            torch.set_num_threads(old_threads)


# ---------------------------------------------------------------------------
# 3. Single-Decode Sharing in V4SFTDataset + Pre-Warm CLI Smoke Test
# ---------------------------------------------------------------------------


class TestSingleDecodeAndPrewarmCache:
    def test_v4_sft_dataset_decodes_5ch_once_on_dual_miss_for_unit_and_varispeed(
        self, tmp_path: Path
    ) -> None:
        sha = "a" * 64
        wav5 = _synth_5ch_audio(duration_sec=3.0, bpm=150.0, seed=11)
        loader = _Counting5ChAudioLoader({sha: wav5})
        grid = BeatGrid((RedLine(time_ms=50.0, bpm=150.0, meter=4),))
        meta = _make_meta("chart_single_decode", sha, split="train", duration_sec=3.0)
        chart = _make_eval_chart(grid)
        sync_index = {meta.chart_id: _make_sync_entry(meta.chart_id, sha)}
        mcfg = _make_small_v44_config("D1")

        # 1) Unit rate (rate=1.0): BOTH Stage-1 and ssm_v4_4 miss -> load_5ch_48k called ONCE!
        cdir_unit = tmp_path / "cache_unit"
        ds_unit = V4SFTDataset(
            [meta],
            sync_index=sync_index,
            canonical_dir=tmp_path,
            audio_loader=loader,  # type: ignore[arg-type]
            salience_cache_dir=None,
            cache_dir=cdir_unit,
            model_config=mcfg,
            is_train=True,
            cache_storage_mode="u8z",
            p_varispeed=0.0,
            p_mirror=0.0,
            p_grid_jitter=0.0,
            p_octave_relabel=0.0,
            seed=44,
            stage1_max_workers=1,
            grids={meta.chart_id: grid},
            charts={meta.chart_id: chart},
        )
        item1 = ds_unit[0]
        assert loader.load_5ch_calls.get(sha, 0) == 1, f"Expected 1 decode on dual miss, got {loader.load_5ch_calls}"
        assert item1["acoustic_u"].shape[1] == ACOUSTIC_DIM_D1_V44

        # Second call hits both Stage-1 & ssm_v4_4 -> ZERO decodes!
        _ = ds_unit[0]
        assert loader.load_5ch_calls.get(sha, 0) == 1

        # Verify cached ssm_v4_4 matches independent compute_audio_ssm_v44 bit-for-bit
        ref_ssm = compute_audio_ssm_v44(
            wav5[0], grid, sample_rate=SR, structure=None, drums_waveform=wav5[1]
        )
        g_hash = grid.base_beat_grid_hash()
        cached_ssm = load_v44_ssm_npz(cdir_unit / "ssm_v4_4" / f"{sha}_{g_hash}_v44.npz")
        assert cached_ssm is not None
        assert np.array_equal(cached_ssm.matched_prior_bar, ref_ssm.matched_prior_bar)
        assert np.allclose(cached_ssm.matched_prior_sim, ref_ssm.matched_prior_sim, atol=1e-6)
        assert np.allclose(cached_ssm.matched_prior_beat_sim, ref_ssm.matched_prior_beat_sim, atol=1e-6)

        # 2) Varispeed rate != 1.0: BOTH Stage-1 (rate!=1) and ssm_v4_4 (rate=1) miss -> STILL 1 decode!
        loader_vs = _Counting5ChAudioLoader({sha: wav5})
        ds_vs = V4SFTDataset(
            [meta],
            sync_index=sync_index,
            canonical_dir=tmp_path,
            audio_loader=loader_vs,  # type: ignore[arg-type]
            salience_cache_dir=None,
            cache_dir=tmp_path / "cache_vs",
            model_config=mcfg,
            is_train=True,
            cache_storage_mode="u8z",
            p_varispeed=1.0,
            p_mirror=0.0,
            p_grid_jitter=0.0,
            p_octave_relabel=0.0,
            seed=44,
            stage1_max_workers=1,
            grids={meta.chart_id: grid},
            charts={meta.chart_id: chart},
        )
        _ = ds_vs[0]
        assert loader_vs.load_5ch_calls.get(sha, 0) == 1
        # Verify varispeed cache_vs/ssm_v4_4 matches exact rate=1.0 reference SSM (zero varispeed contamination!)
        vs_ssm = load_v44_ssm_npz(tmp_path / "cache_vs" / "ssm_v4_4" / f"{sha}_{g_hash}_v44.npz")
        assert vs_ssm is not None
        assert np.array_equal(vs_ssm.matched_prior_bar, ref_ssm.matched_prior_bar)
        assert np.allclose(vs_ssm.matched_prior_sim, ref_ssm.matched_prior_sim, atol=1e-6)
        assert np.allclose(vs_ssm.matched_prior_beat_sim, ref_ssm.matched_prior_beat_sim, atol=1e-6)

    def test_prewarm_v44_cache_populates_all_3_caches_and_idempotent_rerun_skips(
        self, tmp_path: Path
    ) -> None:
        sft_yaml = yaml.safe_load((REPO_ROOT / "configs" / "v4" / "train_v4_4_sft.yaml").read_text(encoding="utf-8"))
        mcfg = V4ModelConfig(**sft_yaml["model"])
        assert frontend_cfg_hash(mcfg.to_frontend_config()) == LOCKED_V44_CFG_HASH

        sha1 = "1" * 64
        sha2 = "2" * 64
        wav1 = _synth_5ch_audio(duration_sec=3.0, bpm=150.0, seed=1)
        wav2 = _synth_5ch_audio(duration_sec=3.0, bpm=170.0, seed=2)
        loader = _Counting5ChAudioLoader({sha1: wav1, sha2: wav2})

        # Two charts sharing sha1 with different grids + one chart on sha2
        grid1a = BeatGrid((RedLine(time_ms=40.0, bpm=150.0, meter=4),))
        grid1b = BeatGrid((RedLine(time_ms=80.0, bpm=150.0, meter=4),))
        grid2 = BeatGrid((RedLine(time_ms=30.0, bpm=170.0, meter=4),))
        metas = [
            _make_meta("c1a", sha1, split="train", duration_sec=3.0),
            _make_meta("c1b", sha1, split="train", duration_sec=3.0),
            _make_meta("c2", sha2, split="val", duration_sec=3.0),
        ]
        grids = {"c1a": grid1a, "c1b": grid1b, "c2": grid2}
        cache_dir = tmp_path / "prewarm_cache"

        rep1 = prewarm_v44_cache(
            meta_rows=metas,
            grids=grids,
            model_config=mcfg,
            cache_dir=cache_dir,
            audio_loader=loader,
            storage_mode="u8z",
            workers=1,
            log_every=1,
        )
        assert rep1["cfg_hash"] == LOCKED_V44_CFG_HASH
        assert rep1["total_songs"] == 2
        assert rep1["computed"] == 2
        assert rep1["skipped"] == 0
        assert rep1["failed"] == 0
        assert rep1["stage1_written"] == 2
        assert rep1["ssm_written"] == 3  # 2 grids on sha1 + 1 grid on sha2
        assert rep1["d3_written"] == 2
        # Each unique song decoded EXACTLY ONCE even though sha1 has 2 charts!
        assert loader.load_5ch_calls[sha1] == 1
        assert loader.load_5ch_calls[sha2] == 1

        # Verify all 3 caches are readable with exact expected shapes & hashes
        s1_cache = Stage1FeatureCache(cache_dir, storage_mode="u8z")
        for sha in (sha1, sha2):
            loaded_s1 = s1_cache.load(sha, 100, LOCKED_V44_CFG_HASH)
            assert loaded_s1 is not None
            _, ac_u, dur_ms = loaded_s1
            assert ac_u.shape[1] == ACOUSTIC_DIM_D1_V44_STAGE1
            assert dur_ms > 2500.0
            d3 = load_drums_3band_v44_npz(cache_dir / "aligned_ssm" / "drums_3band_v44" / f"{sha}.npz")
            assert d3 is not None and d3.ndim == 2 and d3.shape[1] == 3
        for cid, sha in (("c1a", sha1), ("c1b", sha1), ("c2", sha2)):
            gh = grids[cid].base_beat_grid_hash()
            ssm = load_v44_ssm_npz(cache_dir / "ssm_v4_4" / f"{sha}_{gh}_v44.npz")
            assert ssm is not None and ssm.matched_prior_beat_sim is not None

        # Idempotent re-run skips everything with ZERO audio decodes!
        rep2 = prewarm_v44_cache(
            meta_rows=metas,
            grids=grids,
            model_config=mcfg,
            cache_dir=cache_dir,
            audio_loader=loader,
            storage_mode="u8z",
            workers=1,
            log_every=1,
        )
        assert rep2["computed"] == 0
        assert rep2["skipped"] == 2
        assert rep2["stage1_written"] == 0
        assert rep2["ssm_written"] == 0
        assert rep2["d3_written"] == 0
        assert loader.total_5ch_calls == 2  # unchanged!

        # V4SFTDataset immediately hits 100% cache on rate=1.0 with ZERO audio decodes!
        charts = {cid: _make_eval_chart(g) for cid, g in grids.items()}
        sync_idx = {m.chart_id: _make_sync_entry(m.chart_id, m.audio_sha256) for m in metas}
        ds = V4SFTDataset(
            metas,
            sync_index=sync_idx,
            canonical_dir=tmp_path,
            audio_loader=loader,  # type: ignore[arg-type]
            salience_cache_dir=None,
            cache_dir=cache_dir,
            model_config=mcfg,
            is_train=False,
            seed=44,
            grids=grids,
            charts=charts,
        )
        for i in range(len(ds)):
            _ = ds[i]
        assert loader.total_5ch_calls == 2  # still 0 extra decodes!

    def test_prewarm_d3_exact_nframes_when_ssm_exists_restores_threads_and_d1_demucs_guard(
        self, tmp_path: Path
    ) -> None:
        sft_yaml = yaml.safe_load((REPO_ROOT / "configs" / "v4" / "train_v4_4_sft.yaml").read_text(encoding="utf-8"))
        mcfg = V4ModelConfig(**sft_yaml["model"])

        # 1) Fail fast when D1 lacks demucs_dir and no audio_loader is injected
        with pytest.raises(ValueError, match="demucs-dir"):
            prewarm_v44_cache(
                meta_rows=[],
                grids={},
                model_config=mcfg,
                cache_dir=tmp_path / "no_demucs",
                audio_loader=None,
                webdataset_dir=tmp_path,
                demucs_dir=None,
            )

        # 2) Exact-integer-second song (3.0s = 144000 samples -> 144000 % 480 == 0 -> sal has 301 frames, ceil=300!)
        sha = "e" * 64
        wav5 = _synth_5ch_audio(duration_sec=3.0, bpm=150.0, seed=55)
        assert wav5.shape[1] == 3 * SR
        spec = extract_shared_100hz_features(wav5[0], sample_rate=SR)
        sal = compute_audio_salience(None, sample_rate=SR, spectral=spec)
        expected_frames = int(sal.times_ms.size)
        assert expected_frames == 301

        grid = BeatGrid((RedLine(time_ms=40.0, bpm=150.0, meter=4),))
        meta = _make_meta("c_d3_nf", sha, split="val", duration_sec=3.0)
        cache_dir = tmp_path / "d3_nframes_cache"
        loader = _Counting5ChAudioLoader({sha: wav5})

        # First populate everything, then delete ONLY drums_3band_v44 so ssm_v4_4 & stage1 already exist!
        prewarm_v44_cache(
            meta_rows=[meta],
            grids={"c_d3_nf": grid},
            model_config=mcfg,
            cache_dir=cache_dir,
            audio_loader=loader,
            storage_mode="u8z",
            workers=1,
            log_every=1,
        )
        d3_path = cache_dir / "aligned_ssm" / "drums_3band_v44" / f"{sha}.npz"
        assert d3_path.is_file()
        d3_path.unlink()

        # Verify caller thread settings are NOT mutated after workers=1 prewarm returns!
        old_omp = os.environ.get("OMP_NUM_THREADS")
        old_threads = torch.get_num_threads()
        os.environ["OMP_NUM_THREADS"] = "7"
        torch.set_num_threads(max(1, min(4, old_threads)))
        expected_threads = torch.get_num_threads()
        try:
            rep = prewarm_v44_cache(
                meta_rows=[meta],
                grids={"c_d3_nf": grid},
                model_config=mcfg,
                cache_dir=cache_dir,
                audio_loader=loader,
                storage_mode="u8z",
                workers=1,
                log_every=1,
            )
            assert os.environ.get("OMP_NUM_THREADS") == "7"
            assert torch.get_num_threads() == expected_threads
        finally:
            if old_omp is None:
                os.environ.pop("OMP_NUM_THREADS", None)
            else:
                os.environ["OMP_NUM_THREADS"] = old_omp
            torch.set_num_threads(old_threads)

        assert rep["stage1_written"] == 0
        assert rep["ssm_written"] == 0
        assert rep["d3_written"] == 1
        d3_loaded = load_drums_3band_v44_npz(d3_path)
        assert d3_loaded is not None
        assert d3_loaded.shape == (expected_frames, 3), f"Expected {(expected_frames, 3)}, got {d3_loaded.shape}"


# ---------------------------------------------------------------------------
# 4. In-RAM Val Cache in evaluate_val_rollouts Bit-Exact Parity
# ---------------------------------------------------------------------------


class TestCachedEvaluateValRollouts:
    def test_cached_val_rollouts_bit_exact_identical_and_zero_decode_on_warm_pass(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        torch.manual_seed(44)
        mcfg = _make_small_v44_config("D1")
        model = LiquidManiaV4Net(mcfg).eval()
        critic = CraftCriticV4(
            in_channels=37,
            global_align_dim=37,
            num_style_tokens=NUM_STYLE_TOKENS_V43,
            style_vocab_version="v4.4",
        ).eval()
        cal = CalibrationConfig(
            calibration_split="train",
            active_hole_p99_beats=12.0,
            boundary_uncovered_p99_beats=16.0,
            mechanical_loop_p99_bars=4,
            dan_median_sunny_sr={"alpha": 7.0},
            layer_a_quantiles={},
            train_ref_lag_ms=0.0,
            reward_version="v4.4",
        )

        sha1 = "c" * 64
        sha2 = "d" * 64
        wav1 = _synth_5ch_audio(duration_sec=3.0, bpm=150.0, seed=21)
        wav2 = _synth_5ch_audio(duration_sec=3.0, bpm=165.0, seed=22)
        loader = _Counting5ChAudioLoader({sha1: wav1, sha2: wav2})

        g1 = BeatGrid((RedLine(time_ms=40.0, bpm=150.0, meter=4),))
        g2 = BeatGrid((RedLine(time_ms=50.0, bpm=165.0, meter=4),))
        metas = [
            _make_meta("val_c1", sha1, split="val", duration_sec=3.0),
            _make_meta("val_c2", sha2, split="val", duration_sec=3.0),
        ]
        grids = {"val_c1": g1, "val_c2": g2}
        charts = {cid: _make_eval_chart(g) for cid, g in grids.items()}
        sync_idx = {m.chart_id: _make_sync_entry(m.chart_id, m.audio_sha256) for m in metas}
        val_ds = V4SFTDataset(
            metas,
            sync_index=sync_idx,
            canonical_dir=tmp_path,
            audio_loader=loader,  # type: ignore[arg-type]
            salience_cache_dir=None,
            cache_dir=tmp_path / "val_cache",
            model_config=mcfg,
            is_train=False,
            seed=44,
            grids=grids,
            charts=charts,
        )

        # Capture generated charts on every model.generate() call for bit-exact array comparison
        captured: list[dict[str, np.ndarray]] = []
        orig_gen = model.generate

        def _spy_gen(req: V4GenerationRequest, **kwargs: Any) -> Any:
            out = orig_gen(req, **kwargs)
            captured.append(
                {
                    "note_start_ms": out.note_start_ms.copy(),
                    "note_end_ms": out.note_end_ms.copy(),
                    "lanes": out.lanes.copy(),
                    "hitsound": out.hitsound.copy(),
                    "volume": out.volume.copy(),
                }
            )
            return out

        monkeypatch.setattr(model, "generate", _spy_gen)

        # 1) Cold uncached run (val_precomputed_cache=None)
        rep_cold = evaluate_val_rollouts(
            model,
            val_ds=val_ds,
            eval_val_limit=2,
            seed=123,
            cfg_scale=1.0,
            temperature=0.70,
            top_p=0.92,
            max_steps=40,
            critic=critic,
            calibration=cal,
            target_zero_lag_ms=0.0,
            val_eval_chart_ids=["val_c1", "val_c2"],
            reward_profile="v4.4",
            val_precomputed_cache=None,
        )
        charts_cold = captured[:]
        captured.clear()
        decodes_after_cold = loader.total_5ch_calls
        assert decodes_after_cold == 2

        # 2) First cached run populates val_precomputed_cache
        ram_cache: dict[Any, Any] = {}
        rep_pop = evaluate_val_rollouts(
            model,
            val_ds=val_ds,
            eval_val_limit=2,
            seed=123,
            cfg_scale=1.0,
            temperature=0.70,
            top_p=0.92,
            max_steps=40,
            critic=critic,
            calibration=cal,
            target_zero_lag_ms=0.0,
            val_eval_chart_ids=["val_c1", "val_c2"],
            reward_profile="v4.4",
            val_precomputed_cache=ram_cache,
        )
        charts_pop = captured[:]
        captured.clear()
        assert len(ram_cache) == 2
        decodes_after_pop = loader.total_5ch_calls
        assert decodes_after_pop == 4

        # 3) Second cached run MUST perform ZERO audio decodes and ZERO extract_cochlear_events calls!
        import liquid_mania.v4.model.liquid_v4_net as net_mod
        import liquid_mania.v4.training.trainer_sft as sft_mod

        def _forbid_cochlear(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("extract_cochlear_events should NOT be called on warm val_precomputed_cache!")

        monkeypatch.setattr(net_mod, "extract_cochlear_events", _forbid_cochlear)
        monkeypatch.setattr(sft_mod, "extract_cochlear_events", _forbid_cochlear)

        rep_warm = evaluate_val_rollouts(
            model,
            val_ds=val_ds,
            eval_val_limit=2,
            seed=123,
            cfg_scale=1.0,
            temperature=0.70,
            top_p=0.92,
            max_steps=40,
            critic=critic,
            calibration=cal,
            target_zero_lag_ms=0.0,
            val_eval_chart_ids=["val_c1", "val_c2"],
            reward_profile="v4.4",
            val_precomputed_cache=ram_cache,
        )
        charts_warm = captured[:]
        assert loader.total_5ch_calls == decodes_after_pop, "Warm val cache unexpectedly decoded audio!"

        # Verify BIT-EXACT identical generated charts & metrics across cold, pop, and warm!
        assert len(charts_cold) == len(charts_pop) == len(charts_warm) == 2
        for ci in range(2):
            for arr_k in ("note_start_ms", "note_end_ms", "lanes", "hitsound", "volume"):
                assert np.array_equal(charts_cold[ci][arr_k], charts_pop[ci][arr_k]), f"pop mismatch {arr_k}"
                assert np.array_equal(charts_cold[ci][arr_k], charts_warm[ci][arr_k]), f"warm mismatch {arr_k}"

        for m_key in (
            "r_craft",
            "r_env",
            "S_val",
            "LayerA_timing",
            "LayerA_composite",
            "subbeat_accent_fidelity",
            "beat_gated_motif_consistency",
            "prec_no_air",
            "recall_skeleton",
        ):
            assert rep_cold[m_key] == rep_pop[m_key], f"pop metric mismatch on {m_key}"
            assert rep_cold[m_key] == rep_warm[m_key], f"warm metric mismatch on {m_key}"

    def test_val_cache_distinct_keys_on_grid_or_ssm_change_and_encode_song_validation(
        self, tmp_path: Path
    ) -> None:
        torch.manual_seed(45)
        mcfg_v44 = _make_small_v44_config("D1")
        model_v44 = LiquidManiaV4Net(mcfg_v44).eval()
        mcfg_v43ssm = replace(mcfg_v44, ssm_version="v4.3")
        model_v43ssm = LiquidManiaV4Net(mcfg_v43ssm).eval()

        sha = "f" * 64
        wav = _synth_5ch_audio(duration_sec=2.5, bpm=150.0, seed=45)
        loader = _Counting5ChAudioLoader({sha: wav})
        g_a = BeatGrid((RedLine(time_ms=40.0, bpm=150.0, meter=4),))
        g_b = BeatGrid((RedLine(time_ms=90.0, bpm=150.0, meter=4),))
        meta = _make_meta("val_key_c1", sha, split="val", duration_sec=2.5)
        val_ds = V4SFTDataset(
            [meta],
            sync_index={meta.chart_id: _make_sync_entry(meta.chart_id, sha)},
            canonical_dir=tmp_path,
            audio_loader=loader,  # type: ignore[arg-type]
            salience_cache_dir=None,
            cache_dir=tmp_path / "val_key_cache",
            model_config=mcfg_v44,
            is_train=False,
            seed=45,
            grids={meta.chart_id: g_a},
            charts={meta.chart_id: _make_eval_chart(g_a)},
        )

        ram_cache: dict[Any, Any] = {}
        evaluate_val_rollouts(
            model_v44,
            val_ds=val_ds,
            eval_val_limit=1,
            seed=45,
            max_steps=20,
            val_eval_chart_ids=["val_key_c1"],
            reward_profile="v4.4",
            val_precomputed_cache=ram_cache,
        )
        assert len(ram_cache) == 1
        assert loader.total_5ch_calls == 1
        entry0 = next(iter(ram_cache.values()))
        # Redundant top-level duplicates dropped; canonical fields live inside precomputed_stage1
        assert "precomputed_stage1" in entry0
        assert "times_ms_np" not in entry0 and "acoustic_u_np" not in entry0 and "duration_ms" not in entry0

        # Mutate BeatGrid -> MUST produce a distinct cache key and reload!
        val_ds._grids[meta.chart_id] = g_b
        evaluate_val_rollouts(
            model_v44,
            val_ds=val_ds,
            eval_val_limit=1,
            seed=45,
            max_steps=20,
            val_eval_chart_ids=["val_key_c1"],
            reward_profile="v4.4",
            val_precomputed_cache=ram_cache,
        )
        assert len(ram_cache) == 2
        assert loader.total_5ch_calls == 2

        # Different ssm_version on model -> MUST produce a distinct cache key!
        evaluate_val_rollouts(
            model_v43ssm,
            val_ds=val_ds,
            eval_val_limit=1,
            seed=45,
            max_steps=20,
            val_eval_chart_ids=["val_key_c1"],
            reward_profile="v4.4",
            val_precomputed_cache=ram_cache,
        )
        assert len(ram_cache) == 3
        assert loader.total_5ch_calls == 3

        # Hardened encode_song(precomputed_stage1=...) validation checks
        good_s1 = entry0["precomputed_stage1"]
        ssm0 = entry0["eval_ssm"]

        def _req_with_s1(ps: dict[str, Any]) -> V4GenerationRequest:
            return V4GenerationRequest(
                waveform=np.empty((0,), dtype=np.float32),
                beat_grid=g_a,
                diff_token="sunny:6.50",
                rc_ln_mode="pure_rice",
                style_major="stream",
                style_subtype="rolls",
                cfg_scale=1.0,
                audio_ssm=ssm0,
                precomputed_stage1=ps,
            )

        # Length mismatch raises ValueError
        bad_len = dict(good_s1)
        bad_len["times_ms_np"] = good_s1["times_ms_np"][:-1]
        with pytest.raises(ValueError, match="length mismatch"):
            model_v44.encode_song(_req_with_s1(bad_len))

        # Empty times_ms raises ValueError
        bad_empty = dict(good_s1)
        bad_empty["times_ms_np"] = np.zeros((0,), dtype=np.float64)
        bad_empty["acoustic_u_np"] = np.zeros((0, mcfg_v44.acoustic_dim), dtype=np.float32)
        with pytest.raises(ValueError, match="non-empty 1D"):
            model_v44.encode_song(_req_with_s1(bad_empty))

        # Non-finite duration_ms raises ValueError
        bad_dur = dict(good_s1)
        bad_dur["duration_ms"] = float("nan")
        with pytest.raises(ValueError, match="duration_ms must be finite"):
            model_v44.encode_song(_req_with_s1(bad_dur))

        # Empty rms_10hz_db raises ValueError
        bad_rms = dict(good_s1)
        bad_rms["rms_10hz_db"] = np.zeros((0,), dtype=np.float32)
        with pytest.raises(ValueError, match="rms_10hz_db must be non-empty 1D"):
            model_v44.encode_song(_req_with_s1(bad_rms))

        # Non-finite active_skip_thresh_db raises ValueError
        bad_thr = dict(good_s1)
        bad_thr["active_skip_thresh_db"] = float("inf")
        with pytest.raises(ValueError, match="active_skip_thresh_db must be finite"):
            model_v44.encode_song(_req_with_s1(bad_thr))

        # Alias keys ('times_ms' / 'acoustic_u') + non-contiguous arrays succeed cleanly
        alias_s1 = {
            "times_ms": good_s1["times_ms_np"][::-1][::-1],
            "acoustic_u": np.asfortranarray(good_s1["acoustic_u_np"]),
            "duration_ms": good_s1["duration_ms"],
            "rms_10hz_db": good_s1["rms_10hz_db"][::-1][::-1],
            "active_skip_thresh_db": good_s1["active_skip_thresh_db"],
        }
        ctx = model_v44.encode_song(_req_with_s1(alias_s1))
        assert ctx.times_ms_np.flags.c_contiguous and ctx.rms_10hz_db.flags.c_contiguous


# ---------------------------------------------------------------------------
# 5. Parallel GRPO Rollout Scoring + Fused Multi-Group GPU PPO Equivalence
# ---------------------------------------------------------------------------


class TestParallelGrpoAndFusedPPO:
    def _build_song_inputs(
        self, mcfg: V4ModelConfig, duration_sec: float, bpm: float, seed: int
    ) -> dict[str, Any]:
        wav5 = _synth_5ch_audio(duration_sec=duration_sec, bpm=bpm, seed=seed)
        grid = BeatGrid((RedLine(time_ms=40.0, bpm=bpm, meter=4),))
        coch = extract_cochlear_events(wav5, mcfg.to_frontend_config(), max_workers=1)
        struct_12 = evaluate_structure_at_events(None, coch.times_ms, beat_grid=grid)
        ac_441 = np.concatenate([coch.acoustic_u, struct_12], axis=1)
        spec = extract_shared_100hz_features(wav5[0], sample_rate=SR)
        sal = compute_audio_salience(None, sample_rate=SR, spectral=spec)
        sal = attach_stem_envelopes_to_salience(sal, wav5[1], wav5[2], sample_rate=SR)
        d3 = compute_drums_3band_100hz(wav5[1], sample_rate=SR, n_frames=int(sal.times_ms.size))
        sal = attach_drums_3band_to_salience(sal, drums_3band_100hz=d3)
        ssm = compute_audio_ssm_v44(
            wav5[0], grid, sample_rate=SR, spectral=spec, structure=None, drums_waveform=wav5[1]
        )
        return {
            "times_ms_np": coch.times_ms,
            "acoustic_u_np": ac_441,
            "duration_ms": float(coch.duration_ms),
            "beat_grid": grid,
            "salience": sal,
            "audio_ssm": ssm,
            "drums_3band_100hz": d3,
        }

    def test_parallel_grpo_scoring_bit_exact_and_fused_mb16_matches_mb4(self) -> None:
        torch.manual_seed(20441)
        mcfg = _make_small_v44_config("D1")
        policy = LiquidManiaV4Net(mcfg).eval()
        critic = CraftCriticV4(
            in_channels=37,
            global_align_dim=37,
            num_style_tokens=NUM_STYLE_TOKENS_V43,
            style_vocab_version="v4.4",
        ).eval()
        cal = CalibrationConfig(
            calibration_split="train",
            active_hole_p99_beats=12.0,
            boundary_uncovered_p99_beats=16.0,
            mechanical_loop_p99_bars=4,
            dan_median_sunny_sr={"alpha": 7.0},
            layer_a_quantiles={},
            train_ref_lag_ms=0.0,
            reward_version="v4.4",
        )
        engine = GrpoRewardEngine(critic, cal)

        song_a = self._build_song_inputs(mcfg, duration_sec=2.6, bpm=150.0, seed=31)
        song_b = self._build_song_inputs(mcfg, duration_sec=3.4, bpm=175.0, seed=32)

        # 1) Parallel (diag_workers=4) vs Serial (diag_workers=1) collect_song_grpo_group -> BIT-EXACT!
        grp_serial = collect_song_grpo_group(
            policy=policy,
            engine=engine,
            **song_a,
            diff_token="sunny:7.00",
            dan_tier=None,
            target_sunny_sr=7.0,
            rc_ln_mode="pure_rice",
            style_major="stream",
            style_subtype="rolls",
            group_size=4,
            temperature=0.85,
            max_steps=30,
            seed=777,
            target_zero_lag_ms=0.0,
            use_cuda_graphs=False,
            reward_profile="v4.4",
            diag_workers=1,
        )
        grp_parallel = collect_song_grpo_group(
            policy=policy,
            engine=engine,
            **song_a,
            diff_token="sunny:7.00",
            dan_tier=None,
            target_sunny_sr=7.0,
            rc_ln_mode="pure_rice",
            style_major="stream",
            style_subtype="rolls",
            group_size=4,
            temperature=0.85,
            max_steps=30,
            seed=777,
            target_zero_lag_ms=0.0,
            use_cuda_graphs=False,
            reward_profile="v4.4",
            diag_workers=4,
        )
        assert np.array_equal(grp_serial["valid_adv"], grp_parallel["valid_adv"])
        for o_s, o_p in zip(grp_serial["outputs"], grp_parallel["outputs"]):
            assert o_s.r_env == o_p.r_env
            assert o_s.r_craft == o_p.r_craft
            assert o_s.r_diff == o_p.r_diff
            assert o_s.r_style == o_p.r_style
            assert o_s.diagnostics.sunny_sr == o_p.diagnostics.sunny_sr
            assert o_s.diagnostics.subbeat_accent_fidelity == o_p.diagnostics.subbeat_accent_fidelity
            assert o_s.diagnostics.beat_gated_motif_consistency == o_p.diagnostics.beat_gated_motif_consistency

        # 2) Fused multi-group PPO (mb=16) vs per-group PPO (mb=4) across heterogeneous-length songs -> identical grads!
        grp_b = collect_song_grpo_group(
            policy=policy,
            engine=engine,
            **song_b,
            diff_token="sunny:8.00",
            dan_tier=None,
            target_sunny_sr=8.0,
            rc_ln_mode="pure_rice",
            style_major="jacks",
            style_subtype="chordjacks",
            group_size=4,
            temperature=0.85,
            max_steps=35,
            seed=888,
            target_zero_lag_ms=0.0,
            use_cuda_graphs=False,
            reward_profile="v4.4",
            diag_workers=4,
        )

        # Clone two identical policies & reference decoders to compare gradients & updated weights
        pol_mb4 = copy.deepcopy(policy)
        pol_mb16 = copy.deepcopy(policy)
        ref_dec = copy.deepcopy(policy.decoder).eval()
        for p in ref_dec.parameters():
            p.requires_grad_(False)
        freeze_non_grpo_parameters(pol_mb4)
        freeze_non_grpo_parameters(pol_mb16)

        # Run 1 PPO epoch with optimizer=None to compare exact raw accumulated gradients!
        m4 = apply_grpo_ppo_updates(
            policy=pol_mb4,
            ref_decoder=ref_dec,
            song_groups=[grp_parallel, grp_b],
            optimizer=None,
            ppo_epochs=1,
            temperature=0.85,
            clip_eps=0.2,
            beta_kl=0.06,
            micro_batch_rollouts=4,
        )
        m16 = apply_grpo_ppo_updates(
            policy=pol_mb16,
            ref_decoder=ref_dec,
            song_groups=[grp_parallel, grp_b],
            optimizer=None,
            ppo_epochs=1,
            temperature=0.85,
            clip_eps=0.2,
            beta_kl=0.06,
            micro_batch_rollouts=16,
        )
        for mk in ("loss_total", "policy_loss", "mean_kl", "clip_frac"):
            assert m16[mk] == pytest.approx(m4[mk], abs=1e-5), f"PPO metric {mk} mismatch: {m16[mk]} vs {m4[mk]}"

        max_grad_diff = 0.0
        for (name, p4), (_, p16) in zip(pol_mb4.named_parameters(), pol_mb16.named_parameters()):
            if p4.grad is None and p16.grad is None:
                continue
            assert p4.grad is not None and p16.grad is not None, f"Grad presence mismatch on {name}"
            diff = float((p4.grad - p16.grad).abs().max().item())
            max_grad_diff = max(max_grad_diff, diff)
            assert diff < 1e-5, f"PPO grad drift on {name}: max_abs_diff={diff}"

        # Also verify multi-epoch optimizer update matches cleanly!
        pol_mb4.zero_grad(set_to_none=True)
        pol_mb16.zero_grad(set_to_none=True)
        opt4 = make_grpo_optimizer(pol_mb4, lr=1e-4)
        opt16 = make_grpo_optimizer(pol_mb16, lr=1e-4)
        apply_grpo_ppo_updates(
            policy=pol_mb4,
            ref_decoder=ref_dec,
            song_groups=[grp_parallel, grp_b],
            optimizer=opt4,
            ppo_epochs=2,
            temperature=0.85,
            clip_eps=0.2,
            beta_kl=0.06,
            micro_batch_rollouts=4,
        )
        apply_grpo_ppo_updates(
            policy=pol_mb16,
            ref_decoder=ref_dec,
            song_groups=[grp_parallel, grp_b],
            optimizer=opt16,
            ppo_epochs=2,
            temperature=0.85,
            clip_eps=0.2,
            beta_kl=0.06,
            micro_batch_rollouts=16,
        )
        for (name, p4), (_, p16) in zip(pol_mb4.named_parameters(), pol_mb16.named_parameters()):
            w_diff = float((p4 - p16).abs().max().item())
            assert w_diff < 1e-5, f"Updated weight drift on {name}: {w_diff}"

    @pytest.mark.parametrize("device_str", ["cpu", "cuda"])
    def test_fused_grpo_nan_group_isolation_no_slicebackward_poison(self, device_str: str) -> None:
        if device_str == "cuda" and not torch.cuda.is_available():
            pytest.skip("CUDA unavailable")
        device = torch.device(device_str)
        torch.manual_seed(20442)
        mcfg = _make_small_v44_config("D1")
        policy = LiquidManiaV4Net(mcfg).to(device).eval()
        critic = CraftCriticV4(
            in_channels=37,
            global_align_dim=37,
            num_style_tokens=NUM_STYLE_TOKENS_V43,
            style_vocab_version="v4.4",
        ).to(device).eval()
        cal = CalibrationConfig(
            calibration_split="train",
            active_hole_p99_beats=12.0,
            boundary_uncovered_p99_beats=16.0,
            mechanical_loop_p99_bars=4,
            dan_median_sunny_sr={"alpha": 7.0},
            layer_a_quantiles={},
            train_ref_lag_ms=0.0,
            reward_version="v4.4",
        )
        engine = GrpoRewardEngine(critic, cal)

        song_a = self._build_song_inputs(mcfg, duration_sec=2.4, bpm=150.0, seed=41)
        song_b = self._build_song_inputs(mcfg, duration_sec=2.8, bpm=170.0, seed=42)

        grp_good = collect_song_grpo_group(
            policy=policy,
            engine=engine,
            **song_a,
            diff_token="sunny:7.00",
            dan_tier=None,
            target_sunny_sr=7.0,
            rc_ln_mode="pure_rice",
            style_major="stream",
            style_subtype="rolls",
            group_size=4,
            temperature=0.85,
            max_steps=25,
            seed=901,
            target_zero_lag_ms=0.0,
            use_cuda_graphs=False,
            reward_profile="v4.4",
        )
        grp_bad = collect_song_grpo_group(
            policy=policy,
            engine=engine,
            **song_b,
            diff_token="sunny:8.00",
            dan_tier=None,
            target_sunny_sr=8.0,
            rc_ln_mode="pure_rice",
            style_major="jacks",
            style_subtype="chordjacks",
            group_size=4,
            temperature=0.85,
            max_steps=25,
            seed=902,
            target_zero_lag_ms=0.0,
            use_cuda_graphs=False,
            reward_profile="v4.4",
        )
        # Inject NaN into grp_bad's enc_out to trigger the exact SliceBackward 0.0 * NaN poison path!
        bad_enc = grp_bad["enc_out"].clone()
        bad_enc[:, 0, 0] = float("nan")
        grp_bad = dict(grp_bad)
        grp_bad["enc_out"] = bad_enc

        pol_mb4 = copy.deepcopy(policy)
        pol_mb16 = copy.deepcopy(policy)
        ref_dec = copy.deepcopy(policy.decoder).eval()
        for p in ref_dec.parameters():
            p.requires_grad_(False)
        freeze_non_grpo_parameters(pol_mb4)
        freeze_non_grpo_parameters(pol_mb16)

        m4 = apply_grpo_ppo_updates(
            policy=pol_mb4,
            ref_decoder=ref_dec,
            song_groups=[grp_good, grp_bad],
            optimizer=None,
            ppo_epochs=1,
            temperature=0.85,
            clip_eps=0.2,
            beta_kl=0.06,
            micro_batch_rollouts=4,
        )
        m16 = apply_grpo_ppo_updates(
            policy=pol_mb16,
            ref_decoder=ref_dec,
            song_groups=[grp_good, grp_bad],
            optimizer=None,
            ppo_epochs=1,
            temperature=0.85,
            clip_eps=0.2,
            beta_kl=0.06,
            micro_batch_rollouts=16,
        )
        for mk in ("loss_total", "policy_loss", "mean_kl", "clip_frac"):
            assert math.isfinite(m16[mk])
            assert m16[mk] == pytest.approx(m4[mk], abs=1e-5)

        n_checked = 0
        for (name, p4), (_, p16) in zip(pol_mb4.named_parameters(), pol_mb16.named_parameters()):
            if p4.grad is None and p16.grad is None:
                continue
            assert p4.grad is not None and p16.grad is not None, f"Grad presence mismatch on {name}"
            assert torch.isfinite(p16.grad).all(), f"NaN/Inf grad poisoned {name} under mb=16!"
            assert float((p4.grad - p16.grad).abs().max().item()) < 1e-5, f"Grad mismatch on {name}"
            n_checked += 1
        assert n_checked > 0

        # Also verify optimizer.step() stays strictly finite & matches mb=4
        pol_mb4.zero_grad(set_to_none=True)
        pol_mb16.zero_grad(set_to_none=True)
        opt4 = make_grpo_optimizer(pol_mb4, lr=1e-4)
        opt16 = make_grpo_optimizer(pol_mb16, lr=1e-4)
        apply_grpo_ppo_updates(
            policy=pol_mb4,
            ref_decoder=ref_dec,
            song_groups=[grp_good, grp_bad],
            optimizer=opt4,
            ppo_epochs=1,
            temperature=0.85,
            clip_eps=0.2,
            beta_kl=0.06,
            micro_batch_rollouts=4,
        )
        apply_grpo_ppo_updates(
            policy=pol_mb16,
            ref_decoder=ref_dec,
            song_groups=[grp_good, grp_bad],
            optimizer=opt16,
            ppo_epochs=1,
            temperature=0.85,
            clip_eps=0.2,
            beta_kl=0.06,
            micro_batch_rollouts=16,
        )
        for (name, p4), (_, p16) in zip(pol_mb4.named_parameters(), pol_mb16.named_parameters()):
            assert torch.isfinite(p16).all(), f"Non-finite parameter {name} after step!"
            assert float((p4 - p16).abs().max().item()) < 1e-5

    def test_heterogeneous_grpo_merge_prefix_meter_mode_cross_chunk_and_mixed_beat_sim(self) -> None:
        torch.manual_seed(20443)
        mcfg = replace(_make_small_v44_config("D1"), q_chunk_size=6)
        assert mcfg.q_chunk_size == 6
        policy = LiquidManiaV4Net(mcfg).eval()
        critic = CraftCriticV4(
            in_channels=37,
            global_align_dim=37,
            num_style_tokens=NUM_STYLE_TOKENS_V43,
            style_vocab_version="v4.4",
        ).eval()
        cal = CalibrationConfig(
            calibration_split="train",
            active_hole_p99_beats=12.0,
            boundary_uncovered_p99_beats=16.0,
            mechanical_loop_p99_bars=4,
            dan_median_sunny_sr={"alpha": 7.0},
            layer_a_quantiles={},
            train_ref_lag_ms=0.0,
            reward_version="v4.4",
        )
        engine = GrpoRewardEngine(critic, cal)

        # Group A: meter=4, pure_rice, short prefix, N_1 < q_chunk_size=16, WITH beat_sim (M=4)
        song_a = self._build_song_inputs(mcfg, duration_sec=2.4, bpm=150.0, seed=51)
        grp_a = collect_song_grpo_group(
            policy=policy,
            engine=engine,
            **song_a,
            diff_token="sunny:6.50",
            dan_tier=None,
            target_sunny_sr=6.5,
            rc_ln_mode="pure_rice",
            style_major=None,
            style_subtype=None,
            style_tech=False,
            group_size=2,
            temperature=0.85,
            max_steps=4,
            seed=1001,
            target_zero_lag_ms=0.0,
            use_cuda_graphs=False,
            reward_profile="v4.4",
        )

        # Group B: meter=6, deco_ln_only, long prefix (major+subtype+tech), N_2 > q_chunk_size=6, WITH beat_sim (M=6)
        wav_b = _synth_5ch_audio(duration_sec=5.0, bpm=165.0, seed=52)
        grid_b = BeatGrid((RedLine(time_ms=40.0, bpm=165.0, meter=6),))
        coch_b = extract_cochlear_events(wav_b, mcfg.to_frontend_config(), max_workers=1)
        struct_b = evaluate_structure_at_events(None, coch_b.times_ms, beat_grid=grid_b)
        ac_b = np.concatenate([coch_b.acoustic_u, struct_b], axis=1)
        spec_b = extract_shared_100hz_features(wav_b[0], sample_rate=SR)
        sal_b = attach_stem_envelopes_to_salience(
            compute_audio_salience(None, sample_rate=SR, spectral=spec_b), wav_b[1], wav_b[2], sample_rate=SR
        )
        d3_b = compute_drums_3band_100hz(wav_b[1], sample_rate=SR, n_frames=int(sal_b.times_ms.size))
        sal_b = attach_drums_3band_to_salience(sal_b, drums_3band_100hz=d3_b)
        ssm_b = compute_audio_ssm_v44(
            wav_b[0], grid_b, sample_rate=SR, spectral=spec_b, structure=None, drums_waveform=wav_b[1]
        )
        assert ssm_b.matched_prior_beat_sim is not None and ssm_b.matched_prior_beat_sim.shape[1] == 6
        grp_b = collect_song_grpo_group(
            policy=policy,
            engine=engine,
            times_ms_np=coch_b.times_ms,
            acoustic_u_np=ac_b,
            duration_ms=float(coch_b.duration_ms),
            beat_grid=grid_b,
            salience=sal_b,
            audio_ssm=ssm_b,
            drums_3band_100hz=d3_b,
            diff_token="sunny:8.50",
            dan_tier=None,
            target_sunny_sr=8.5,
            rc_ln_mode="deco_ln_only",
            style_major="jacks",
            style_subtype="chordjacks",
            style_tech=True,
            group_size=2,
            temperature=0.85,
            max_steps=40,
            seed=1002,
            target_zero_lag_ms=0.0,
            use_cuda_graphs=False,
            reward_profile="v4.4",
        )

        # Group C: WITHOUT matched_prior_beat_sim (legacy/v4.3 AudioSSMResult where matched_prior_beat_sim=None)
        song_c = self._build_song_inputs(mcfg, duration_sec=2.6, bpm=160.0, seed=53)
        ssm_c_no_bsim = AudioSSMResult(
            matched_prior_bar=song_c["audio_ssm"].matched_prior_bar,
            matched_prior_sim=song_c["audio_ssm"].matched_prior_sim,
            adjacent_bar_sim=song_c["audio_ssm"].adjacent_bar_sim,
            novelty=song_c["audio_ssm"].novelty,
            matched_prior_beat_sim=None,
        )
        song_c["audio_ssm"] = ssm_c_no_bsim
        grp_c = collect_song_grpo_group(
            policy=policy,
            engine=engine,
            **song_c,
            diff_token="sunny:7.50",
            dan_tier=None,
            target_sunny_sr=7.5,
            rc_ln_mode="pure_rice",
            style_major="chordstream",
            style_subtype="jumpstream",
            group_size=2,
            temperature=0.85,
            max_steps=20,
            seed=1003,
            target_zero_lag_ms=0.0,
            use_cuda_graphs=False,
            reward_profile="v4.4",
            matched_prior_beat_sim=None,
        )

        # Verify heterogeneous preconditions actually hold!
        assert grp_a["full_batch"]["prefix_ids"].shape[1] != grp_b["full_batch"]["prefix_ids"].shape[1]
        assert grp_a["full_batch"]["step_type"].shape[1] < mcfg.q_chunk_size < grp_b["full_batch"]["step_type"].shape[1]
        assert grp_a["full_batch"]["ssm_matched_prior_beat_sim"].shape[2] == 4
        assert grp_b["full_batch"]["ssm_matched_prior_beat_sim"].shape[2] == 6
        assert "ssm_matched_prior_beat_sim" in grp_a["full_batch"]
        assert "ssm_matched_prior_beat_sim" not in grp_c["full_batch"]

        # Direct merge of mixed beat_sim presence MUST raise ValueError
        with pytest.raises(ValueError, match="mixed ssm_matched_prior_beat_sim"):
            _merge_grpo_group_batches(
                [grp_a, grp_c],
                q_chunk_size=mcfg.q_chunk_size,
                w_look_ms=mcfg.w_look_sec * 1000.0,
            )

        # apply_grpo_ppo_updates with mb=16 fuses [grp_a, grp_b] (mixed meter 4 vs 6, prefix lens,
        # pure_rice vs deco_ln_only, cross-chunk N_1 < 16 < N_2) and automatically flushes before grp_c!
        pol_mb2 = copy.deepcopy(policy)
        pol_mb16 = copy.deepcopy(policy)
        ref_dec = copy.deepcopy(policy.decoder).eval()
        for p in ref_dec.parameters():
            p.requires_grad_(False)
        freeze_non_grpo_parameters(pol_mb2)
        freeze_non_grpo_parameters(pol_mb16)

        m2 = apply_grpo_ppo_updates(
            policy=pol_mb2,
            ref_decoder=ref_dec,
            song_groups=[grp_a, grp_b, grp_c],
            optimizer=None,
            ppo_epochs=1,
            temperature=0.85,
            clip_eps=0.2,
            beta_kl=0.06,
            micro_batch_rollouts=2,
        )
        m16 = apply_grpo_ppo_updates(
            policy=pol_mb16,
            ref_decoder=ref_dec,
            song_groups=[grp_a, grp_b, grp_c],
            optimizer=None,
            ppo_epochs=1,
            temperature=0.85,
            clip_eps=0.2,
            beta_kl=0.06,
            micro_batch_rollouts=16,
        )
        for mk in ("loss_total", "policy_loss", "mean_kl", "clip_frac"):
            assert m16[mk] == pytest.approx(m2[mk], abs=1e-5), f"Heterogeneous PPO {mk}: {m16[mk]} vs {m2[mk]}"
        for (name, p2), (_, p16) in zip(pol_mb2.named_parameters(), pol_mb16.named_parameters()):
            if p2.grad is None and p16.grad is None:
                continue
            assert p2.grad is not None and p16.grad is not None
            assert float((p2.grad - p16.grad).abs().max().item()) < 1e-5, f"Heterogeneous grad drift on {name}"


# ---------------------------------------------------------------------------
# 6. YAML Configs & Strict AST Isolation (All 25 Restricted Files)
# ---------------------------------------------------------------------------


class TestConfigsAndASTIsolation:
    def test_v44_yaml_configs_blackwell_throughput_settings_and_locked_hash(self) -> None:
        sft_txt = (REPO_ROOT / "configs" / "v4" / "train_v4_4_sft.yaml").read_text(encoding="utf-8")
        grpo_txt = (REPO_ROOT / "configs" / "v4" / "train_v4_4_grpo.yaml").read_text(encoding="utf-8")
        assert "C:\\" not in sft_txt and "C:/" not in sft_txt
        assert "C:\\" not in grpo_txt and "C:/" not in grpo_txt

        sft = yaml.safe_load(sft_txt)
        grpo = yaml.safe_load(grpo_txt)

        mcfg = V4ModelConfig(**sft["model"])
        assert frontend_cfg_hash(mcfg.to_frontend_config()) == LOCKED_V44_CFG_HASH

        t = sft["training"]
        assert t["eff_batch_size"] == 32
        assert t["bucket_batch_size"] == 16
        assert t["bucket_window_size"] == 256
        assert t["max_n_budget"] == 72000
        assert t["max_l_budget"] == 384000
        assert t["num_workers"] == 20
        assert t["prefetch_factor"] == 4

        g = grpo["grpo"]
        assert g["prompts_per_step"] == 4
        assert g["group_size"] == 4
        assert g["micro_batch_rollouts"] == 16

    def test_strict_ast_isolation_all_25_restricted_files_and_training_modules(self) -> None:
        v4_root = REPO_ROOT / "src" / "liquid_mania" / "v4"
        model_files = sorted((v4_root / "model").glob("*.py"))
        eval_files = sorted((v4_root / "eval").glob("*.py"))
        timing_files = sorted((v4_root / "timing").glob("*.py"))
        ssm_file = v4_root / "audio_ssm.py"

        restricted = [*model_files, *eval_files, *timing_files, ssm_file]
        assert len(restricted) == 25, f"Expected 25 restricted files, got {len(restricted)}"

        forbidden_roots = {
            "demucs",
            "transformers",
            "songformer",
            "audio_separator",
            "torchaudio",
            "ncps",
            "beat_this",
        }
        forbidden_prefixes = ("liquid_mania.inference", "liquid_mania.v4.inference")

        violations: list[str] = []
        for fpath in restricted:
            is_model = fpath.parent.name == "model"
            is_eval = fpath.parent.name == "eval"
            tree = ast.parse(fpath.read_text(encoding="utf-8"), filename=str(fpath))
            for node in ast.walk(tree):
                mods: list[str] = []
                if isinstance(node, ast.Import):
                    mods = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    mods = [node.module]
                for mod in mods:
                    root = mod.split(".")[0]
                    if root in forbidden_roots or mod.startswith(forbidden_prefixes):
                        violations.append(f"{fpath.relative_to(v4_root)}:{node.lineno} imports {mod}")
                    if is_model and mod.startswith("liquid_mania.v4.eval"):
                        violations.append(f"{fpath.relative_to(v4_root)}:{node.lineno} model imports eval ({mod})")
                    if is_eval and mod.startswith("liquid_mania.v4.model"):
                        violations.append(f"{fpath.relative_to(v4_root)}:{node.lineno} eval imports model ({mod})")

        assert not violations, f"Strict AST isolation violations: {violations}"

        # Also check modified/new training modules have zero forbidden root imports
        train_files = [
            v4_root / "training" / "trainer_sft.py",
            v4_root / "training" / "trainer_grpo.py",
            v4_root / "training" / "dataset.py",
            v4_root / "training" / "prewarm_v44_cache.py",
        ]
        train_violations: list[str] = []
        for fpath in train_files:
            tree = ast.parse(fpath.read_text(encoding="utf-8"), filename=str(fpath))
            for node in ast.walk(tree):
                mods = []
                if isinstance(node, ast.Import):
                    mods = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    mods = [node.module]
                for mod in mods:
                    root = mod.split(".")[0]
                    if root in forbidden_roots or mod.startswith(forbidden_prefixes):
                        train_violations.append(f"{fpath.name}:{node.lineno} imports {mod}")
        assert not train_violations, f"Training AST violations: {train_violations}"
