"""Mathematical parity, GPU resampling, OOM fallback, and CLI wiring tests for batched Demucs."""

from __future__ import annotations

import ast
import builtins
import os
from pathlib import Path
import random
import types
from typing import Any
import weakref

import numpy as np
import pytest
import torch
from torch import nn
from scipy.signal import resample_poly

from liquid_mania.v4.dataset import audio_loader as al
from liquid_mania.v4.dataset import build_demucs_ft_shards as bdfs


# ---------------------------------------------------------------------------
# Deterministic Real nn.Module Test Models (Zero BatchNorm, Batch-Independent)
# ---------------------------------------------------------------------------


class _MiniSeparatorNet(nn.Module):
    """Lightweight deterministic 4-stem Conv1d + GroupNorm separator with Demucs contract."""

    def __init__(
        self,
        *,
        samplerate: int = 8000,
        segment: float = 1.0,
        sources: list[str] | None = None,
        use_fixed_valid_length: bool = True,
        fail_batch_gt: int | None = None,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.sources = list(sources or ["drums", "bass", "other", "vocals"])
        self.samplerate = int(samplerate)
        self.segment = segment
        self.audio_channels = 2
        self.use_fixed_valid_length = bool(use_fixed_valid_length)
        self.fail_batch_gt = fail_batch_gt
        self.seen_batch_sizes: list[int] = []

        gen = torch.Generator().manual_seed(seed)
        self.conv1 = nn.Conv1d(2, 16, kernel_size=7, padding=3)
        self.norm1 = nn.GroupNorm(4, 16)
        self.conv2 = nn.Conv1d(16, 2 * len(self.sources), kernel_size=5, padding=2)
        with torch.no_grad():
            for p in self.parameters():
                p.copy_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * 0.15)

    def valid_length(self, length: int) -> int:
        if self.use_fixed_valid_length:
            return int(self.segment * self.samplerate)
        # Round up to multiple of 16 to mimic non-HTDemucs dynamic valid_length models
        return ((int(length) + 15) // 16) * 16

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.seen_batch_sizes.append(int(x.shape[0]))
        if self.fail_batch_gt is not None and int(x.shape[0]) > self.fail_batch_gt:
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        # Per-sample normalization just like HTDemucs
        mean = x.mean(dim=(1, 2), keepdim=True)
        std = x.std(dim=(1, 2), keepdim=True)
        h = (x - mean) / (1e-5 + std)
        h = torch.nn.functional.gelu(self.norm1(self.conv1(h)))
        y = self.conv2(h)
        y = y.view(x.shape[0], len(self.sources), x.shape[1], x.shape[2])
        return y * std[:, None] + mean[:, None]


def _make_rich_stereo_signal(n_samples: int, sr: int = 8000, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples, dtype=np.float64) / float(sr)
    left = (
        0.35 * np.sin(2.0 * np.pi * 110.0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 440.0 * t + 0.3)
        + 0.15 * rng.standard_normal(n_samples)
    )
    right = (
        0.30 * np.cos(2.0 * np.pi * 165.0 * t)
        + 0.20 * np.sin(2.0 * np.pi * 880.0 * t + 0.9)
        + 0.15 * rng.standard_normal(n_samples)
    )
    return np.stack([left, right], axis=0).astype(np.float32)


def _min_stem_corr(a: np.ndarray, b: np.ndarray) -> float:
    assert a.shape == b.shape
    corrs = []
    for k in range(a.shape[0]):
        x = a[k].reshape(-1).astype(np.float64)
        y = b[k].reshape(-1).astype(np.float64)
        corrs.append(float(np.corrcoef(x, y)[0, 1]))
    return min(corrs)


def _picklable_thread_probe_separator(
    stereo_44k1: np.ndarray,
    *,
    target_len_48k: int | None = None,
    device: str = "cpu",
    torch_home: Path | None = None,
    offload_to_cpu: bool = True,
    model_name: str = "htdemucs_ft",
    shifts: int | None = None,
    overlap: float = 0.25,
    chunk_batch_size: int | None = None,
) -> np.ndarray:
    """Picklable separator that asserts BLAS thread caps and records chunk_batch_size via env/file."""
    assert chunk_batch_size == 16, f"Expected chunk_batch_size=16, got {chunk_batch_size!r}"
    assert os.environ.get("OMP_NUM_THREADS") == "1", f"OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')!r}"
    assert os.environ.get("MKL_NUM_THREADS") == "1", f"MKL_NUM_THREADS={os.environ.get('MKL_NUM_THREADS')!r}"
    assert os.environ.get("OPENBLAS_NUM_THREADS") == "1", f"OPENBLAS_NUM_THREADS={os.environ.get('OPENBLAS_NUM_THREADS')!r}"
    n = int(target_len_48k) if target_len_48k is not None else int(round(stereo_44k1.shape[1] * 48000.0 / 44100.0))
    t = np.arange(n, dtype=np.float32) / 48000.0
    return np.stack([0.25 * (i + 1) * np.sin(2.0 * np.pi * (220.0 + 110.0 * i) * t) for i in range(4)], axis=0).astype(
        np.float32
    )


def _picklable_noop_offload(torch_home: Path | None = None, *, model_name: str | None = None) -> None:
    return None


# ---------------------------------------------------------------------------
# 1. Exact Mathematical Parity vs Stock demucs.apply.apply_model (FP32)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shifts", [0, 1, 2])
@pytest.mark.parametrize("use_fixed_valid_length", [True, False])
@pytest.mark.parametrize("n_samples", [5120, 31777])  # <1 segment AND multi-chunk with uneven tail
def test_batched_single_model_fp32_exact_parity(
    shifts: int,
    use_fixed_valid_length: bool,
    n_samples: int,
) -> None:
    from demucs.apply import apply_model

    model = _MiniSeparatorNet(
        samplerate=8000,
        segment=1.0,
        use_fixed_valid_length=use_fixed_valid_length,
        seed=11,
    )
    model.eval()
    mix = torch.from_numpy(_make_rich_stereo_signal(n_samples, sr=8000, seed=19)).unsqueeze(0)

    random.seed(12345)
    with torch.inference_mode():
        ref = apply_model(model, mix, shifts=shifts, split=True, overlap=0.25, progress=False, device="cpu")

    model.seen_batch_sizes.clear()
    random.seed(12345)
    with torch.inference_mode():
        got = al._apply_model_batched(
            model,
            mix,
            shifts=shifts,
            overlap=0.25,
            transition_power=1.0,
            device="cpu",
            chunk_batch_size=4,
        )

    assert got.shape == ref.shape
    max_diff = float((got - ref).abs().max().item())
    corr = _min_stem_corr(got[0].numpy(), ref[0].numpy())
    assert max_diff < 1e-5, f"FP32 single-model drift too large: max_diff={max_diff:.3e}"
    assert corr >= 0.99999, f"FP32 single-model corr too low: {corr:.7f}"
    if n_samples > 8000:
        assert max(model.seen_batch_sizes) == 4


@pytest.mark.parametrize("shifts", [0, 1])
@pytest.mark.parametrize(
    "weights",
    [
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        [[0.75, 0.25, 1.0, 0.0], [0.25, 0.75, 0.5, 1.0]],
    ],
)
def test_batched_bag_of_models_fp32_exact_parity(shifts: int, weights: list[list[float]]) -> None:
    from demucs.apply import BagOfModels, apply_model

    sub_models = [_MiniSeparatorNet(samplerate=8000, segment=1.0, seed=100 + i) for i in range(len(weights))]
    bag = BagOfModels(sub_models, weights=weights)
    bag.eval()
    mix = torch.from_numpy(_make_rich_stereo_signal(37543, sr=8000, seed=31)).unsqueeze(0)

    random.seed(2026)
    with torch.inference_mode():
        ref = apply_model(bag, mix, shifts=shifts, split=True, overlap=0.25, progress=False, device="cpu")

    random.seed(2026)
    with torch.inference_mode():
        got = al._apply_model_batched(
            bag,
            mix,
            shifts=shifts,
            overlap=0.25,
            transition_power=1.0,
            device="cpu",
            chunk_batch_size=8,
        )

    assert got.shape == ref.shape
    max_diff = float((got - ref).abs().max().item())
    corr = _min_stem_corr(got[0].numpy(), ref[0].numpy())
    assert max_diff < 1e-5, f"FP32 BagOfModels drift: max_diff={max_diff:.3e}"
    assert corr >= 0.99999, f"FP32 BagOfModels corr: {corr:.7f}"


def test_batched_oom_halving_fallback_matches_stock_exactly() -> None:
    from demucs.apply import apply_model

    model = _MiniSeparatorNet(samplerate=8000, segment=1.0, fail_batch_gt=2, seed=77)
    model.eval()
    mix = torch.from_numpy(_make_rich_stereo_signal(42000, sr=8000, seed=77)).unsqueeze(0)

    random.seed(42)
    with torch.inference_mode():
        ref = apply_model(model, mix, shifts=1, split=True, overlap=0.25, progress=False, device="cpu")

    model.seen_batch_sizes.clear()
    random.seed(42)
    with torch.inference_mode():
        got = al._apply_model_batched(
            model,
            mix,
            shifts=1,
            overlap=0.25,
            device="cpu",
            chunk_batch_size=8,
        )

    assert 8 in model.seen_batch_sizes and 4 in model.seen_batch_sizes and 2 in model.seen_batch_sizes
    max_diff = float((got - ref).abs().max().item())
    assert max_diff < 1e-5, f"OOM-halved output drifted: max_diff={max_diff:.3e}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for bf16/HTDemucs GPU parity test")
def test_batched_real_htdemucs_cuda_fp32_and_bf16_parity() -> None:
    from demucs.apply import BagOfModels, apply_model
    from demucs.htdemucs import HTDemucs

    torch.manual_seed(0)
    # Real miniature HTDemucs (full hybrid STFT + time + CrossTransformer architecture!)
    sub0 = HTDemucs(
        sources=["drums", "bass", "other", "vocals"],
        channels=8,
        depth=4,
        t_layers=1,
        t_heads=2,
        segment=2,
        samplerate=44100,
    ).cuda().eval()
    sub1 = HTDemucs(
        sources=["drums", "bass", "other", "vocals"],
        channels=8,
        depth=4,
        t_layers=1,
        t_heads=2,
        segment=2,
        samplerate=44100,
    ).cuda().eval()
    bag = BagOfModels([sub0, sub1], weights=[[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]])

    # ~10.5 s stereo @ 44.1 kHz -> 7 overlapping 2s chunks per sub-model
    mix_cpu = torch.from_numpy(_make_rich_stereo_signal(463050, sr=44100, seed=5)).unsqueeze(0)
    mix_gpu = mix_cpu.cuda()

    # 1. FP32 exact parity on real HTDemucs BagOfModels (shifts=1)
    random.seed(7)
    with torch.inference_mode():
        ref_fp32 = apply_model(bag, mix_cpu, shifts=1, split=True, overlap=0.25, progress=False, device="cuda")
    random.seed(7)
    with torch.inference_mode():
        got_fp32 = al._apply_model_batched(bag, mix_gpu, shifts=1, overlap=0.25, device="cuda", chunk_batch_size=4)
    fp32_diff = float((got_fp32.cpu() - ref_fp32).abs().max().item())
    fp32_corr = _min_stem_corr(got_fp32[0].cpu().numpy(), ref_fp32[0].numpy())
    assert fp32_diff < 1e-4, f"Real HTDemucs CUDA FP32 max_diff={fp32_diff:.3e}"
    assert fp32_corr >= 0.99999, f"Real HTDemucs CUDA FP32 corr={fp32_corr:.7f}"

    # 2. BF16 autocast parity on real HTDemucs BagOfModels (shifts=1)
    major, _ = torch.cuda.get_device_capability("cuda")
    amp_dtype = torch.bfloat16 if major >= 8 else torch.float16
    random.seed(9)
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=amp_dtype):
        ref_amp = apply_model(bag, mix_cpu, shifts=1, split=True, overlap=0.25, progress=False, device="cuda")
    random.seed(9)
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=amp_dtype):
        got_amp = al._apply_model_batched(bag, mix_gpu, shifts=1, overlap=0.25, device="cuda", chunk_batch_size=4)
    amp_diff = float((got_amp.float().cpu() - ref_amp.float()).abs().max().item())
    amp_corr = _min_stem_corr(got_amp[0].float().cpu().numpy(), ref_amp[0].float().numpy())
    assert amp_diff < 5e-3, f"Real HTDemucs CUDA AMP max_diff={amp_diff:.3e}"
    assert amp_corr >= 0.99995, f"Real HTDemucs CUDA AMP corr={amp_corr:.7f}"

    # 3. Native FP16 HTDemucs wrapper parity vs exact FP32 stock apply_model
    bag_fp16 = al._wrap_htdemucs_native_fp16(bag, device="cuda")
    random.seed(7)
    with torch.inference_mode():
        got_fp16 = al._apply_model_batched(
            bag_fp16, mix_cpu.to("cuda", dtype=torch.float16), shifts=1, overlap=0.25, device="cuda", chunk_batch_size=4
        )
    fp16_diff = float((got_fp16.float().cpu() - ref_fp32).abs().max().item())
    fp16_corr = _min_stem_corr(got_fp16[0].float().cpu().numpy(), ref_fp32[0].numpy())
    assert fp16_diff < 5e-3, f"Native FP16 HTDemucs max_diff={fp16_diff:.3e}"
    assert fp16_corr >= 0.99995, f"Native FP16 HTDemucs corr={fp16_corr:.7f}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for FP16 impulse NaN self-healing test")
def test_native_fp16_impulse_nan_self_healing_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """If an extreme Dirac impulse overflows native FP16, separate_stereo_44k1_to_4stems_48k auto-recovers via BF16/FP32."""
    from demucs.apply import BagOfModels
    from demucs.htdemucs import HTDemucs

    al._HTDEMUCS_CACHE.clear()
    al._HTDEMUCS_FP16_CACHE.clear()
    torch.manual_seed(0)
    sub = HTDemucs(
        sources=["drums", "bass", "other", "vocals"],
        channels=8,
        depth=4,
        t_layers=1,
        t_heads=2,
        segment=2,
        samplerate=44100,
    ).eval()
    bag = BagOfModels([sub], weights=[[1.0, 1.0, 1.0, 1.0]])

    # Inject a simulated FP16 NaN in the native-FP16 wrapper to deterministically exercise the fallback path
    orig_wrap = al._wrap_htdemucs_native_fp16

    def _nan_wrap(m: Any, *, device: str) -> Any:
        w = orig_wrap(m, device=device)
        orig_fwd = w.models[0].forward
        w.models[0].forward = lambda x: orig_fwd(x) * float("nan")
        return w

    monkeypatch.setattr(al, "_wrap_htdemucs_native_fp16", _nan_wrap)
    import demucs.pretrained as dp

    monkeypatch.setattr(dp, "get_model", lambda name: bag)

    imp = np.zeros((2, 44100), dtype=np.float32)
    imp[:, 22050] = 1.0
    stems = al.separate_stereo_44k1_to_4stems_48k(
        imp,
        target_len_48k=48000,
        device="cuda",
        torch_home=tmp_path / "th",
        offload_to_cpu=True,
        model_name="htdemucs_ft",
        shifts=0,
        chunk_batch_size=4,
    )
    assert stems.shape == (4, 48000) and stems.dtype == np.float32
    assert bool(np.all(np.isfinite(stems))), "Self-healing fallback failed to recover finite stems"
    assert not al._HTDEMUCS_FP16_CACHE
    al._HTDEMUCS_CACHE.clear()


def test_oom_halving_take_lt_cur_bs_and_take_eq_1_propagates() -> None:
    from demucs.apply import apply_model

    # Case A: cur_bs=16 > total chunks (5 chunks at sr=8000, seg=1.0, stride=6000, n=28000)
    # fail_batch_gt=2 -> must drop immediately from take=5 to 5//2=2 (never retry 5!)
    model_a = _MiniSeparatorNet(samplerate=8000, segment=1.0, fail_batch_gt=2, seed=51)
    model_a.eval()
    mix_5 = torch.from_numpy(_make_rich_stereo_signal(28000, sr=8000, seed=51)).unsqueeze(0)

    with torch.inference_mode():
        ref_a = apply_model(model_a, mix_5, shifts=0, split=True, overlap=0.25, progress=False, device="cpu")
    model_a.seen_batch_sizes.clear()
    with torch.inference_mode():
        got_a = al._apply_model_batched(model_a, mix_5, shifts=0, overlap=0.25, device="cpu", chunk_batch_size=16)

    assert model_a.seen_batch_sizes.count(5) == 1, f"Retried failed take=5: {model_a.seen_batch_sizes}"
    assert model_a.seen_batch_sizes == [5, 2, 2, 1], f"Unexpected halving sequence: {model_a.seen_batch_sizes}"
    assert float((got_a - ref_a).abs().max().item()) < 1e-5

    # Case B: take == 1 OOM must propagate immediately without spinning cur_bs=16->8->4->2->1
    model_b = _MiniSeparatorNet(samplerate=8000, segment=1.0, fail_batch_gt=0, seed=52)
    model_b.eval()
    mix_1 = torch.from_numpy(_make_rich_stereo_signal(4000, sr=8000, seed=52)).unsqueeze(0)
    model_b.seen_batch_sizes.clear()
    with pytest.raises(RuntimeError, match="out of memory"):
        with torch.inference_mode():
            al._apply_model_batched(model_b, mix_1, shifts=0, overlap=0.25, device="cpu", chunk_batch_size=16)
    assert model_b.seen_batch_sizes == [1], f"Spun on take==1 OOM: {model_b.seen_batch_sizes}"


def test_single_model_bag_fast_path_and_auto_vram_chunk_batch_size(monkeypatch: pytest.MonkeyPatch) -> None:
    from demucs.apply import BagOfModels, apply_model

    # 1-model BagOfModels with unit weights (htdemucs shape) takes fast path with exact FP32 parity
    sub = _MiniSeparatorNet(samplerate=8000, segment=1.0, seed=61)
    bag1 = BagOfModels([sub], weights=[[1.0, 1.0, 1.0, 1.0]])
    bag1.eval()
    mix = torch.from_numpy(_make_rich_stereo_signal(26000, sr=8000, seed=61)).unsqueeze(0)
    random.seed(11)
    with torch.inference_mode():
        ref = apply_model(bag1, mix, shifts=1, split=True, overlap=0.25, progress=False, device="cpu")
    random.seed(11)
    with torch.inference_mode():
        got = al._apply_model_batched(bag1, mix, shifts=1, overlap=0.25, device="cpu", chunk_batch_size=4)
    assert float((got - ref).abs().max().item()) < 1e-5

    # Auto chunk_batch_size: 1 on CPU, 4 on <24 GiB GPU, 8 on >=24 GiB GPU; explicit always honored
    assert al._validate_chunk_batch_size(None, is_cuda=False) == 1
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda dev: types.SimpleNamespace(total_memory=12 * (1024**3)))
    assert al._validate_chunk_batch_size(None, is_cuda=True, device="cuda:0") == 4
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda dev: types.SimpleNamespace(total_memory=16 * (1024**3)))
    assert al._validate_chunk_batch_size(None, is_cuda=True, device="cuda:0") == 4
    assert al._validate_chunk_batch_size(16, is_cuda=True, device="cuda:0") == 16
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda dev: types.SimpleNamespace(total_memory=24 * (1024**3)))
    assert al._validate_chunk_batch_size(None, is_cuda=True, device="cuda:0") == 8
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda dev: types.SimpleNamespace(total_memory=96 * (1024**3)))
    assert al._validate_chunk_batch_size(None, is_cuda=True, device="cuda:0") == 8


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for weakref cycle & cache invalidation test")
def test_native_fp16_zero_refcycles_and_cache_clear_invalidation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wrapped FP16 HTDemucs frees immediately without gc.collect(), and _HTDEMUCS_CACHE.clear() invalidates it."""
    from demucs.apply import BagOfModels
    from demucs.htdemucs import HTDemucs
    import demucs.pretrained as dp

    al._HTDEMUCS_CACHE.clear()
    al._HTDEMUCS_FP16_CACHE.clear()

    def _make_mini_bag(seed: int) -> BagOfModels:
        torch.manual_seed(seed)
        sm = HTDemucs(
            sources=["drums", "bass", "other", "vocals"],
            channels=8,
            depth=4,
            t_layers=1,
            t_heads=2,
            segment=2,
            samplerate=44100,
        ).eval()
        return BagOfModels([sm], weights=[[1.0, 1.0, 1.0, 1.0]])

    # 1. Direct _wrap_htdemucs_native_fp16 drops with zero refcycles (NO gc.collect()!)
    bag0 = _make_mini_bag(0)
    wrapped = al._wrap_htdemucs_native_fp16(bag0, device="cuda")
    w_bag = weakref.ref(wrapped)
    w_sub = weakref.ref(wrapped.models[0])
    w_ct = weakref.ref(wrapped.models[0].crosstransformer)
    del wrapped
    assert w_bag() is None, "Wrapped BagOfModels leaked (refcycle)"
    assert w_sub() is None, "Wrapped HTDemucs sub-model leaked (closure refcycle)"
    assert w_ct() is None, "Wrapped CrossTransformerEncoder leaked (closure refcycle)"

    # 2. offload_htdemucs_cache() releases cached FP16 wrapper immediately without gc.collect()
    th_dir = tmp_path / "th_ref"
    stereo = _make_rich_stereo_signal(44100, sr=44100, seed=3)
    bag_a = _make_mini_bag(1)
    monkeypatch.setattr(dp, "get_model", lambda name: bag_a)
    _ = al.separate_stereo_44k1_to_4stems_48k(
        stereo, target_len_48k=48000, device="cuda", torch_home=th_dir, offload_to_cpu=False, shifts=0, chunk_batch_size=2
    )
    assert len(al._HTDEMUCS_FP16_CACHE) == 1
    fp16_entry = next(iter(al._HTDEMUCS_FP16_CACHE.values()))[1]
    w_cached_sub = weakref.ref(fp16_entry.models[0])
    w_cached_ct = weakref.ref(fp16_entry.models[0].crosstransformer)
    del fp16_entry
    al.offload_htdemucs_cache(th_dir)
    assert not al._HTDEMUCS_FP16_CACHE
    assert w_cached_sub() is None, "Cached FP16 sub-model still alive after offload_htdemucs_cache()"
    assert w_cached_ct() is None, "Cached FP16 CrossTransformer still alive after offload_htdemucs_cache()"

    # 3. offload_to_cpu=True releases FP16 wrapper immediately without gc.collect()
    seen_refs: list[weakref.ReferenceType[Any]] = []
    orig_wrap = al._wrap_htdemucs_native_fp16

    def _spy_wrap(m: Any, *, device: Any) -> Any:
        w = orig_wrap(m, device=device)
        seen_refs.append(weakref.ref(w.models[0]))
        seen_refs.append(weakref.ref(w.models[0].crosstransformer))
        return w

    monkeypatch.setattr(al, "_wrap_htdemucs_native_fp16", _spy_wrap)
    _ = al.separate_stereo_44k1_to_4stems_48k(
        stereo, target_len_48k=48000, device="cuda", torch_home=th_dir, offload_to_cpu=True, shifts=0, chunk_batch_size=2
    )
    assert not al._HTDEMUCS_FP16_CACHE
    assert all(r() is None for r in seen_refs), "FP16 wrapper leaked after offload_to_cpu=True without gc.collect()"

    # 4. _HTDEMUCS_CACHE.clear() invalidates _HTDEMUCS_FP16_CACHE via weakref (no ABA collision!)
    seen_refs.clear()
    _ = al.separate_stereo_44k1_to_4stems_48k(
        stereo, target_len_48k=48000, device="cuda", torch_home=th_dir, offload_to_cpu=False, shifts=0, chunk_batch_size=2
    )
    assert len(seen_refs) == 2
    old_fp16_ref = seen_refs[0]
    al._HTDEMUCS_CACHE.clear()
    del bag_a  # weakref in _HTDEMUCS_FP16_CACHE dies immediately!
    bag_b = _make_mini_bag(2)
    monkeypatch.setattr(dp, "get_model", lambda name: bag_b)
    _ = al.separate_stereo_44k1_to_4stems_48k(
        stereo, target_len_48k=48000, device="cuda", torch_home=th_dir, offload_to_cpu=False, shifts=0, chunk_batch_size=2
    )
    assert len(seen_refs) == 4, "_HTDEMUCS_FP16_CACHE failed to rebuild after _HTDEMUCS_CACHE.clear()"
    assert old_fp16_ref() is None, "Old FP16 wrapper leaked after replacement"
    al.offload_htdemucs_cache(th_dir)
    al._HTDEMUCS_CACHE.clear()


# ---------------------------------------------------------------------------
# 2. GPU Resampling Impulse Lag (+0.0000 ms) & Correlation vs Scipy
# ---------------------------------------------------------------------------


def test_torch_resample_44k1_to_48k_zero_lag_and_scipy_parity() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    # Impulse at exact t = 0.500000 s (sample 22050 @ 44.1 kHz -> sample 24000 @ 48 kHz)
    imp = np.zeros((1, 44100), dtype=np.float32)
    imp[0, 22050] = 1.0
    sp_imp = resample_poly(imp[0], 160, 147).astype(np.float32)
    ta_imp = al._resample_44k1_to_48k_torch(torch.from_numpy(imp).to(dev))[0].cpu().numpy()

    assert len(ta_imp) == len(sp_imp) == 48000
    assert int(np.argmax(sp_imp)) == 24000
    assert int(np.argmax(ta_imp)) == 24000
    cc = np.correlate(ta_imp[23980:24021], sp_imp[23980:24021], mode="full")
    lag_samples = int(np.argmax(cc)) - 40
    assert lag_samples == 0, f"Non-zero resampling impulse lag: {lag_samples} samples ({lag_samples/48.0:+.4f} ms)"

    # Broadband 4-stem waveform parity against scipy.signal.resample_poly
    n_44k = 44100 * 3 + 137  # uneven length
    rng = np.random.default_rng(123)
    t = np.arange(n_44k, dtype=np.float64) / 44100.0
    stems_44k = np.stack(
        [
            0.4 * np.sin(2.0 * np.pi * 65.0 * t) + 0.1 * rng.standard_normal(n_44k),
            0.4 * np.sin(2.0 * np.pi * 220.0 * t) + 0.1 * rng.standard_normal(n_44k),
            0.3 * np.sin(2.0 * np.pi * 1200.0 * t) + 0.1 * rng.standard_normal(n_44k),
            0.2 * np.sin(2.0 * np.pi * 7500.0 * t) + 0.1 * rng.standard_normal(n_44k),
        ],
        axis=0,
    ).astype(np.float32)

    sp_48k = np.stack([resample_poly(stems_44k[i], 160, 147).astype(np.float32) for i in range(4)], axis=0)
    ta_48k = al._resample_44k1_to_48k_torch(torch.from_numpy(stems_44k).to(dev)).cpu().numpy()

    assert ta_48k.shape == sp_48k.shape
    assert np.all(np.isfinite(ta_48k))
    corr = _min_stem_corr(ta_48k, sp_48k)
    assert corr >= 0.9999, f"Resampling corr vs scipy too low: {corr:.7f}"


def test_resample_falls_back_to_scipy_when_torchaudio_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__
    blocked_calls = {"n": 0}

    def _block_torchaudio(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "torchaudio" or name.startswith("torchaudio."):
            blocked_calls["n"] += 1
            raise ImportError("Simulated missing torchaudio")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_torchaudio)
    x = np.sin(2.0 * np.pi * 440.0 * np.arange(4410, dtype=np.float32) / 44100.0)[None, :].repeat(4, axis=0)
    out = al._resample_44k1_to_48k_fallback_safe(torch.from_numpy(x), target_len_48k=4800, prefer_torch=True)
    assert blocked_calls["n"] >= 1
    assert out.shape == (4, 4800) and out.dtype == np.float32 and np.all(np.isfinite(out))
    ref = resample_poly(x[0], 160, 147).astype(np.float32)[:4800]
    np.testing.assert_allclose(out[0], ref, atol=1e-6)

    # Also verify OSError and CUDA OOM inside _resample_44k1_to_48k_torch fall back cleanly to scipy
    monkeypatch.setattr(builtins, "__import__", real_import)
    for err in (OSError("Broken torchaudio DLL"), RuntimeError("CUDA out of memory")):
        monkeypatch.setattr(al, "_resample_44k1_to_48k_torch", lambda _t, e=err: (_ for _ in ()).throw(e))
        out_fb = al._resample_44k1_to_48k_fallback_safe(torch.from_numpy(x), target_len_48k=4800, prefer_torch=True)
        np.testing.assert_allclose(out_fb[0], ref, atol=1e-6)


# ---------------------------------------------------------------------------
# 3. Validation, AST Isolation & build_demucs_ft_shards CLI Wiring
# ---------------------------------------------------------------------------


def test_chunk_batch_size_validation_and_v4_model_ast_isolation(tmp_path: Path) -> None:
    stereo = np.zeros((2, 4410), dtype=np.float32)
    with pytest.raises(ValueError, match="chunk_batch_size"):
        al.separate_stereo_44k1_to_4stems_48k(stereo, device="cpu", torch_home=tmp_path, chunk_batch_size=0)
    with pytest.raises(ValueError, match="chunk_batch_size"):
        al.separate_stereo_44k1_to_4stems_48k(stereo, device="cpu", torch_home=tmp_path, chunk_batch_size=True)

    repo_root = Path(__file__).resolve().parents[2]

    # 1. audio_loader.py must keep torchaudio/torch/demucs strictly lazy (zero top-level imports)
    al_path = repo_root / "src/liquid_mania/v4/dataset/audio_loader.py"
    al_tree = ast.parse(al_path.read_text(encoding="utf-8"))
    for node in al_tree.body:
        mods = (
            [a.name for a in node.names]
            if isinstance(node, ast.Import)
            else ([node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
        )
        for mod in mods:
            assert mod.split(".")[0] not in {"torch", "torchaudio", "demucs", "huggingface_hub"}

    # 2. True AST isolation scan across ALL src/liquid_mania/v4/model/*.py modules
    model_dir = repo_root / "src/liquid_mania/v4/model"
    model_files = sorted(model_dir.rglob("*.py"))
    assert model_files, f"No model files found in {model_dir}"
    banned_in_model = {"torchaudio", "demucs", "audio_separator", "huggingface_hub", "ncps", "beat_this"}
    for mpath in model_files:
        mtree = ast.parse(mpath.read_text(encoding="utf-8"), filename=str(mpath))
        for node in ast.walk(mtree):
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods = [node.module]
            for mod in mods:
                assert mod.split(".")[0].lower() not in banned_in_model, (
                    f"Forbidden import {mod!r} inside v4/model file {mpath.name}"
                )


def test_build_demucs_ft_shards_chunk_batch_size_and_multiworker_thread_caps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.v4.test_build_demucs_ft_shards import _build_mini_webdataset

    shas = [f"{i:064x}" for i in range(90, 94)]
    wds_dir, _ = _build_mini_webdataset(tmp_path, shas, with_canonical=False)
    torch_home = tmp_path / "torch_home"

    # 1. CLI --chunk-batch-size default is None ("auto"), and explicit value parses cleanly
    parser = bdfs.build_arg_parser()
    parsed_default = parser.parse_args(["--out-dir", str(tmp_path / "out_cli_def")])
    assert parsed_default.chunk_batch_size is None
    parsed = parser.parse_args(["--out-dir", str(tmp_path / "out_cli"), "--chunk-batch-size", "24"])
    assert parsed.chunk_batch_size == 24

    # 2. Single-worker explicit --chunk-batch-size forwarding + auto summary check
    seen_bs: list[int | None] = []

    def _spy_sep(stereo_44k1: np.ndarray, **kwargs: Any) -> np.ndarray:
        seen_bs.append(kwargs.get("chunk_batch_size"))
        n = int(kwargs.get("target_len_48k") or 24000)
        return np.zeros((4, n), dtype=np.float32)

    rep_auto = bdfs.build_demucs_ft_shards(
        webdataset_dir=wds_dir,
        out_dir=tmp_path / "out_auto",
        torch_home=torch_home,
        device="cpu",
        codec="pcm16",
        gpu_workers=1,
        decode_workers=1,
        encode_workers=1,
        separate_fn=_spy_sep,
        offload_fn=_picklable_noop_offload,
    )
    assert rep_auto["chunk_batch_size"] == "auto"

    seen_bs.clear()
    rep1 = bdfs.build_demucs_ft_shards(
        webdataset_dir=wds_dir,
        out_dir=tmp_path / "out_single",
        torch_home=torch_home,
        device="cpu",
        codec="pcm16",
        chunk_batch_size=12,
        gpu_workers=1,
        decode_workers=1,
        encode_workers=1,
        separate_fn=_spy_sep,
        offload_fn=_picklable_noop_offload,
    )
    assert seen_bs == [12, 12, 12, 12]
    assert rep1["chunk_batch_size"] == 12

    # 3. Multi-worker spawn verifies chunk_batch_size=16, worker BLAS caps=1, AND parent env restoration!
    monkeypatch.setenv("OMP_NUM_THREADS", "7")
    monkeypatch.setenv("MKL_NUM_THREADS", "5")
    monkeypatch.delenv("OPENBLAS_NUM_THREADS", raising=False)
    rep2 = bdfs.build_demucs_ft_shards(
        webdataset_dir=wds_dir,
        out_dir=tmp_path / "out_multi",
        torch_home=torch_home,
        device="cpu",
        codec="pcm16",
        chunk_batch_size=16,
        gpu_workers=2,
        decode_workers=1,
        encode_workers=1,
        prefetch=4,
        separate_fn=_picklable_thread_probe_separator,
        offload_fn=_picklable_noop_offload,
    )
    assert rep2["status"] == "completed"
    assert rep2["newly_completed_songs"] == 4
    assert rep2["failed_songs_this_run"] == 0
    assert rep2["chunk_batch_size"] == 16
    assert os.environ.get("OMP_NUM_THREADS") == "7"
    assert os.environ.get("MKL_NUM_THREADS") == "5"
    assert "OPENBLAS_NUM_THREADS" not in os.environ

    # 4. Invalid chunk_batch_size rejected
    with pytest.raises(ValueError, match="chunk_batch_size"):
        bdfs.build_demucs_ft_shards(
            webdataset_dir=wds_dir,
            out_dir=tmp_path / "out_bad",
            torch_home=torch_home,
            device="cpu",
            chunk_batch_size=0,
        )
