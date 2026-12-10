"""Isolated optional adapter wrapping ASLP-lab/SongFormer (SongForm-HX-8Class, 24 kHz, 8.333 Hz).

This is the ONLY v4 module permitted to import transformers / SongFormer / MuQ / MusicFM.
All downstream modules consume pure-NumPy StructureFeatures from liquid_mania.v4.structure.
"""

from __future__ import annotations

import contextlib
import gc
import importlib
import math
import os
from pathlib import Path
import sys
import types
from typing import Any

import numpy as np
from scipy.signal import resample_poly

from liquid_mania.v4.structure import (
    DEFAULT_FRAME_RATE_HZ,
    SONGFORMER_8CLASS_IDS,
    StructureFeatures,
    StructureSegment,
)

SONGFORMER_SAMPLE_RATE: int = 24000
SONGFORMER_DATASET_ID: int = 5  # SongForm-HX-8Class
SONGFORMER_WIN_SEC: int = 420
SONGFORMER_HOP_SEC: int = 420


def is_songformer_available(songformer_dir: str | Path | None) -> bool:
    """Return True iff local SongFormer weights + required Python packages (transformers, muq) exist."""
    if songformer_dir is None:
        return False
    sf_path = Path(songformer_dir)
    if not (sf_path.is_dir() and (sf_path / "config.json").is_file() and (sf_path / "modeling_songformer.py").is_file()):
        return False
    for pkg in ("torch", "transformers", "muq", "omegaconf"):
        if importlib.util.find_spec(pkg) is None:
            return False
    return True


def _softmax_last(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x, axis=-1, keepdims=True)
    ex = np.exp(np.clip(shifted, -60.0, 0.0))
    return ex / np.maximum(np.sum(ex, axis=-1, keepdims=True), 1e-12)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _enable_sdpa_on_rotary_conformer(root_module: Any) -> int:
    """Replace O(T^2) eager rotary Wav2Vec2ConformerSelfAttention with O(T) PyTorch SDPA in eval mode."""
    import torch.nn.functional as F

    patched = 0
    for mod in root_module.modules():
        if type(mod).__name__ != "Wav2Vec2ConformerSelfAttention":
            continue
        if getattr(mod, "position_embeddings_type", None) != "rotary":
            continue
        if getattr(mod, "_lm_sdpa_patched", False):
            continue

        orig_forward = mod.forward

        def _make_sdpa_forward(orig_fn: Any) -> Any:
            def _sdpa_forward(
                self_m: Any,
                hidden_states: Any,
                attention_mask: Any = None,
                relative_position_embeddings: Any = None,
                output_attentions: bool = False,
            ) -> tuple[Any, Any]:
                if output_attentions or self_m.training:
                    return orig_fn(
                        hidden_states,
                        attention_mask=attention_mask,
                        relative_position_embeddings=relative_position_embeddings,
                        output_attentions=output_attentions,
                    )
                if relative_position_embeddings is None:
                    raise ValueError(
                        "`relative_position_embeddings` has to be defined when "
                        "`self.position_embeddings_type == 'rotary'`"
                    )
                bsz, _, _ = hidden_states.size()
                qk_states = self_m._apply_rotary_embedding(hidden_states, relative_position_embeddings)
                query = (
                    self_m.linear_q(qk_states)
                    .view(bsz, -1, self_m.num_heads, self_m.head_size)
                    .transpose(1, 2)
                )
                key = (
                    self_m.linear_k(qk_states)
                    .view(bsz, -1, self_m.num_heads, self_m.head_size)
                    .transpose(1, 2)
                )
                value = (
                    self_m.linear_v(hidden_states)
                    .view(bsz, -1, self_m.num_heads, self_m.head_size)
                    .transpose(1, 2)
                )
                attn_mask = (
                    attention_mask.to(dtype=query.dtype)
                    if attention_mask is not None
                    else None
                )
                out = F.scaled_dot_product_attention(
                    query,
                    key,
                    value,
                    attn_mask=attn_mask,
                    dropout_p=0.0,
                )
                out = out.transpose(1, 2).reshape(bsz, -1, self_m.num_heads * self_m.head_size)
                out = self_m.linear_out(out)
                return out, None

            return _sdpa_forward

        mod.forward = types.MethodType(_make_sdpa_forward(orig_forward), mod)
        setattr(mod, "_lm_sdpa_patched", True)
        patched += 1
    return patched


def _enable_chunked_conv2d_subsampling(
    root_module: Any,
    *,
    chunk_frames: int = 3000,
    halo_frames: int = 32,
) -> int:
    """Chunk local 2D ResNet Conv2dSubsampling along time with stride-aligned overlap (bit-exact in eval mode).

    Eliminates the ~4.7 GiB (1, 512, 64, 18000) activation spike on 5-6 min songs while keeping
    every output frame mathematically identical to unchunked inference.
    """
    import torch

    patched = 0
    for mod in root_module.modules():
        if type(mod).__name__ != "Conv2dSubsampling":
            continue
        if getattr(mod, "_lm_chunked_conv_patched", False):
            continue
        conv_seq = getattr(mod, "conv", None)
        if conv_seq is None or not hasattr(conv_seq, "__iter__"):
            continue
        # Compute exact total temporal subsampling factor (typically 2 * 2 = 4)
        stride_t = 1
        for block in conv_seq:
            c1 = getattr(block, "conv1", None)
            if c1 is not None and hasattr(c1, "stride"):
                st = c1.stride
                stride_t *= int(st[1] if isinstance(st, tuple) else st)
        if stride_t <= 0:
            continue

        orig_forward = mod.forward
        eff_chunk = max(stride_t * 64, (int(chunk_frames) // stride_t) * stride_t)
        eff_halo = max(stride_t * 8, ((int(halo_frames) + stride_t - 1) // stride_t) * stride_t)

        def _make_chunked_forward(orig_fn: Any, st_t: int, c_len: int, h_len: int) -> Any:
            def _chunked_forward(self_m: Any, x: Any) -> Any:
                if self_m.training:
                    return orig_fn(x)
                t_len = int(x.shape[-1])
                if t_len <= c_len + 2 * h_len:
                    return orig_fn(x)
                outs: list[Any] = []
                t0 = 0
                while t0 < t_len:
                    t1 = min(t_len, t0 + c_len)
                    # Keep non-final chunk boundary aligned to st_t
                    if t1 < t_len:
                        t1 = (t1 // st_t) * st_t
                    s_in = max(0, t0 - h_len)
                    if t1 < t_len:
                        e_in = min(t_len, t1 + h_len)
                        if e_in < t_len:
                            e_in = (e_in // st_t) * st_t
                    else:
                        e_in = t_len
                    y_chunk = orig_fn(x[..., s_in:e_in])
                    trim_l = (t0 - s_in) // st_t
                    if t1 < t_len:
                        trim_r = trim_l + (t1 - t0) // st_t
                        outs.append(y_chunk[:, trim_l:trim_r, :])
                    else:
                        outs.append(y_chunk[:, trim_l:, :])
                    t0 = t1
                return torch.cat(outs, dim=1)

            return _chunked_forward

        mod.forward = types.MethodType(_make_chunked_forward(orig_forward, stride_t, eff_chunk, eff_halo), mod)
        setattr(mod, "_lm_chunked_conv_patched", True)
        patched += 1
    return patched


class SongFormerExtractor:
    """Lazy-loading SongFormer extractor capturing raw 8-class probs, boundary probs, and segments."""

    def __init__(
        self,
        songformer_dir: str | Path,
        *,
        device: str = "cuda",
    ) -> None:
        self.songformer_dir = Path(songformer_dir).resolve()
        self.device = str(device)
        self._model: Any = None
        self._postprocess_fn: Any = None
        self._rule_post_fn: Any = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        if not self.songformer_dir.is_dir():
            raise FileNotFoundError(f"SongFormer directory not found: {self.songformer_dir}")

        import scipy
        if not hasattr(scipy, "inf"):
            scipy.inf = np.inf  # upstream SongFormer/msaf compatibility shim

        import torch
        from transformers import AutoModel

        os.environ["SONGFORMER_LOCAL_DIR"] = str(self.songformer_dir)
        sf_str = str(self.songformer_dir)
        if sf_str not in sys.path:
            sys.path.insert(0, sf_str)

        model = AutoModel.from_pretrained(
            sf_str,
            trust_remote_code=True,
            low_cpu_mem_usage=False,
        )
        model.eval()
        _enable_sdpa_on_rotary_conformer(model)
        _enable_chunked_conv2d_subsampling(model)
        # Keep all 3 submodules (muq, musicfm, songformer) on CPU; stage 1 submodule at a time onto GPU!
        model.to("cpu")
        self._model = model

        # Grab exact upstream postprocessors from the loaded module
        mod = sys.modules.get(model.__class__.__module__)
        if mod is not None:
            self._postprocess_fn = getattr(mod, "postprocess_functional_structure", None)
            self._rule_post_fn = getattr(mod, "rule_post_processing", None)
        if self._postprocess_fn is None:
            from postprocessing.functional import postprocess_functional_structure

            self._postprocess_fn = postprocess_functional_structure

    def offload_to_cpu(self) -> None:
        """Move all SongFormer submodules off GPU to free VRAM (for 12 GiB RTX 4080 Studio)."""
        if self._model is None:
            return
        import torch

        self._model.to("cpu")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def extract_from_waveform_48k(self, wav_48k: np.ndarray) -> StructureFeatures:
        """Decimate 48 kHz mono waveform to 24 kHz and extract StructureFeatures."""
        x = np.asarray(wav_48k, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return StructureFeatures(
                duration_sec=0.0,
                frame_rate_hz=DEFAULT_FRAME_RATE_HZ,
                section_probs=np.zeros((0, 8), dtype=np.float32),
                boundary_prob=np.zeros((0,), dtype=np.float32),
                segments=(),
            )
        wav_24k = resample_poly(x, up=1, down=2).astype(np.float32, copy=False)
        return self.extract_from_waveform_24k(wav_24k)

    def extract_from_waveform_24k(self, wav_24k: np.ndarray) -> StructureFeatures:
        """Run staged low-VRAM SongFormer inference at 24 kHz (1 submodule on GPU at a time + SDPA + bf16)."""
        self._ensure_loaded()
        import torch

        model = self._model
        target_dev = self.device if (self.device == "cpu" or torch.cuda.is_available()) else "cpu"
        device = torch.device(target_dev)

        x = np.ascontiguousarray(wav_24k, dtype=np.float32).reshape(-1)
        duration_sec = float(x.size) / float(SONGFORMER_SAMPLE_RATE)
        if x.size <= 1024:
            return StructureFeatures(
                duration_sec=duration_sec,
                frame_rate_hz=DEFAULT_FRAME_RATE_HZ,
                section_probs=np.zeros((0, 8), dtype=np.float32),
                boundary_prob=np.zeros((0,), dtype=np.float32),
                segments=(),
            )

        audio_cpu = torch.from_numpy(x)
        win_size = int(getattr(model.config, "win_size", SONGFORMER_WIN_SEC))
        hop_size = int(getattr(model.config, "hop_size", SONGFORMER_HOP_SEC))
        num_classes = int(getattr(model.config, "num_classes", 128))
        fps = float(getattr(model.config, "frame_rates", DEFAULT_FRAME_RATE_HZ))

        total_len = ((audio_cpu.shape[0] // SONGFORMER_SAMPLE_RATE) // SONGFORMER_WIN_SEC) * SONGFORMER_WIN_SEC + SONGFORMER_WIN_SEC
        total_frames = max(1, math.ceil(total_len * fps))

        func_logits_acc = np.zeros((total_frames, num_classes), dtype=np.float64)
        bnd_logits_acc = np.zeros((total_frames,), dtype=np.float64)
        func_cnt = np.zeros((total_frames, 1), dtype=np.float64)
        bnd_cnt = np.zeros((total_frames,), dtype=np.float64)

        use_cuda = device.type == "cuda" and torch.cuda.is_available()
        if use_cuda:
            major, _ = torch.cuda.get_device_capability(device)
            amp_dtype = torch.bfloat16 if major >= 8 else torch.float16
            enc_amp_ctx: Any = torch.amp.autocast(device_type="cuda", dtype=amp_dtype)
        else:
            enc_amp_ctx = contextlib.nullcontext()

        lens = 0
        i = 0
        try:
            with torch.inference_mode():
                while True:
                    start_idx = i * SONGFORMER_SAMPLE_RATE
                    end_idx = min((i + win_size) * SONGFORMER_SAMPLE_RATE, audio_cpu.shape[-1])
                    if start_idx >= audio_cpu.shape[-1] or (end_idx - start_idx) <= 1024:
                        break
                    spans_30: list[tuple[int, int]] = []
                    for idx_30s in range(i, i + hop_size, 30):
                        s30 = idx_30s * SONGFORMER_SAMPLE_RATE
                        e30 = min(
                            (idx_30s + 30) * SONGFORMER_SAMPLE_RATE,
                            audio_cpu.shape[-1],
                            (i + hop_size) * SONGFORMER_SAMPLE_RATE,
                        )
                        if s30 >= audio_cpu.shape[-1] or (e30 - s30) <= 1024:
                            break
                        spans_30.append((s30, e30))
                    if not spans_30:
                        break

                    # Stage 1: MuQ ONLY on GPU (bf16 + SDPA -> ~1.4 GiB peak), then offload immediately
                    model.muq.to(device)
                    try:
                        with enc_amp_ctx:
                            seg_gpu = audio_cpu[start_idx:end_idx].unsqueeze(0).to(device=device, dtype=torch.float32)
                            muq_out = model.muq(seg_gpu, output_hidden_states=True)
                            muq_420_cpu = muq_out["hidden_states"][10].detach().to(device="cpu", dtype=torch.float32)
                            del muq_out, seg_gpu

                            muq_30_list: list[Any] = []
                            for s30, e30 in spans_30:
                                seg30 = audio_cpu[s30:e30].unsqueeze(0).to(device=device, dtype=torch.float32)
                                m_o = model.muq(seg30, output_hidden_states=True)
                                muq_30_list.append(m_o["hidden_states"][10].detach().to(device="cpu", dtype=torch.float32))
                                del m_o, seg30
                    finally:
                        if use_cuda:
                            model.muq.to("cpu")
                            torch.cuda.empty_cache()

                    # Stage 2: MusicFM ONLY on GPU (bf16 + SDPA -> ~1.5 GiB peak), then offload immediately
                    model.musicfm.to(device)
                    try:
                        with enc_amp_ctx:
                            seg_gpu = audio_cpu[start_idx:end_idx].unsqueeze(0).to(device=device, dtype=torch.float32)
                            _, mfm_states = model.musicfm.get_predictions(seg_gpu)
                            mfm_420_cpu = mfm_states[10].detach().to(device="cpu", dtype=torch.float32)
                            del mfm_states, seg_gpu

                            mfm_30_list: list[Any] = []
                            for s30, e30 in spans_30:
                                seg30 = audio_cpu[s30:e30].unsqueeze(0).to(device=device, dtype=torch.float32)
                                _, mf_s = model.musicfm.get_predictions(seg30)
                                mfm_30_list.append(mf_s[10].detach().to(device="cpu", dtype=torch.float32))
                                del mf_s, seg30
                    finally:
                        if use_cuda:
                            model.musicfm.to("cpu")
                            torch.cuda.empty_cache()

                    muq_30_cpu = torch.cat(muq_30_list, dim=1)
                    mfm_30_cpu = torch.cat(mfm_30_list, dim=1)
                    all_embds = [mfm_30_cpu, muq_30_cpu, mfm_420_cpu, muq_420_cpu]
                    min_len = min(e.shape[1] for e in all_embds)
                    embd_cpu = torch.cat([e[:, :min_len, :] for e in all_embds], dim=-1)
                    del muq_30_list, mfm_30_list, muq_30_cpu, mfm_30_cpu, mfm_420_cpu, muq_420_cpu, all_embds

                    # Stage 3: SongFormer head ONLY on GPU (~0.3 GiB), FP32 logits, then offload
                    model.songformer.to(device)
                    try:
                        dataset_ids = torch.tensor([SONGFORMER_DATASET_ID], device=device, dtype=torch.long)
                        label_mask = (
                            torch.tensor(model.dataset_id2label_mask[SONGFORMER_DATASET_ID], device=device, dtype=torch.bool)
                            .unsqueeze(0)
                            .unsqueeze(0)
                        )
                        embd_gpu = embd_cpu.to(device=device, dtype=torch.float32)
                        _, chunk_logits = model.songformer.infer(
                            input_embeddings=embd_gpu,
                            dataset_ids=dataset_ids,
                            label_id_masks=label_mask,
                            with_logits=True,
                        )
                        f_chunk = chunk_logits["function_logits"][0].detach().cpu().numpy()
                        b_chunk = chunk_logits["boundary_logits"][0].detach().cpu().numpy()
                        del embd_gpu, chunk_logits, dataset_ids, label_mask
                    finally:
                        if use_cuda:
                            model.songformer.to("cpu")
                            torch.cuda.empty_cache()

                    start_frame = int(i * fps)
                    n_take = min(math.ceil(hop_size * fps), b_chunk.shape[0], total_frames - start_frame)
                    if n_take <= 0:
                        break
                    end_frame = start_frame + n_take

                    func_logits_acc[start_frame:end_frame, :] += f_chunk[:n_take, :]
                    bnd_logits_acc[start_frame:end_frame] += b_chunk[:n_take]
                    func_cnt[start_frame:end_frame, :] += 1.0
                    bnd_cnt[start_frame:end_frame] += 1.0
                    lens = max(lens, end_frame)
                    i += hop_size
        finally:
            if use_cuda:
                self.offload_to_cpu()

        if lens == 0:
            return StructureFeatures(
                duration_sec=duration_sec,
                frame_rate_hz=fps,
                section_probs=np.zeros((0, 8), dtype=np.float32),
                boundary_prob=np.zeros((0,), dtype=np.float32),
                segments=(),
            )

        func_logits = func_logits_acc[:lens] / np.maximum(func_cnt[:lens], 1.0)
        bnd_logits = bnd_logits_acc[:lens] / np.maximum(bnd_cnt[:lens], 1.0)

        # Postprocess functional segments identically to upstream SongFormerModel.forward()
        logits_dict = {
            "function_logits": torch.from_numpy(func_logits).unsqueeze(0),
            "boundary_logits": torch.from_numpy(bnd_logits).unsqueeze(0),
        }
        msa_out = self._postprocess_fn(logits_dict, model.config)
        if self._rule_post_fn is not None and not getattr(model.config, "no_rule_post_processing", False):
            msa_out = self._rule_post_fn(msa_out)

        segments: list[StructureSegment] = []
        for idx in range(len(msa_out) - 1):
            st = float(msa_out[idx][0])
            et = min(duration_sec, float(msa_out[idx + 1][0])) if idx == len(msa_out) - 2 else float(msa_out[idx + 1][0])
            if et > st + 1e-3:
                segments.append(StructureSegment(start_sec=st, end_sec=et, label=str(msa_out[idx][1])))

        # Extract exact 8-class softmax probs and sigmoid boundary prob
        allowed_logits = func_logits[:, list(SONGFORMER_8CLASS_IDS)]
        section_probs = _softmax_last(allowed_logits).astype(np.float32)
        boundary_prob = _sigmoid(bnd_logits).astype(np.float32)

        # Trim frame arrays to song duration (+1 frame tolerance)
        max_frames = min(lens, max(1, int(math.ceil(duration_sec * fps)) + 1))
        return StructureFeatures(
            duration_sec=duration_sec,
            frame_rate_hz=fps,
            section_probs=section_probs[:max_frames],
            boundary_prob=boundary_prob[:max_frames],
            segments=tuple(segments),
        )
