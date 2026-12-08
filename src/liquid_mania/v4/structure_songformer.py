"""Isolated optional adapter wrapping ASLP-lab/SongFormer (SongForm-HX-8Class, 24 kHz, 8.333 Hz).

This is the ONLY v4 module permitted to import transformers / SongFormer / MuQ / MusicFM.
All downstream modules consume pure-NumPy StructureFeatures from liquid_mania.v4.structure.
"""

from __future__ import annotations

import importlib
import math
import os
from pathlib import Path
import sys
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
        target_dev = self.device if (self.device == "cpu" or torch.cuda.is_available()) else "cpu"
        model.to(target_dev)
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
        """Move SongFormer weights off GPU to free VRAM (for 12 GiB RTX 4080 Studio)."""
        if self._model is None:
            return
        import torch

        self._model.to("cpu")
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
        """Run single-pass SongFormer inference at 24 kHz returning full StructureFeatures."""
        self._ensure_loaded()
        import torch

        model = self._model
        target_dev = self.device if (self.device == "cpu" or torch.cuda.is_available()) else "cpu"
        if next(model.parameters()).device.type != torch.device(target_dev).type:
            model.to(target_dev)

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

        device = next(model.parameters()).device
        audio = torch.from_numpy(x).to(device=device, dtype=torch.float32)

        win_size = int(getattr(model.config, "win_size", SONGFORMER_WIN_SEC))
        hop_size = int(getattr(model.config, "hop_size", SONGFORMER_HOP_SEC))
        num_classes = int(getattr(model.config, "num_classes", 128))
        fps = float(getattr(model.config, "frame_rates", DEFAULT_FRAME_RATE_HZ))

        total_len = ((audio.shape[0] // SONGFORMER_SAMPLE_RATE) // SONGFORMER_WIN_SEC) * SONGFORMER_WIN_SEC + SONGFORMER_WIN_SEC
        total_frames = max(1, math.ceil(total_len * fps))

        func_logits_acc = np.zeros((total_frames, num_classes), dtype=np.float64)
        bnd_logits_acc = np.zeros((total_frames,), dtype=np.float64)
        func_cnt = np.zeros((total_frames, 1), dtype=np.float64)
        bnd_cnt = np.zeros((total_frames,), dtype=np.float64)

        dataset_ids = torch.tensor([SONGFORMER_DATASET_ID], device=device, dtype=torch.long)
        label_mask = (
            torch.tensor(model.dataset_id2label_mask[SONGFORMER_DATASET_ID], device=device, dtype=torch.bool)
            .unsqueeze(0)
            .unsqueeze(0)
        )

        lens = 0
        i = 0
        with torch.no_grad():
            while True:
                start_idx = i * SONGFORMER_SAMPLE_RATE
                end_idx = min((i + win_size) * SONGFORMER_SAMPLE_RATE, audio.shape[-1])
                if start_idx >= audio.shape[-1] or (end_idx - start_idx) <= 1024:
                    break
                audio_seg = audio[start_idx:end_idx]

                muq_out = model.muq(audio_seg.unsqueeze(0), output_hidden_states=True)
                muq_420 = muq_out["hidden_states"][10]
                del muq_out

                _, mfm_states = model.musicfm.get_predictions(audio_seg.unsqueeze(0))
                mfm_420 = mfm_states[10]
                del mfm_states

                muq_30_list = []
                mfm_30_list = []
                for idx_30s in range(i, i + hop_size, 30):
                    s30 = idx_30s * SONGFORMER_SAMPLE_RATE
                    e30 = min((idx_30s + 30) * SONGFORMER_SAMPLE_RATE, audio.shape[-1], (i + hop_size) * SONGFORMER_SAMPLE_RATE)
                    if s30 >= audio.shape[-1] or (e30 - s30) <= 1024:
                        break
                    seg30 = audio[s30:e30].unsqueeze(0)
                    muq_30_list.append(model.muq(seg30, output_hidden_states=True)["hidden_states"][10])
                    mfm_30_list.append(model.musicfm.get_predictions(seg30)[1][10])

                if not muq_30_list:
                    break

                muq_30 = torch.cat(muq_30_list, dim=1)
                mfm_30 = torch.cat(mfm_30_list, dim=1)
                all_embds = [mfm_30, muq_30, mfm_420, muq_420]
                min_len = min(e.shape[1] for e in all_embds)
                embd = torch.cat([e[:, :min_len, :] for e in all_embds], dim=-1)

                _, chunk_logits = model.songformer.infer(
                    input_embeddings=embd,
                    dataset_ids=dataset_ids,
                    label_id_masks=label_mask,
                    with_logits=True,
                )

                f_chunk = chunk_logits["function_logits"][0].detach().cpu().numpy()
                b_chunk = chunk_logits["boundary_logits"][0].detach().cpu().numpy()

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
