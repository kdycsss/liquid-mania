"""Pure PyTorch + torchaudio 100Hz 128-dim acoustic feature extractor (Protocol v1.0)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import shutil
import subprocess
from pathlib import Path
from typing import Mapping

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

from ..config import ProtocolConfig

STEM_NAMES: tuple[str, ...] = ("drums", "bass", "vocals", "other")


def decode_audio_ffmpeg(path: str | Path, target_sr: int = 24000) -> torch.Tensor:
    """Decode any audio file (including extension-less osu!lazer blobs) to (1, S) float32 via ffmpeg."""
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(target_sr),
        "-f",
        "f32le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=True)
    if not proc.stdout:
        raise RuntimeError(f"ffmpeg produced empty audio stream for {path}")
    arr = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    return torch.from_numpy(arr).unsqueeze(0)


def _build_semitone_filterbank(
    sample_rate: int,
    n_fft: int,
    n_chroma_bands: int = 24,
) -> torch.Tensor:
    """Build a (n_freqs, 24) triangular filterbank covering C2 (65.4Hz) to C7 (2093Hz) folded into 2 octaves."""
    n_freqs = n_fft // 2 + 1
    fft_freqs = torch.linspace(0.0, sample_rate / 2.0, n_freqs)
    n_semitones = 60  # 5 octaves from C2 (MIDI 36)
    midi_notes = torch.arange(36, 36 + n_semitones, dtype=torch.float32)
    center_freqs = 440.0 * (2.0 ** ((midi_notes - 69.0) / 12.0))

    fb_semi = torch.zeros(n_freqs, n_semitones, dtype=torch.float32)
    for i in range(n_semitones):
        fc = center_freqs[i]
        f_low = fc * (2.0 ** (-1.0 / 12.0))
        f_high = fc * (2.0 ** (1.0 / 12.0))
        rising = (fft_freqs - f_low) / max(1e-6, (fc - f_low))
        falling = (f_high - fft_freqs) / max(1e-6, (f_high - fc))
        tri = torch.clamp(torch.minimum(rising, falling), min=0.0)
        area = tri.sum()
        if area > 0:
            tri = tri / area
        fb_semi[:, i] = tri

    # Fold into 24 bands: 12 low-register pitch classes + 12 high-register pitch classes.
    fb_24 = torch.zeros(n_freqs, n_chroma_bands, dtype=torch.float32)
    for i in range(n_semitones):
        pc = i % 12
        reg = 0 if i < 24 else 1  # C2-B3 vs C4-B6
        band_idx = (reg * 12 + pc) % n_chroma_bands
        fb_24[:, band_idx] += fb_semi[:, i]
    return fb_24


class AudioFeatureExtractor(nn.Module):
    """Extract (T, 128) float16 features at 100.0 Hz (hop=240 @ 24kHz)."""

    def __init__(self, cfg: ProtocolConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or ProtocolConfig()
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=self.cfg.sample_rate,
            n_fft=self.cfg.n_fft,
            hop_length=self.cfg.hop_length,
            n_mels=self.cfg.n_mels,
            f_min=20.0,
            f_max=11000.0,
            power=2.0,
            center=True,
        )
        self.stem_mel_tfm = torchaudio.transforms.MelSpectrogram(
            sample_rate=self.cfg.sample_rate,
            n_fft=self.cfg.n_fft,
            hop_length=self.cfg.hop_length,
            n_mels=8,
            f_min=20.0,
            f_max=11000.0,
            power=2.0,
            center=True,
        )
        self.register_buffer(
            "semitone_fb",
            _build_semitone_filterbank(
                sample_rate=self.cfg.sample_rate,
                n_fft=self.cfg.n_fft,
                n_chroma_bands=self.cfg.n_chroma_bands,
            ),
            persistent=False,
        )
        window = torch.hann_window(self.cfg.n_fft)
        self.register_buffer("stft_window", window, persistent=False)
        self._resamplers: dict[int, torchaudio.transforms.Resample] = {}

    def _resample_to_target(self, wav: torch.Tensor, orig_sr: int) -> torch.Tensor:
        if orig_sr == self.cfg.sample_rate:
            return wav
        resampler = self._resamplers.get(orig_sr)
        if resampler is None or resampler.orig_freq != orig_sr:
            resampler = torchaudio.transforms.Resample(
                orig_freq=orig_sr,
                new_freq=self.cfg.sample_rate,
            )
            self._resamplers[orig_sr] = resampler
        resampler = resampler.to(self.stft_window.device)
        return resampler(wav)

    @torch.no_grad()
    def extract_from_tensor(
        self,
        waveform: torch.Tensor,
        orig_sample_rate: int,
        as_fp16: bool = True,
    ) -> torch.Tensor:
        """Extract 100Hz features from a (C, S) or (S,) waveform tensor -> (T, 128)."""
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        waveform = waveform.to(device=self.stft_window.device, dtype=torch.float32)

        if orig_sample_rate != self.cfg.sample_rate:
            waveform = self._resample_to_target(waveform, orig_sample_rate)

        # 1. Log-Mel (80 bands)
        mel_power = self.mel(waveform)  # (1, 80, T)
        log_mel = torch.log(torch.clamp(mel_power, min=1e-5))  # (1, 80, T)

        # 2. Semitone harmonic bands (24 bands)
        stft = torch.stft(
            waveform,
            n_fft=self.cfg.n_fft,
            hop_length=self.cfg.hop_length,
            window=self.stft_window,
            center=True,
            return_complex=True,
        )
        power_spec = stft.abs().pow(2.0).squeeze(0).transpose(0, 1)  # (T, n_freqs)
        chroma_power = power_spec @ self.semitone_fb  # (T, 24)
        log_chroma = torch.log(torch.clamp(chroma_power, min=1e-5))  # (T, 24)

        # Align T across STFT & MelSpectrogram just in case
        log_mel_t = log_mel.squeeze(0).transpose(0, 1)  # (T, 80)
        t_min = min(log_mel_t.shape[0], log_chroma.shape[0])
        log_mel_t = log_mel_t[:t_min]
        log_chroma = log_chroma[:t_min]

        # 3. Positive temporal flux across 24 sub-bands
        mel_24 = F.adaptive_avg_pool1d(log_mel_t.unsqueeze(1), self.cfg.n_flux_bands).squeeze(1)  # (T, 24)
        flux = torch.zeros_like(mel_24)
        if t_min > 1:
            flux[1:] = F.relu(mel_24[1:] - mel_24[:-1])

        feat = torch.cat([log_mel_t, log_chroma, flux], dim=-1)  # (T, 128)
        # Per-song zero-mean/unit-std normalization on Mel & Chroma keeps scales stable across recordings.
        mel_part = feat[:, : self.cfg.n_mels + self.cfg.n_chroma_bands]
        mean = mel_part.mean(dim=0, keepdim=True)
        std = mel_part.std(dim=0, keepdim=True).clamp(min=1e-3)
        feat[:, : self.cfg.n_mels + self.cfg.n_chroma_bands] = (mel_part - mean) / std

        return feat.to(torch.float16) if as_fp16 else feat

    @torch.no_grad()
    def extract_from_file(
        self,
        path: str | Path,
        as_fp16: bool = True,
        stems: Mapping[str, torch.Tensor] | None = None,
        stem_separator: DemucsStemSeparator | None = None,
    ) -> torch.Tensor:
        """Load audio file via ffmpeg (fallback torchaudio.load) and extract (T, 128 or 192) features."""
        if shutil.which("ffmpeg") is not None:
            waveform = decode_audio_ffmpeg(path, target_sr=self.cfg.sample_rate)
            sr = self.cfg.sample_rate
        else:
            waveform, sr = torchaudio.load(str(path))
        mix_feat = self.extract_from_tensor(waveform, sr, as_fp16=False)  # (T, 128)
        if not self.cfg.use_stems:
            return mix_feat.to(torch.float16) if as_fp16 else mix_feat

        if stems is None:
            if stem_separator is not None:
                stems_dict, stem_sr = stem_separator.separate_file(path)
            else:
                stems_dict, stem_sr = separate_stems_demucs(path)
        else:
            stems_dict, stem_sr = stems, sr
        stem_feat = self.extract_compact_stem_features(stems_dict, stem_sr, target_frames=mix_feat.shape[0])
        combined = torch.cat([mix_feat, stem_feat.to(mix_feat.device)], dim=-1)  # (T, 192)
        return combined.to(torch.float16) if as_fp16 else combined

    @torch.no_grad()
    def extract_from_waveform_and_stems(
        self,
        waveform: torch.Tensor,
        orig_sample_rate: int,
        stems: Mapping[str, torch.Tensor],
        stem_sample_rate: int,
        as_fp16: bool = True,
    ) -> torch.Tensor:
        """Extract 192-dim features from a pre-decoded waveform and its separated stems (single decode)."""
        mix_feat = self.extract_from_tensor(waveform, orig_sample_rate, as_fp16=False)  # (T, 128)
        if not self.cfg.use_stems:
            return mix_feat.to(torch.float16) if as_fp16 else mix_feat
        stem_feat = self.extract_compact_stem_features(stems, stem_sample_rate, target_frames=mix_feat.shape[0])
        combined = torch.cat([mix_feat, stem_feat.to(mix_feat.device)], dim=-1)  # (T, 192)
        return combined.to(torch.float16) if as_fp16 else combined

    @torch.no_grad()
    def extract_compact_stem_features(
        self,
        stems: Mapping[str, torch.Tensor],
        orig_sample_rate: int,
        target_frames: int,
    ) -> torch.Tensor:
        """Extract compact 64-dim stem features: 4 stems x (8 Log-Mel + 8 positive flux)."""
        stem_mel_tfm = self.stem_mel_tfm.to(self.stft_window.device)

        chunks: list[torch.Tensor] = []
        for stem_name in STEM_NAMES:
            wav = stems.get(stem_name)
            if wav is None:
                chunks.append(torch.zeros(target_frames, 16, device=self.stft_window.device, dtype=torch.float32))
                continue
            if wav.ndim == 1:
                wav = wav.unsqueeze(0)
            if wav.shape[0] > 1:
                wav = wav.mean(dim=0, keepdim=True)
            wav = wav.to(device=self.stft_window.device, dtype=torch.float32)
            if orig_sample_rate != self.cfg.sample_rate:
                wav = self._resample_to_target(wav, orig_sample_rate)
            log_m = torch.log(torch.clamp(stem_mel_tfm(wav), min=1e-5)).squeeze(0).transpose(0, 1)  # (T', 8)
            if log_m.shape[0] != target_frames:
                log_m = F.interpolate(
                    log_m.transpose(0, 1).unsqueeze(0),
                    size=target_frames,
                    mode="linear",
                    align_corners=False,
                ).squeeze(0).transpose(0, 1)
            flux = torch.zeros_like(log_m)
            if target_frames > 1:
                flux[1:] = F.relu(log_m[1:] - log_m[:-1])
            m_mean = log_m.mean(dim=0, keepdim=True)
            m_std = log_m.std(dim=0, keepdim=True).clamp(min=1e-3)
            log_m = (log_m - m_mean) / m_std
            chunks.append(torch.cat([log_m, flux], dim=-1))

        return torch.cat(chunks, dim=-1)  # (T, 64)


class DemucsStemSeparator:
    """Reusable Demucs htdemucs 4-stem separator loaded once onto GPU/CPU."""

    def __init__(self, model_name: str = "htdemucs", device: str = "auto") -> None:
        try:
            from demucs.apply import apply_model
            from demucs.pretrained import get_model
        except ImportError as exc:
            raise ImportError(
                "4-stem separation requires 'demucs'. Install it in your venv (e.g. `pip install demucs`) "
                "or run without --with-stems to use the 128-dim mix features."
            ) from exc

        self._apply_model = apply_model
        self.device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device)
        self.model = get_model(model_name).to(self.device).eval()
        self.sample_rate = int(self.model.samplerate)
        self.sources = list(self.model.sources)

    @torch.no_grad()
    def separate_file(self, path: str | Path) -> tuple[dict[str, torch.Tensor], int]:
        """Separate an audio file into CPU stereo tensors keyed by stem name."""
        wav = decode_audio_ffmpeg(path, target_sr=self.sample_rate)
        wav_stereo = wav.repeat(2, 1).unsqueeze(0).to(self.device)  # (1, 2, S)
        use_amp = self.device.type == "cuda"
        amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
        with torch.amp.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=use_amp):
            sources = self._apply_model(
                self.model,
                wav_stereo,
                shifts=0,
                split=True,
                overlap=0.25,
                progress=False,
            )[0]
        sources_cpu = sources.float().cpu()
        stem_dict = {
            name: sources_cpu[idx]
            for idx, name in enumerate(self.sources)
            if name in STEM_NAMES
        }
        return stem_dict, self.sample_rate

    @torch.no_grad()
    def separate_batch(self, paths: list[str | Path]) -> list[tuple[torch.Tensor, dict[str, torch.Tensor], int]]:
        """Decode concurrently on CPU and run batched Demucs GPU inference for higher throughput."""
        if not paths:
            return []
        if len(paths) == 1:
            wav = decode_audio_ffmpeg(paths[0], target_sr=self.sample_rate)
            wav_stereo = wav.repeat(2, 1).unsqueeze(0).to(self.device)
            use_amp = self.device.type == "cuda"
            amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
            with torch.amp.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=use_amp):
                sources = self._apply_model(
                    self.model,
                    wav_stereo,
                    shifts=0,
                    split=True,
                    overlap=0.25,
                    progress=False,
                )[0]
            sources_cpu = sources.float().cpu()
            stem_dict = {name: sources_cpu[idx] for idx, name in enumerate(self.sources) if name in STEM_NAMES}
            return [(wav, stem_dict, self.sample_rate)]

        n_workers = min(4, len(paths))
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            wavs = list(pool.map(lambda p: decode_audio_ffmpeg(p, target_sr=self.sample_rate), paths))

        lengths = [int(w.shape[-1]) for w in wavs]
        max_len = max(lengths)
        batch_stereo = torch.zeros(len(wavs), 2, max_len, dtype=torch.float32)
        for i, wav in enumerate(wavs):
            cur_len = lengths[i]
            batch_stereo[i, :, :cur_len] = wav.repeat(2, 1)

        wav_dev = batch_stereo.to(self.device)
        use_amp = self.device.type == "cuda"
        amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
        with torch.amp.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=use_amp):
            sources_batch = self._apply_model(
                self.model,
                wav_dev,
                shifts=0,
                split=True,
                overlap=0.25,
                progress=False,
            )  # (B, n_sources, 2, max_len)

        sources_cpu = sources_batch.float().cpu()
        results: list[tuple[torch.Tensor, dict[str, torch.Tensor], int]] = []
        for i, cur_len in enumerate(lengths):
            stem_dict = {
                name: sources_cpu[i, idx, :, :cur_len]
                for idx, name in enumerate(self.sources)
                if name in STEM_NAMES
            }
            results.append((wavs[i], stem_dict, self.sample_rate))
        return results


def separate_stems_demucs(path: str | Path, device: str = "auto") -> tuple[dict[str, torch.Tensor], int]:
    """Convenience single-file Demucs htdemucs 4-stem separator."""
    sep = DemucsStemSeparator(device=device)
    return sep.separate_file(path)


def quantize_audio_int8(feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize (T, D) acoustic features into per-channel int8 + fp16 (scale, zero_point)."""
    f32 = feat.to(torch.float32)
    f_min = f32.min(dim=0).values
    f_max = f32.max(dim=0).values
    scale = ((f_max - f_min) / 254.0).clamp(min=1e-6)
    zero = (f_max + f_min) * 0.5
    q = torch.round((f32 - zero.unsqueeze(0)) / scale.unsqueeze(0)).clamp(-127, 127).to(torch.int8)
    return q, scale.to(torch.float16), zero.to(torch.float16)


def dequantize_audio_int8(
    q_i8: torch.Tensor,
    scale_fp16: torch.Tensor,
    zero_fp16: torch.Tensor,
) -> torch.Tensor:
    """Dequantize per-channel int8 acoustic features back to float32."""
    return q_i8.to(torch.float32) * scale_fp16.to(torch.float32).unsqueeze(0) + zero_fp16.to(torch.float32).unsqueeze(0)
