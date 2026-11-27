"""Pure PyTorch + torchaudio 100Hz 128-dim acoustic feature extractor (Protocol v1.0)."""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

from ..config import ProtocolConfig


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
        waveform = waveform.to(torch.float32)

        if orig_sample_rate != self.cfg.sample_rate:
            resampler = torchaudio.transforms.Resample(
                orig_freq=orig_sample_rate,
                new_freq=self.cfg.sample_rate,
            ).to(waveform.device)
            waveform = resampler(waveform)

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
    def extract_from_file(self, path: str | Path, as_fp16: bool = True) -> torch.Tensor:
        """Load audio file and extract (T, 128) float16 features."""
        waveform, sr = torchaudio.load(str(path))
        return self.extract_from_tensor(waveform, sr, as_fp16=as_fp16)
