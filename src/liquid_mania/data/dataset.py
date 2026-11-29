"""PyTorch Dataset and padding collator with time-stretch, frame jitter, and SpecAugment."""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, Sampler, Subset

from ..protocol.audio_features import dequantize_audio_int8
from ..protocol.events import apply_condition_dropout
from .shard_io import load_shard_index, read_shard


def _splat_sharp_onsets(
    frame_positions: torch.Tensor,
    num_frames: int,
    sigma_frames: float,
) -> torch.Tensor:
    """Render soft Gaussian peaks at continuous fractional frame positions."""
    arr = torch.zeros(num_frames, dtype=torch.float32)
    if num_frames <= 0 or frame_positions.numel() == 0:
        return arr
    sig = max(0.2, float(sigma_frames))
    radius = int(math.ceil(3.0 * sig))
    pos_np = frame_positions.detach().cpu().numpy()
    out_np = np.zeros(num_frames, dtype=np.float32)
    for f_pos in pos_np:
        c = int(round(float(f_pos)))
        lo = max(0, c - radius)
        hi = min(num_frames, c + radius + 1)
        if hi > lo:
            idx = np.arange(lo, hi, dtype=np.float32)
            k = np.exp(-0.5 * ((idx - float(f_pos)) / sig) ** 2).astype(np.float32)
            out_np[lo:hi] = np.maximum(out_np[lo:hi], k)
    return torch.from_numpy(out_np)


def _compute_section_and_stem_targets(
    audio_feat: torch.Tensor,
    event_time_sec: torch.Tensor,
    lane_states: torch.Tensor,
    local_diff_target: torch.Tensor,
    num_frames: int,
    fps: float = 100.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Derive 100Hz section energy/boundary curves and per-event 4-stem focus weights without shard reprocessing."""
    n_ev = int(event_time_sec.shape[0])
    if num_frames <= 0:
        return (
            torch.zeros(0, dtype=torch.float32),
            torch.zeros(0, dtype=torch.float32),
            torch.full((n_ev, 4), 0.25, dtype=torch.float32),
        )

    # 1. Event-rate smoothed 4s activity envelope blended with MMA local difficulty
    imp = torch.zeros(num_frames, dtype=torch.float32)
    if n_ev > 0:
        f_idx = torch.round(event_time_sec * fps).long().clamp(0, num_frames - 1)
        active = ((lane_states == 1) | (lane_states == 2) | (lane_states == 3)).sum(dim=-1).float().clamp(min=1.0)
        imp.index_add_(0, f_idx, active)

    win = min(num_frames, max(1, int(round(4.0 * fps))))
    pad_l = win // 2
    pad_r = win - 1 - pad_l
    rate = F.avg_pool1d(F.pad(imp.view(1, 1, -1), (pad_l, pad_r), mode="replicate"), kernel_size=win, stride=1).view(-1)
    rate_p95 = float(torch.quantile(rate, 0.95).item()) if rate.numel() > 16 else float(rate.max().item())
    rate_norm = (rate / max(1e-4, rate_p95)).clamp(0.0, 1.0)
    diff_norm = (local_diff_target.float() * 20.0 / 16.0).clamp(0.0, 1.0)
    section_energy = (0.65 * rate_norm + 0.35 * diff_norm).clamp(0.0, 1.0)

    # 2. Section boundary peaks where 4s future vs 4s past energy jumps sharply
    if num_frames >= 200:
        w2 = min(num_frames, int(round(4.0 * fps)))
        past_avg = F.avg_pool1d(F.pad(section_energy.view(1, 1, -1), (w2 - 1, 0), mode="replicate"), kernel_size=w2, stride=1).view(-1)
        fut_avg = F.avg_pool1d(F.pad(section_energy.view(1, 1, -1), (0, w2 - 1), mode="replicate"), kernel_size=w2, stride=1).view(-1)
        delta_e = (fut_avg - past_avg).abs().numpy()
        peaks: list[int] = []
        min_gap = int(round(4.0 * fps))
        cands = [
            (float(delta_e[f]), f)
            for f in range(1, num_frames - 1)
            if delta_e[f] >= 0.22 and delta_e[f] >= delta_e[f - 1] and delta_e[f] >= delta_e[f + 1]
        ]
        cands.sort(reverse=True)
        for _, f in cands:
            if all(abs(f - prev) >= min_gap for prev in peaks):
                peaks.append(f)
        section_boundary = _splat_sharp_onsets(torch.tensor(peaks, dtype=torch.float32), num_frames, sigma_frames=10.0)
    else:
        section_boundary = torch.zeros(num_frames, dtype=torch.float32)

    # 3. 4-stem dominance distribution (drums, bass, vocals, other) from flux channels [136:144, 152:160, 168:176, 184:192]
    if n_ev > 0 and audio_feat.shape[-1] >= 192:
        stem_flux = torch.stack(
            [
                audio_feat[:, 136:144].mean(dim=-1),
                audio_feat[:, 152:160].mean(dim=-1),
                audio_feat[:, 168:176].mean(dim=-1),
                audio_feat[:, 184:192].mean(dim=-1),
            ],
            dim=-1,
        )  # (T, 4)
        mean_s = stem_flux.mean(dim=0, keepdim=True)
        std_s = stem_flux.std(dim=0, keepdim=True).clamp(min=1e-3)
        z_stem = ((stem_flux - mean_s) / std_s).clamp(-3.0, 5.0)
        pos = (event_time_sec * fps).float().clamp(0.0, max(0.0, float(num_frames - 1)))
        f0 = pos.floor().long()
        f1 = (f0 + 1).clamp(max=max(0, num_frames - 1))
        alpha = (pos - f0.float()).unsqueeze(-1)
        ev_stem = z_stem[f0] + alpha * (z_stem[f1] - z_stem[f0])  # (N, 4)
        if n_ev > 1:
            k_ev = min(n_ev, 13)
            p_l = k_ev // 2
            p_r = k_ev - 1 - p_l
            ev_smooth = F.avg_pool1d(
                F.pad(ev_stem.transpose(0, 1).unsqueeze(0), (p_l, p_r), mode="replicate"),
                kernel_size=k_ev,
                stride=1,
            ).squeeze(0).transpose(0, 1)
        else:
            ev_smooth = ev_stem
        stem_focus = F.softmax(ev_smooth * 1.5, dim=-1)
    else:
        stem_focus = torch.full((n_ev, 4), 0.25, dtype=torch.float32)

    return section_energy, section_boundary, stem_focus


class LiquidManiaDataset(Dataset[dict[str, Any]]):
    """Dataset reading song-grouped .pt shards (supports int8 quantized and fp16 audio)."""

    def __init__(
        self,
        shard_dir: str | Path,
        keycount_filter: int | None = None,
        tier_filter: str | None = None,
        mirror_prob: float = 0.0,
        cond_dropout_prob: float = 0.0,
        frame_jitter_prob: float = 0.0,
        spec_augment_prob: float = 0.0,
        time_stretch_prob: float = 0.0,
        timing_input_dropout_prob: float = 0.0,
        sharp_onset_sigma: float | None = None,
        compute_section_and_stem_targets: bool = False,
        max_frames: int = 18000,
        max_events: int = 2500,
        cache_shards: int = 16,
    ) -> None:
        self.shard_dir = Path(shard_dir)
        self.mirror_prob = mirror_prob
        self.cond_dropout_prob = cond_dropout_prob
        self.frame_jitter_prob = frame_jitter_prob
        self.spec_augment_prob = spec_augment_prob
        self.time_stretch_prob = time_stretch_prob
        self.timing_input_dropout_prob = timing_input_dropout_prob
        self.sharp_onset_sigma = sharp_onset_sigma
        self.compute_section_and_stem_targets = compute_section_and_stem_targets
        self.max_frames = max_frames
        self.max_events = max_events
        self.cache_shards = cache_shards
        self._cache: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()

        entries = load_shard_index(self.shard_dir)
        if keycount_filter is not None:
            entries = [e for e in entries if int(e["keycount"]) == int(keycount_filter)]
        if tier_filter is not None:
            entries = [e for e in entries if e.get("tier", "core") == tier_filter]
        self.entries = entries

    def __len__(self) -> int:
        return len(self.entries)

    def _get_shard(self, shard_name: str) -> list[dict[str, Any]]:
        if shard_name in self._cache:
            self._cache.move_to_end(shard_name)
            return self._cache[shard_name]
        data = read_shard(self.shard_dir / shard_name)
        self._cache[shard_name] = data
        while len(self._cache) > self.cache_shards:
            self._cache.popitem(last=False)
        return data

    def _apply_time_stretch(
        self,
        audio_feat: torch.Tensor,
        onset_target: torch.Tensor,
        density_target: torch.Tensor,
        sv_target: torch.Tensor,
        beat_target: torch.Tensor,
        downbeat_target: torch.Tensor,
        local_diff_target: torch.Tensor,
        frame_idx: torch.Tensor,
        dt_sec: torch.Tensor,
        ln_held_sec: torch.Tensor,
        cond_vec: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        rate = float(torch.empty(1).uniform_(0.90, 1.15).item())
        old_t = audio_feat.shape[0]
        new_t = max(16, min(self.max_frames, int(round(old_t / rate))))
        if new_t == old_t:
            return (
                audio_feat,
                onset_target,
                density_target,
                sv_target,
                beat_target,
                downbeat_target,
                local_diff_target,
                frame_idx,
                dt_sec,
                ln_held_sec,
                cond_vec,
            )

        eff_rate = float(old_t) / float(new_t)

        # Resample 100Hz acoustic features and dense targets linearly
        audio_rs = F.interpolate(
            audio_feat.transpose(0, 1).unsqueeze(0),
            size=new_t,
            mode="linear",
            align_corners=False,
        ).squeeze(0).transpose(0, 1)

        def _interp_1d(t: torch.Tensor) -> torch.Tensor:
            return F.interpolate(t.view(1, 1, -1), size=new_t, mode="linear", align_corners=False).view(-1)

        onset_rs = _interp_1d(onset_target).clamp(0.0, 1.0)
        density_rs = _interp_1d(density_target).clamp(0.0, 1.0)
        sv_rs = _interp_1d(sv_target)
        beat_rs = _interp_1d(beat_target).clamp(0.0, 1.0)
        downbeat_rs = _interp_1d(downbeat_target).clamp(0.0, 1.0)
        local_diff_rs = (_interp_1d(local_diff_target) * (eff_rate ** 0.65)).clamp(0.0, 1.5)

        frame_rs = torch.round(frame_idx.float() / eff_rate).long().clamp(0, new_t - 1)
        dt_sec_rs = (dt_sec / eff_rate).clamp(0.005, 4.0)
        ln_held_rs = (ln_held_sec / eff_rate).clamp(0.0, 4.0)

        cond_rs = cond_vec.clone()
        if cond_rs.shape[-1] >= 57:
            # Update SR and NPS when present; drop Dan since Dan is non-linear under rate scaling
            if cond_rs[1] > 0.5:
                cond_rs[0] = (cond_rs[0] * (eff_rate ** 0.65)).clamp(0.0, 1.5)
            cond_rs[2:5] = 0.0
            if cond_rs[52] > 0.5:
                cond_rs[50] = (cond_rs[50] * eff_rate).clamp(0.0, 2.0)

        return (
            audio_rs,
            onset_rs,
            density_rs,
            sv_rs,
            beat_rs,
            downbeat_rs,
            local_diff_rs,
            frame_rs,
            dt_sec_rs,
            ln_held_rs,
            cond_rs,
        )

    def _apply_spec_augment(self, audio_feat: torch.Tensor) -> torch.Tensor:
        out = audio_feat.clone()
        n_masks = int(torch.randint(1, 3, (1,)).item())
        for _ in range(n_masks):
            width = int(torch.randint(4, 11, (1,)).item())
            start = int(torch.randint(0, max(1, 80 - width), (1,)).item())
            out[:, start : start + width] = 0.0
        return out

    def __getitem__(self, idx: int) -> dict[str, Any]:
        meta = self.entries[idx]
        shard = self._get_shard(meta["shard"])
        song = shard[meta["song_offset"]]
        chart = song["charts"][meta["chart_offset"]]

        if "audio_feat_i8" in song:
            audio_feat = dequantize_audio_int8(
                song["audio_feat_i8"],
                song["audio_scale"],
                song["audio_zero"],
            )
        else:
            audio_feat = song["audio_feat"].to(torch.float32)

        onset_target = chart["onset_target"].to(torch.float32)
        density_target = chart["density_target"].to(torch.float32)
        sv_target = chart["sv_target"].to(torch.float32)
        beat_t = chart.get("beat_target")
        beat_target = beat_t.to(torch.float32) if beat_t is not None else torch.zeros_like(onset_target)
        downbeat_t = chart.get("downbeat_target")
        downbeat_target = downbeat_t.to(torch.float32) if downbeat_t is not None else torch.zeros_like(onset_target)
        local_diff_t = chart.get("local_diff_target")
        local_diff_target = local_diff_t.to(torch.float32) if local_diff_t is not None else torch.zeros_like(onset_target)

        t_len = min(audio_feat.shape[0], self.max_frames)
        audio_feat = audio_feat[:t_len]
        onset_target = onset_target[:t_len]
        density_target = density_target[:t_len]
        sv_target = sv_target[:t_len]
        beat_target = beat_target[:t_len]
        downbeat_target = downbeat_target[:t_len]
        local_diff_target = local_diff_target[:t_len]

        frame_idx = chart["frame_idx"].to(torch.long)
        valid_ev = (frame_idx < t_len).nonzero(as_tuple=False).squeeze(-1)
        if len(valid_ev) > self.max_events:
            valid_ev = valid_ev[: self.max_events]

        frame_idx = frame_idx[valid_ev]
        ts_t = chart.get("timestamps_ms")
        event_time_sec = (
            ts_t[valid_ev].to(torch.float32) / 1000.0
            if ts_t is not None
            else frame_idx.to(torch.float32) / 100.0
        )
        dt_sec = chart["dt_sec"][valid_ev].to(torch.float32)
        dt_beats = chart["dt_beats"][valid_ev].to(torch.float32)
        lane_states = chart["lane_states"][valid_ev].to(torch.long)
        active_ln_mask = chart["active_ln_mask"][valid_ev].to(torch.float32)
        ln_held_sec = chart["ln_held_sec"][valid_ev].to(torch.float32)
        cond_vec = chart["cond_vec"].to(torch.float32)

        # Sanitize corrupted/extreme numerical outliers from raw .osu gimmick redlines or fp16 audio stats
        audio_feat = torch.nan_to_num(audio_feat, nan=0.0, posinf=0.0, neginf=0.0)
        cond_vec = torch.nan_to_num(cond_vec, nan=0.0, posinf=0.0, neginf=0.0)
        sv_target = torch.nan_to_num(sv_target, nan=0.0, posinf=0.0, neginf=0.0).clamp(-3.0, 3.0)
        local_diff_target = torch.nan_to_num(local_diff_target, nan=0.0, posinf=0.0, neginf=0.0).clamp(0.0, 1.5)
        dt_sec = torch.nan_to_num(dt_sec, nan=0.1, posinf=4.0, neginf=0.005).clamp(0.005, 4.0)
        dt_beats = torch.nan_to_num(dt_beats, nan=0.2, posinf=256.0, neginf=0.0).clamp(0.0, 256.0)
        event_time_sec = torch.nan_to_num(event_time_sec, nan=0.0, posinf=600.0, neginf=0.0).clamp(
            0.0, max(0.0, float(t_len - 1) / 100.0)
        )

        if self.time_stretch_prob > 0.0 and torch.rand(1).item() < self.time_stretch_prob and len(frame_idx) > 0:
            old_t_stretch = audio_feat.shape[0]
            (
                audio_feat,
                onset_target,
                density_target,
                sv_target,
                beat_target,
                downbeat_target,
                local_diff_target,
                frame_idx,
                dt_sec,
                ln_held_sec,
                cond_vec,
            ) = self._apply_time_stretch(
                audio_feat,
                onset_target,
                density_target,
                sv_target,
                beat_target,
                downbeat_target,
                local_diff_target,
                frame_idx,
                dt_sec,
                ln_held_sec,
                cond_vec,
            )
            eff_rate = float(old_t_stretch) / float(audio_feat.shape[0])
            event_time_sec = (event_time_sec / eff_rate).clamp(0.0, max(0.0, float(audio_feat.shape[0] - 1) / 100.0))

        cur_t_len = audio_feat.shape[0]
        if self.sharp_onset_sigma is not None and len(event_time_sec) > 0:
            onset_target = _splat_sharp_onsets(event_time_sec * 100.0, cur_t_len, sigma_frames=self.sharp_onset_sigma)

        if self.compute_section_and_stem_targets:
            section_energy_target, section_boundary_target, stem_focus_target = _compute_section_and_stem_targets(
                audio_feat=audio_feat,
                event_time_sec=event_time_sec,
                lane_states=lane_states,
                local_diff_target=local_diff_target,
                num_frames=cur_t_len,
                fps=100.0,
            )
        else:
            section_energy_target = torch.zeros(cur_t_len, dtype=torch.float32)
            section_boundary_target = torch.zeros(cur_t_len, dtype=torch.float32)
            stem_focus_target = torch.full((len(event_time_sec), 4), 0.25, dtype=torch.float32)

        if self.frame_jitter_prob > 0.0 and torch.rand(1).item() < self.frame_jitter_prob and len(frame_idx) > 0:
            jitter = torch.randint(-1, 2, frame_idx.shape, dtype=torch.long)
            frame_idx = (frame_idx + jitter).clamp(0, max(0, cur_t_len - 1))

        if self.spec_augment_prob > 0.0 and torch.rand(1).item() < self.spec_augment_prob:
            audio_feat = self._apply_spec_augment(audio_feat)

        if self.mirror_prob > 0.0 and torch.rand(1).item() < self.mirror_prob:
            lane_states = torch.flip(lane_states, dims=[-1])
            active_ln_mask = torch.flip(active_ln_mask, dims=[-1])
            ln_held_sec = torch.flip(ln_held_sec, dims=[-1])

        if self.cond_dropout_prob > 0.0:
            cond_vec = apply_condition_dropout(cond_vec, group_drop_prob=self.cond_dropout_prob)

        timing_dropped = bool(self.timing_input_dropout_prob > 0.0 and torch.rand(1).item() < self.timing_input_dropout_prob)
        if timing_dropped:
            timing_in = torch.zeros(cur_t_len, 3, dtype=torch.float32)
        else:
            timing_in = torch.stack(
                [beat_target, downbeat_target, torch.ones_like(beat_target)],
                dim=-1,
            )

        return {
            "song_id": song["song_id"],
            "beatmap_id": chart.get("beatmap_id", ""),
            "keycount": int(chart["keycount"]),
            "cond_vec": cond_vec,
            "audio_feat": audio_feat,
            "timing_in": timing_in,
            "timing_dropped": timing_dropped,
            "onset_target": onset_target,
            "density_target": density_target,
            "sv_target": sv_target,
            "beat_target": beat_target,
            "downbeat_target": downbeat_target,
            "local_diff_target": local_diff_target,
            "section_energy_target": section_energy_target,
            "section_boundary_target": section_boundary_target,
            "stem_focus_target": stem_focus_target,
            "frame_idx": frame_idx,
            "event_time_sec": event_time_sec,
            "dt_sec": dt_sec,
            "dt_beats": dt_beats,
            "lane_states": lane_states,
            "active_ln_mask": active_ln_mask,
            "ln_held_sec": ln_held_sec,
        }


def collate_mania_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Pad variable-length frame and event sequences into a uniform batch."""
    bsz = len(batch)
    max_t = max(item["audio_feat"].shape[0] for item in batch)
    max_n = max(max(1, item["frame_idx"].shape[0]) for item in batch)
    max_k = max(item["keycount"] for item in batch)
    d_audio = batch[0]["audio_feat"].shape[-1]
    d_cond = batch[0]["cond_vec"].shape[-1]

    audio_feat = torch.zeros(bsz, max_t, d_audio, dtype=torch.float32)
    timing_in = torch.zeros(bsz, max_t, 3, dtype=torch.float32)
    timing_dropped = torch.zeros(bsz, dtype=torch.bool)
    onset_target = torch.zeros(bsz, max_t, dtype=torch.float32)
    density_target = torch.zeros(bsz, max_t, dtype=torch.float32)
    sv_target = torch.zeros(bsz, max_t, dtype=torch.float32)
    beat_target = torch.zeros(bsz, max_t, dtype=torch.float32)
    downbeat_target = torch.zeros(bsz, max_t, dtype=torch.float32)
    local_diff_target = torch.zeros(bsz, max_t, dtype=torch.float32)
    section_energy_target = torch.zeros(bsz, max_t, dtype=torch.float32)
    section_boundary_target = torch.zeros(bsz, max_t, dtype=torch.float32)
    frame_mask = torch.zeros(bsz, max_t, dtype=torch.bool)

    cond_vec = torch.zeros(bsz, d_cond, dtype=torch.float32)
    keycount = torch.zeros(bsz, dtype=torch.long)

    frame_idx = torch.zeros(bsz, max_n, dtype=torch.long)
    event_time_sec = torch.zeros(bsz, max_n, dtype=torch.float32)
    dt_sec = torch.full((bsz, max_n), 0.1, dtype=torch.float32)
    dt_beats = torch.full((bsz, max_n), 0.2, dtype=torch.float32)
    lane_states = torch.zeros(bsz, max_n, max_k, dtype=torch.long)
    active_ln_mask = torch.zeros(bsz, max_n, max_k, dtype=torch.float32)
    ln_held_sec = torch.zeros(bsz, max_n, max_k, dtype=torch.float32)
    stem_focus_target = torch.full((bsz, max_n, 4), 0.25, dtype=torch.float32)
    event_mask = torch.zeros(bsz, max_n, dtype=torch.bool)

    for b, item in enumerate(batch):
        t_len = item["audio_feat"].shape[0]
        n_len = item["frame_idx"].shape[0]
        k = item["keycount"]

        audio_feat[b, :t_len] = item["audio_feat"]
        if "timing_in" in item:
            timing_in[b, :t_len] = item["timing_in"]
        timing_dropped[b] = bool(item.get("timing_dropped", False))
        onset_target[b, :t_len] = item["onset_target"]
        density_target[b, :t_len] = item["density_target"]
        sv_target[b, :t_len] = item["sv_target"]
        if "beat_target" in item:
            beat_target[b, :t_len] = item["beat_target"]
        if "downbeat_target" in item:
            downbeat_target[b, :t_len] = item["downbeat_target"]
        if "local_diff_target" in item:
            local_diff_target[b, :t_len] = item["local_diff_target"]
        if "section_energy_target" in item:
            section_energy_target[b, :t_len] = item["section_energy_target"]
        if "section_boundary_target" in item:
            section_boundary_target[b, :t_len] = item["section_boundary_target"]
        frame_mask[b, :t_len] = True

        cond_vec[b] = item["cond_vec"]
        keycount[b] = k

        if n_len > 0:
            frame_idx[b, :n_len] = item["frame_idx"]
            event_time_sec[b, :n_len] = item.get("event_time_sec", item["frame_idx"].to(torch.float32) / 100.0)
            dt_sec[b, :n_len] = item["dt_sec"]
            dt_beats[b, :n_len] = item["dt_beats"]
            lane_states[b, :n_len, :k] = item["lane_states"]
            active_ln_mask[b, :n_len, :k] = item["active_ln_mask"]
            ln_held_sec[b, :n_len, :k] = item["ln_held_sec"]
            if "stem_focus_target" in item:
                stem_focus_target[b, :n_len] = item["stem_focus_target"]
            event_mask[b, :n_len] = True

    return {
        "audio_feat": audio_feat,
        "timing_in": timing_in,
        "timing_dropped": timing_dropped,
        "frame_mask": frame_mask,
        "onset_target": onset_target,
        "density_target": density_target,
        "sv_target": sv_target,
        "beat_target": beat_target,
        "downbeat_target": downbeat_target,
        "local_diff_target": local_diff_target,
        "section_energy_target": section_energy_target,
        "section_boundary_target": section_boundary_target,
        "stem_focus_target": stem_focus_target,
        "cond_vec": cond_vec,
        "keycount": keycount,
        "frame_idx": frame_idx,
        "event_time_sec": event_time_sec,
        "dt_sec": dt_sec,
        "dt_beats": dt_beats,
        "lane_states": lane_states,
        "active_ln_mask": active_ln_mask,
        "ln_held_sec": ln_held_sec,
        "event_mask": event_mask,
    }


class LengthBucketBatchSampler(Sampler[list[int]]):
    """Noisy length-bucketed batch sampler with optional shard-windowing to limit shard cache thrashing."""

    def __init__(
        self,
        lengths: Sequence[int | float],
        batch_size: int,
        shuffle: bool = True,
        noise_ratio: float = 0.15,
        drop_last: bool = False,
        seed: int = 42,
        shard_ids: Sequence[str] | None = None,
        shard_window_size: int = 24,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        self.lengths = [float(x) for x in lengths]
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.noise_ratio = max(0.0, min(0.5, float(noise_ratio)))
        self.drop_last = bool(drop_last)
        self.seed = int(seed)
        self.shard_ids = [str(s) for s in shard_ids] if shard_ids is not None else None
        self.shard_window_size = int(shard_window_size)
        self._epoch = 0

    @classmethod
    def from_dataset(
        cls,
        dataset: Any,
        batch_size: int,
        shuffle: bool = True,
        noise_ratio: float = 0.15,
        drop_last: bool = False,
        seed: int = 42,
        shard_window_size: int = 24,
    ) -> LengthBucketBatchSampler:
        if isinstance(dataset, Subset) and hasattr(dataset.dataset, "entries"):
            entries = [dataset.dataset.entries[i] for i in dataset.indices]
        elif hasattr(dataset, "entries"):
            entries = dataset.entries
        else:
            entries = None

        if entries is not None:
            lengths = [float(e.get("num_events") or e.get("num_frames") or 1.0) for e in entries]
            shard_ids = [str(e.get("shard", "")) for e in entries] if any(e.get("shard") for e in entries) else None
        else:
            lengths = [1.0] * len(dataset)
            shard_ids = None

        return cls(
            lengths=lengths,
            batch_size=batch_size,
            shuffle=shuffle,
            noise_ratio=noise_ratio,
            drop_last=drop_last,
            seed=seed,
            shard_ids=shard_ids,
            shard_window_size=shard_window_size,
        )

    def __iter__(self) -> Iterator[list[int]]:
        n = len(self.lengths)
        if n == 0:
            return
        rng = random.Random(self.seed + self._epoch)
        self._epoch += 1

        if self.shard_ids is not None and len(self.shard_ids) == n and self.shard_window_size > 0:
            shard_groups: dict[str, list[int]] = {}
            for idx, sid in enumerate(self.shard_ids):
                shard_groups.setdefault(sid, []).append(idx)
            unique_shards = sorted(shard_groups.keys())
            if len(unique_shards) > self.shard_window_size:
                if self.shuffle:
                    rng.shuffle(unique_shards)
                carry: list[int] = []
                for w_start in range(0, len(unique_shards), self.shard_window_size):
                    win_shards = unique_shards[w_start : w_start + self.shard_window_size]
                    win_indices = carry + [i for s in win_shards for i in shard_groups[s]]
                    if self.shuffle:
                        win_indices.sort(
                            key=lambda i: self.lengths[i] * rng.uniform(1.0 - self.noise_ratio, 1.0 + self.noise_ratio)
                        )
                    else:
                        win_indices.sort(key=lambda i: self.lengths[i])

                    full_end = (len(win_indices) // self.batch_size) * self.batch_size
                    win_batches = [
                        win_indices[pos : pos + self.batch_size]
                        for pos in range(0, full_end, self.batch_size)
                    ]
                    carry = win_indices[full_end:]
                    if self.shuffle:
                        rng.shuffle(win_batches)
                    yield from win_batches

                if carry and not self.drop_last:
                    yield carry
                return

        indices = list(range(n))
        if self.shuffle:
            indices.sort(key=lambda i: self.lengths[i] * rng.uniform(1.0 - self.noise_ratio, 1.0 + self.noise_ratio))
        else:
            indices.sort(key=lambda i: self.lengths[i])

        batches: list[list[int]] = []
        for start in range(0, n, self.batch_size):
            batch = indices[start : start + self.batch_size]
            if self.drop_last and len(batch) < self.batch_size:
                continue
            batches.append(batch)

        if self.shuffle:
            rng.shuffle(batches)

        yield from batches

    def __len__(self) -> int:
        n = len(self.lengths)
        if n == 0:
            return 0
        if self.drop_last:
            return n // self.batch_size
        return (n + self.batch_size - 1) // self.batch_size
