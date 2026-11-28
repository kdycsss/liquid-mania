"""PyTorch Dataset and padding collator with time-stretch, frame jitter, and SpecAugment."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator, Sequence
from pathlib import Path
import random
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, Sampler, Subset

from ..protocol.audio_features import dequantize_audio_int8
from ..protocol.events import apply_condition_dropout
from .shard_io import load_shard_index, read_shard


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

        if self.time_stretch_prob > 0.0 and torch.rand(1).item() < self.time_stretch_prob and len(frame_idx) > 0:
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

        if self.frame_jitter_prob > 0.0 and torch.rand(1).item() < self.frame_jitter_prob and len(frame_idx) > 0:
            jitter = torch.randint(-1, 2, frame_idx.shape, dtype=torch.long)
            frame_idx = (frame_idx + jitter).clamp(0, max(0, audio_feat.shape[0] - 1))

        if self.spec_augment_prob > 0.0 and torch.rand(1).item() < self.spec_augment_prob:
            audio_feat = self._apply_spec_augment(audio_feat)

        if self.mirror_prob > 0.0 and torch.rand(1).item() < self.mirror_prob:
            lane_states = torch.flip(lane_states, dims=[-1])
            active_ln_mask = torch.flip(active_ln_mask, dims=[-1])
            ln_held_sec = torch.flip(ln_held_sec, dims=[-1])

        if self.cond_dropout_prob > 0.0:
            cond_vec = apply_condition_dropout(cond_vec, group_drop_prob=self.cond_dropout_prob)

        return {
            "song_id": song["song_id"],
            "beatmap_id": chart.get("beatmap_id", ""),
            "keycount": int(chart["keycount"]),
            "cond_vec": cond_vec,
            "audio_feat": audio_feat,
            "onset_target": onset_target,
            "density_target": density_target,
            "sv_target": sv_target,
            "beat_target": beat_target,
            "downbeat_target": downbeat_target,
            "local_diff_target": local_diff_target,
            "frame_idx": frame_idx,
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
    onset_target = torch.zeros(bsz, max_t, dtype=torch.float32)
    density_target = torch.zeros(bsz, max_t, dtype=torch.float32)
    sv_target = torch.zeros(bsz, max_t, dtype=torch.float32)
    beat_target = torch.zeros(bsz, max_t, dtype=torch.float32)
    downbeat_target = torch.zeros(bsz, max_t, dtype=torch.float32)
    local_diff_target = torch.zeros(bsz, max_t, dtype=torch.float32)
    frame_mask = torch.zeros(bsz, max_t, dtype=torch.bool)

    cond_vec = torch.zeros(bsz, d_cond, dtype=torch.float32)
    keycount = torch.zeros(bsz, dtype=torch.long)

    frame_idx = torch.zeros(bsz, max_n, dtype=torch.long)
    dt_sec = torch.full((bsz, max_n), 0.1, dtype=torch.float32)
    dt_beats = torch.full((bsz, max_n), 0.2, dtype=torch.float32)
    lane_states = torch.zeros(bsz, max_n, max_k, dtype=torch.long)
    active_ln_mask = torch.zeros(bsz, max_n, max_k, dtype=torch.float32)
    ln_held_sec = torch.zeros(bsz, max_n, max_k, dtype=torch.float32)
    event_mask = torch.zeros(bsz, max_n, dtype=torch.bool)

    for b, item in enumerate(batch):
        t_len = item["audio_feat"].shape[0]
        n_len = item["frame_idx"].shape[0]
        k = item["keycount"]

        audio_feat[b, :t_len] = item["audio_feat"]
        onset_target[b, :t_len] = item["onset_target"]
        density_target[b, :t_len] = item["density_target"]
        sv_target[b, :t_len] = item["sv_target"]
        if "beat_target" in item:
            beat_target[b, :t_len] = item["beat_target"]
        if "downbeat_target" in item:
            downbeat_target[b, :t_len] = item["downbeat_target"]
        if "local_diff_target" in item:
            local_diff_target[b, :t_len] = item["local_diff_target"]
        frame_mask[b, :t_len] = True

        cond_vec[b] = item["cond_vec"]
        keycount[b] = k

        if n_len > 0:
            frame_idx[b, :n_len] = item["frame_idx"]
            dt_sec[b, :n_len] = item["dt_sec"]
            dt_beats[b, :n_len] = item["dt_beats"]
            lane_states[b, :n_len, :k] = item["lane_states"]
            active_ln_mask[b, :n_len, :k] = item["active_ln_mask"]
            ln_held_sec[b, :n_len, :k] = item["ln_held_sec"]
            event_mask[b, :n_len] = True

    return {
        "audio_feat": audio_feat,
        "frame_mask": frame_mask,
        "onset_target": onset_target,
        "density_target": density_target,
        "sv_target": sv_target,
        "beat_target": beat_target,
        "downbeat_target": downbeat_target,
        "local_diff_target": local_diff_target,
        "cond_vec": cond_vec,
        "keycount": keycount,
        "frame_idx": frame_idx,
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
