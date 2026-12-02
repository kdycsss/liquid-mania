"""Inverted-U Mode x Dual-Dan Balanced Sampler for Liquid-Mania v3.

Enforces exact target mode ratios (RC 45% : HB 45% : LN 10%), separate RC Dan (2..Theta-)
and LN Dan (1..18) inverted-U difficulty curves with explicit HB LN 10-14.5 emphasis,
2.0x Core quality weighting, and a hard per-chart oversampling cap (<= 3.5x) to prevent
memorization of rare charts while diagnosing exact data deficits in Gate 1.
"""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import Sampler, Subset


DEFAULT_MODE_TARGETS: dict[str, float] = {
    "RC": 0.45,
    "HB": 0.45,
    "LN": 0.10,
}

# RC inverted-U bins on rc_dan: 2-4 Dan -> Alpha-Gamma peak -> Zeta-Theta- taper
RC_DAN_BINS: tuple[tuple[str, float, float, float], ...] = (
    ("RC_2_4", -5.0, 4.0, 0.07),
    ("RC_4_6.5", 4.0, 6.5, 0.11),
    ("RC_6.5_9", 6.5, 9.0, 0.15),
    ("RC_9_11.5", 9.0, 11.5, 0.18),
    ("RC_11.5_13.5", 11.5, 13.5, 0.20),
    ("RC_13.5_15.5", 13.5, 15.5, 0.17),
    ("RC_15.5_17.8", 15.5, 25.0, 0.12),
)

# HB bins on native 1.0x ln_dan (1..16.5): concentrated peak on LN 10..13 (38%), strong 13..14.5 (16%),
# realistic small native 1.0x top tail on 14.5..16.5 (4%) since LN 16.5+ is mostly 1.5x DT PP farming.
HB_LN_DAN_BINS: tuple[tuple[str, float, float, float], ...] = (
    ("HB_LN_1_5", -5.0, 5.0, 0.05),
    ("HB_LN_5_8", 5.0, 8.0, 0.15),
    ("HB_LN_8_10", 8.0, 10.0, 0.22),
    ("HB_LN_10_13", 10.0, 13.0, 0.38),
    ("HB_LN_13_14.5", 13.0, 14.5, 0.16),
    ("HB_LN_14.5_16.5", 14.5, 25.0, 0.04),
)

# Pure LN bins on native 1.0x ln_dan (1..16.5): concentrated on LN 10..13 (35%) with 5% top tail
LN_DAN_BINS: tuple[tuple[str, float, float, float], ...] = (
    ("LN_1_5", -5.0, 5.0, 0.07),
    ("LN_5_8", 5.0, 8.0, 0.16),
    ("LN_8_10", 8.0, 10.0, 0.23),
    ("LN_10_13", 10.0, 13.0, 0.35),
    ("LN_13_14.5", 13.0, 14.5, 0.14),
    ("LN_14.5_16.5", 14.5, 25.0, 0.05),
)


def _bin_lookup(val: float, bins: tuple[tuple[str, float, float, float], ...]) -> int:
    for i, (_, lo, hi, _) in enumerate(bins):
        if lo <= val < hi:
            return i
    return len(bins) - 1


def _resolve_mode(rec: Mapping[str, Any]) -> str:
    m = str(rec.get("mode_tag_v3") or rec.get("mode_tag") or "").strip().upper()
    if m == "MIX":
        return "HB"
    if m in ("RC", "HB", "LN"):
        return m
    lr = float(rec.get("ln_ratio", 0.0) or 0.0)
    if lr <= 0.15:
        return "RC"
    if lr >= 0.90:
        return "LN"
    return "HB"


def _resolve_dan_for_mode(rec: Mapping[str, Any], mode: str) -> float:
    if mode == "RC":
        v = rec.get("rc_dan")
        if v is None:
            v = rec.get("rc_dan_numeric")
        if v is None:
            v = rec.get("dan_numeric")
        if v is not None and np.isfinite(float(v)) and float(v) > 0.0:
            return float(v)
        sr = float(rec.get("sunny_sr") or rec.get("star_rating") or 4.5)
        return float(np.clip(sr * 1.9, 1.5, 17.5))

    # HB or LN -> prefer independent LN Dan (native 1..16.5)
    v = rec.get("ln_dan")
    if v is None:
        v = rec.get("ln_dan_numeric")
    if v is not None and np.isfinite(float(v)) and float(v) > 0.0:
        return float(v)
    # Fallback to RC Dan scaled softly or Sunny SR
    rc = rec.get("rc_dan") or rec.get("rc_dan_numeric")
    if rc is not None and np.isfinite(float(rc)) and float(rc) > 0.0:
        return float(np.clip(float(rc) * 0.85, 1.0, 16.5))
    sr = float(rec.get("sunny_sr") or rec.get("star_rating") or 5.0)
    return float(np.clip(sr * 1.65, 1.0, 16.5))


@dataclass
class SamplerAuditSummary:
    num_charts: int
    mode_counts: dict[str, int]
    mode_achieved_probs: dict[str, float]
    mode_target_probs: dict[str, float]
    bin_counts: dict[str, int]
    bin_achieved_probs: dict[str, float]
    bin_target_probs: dict[str, float]
    bin_deficits: dict[str, int]
    max_oversample_ratio: float
    p95_oversample_ratio: float
    capped_chart_count: int


def compute_v3_sampling_weights(
    records: Sequence[Mapping[str, Any]],
    *,
    mode_targets: Mapping[str, float] | None = None,
    core_multiplier: float = 2.0,
    max_oversample_cap: float = 3.5,
) -> tuple[np.ndarray, SamplerAuditSummary]:
    """Compute capped inverted-U Mode x Dan sampling probabilities and deficit diagnostics."""
    n = len(records)
    if n == 0:
        empty = SamplerAuditSummary(0, {}, {}, {}, {}, {}, {}, {}, 0.0, 0.0, 0)
        return np.zeros(0, dtype=np.float64), empty

    m_targets = dict(DEFAULT_MODE_TARGETS if mode_targets is None else mode_targets)
    m_sum = sum(max(0.0, v) for v in m_targets.values())
    m_targets = {k: max(0.0, v) / max(m_sum, 1e-9) for k, v in m_targets.items()}

    bins_by_mode = {
        "RC": RC_DAN_BINS,
        "HB": HB_LN_DAN_BINS,
        "LN": LN_DAN_BINS,
    }

    mode_counts = {"RC": 0, "HB": 0, "LN": 0}
    bin_members: dict[tuple[str, str], list[int]] = {}
    bin_target_global: dict[str, float] = {}
    qual_weights = np.ones(n, dtype=np.float64)
    chart_mode: list[str] = []
    chart_bin: list[str] = []

    for i, rec in enumerate(records):
        mode = _resolve_mode(rec)
        mode_counts[mode] = mode_counts.get(mode, 0) + 1
        dan_val = _resolve_dan_for_mode(rec, mode)
        bins = bins_by_mode[mode]
        b_idx = _bin_lookup(dan_val, bins)
        b_name = bins[b_idx][0]
        bin_members.setdefault((mode, b_name), []).append(i)
        chart_mode.append(mode)
        chart_bin.append(b_name)

        is_core = bool(rec.get("is_core", False) or str(rec.get("tier", "")).lower() == "core")
        q_score = float(rec.get("quality_score", 0.7 if is_core else 0.5))
        qual_weights[i] = (core_multiplier if is_core else 1.0) * (0.7 + 0.6 * np.clip(q_score, 0.0, 1.0))

    # Assign raw target probabilities per (mode, bin)
    raw_probs = np.zeros(n, dtype=np.float64)
    active_modes = [m for m, c in mode_counts.items() if c > 0 and m_targets.get(m, 0.0) > 0.0]
    active_m_sum = sum(m_targets[m] for m in active_modes)

    for mode in active_modes:
        m_prob = m_targets[mode] / max(active_m_sum, 1e-9)
        bins = bins_by_mode[mode]
        present_bins = [(b_name, b_w) for (b_name, _, _, b_w) in bins if (mode, b_name) in bin_members]
        b_sum = sum(b_w for _, b_w in present_bins)
        for b_name, b_w in present_bins:
            g_target = m_prob * (b_w / max(b_sum, 1e-9))
            bin_target_global[b_name] = g_target
            idxs = bin_members[(mode, b_name)]
            q_sub = qual_weights[idxs]
            raw_probs[idxs] = g_target * (q_sub / max(float(np.sum(q_sub)), 1e-12))

    # Apply hard per-chart oversampling cap (`max_oversample_cap / n`) via hierarchical water-filling:
    #   Pass 1: redistribute excess within the SAME (mode, bin) (prevents core_multiplier=2.0 from distorting bins)
    #   Pass 2: redistribute any bin-saturated excess within the SAME mode (preserves exact RC 45% : HB 45% : LN 10%)
    #   Pass 3: global fallback only if an entire mode is 100% saturated at cap_prob
    probs = raw_probs.copy()
    cap_prob = float(max_oversample_cap) / float(n) if max_oversample_cap > 0 else 1.0

    def _waterfill_subset(idxs_arr: np.ndarray, extra_mass: float = 0.0) -> float:
        """Cap probs[idxs_arr] at cap_prob, redistributing excess + extra_mass inside idxs_arr; return leftover."""
        if idxs_arr.size == 0:
            return extra_mass
        leftover = float(extra_mass)
        for _ in range(25):
            sub = probs[idxs_arr]
            over_mask = sub > cap_prob + 1e-12
            if np.any(over_mask):
                leftover += float(np.sum(sub[over_mask] - cap_prob))
                sub[over_mask] = cap_prob
                probs[idxs_arr] = sub
            if leftover <= 1e-12:
                return 0.0
            headroom = np.maximum(0.0, cap_prob - sub)
            total_headroom = float(np.sum(headroom))
            if total_headroom <= 1e-12:
                return leftover
            if leftover >= total_headroom - 1e-12:
                probs[idxs_arr] = cap_prob
                return max(0.0, leftover - total_headroom)
            # Distribute proportionally to current weight among uncapped charts
            under_mask = headroom > 1e-12
            w_sub = np.where(under_mask, np.maximum(sub, 1e-12), 0.0)
            w_sum = float(np.sum(w_sub))
            add = leftover * (w_sub / max(w_sum, 1e-12))
            probs[idxs_arr] = sub + add
            leftover = 0.0
        # Final clamp pass
        sub = probs[idxs_arr]
        over_mask = sub > cap_prob + 1e-12
        if np.any(over_mask):
            leftover += float(np.sum(sub[over_mask] - cap_prob))
            sub[over_mask] = cap_prob
            probs[idxs_arr] = sub
        return leftover

    if cap_prob < 1.0 and max_oversample_cap > 1.0:
        mode_excess: dict[str, float] = {"RC": 0.0, "HB": 0.0, "LN": 0.0}
        # Pass 1: same-bin waterfill
        for (mode, _bname), idxs in bin_members.items():
            rem = _waterfill_subset(np.asarray(idxs, dtype=np.int64), 0.0)
            mode_excess[mode] = mode_excess.get(mode, 0.0) + rem
        # Pass 2: same-mode waterfill
        global_excess = 0.0
        for mode in active_modes:
            m_idxs = np.asarray([i for i, m in enumerate(chart_mode) if m == mode], dtype=np.int64)
            global_excess += _waterfill_subset(m_idxs, mode_excess.get(mode, 0.0))
        # Pass 3: global fallback
        if global_excess > 1e-12:
            _waterfill_subset(np.arange(n, dtype=np.int64), global_excess)

    probs = np.maximum(probs, 1e-12)
    probs /= float(np.sum(probs))

    # Audit diagnostics & exact deficit calculation (how many more unique charts needed to uncap)
    mode_achieved = {"RC": 0.0, "HB": 0.0, "LN": 0.0}
    bin_counts: dict[str, int] = {}
    bin_achieved: dict[str, float] = {}
    bin_deficits: dict[str, int] = {}

    for i in range(n):
        mode_achieved[chart_mode[i]] += float(probs[i])
        b = chart_bin[i]
        bin_counts[b] = bin_counts.get(b, 0) + 1
        bin_achieved[b] = bin_achieved.get(b, 0.0) + float(probs[i])

    for mode in ("RC", "HB", "LN"):
        for b_name, _, _, b_w in bins_by_mode[mode]:
            t_glob = m_targets.get(mode, 0.0) * b_w
            bin_target_global.setdefault(b_name, t_glob)
            cur_cnt = bin_counts.get(b_name, 0)
            # Minimum unique charts required so average chart in this bin does not exceed cap
            min_needed = int(np.ceil(t_glob * float(n) / max(1.0, float(max_oversample_cap))))
            bin_deficits[b_name] = max(0, min_needed - cur_cnt)

    ratios = probs * float(n)
    capped_cnt = int(np.sum(ratios >= (max_oversample_cap - 1e-3))) if max_oversample_cap > 0 else 0

    summary = SamplerAuditSummary(
        num_charts=n,
        mode_counts=mode_counts,
        mode_achieved_probs={k: round(v, 5) for k, v in mode_achieved.items()},
        mode_target_probs={k: round(v, 5) for k, v in m_targets.items()},
        bin_counts=bin_counts,
        bin_achieved_probs={k: round(v, 5) for k, v in bin_achieved.items()},
        bin_target_probs={k: round(v, 5) for k, v in bin_target_global.items()},
        bin_deficits=bin_deficits,
        max_oversample_ratio=round(float(np.max(ratios)), 4),
        p95_oversample_ratio=round(float(np.percentile(ratios, 95)), 4),
        capped_chart_count=capped_cnt,
    )
    return probs, summary


class InvertedUModeDanSampler(Sampler[int]):
    """PyTorch Weighted Sampler realizing RC 45% : HB 45% : LN 10% inverted-U dual-Dan curriculum."""

    def __init__(
        self,
        records: Sequence[Mapping[str, Any]],
        num_samples: int | None = None,
        *,
        mode_targets: Mapping[str, float] | None = None,
        core_multiplier: float = 2.0,
        max_oversample_cap: float = 3.5,
        seed: int = 42,
    ) -> None:
        self.probs, self.audit = compute_v3_sampling_weights(
            records,
            mode_targets=mode_targets,
            core_multiplier=core_multiplier,
            max_oversample_cap=max_oversample_cap,
        )
        self.num_samples = int(num_samples) if num_samples is not None else len(records)
        self.seed = int(seed)
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __len__(self) -> int:
        return self.num_samples

    def __iter__(self) -> Iterator[int]:
        gen = torch.Generator()
        gen.manual_seed(self.seed + self._epoch * 1009)
        self._epoch += 1
        weights = torch.from_numpy(self.probs).to(torch.float64)
        idx = torch.multinomial(weights, self.num_samples, replacement=True, generator=gen)
        return iter(idx.tolist())


class WindowedLengthBucketBatchSampler(Sampler[list[int]]):
    """Windowed length-bucketing batch wrapper preserving InvertedUModeDanSampler probabilities.

    Draws indices from `sampler`, groups them into windows of `window_size` items,
    sorts each window by chart length (with multiplicative jitter `noise_ratio`) into
    compact batches of `batch_size`, and shuffles batch order per epoch. Eliminates
    the 2-3x random padding explosion on 360s/7500-event charts without distorting
    the target RC 45% : HB 45% : LN 10% Mode x Dan sampling distribution.
    """

    def __init__(
        self,
        sampler: Sampler[int],
        lengths: Sequence[int | float],
        batch_size: int,
        *,
        window_size: int = 256,
        noise_ratio: float = 0.12,
        drop_last: bool = False,
        seed: int = 42,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        self.sampler = sampler
        self.lengths = [max(1.0, float(x)) for x in lengths]
        self.batch_size = int(batch_size)
        self.window_size = max(self.batch_size, int(window_size))
        self.noise_ratio = max(0.0, min(0.5, float(noise_ratio)))
        self.drop_last = bool(drop_last)
        self.seed = int(seed)
        self._epoch = 0

    @classmethod
    def from_dataset(
        cls,
        sampler: Sampler[int],
        dataset: Any,
        batch_size: int,
        *,
        window_size: int = 256,
        noise_ratio: float = 0.12,
        drop_last: bool = False,
        seed: int = 42,
    ) -> WindowedLengthBucketBatchSampler:
        if isinstance(dataset, Subset) and hasattr(dataset.dataset, "entries"):
            entries = [dataset.dataset.entries[i] for i in dataset.indices]
        elif hasattr(dataset, "entries"):
            entries = dataset.entries
        else:
            entries = None

        if entries is not None:
            # Joint frame + event proxy keeps both encoder frame padding and decoder CfC event padding tight
            lengths = [
                max(1.0, float(e.get("num_frames") or 0.0) + 4.0 * float(e.get("num_events") or 0.0))
                for e in entries
            ]
        else:
            lengths = [1.0] * len(dataset)

        return cls(
            sampler=sampler,
            lengths=lengths,
            batch_size=batch_size,
            window_size=window_size,
            noise_ratio=noise_ratio,
            drop_last=drop_last,
            seed=seed,
        )

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)
        if hasattr(self.sampler, "set_epoch"):
            self.sampler.set_epoch(epoch)

    def __len__(self) -> int:
        n = len(self.sampler)
        if n == 0:
            return 0
        if self.drop_last:
            return n // self.batch_size
        return (n + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[list[int]]:
        sampled = list(self.sampler)
        n = len(sampled)
        if n == 0:
            return
        rng = random.Random(self.seed + self._epoch * 9973)
        self._epoch += 1

        n_len = len(self.lengths)
        win_n = max(self.batch_size, (self.window_size // self.batch_size) * self.batch_size)
        batches: list[list[int]] = []

        for w_start in range(0, n, win_n):
            chunk = sampled[w_start : w_start + win_n]
            if self.noise_ratio > 0.0:
                chunk.sort(
                    key=lambda idx: (
                        (self.lengths[idx] if 0 <= idx < n_len else 1.0)
                        * rng.uniform(1.0 - self.noise_ratio, 1.0 + self.noise_ratio)
                    )
                )
            else:
                chunk.sort(key=lambda idx: self.lengths[idx] if 0 <= idx < n_len else 1.0)

            for pos in range(0, len(chunk), self.batch_size):
                batch = chunk[pos : pos + self.batch_size]
                if self.drop_last and len(batch) < self.batch_size:
                    continue
                batches.append(batch)

        rng.shuffle(batches)
        yield from batches
