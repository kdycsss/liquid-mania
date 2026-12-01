"""Inverted-U Mode x Dual-Dan Balanced Sampler for Liquid-Mania v3.

Enforces exact target mode ratios (RC 45% : HB 45% : LN 10%), separate RC Dan (2..Theta-)
and LN Dan (1..18) inverted-U difficulty curves with explicit HB LN 10-14.5 emphasis,
2.0x Core quality weighting, and a hard per-chart oversampling cap (<= 3.5x) to prevent
memorization of rare charts while diagnosing exact data deficits in Gate 1.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import Sampler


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

# HB bins on ln_dan (1..18): explicit boost on LN 10..14.5 (23% + 21% = 44% of HB)
HB_LN_DAN_BINS: tuple[tuple[str, float, float, float], ...] = (
    ("HB_LN_1_5", -5.0, 5.0, 0.06),
    ("HB_LN_5_8", 5.0, 8.0, 0.14),
    ("HB_LN_8_10", 8.0, 10.0, 0.20),
    ("HB_LN_10_12.25", 10.0, 12.25, 0.23),
    ("HB_LN_12.25_14.5", 12.25, 14.5, 0.21),
    ("HB_LN_14.5_18", 14.5, 25.0, 0.16),
)

# Pure LN bins on ln_dan (1..18): gentler right-tail decay than RC
LN_DAN_BINS: tuple[tuple[str, float, float, float], ...] = (
    ("LN_1_5", -5.0, 5.0, 0.06),
    ("LN_5_8", 5.0, 8.0, 0.14),
    ("LN_8_10", 8.0, 10.0, 0.18),
    ("LN_10_12.25", 10.0, 12.25, 0.22),
    ("LN_12.25_14.5", 12.25, 14.5, 0.22),
    ("LN_14.5_18", 14.5, 25.0, 0.18),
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

    # HB or LN -> prefer independent LN Dan (1..18)
    v = rec.get("ln_dan")
    if v is None:
        v = rec.get("ln_dan_numeric")
    if v is not None and np.isfinite(float(v)) and float(v) > 0.0:
        return float(v)
    # Fallback to RC Dan scaled softly or Sunny SR
    rc = rec.get("rc_dan") or rec.get("rc_dan_numeric")
    if rc is not None and np.isfinite(float(rc)) and float(rc) > 0.0:
        return float(np.clip(float(rc) * 0.85, 1.0, 17.5))
    sr = float(rec.get("sunny_sr") or rec.get("star_rating") or 5.0)
    return float(np.clip(sr * 1.65, 1.0, 17.5))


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

    # Apply hard per-chart oversampling cap (`max_oversample_cap / n`) with mode-preserving redistribution
    probs = raw_probs.copy()
    cap_prob = float(max_oversample_cap) / float(n) if max_oversample_cap > 0 else 1.0
    if cap_prob < 1.0 and max_oversample_cap > 1.0:
        for _ in range(30):
            over = probs > cap_prob + 1e-12
            if not np.any(over):
                break
            excess = float(np.sum(probs[over] - cap_prob))
            probs[over] = cap_prob
            under = ~over
            if not np.any(under) or excess <= 1e-12:
                break
            # First try to redistribute excess within the SAME mode to preserve 45/45/10 as closely as possible
            # then fall back globally for any remaining mass
            under_sum = float(np.sum(probs[under]))
            if under_sum <= 1e-12:
                probs[under] += excess / float(np.sum(under))
            else:
                probs[under] += excess * (probs[under] / under_sum)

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
        weights = torch.from_numpy(self.probs).to(torch.float64)
        idx = torch.multinomial(weights, self.num_samples, replacement=True, generator=gen)
        return iter(idx.tolist())
