"""Streaming chunked long-audio / nonstop-mix generator and active-gap healer for Liquid-Mania v4.

Handles multi-track, variable-BPM, long-duration (>7 min / 1h+) audio without degrading A3_D1's
native 10.0 ms frame resolution (m_max_a3 = 42,000) or exploding VRAM:
- Bit-exact sequential ffmpeg -> numpy.memmap decoding off C: (zero MP3 seek drift).
- 10 Hz energy-trough dynamic segmentation (~90 s segments aligned to track crossfades).
- Per-segment ArrowVortex multi-redline tracking + D1 4-stem CPU offload (< 1.2 GiB peak VRAM).
- Unified Active-Music Gap Healing: automatically heals BOTH tail premature <EOS> cutoffs AND
  leading/internal <SKIP_BREAK> holes while strictly respecting genuine silent breaks, reusing
  each segment's already-separated 5-channel audio (zero extra Demucs cost).
- Standalone surgical ``heal_active_gaps_in_osu()`` healer for existing .osu charts.

Strict isolation: zero liquid_mania.inference, ncps, beat_this, or torchaudio imports.
"""

from __future__ import annotations

import argparse
import contextlib
from dataclasses import dataclass
import gc
import json
import math
from pathlib import Path
import shutil
import subprocess
import threading
import time
from typing import Any, Callable, Literal, Sequence
import zipfile

import numpy as np
import torch

from liquid_mania.v4.audio_ssm import compute_audio_ssm, extract_shared_100hz_features
from liquid_mania.v4.dataset.audio_loader import separate_stereo_44k1_to_4stems_48k
from liquid_mania.v4.dataset.osu_lossless import (
    LosslessNote,
    LosslessOsuChart,
    LosslessTimingPoint,
    compute_has_nontrivial_hitsounds,
    parse_osu_lossless,
    serialize_osu_lossless,
)
from liquid_mania.v4.dataset.schema import STYLE_MAJORS, STYLE_SUBTYPES_BY_MAJOR
from liquid_mania.v4.eval.audio_salience import compute_audio_salience
from liquid_mania.v4.eval.diagnostics import (
    _compute_mechanical_loop_bars,
    _group_rows_2ms,
    compute_offline_diagnostics,
    is_rosu_pp_available,
)
from liquid_mania.v4.eval.schema import EvalChart
from liquid_mania.v4.inference.service import configure_runtime_dirs
from liquid_mania.v4.model.liquid_v4_net import (
    LiquidManiaV4Net,
    V4GeneratedChart,
    V4GenerationRequest,
)
from liquid_mania.v4.structure import (
    DEFAULT_FRAME_RATE_HZ,
    STRUCTURE_LABEL_TO_IDX,
    STRUCTURE_LABELS,
    StructureFeatures,
    StructureSegment,
)
from liquid_mania.v4.timing.arrowvortex import ArrowVortexTimingEngine
from liquid_mania.v4.timing.interface import BeatGrid, RedLine

CANONICAL_SR: int = 48000
STEREO_SR: int = 44100


@dataclass(frozen=True)
class LongMixConfig:
    """Validated configuration for streaming chunked long-audio generation & gap healing."""

    target_seg_sec: float = 90.0
    trough_search_half_sec: float = 15.0
    min_tail_sec: float = 30.0
    pad_sec: float = 16.0
    cont_pre_pad_sec: float = 12.0
    min_heal_gap_ms: float = 2500.0
    active_rms_db_floor: float = -30.0
    max_heal_passes_per_seg: int = 4
    min_lane_gap_ms: float = 25.0
    diff_token: str = "dan:zeta"
    style_tags: tuple[str, ...] = ("chordjack",)
    negative_style_tags: tuple[str, ...] = ("stream",)
    style_major: str | None = None
    style_subtype: str | None = None
    style_tech: bool = False
    cfg_scale: float = 1.15
    temperature: float = 0.92
    top_p: float = 0.92
    rc_ln_mode: Literal["deco_ln_only", "pure_rice"] = "deco_ln_only"
    bpm_range: tuple[float, float] = (120.0, 280.0)
    max_steps_per_seg: int = 6000
    seed: int = 8800
    max_fast_jack_streak: int | None = 3
    fast_jack_dt_ms: float = 95.0
    max_rerolls: int = 2
    enable_tempo_phase_split: bool = True

    def __post_init__(self) -> None:
        if self.target_seg_sec < 20.0 or self.target_seg_sec > 300.0:
            raise ValueError(f"target_seg_sec must be in [20, 300], got {self.target_seg_sec}")
        if self.trough_search_half_sec < 0.0:
            raise ValueError("trough_search_half_sec must be >= 0")
        if self.pad_sec < 0.0:
            raise ValueError("pad_sec must be >= 0")
        if self.min_heal_gap_ms < 1500.0:
            raise ValueError("min_heal_gap_ms must be >= 1500.0")
        if self.rc_ln_mode not in ("deco_ln_only", "pure_rice"):
            raise ValueError(f"Unsupported rc_ln_mode={self.rc_ln_mode!r}")
        lo, hi = self.bpm_range
        if not (40.0 <= lo < hi <= 400.0):
            raise ValueError(f"Invalid bpm_range={self.bpm_range!r}")
        if self.max_fast_jack_streak is not None and int(self.max_fast_jack_streak) < 1:
            raise ValueError(
                f"max_fast_jack_streak must be >= 1 or None, got {self.max_fast_jack_streak}"
            )
        if float(self.fast_jack_dt_ms) <= 0.0:
            raise ValueError(f"fast_jack_dt_ms must be > 0, got {self.fast_jack_dt_ms}")
        if int(self.max_rerolls) < 0:
            raise ValueError(f"max_rerolls must be >= 0, got {self.max_rerolls}")
        if self.style_major is not None and self.style_major not in STYLE_MAJORS:
            raise ValueError(f"Unknown style_major={self.style_major!r}; expected one of {STYLE_MAJORS}")
        if self.style_subtype is not None:
            if self.style_major is None:
                raise ValueError("style_subtype requires style_major to be set")
            if self.style_subtype not in STYLE_SUBTYPES_BY_MAJOR[self.style_major]:
                raise ValueError(
                    f"Unknown style_subtype={self.style_subtype!r} for major={self.style_major!r}"
                )


def _query_nvidia_smi() -> tuple[int | None, int | None, int | None]:
    """Return (memory_used_mib, gpu_util_pct, temp_c) via nvidia-smi if available."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=2.0,
        ).strip()
        parts = [int(round(float(x.strip()))) for x in out.splitlines()[0].split(",")]
        return parts[0], parts[1], parts[2]
    except Exception:
        return None, None, None


class _GpuMonitor:
    def __init__(self, interval_s: float = 0.15) -> None:
        self.interval_s = interval_s
        self.peak_mib = 0
        self.peak_temp = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            mem, _, temp = _query_nvidia_smi()
            if mem is not None and mem > self.peak_mib:
                self.peak_mib = mem
            if temp is not None and temp > self.peak_temp:
                self.peak_temp = temp
            time.sleep(self.interval_s)

    def start(self) -> None:
        mem, _, temp = _query_nvidia_smi()
        if mem is not None:
            self.peak_mib = mem
        if temp is not None:
            self.peak_temp = temp
        self._thread.start()

    def stop(self) -> tuple[int, int]:
        self._stop.set()
        self._thread.join(timeout=2.0)
        return self.peak_mib, self.peak_temp


def _fmt_mmss(sec: float) -> str:
    s = int(round(max(0.0, sec)))
    return f"{s // 60:02d}:{s % 60:02d}"


def compute_10hz_rms_db(
    mono_waveform: np.ndarray,
    *,
    sample_rate: int = CANONICAL_SR,
) -> np.ndarray:
    """Compute a chunked 10 Hz (100 ms/frame) RMS dBFS envelope safely on memmaps or arrays."""
    hop = max(1, int(round(sample_rate / 10.0)))
    n_samples = int(len(mono_waveform))
    n_frames = n_samples // hop
    if n_frames <= 0:
        return np.zeros(0, dtype=np.float32)
    rms_db = np.empty(n_frames, dtype=np.float32)
    block = 3000  # 300 s per block
    for f0 in range(0, n_frames, block):
        f1 = min(n_frames, f0 + block)
        arr = np.asarray(mono_waveform[f0 * hop : f1 * hop], dtype=np.float32).reshape(f1 - f0, hop)
        rms = np.sqrt(np.mean(arr * arr, axis=1) + 1e-12)
        rms_db[f0:f1] = 20.0 * np.log10(np.maximum(rms, 1e-6))
    return rms_db


def plan_trough_segments(
    rms_db_10hz: np.ndarray,
    total_dur_sec: float,
    *,
    target_seg_sec: float = 90.0,
    search_half_sec: float = 15.0,
    min_tail_sec: float = 30.0,
) -> list[tuple[int, float, float]]:
    """Snap ~target_seg_sec cut boundaries onto local energy troughs (1.5 s smoothed RMS)."""
    n_frames = int(rms_db_10hz.size)
    if n_frames > 0:
        k = min(15, max(1, n_frames))
        kernel = np.ones(k, dtype=np.float32) / float(k)
        smooth_db = np.convolve(rms_db_10hz, kernel, mode="same")
    else:
        smooth_db = rms_db_10hz

    cuts = [0.0]
    cur = 0.0
    while cur + target_seg_sec + min_tail_sec < total_dur_sec:
        lo_s = max(cur + 10.0, cur + target_seg_sec - search_half_sec)
        hi_s = min(total_dur_sec - min_tail_sec, cur + target_seg_sec + search_half_sec)
        i0 = max(0, int(round(lo_s * 10.0)))
        i1 = min(n_frames, int(round(hi_s * 10.0)))
        if i1 > i0:
            best_i = i0 + int(np.argmin(smooth_db[i0:i1]))
            nxt = float(best_i) / 10.0
        else:
            nxt = cur + target_seg_sec
        if nxt <= cur + 5.0:
            nxt = min(total_dur_sec, cur + target_seg_sec)
        cuts.append(nxt)
        cur = nxt
    cuts.append(float(total_dur_sec))
    return [(i, cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1)]


_LABEL_TRANSITION_BONUS: dict[tuple[str, str], float] = {
    ("outro", "intro"): 3.2,
    ("outro", "verse"): 2.6,
    ("outro", "inst"): 2.2,
    ("chorus", "verse"): 2.3,
    ("chorus", "intro"): 2.2,
    ("chorus", "outro"): 1.8,
    ("chorus", "bridge"): 1.7,
    ("inst", "verse"): 2.1,
    ("inst", "intro"): 2.0,
    ("bridge", "verse"): 1.6,
    ("pre-chorus", "chorus"): -3.5,
    ("verse", "pre-chorus"): -1.2,
}


def _transition_cut_bonus(prev_label: str, next_label: str) -> float:
    if prev_label == "silence" or next_label == "silence":
        return 2.9
    return float(_LABEL_TRANSITION_BONUS.get((prev_label, next_label), 0.3))


def load_structure_features_from_path(path: Path | str) -> StructureFeatures:
    """Load StructureFeatures from a v4.3 .npz cache or reconstruct from a SongFormer .json file."""
    p = Path(path)
    if p.suffix.lower() == ".npz":
        return StructureFeatures.load_npz(p)
    data = json.loads(p.read_text(encoding="utf-8"))
    segs_raw = data.get("segments", []) if isinstance(data, dict) else data
    segs: list[StructureSegment] = []
    max_end = 0.0
    if isinstance(segs_raw, list):
        for s in segs_raw:
            if not isinstance(s, dict) or "start" not in s or "end" not in s:
                continue
            st = float(s["start"])
            en = float(s["end"])
            if en > st:
                segs.append(StructureSegment(start_sec=st, end_sec=en, label=str(s.get("label", "inst"))))
                max_end = max(max_end, en)
    dur_s = float(data.get("duration_sec", max_end)) if isinstance(data, dict) else max_end
    dur_s = max(dur_s, max_end, 1.0)
    fps = DEFAULT_FRAME_RATE_HZ
    n_f = max(1, int(math.ceil(dur_s * fps)))
    probs = np.zeros((n_f, len(STRUCTURE_LABELS)), dtype=np.float32)
    bprob = np.zeros((n_f,), dtype=np.float32)
    t_f = np.arange(n_f, dtype=np.float64) / fps
    for idx, seg in enumerate(segs):
        c = STRUCTURE_LABEL_TO_IDX.get(seg.label, STRUCTURE_LABEL_TO_IDX["inst"])
        m = (t_f >= seg.start_sec) & (t_f < seg.end_sec)
        probs[m, c] = 1.0
        if idx > 0:
            bi = int(np.clip(round(seg.start_sec * fps), 0, n_f - 1))
            bprob[bi] = 0.85
    row_s = probs.sum(axis=1, keepdims=True)
    empty_r = (row_s[:, 0] <= 0.0)
    if np.any(empty_r):
        probs[empty_r, STRUCTURE_LABEL_TO_IDX["inst"]] = 1.0
    return StructureFeatures(
        duration_sec=dur_s,
        frame_rate_hz=fps,
        section_probs=probs,
        boundary_prob=bprob,
        segments=tuple(segs),
    )


def plan_label_aware_segments(
    structure: StructureFeatures,
    rms_db_10hz: np.ndarray,
    total_dur_sec: float,
    *,
    target_seg_sec: float = 90.0,
    search_half_sec: float = 20.0,
    min_tail_sec: float = 30.0,
) -> list[tuple[int, float, float]]:
    """Label-aware Long-Mix segmentation preferring outro->intro / chorus->verse & avoiding pre-chorus->chorus."""
    segs = structure.segments
    if len(segs) < 2:
        return plan_trough_segments(
            rms_db_10hz,
            total_dur_sec,
            target_seg_sec=target_seg_sec,
            search_half_sec=search_half_sec,
            min_tail_sec=min_tail_sec,
        )

    transitions: list[tuple[float, float]] = []
    for i in range(1, len(segs)):
        t_bnd = float(segs[i].start_sec)
        if 1.0 < t_bnd < float(total_dur_sec) - 1.0:
            bonus = _transition_cut_bonus(segs[i - 1].label, segs[i].label)
            transitions.append((t_bnd, bonus))
    if not transitions:
        return plan_trough_segments(
            rms_db_10hz,
            total_dur_sec,
            target_seg_sec=target_seg_sec,
            search_half_sec=search_half_sec,
            min_tail_sec=min_tail_sec,
        )

    n_frames = int(rms_db_10hz.size)
    if n_frames > 0:
        k = min(15, max(1, n_frames))
        smooth_db = np.convolve(rms_db_10hz, np.ones(k, dtype=np.float32) / float(k), mode="same")
    else:
        smooth_db = rms_db_10hz

    cuts = [0.0]
    cur = 0.0
    while cur + target_seg_sec + min_tail_sec < total_dur_sec:
        lo_s = max(cur + 10.0, cur + target_seg_sec - search_half_sec)
        hi_s = min(total_dur_sec - min_tail_sec, cur + target_seg_sec + search_half_sec)
        in_win = [(t_b, bns) for (t_b, bns) in transitions if lo_s <= t_b <= hi_s]
        target_t = cur + target_seg_sec
        if in_win:
            # Prefer high-bonus musical transitions close to target_t; fall back to RMS trough if all strongly penalized
            best_t, best_score = max(
                ((t_b, bns - 0.08 * abs(t_b - target_t)) for t_b, bns in in_win),
                key=lambda x: x[1],
            )
            if best_score > -2.0:
                nxt = best_t
            else:
                i0 = max(0, int(round(lo_s * 10.0)))
                i1 = min(n_frames, int(round(hi_s * 10.0)))
                nxt = float(i0 + int(np.argmin(smooth_db[i0:i1]))) / 10.0 if i1 > i0 else target_t
        else:
            i0 = max(0, int(round(lo_s * 10.0)))
            i1 = min(n_frames, int(round(hi_s * 10.0)))
            nxt = float(i0 + int(np.argmin(smooth_db[i0:i1]))) / 10.0 if i1 > i0 else target_t
        if nxt <= cur + 5.0:
            nxt = min(total_dur_sec, target_t)
        cuts.append(nxt)
        cur = nxt
    cuts.append(float(total_dur_sec))
    return [(i, cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1)]


def load_structure_boundaries_from_json(path: Path | str) -> list[float]:
    """Load sorted internal section boundary timestamps (seconds) from a SongFormer/structure JSON file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    segs = data.get("segments", []) if isinstance(data, dict) else data
    if not isinstance(segs, list) or not segs:
        return []
    ends = [float(s["end"]) for s in segs if isinstance(s, dict) and "end" in s]
    starts = [float(s["start"]) for s in segs if isinstance(s, dict) and "start" in s]
    max_end = max(ends) if ends else (max(starts) if starts else 0.0)
    raw = sorted(t for t in (starts + ends) if 1.0 < t < max_end - 1.0)
    deduped: list[float] = []
    for t in raw:
        if not deduped or t - deduped[-1] > 0.25:
            deduped.append(round(t, 3))
    return deduped


def plan_structure_segments(
    boundaries_sec: Sequence[float],
    rms_db_10hz: np.ndarray,
    total_dur_sec: float,
    *,
    target_seg_sec: float = 90.0,
    search_half_sec: float = 20.0,
    min_tail_sec: float = 30.0,
) -> list[tuple[int, float, float]]:
    """Snap ~target_seg_sec cut boundaries onto musical section boundaries, falling back to RMS troughs."""
    clean_b = sorted(float(b) for b in boundaries_sec if 1.0 < float(b) < float(total_dur_sec) - 1.0)
    if not clean_b:
        return plan_trough_segments(
            rms_db_10hz,
            total_dur_sec,
            target_seg_sec=target_seg_sec,
            search_half_sec=search_half_sec,
            min_tail_sec=min_tail_sec,
        )

    n_frames = int(rms_db_10hz.size)
    if n_frames > 0:
        k = min(15, max(1, n_frames))
        kernel = np.ones(k, dtype=np.float32) / float(k)
        smooth_db = np.convolve(rms_db_10hz, kernel, mode="same")
    else:
        smooth_db = rms_db_10hz

    cuts = [0.0]
    cur = 0.0
    while cur + target_seg_sec + min_tail_sec < total_dur_sec:
        lo_s = max(cur + 10.0, cur + target_seg_sec - search_half_sec)
        hi_s = min(total_dur_sec - min_tail_sec, cur + target_seg_sec + search_half_sec)
        in_win = [b for b in clean_b if lo_s <= b <= hi_s]
        if in_win:
            target_t = cur + target_seg_sec
            nxt = min(in_win, key=lambda b: abs(b - target_t))
        else:
            i0 = max(0, int(round(lo_s * 10.0)))
            i1 = min(n_frames, int(round(hi_s * 10.0)))
            if i1 > i0:
                best_i = i0 + int(np.argmin(smooth_db[i0:i1]))
                nxt = float(best_i) / 10.0
            else:
                nxt = cur + target_seg_sec
        if nxt <= cur + 5.0:
            nxt = min(total_dur_sec, cur + target_seg_sec)
        cuts.append(nxt)
        cur = nxt
    cuts.append(float(total_dur_sec))
    return [(i, cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1)]


def _beat_phase_distance_ms(
    offset_a_ms: float,
    offset_b_ms: float,
    period_ms: float,
) -> float:
    """Return shortest circular phase distance in [0, period_ms / 2]."""
    if period_ms <= 0.0:
        return 0.0
    diff = (float(offset_b_ms) - float(offset_a_ms)) % float(period_ms)
    return float(min(diff, period_ms - diff))


def refine_segments_by_tempo_and_phase(
    segments: Sequence[tuple[int, float, float]],
    mono_waveform: np.ndarray,
    rms_db_10hz: np.ndarray,
    *,
    timing_engine: ArrowVortexTimingEngine,
    sample_rate: int = CANONICAL_SR,
    bpm_range: tuple[float, float] = (120.0, 280.0),
    min_split_seg_sec: float = 25.0,
    trough_search_half_sec: float = 12.0,
    bpm_jump_thresh: float = 2.5,
    low_conf_thresh: float = 0.26,
    conf_gain_thresh: float = 0.08,
    phase_jump_ms: float = 15.0,
    structure_boundaries_sec: Sequence[float] | None = None,
) -> list[tuple[int, float, float]]:
    """Split multi-track segments containing an internal BPM jump, low-conf hybrid tempo, or beat-phase jump."""
    n_samples = int(len(mono_waveform))
    n_frames = int(rms_db_10hz.size)
    if n_frames > 0:
        k = min(15, max(1, n_frames))
        kernel = np.ones(k, dtype=np.float32) / float(k)
        smooth_db = np.convolve(rms_db_10hz, kernel, mode="same")
    else:
        smooth_db = rms_db_10hz
    clean_struct_b = (
        sorted(float(b) for b in structure_boundaries_sec)
        if structure_boundaries_sec
        else []
    )

    refined: list[tuple[float, float]] = []
    for _, start_s, end_s in segments:
        dur_s = float(end_s) - float(start_s)
        if dur_s < 2.0 * float(min_split_seg_sec):
            refined.append((float(start_s), float(end_s)))
            continue

        mid_s = 0.5 * (float(start_s) + float(end_s))
        lo_s = max(float(start_s) + float(min_split_seg_sec), mid_s - float(trough_search_half_sec))
        hi_s = min(float(end_s) - float(min_split_seg_sec), mid_s + float(trough_search_half_sec))
        in_win_b = [b for b in clean_struct_b if lo_s <= b <= hi_s]
        if in_win_b:
            split_s = min(in_win_b, key=lambda b: abs(b - mid_s))
        else:
            i0 = max(0, int(round(lo_s * 10.0)))
            i1 = min(n_frames, int(round(hi_s * 10.0)))
            if i1 > i0:
                best_i = i0 + int(np.argmin(smooth_db[i0:i1]))
                split_s = float(best_i) / 10.0
            else:
                split_s = mid_s

        s0 = max(0, min(n_samples, int(round(float(start_s) * sample_rate))))
        sm = max(s0, min(n_samples, int(round(split_s * sample_rate))))
        s1 = max(sm, min(n_samples, int(round(float(end_s) * sample_rate))))
        if (sm - s0) < int(min_split_seg_sec * 0.8 * sample_rate) or (s1 - sm) < int(
            min_split_seg_sec * 0.8 * sample_rate
        ):
            refined.append((float(start_s), float(end_s)))
            continue

        wav_full = np.array(mono_waveform[s0:s1], dtype=np.float32, copy=True)
        wav_left = np.array(mono_waveform[s0:sm], dtype=np.float32, copy=True)
        wav_right = np.array(mono_waveform[sm:s1], dtype=np.float32, copy=True)

        res_full = timing_engine.analyze(wav_full, sample_rate=sample_rate, bpm_range=bpm_range)
        res_left = timing_engine.analyze(wav_left, sample_rate=sample_rate, bpm_range=bpm_range)
        res_right = timing_engine.analyze(wav_right, sample_rate=sample_rate, bpm_range=bpm_range)

        conf_f = float(res_full.confidence)
        bpm_l, off_l, conf_l = (
            float(res_left.primary_bpm),
            float(res_left.primary_offset_ms),
            float(res_left.confidence),
        )
        bpm_r, off_r, conf_r = (
            float(res_right.primary_bpm),
            float(res_right.primary_offset_ms),
            float(res_right.confidence),
        )
        bpm_diff = abs(bpm_l - bpm_r)
        is_octave = (abs(bpm_l - 2.0 * bpm_r) <= 4.0) or (abs(bpm_r - 2.0 * bpm_l) <= 4.0)

        split_bpm = (
            bpm_diff > float(bpm_jump_thresh)
            and max(conf_l, conf_r) >= 0.20
            and ((not is_octave) or conf_f < float(low_conf_thresh))
        )
        split_low_conf = (
            conf_f < float(low_conf_thresh)
            and max(conf_l, conf_r) > conf_f + float(conf_gain_thresh)
            and bpm_diff > 1.0
        )
        split_phase = False
        if bpm_diff <= 0.5 and conf_l >= 0.30 and conf_r >= 0.30:
            bpm_avg = 0.5 * (bpm_l + bpm_r)
            q_period_ms = (60000.0 / bpm_avg) / 4.0
            g_off_l = (s0 / float(sample_rate)) * 1000.0 + off_l
            g_off_r = (sm / float(sample_rate)) * 1000.0 + off_r
            phase_err_ms = _beat_phase_distance_ms(g_off_l, g_off_r, q_period_ms)
            tol_ms = min(float(phase_jump_ms), 0.22 * q_period_ms)
            if phase_err_ms > tol_ms:
                split_phase = True

        if split_bpm or split_low_conf or split_phase:
            refined.append((float(start_s), split_s))
            refined.append((split_s, float(end_s)))
        else:
            refined.append((float(start_s), float(end_s)))

    return [(i, a, b) for i, (a, b) in enumerate(refined)]


def find_next_active_ms(
    rms_db_10hz: np.ndarray,
    start_ms: float,
    end_ms: float,
    *,
    rms_db_floor: float = -34.0,
    tail_guard_ms: float = 1500.0,
) -> float | None:
    """Return earliest timestamp in [start_ms, end_ms - tail_guard_ms) above rms_db_floor."""
    i0 = max(0, int(math.floor(start_ms / 100.0)))
    i1 = min(int(rms_db_10hz.size), int(math.ceil((end_ms - tail_guard_ms) / 100.0)))
    if i1 <= i0:
        return None
    sub = rms_db_10hz[i0:i1]
    active = np.flatnonzero(sub > rms_db_floor)
    if active.size == 0:
        return None
    return float((i0 + int(active[0])) * 100.0)


def find_active_music_gaps(
    notes: Sequence[LosslessNote],
    rms_db_10hz: np.ndarray,
    *,
    core_start_ms: float,
    core_end_ms: float,
    min_gap_ms: float = 8000.0,
    rms_db_floor: float = -34.0,
    protected_spans_ms: Sequence[tuple[float, float]] = (),
) -> list[tuple[float, float]]:
    """Find uncharted intervals >= min_gap_ms containing sustained active music.

    Checks leading (<SKIP_BREAK>), internal, and trailing (premature <EOS>) intervals while
    ignoring genuine quiet breaks and protected spans (e.g. SongFormer ``silence`` / explicit REST).
    """
    if core_end_ms - core_start_ms < min_gap_ms:
        return []

    # Collect sorted note coverage spans (plus protected silence/REST spans) within [core_start_ms, core_end_ms]
    spans: list[tuple[float, float]] = []
    for n in notes:
        if n.end_time_ms < core_start_ms or n.start_time_ms > core_end_ms:
            continue
        spans.append((max(core_start_ms, float(n.start_time_ms)), min(core_end_ms, float(n.end_time_ms))))
    for p0, p1 in protected_spans_ms:
        if p1 <= core_start_ms or p0 >= core_end_ms or p1 <= p0:
            continue
        spans.append((max(core_start_ms, float(p0)), min(core_end_ms, float(p1))))
    spans.sort(key=lambda x: x[0])

    # Merge overlapping spans
    merged: list[tuple[float, float]] = []
    for s, e in spans:
        if not merged or s > merged[-1][1]:
            merged.append((s, e))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))

    # Candidate empty intervals: leading, internal, trailing
    candidates: list[tuple[float, float]] = []
    cursor = float(core_start_ms)
    for s, e in merged:
        if s - cursor >= min_gap_ms:
            candidates.append((cursor, s))
        cursor = max(cursor, e)
    if core_end_ms - cursor >= min_gap_ms:
        candidates.append((cursor, float(core_end_ms)))

    active_gaps: list[tuple[float, float]] = []
    # 500 ms (±2 frames at 10 Hz) morphological dilation bridges inter-beat valleys in
    # sparse percussion / click tracks while preserving genuine >= 0.6 s silent breaks
    # and isolating loud active runs inside mixed quiet+loud uncharted intervals.
    bridge_radius = 2
    for g_start, g_end in candidates:
        i0 = max(0, int(math.floor(g_start / 100.0)))
        i1 = min(int(rms_db_10hz.size), int(math.ceil(g_end / 100.0)))
        if i1 <= i0:
            continue
        sub = rms_db_10hz[i0:i1]
        raw_active = sub > rms_db_floor
        if not np.any(raw_active):
            continue
        n_sub = int(raw_active.size)
        dilated = raw_active.copy()
        for shift in range(1, bridge_radius + 1):
            if shift < n_sub:
                dilated[shift:] |= raw_active[:-shift]
                dilated[:-shift] |= raw_active[shift:]

        # Extract contiguous active runs and trim each back to exact raw active boundaries
        padded = np.empty(n_sub + 2, dtype=bool)
        padded[0] = False
        padded[1:-1] = dilated
        padded[-1] = False
        diff = np.diff(padded.astype(np.int8))
        run_starts = np.flatnonzero(diff == 1)
        run_ends = np.flatnonzero(diff == -1)
        for r0, r1 in zip(run_starts.tolist(), run_ends.tolist()):
            raw_in_run = np.flatnonzero(raw_active[r0:r1])
            if raw_in_run.size == 0:
                continue
            a_start_ms = max(g_start, float((i0 + r0 + int(raw_in_run[0])) * 100.0))
            a_end_ms = min(g_end, float((i0 + r0 + int(raw_in_run[-1]) + 1) * 100.0))
            if a_end_ms - a_start_ms >= min_gap_ms * 0.85:
                active_gaps.append((a_start_ms, a_end_ms))

    return active_gaps


def extract_window_notes_safe(
    chart: V4GeneratedChart,
    *,
    win_start_ms: float,
    keep_start_ms: float,
    keep_end_ms: float,
    bl_ms: float,
    prev_lane_end_ms: list[float],
    next_lane_start_ms: Sequence[float] | None = None,
    rc_ln_mode: Literal["deco_ln_only", "pure_rice"] = "deco_ln_only",
    min_lane_gap_ms: float = 25.0,
) -> list[LosslessNote]:
    """Convert raw V4GeneratedChart notes into integer-ms LosslessNote within [keep_start_ms, keep_end_ms).

    Guarantees 0 non-finite timestamps, 0 stub LNs (< 1.0 beat), 0 LNs in pure_rice, and
    strict same-lane non-overlap against both preceding and optional following boundary notes.
    """
    out: list[LosslessNote] = []
    min_ln_ms = float(bl_ms)
    n_raw = int(chart.note_start_ms.size)
    for i in range(n_raw):
        s_loc = float(chart.note_start_ms[i])
        e_loc = float(chart.note_end_ms[i])
        if not (math.isfinite(s_loc) and math.isfinite(e_loc)):
            continue
        s_glob = win_start_ms + s_loc
        e_glob = win_start_ms + max(e_loc, s_loc)
        if s_glob < keep_start_ms or s_glob >= keep_end_ms:
            continue
        lane = int(chart.lanes[i])
        if lane < 0 or lane > 3:
            continue
        hs = int(chart.hitsound[i])
        vol = int(chart.volume[i])
        s_int = float(round(s_glob))
        if s_int < prev_lane_end_ms[lane] + min_lane_gap_ms:
            continue
        max_allowed_end = keep_end_ms - 10.0
        if next_lane_start_ms is not None:
            next_s = float(next_lane_start_ms[lane])
            if s_int > next_s - min_lane_gap_ms:
                continue
            max_allowed_end = min(max_allowed_end, next_s - min_lane_gap_ms)

        is_ln = rc_ln_mode == "deco_ln_only" and (e_glob - s_glob) >= min_ln_ms - 0.5
        if is_ln:
            e_int = float(round(min(e_glob, max_allowed_end)))
            if (e_int - s_int) < min_ln_ms:
                e_int = s_int
                is_ln = False
        else:
            e_int = s_int

        prev_lane_end_ms[lane] = e_int
        out.append(
            LosslessNote(
                start_time_ms=s_int,
                end_time_ms=e_int,
                lane=lane,
                is_ln=is_ln,
                hitsound=hs,
                normal_set=1,
                addition_set=1,
                sample_index=0,
                volume=vol,
                filename=None,
            )
        )
    return out


def _rows_from_notes(notes: Sequence[LosslessNote]) -> list[tuple[float, int]]:
    """Group sorted notes within 2 ms into (timestamp_ms, 4-bit lane mask) rows."""
    if not notes:
        return []
    ordered = sorted(notes, key=lambda n: (n.start_time_ms, n.lane))
    rows: list[tuple[float, int]] = []
    cur_t = float(ordered[0].start_time_ms)
    cur_mask = 1 << int(ordered[0].lane)
    for n in ordered[1:]:
        if float(n.start_time_ms) - cur_t <= 2.0:
            cur_mask |= 1 << int(n.lane)
        else:
            rows.append((cur_t, cur_mask))
            cur_t = float(n.start_time_ms)
            cur_mask = 1 << int(n.lane)
    rows.append((cur_t, cur_mask))
    return rows


def compute_pattern_stats(notes: Sequence[LosslessNote]) -> dict[str, float]:
    """Compute chord-size distribution, consecutive jack ratio, median dt, and max gap."""
    rows = _rows_from_notes(notes)
    if not rows:
        return {
            "chord_1k_pct": 0.0,
            "chord_2k_pct": 0.0,
            "chord_3k_pct": 0.0,
            "chord_4k_pct": 0.0,
            "consec_jack_pct": 0.0,
            "p50_row_dt_ms": 0.0,
            "max_gap_ms": 0.0,
        }

    n_rows = len(rows)
    counts = [0, 0, 0, 0]
    for _, m in rows:
        k = bin(m).count("1")
        if 1 <= k <= 4:
            counts[k - 1] += 1
    dts = [rows[i + 1][0] - rows[i][0] for i in range(n_rows - 1)]
    jacks = sum(
        1
        for i in range(n_rows - 1)
        if (rows[i][1] & rows[i + 1][1]) != 0 and (rows[i + 1][0] - rows[i][0]) <= 220.0
    )
    return {
        "chord_1k_pct": round(100.0 * counts[0] / max(n_rows, 1), 1),
        "chord_2k_pct": round(100.0 * counts[1] / max(n_rows, 1), 1),
        "chord_3k_pct": round(100.0 * counts[2] / max(n_rows, 1), 1),
        "chord_4k_pct": round(100.0 * counts[3] / max(n_rows, 1), 1),
        "consec_jack_pct": round(100.0 * jacks / max(n_rows - 1, 1), 1),
        "p50_row_dt_ms": round(float(np.median(dts)), 1) if dts else 0.0,
        "max_gap_ms": round(float(max(dts)), 1) if dts else 0.0,
    }


_CANONICAL_DAN_TARGET_SR: dict[str, float] = {
    "1st": 2.4,
    "2nd": 2.8,
    "3rd": 3.2,
    "4th": 3.6,
    "5th": 4.0,
    "6th": 4.4,
    "7th": 4.8,
    "8th": 5.2,
    "9th": 5.5,
    "10th": 5.9,
    "alpha": 6.4,
    "beta": 6.9,
    "gamma": 7.5,
    "delta": 8.0,
    "epsilon": 8.5,
    "zeta": 9.1,
    "eta": 9.7,
    "tachyon": 10.4,
}


def _expected_target_sunny_sr(diff_token: str) -> float | None:
    tok = str(diff_token).strip().lower()
    if tok.startswith("sunny:"):
        try:
            val = float(tok.split(":", 1)[1])
            return val if math.isfinite(val) else None
        except ValueError:
            return None
    if tok.startswith("dan:"):
        return _CANONICAL_DAN_TARGET_SR.get(tok.split(":", 1)[1].strip())
    return None


@dataclass(frozen=True)
class SegmentQualityResult:
    """Deterministic segment quality gate verdict driving zero-Demucs adaptive rerolls."""

    penalty: float
    passed: bool
    reasons: tuple[str, ...]
    direction: Literal["ok", "push_harder", "soften_4k", "resample"]
    sunny_sr: float
    min_loud_window_nps: float | None
    max_drumless_4k_pct: float | None


def _compute_notes_sunny_sr(notes: Sequence[LosslessNote]) -> float:
    if not notes:
        return 0.0
    from liquid_mania.protocol.schema import ManiaNote
    from liquid_mania.protocol.sunny_rebirth import analyze_sunny_rebirth

    sunny_notes = [
        ManiaNote(lane=n.lane, start_time_ms=n.start_time_ms, end_time_ms=n.end_time_ms, is_ln=n.is_ln)
        for n in notes
    ]
    res = analyze_sunny_rebirth(sunny_notes, keycount=4, od=8.0, speed_rate=1.0, with_interlude=False)
    return round(float(res.star_rating), 2) if math.isfinite(res.star_rating) else 0.0


def _compute_fast_loop_bars(
    notes: Sequence[LosslessNote],
    beat_grid: BeatGrid,
    audio_ssm: Any,
    win_start_ms: float,
) -> int:
    if not notes or audio_ssm is None:
        return 0
    ordered = sorted(notes, key=lambda n: (n.start_time_ms, n.lane))
    local_starts = np.array([float(n.start_time_ms) - win_start_ms for n in ordered], dtype=np.float64)
    local_lanes = np.array([int(n.lane) for n in ordered], dtype=np.uint8)
    local_hs = np.zeros(local_starts.size, dtype=np.uint8)
    rows = _group_rows_2ms(local_starts, local_lanes, local_hs)
    return int(_compute_mechanical_loop_bars(rows, beat_grid, audio_ssm))


def evaluate_segment_quality(
    notes: Sequence[LosslessNote],
    *,
    rms_db_10hz: np.ndarray,
    core_start_ms: float,
    core_end_ms: float,
    diff_token: str,
    style_tags: Sequence[str] = (),
    style_major: str | None = None,
    style_subtype: str | None = None,
    structure: StructureFeatures | None = None,
    drums_db_10hz: np.ndarray | None = None,
    bass_db_10hz: np.ndarray | None = None,
    stem_start_ms: float = 0.0,
    loop_bars: int = 0,
) -> SegmentQualityResult:
    """Evaluate a generated segment across SR, loud-window NPS, style drift, drumless 4K spam, and loops.

    Respects SongFormer ``silence`` / ``intro`` / ``outro`` breaks when ``structure`` is provided so
    musical quiet intros/outros never trigger false rerolls.
    """
    def _is_break_window(w0_ms: float, w1_ms: float) -> bool:
        if structure is None or not structure.segments or w1_ms <= w0_ms:
            return False
        w0_s, w1_s = w0_ms / 1000.0, w1_ms / 1000.0
        brk_s = 0.0
        for seg in structure.segments:
            if seg.label in ("silence", "intro", "outro"):
                ov = min(w1_s, seg.end_sec) - max(w0_s, seg.start_sec)
                if ov > 0.0:
                    brk_s += ov
        return (brk_s / max(w1_s - w0_s, 1e-6)) >= 0.50
    n_rms = int(rms_db_10hz.size)
    c0 = max(0, int(math.floor(core_start_ms / 100.0)))
    c1 = min(n_rms, int(math.ceil(core_end_ms / 100.0)))
    seg_rms = rms_db_10hz[c0:c1] if c1 > c0 else np.zeros(0, dtype=np.float32)
    loud_frac = float(np.mean(seg_rms > -18.0)) if seg_rms.size > 0 else 0.0
    is_loud_seg = loud_frac >= 0.25

    target_sr = _expected_target_sunny_sr(diff_token)
    pstats = compute_pattern_stats(notes)
    rows = _rows_from_notes(notes)
    sunny_sr = _compute_notes_sunny_sr(notes)
    note_times = np.array([float(n.start_time_ms) for n in notes], dtype=np.float64)
    if note_times.size > 1:
        note_times.sort()
    row_times = np.array([r[0] for r in rows], dtype=np.float64)

    penalty = 0.0
    push_score = 0.0
    soften_score = 0.0
    reasons: list[str] = []

    # 1. Target difficulty under-shoot on loud segments (e.g. 6.3* collapse on dan:zeta)
    if is_loud_seg and target_sr is not None and sunny_sr < target_sr - 2.0:
        deficit = (target_sr - 2.0) - sunny_sr
        w = 2.0 + deficit * 1.5
        penalty += w
        push_score += w
        reasons.append("low_sunny_sr")

    # 2. Sliding 10s loud-window NPS collapse (catches 1/1-beat drops like 9.1 NPS inside -2 dBFS drop)
    #    When D1 drums stem is available, skip drumless vocal/synth interludes (drums_p50 <= -16 dBFS).
    min_loud_nps: float | None = None
    n_dr = int(drums_db_10hz.size) if drums_db_10hz is not None else 0
    if target_sr is not None and core_end_ms - core_start_ms >= 10000.0:
        nps_floor = max(4.0, (target_sr - 2.9) * 1.7)
        w0 = float(core_start_ms)
        while w0 + 10000.0 <= core_end_ms + 1.0:
            w1 = w0 + 10000.0
            i0 = max(0, int(math.floor(w0 / 100.0)))
            i1 = min(n_rms, int(math.ceil(w1 / 100.0)))
            if i1 - i0 >= 50 and float(np.median(rms_db_10hz[i0:i1])) > -12.0 and not _is_break_window(w0, w1):
                has_drums = True
                if drums_db_10hz is not None and n_dr > 0:
                    d0 = max(0, int(math.floor((w0 - stem_start_ms) / 100.0)))
                    d1 = min(n_dr, int(math.ceil((w1 - stem_start_ms) / 100.0)))
                    if d1 - d0 >= 50 and float(np.median(drums_db_10hz[d0:d1])) <= -16.0:
                        has_drums = False
                if has_drums:
                    n_lo = int(np.searchsorted(note_times, w0, side="left"))
                    n_hi = int(np.searchsorted(note_times, w1, side="left"))
                    w_nps = float(n_hi - n_lo) / 10.0
                    if min_loud_nps is None or w_nps < min_loud_nps:
                        min_loud_nps = round(w_nps, 2)
            w0 += 5000.0
        if min_loud_nps is not None and min_loud_nps < nps_floor:
            w = 2.5 + (nps_floor - min_loud_nps) * 0.25
            penalty += w
            push_score += w
            reasons.append("loud_window_nps_collapse")

    # 3. Chordjack style drift (chunk-level & sliding 15s drum-driven loud sub-windows)
    tags_lower = {str(t).strip().lower() for t in style_tags}
    want_chordjack = (
        (style_major == "jacks" and style_subtype in (None, "chordjacks"))
        or (style_major is None and ("chordjack" in tags_lower) and ("stream" not in tags_lower))
    )
    if is_loud_seg and want_chordjack and (target_sr is None or target_sr >= 6.0):
        if pstats["consec_jack_pct"] < 35.0:
            w = 2.0 + (35.0 - pstats["consec_jack_pct"]) * 0.05
            penalty += w
            push_score += w
            reasons.append("style_drift_low_jack")
        if pstats["chord_1k_pct"] > 48.0:
            w = 1.5 + (pstats["chord_1k_pct"] - 48.0) * 0.05
            penalty += w
            push_score += w
            reasons.append("style_drift_high_1k")

        worst_win_jack: float | None = None
        if core_end_ms - core_start_ms >= 15000.0 and rows:
            w0 = float(core_start_ms)
            while w0 + 15000.0 <= core_end_ms + 1.0:
                w1 = w0 + 15000.0
                i0 = max(0, int(math.floor(w0 / 100.0)))
                i1 = min(n_rms, int(math.ceil(w1 / 100.0)))
                if i1 - i0 >= 75 and float(np.median(rms_db_10hz[i0:i1])) > -12.0 and not _is_break_window(w0, w1):
                    has_drums = True
                    if drums_db_10hz is not None and n_dr > 0:
                        d0 = max(0, int(math.floor((w0 - stem_start_ms) / 100.0)))
                        d1 = min(n_dr, int(math.ceil((w1 - stem_start_ms) / 100.0)))
                        if d1 - d0 >= 75 and float(np.median(drums_db_10hz[d0:d1])) <= -16.0:
                            has_drums = False
                    if has_drums:
                        r_lo = int(np.searchsorted(row_times, w0, side="left"))
                        r_hi = int(np.searchsorted(row_times, w1, side="left"))
                        if r_hi - r_lo >= 30:
                            sub_rows = rows[r_lo:r_hi]
                            wj = sum(
                                1
                                for k in range(len(sub_rows) - 1)
                                if (sub_rows[k][1] & sub_rows[k + 1][1]) != 0
                                and (sub_rows[k + 1][0] - sub_rows[k][0]) <= 220.0
                            )
                            w_jack_pct = 100.0 * wj / max(len(sub_rows) - 1, 1)
                            if worst_win_jack is None or w_jack_pct < worst_win_jack:
                                worst_win_jack = w_jack_pct
                w0 += 5000.0
        if worst_win_jack is not None and worst_win_jack < 20.0:
            w = 1.8 + (20.0 - worst_win_jack) * 0.05
            penalty += w
            push_score += w
            reasons.append("window_style_drift_low_jack")

    # 4. Excessive 4K & Drumless/Bassless Interlude 4K spam (energy-inversion guard)
    if pstats["chord_4k_pct"] > 34.0:
        w = 2.0 + (pstats["chord_4k_pct"] - 34.0) * 0.1
        penalty += w
        soften_score += w
        reasons.append("excessive_4k")

    max_drumless_4k: float | None = None
    if (
        drums_db_10hz is not None
        and bass_db_10hz is not None
        and drums_db_10hz.size > 0
        and bass_db_10hz.size > 0
        and core_end_ms - core_start_ms >= 10000.0
        and rows
    ):
        n_st = min(int(drums_db_10hz.size), int(bass_db_10hz.size))
        w0 = float(core_start_ms)
        while w0 + 10000.0 <= core_end_ms + 1.0:
            w1 = w0 + 10000.0
            i0 = max(0, int(math.floor(w0 / 100.0)))
            i1 = min(n_rms, int(math.ceil(w1 / 100.0)))
            s0 = max(0, int(math.floor((w0 - stem_start_ms) / 100.0)))
            s1 = min(n_st, int(math.ceil((w1 - stem_start_ms) / 100.0)))
            if i1 - i0 >= 50 and s1 - s0 >= 50:
                mix_p50 = float(np.median(rms_db_10hz[i0:i1]))
                dr_p50 = float(np.median(drums_db_10hz[s0:s1]))
                ba_p50 = float(np.median(bass_db_10hz[s0:s1]))
                if mix_p50 > -16.0 and dr_p50 < -18.0 and ba_p50 < -22.0 and (dr_p50 - mix_p50) < -12.0:
                    r_lo = int(np.searchsorted(row_times, w0, side="left"))
                    r_hi = int(np.searchsorted(row_times, w1, side="left"))
                    if r_hi - r_lo >= 15:
                        n_4k = sum(1 for _, m in rows[r_lo:r_hi] if m == 0b1111)
                        w_4k_pct = round(100.0 * n_4k / float(r_hi - r_lo), 1)
                        if max_drumless_4k is None or w_4k_pct > max_drumless_4k:
                            max_drumless_4k = w_4k_pct
            w0 += 5000.0
        if max_drumless_4k is not None and max_drumless_4k > 22.0:
            w = 3.0 + (max_drumless_4k - 22.0) * 0.1
            penalty += w
            soften_score += w
            reasons.append("drumless_interlude_4k_spam")

    # 5. Mechanical loop guard
    if int(loop_bars) >= 3:
        w = 2.0 + float(int(loop_bars) - 2) * 0.8
        penalty += w
        reasons.append("mechanical_loop")

    if penalty <= 0.0:
        direction: Literal["ok", "push_harder", "soften_4k", "resample"] = "ok"
        passed = True
    else:
        passed = False
        if soften_score > push_score and soften_score > 0.0:
            direction = "soften_4k"
        elif push_score > 0.0:
            direction = "push_harder"
        else:
            direction = "resample"

    return SegmentQualityResult(
        penalty=round(penalty, 3),
        passed=passed,
        reasons=tuple(reasons),
        direction=direction,
        sunny_sr=sunny_sr,
        min_loud_window_nps=min_loud_nps,
        max_drumless_4k_pct=max_drumless_4k,
    )


def _adaptive_reroll_params(
    config: LongMixConfig,
    direction: Literal["ok", "push_harder", "soften_4k", "resample"],
    reroll_idx: int,
) -> tuple[float, tuple[str, ...], float]:
    """Return (cfg_scale, negative_style_tags, temperature) for reroll attempt >= 1."""
    if direction == "push_harder":
        if reroll_idx == 1:
            return (
                min(2.2, float(config.cfg_scale) + 0.35),
                (),
                max(0.75, float(config.temperature) - 0.05),
            )
        return (
            min(2.4, float(config.cfg_scale) + 0.65),
            tuple(config.negative_style_tags),
            max(0.70, float(config.temperature) - 0.10),
        )
    if direction == "soften_4k":
        if reroll_idx == 1:
            return (
                max(0.85, float(config.cfg_scale) - 0.25),
                (),
                max(0.72, float(config.temperature) - 0.10),
            )
        return (
            max(0.80, float(config.cfg_scale) - 0.40),
            (),
            max(0.68, float(config.temperature) - 0.15),
        )
    temp_delta = 0.04 if (reroll_idx % 2 == 1) else -0.04
    return (
        float(config.cfg_scale),
        tuple(config.negative_style_tags),
        min(1.05, max(0.70, float(config.temperature) + temp_delta)),
    )


def _compute_rosu_sr(osu_text: str) -> float | None:
    if not is_rosu_pp_available():
        return None
    import rosu_pp_py  # type: ignore[import-not-found]

    bm = rosu_pp_py.Beatmap(content=osu_text)
    attrs = rosu_pp_py.Difficulty().calculate(bm)
    val = float(attrs.stars)
    return round(val, 3) if math.isfinite(val) else None


def _decode_to_raw_memmaps(src: Path, work_root: Path, *, need_stereo: bool) -> tuple[Path, Path | None, int, int]:
    mono_raw = work_root / "mix_48k_mono.f32"
    stereo_raw = work_root / "stereo_44k1.f32" if need_stereo else None
    subprocess.run(
        [
            "ffmpeg", "-y", "-nostdin", "-vn", "-v", "error",
            "-i", str(src), "-ac", "1", "-ar", str(CANONICAL_SR), "-f", "f32le", str(mono_raw),
        ],
        check=True,
    )
    n_mono = mono_raw.stat().st_size // 4
    n_stereo_frames = 0
    if stereo_raw is not None:
        subprocess.run(
            [
                "ffmpeg", "-y", "-nostdin", "-vn", "-v", "error",
                "-i", str(src), "-ac", "2", "-ar", str(STEREO_SR), "-f", "f32le", str(stereo_raw),
            ],
            check=True,
        )
        n_stereo_frames = stereo_raw.stat().st_size // 8
    return mono_raw, stereo_raw, n_mono, n_stereo_frames


def _amp_context_for_device(device: torch.device) -> Any:
    if device.type == "cuda" and torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(device)
        dtype = torch.bfloat16 if major >= 8 else torch.float16
        return torch.autocast(device_type="cuda", dtype=dtype)
    return contextlib.nullcontext()


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Requested CUDA device {device!r} but CUDA is unavailable.")
    return dev


def _phase_anchored_grid(global_off_ms: float, bpm: float, win_start_ms: float) -> BeatGrid:
    bl_ms = 60000.0 / bpm
    rel_off = global_off_ms - win_start_ms
    while rel_off - bl_ms >= 0.0:
        rel_off -= bl_ms
    while rel_off < 0.0:
        rel_off += bl_ms
    return BeatGrid(red_lines=(RedLine(time_ms=rel_off, bpm=bpm, meter=4),))


def _count_same_lane_overlaps(notes: Sequence[LosslessNote]) -> int:
    ordered = sorted(notes, key=lambda n: (n.start_time_ms, n.lane, n.end_time_ms))
    last = [-1e9, -1e9, -1e9, -1e9]
    overlaps = 0
    for n in ordered:
        if n.start_time_ms <= last[n.lane]:
            overlaps += 1
        last[n.lane] = n.end_time_ms
    return overlaps


def generate_long_mix(
    *,
    audio_path: Path,
    out_dir: Path,
    work_dir: Path,
    torch_home: Path,
    config: LongMixConfig = LongMixConfig(),
    checkpoint_path: Path | None = None,
    model: Any = None,
    separate_fn: Callable[..., np.ndarray] | None = None,
    structure_boundaries_sec: Sequence[float] | None = None,
    structure: StructureFeatures | None = None,
    device: str = "auto",
    title: str | None = None,
    artist: str = "Various Artists",
    version: str | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Generate a complete multi-redline 4K chart for arbitrarily long audio with zero active gaps."""
    if model is None and checkpoint_path is None:
        raise ValueError("Either checkpoint_path or model must be provided")

    t_global_start = time.perf_counter()
    audio_path = Path(audio_path)
    out_dir = Path(out_dir)
    work_dir = Path(work_dir)
    torch_home = Path(torch_home)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    resolved_dev = _resolve_device(device)
    is_cuda = resolved_dev.type == "cuda"
    gpu_name = torch.cuda.get_device_name(resolved_dev) if is_cuda else "cpu"
    base_smi, _, base_temp = _query_nvidia_smi() if is_cuda else (0, 0, 0)
    base_smi = base_smi or 0

    owns_model = model is None
    if model is None:
        assert checkpoint_path is not None
        model = LiquidManiaV4Net.from_checkpoint(checkpoint_path, device="cpu", use_ema=True)
    if hasattr(model, "eval"):
        model.eval()
    model_cfg = getattr(model, "config", None)
    demucs_variant = getattr(model_cfg, "demucs_variant", "D0")
    need_d1 = demucs_variant == "D1"
    sep_callable = separate_fn or separate_stereo_44k1_to_4stems_48k

    mono_raw, stereo_raw, n_mono, n_stereo_frames = _decode_to_raw_memmaps(
        audio_path, work_dir, need_stereo=need_d1
    )
    total_dur_sec = float(n_mono) / float(CANONICAL_SR)
    mono_mm = np.memmap(mono_raw, dtype=np.float32, mode="r", shape=(n_mono,))
    stereo_mm = (
        np.memmap(stereo_raw, dtype=np.float32, mode="r", shape=(n_stereo_frames, 2))
        if (need_d1 and stereo_raw is not None)
        else None
    )

    rms_db_10hz = compute_10hz_rms_db(mono_mm, sample_rate=CANONICAL_SR)
    struct_bounds = list(structure_boundaries_sec) if structure_boundaries_sec else []
    if structure is not None and not struct_bounds and len(structure.segments) > 1:
        struct_bounds = [
            round(float(s.start_sec), 3)
            for s in structure.segments[1:]
            if 1.0 < float(s.start_sec) < total_dur_sec - 1.0
        ]
    if structure is not None and len(structure.segments) >= 2:
        raw_segments = plan_label_aware_segments(
            structure,
            rms_db_10hz,
            total_dur_sec,
            target_seg_sec=config.target_seg_sec,
            search_half_sec=max(float(config.trough_search_half_sec), 20.0),
            min_tail_sec=config.min_tail_sec,
        )
    elif struct_bounds:
        raw_segments = plan_structure_segments(
            struct_bounds,
            rms_db_10hz,
            total_dur_sec,
            target_seg_sec=config.target_seg_sec,
            search_half_sec=max(float(config.trough_search_half_sec), 20.0),
            min_tail_sec=config.min_tail_sec,
        )
    else:
        raw_segments = plan_trough_segments(
            rms_db_10hz,
            total_dur_sec,
            target_seg_sec=config.target_seg_sec,
            search_half_sec=config.trough_search_half_sec,
            min_tail_sec=config.min_tail_sec,
        )
    silence_spans_ms: tuple[tuple[float, float], ...] = tuple(
        (float(seg.start_sec) * 1000.0, float(seg.end_sec) * 1000.0)
        for seg in (structure.segments if structure is not None else ())
        if seg.label == "silence" and seg.end_sec > seg.start_sec
    )
    timing_engine = ArrowVortexTimingEngine()
    if config.enable_tempo_phase_split:
        segments = refine_segments_by_tempo_and_phase(
            raw_segments,
            mono_mm,
            rms_db_10hz,
            timing_engine=timing_engine,
            sample_rate=CANONICAL_SR,
            bpm_range=config.bpm_range,
            structure_boundaries_sec=(struct_bounds or None),
        )
    else:
        segments = raw_segments
    tempo_phase_splits = max(0, len(segments) - len(raw_segments))
    n_segs = len(segments)
    jsonl_path = out_dir / "monitor_chunks.jsonl"
    if jsonl_path.exists():
        jsonl_path.unlink()

    all_notes: list[LosslessNote] = []
    all_redlines: list[LosslessTimingPoint] = []
    chunk_records: list[dict[str, Any]] = []
    prev_lane_end_ms = [-1e9, -1e9, -1e9, -1e9]

    global_peak_alloc_mb = 0.0
    global_peak_res_mb = 0.0
    global_peak_smi_mib = base_smi
    global_peak_temp_c = base_temp or 0
    total_heal_passes = 0
    total_rerolls = 0
    prev_tail_info: tuple[V4GeneratedChart, float, float] | None = None

    try:
        for c_idx, core_start_s, core_end_s in segments:
            t_c0 = time.perf_counter()
            pad_start_s = max(0.0, core_start_s - config.pad_sec)
            pad_end_s = min(total_dur_sec, core_end_s + config.pad_sec)

            m0 = int(round(pad_start_s * CANONICAL_SR))
            m1 = min(n_mono, int(round(pad_end_s * CANONICAL_SR)))
            mc0 = int(round(core_start_s * CANONICAL_SR))
            mc1 = min(n_mono, int(round(core_end_s * CANONICAL_SR)))

            actual_pad_start_ms = (m0 / float(CANONICAL_SR)) * 1000.0
            actual_pad_end_ms = (m1 / float(CANONICAL_SR)) * 1000.0
            core_start_ms = (mc0 / float(CANONICAL_SR)) * 1000.0
            core_end_ms = (mc1 / float(CANONICAL_SR)) * 1000.0
            chunk_struct = (
                structure.slice_time(actual_pad_start_ms / 1000.0, actual_pad_end_ms / 1000.0)
                if structure is not None
                else None
            )

            mix_win = np.array(mono_mm[m0:m1], dtype=np.float32, copy=True)
            mix_core = np.array(mono_mm[mc0:mc1], dtype=np.float32, copy=True)

            # 1. Per-segment ArrowVortex timing
            t_tm0 = time.perf_counter()
            timing_res = timing_engine.analyze(mix_core, sample_rate=CANONICAL_SR, bpm_range=config.bpm_range)
            t_timing = time.perf_counter() - t_tm0

            bpm = float(timing_res.primary_bpm)
            bl_ms = 60000.0 / bpm
            global_off_ms = core_start_ms + float(timing_res.primary_offset_ms)
            while global_off_ms - bl_ms >= core_start_ms:
                global_off_ms -= bl_ms
            while global_off_ms < core_start_ms:
                global_off_ms += bl_ms

            win_grid = _phase_anchored_grid(global_off_ms, bpm, actual_pad_start_ms)
            all_redlines.append(
                LosslessTimingPoint(
                    tp_order=len(all_redlines),
                    time_ms=round(global_off_ms, 3),
                    beat_length_ms=bl_ms,
                    meter=4,
                    sample_set=1,
                    sample_index=0,
                    volume=100,
                    uninherited=True,
                    effects=0,
                )
            )

            if is_cuda:
                torch.cuda.reset_peak_memory_stats(resolved_dev)
                gmon = _GpuMonitor(0.12)
                gmon.start()
            else:
                gmon = None

            # 2. Optional D1 4-stem Demucs separation (once per segment, model stays off CUDA)
            t_dm0 = time.perf_counter()
            if need_d1 and stereo_mm is not None:
                s0 = int(round(pad_start_s * STEREO_SR))
                s1 = min(n_stereo_frames, int(round(pad_end_s * STEREO_SR)))
                stereo_win = np.ascontiguousarray(stereo_mm[s0:s1].T, dtype=np.float32)
                stems_4ch = sep_callable(
                    stereo_win,
                    target_len_48k=mix_win.shape[0],
                    device=str(resolved_dev),
                    torch_home=torch_home,
                    offload_to_cpu=True,
                )
                model_waveform = np.vstack([mix_win[None, :], stems_4ch]).astype(np.float32, copy=False)
                del stereo_win, stems_4ch
            else:
                model_waveform = mix_win
            t_demucs = time.perf_counter() - t_dm0

            # 3. Primary generation + Quality Gate / Zero-Demucs Adaptive Reroll + Active-Gap Healing
            t_gn0 = time.perf_counter()
            if hasattr(model, "to"):
                model.to(resolved_dev)
            spectral = extract_shared_100hz_features(mix_win, sample_rate=CANONICAL_SR)
            audio_ssm = compute_audio_ssm(
                mix_win, win_grid, sample_rate=CANONICAL_SR, spectral=spectral, structure=chunk_struct
            )
            if model_waveform.ndim == 2 and model_waveform.shape[0] >= 3:
                seg_drums_db: np.ndarray | None = compute_10hz_rms_db(model_waveform[1], sample_rate=CANONICAL_SR)
                seg_bass_db: np.ndarray | None = compute_10hz_rms_db(model_waveform[2], sample_rate=CANONICAL_SR)
            else:
                seg_drums_db = None
                seg_bass_db = None

            seg_prev_snapshot = list(prev_lane_end_ms)
            amp_ctx = _amp_context_for_device(resolved_dev)

            def _extract_with_seam_handoff(cand_chart: V4GeneratedChart) -> list[LosslessNote]:
                cand_notes = extract_window_notes_safe(
                    cand_chart,
                    win_start_ms=actual_pad_start_ms,
                    keep_start_ms=core_start_ms,
                    keep_end_ms=core_end_ms,
                    bl_ms=bl_ms,
                    prev_lane_end_ms=list(seg_prev_snapshot),
                    rc_ln_mode=config.rc_ln_mode,
                    min_lane_gap_ms=config.min_lane_gap_ms,
                )
                # Dynamic Seam Handoff: if Segment c_idx cold-started with leading <SKIP_BREAK>
                # past core_start_ms, smoothly carry Segment c_idx - 1's already-warmed trailing pad
                # notes right up to Segment c_idx's first emitted note (zero seam gap, zero extra GPU!).
                if prev_tail_info is not None:
                    prev_chart, prev_pad_start_ms, prev_bl_ms = prev_tail_info
                    first_cur_ms = cand_notes[0].start_time_ms if cand_notes else core_end_ms
                    if first_cur_ms > core_start_ms + 300.0:
                        handoff_end_ms = min(first_cur_ms, core_start_ms + config.pad_sec * 1000.0, core_end_ms)
                        seam_next_starts = [math.inf, math.inf, math.inf, math.inf]
                        for existing in cand_notes:
                            if existing.start_time_ms >= handoff_end_ms - 5.0:
                                seam_next_starts[existing.lane] = min(
                                    seam_next_starts[existing.lane], existing.start_time_ms
                                )
                        bridged = extract_window_notes_safe(
                            prev_chart,
                            win_start_ms=prev_pad_start_ms,
                            keep_start_ms=core_start_ms,
                            keep_end_ms=handoff_end_ms,
                            bl_ms=prev_bl_ms,
                            prev_lane_end_ms=list(seg_prev_snapshot),
                            next_lane_start_ms=seam_next_starts,
                            rc_ln_mode=config.rc_ln_mode,
                            min_lane_gap_ms=config.min_lane_gap_ms,
                        )
                        if bridged:
                            cand_notes = bridged + cand_notes
                            cand_notes.sort(key=lambda n: (n.start_time_ms, n.lane, n.end_time_ms))
                return cand_notes

            is_v43_mdl = getattr(model_cfg, "frontend_version", "v4.0") == "v4.3"
            gen_req = V4GenerationRequest(
                waveform=model_waveform,
                beat_grid=win_grid,
                diff_token=config.diff_token,
                rc_ln_mode=config.rc_ln_mode,
                style_tags=() if is_v43_mdl else config.style_tags,
                negative_style_tags=() if is_v43_mdl else config.negative_style_tags,
                style_major=config.style_major if is_v43_mdl else None,
                style_subtype=config.style_subtype if is_v43_mdl else None,
                style_tech=bool(config.style_tech) if is_v43_mdl else False,
                structure=chunk_struct if is_v43_mdl else None,
                cfg_scale=config.cfg_scale,
                temperature=config.temperature,
                top_p=config.top_p,
                seed=config.seed + c_idx,
                audio_ssm=audio_ssm,
                max_fast_jack_streak=config.max_fast_jack_streak,
                fast_jack_dt_ms=config.fast_jack_dt_ms,
            )
            with torch.inference_mode(), amp_ctx:
                chart = model.generate(gen_req, max_steps=config.max_steps_per_seg)
            seg_notes = _extract_with_seam_handoff(chart)
            seg_rerolls = 0
            best_quality: SegmentQualityResult | None = None

            if config.max_rerolls > 0:
                best_loop_bars = _compute_fast_loop_bars(seg_notes, win_grid, audio_ssm, actual_pad_start_ms)
                best_quality = evaluate_segment_quality(
                    seg_notes,
                    rms_db_10hz=rms_db_10hz,
                    core_start_ms=core_start_ms,
                    core_end_ms=core_end_ms,
                    diff_token=config.diff_token,
                    style_tags=() if is_v43_mdl else config.style_tags,
                    style_major=config.style_major if is_v43_mdl else None,
                    style_subtype=config.style_subtype if is_v43_mdl else None,
                    structure=structure,
                    drums_db_10hz=seg_drums_db,
                    bass_db_10hz=seg_bass_db,
                    stem_start_ms=actual_pad_start_ms,
                    loop_bars=best_loop_bars,
                )
                direction_hint = best_quality.direction
                while not best_quality.passed and seg_rerolls < config.max_rerolls:
                    seg_rerolls += 1
                    total_rerolls += 1
                    rr_cfg, rr_neg, rr_temp = _adaptive_reroll_params(config, direction_hint, seg_rerolls)
                    rr_req = V4GenerationRequest(
                        waveform=model_waveform,
                        beat_grid=win_grid,
                        diff_token=config.diff_token,
                        rc_ln_mode=config.rc_ln_mode,
                        style_tags=() if is_v43_mdl else config.style_tags,
                        negative_style_tags=() if is_v43_mdl else rr_neg,
                        style_major=config.style_major if is_v43_mdl else None,
                        style_subtype=config.style_subtype if is_v43_mdl else None,
                        style_tech=bool(config.style_tech) if is_v43_mdl else False,
                        structure=chunk_struct if is_v43_mdl else None,
                        cfg_scale=rr_cfg,
                        temperature=rr_temp,
                        top_p=config.top_p,
                        seed=config.seed + c_idx + 7919 * seg_rerolls,
                        audio_ssm=audio_ssm,
                        max_fast_jack_streak=config.max_fast_jack_streak,
                        fast_jack_dt_ms=config.fast_jack_dt_ms,
                    )
                    with torch.inference_mode(), amp_ctx:
                        cand_chart = model.generate(rr_req, max_steps=config.max_steps_per_seg)
                    cand_notes = _extract_with_seam_handoff(cand_chart)
                    cand_loop_bars = _compute_fast_loop_bars(cand_notes, win_grid, audio_ssm, actual_pad_start_ms)
                    cand_q = evaluate_segment_quality(
                        cand_notes,
                        rms_db_10hz=rms_db_10hz,
                        core_start_ms=core_start_ms,
                        core_end_ms=core_end_ms,
                        diff_token=config.diff_token,
                        style_tags=() if is_v43_mdl else config.style_tags,
                        style_major=config.style_major if is_v43_mdl else None,
                        style_subtype=config.style_subtype if is_v43_mdl else None,
                        structure=structure,
                        drums_db_10hz=seg_drums_db,
                        bass_db_10hz=seg_bass_db,
                        stem_start_ms=actual_pad_start_ms,
                        loop_bars=cand_loop_bars,
                    )
                    if cand_q.penalty < best_quality.penalty:
                        chart = cand_chart
                        seg_notes = cand_notes
                        best_quality = cand_q
                        direction_hint = cand_q.direction

            # Stash winning segment's raw chart so Segment c_idx + 1 can use its trailing pad
            prev_tail_info = (chart, actual_pad_start_ms, bl_ms)

            # Unified gap-healing loop for ANY active music gap >= config.min_heal_gap_ms
            # Extend check start back to the previous segment's final note end (within pre-pad)
            # so a gap straddling two segment boundaries (e.g. 2.4s tail + 1.0s lead = 3.4s) is healed cleanly!
            prev_last_end_ms = max(seg_prev_snapshot)
            if prev_last_end_ms > 0.0 and prev_last_end_ms < core_start_ms:
                seam_check_start_ms = max(actual_pad_start_ms, prev_last_end_ms)
            else:
                seam_check_start_ms = core_start_ms
            heal_passes = 0
            while heal_passes < config.max_heal_passes_per_seg:
                gaps = find_active_music_gaps(
                    seg_notes,
                    rms_db_10hz,
                    core_start_ms=seam_check_start_ms,
                    core_end_ms=core_end_ms,
                    min_gap_ms=config.min_heal_gap_ms,
                    rms_db_floor=config.active_rms_db_floor,
                    protected_spans_ms=silence_spans_ms,
                )
                if not gaps:
                    break
                g_start_ms, g_end_ms = gaps[0]
                heal_passes += 1
                total_heal_passes += 1

                sub_start_ms = max(actual_pad_start_ms, g_start_ms - config.cont_pre_pad_sec * 1000.0)
                sub_end_ms = min(actual_pad_start_ms + (mix_win.shape[0] / float(CANONICAL_SR)) * 1000.0, g_end_ms + 4000.0)
                rel_s0 = max(0, int(round((sub_start_ms - actual_pad_start_ms) * 48.0)))
                rel_s1 = min(int(mix_win.shape[0]), int(round((sub_end_ms - actual_pad_start_ms) * 48.0)))
                if rel_s1 - rel_s0 < CANONICAL_SR * 3:
                    break

                sub_wav = (
                    np.ascontiguousarray(model_waveform[:, rel_s0:rel_s1])
                    if model_waveform.ndim == 2
                    else np.ascontiguousarray(model_waveform[rel_s0:rel_s1])
                )
                actual_sub_start_ms = actual_pad_start_ms + (rel_s0 / 48.0)
                actual_sub_end_ms = actual_pad_start_ms + (rel_s1 / 48.0)
                sub_struct = (
                    structure.slice_time(actual_sub_start_ms / 1000.0, actual_sub_end_ms / 1000.0)
                    if (is_v43_mdl and structure is not None)
                    else None
                )
                sub_grid = _phase_anchored_grid(global_off_ms, bpm, actual_sub_start_ms)
                sub_req = V4GenerationRequest(
                    waveform=sub_wav,
                    beat_grid=sub_grid,
                    diff_token=config.diff_token,
                    rc_ln_mode=config.rc_ln_mode,
                    style_tags=() if is_v43_mdl else config.style_tags,
                    negative_style_tags=() if is_v43_mdl else config.negative_style_tags,
                    style_major=config.style_major if is_v43_mdl else None,
                    style_subtype=config.style_subtype if is_v43_mdl else None,
                    style_tech=bool(config.style_tech) if is_v43_mdl else False,
                    structure=sub_struct,
                    cfg_scale=config.cfg_scale,
                    temperature=config.temperature,
                    top_p=config.top_p,
                    seed=config.seed + c_idx + 1000 * heal_passes,
                    audio_ssm=None,
                    max_fast_jack_streak=config.max_fast_jack_streak,
                    fast_jack_dt_ms=config.fast_jack_dt_ms,
                )
                with torch.inference_mode(), amp_ctx:
                    sub_chart = model.generate(sub_req, max_steps=config.max_steps_per_seg)

                # Compute exact per-lane boundaries around [g_start_ms, g_end_ms)
                gap_prev_ends = list(seg_prev_snapshot)
                gap_next_starts = [math.inf, math.inf, math.inf, math.inf]
                for existing in seg_notes:
                    if existing.end_time_ms <= g_start_ms + 5.0:
                        gap_prev_ends[existing.lane] = max(gap_prev_ends[existing.lane], existing.end_time_ms)
                    elif existing.start_time_ms >= g_end_ms - 5.0:
                        gap_next_starts[existing.lane] = min(gap_next_starts[existing.lane], existing.start_time_ms)

                added = extract_window_notes_safe(
                    sub_chart,
                    win_start_ms=actual_sub_start_ms,
                    keep_start_ms=max(seam_check_start_ms, g_start_ms),
                    keep_end_ms=min(core_end_ms, g_end_ms),
                    bl_ms=bl_ms,
                    prev_lane_end_ms=gap_prev_ends,
                    next_lane_start_ms=gap_next_starts,
                    rc_ln_mode=config.rc_ln_mode,
                    min_lane_gap_ms=config.min_lane_gap_ms,
                )
                if not added:
                    break
                seg_notes.extend(added)
                seg_notes.sort(key=lambda n: (n.start_time_ms, n.lane, n.end_time_ms))

            # Advance global per-lane end tracker cleanly
            for n in seg_notes:
                prev_lane_end_ms[n.lane] = max(prev_lane_end_ms[n.lane], n.end_time_ms)
            all_notes.extend(seg_notes)

            if is_cuda:
                torch.cuda.synchronize(resolved_dev)
                if hasattr(model, "to"):
                    model.to("cpu")
                torch.cuda.empty_cache()
                peak_alloc_mb = torch.cuda.max_memory_allocated(resolved_dev) / (1024**2)
                peak_res_mb = torch.cuda.max_memory_reserved(resolved_dev) / (1024**2)
                peak_smi_mib, peak_temp_c = gmon.stop() if gmon is not None else (0, 0)
            else:
                peak_alloc_mb = peak_res_mb = 0.0
                peak_smi_mib = peak_temp_c = 0
            t_gen = time.perf_counter() - t_gn0

            global_peak_alloc_mb = max(global_peak_alloc_mb, peak_alloc_mb)
            global_peak_res_mb = max(global_peak_res_mb, peak_res_mb)
            global_peak_smi_mib = max(global_peak_smi_mib, peak_smi_mib)
            global_peak_temp_c = max(global_peak_temp_c, peak_temp_c)

            # 4. Per-segment Layer-A diagnostics
            t_ev0 = time.perf_counter()
            pstats = compute_pattern_stats(seg_notes)
            seg_dur_s = max(1.0, (core_end_ms - core_start_ms) / 1000.0)
            seg_nps = len(seg_notes) / seg_dur_s
            seg_lns = sum(1 for n in seg_notes if n.is_ln)
            local_notes = [
                LosslessNote(
                    start_time_ms=float(round(n.start_time_ms - actual_pad_start_ms)),
                    end_time_ms=float(round(n.end_time_ms - actual_pad_start_ms)),
                    lane=n.lane,
                    is_ln=n.is_ln,
                    hitsound=n.hitsound,
                    normal_set=1,
                    addition_set=1,
                    sample_index=0,
                    volume=n.volume,
                    filename=None,
                )
                for n in seg_notes
            ]
            if local_notes:
                eval_chart = EvalChart(
                    start_ms=np.array([n.start_time_ms for n in local_notes], dtype=np.float64),
                    end_ms=np.array([n.end_time_ms for n in local_notes], dtype=np.float64),
                    lane=np.array([n.lane for n in local_notes], dtype=np.uint8),
                    is_ln=np.array([n.is_ln for n in local_notes], dtype=bool),
                    hitsound=np.array([n.hitsound for n in local_notes], dtype=np.uint8),
                    volume=np.array([n.volume for n in local_notes], dtype=np.uint8),
                    beat_grid=win_grid,
                    rc_ln_mode=config.rc_ln_mode,
                    is_generated_v4_rc=True,
                    dan_tier=config.diff_token.split(":", 1)[1] if config.diff_token.startswith("dan:") else None,
                    target_sunny_sr=None,
                    style_tags=() if is_v43_mdl else config.style_tags,
                    style_major=config.style_major if is_v43_mdl else None,
                    style_subtype=config.style_subtype if is_v43_mdl else None,
                    style_tech=bool(config.style_tech) if is_v43_mdl else False,
                    has_nontrivial_hitsounds=compute_has_nontrivial_hitsounds(local_notes),
                )
                salience = compute_audio_salience(mix_win, sample_rate=CANONICAL_SR, spectral=spectral)
                seg_osu = LosslessOsuChart(
                    title=f"Seg {c_idx}",
                    title_unicode=f"Seg {c_idx}",
                    artist=artist,
                    artist_unicode=artist,
                    creator="Liquid-Mania v4.3" if is_v43_mdl else "Liquid-Mania v4.1",
                    version=f"seg_{c_idx}",
                    tags="liquid-mania v4.3" if is_v43_mdl else "liquid-mania v4.1",
                    beatmap_id=None,
                    beatmapset_id=None,
                    audio_filename=audio_path.name,
                    preview_time_ms=0,
                    general_sample_set="Normal",
                    overall_difficulty=8.0,
                    hp_drain_rate=8.0,
                    keycount=4,
                    timing_points=(
                        LosslessTimingPoint(
                            0, win_grid.red_lines[0].time_ms, bl_ms, 4, 1, 0, 100, True, 0
                        ),
                    ),
                    notes=tuple(local_notes),
                )
                diag = compute_offline_diagnostics(
                    eval_chart,
                    mix_win,
                    sample_rate=CANONICAL_SR,
                    spectral=spectral,
                    audio_ssm=audio_ssm,
                    salience=salience,
                    structure=chunk_struct if is_v43_mdl else None,
                    osu_text=serialize_osu_lossless(seg_osu, include_green_sv=False),
                )
                c_sunny = round(float(diag.sunny_sr), 2)
                c_osu = round(float(diag.osu_mania_sr), 2) if diag.osu_mania_sr is not None else None
                c_prec = round(float(diag.prec_no_air), 3)
                c_rec = round(float(diag.recall_skeleton), 3)
                c_sec = round(float(diag.section_consistency), 3)
                c_loop = int(diag.mechanical_loop_bars)
                c_stub = int(diag.stub_ln_count)
            else:
                c_sunny = 0.0
                c_osu = None
                c_prec = c_rec = c_sec = 0.0
                c_loop = c_stub = 0
            t_eval = time.perf_counter() - t_ev0
            t_chunk = time.perf_counter() - t_c0

            rec = {
                "chunk": c_idx + 1,
                "total_chunks": n_segs,
                "range": f"{_fmt_mmss(core_start_s)}-{_fmt_mmss(core_end_s)}",
                "start_s": round(float(core_start_s), 2),
                "end_s": round(float(core_end_s), 2),
                "dur_s": round(seg_dur_s, 1),
                "bpm": round(bpm, 2),
                "conf": round(float(timing_res.confidence), 2),
                "heal_passes": heal_passes,
                "rerolls": seg_rerolls,
                "quality_penalty": round(best_quality.penalty, 2) if best_quality is not None else 0.0,
                "quality_reasons": list(best_quality.reasons) if best_quality is not None else [],
                "notes": len(seg_notes),
                "nps": round(seg_nps, 2),
                "lns": seg_lns,
                "stub_lns": c_stub,
                "sunny_sr": c_sunny,
                "osu_sr": c_osu,
                "prec_no_air": c_prec,
                "recall_skel": c_rec,
                "sec_cons": c_sec,
                "loop_bars": c_loop,
                **pstats,
                "timing_s": round(t_timing, 2),
                "demucs_s": round(t_demucs, 2),
                "gen_s": round(t_gen, 2),
                "eval_s": round(t_eval, 2),
                "chunk_s": round(t_chunk, 2),
                "torch_peak_alloc_mb": round(peak_alloc_mb, 1),
                "torch_peak_reserved_mb": round(peak_res_mb, 1),
                "nvidia_smi_delta_mib": peak_smi_mib - base_smi,
                "gpu_temp_c": peak_temp_c,
            }
            chunk_records.append(rec)
            with open(jsonl_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")

            if verbose:
                elapsed = time.perf_counter() - t_global_start
                eta_s = (elapsed / (c_idx + 1)) * (n_segs - c_idx - 1)
                print(
                    f"[{c_idx + 1:02d}/{n_segs:02d}] {rec['range']} | BPM={rec['bpm']:6.2f} (c={rec['conf']:.2f}) | "
                    f"notes={rec['notes']:4d} ({rec['nps']:5.2f}nps) heals={heal_passes} | "
                    f"Sunny={c_sunny:5.2f}* osu={c_osu if c_osu is not None else 'N/A'}* | "
                    f"jack={rec['consec_jack_pct']:4.1f}% 4k={rec['chord_4k_pct']:4.1f}% loop={c_loop} | "
                    f"t={t_chunk:4.1f}s VRAM={peak_alloc_mb:.0f}MB ETA={_fmt_mmss(eta_s)}",
                    flush=True,
                )

            del mix_win, mix_core, model_waveform, spectral, audio_ssm, chart
            gc.collect()

        # 5. Stitch lossless full chart & package .osz
        all_notes.sort(key=lambda n: (n.start_time_ms, n.lane, n.end_time_ms))
        overlaps = _count_same_lane_overlaps(all_notes)
        is_v43_global = getattr(model_cfg, "frontend_version", "v4.0") == "v4.3"
        chart_title = title or audio_path.stem
        if is_v43_global:
            st_parts = [p for p in (config.style_major, config.style_subtype, "tech" if config.style_tech else None) if p]
            style_label = "+".join(st_parts) if st_parts else "auto"
            ver_prefix = "v4.3"
            creator_str = "Liquid-Mania v4.3"
            tags_str = f"liquid-mania v4.3 longmix {' '.join(st_parts)}".strip()
        else:
            style_label = "+".join(config.style_tags) or "auto"
            ver_prefix = "v4.1"
            creator_str = "Liquid-Mania v4.1"
            tags_str = "liquid-mania v4.1 longmix"
        chart_version = version or f"{ver_prefix} {config.diff_token} {style_label} (LongMix)"
        full_osu = LosslessOsuChart(
            title=chart_title,
            title_unicode=chart_title,
            artist=artist,
            artist_unicode=artist,
            creator=creator_str,
            version=chart_version,
            tags=tags_str,
            beatmap_id=None,
            beatmapset_id=None,
            audio_filename=audio_path.name,
            preview_time_ms=int(min(60000, total_dur_sec * 500)),
            general_sample_set="Normal",
            overall_difficulty=8.0,
            hp_drain_rate=8.0,
            keycount=4,
            timing_points=tuple(all_redlines),
            notes=tuple(all_notes),
        )
        osu_text = serialize_osu_lossless(full_osu, include_green_sv=False)
        parsed = parse_osu_lossless(osu_text.encode("utf-8"))
        if len(parsed.notes) != len(all_notes):
            raise RuntimeError(f"Round-trip note mismatch: {len(parsed.notes)} != {len(all_notes)}")

        safe_ver = "".join(c if c not in '<>:"/\\|?*' else "_" for c in chart_version).strip()
        osu_filename = f"{artist} - {chart_title} ({creator_str}) [{safe_ver}].osu"
        osu_path = out_dir / osu_filename
        osu_path.write_text(osu_text, encoding="utf-8")

        osz_path = out_dir / f"{chart_title} [{safe_ver}].osz"
        with zipfile.ZipFile(osz_path, "w") as zf:
            zf.writestr(osu_filename, osu_text.encode("utf-8"), compress_type=zipfile.ZIP_DEFLATED)
            zf.write(audio_path, arcname=audio_path.name, compress_type=zipfile.ZIP_STORED)

        full_osu_sr = _compute_rosu_sr(osu_text)
        from liquid_mania.protocol.schema import ManiaNote
        from liquid_mania.protocol.sunny_rebirth import analyze_sunny_rebirth

        sunny_notes = [
            ManiaNote(lane=n.lane, start_time_ms=n.start_time_ms, end_time_ms=n.end_time_ms, is_ln=n.is_ln)
            for n in all_notes
        ]
        if sunny_notes:
            sr_res = analyze_sunny_rebirth(
                sunny_notes, keycount=4, od=8.0, speed_rate=1.0, with_interlude=False
            )
            full_sunny_sr = round(float(sr_res.star_rating), 3) if math.isfinite(sr_res.star_rating) else 0.0
        else:
            full_sunny_sr = 0.0

        remaining_active = find_active_music_gaps(
            all_notes,
            rms_db_10hz,
            core_start_ms=0.0,
            core_end_ms=total_dur_sec * 1000.0,
            min_gap_ms=config.min_heal_gap_ms,
            rms_db_floor=config.active_rms_db_floor,
            protected_spans_ms=silence_spans_ms,
        )
        full_pstats = compute_pattern_stats(all_notes)
        total_wall = time.perf_counter() - t_global_start
        chunk_sunnys = [r["sunny_sr"] for r in chunk_records]

        summary: dict[str, Any] = {
            "source_audio": str(audio_path),
            "duration_sec": round(total_dur_sec, 2),
            "checkpoint": checkpoint_path.name if checkpoint_path else "<injected>",
            "conditioning": {
                "diff_token": config.diff_token,
                "style_tags": [] if is_v43_global else list(config.style_tags),
                "negative_style_tags": [] if is_v43_global else list(config.negative_style_tags),
                "style_major": config.style_major if is_v43_global else None,
                "style_subtype": config.style_subtype if is_v43_global else None,
                "style_tech": bool(config.style_tech) if is_v43_global else False,
                "cfg_scale": config.cfg_scale,
                "temperature": config.temperature,
                "rc_ln_mode": config.rc_ln_mode,
                "trough_segments": n_segs,
                "tempo_phase_splits": tempo_phase_splits,
                "structure_boundaries_used": len(struct_bounds),
                "total_heal_passes": total_heal_passes,
                "total_rerolls": total_rerolls,
                "max_fast_jack_streak": config.max_fast_jack_streak,
                "max_rerolls": config.max_rerolls,
            },
            "outputs": {
                "osu_path": str(osu_path),
                "osz_path": str(osz_path),
                "osz_size_mb": round(osz_path.stat().st_size / (1024**2), 2),
                "monitor_jsonl": str(jsonl_path),
            },
            "global_chart_metrics": {
                "total_notes": len(all_notes),
                "total_lns": sum(1 for n in all_notes if n.is_ln),
                "total_stub_lns": sum(r["stub_lns"] for r in chunk_records),
                "same_lane_overlaps": overlaps,
                "redline_count": len(all_redlines),
                "mean_bpm_conf": round(float(np.mean([r["conf"] for r in chunk_records])), 3) if chunk_records else 0.0,
                "avg_nps": round(len(all_notes) / max(total_dur_sec, 1e-6), 2),
                "full_hour_sunny_sr": full_sunny_sr,
                "full_hour_osu_mania_sr": full_osu_sr,
                "chunk_sunny_sr_p10_p50_p90_max": (
                    [
                        round(float(np.quantile(chunk_sunnys, 0.1)), 2),
                        round(float(np.quantile(chunk_sunnys, 0.5)), 2),
                        round(float(np.quantile(chunk_sunnys, 0.9)), 2),
                        round(float(max(chunk_sunnys)), 2),
                    ]
                    if chunk_sunnys
                    else [0.0, 0.0, 0.0, 0.0]
                ),
                **full_pstats,
                "gaps_ge_8s_active_count": len(remaining_active),
                "remaining_active_gaps": [
                    {"from": _fmt_mmss(a / 1000.0), "to": _fmt_mmss(b / 1000.0), "sec": round((b - a) / 1000.0, 2)}
                    for a, b in remaining_active
                ],
                "mean_prec_no_air": round(float(np.mean([r["prec_no_air"] for r in chunk_records])), 3) if chunk_records else 0.0,
                "mean_recall_skel": round(float(np.mean([r["recall_skel"] for r in chunk_records])), 3) if chunk_records else 0.0,
                "mean_sec_cons": round(float(np.mean([r["sec_cons"] for r in chunk_records])), 3) if chunk_records else 0.0,
                "max_chunk_loop_bars": max((r["loop_bars"] for r in chunk_records), default=0),
                "mean_chunk_loop_bars": round(float(np.mean([r["loop_bars"] for r in chunk_records])), 2) if chunk_records else 0.0,
            },
            "performance_and_vram": {
                "gpu": gpu_name,
                "total_wall_sec": round(total_wall, 2),
                "realtime_speedup_x": round(total_dur_sec / max(total_wall, 1e-6), 2),
                "peak_torch_alloc_mb": round(global_peak_alloc_mb, 1),
                "peak_torch_reserved_mb": round(global_peak_res_mb, 1),
                "peak_nvidia_smi_delta_mib": global_peak_smi_mib - base_smi,
                "peak_gpu_temp_c": global_peak_temp_c,
            },
            "chunks": chunk_records,
        }
        (out_dir / "generation_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary
    finally:
        try:
            del mono_mm
        except Exception:
            pass
        try:
            del stereo_mm
        except Exception:
            pass
        if owns_model:
            del model
        gc.collect()
        if is_cuda and torch.cuda.is_available():
            torch.cuda.empty_cache()
        for raw_f in (mono_raw, stereo_raw):
            if raw_f is not None and raw_f.exists():
                try:
                    raw_f.unlink()
                except OSError:
                    pass


def heal_active_gaps_in_osu(
    *,
    osu_path: Path,
    audio_path: Path,
    out_dir: Path,
    work_dir: Path,
    torch_home: Path,
    config: LongMixConfig = LongMixConfig(),
    checkpoint_path: Path | None = None,
    model: Any = None,
    separate_fn: Callable[..., np.ndarray] | None = None,
    structure: StructureFeatures | None = None,
    device: str = "auto",
    min_gap_ms: float = 10000.0,
    version_suffix: str = " (Zero-Gap)",
) -> dict[str, Any]:
    """Surgically fill active-music gaps >= min_gap_ms in an existing .osu without altering outside notes."""
    if model is None and checkpoint_path is None:
        raise ValueError("Either checkpoint_path or model must be provided")

    t0 = time.perf_counter()
    osu_path = Path(osu_path)
    audio_path = Path(audio_path)
    out_dir = Path(out_dir)
    work_dir = Path(work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    resolved_dev = _resolve_device(device)
    is_cuda = resolved_dev.type == "cuda"
    owns_model = model is None
    if model is None:
        assert checkpoint_path is not None
        model = LiquidManiaV4Net.from_checkpoint(checkpoint_path, device="cpu", use_ema=True)
    if hasattr(model, "eval"):
        model.eval()
    model_cfg = getattr(model, "config", None)
    need_d1 = getattr(model_cfg, "demucs_variant", "D0") == "D1"
    is_v43_mdl = getattr(model_cfg, "frontend_version", "v4.0") == "v4.3"
    sep_callable = separate_fn or separate_stereo_44k1_to_4stems_48k
    silence_spans_ms: tuple[tuple[float, float], ...] = tuple(
        (float(seg.start_sec) * 1000.0, float(seg.end_sec) * 1000.0)
        for seg in (structure.segments if structure is not None else ())
        if seg.label == "silence" and seg.end_sec > seg.start_sec
    )

    parsed = parse_osu_lossless(osu_path.read_bytes())
    redlines = [tp for tp in parsed.timing_points if tp.uninherited and tp.beat_length_ms > 0.0]
    if not redlines:
        raise ValueError("Input .osu has no uninherited timing points")

    mono_raw, stereo_raw, n_mono, n_stereo_frames = _decode_to_raw_memmaps(
        audio_path, work_dir, need_stereo=need_d1
    )
    total_dur_sec = float(n_mono) / float(CANONICAL_SR)
    mono_mm = np.memmap(mono_raw, dtype=np.float32, mode="r", shape=(n_mono,))
    stereo_mm = (
        np.memmap(stereo_raw, dtype=np.float32, mode="r", shape=(n_stereo_frames, 2))
        if (need_d1 and stereo_raw is not None)
        else None
    )

    try:
        rms_db_10hz = compute_10hz_rms_db(mono_mm, sample_rate=CANONICAL_SR)
        notes = list(parsed.notes)
        healed_details: list[dict[str, Any]] = []
        amp_ctx = _amp_context_for_device(resolved_dev)
        initial_gap_count = 0

        for outer_pass in range(2):
            gaps = find_active_music_gaps(
                notes,
                rms_db_10hz,
                core_start_ms=0.0,
                core_end_ms=total_dur_sec * 1000.0,
                min_gap_ms=min_gap_ms,
                rms_db_floor=config.active_rms_db_floor,
                protected_spans_ms=silence_spans_ms,
            )
            if outer_pass == 0:
                initial_gap_count = len(gaps)
            if not gaps:
                break

            pass_added_total = 0
            for g_idx, (g_start_ms, g_end_ms) in enumerate(gaps):
                # Locate active redline covering g_start_ms
                active_tp = redlines[0]
                for tp in redlines:
                    if tp.time_ms <= g_start_ms + 50.0:
                        active_tp = tp
                    else:
                        break
                bpm = 60000.0 / float(active_tp.beat_length_ms)
                bl_ms = float(active_tp.beat_length_ms)

                # Multi-scale pre-pad (up to 26s) + 6s post-pad in a single Demucs pass:
                # long pre-pads (14s/26s) finish BOS warmup before seam cuts; short pre-pads
                # (2s/6s) avoid inheriting a preceding breakdown's <SKIP_BREAK>.
                max_pre_pad_s = 26.0
                win_start_s = max(0.0, (g_start_ms / 1000.0) - max_pre_pad_s)
                win_end_s = min(total_dur_sec, (g_end_ms / 1000.0) + 6.0)
                m0 = int(round(win_start_s * CANONICAL_SR))
                m1 = min(n_mono, int(round(win_end_s * CANONICAL_SR)))
                actual_win_start_ms = (m0 / float(CANONICAL_SR)) * 1000.0
                mix_win = np.array(mono_mm[m0:m1], dtype=np.float32, copy=True)

                if need_d1 and stereo_mm is not None:
                    s0 = int(round(win_start_s * STEREO_SR))
                    s1 = min(n_stereo_frames, int(round(win_end_s * STEREO_SR)))
                    stereo_win = np.ascontiguousarray(stereo_mm[s0:s1].T, dtype=np.float32)
                    stems = sep_callable(
                        stereo_win,
                        target_len_48k=mix_win.shape[0],
                        device=str(resolved_dev),
                        torch_home=torch_home,
                        offload_to_cpu=True,
                    )
                    model_wav = np.vstack([mix_win[None, :], stems]).astype(np.float32, copy=False)
                    del stereo_win, stems
                else:
                    model_wav = mix_win

                if hasattr(model, "to"):
                    model.to(resolved_dev)

                gap_prev_ends = [-1e9, -1e9, -1e9, -1e9]
                gap_next_starts = [math.inf, math.inf, math.inf, math.inf]
                for existing in notes:
                    if existing.end_time_ms <= g_start_ms + 5.0:
                        gap_prev_ends[existing.lane] = max(gap_prev_ends[existing.lane], existing.end_time_ms)
                    elif existing.start_time_ms >= g_end_ms - 5.0:
                        gap_next_starts[existing.lane] = min(gap_next_starts[existing.lane], existing.start_time_ms)

                # Try multi-scale pre-pads (14s, 2s, 26s, 6s) slicing from the single separated model_wav
                best_added: list[LosslessNote] = []
                best_rank: tuple[int, float, int] = (999, 1e12, 0)
                gap_sec = max(0.5, (g_end_ms - g_start_ms) / 1000.0)
                dense_early_exit = max(4, int(gap_sec * 5.0))
                for attempt, pre_pad_s in enumerate((14.0, 2.0, 26.0, 6.0)):
                    sub_start_ms = max(actual_win_start_ms, g_start_ms - pre_pad_s * 1000.0)
                    rel_s0 = max(0, int(round((sub_start_ms - actual_win_start_ms) * 48.0)))
                    actual_sub_start_ms = actual_win_start_ms + (rel_s0 / 48.0)
                    sub_wav = (
                        np.ascontiguousarray(model_wav[:, rel_s0:])
                        if model_wav.ndim == 2
                        else np.ascontiguousarray(model_wav[rel_s0:])
                    )
                    sub_grid = _phase_anchored_grid(float(active_tp.time_ms), bpm, actual_sub_start_ms)
                    sub_end_s = actual_sub_start_ms / 1000.0 + float(sub_wav.shape[-1]) / float(CANONICAL_SR)
                    sub_struct = (
                        structure.slice_time(actual_sub_start_ms / 1000.0, sub_end_s)
                        if (is_v43_mdl and structure is not None)
                        else None
                    )
                    req = V4GenerationRequest(
                        waveform=sub_wav,
                        beat_grid=sub_grid,
                        diff_token=config.diff_token,
                        rc_ln_mode=config.rc_ln_mode,
                        style_tags=() if is_v43_mdl else config.style_tags,
                        negative_style_tags=() if is_v43_mdl else config.negative_style_tags,
                        style_major=config.style_major if is_v43_mdl else None,
                        style_subtype=config.style_subtype if is_v43_mdl else None,
                        style_tech=bool(config.style_tech) if is_v43_mdl else False,
                        structure=sub_struct,
                        cfg_scale=config.cfg_scale,
                        temperature=config.temperature,
                        top_p=config.top_p,
                        seed=config.seed + 5000 + outer_pass * 997 + g_idx * 31 + attempt * 7,
                        audio_ssm=None,
                        max_fast_jack_streak=config.max_fast_jack_streak,
                        fast_jack_dt_ms=config.fast_jack_dt_ms,
                    )
                    with torch.inference_mode(), amp_ctx:
                        sub_chart = model.generate(req, max_steps=config.max_steps_per_seg)
                    cand = extract_window_notes_safe(
                        sub_chart,
                        win_start_ms=actual_sub_start_ms,
                        keep_start_ms=g_start_ms,
                        keep_end_ms=g_end_ms,
                        bl_ms=bl_ms,
                        prev_lane_end_ms=list(gap_prev_ends),
                        next_lane_start_ms=gap_next_starts,
                        rc_ln_mode=config.rc_ln_mode,
                        min_lane_gap_ms=config.min_lane_gap_ms,
                    )
                    rem = find_active_music_gaps(
                        cand,
                        rms_db_10hz,
                        core_start_ms=g_start_ms,
                        core_end_ms=g_end_ms,
                        min_gap_ms=min_gap_ms,
                        rms_db_floor=config.active_rms_db_floor,
                    )
                    max_rem_ms = max((b - a for a, b in rem), default=0.0)
                    rank = (len(rem), max_rem_ms, -len(cand))
                    if rank < best_rank:
                        best_rank = rank
                        best_added = cand
                    if not rem and len(cand) >= dense_early_exit:
                        break

                if is_cuda:
                    torch.cuda.synchronize(resolved_dev)
                    if hasattr(model, "to"):
                        model.to("cpu")
                    torch.cuda.empty_cache()

                if best_added:
                    notes.extend(best_added)
                    pass_added_total += len(best_added)
                healed_details.append(
                    {
                        "pass": outer_pass + 1,
                        "from": _fmt_mmss(g_start_ms / 1000.0),
                        "to": _fmt_mmss(g_end_ms / 1000.0),
                        "gap_sec": round((g_end_ms - g_start_ms) / 1000.0, 2),
                        "added_notes": len(best_added),
                        "bpm": round(bpm, 2),
                    }
                )
                del mix_win, model_wav
                gc.collect()

            if pass_added_total == 0:
                break

        notes.sort(key=lambda n: (n.start_time_ms, n.lane, n.end_time_ms))
        overlaps = _count_same_lane_overlaps(notes)
        remaining = find_active_music_gaps(
            notes,
            rms_db_10hz,
            core_start_ms=0.0,
            core_end_ms=total_dur_sec * 1000.0,
            min_gap_ms=min_gap_ms,
            rms_db_floor=config.active_rms_db_floor,
            protected_spans_ms=silence_spans_ms,
        )

        new_ver = parsed.version + version_suffix
        healed_osu = LosslessOsuChart(
            title=parsed.title,
            title_unicode=parsed.title_unicode,
            artist=parsed.artist,
            artist_unicode=parsed.artist_unicode,
            creator=parsed.creator,
            version=new_ver,
            tags=parsed.tags,
            beatmap_id=None,
            beatmapset_id=None,
            audio_filename=audio_path.name,
            preview_time_ms=parsed.preview_time_ms,
            general_sample_set=parsed.general_sample_set,
            overall_difficulty=parsed.overall_difficulty,
            hp_drain_rate=parsed.hp_drain_rate,
            keycount=4,
            timing_points=parsed.timing_points,
            notes=tuple(notes),
        )
        osu_text = serialize_osu_lossless(healed_osu, include_green_sv=False)
        verified = parse_osu_lossless(osu_text.encode("utf-8"))
        if len(verified.notes) != len(notes):
            raise RuntimeError("Round-trip note mismatch after gap healing")

        safe_ver = "".join(c if c not in '<>:"/\\|?*' else "_" for c in new_ver).strip()
        osu_filename = f"{parsed.artist} - {parsed.title} ({parsed.creator}) [{safe_ver}].osu"
        out_osu = out_dir / osu_filename
        out_osu.write_text(osu_text, encoding="utf-8")

        out_osz = out_dir / f"{parsed.title} [{safe_ver}].osz"
        with zipfile.ZipFile(out_osz, "w") as zf:
            zf.writestr(osu_filename, osu_text.encode("utf-8"), compress_type=zipfile.ZIP_DEFLATED)
            zf.write(audio_path, arcname=audio_path.name, compress_type=zipfile.ZIP_STORED)

        full_osu_sr = _compute_rosu_sr(osu_text)
        from liquid_mania.protocol.schema import ManiaNote
        from liquid_mania.protocol.sunny_rebirth import analyze_sunny_rebirth

        sunny_notes = [
            ManiaNote(lane=n.lane, start_time_ms=n.start_time_ms, end_time_ms=n.end_time_ms, is_ln=n.is_ln)
            for n in notes
        ]
        sr_res = analyze_sunny_rebirth(sunny_notes, keycount=4, od=8.0, speed_rate=1.0, with_interlude=False)
        full_sunny_sr = round(float(sr_res.star_rating), 3) if math.isfinite(sr_res.star_rating) else 0.0

        return {
            "osu_path": str(out_osu),
            "osz_path": str(out_osz),
            "total_notes": len(notes),
            "added_notes_total": sum(d["added_notes"] for d in healed_details),
            "healed_gap_count": initial_gap_count,
            "remaining_active_gaps_count": len(remaining),
            "remaining_active_gaps": [
                {"from": _fmt_mmss(a / 1000.0), "to": _fmt_mmss(b / 1000.0), "sec": round((b - a) / 1000.0, 2)}
                for a, b in remaining
            ],
            "same_lane_overlaps": overlaps,
            "full_sunny_sr": full_sunny_sr,
            "full_osu_mania_sr": full_osu_sr,
            "pattern_stats": compute_pattern_stats(notes),
            "healed_details": healed_details,
            "wall_sec": round(time.perf_counter() - t0, 2),
        }
    finally:
        try:
            del mono_mm
        except Exception:
            pass
        try:
            del stereo_mm
        except Exception:
            pass
        if owns_model:
            del model
        gc.collect()
        if is_cuda and torch.cuda.is_available():
            torch.cuda.empty_cache()
        for raw_f in (mono_raw, stereo_raw):
            if raw_f is not None and raw_f.exists():
                try:
                    raw_f.unlink()
                except OSError:
                    pass


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Liquid-Mania v4 Long-Mix Streaming Generator & Gap Healer")
    parser.add_argument("--audio", required=True, type=Path, help="Input audio file (.mp3/.ogg/.wav/.flac)")
    parser.add_argument("--checkpoint", required=True, type=Path, help="Path to v4-RC generator checkpoint .pt")
    parser.add_argument("--out-dir", required=True, type=Path, help="Output directory for .osu/.osz/reports")
    parser.add_argument("--work-dir", type=Path, default=Path(r"E:\liquid_mania_v4\tmp\longmix_work"))
    parser.add_argument("--torch-home", type=Path, default=Path(r"E:\liquid_mania_v4\cache\torch"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--diff", default="dan:zeta", help="Difficulty token, e.g. dan:zeta or sunny:9.50")
    parser.add_argument("--styles", default="", help="Legacy v4.2 comma-separated positive style tags")
    parser.add_argument("--neg-styles", default="", help="Legacy v4.2 comma-separated negative style tags")
    parser.add_argument("--style-major", choices=STYLE_MAJORS, default=None, help="v4.3 hierarchical style major")
    parser.add_argument("--style-subtype", default=None, help="v4.3 hierarchical style subtype (requires --style-major)")
    parser.add_argument("--style-tech", action="store_true", help="v4.3 independent Tech modifier")
    parser.add_argument("--cfg-scale", type=float, default=1.15)
    parser.add_argument("--temperature", type=float, default=0.92)
    parser.add_argument("--rc-mode", choices=("deco_ln_only", "pure_rice"), default="deco_ln_only")
    parser.add_argument("--seg-sec", type=float, default=90.0)
    parser.add_argument("--seed", type=int, default=8800)
    parser.add_argument("--title", default=None)
    parser.add_argument("--artist", default="Various Artists")
    parser.add_argument("--heal-osu", type=Path, default=None, help="Existing .osu to surgically heal active gaps")
    parser.add_argument("--min-gap-sec", type=float, default=2.5)
    parser.add_argument(
        "--max-fast-jack-streak",
        type=int,
        default=3,
        help="Anti-vibro fast single-lane streak cap (<=95ms; 0 disables)",
    )
    parser.add_argument(
        "--max-rerolls",
        type=int,
        default=2,
        help="Max zero-Demucs adaptive quality-gate rerolls per segment (0 disables)",
    )
    parser.add_argument(
        "--no-tempo-phase-split",
        action="store_true",
        help="Disable internal BPM-jump and beat-phase-drift segment splitting",
    )
    parser.add_argument(
        "--structure-json",
        type=Path,
        default=None,
        help="Optional SongFormer/external music structure JSON or .npz file for label-aware cuts & chunk conditioning",
    )
    args = parser.parse_args(argv)

    configure_runtime_dirs(args.work_dir, args.torch_home)
    pos = tuple(s.strip() for s in args.styles.split(",") if s.strip())
    neg = tuple(s.strip() for s in args.neg_styles.split(",") if s.strip())
    cfg = LongMixConfig(
        target_seg_sec=args.seg_sec,
        min_heal_gap_ms=args.min_gap_sec * 1000.0,
        diff_token=args.diff,
        style_tags=pos,
        negative_style_tags=neg,
        style_major=args.style_major,
        style_subtype=args.style_subtype,
        style_tech=bool(args.style_tech),
        cfg_scale=args.cfg_scale,
        temperature=args.temperature,
        rc_ln_mode=args.rc_mode,
        seed=args.seed,
        max_fast_jack_streak=(None if args.max_fast_jack_streak <= 0 else args.max_fast_jack_streak),
        max_rerolls=max(0, int(args.max_rerolls)),
        enable_tempo_phase_split=(not bool(args.no_tempo_phase_split)),
    )
    struct_feat = load_structure_features_from_path(args.structure_json) if args.structure_json else None
    if args.heal_osu is not None:
        res = heal_active_gaps_in_osu(
            osu_path=args.heal_osu,
            audio_path=args.audio,
            out_dir=args.out_dir,
            work_dir=args.work_dir,
            torch_home=args.torch_home,
            config=cfg,
            checkpoint_path=args.checkpoint,
            structure=struct_feat,
            device=args.device,
            min_gap_ms=args.min_gap_sec * 1000.0,
        )
        print(json.dumps(res, indent=2), flush=True)
    else:
        res = generate_long_mix(
            audio_path=args.audio,
            out_dir=args.out_dir,
            work_dir=args.work_dir,
            torch_home=args.torch_home,
            config=cfg,
            checkpoint_path=args.checkpoint,
            structure=struct_feat,
            device=args.device,
            title=args.title,
            artist=args.artist,
        )
        print(json.dumps({k: v for k, v in res.items() if k != "chunks"}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
