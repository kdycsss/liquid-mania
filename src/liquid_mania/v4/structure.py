"""Pure-NumPy macro-structure features, 12-dim event interpolation, and EDM-safe section refinement.

STRICT AST ISOLATION: Zero torch, torchaudio, transformers, muq, musicfm, ncps, beat_this,
librosa, or subprocess imports. Safe to import from liquid_mania.v4.model, eval, and inference.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np

# Canonical SongFormer SongForm-HX-8Class labels (DATASET_ID = 5)
STRUCTURE_LABELS: tuple[str, ...] = (
    "intro",
    "verse",
    "pre-chorus",
    "chorus",
    "bridge",
    "inst",
    "outro",
    "silence",
)
SONGFORMER_8CLASS_IDS: tuple[int, ...] = (0, 1, 26, 2, 3, 4, 5, 6)
STRUCTURE_LABEL_TO_IDX: dict[str, int] = {lbl: idx for idx, lbl in enumerate(STRUCTURE_LABELS)}
STRUCTURE_FEATURE_DIM: int = 12
DEFAULT_FRAME_RATE_HZ: float = 8.333

_LABEL_ALIASES: dict[str, str] = {
    "intro": "intro",
    "verse": "verse",
    "pre-chorus": "pre-chorus",
    "prechorus": "pre-chorus",
    "chorus": "chorus",
    "bridge": "bridge",
    "inst": "inst",
    "instrumental": "inst",
    "interlude": "inst",
    "solo": "inst",
    "outro": "outro",
    "ending": "outro",
    "silence": "silence",
    "break": "bridge",
    "breakdown": "bridge",
}


def normalize_structure_label(raw_label: str) -> str:
    """Normalize any SongFormer label string into the canonical 8-class STRUCTURE_LABELS vocabulary."""
    key = str(raw_label or "").strip().lower()
    if key in STRUCTURE_LABEL_TO_IDX:
        return key
    return _LABEL_ALIASES.get(key, "inst")


@dataclass(frozen=True)
class StructureSegment:
    """Single functional musical segment emitted by SongFormer (or refined post-processing)."""

    start_sec: float
    end_sec: float
    label: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "start_sec", float(self.start_sec))
        object.__setattr__(self, "end_sec", float(max(self.start_sec, self.end_sec)))
        object.__setattr__(self, "label", normalize_structure_label(self.label))

    @property
    def duration_sec(self) -> float:
        return max(0.0, self.end_sec - self.start_sec)


@dataclass(frozen=True)
class StructureFeatures:
    """Pure-NumPy SongFormer macro-structure representation (~15 KB in float16 .npz)."""

    duration_sec: float
    frame_rate_hz: float
    section_probs: np.ndarray  # (T, 8) float32
    boundary_prob: np.ndarray  # (T,) float32
    segments: tuple[StructureSegment, ...]

    def __post_init__(self) -> None:
        probs = np.asarray(self.section_probs, dtype=np.float32)
        bprob = np.asarray(self.boundary_prob, dtype=np.float32).reshape(-1)
        if probs.ndim != 2 or probs.shape[1] != len(STRUCTURE_LABELS):
            raise ValueError(f"section_probs must have shape (T, {len(STRUCTURE_LABELS)}), got {probs.shape}")
        if bprob.shape[0] != probs.shape[0]:
            raise ValueError(f"boundary_prob length {bprob.shape[0]} != section_probs length {probs.shape[0]}")
        object.__setattr__(self, "duration_sec", float(max(0.0, self.duration_sec)))
        object.__setattr__(self, "frame_rate_hz", float(max(1e-3, self.frame_rate_hz)))
        object.__setattr__(self, "section_probs", np.clip(probs, 0.0, 1.0))
        object.__setattr__(self, "boundary_prob", np.clip(bprob, 0.0, 1.0))
        object.__setattr__(self, "segments", tuple(self.segments))

    @property
    def frame_times_sec(self) -> np.ndarray:
        return np.arange(self.section_probs.shape[0], dtype=np.float64) / self.frame_rate_hz

    def remap_time(self, *, rate: float = 1.0, shift_ms: float = 0.0) -> StructureFeatures:
        """Align timestamps exactly under varispeed (rate) and constant shift_ms."""
        r = float(rate)
        if not (math.isfinite(r) and r > 0.0):
            raise ValueError(f"rate must be finite and > 0, got {rate!r}")
        shift_s = float(shift_ms) / 1000.0
        new_dur = max(0.0, self.duration_sec / r + shift_s)
        new_segs = tuple(
            StructureSegment(
                start_sec=seg.start_sec / r + shift_s,
                end_sec=seg.end_sec / r + shift_s,
                label=seg.label,
            )
            for seg in self.segments
        )
        # If shift_s != 0, resample frame arrays onto uniform grid [0 .. new_dur] at frame_rate_hz * r
        new_fps = self.frame_rate_hz * r
        if abs(shift_s) < 1e-6 or self.section_probs.shape[0] == 0:
            return StructureFeatures(
                duration_sec=new_dur,
                frame_rate_hz=new_fps,
                section_probs=self.section_probs.copy(),
                boundary_prob=self.boundary_prob.copy(),
                segments=new_segs,
            )
        old_t = self.frame_times_sec / r + shift_s
        n_out = max(1, int(math.ceil(max(new_dur, 0.0) * new_fps)))
        new_t = np.arange(n_out, dtype=np.float64) / new_fps
        out_probs = np.empty((n_out, len(STRUCTURE_LABELS)), dtype=np.float32)
        for c in range(len(STRUCTURE_LABELS)):
            out_probs[:, c] = np.interp(new_t, old_t, self.section_probs[:, c]).astype(np.float32)
        row_sums = np.maximum(out_probs.sum(axis=1, keepdims=True), 1e-6)
        out_probs /= row_sums
        out_bprob = np.interp(new_t, old_t, self.boundary_prob, left=0.0, right=0.0).astype(np.float32)
        return StructureFeatures(
            duration_sec=new_dur,
            frame_rate_hz=new_fps,
            section_probs=out_probs,
            boundary_prob=out_bprob,
            segments=new_segs,
        )

    def slice_time(self, start_sec: float, end_sec: float) -> StructureFeatures:
        """Extract a chunk [start_sec, end_sec] with timestamps re-zeroed to chunk start (for Long-Mix)."""
        s0 = max(0.0, float(start_sec))
        s1 = max(s0, float(end_sec))
        dur = s1 - s0
        t_old = self.frame_times_sec
        mask = (t_old >= s0 - 1e-6) & (t_old <= s1 + 1e-6)
        if np.any(mask):
            probs = self.section_probs[mask].copy()
            bprob = self.boundary_prob[mask].copy()
        else:
            n_f = max(1, int(math.ceil(dur * self.frame_rate_hz)))
            t_q = np.linspace(s0, s1, n_f, dtype=np.float64)
            probs = np.stack(
                [np.interp(t_q, t_old, self.section_probs[:, c]) for c in range(len(STRUCTURE_LABELS))],
                axis=1,
            ).astype(np.float32)
            bprob = np.interp(t_q, t_old, self.boundary_prob).astype(np.float32)

        segs: list[StructureSegment] = []
        for seg in self.segments:
            ov0 = max(s0, seg.start_sec)
            ov1 = min(s1, seg.end_sec)
            if ov1 - ov0 > 1e-3:
                segs.append(StructureSegment(start_sec=ov0 - s0, end_sec=ov1 - s0, label=seg.label))
        return StructureFeatures(
            duration_sec=dur,
            frame_rate_hz=self.frame_rate_hz,
            section_probs=probs,
            boundary_prob=bprob,
            segments=tuple(segs),
        )

    def save_npz(self, path: Path) -> None:
        """Save compact float16 compressed .npz (~12-18 KB per 3-min song)."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        seg_starts = np.asarray([s.start_sec for s in self.segments], dtype=np.float32)
        seg_ends = np.asarray([s.end_sec for s in self.segments], dtype=np.float32)
        seg_labels = np.asarray([STRUCTURE_LABEL_TO_IDX.get(s.label, 5) for s in self.segments], dtype=np.uint8)
        tmp = out.with_suffix(out.suffix + ".tmp.npz")
        np.savez_compressed(
            tmp,
            duration_sec=np.asarray(self.duration_sec, dtype=np.float32),
            frame_rate_hz=np.asarray(self.frame_rate_hz, dtype=np.float32),
            section_probs=self.section_probs.astype(np.float16),
            boundary_prob=self.boundary_prob.astype(np.float16),
            seg_starts=seg_starts,
            seg_ends=seg_ends,
            seg_labels=seg_labels,
        )
        tmp.replace(out)

    @classmethod
    def load_npz(cls, path: Path) -> StructureFeatures:
        with np.load(Path(path), allow_pickle=False) as data:
            dur = float(data["duration_sec"])
            fps = float(data["frame_rate_hz"])
            probs = data["section_probs"].astype(np.float32)
            bprob = data["boundary_prob"].astype(np.float32)
            starts = data["seg_starts"].astype(np.float64)
            ends = data["seg_ends"].astype(np.float64)
            lidxs = data["seg_labels"].astype(np.int64)
            segs = tuple(
                StructureSegment(
                    start_sec=float(s),
                    end_sec=float(e),
                    label=STRUCTURE_LABELS[int(li)] if 0 <= int(li) < len(STRUCTURE_LABELS) else "inst",
                )
                for s, e, li in zip(starts, ends, lidxs)
            )
            return cls(
                duration_sec=dur,
                frame_rate_hz=fps,
                section_probs=probs,
                boundary_prob=bprob,
                segments=segs,
            )


def _time_to_beat_scalar(t_sec: float, beat_grid: Any | None) -> float:
    if beat_grid is not None and hasattr(beat_grid, "ms_to_beat"):
        return float(beat_grid.ms_to_beat(t_sec * 1000.0))
    return t_sec * 2.0  # 120 BPM fallback (2 beats / sec)


def evaluate_structure_at_events(
    structure: StructureFeatures | None,
    event_times_ms: np.ndarray,
    beat_grid: Any | None = None,
) -> np.ndarray:
    """Evaluate exact 12-dim bounded [0, 1] macro-structure features at event_times_ms.

    Returns exact zeros (L, 12) float32 when ``structure is None``.
    Channels:
      [0:8] section_probs (8-class softmax)
      [8]   boundary_prob (sigmoid)
      [9]   sec_progress in [0, 1]
      [10]  boundary_in_prox  = exp(-max(0, beat(t) - beat(seg.start)) / 4.0)
      [11]  boundary_out_prox = exp(-max(0, beat(seg.end) - beat(t)) / 4.0)
    """
    t_ms = np.asarray(event_times_ms, dtype=np.float64).reshape(-1)
    n_ev = t_ms.shape[0]
    out = np.zeros((n_ev, STRUCTURE_FEATURE_DIM), dtype=np.float32)
    if structure is None or n_ev == 0 or structure.section_probs.shape[0] == 0:
        return out

    t_sec = t_ms / 1000.0
    frame_t = structure.frame_times_sec
    for c in range(len(STRUCTURE_LABELS)):
        out[:, c] = np.interp(t_sec, frame_t, structure.section_probs[:, c]).astype(np.float32)
    out[:, 8] = np.interp(t_sec, frame_t, structure.boundary_prob, left=0.0, right=0.0).astype(np.float32)

    segs = structure.segments
    if not segs:
        return np.clip(out, 0.0, 1.0)

    seg_starts = np.asarray([s.start_sec for s in segs], dtype=np.float64)
    seg_ends = np.asarray([s.end_sec for s in segs], dtype=np.float64)
    seg_idx = np.clip(np.searchsorted(seg_starts, t_sec, side="right") - 1, 0, len(segs) - 1)

    s_arr = seg_starts[seg_idx]
    e_arr = seg_ends[seg_idx]
    dur_arr = np.maximum(e_arr - s_arr, 1e-3)
    out[:, 9] = np.clip((t_sec - s_arr) / dur_arr, 0.0, 1.0).astype(np.float32)

    if beat_grid is not None and hasattr(beat_grid, "ms_to_beat"):
        try:
            b_ev = np.asarray(beat_grid.ms_to_beat(t_ms), dtype=np.float64).reshape(-1)
            b_s_unique = np.asarray(beat_grid.ms_to_beat(seg_starts * 1000.0), dtype=np.float64).reshape(-1)
            b_e_unique = np.asarray(beat_grid.ms_to_beat(seg_ends * 1000.0), dtype=np.float64).reshape(-1)
        except Exception:
            b_ev = np.asarray([_time_to_beat_scalar(float(t), beat_grid) for t in t_sec], dtype=np.float64)
            b_s_unique = np.asarray([_time_to_beat_scalar(float(s), beat_grid) for s in seg_starts], dtype=np.float64)
            b_e_unique = np.asarray([_time_to_beat_scalar(float(e), beat_grid) for e in seg_ends], dtype=np.float64)
        b_s = b_s_unique[seg_idx]
        b_e = b_e_unique[seg_idx]
    else:
        b_ev = t_sec * 2.0
        b_s = s_arr * 2.0
        b_e = e_arr * 2.0

    out[:, 10] = np.exp(-np.maximum(0.0, b_ev - b_s) / 4.0).astype(np.float32)
    out[:, 11] = np.exp(-np.maximum(0.0, b_e - b_ev) / 4.0).astype(np.float32)
    return np.clip(out, 0.0, 1.0)


@dataclass(frozen=True)
class SectionStyleSpec:
    """Target style specification for one SongFormer section (SPEC-v4_3 §5.2)."""

    section_index: int
    start_sec: float
    end_sec: float
    sf_label: str
    mode: Literal["auto", "rest", "style"] = "auto"
    major: str | None = None
    subtype: str | None = None
    tech: bool = False


@dataclass(frozen=True)
class RefinedSection:
    """Post-processed EDM-safe section carrying barline snap metadata, REST flag, and per-section MMA style."""

    index: int
    start_sec: float
    end_sec: float
    raw_start_sec: float
    raw_end_sec: float
    sf_label: str
    snap_start_delta_sec: float
    snap_start_source: str
    was_edm_subsplit: bool
    note_count: int
    mean_nps: float
    density_ratio_vs_median: float
    note_span_coverage: float
    max_empty_gap_sec: float
    is_rest: bool
    rest_reason: str | None
    sec_mode: Literal["auto", "rest", "style"] = "auto"
    sec_major: str | None = None
    sec_subtype: str | None = None
    sec_tech: bool = False
    mma_rc_category: str | None = None

    @property
    def duration_sec(self) -> float:
        return max(0.0, self.end_sec - self.start_sec)

    def style_label_str(self) -> str:
        if self.sec_mode == "rest" or self.is_rest:
            return "REST"
        if self.sec_mode != "style" or not self.sec_major:
            return "auto"
        base = f"{self.sec_major}/{self.sec_subtype}" if self.sec_subtype else self.sec_major
        return f"{base} + tech" if self.sec_tech else base

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "start_sec": round(self.start_sec, 3),
            "end_sec": round(self.end_sec, 3),
            "duration_sec": round(self.duration_sec, 3),
            "raw_start_sec": round(self.raw_start_sec, 3),
            "raw_end_sec": round(self.raw_end_sec, 3),
            "sf_label": self.sf_label,
            "snap_start_delta_sec": round(self.snap_start_delta_sec, 3),
            "snap_start_source": self.snap_start_source,
            "was_edm_subsplit": self.was_edm_subsplit,
            "note_count": self.note_count,
            "mean_nps": round(self.mean_nps, 2),
            "density_ratio_vs_median": round(self.density_ratio_vs_median, 3),
            "note_span_coverage": round(self.note_span_coverage, 3),
            "max_empty_gap_sec": round(self.max_empty_gap_sec, 2),
            "is_rest": self.is_rest,
            "rest_reason": self.rest_reason,
            "sec_mode": self.sec_mode,
            "sec_major": self.sec_major,
            "sec_subtype": self.sec_subtype,
            "sec_tech": self.sec_tech,
            "mma_rc_category": self.mma_rc_category,
            "style_label": self.style_label_str(),
        }


def compute_nps_curve(
    note_times_sec: Sequence[float] | np.ndarray,
    duration_sec: float,
    *,
    step_sec: float = 0.25,
    win_sec: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute centered sliding-window Notes-Per-Second curve and active median NPS."""
    dur = max(0.0, float(duration_sec))
    step = max(0.05, float(step_sec))
    win = max(step, float(win_sec))
    if dur <= 0.0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float32), 0.0

    times = np.arange(0.0, dur + 0.5 * step, step, dtype=np.float64)
    times = times[times <= dur + 1e-6]
    notes = np.sort(np.asarray(note_times_sec, dtype=np.float64).reshape(-1))
    if notes.size == 0:
        return times, np.zeros(times.size, dtype=np.float32), 0.0

    half = 0.5 * win
    lo = np.maximum(0.0, times - half)
    hi = np.minimum(dur, times + half)
    eff_win = np.maximum(hi - lo, 0.25 * win)
    left_idx = np.searchsorted(notes, lo, side="left")
    right_idx = np.searchsorted(notes, hi, side="right")
    nps = ((right_idx - left_idx) / eff_win).astype(np.float32)

    active = nps[nps > 0.5]
    active_med = float(np.median(active)) if active.size > 0 else float(np.median(nps))
    return times, nps, max(active_med, 0.0)


def _mean_rms_window(
    rms_db: np.ndarray | None,
    rms_step_sec: float,
    t0: float,
    t1: float,
) -> float | None:
    if rms_db is None or rms_db.size == 0 or t1 <= t0:
        return None
    i0 = max(0, min(rms_db.size - 1, int(round(t0 / rms_step_sec))))
    i1 = max(i0 + 1, min(rms_db.size, int(round(t1 / rms_step_sec))))
    return float(np.mean(rms_db[i0:i1]))


def _snap_boundary_to_barline(
    raw_t: float,
    bar_times_sec: np.ndarray | None,
    bar_novelty: np.ndarray | None,
    frame_rms_db: np.ndarray | None,
    rms_step_sec: float,
    max_snap_sec: float,
) -> tuple[float, str]:
    if bar_times_sec is None or bar_times_sec.size == 0:
        return raw_t, "raw"
    dists = np.abs(bar_times_sec - raw_t)
    cand = np.flatnonzero(dists <= max_snap_sec)
    if cand.size == 0:
        return raw_t, "raw"

    best_idx = int(cand[0])
    best_score = -1e9
    best_has_ssm = False
    for idx in cand:
        bt = float(bar_times_sec[int(idx)])
        prox = 1.0 - float(dists[int(idx)]) / max(max_snap_sec, 1e-3)
        nov = float(bar_novelty[int(idx)]) if (bar_novelty is not None and int(idx) < bar_novelty.size) else 0.0
        ssm_bonus = min(2.5, max(0.0, nov)) * 0.65
        rms_step = 0.0
        if frame_rms_db is not None and frame_rms_db.size > 0:
            r_pre = _mean_rms_window(frame_rms_db, rms_step_sec, max(0.0, bt - 1.5), bt)
            r_post = _mean_rms_window(frame_rms_db, rms_step_sec, bt, bt + 1.5)
            if r_pre is not None and r_post is not None:
                rms_step = min(12.0, abs(r_post - r_pre)) / 12.0 * 0.60
        score = prox + ssm_bonus + rms_step
        if score > best_score:
            best_score = score
            best_idx = int(idx)
            best_has_ssm = (nov >= 1.0) or (rms_step >= 0.22)

    return float(bar_times_sec[best_idx]), ("barline_ssm" if best_has_ssm else "barline")


def _smooth_binary_runs(mask: np.ndarray, min_run_frames: int) -> np.ndarray:
    """Remove brief isolated flips shorter than min_run_frames so 1-beat breathers don't cause micro-splits."""
    out = mask.astype(bool).copy()
    n = out.size
    if n < 2 * min_run_frames:
        return out
    changed = True
    passes = 0
    while changed and passes < 3:
        changed = False
        passes += 1
        i = 0
        while i < n:
            j = i + 1
            while j < n and out[j] == out[i]:
                j += 1
            run_len = j - i
            if run_len < min_run_frames and i > 0 and j < n:
                out[i:j] = not out[i]
                changed = True
            i = j
    return out


def _find_edm_subsplits(
    seg_start: float,
    seg_end: float,
    *,
    nps_times: np.ndarray | None,
    nps_2s: np.ndarray | None,
    active_median_nps: float,
    sorted_notes: np.ndarray | None,
    bar_times_sec: np.ndarray | None,
    bar_novelty: np.ndarray | None,
    frame_rms_db: np.ndarray | None,
    rms_step_sec: float,
    min_section_sec: float,
) -> list[tuple[float, str]]:
    """Detect internal Breakdown <-> EDM Drop transitions inside a single SongFormer segment."""
    seg_dur = seg_end - seg_start
    if seg_dur < 2.0 * min_section_sec:
        return []

    splits: list[tuple[float, str]] = []

    # Mode 1: Human-chart density + empty-gap sparse/dense transition safeguard (SPEC-v4_3 §2.1 #2)
    if (
        nps_times is not None
        and nps_2s is not None
        and active_median_nps > 0.5
        and sorted_notes is not None
    ):
        idx = np.flatnonzero((nps_times >= seg_start) & (nps_times <= seg_end))
        if idx.size >= 16:
            t_loc = nps_times[idx]
            d_loc = nps_2s[idx]
            step = float(t_loc[1] - t_loc[0]) if t_loc.size > 1 else 0.25
            sparse_mask = d_loc < (0.25 * active_median_nps)

            # Mark >= 3.0s pure empty note gaps inside [seg_start, seg_end] as sparse too
            n_lo = int(np.searchsorted(sorted_notes, seg_start, side="left"))
            n_hi = int(np.searchsorted(sorted_notes, seg_end, side="right"))
            sec_notes = sorted_notes[n_lo:n_hi]
            if sec_notes.size > 0:
                anchors = np.concatenate(([seg_start], sec_notes, [seg_end]))
                gaps = np.diff(anchors)
                for g_i in np.flatnonzero(gaps >= 3.0):
                    g0 = float(anchors[int(g_i)])
                    g1 = float(anchors[int(g_i) + 1])
                    sparse_mask |= (t_loc >= g0) & (t_loc <= g1)

            smooth_sparse = _smooth_binary_runs(sparse_mask, max(2, int(round(1.5 / max(step, 0.05)))))

            # Identify runs & verify both sustained sparse (>=4s or >=3s pure gap) AND dense (>=4s) exist
            runs: list[tuple[bool, float, float, float]] = []
            i = 0
            while i < smooth_sparse.size:
                j = i + 1
                while j < smooth_sparse.size and smooth_sparse[j] == smooth_sparse[i]:
                    j += 1
                r_start = seg_start if i == 0 else float(t_loc[i])
                r_end = seg_end if j == smooth_sparse.size else float(t_loc[j])
                r_mean_nps = float(np.mean(d_loc[i:j]))
                runs.append((bool(smooth_sparse[i]), r_start, r_end, r_mean_nps))
                i = j

            has_sustained_sparse = any(is_sp and (e - s) >= 3.0 for is_sp, s, e, _ in runs)
            has_sustained_dense = any(
                (not is_sp) and (e - s) >= min_section_sec and m_nps >= 0.45 * active_median_nps
                for is_sp, s, e, m_nps in runs
            )
            if has_sustained_sparse and has_sustained_dense and len(runs) >= 2:
                last_cut = seg_start
                for r_idx in range(len(runs) - 1):
                    raw_cut = runs[r_idx][2]
                    if (raw_cut - last_cut) < min_section_sec or (seg_end - raw_cut) < min_section_sec:
                        continue
                    snapped, _ = _snap_boundary_to_barline(
                        raw_cut,
                        bar_times_sec,
                        bar_novelty,
                        frame_rms_db,
                        rms_step_sec,
                        max_snap_sec=1.2,
                    )
                    if (snapped - last_cut) >= min_section_sec and (seg_end - snapped) >= min_section_sec:
                        splits.append((snapped, "edm_subsplit"))
                        last_cut = snapped

    # Mode 2: Long-segment (>24s) acoustic EDM Drop step (SSM novelty >= 2.5 + RMS >= 4.5dB or 2x NPS jump)
    if (
        not splits
        and seg_dur >= 24.0
        and bar_times_sec is not None
        and bar_novelty is not None
        and bar_times_sec.size > 0
    ):
        cand_bars = np.flatnonzero(
            (bar_times_sec >= seg_start + 8.0)
            & (bar_times_sec <= seg_end - 8.0)
            & (bar_novelty >= 2.5)
        )
        scored_drops: list[tuple[float, float]] = []
        for b_idx in cand_bars:
            bt = float(bar_times_sec[int(b_idx)])
            nov = float(bar_novelty[int(b_idx)])
            rms_jump = 0.0
            if frame_rms_db is not None and frame_rms_db.size > 0:
                r_pre = _mean_rms_window(frame_rms_db, rms_step_sec, max(seg_start, bt - 2.0), bt)
                r_post = _mean_rms_window(frame_rms_db, rms_step_sec, bt, min(seg_end, bt + 2.0))
                if r_pre is not None and r_post is not None:
                    rms_jump = abs(r_post - r_pre)
            nps_ratio = 1.0
            if sorted_notes is not None and sorted_notes.size > 0:
                c_pre = int(np.searchsorted(sorted_notes, bt) - np.searchsorted(sorted_notes, max(seg_start, bt - 4.0))) / max(1.0, bt - max(seg_start, bt - 4.0))
                c_post = int(np.searchsorted(sorted_notes, min(seg_end, bt + 4.0)) - np.searchsorted(sorted_notes, bt)) / max(1.0, min(seg_end, bt + 4.0) - bt)
                nps_ratio = max(c_pre, c_post) / max(min(c_pre, c_post), 0.5)
            if rms_jump >= 4.5 or nps_ratio >= 2.0:
                scored_drops.append((nov + 0.3 * rms_jump, bt))

        scored_drops.sort(reverse=True)
        picked: list[float] = []
        for _, bt in scored_drops:
            if all(abs(bt - prev) >= 8.0 for prev in picked):
                picked.append(bt)
            if len(picked) >= 3:
                break
        for bt in sorted(picked):
            splits.append((bt, "edm_drop_step"))

    return splits


def refine_sections_edm_safe(
    structure: StructureFeatures,
    *,
    note_times_sec: Sequence[float] | np.ndarray | None = None,
    bar_times_sec: Sequence[float] | np.ndarray | None = None,
    bar_novelty: Sequence[float] | np.ndarray | None = None,
    frame_rms_db: Sequence[float] | np.ndarray | None = None,
    rms_step_sec: float = 0.01,
    min_section_sec: float = 4.0,
) -> list[RefinedSection]:
    """Apply SPEC-v4_3 §2.1 barline/SSM snapping, EDM Breakdown+Drop sub-splitting, and REST detection."""
    dur = float(structure.duration_sec)
    raw_segs = list(structure.segments)
    if not raw_segs:
        if dur <= 0.0:
            return []
        raw_segs = [StructureSegment(0.0, dur, "inst")]

    bars = np.asarray(bar_times_sec, dtype=np.float64).reshape(-1) if bar_times_sec is not None else None
    nov = np.asarray(bar_novelty, dtype=np.float32).reshape(-1) if bar_novelty is not None else None
    rms = np.asarray(frame_rms_db, dtype=np.float32).reshape(-1) if frame_rms_db is not None else None
    sorted_notes = (
        np.sort(np.asarray(note_times_sec, dtype=np.float64).reshape(-1))
        if note_times_sec is not None
        else None
    )

    median_bar_dur = 2.0
    if bars is not None and bars.size >= 2:
        diffs = np.diff(bars)
        pos = diffs[diffs > 0.2]
        if pos.size > 0:
            median_bar_dur = float(np.median(pos))
    max_snap_sec = min(1.5, max(0.8, 1.05 * median_bar_dur))

    # --- Step A: Barline & Audio-SSM boundary snapping ---
    # Represent boundaries as list of (snapped_t, raw_t, source)
    n_seg = len(raw_segs)
    b_snapped: list[float] = [float(raw_segs[0].start_sec)]
    b_raw: list[float] = [float(raw_segs[0].start_sec)]
    b_src: list[str] = ["song_start"]

    for i in range(1, n_seg):
        rt = float(raw_segs[i].start_sec)
        st, src = _snap_boundary_to_barline(rt, bars, nov, rms, rms_step_sec, max_snap_sec)
        # Keep monotonic with >= 1.5s clearance from previous boundary and song end
        if st <= b_snapped[-1] + 1.5 or st >= dur - 1.0:
            st = rt
            src = "raw"
        b_snapped.append(st)
        b_raw.append(rt)
        b_src.append(src)

    end_t = max(dur, float(raw_segs[-1].end_sec))
    b_snapped.append(end_t)
    b_raw.append(float(raw_segs[-1].end_sec))
    b_src.append("song_end")

    # Build snapped coarse segments (dropping zero/tiny slivers < 1.0s)
    coarse: list[dict[str, Any]] = []
    for i in range(n_seg):
        s_t, e_t = b_snapped[i], b_snapped[i + 1]
        if e_t - s_t < 1.0:
            continue
        coarse.append(
            {
                "start_sec": s_t,
                "end_sec": e_t,
                "raw_start_sec": b_raw[i],
                "raw_end_sec": b_raw[i + 1],
                "sf_label": raw_segs[i].label,
                "snap_start_delta_sec": s_t - b_raw[i],
                "snap_start_source": b_src[i],
                "was_edm_subsplit": False,
            }
        )

    # --- Step B: Precompute 2s local NPS curve + EDM mixed-segment sub-splitting ---
    nps_times: np.ndarray | None = None
    nps_2s: np.ndarray | None = None
    active_median_nps = 0.0
    if sorted_notes is not None:
        nps_times, nps_2s, active_median_nps = compute_nps_curve(
            sorted_notes,
            end_t,
            step_sec=0.25,
            win_sec=2.0,
        )

    final_spans: list[dict[str, Any]] = []
    for seg in coarse:
        subsplits = _find_edm_subsplits(
            seg["start_sec"],
            seg["end_sec"],
            nps_times=nps_times,
            nps_2s=nps_2s,
            active_median_nps=active_median_nps,
            sorted_notes=sorted_notes,
            bar_times_sec=bars,
            bar_novelty=nov,
            frame_rms_db=rms,
            rms_step_sec=rms_step_sec,
            min_section_sec=min_section_sec,
        )
        if not subsplits:
            final_spans.append(seg)
            continue

        pts = [(seg["start_sec"], seg["raw_start_sec"], seg["snap_start_source"], seg["snap_start_delta_sec"])]
        for cut_t, cut_src in subsplits:
            pts.append((cut_t, cut_t, cut_src, 0.0))
        pts.append((seg["end_sec"], seg["raw_end_sec"], "end", 0.0))

        for k in range(len(pts) - 1):
            final_spans.append(
                {
                    "start_sec": pts[k][0],
                    "end_sec": pts[k + 1][0],
                    "raw_start_sec": pts[k][1],
                    "raw_end_sec": pts[k + 1][1],
                    "sf_label": seg["sf_label"],
                    "snap_start_delta_sec": pts[k][3],
                    "snap_start_source": pts[k][2],
                    "was_edm_subsplit": True,
                }
            )

    # --- Step C: Compute per-section density, coverage, empty gaps, and explicit REST flags ---
    # Compute active median section density across sections with >= 8 notes (aligning with SPEC §2.1 #2)
    sec_nps_list: list[float] = []
    if sorted_notes is not None and sorted_notes.size > 0:
        for sp in final_spans:
            s_t, e_t = float(sp["start_sec"]), float(sp["end_sec"])
            lo = int(np.searchsorted(sorted_notes, s_t, side="left"))
            hi = int(np.searchsorted(sorted_notes, e_t, side="right"))
            cnt = hi - lo
            if cnt >= 8:
                sec_nps_list.append(cnt / max(e_t - s_t, 1e-3))
    ref_median_nps = float(np.median(sec_nps_list)) if sec_nps_list else active_median_nps

    refined: list[RefinedSection] = []
    for idx, sp in enumerate(final_spans):
        s_t = float(sp["start_sec"])
        e_t = float(sp["end_sec"])
        s_dur = max(e_t - s_t, 1e-3)
        if sorted_notes is not None:
            lo = int(np.searchsorted(sorted_notes, s_t, side="left"))
            hi = int(np.searchsorted(sorted_notes, e_t, side="right"))
            sec_notes = sorted_notes[lo:hi]
            cnt = int(sec_notes.size)
            mean_nps = float(cnt) / s_dur
            ratio = mean_nps / max(ref_median_nps, 1e-3) if ref_median_nps > 0.0 else 0.0
            if cnt >= 2:
                cov = float(sec_notes[-1] - sec_notes[0]) / s_dur
            else:
                cov = 0.0
            if cnt > 0:
                anchors = np.concatenate(([s_t], sec_notes, [e_t]))
                max_gap = float(np.max(np.diff(anchors)))
            else:
                max_gap = s_dur

            reasons: list[str] = []
            if cnt < 8:
                reasons.append(f"few_notes ({cnt} < 8)")
            if ref_median_nps > 0.0 and ratio < 0.25:
                reasons.append(f"low_density ({ratio * 100:.0f}% < 25% median)")
            if cov < 0.35:
                reasons.append(f"low_coverage ({cov * 100:.0f}% < 35%)")
            is_rest = len(reasons) > 0
            rest_reason = "; ".join(reasons) if reasons else None
        else:
            cnt = 0
            mean_nps = 0.0
            ratio = 0.0
            cov = 0.0
            max_gap = 0.0
            sec_rms = _mean_rms_window(rms, rms_step_sec, s_t, e_t)
            is_rest = (sp["sf_label"] == "silence") or (sec_rms is not None and sec_rms < -42.0)
            rest_reason = "audio_silence" if is_rest else None

        refined.append(
            RefinedSection(
                index=idx,
                start_sec=s_t,
                end_sec=e_t,
                raw_start_sec=float(sp["raw_start_sec"]),
                raw_end_sec=float(sp["raw_end_sec"]),
                sf_label=str(sp["sf_label"]),
                snap_start_delta_sec=float(sp["snap_start_delta_sec"]),
                snap_start_source=str(sp["snap_start_source"]),
                was_edm_subsplit=bool(sp["was_edm_subsplit"]),
                note_count=cnt,
                mean_nps=mean_nps,
                density_ratio_vs_median=ratio,
                note_span_coverage=cov,
                max_empty_gap_sec=max_gap,
                is_rest=is_rest,
                rest_reason=rest_reason,
                sec_mode="rest" if is_rest else "auto",
            )
        )

    return refined
