"""Core public data contracts for Liquid-Mania v4 Evaluation & GRPO (Wave 2).

Zero Wave-3 (v4.model), ncps, or beat_this dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import threading
from typing import Any, Literal

import numpy as np

from liquid_mania.v4.dataset.osu_lossless import sanitize_notes_for_sunny
from liquid_mania.v4.timing.interface import BeatGrid

# Exact 18 non-nullable numeric OfflineDiagnostics fields (excluding osu_mania_sr)
LAYER_A_QUANTILE_KEYS: tuple[str, ...] = (
    "prec_no_air",
    "recall_skeleton",
    "max_active_gap_beats",
    "boundary_uncovered_beats",
    "accent_corr",
    "layer_consistency",
    "section_consistency",
    "section_contrast",
    "sunny_sr",
    "note_count",
    "ln_count",
    "stub_ln_count",
    "mechanical_loop_bars",
    "anchor_excess_ratio",
    "illegal_snap_flip_rate",
    "pr_corr",
    "minijack_spacing_ok",
    "wrist_degen_ratio",
)

LAYER_A_QUANTILE_KEYS_V42: tuple[str, ...] = LAYER_A_QUANTILE_KEYS + (
    "fast_vibro_max_streak",
    "fast_jack_95_max_streak",
    "windowed_sr_p10",
    "drum_density_corr",
    "drumless_4k_ratio",
)

LAYER_A_QUANTILE_KEYS_V43: tuple[str, ...] = LAYER_A_QUANTILE_KEYS_V42 + (
    "fast_minijack_ratio",
    "longjack_run_ratio",
    "structure_boundary_alignment",
    "rest_section_compliance",
)

LAYER_A_QUANTILE_KEYS_V44: tuple[str, ...] = LAYER_A_QUANTILE_KEYS_V43 + (
    "subbeat_accent_fidelity",
    "beat_gated_motif_consistency",
)


@dataclass(frozen=True)
class EvalChart:
    """Model-agnostic Wave-2 chart contract (zero Wave-3 imports)."""

    start_ms: np.ndarray        # (M,) float64 sorted
    end_ms: np.ndarray          # (M,) float64 (>= start_ms)
    lane: np.ndarray            # (M,) uint8 in 0..3
    is_ln: np.ndarray           # (M,) bool
    hitsound: np.ndarray        # (M,) uint8 (raw .osu bitmask)
    volume: np.ndarray          # (M,) uint8 in 0..100
    beat_grid: BeatGrid
    rc_ln_mode: Literal["deco_ln_only", "pure_rice"] = "deco_ln_only"
    is_generated_v4_rc: bool = False
    dan_tier: str | None = None
    target_sunny_sr: float | None = None
    style_tags: tuple[str, ...] = ()
    has_nontrivial_hitsounds: bool = False
    style_major: str | None = None
    style_subtype: str | None = None
    style_tech: bool = False
    section_overrides: tuple[dict[str, Any], ...] = ()

    @property
    def effective_style_tokens(self) -> tuple[str, ...]:
        """Return v4.3 hierarchical style tokens if set, else legacy style_tags."""
        if self.style_major is not None or self.style_subtype is not None or self.style_tech:
            out: list[str] = []
            if self.style_major is not None:
                out.append(f"major:{self.style_major}")
            if self.style_subtype is not None:
                out.append(f"sub:{self.style_subtype}")
            if self.style_tech:
                out.append("style:tech")
            return tuple(out)
        return self.style_tags

    def to_sunny_notes(self) -> list[Any]:
        """Sanitize via shared Wave-1 sanitize_notes_for_sunny and wrap as ManiaNote list."""
        from liquid_mania.protocol.schema import ManiaNote

        raw = [
            (float(s), float(e), int(ln), bool(flag))
            for s, e, ln, flag in zip(self.start_ms, self.end_ms, self.lane, self.is_ln)
        ]
        cleaned = sanitize_notes_for_sunny(raw)
        return [
            ManiaNote(lane=lane, start_time_ms=s, end_time_ms=e, is_ln=is_ln)
            for s, e, lane, is_ln in cleaned
        ]


@dataclass(frozen=True)
class AudioSalience:
    """Pure-DSP 100 Hz onset salience, loudness activity mask, and pitch track."""

    times_ms: np.ndarray           # (T,) float64 at 100 Hz
    band_flux: np.ndarray          # (T, 4) float32 P95-normalized flux over FLUX_BANDS_HZ
    salience: np.ndarray           # (T,) float32 weighted sum [0.35, 0.25, 0.25, 0.15]
    frame_rms_db: np.ndarray       # (T,) float32 raw loudness in dBFS (-120 dBFS floor)
    active_mask: np.ndarray        # (T,) bool brickwall-safe active music mask
    peak_times_ms: np.ndarray      # (P,) float64 parabolic sub-frame salience peaks
    skeleton_times_ms: np.ndarray  # (P_skel,) float64 top-25% active salience peaks
    melody_pitch_hz: np.ndarray    # (T,) float32 FFT-bin C4-B6 centroid (65.0 Hz floor)
    drums_rms_db_10hz: np.ndarray | None = None  # optional (T_10hz,) float32 D1 drums 10 Hz RMS dBFS
    bass_rms_db_10hz: np.ndarray | None = None   # optional (T_10hz,) float32 D1 bass 10 Hz RMS dBFS
    drums_3band_100hz: np.ndarray | None = None  # optional (T, 3) float32 100 Hz [kick_imp, snare_imp, hat_imp]


@dataclass(frozen=True)
class OfflineDiagnostics:
    """Layer-A decoupled diagnostics (14 Core + 5 Advisory metrics; zero training gradients)."""

    # --- Core Diagnostics (14) ---
    prec_no_air: float
    recall_skeleton: float
    max_active_gap_beats: float
    boundary_uncovered_beats: float
    accent_corr: float
    layer_consistency: float
    section_consistency: float
    section_contrast: float
    sunny_sr: float
    osu_mania_sr: float | None
    note_count: int
    ln_count: int
    stub_ln_count: int
    mechanical_loop_bars: int
    # --- Advisory Craft Diagnostics (5) ---
    anchor_excess_ratio: float
    illegal_snap_flip_rate: float
    pr_corr: float
    minijack_spacing_ok: float
    wrist_degen_ratio: float
    # --- v4.2 Anti-Collapse & Energy Alignment Diagnostics (defaults preserve v4.0 constructors) ---
    fast_vibro_max_streak: int = 0
    fast_jack_95_max_streak: int = 0
    windowed_sr_p10: float = 0.0
    drum_density_corr: float = 0.0
    drumless_4k_ratio: float = 0.0
    consec_jack_ratio: float = 0.0
    chord_1k_ratio: float = 0.0
    chord_2k_ratio: float = 0.0
    # --- v4.3 Structure-Aware & Section/Style Diagnostics (defaults preserve v4.0/v4.2 constructors) ---
    chord_3k_plus_ratio: float = 0.0
    fast_minijack_ratio: float = 0.0
    longjack_run_ratio: float = 0.0
    structure_boundary_alignment: float = 0.5
    rest_section_compliance: float = 1.0
    active_consec_jack_ratio: float = 0.0
    active_chord_1k_ratio: float = 0.0
    active_chord_2k_ratio: float = 0.0
    active_chord_3k_plus_ratio: float = 0.0
    active_fast_minijack_ratio: float = 0.0
    active_longjack_run_ratio: float = 0.0
    tech_complexity_score: float = 0.0
    # --- v4.3.1 Gentle 4K Local Ergonomics Diagnostics (defaults preserve all prior constructors) ---
    oht_excess_ratio: float = 0.0
    ohjump_ratio: float = 0.0
    jump_row_count: int = 0
    fast_gap1_anchor_max_run: int = 0
    # --- v4.4 Sub-Beat Musicality & Beat-Gated Coherence Diagnostics (defaults preserve all prior constructors) ---
    subbeat_accent_fidelity: float = 0.5
    beat_gated_motif_consistency: float = 0.5


@dataclass(frozen=True)
class CalibrationConfig:
    """Train-calibrated hard-veto thresholds, Dan median SR map, and Layer-A quantiles."""

    calibration_split: Literal["train"]
    active_hole_p99_beats: float
    boundary_uncovered_p99_beats: float
    mechanical_loop_p99_bars: int
    dan_median_sunny_sr: dict[str, float]
    layer_a_quantiles: dict[str, dict[str, float]]
    train_ref_lag_ms: float = 0.0
    reward_version: Literal["v4.0", "v4.2", "v4.3", "v4.4"] = "v4.0"
    fast_vibro_p99_streak_75: int = 3
    fast_vibro_p99_streak_95: int = 5
    drumless_4k_p99: float = 0.22
    train_mj_p25: float = 0.08
    train_lj_p25: float = 0.06
    train_tech_p25: float = 0.35

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "calibration_split": self.calibration_split,
            "active_hole_p99_beats": float(self.active_hole_p99_beats),
            "boundary_uncovered_p99_beats": float(self.boundary_uncovered_p99_beats),
            "mechanical_loop_p99_bars": int(self.mechanical_loop_p99_bars),
            "dan_median_sunny_sr": {str(k): float(v) for k, v in self.dan_median_sunny_sr.items()},
            "layer_a_quantiles": {
                str(k): {str(qk): float(qv) for qk, qv in qmap.items()}
                for k, qmap in self.layer_a_quantiles.items()
            },
            "train_ref_lag_ms": float(self.train_ref_lag_ms),
        }
        if self.reward_version != "v4.0":
            out["reward_version"] = str(self.reward_version)
            out["fast_vibro_p99_streak_75"] = int(self.fast_vibro_p99_streak_75)
            out["fast_vibro_p99_streak_95"] = int(self.fast_vibro_p99_streak_95)
            out["drumless_4k_p99"] = float(self.drumless_4k_p99)
        if self.reward_version in ("v4.3", "v4.4"):
            out["train_mj_p25"] = float(self.train_mj_p25)
            out["train_lj_p25"] = float(self.train_lj_p25)
            out["train_tech_p25"] = float(self.train_tech_p25)
        return out

    def to_json(self, path: Path) -> None:
        """Atomically serialize CalibrationConfig to JSON via same-dir tmp + os.replace."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"
        tmp_path = out_path.parent / f".{out_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            with open(tmp_path, "w", encoding="utf-8") as fh:
                fh.write(payload)
            os.replace(tmp_path, out_path)
        except Exception:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            raise

    @classmethod
    def from_json(cls, path: Path) -> CalibrationConfig:
        """Load CalibrationConfig from JSON (provenance verified by GrpoRewardEngine)."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        split = raw.get("calibration_split")
        if split != "train":
            raise ValueError(f"CalibrationConfig requires calibration_split=='train', got {split!r}")
        return cls(
            calibration_split="train",
            active_hole_p99_beats=float(raw["active_hole_p99_beats"]),
            boundary_uncovered_p99_beats=float(raw["boundary_uncovered_p99_beats"]),
            mechanical_loop_p99_bars=int(raw["mechanical_loop_p99_bars"]),
            dan_median_sunny_sr={str(k): float(v) for k, v in raw["dan_median_sunny_sr"].items()},
            layer_a_quantiles={
                str(k): {str(qk): float(qv) for qk, qv in qmap.items()}
                for k, qmap in raw["layer_a_quantiles"].items()
            },
            train_ref_lag_ms=float(raw.get("train_ref_lag_ms", 0.0)),
            reward_version=str(raw.get("reward_version", "v4.0")),  # type: ignore[arg-type]
            fast_vibro_p99_streak_75=int(raw.get("fast_vibro_p99_streak_75", 3)),
            fast_vibro_p99_streak_95=int(raw.get("fast_vibro_p99_streak_95", 5)),
            drumless_4k_p99=float(raw.get("drumless_4k_p99", 0.22)),
            train_mj_p25=float(raw.get("train_mj_p25", 0.08)),
            train_lj_p25=float(raw.get("train_lj_p25", 0.06)),
            train_tech_p25=float(raw.get("train_tech_p25", 0.35)),
        )


@dataclass(frozen=True)
class GrpoRewardOutput:
    """Stateless GRPO v4 trajectory reward output (bundles Layer-A diagnostics for kill-switch)."""

    r_craft: float
    r_diff: float
    p_floor: float
    r_env: float
    veto_flags: dict[str, float]
    diagnostics: OfflineDiagnostics
    r_energy: float = 1.0
    r_style: float = 1.0
    r_struct: float = 0.5
    r_ergo_soft: float = 1.0
