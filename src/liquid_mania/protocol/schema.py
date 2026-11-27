"""Core schema definitions and constants for Liquid-Mania Protocol v1.1."""

from __future__ import annotations

from dataclasses import dataclass
import torch

STATE_EMPTY: int = 0
STATE_TAP: int = 1
STATE_LN_HEAD: int = 2
STATE_LN_TAIL: int = 3
NUM_STATES: int = 4

MODE_TAG_NAMES: tuple[str, ...] = ("RC", "HB", "Mix", "LN")

CORE_PATTERN_NAMES: tuple[str, ...] = (
    "Stream",
    "Chordstream",
    "Jacks",
    "Coordination",
    "Density",
    "Wildcard",
)

# Exact 28 subtypes from osumania_map_analyser (17 RC + 11 LN)
SUBTYPE_PATTERN_NAMES: tuple[str, ...] = (
    "Rolls",
    "Trills",
    "Minitrills",
    "Handstream",
    "Split Trill",
    "Jumptrill",
    "Jumpstream",
    "Brackets",
    "Double Stream",
    "Dense Chordstream",
    "Light Chordstream",
    "Chord Rolls",
    "Longjacks",
    "Quadstream",
    "Gluts",
    "Chordjacks",
    "Minijacks",
    "Column Lock",
    "Release",
    "Shield",
    "JS Density",
    "HS Density",
    "DS Density",
    "LCS Density",
    "DCS Density",
    "Inverse",
    "Jacky WC",
    "Speedy WC",
)

SV_MODE_NAMES: tuple[str, ...] = ("none", "subtle", "dynamic")
TRAIT_NAMES: tuple[str, ...] = ("tournament", "ln_practice", "vibro_or_sv")

# 7 optional condition groups totaling 57 floats:
#   sr:      [0:2]   -> [osu_sr/10, has_sr]
#   dan:     [2:5]   -> [dan_numeric/20, dan_is_ln, has_dan]
#   ln:      [5:11]  -> [ln_ratio, mode_4d(RC,HB,Mix,LN), has_ln]
#   pattern: [11:46] -> [core_6d, subtype_28d, has_pattern]
#   sv:      [46:50] -> [sv_mode_3d(none,subtle,dynamic), has_sv]
#   density: [50:53] -> [nps/30, chord_density, has_density]
#   trait:   [53:57] -> [trait_3d(tournament,ln_practice,vibro_or_sv), has_trait]
COND_DIM_V11: int = 57
COND_GROUPS: dict[str, tuple[int, int]] = {
    "sr": (0, 2),
    "dan": (2, 5),
    "ln": (5, 11),
    "pattern": (11, 46),
    "sv": (46, 50),
    "density": (50, 53),
    "trait": (53, 57),
}


@dataclass
class TimingPoint:
    time_ms: float
    beat_length: float
    meter: int = 4
    sample_set: int = 0
    sample_index: int = 0
    volume: int = 100
    uninherited: bool = True
    effects: int = 0

    @property
    def bpm(self) -> float | None:
        if self.uninherited and self.beat_length > 0:
            return 60000.0 / self.beat_length
        return None

    @property
    def sv_multiplier(self) -> float:
        if not self.uninherited and self.beat_length < 0:
            return max(0.1, min(10.0, -100.0 / self.beat_length))
        return 1.0


@dataclass
class ManiaNote:
    lane: int
    start_time_ms: int
    end_time_ms: int
    is_ln: bool = False
    hitsound: int = 0

    @property
    def duration_ms(self) -> int:
        return max(0, self.end_time_ms - self.start_time_ms) if self.is_ln else 0


@dataclass
class ManiaBeatmap:
    keycount: int
    notes: list[ManiaNote]
    timing_points: list[TimingPoint]
    audio_filename: str = "audio.mp3"
    title: str = "Unknown"
    artist: str = "Unknown"
    creator: str = "Liquid-Mania"
    version: str = "AI Generated"
    mode: int = 3
    overall_difficulty: float = 8.0
    hp_drain_rate: float = 8.0
    preview_time: int = -1
    star_rating: float | None = None


@dataclass
class EventSequence:
    keycount: int
    timestamps_ms: torch.Tensor   # (N,) int32
    frame_idx: torch.Tensor       # (N,) int32
    dt_sec: torch.Tensor          # (N,) float32
    dt_beats: torch.Tensor        # (N,) float32
    lane_states: torch.Tensor     # (N, K) int64
    active_ln_mask: torch.Tensor  # (N, K) float32
    ln_held_sec: torch.Tensor     # (N, K) float32


@dataclass
class DenseTargets:
    onset_target: torch.Tensor       # (T,) float32 [0, 1]
    density_target: torch.Tensor     # (T,) float32 [0, 1]
    sv_target: torch.Tensor          # (T,) float32 log SV
    beat_target: torch.Tensor        # (T,) float32 [0, 1] 100Hz soft beat curve
    downbeat_target: torch.Tensor    # (T,) float32 [0, 1] 100Hz soft downbeat (bar start) curve
    local_diff_target: torch.Tensor  # (T,) float32 normalized MMA-aligned local diff (diff / 20.0)


@dataclass
class ConditionVector:
    keycount: int
    vector: torch.Tensor          # (57,) float32
    star_rating: float | None = None
    dan_numeric: float | None = None
    dan_is_ln: bool | None = None
    ln_ratio: float | None = None
    mode_tag: str | None = None
    sv_mode: str | None = None
    nps: float | None = None
    chord_density: float | None = None
