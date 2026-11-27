"""Core schema definitions and constants for Liquid-Mania Protocol v1.0."""

from __future__ import annotations

from dataclasses import dataclass, field
import torch

STATE_EMPTY: int = 0
STATE_TAP: int = 1
STATE_LN_HEAD: int = 2
STATE_LN_TAIL: int = 3
NUM_STATES: int = 4

STYLE_NAMES: tuple[str, ...] = (
    "stream",
    "jumpstream",
    "handstream",
    "chordjack",
    "technical",
    "stamina",
)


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
    notes: list[ManiaNote] = field(default_factory=list)
    timing_points: list[TimingPoint] = field(default_factory=list)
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
    onset_target: torch.Tensor    # (T,) float32
    density_target: torch.Tensor  # (T,) float32
    sv_target: torch.Tensor       # (T,) float32


@dataclass
class ConditionVector:
    keycount: int
    vector: torch.Tensor          # (12,) float32
    star_rating: float
    nps: float
    ln_ratio: float
    chord_density: float
    main_bpm: float
    style_6d: tuple[float, float, float, float, float, float]
