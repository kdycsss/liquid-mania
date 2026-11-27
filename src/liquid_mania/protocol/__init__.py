"""Protocol layer: .osu parser/serializer, state machine, events, and audio features."""

from .audio_features import AudioFeatureExtractor
from .events import beatmap_to_events, events_to_beatmap, mirror_event_sequence
from .osu_parser import parse_osu_file, parse_osu_text, serialize_osu, write_osu_file
from .schema import (
    NUM_STATES,
    STATE_EMPTY,
    STATE_LN_HEAD,
    STATE_LN_TAIL,
    STATE_TAP,
    ConditionVector,
    DenseTargets,
    EventSequence,
    ManiaBeatmap,
    ManiaNote,
    TimingPoint,
)
from .state_machine import (
    apply_legality_mask,
    compute_legality_mask,
    step_ln_state,
    validate_event_sequence,
)

__all__ = [
    "STATE_EMPTY",
    "STATE_TAP",
    "STATE_LN_HEAD",
    "STATE_LN_TAIL",
    "NUM_STATES",
    "TimingPoint",
    "ManiaNote",
    "ManiaBeatmap",
    "EventSequence",
    "DenseTargets",
    "ConditionVector",
    "parse_osu_file",
    "parse_osu_text",
    "serialize_osu",
    "write_osu_file",
    "compute_legality_mask",
    "apply_legality_mask",
    "step_ln_state",
    "validate_event_sequence",
    "beatmap_to_events",
    "events_to_beatmap",
    "mirror_event_sequence",
    "AudioFeatureExtractor",
]
