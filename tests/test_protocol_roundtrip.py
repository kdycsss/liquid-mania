from __future__ import annotations

import pytest

from liquid_mania.config import ProtocolConfig
from liquid_mania.protocol import (
    COND_DIM_V11,
    COND_GROUPS,
    STATE_EMPTY,
    STATE_LN_HEAD,
    STATE_LN_TAIL,
    STATE_TAP,
    apply_condition_dropout,
    beatmap_to_events,
    build_condition_vector,
    events_to_beatmap,
    mirror_event_sequence,
    parse_osu_text,
    serialize_osu,
    validate_event_sequence,
)


def _sample_4k_osu_with_corruption() -> str:
    # Includes: taps, LNs, simultaneous LN tail + tap on another lane, BPM change, SV greenline,
    # and a deliberately overlapping note on lane 0 (x=64) inside [1000, 1500].
    return """osu file format v14

[General]
AudioFilename: song.mp3
PreviewTime: 1000
Mode: 3

[Metadata]
Title:Test Track
Artist:Test Artist
Creator:Tester
Version:4K Test

[Difficulty]
HPDrainRate:8
CircleSize:4
OverallDifficulty:8

[TimingPoints]
0,500,4,0,0,100,1,0
1500,-50,4,0,0,100,0,0
2000,333.333333,4,0,0,100,1,0

[HitObjects]
64,192,500,1,0,0:0:0:0:
192,192,500,128,0,1000:0:0:0:0:
64,192,1000,128,0,1500:0:0:0:0:
64,192,1250,1,0,0:0:0:0:
320,192,1000,1,0,0:0:0:0:
448,192,1500,1,0,0:0:0:0:
"""


def _sample_7k_osu() -> str:
    xs = [int((k + 0.5) * 512 / 7) for k in range(7)]
    return f"""osu file format v14

[General]
AudioFilename: audio7k.ogg
Mode: 3

[Metadata]
Title:7K Track
Artist:Artist7K
Creator:Tester
Version:7K Test

[Difficulty]
HPDrainRate:8
CircleSize:7
OverallDifficulty:8

[TimingPoints]
0,400,4,0,0,100,1,0

[HitObjects]
{xs[0]},192,200,1,0,0:0:0:0:
{xs[3]},192,200,128,0,800:0:0:0:0:
{xs[6]},192,500,1,0,0:0:0:0:
{xs[1]},192,800,1,0,0:0:0:0:
{xs[5]},192,1000,128,0,1600:0:0:0:0:
"""


@pytest.mark.parametrize("osu_fn,expected_k", [(_sample_4k_osu_with_corruption, 4), (_sample_7k_osu, 7)])
def test_osu_parse_events_mirror_serialize_roundtrip(osu_fn, expected_k: int) -> None:
    cfg = ProtocolConfig()
    bmap = parse_osu_text(osu_fn())
    assert bmap.keycount == expected_k
    assert bmap.mode == 3

    seq, dense, cond = beatmap_to_events(bmap, num_frames=400, cfg=cfg)
    assert seq.keycount == expected_k
    assert cond.vector.shape == (COND_DIM_V11,)
    assert dense.onset_target.shape == (400,)
    assert dense.sv_target.shape == (400,)

    ok, errs = validate_event_sequence(seq.lane_states, seq.active_ln_mask, require_closed_end=True)
    assert ok, f"Validation failed: {errs}"

    # Mirror augmentation preserves legality and flips columns
    mirrored = mirror_event_sequence(seq)
    ok_m, errs_m = validate_event_sequence(mirrored.lane_states, mirrored.active_ln_mask, require_closed_end=True)
    assert ok_m, f"Mirrored validation failed: {errs_m}"
    assert (mirrored.lane_states[:, 0] == seq.lane_states[:, -1]).all()

    # Reconstruct beatmap -> serialize -> re-parse -> verify exact note match
    rebuilt = events_to_beatmap(
        timestamps_ms=seq.timestamps_ms,
        lane_states=seq.lane_states,
        keycount=expected_k,
        timing_points=bmap.timing_points,
        audio_filename=bmap.audio_filename,
        title=bmap.title,
        artist=bmap.artist,
        version=bmap.version,
    )
    osu_text = serialize_osu(rebuilt)
    reparsed = parse_osu_text(osu_text)

    assert reparsed.keycount == expected_k
    assert len(reparsed.notes) == len(bmap.notes)
    for n1, n2 in zip(bmap.notes, reparsed.notes):
        assert (n1.lane, n1.start_time_ms, n1.end_time_ms, n1.is_ln) == (
            n2.lane,
            n2.start_time_ms,
            n2.end_time_ms,
            n2.is_ln,
        )


def test_corrupted_overlap_removed_and_tail_plus_tap_preserved() -> None:
    bmap = parse_osu_text(_sample_4k_osu_with_corruption())
    # Lane 0 tap at 1250ms overlapped LN [1000, 1500] and must be sanitized out
    lane0_starts = [n.start_time_ms for n in bmap.notes if n.lane == 0]
    assert 1250 not in lane0_starts
    assert 1000 in lane0_starts

    seq, _, _ = beatmap_to_events(bmap, num_frames=300)
    # At t=1000ms: lane 1 ends LN (LN_TAIL), lane 0 starts LN (LN_HEAD), lane 2 taps (TAP)
    idx_1000 = int((seq.timestamps_ms == 1000).nonzero(as_tuple=False).item())
    assert int(seq.lane_states[idx_1000, 0].item()) == STATE_LN_HEAD
    assert int(seq.lane_states[idx_1000, 1].item()) == STATE_LN_TAIL
    assert int(seq.lane_states[idx_1000, 2].item()) == STATE_TAP
    assert int(seq.lane_states[idx_1000, 3].item()) == STATE_EMPTY


def test_optional_condition_vector_and_dropout() -> None:
    empty_cond = build_condition_vector(keycount=4)
    assert empty_cond.vector.shape == (COND_DIM_V11,)
    assert float(empty_cond.vector.abs().sum().item()) == 0.0

    full_cond = build_condition_vector(
        keycount=4,
        star_rating=5.5,
        dan_numeric=7.2,
        dan_is_ln=False,
        ln_ratio=0.12,
        mode_tag="RC",
        core_patterns={"Stream": 0.4, "Chordstream": 0.6},
        subtype_patterns={"Jumpstream": 0.7, "Handstream": 0.3},
        sv_mode="none",
        nps=12.0,
        chord_density=0.25,
        traits={"tournament": True},
    )
    for lo, hi in COND_GROUPS.values():
        assert full_cond.vector[hi - 1].item() == 1.0

    dropped_all = apply_condition_dropout(full_cond.vector, group_drop_prob=0.0, full_drop_prob=1.0)
    assert float(dropped_all.abs().sum().item()) == 0.0

    dropped_groups = apply_condition_dropout(full_cond.vector, group_drop_prob=1.0, full_drop_prob=0.0)
    assert float(dropped_groups.abs().sum().item()) == 0.0
