"""Tests for Wave 1B Canonical Dataset (schema, osu_lossless, dedup, builder, sidecar, loader, packer)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest


# ---------------------------------------------------------------------------
# Helpers for synthetic .osu fixtures & dedup records
# ---------------------------------------------------------------------------


def _make_osu_v14(
    *,
    title: str = "Test Song",
    title_unicode: str = "テスト曲",
    artist: str = "Test Artist",
    artist_unicode: str = "テスト作曲者",
    creator: str = "MapperA",
    version: str = "4K Normal",
    tags: str = "4k mania test",
    beatmap_id: str | None = "123456",
    beatmapset_id: str | None = "654321",
    audio_filename: str = "audio.mp3",
    preview_time: str = "15000",
    sample_set: str = "Soft",
    mode: str = "3",
    cs: str = "4",
    od: str = "8.5",
    hp: str = "7.5",
    timing_lines: list[str] | None = None,
    hit_lines: list[str] | None = None,
) -> bytes:
    if timing_lines is None:
        timing_lines = [
            "500,300,4,2,1,70,1,0",
            "500,-100,4,3,2,60,0,1",
        ]
    if hit_lines is None:
        hit_lines = [
            "64,192,1000,1,0,0:0:0:0:",
            "192,192,1300,128,2,1900:0:0:0:0:",
        ]
    meta_lines = [
        f"Title:{title}",
        f"TitleUnicode:{title_unicode}",
        f"Artist:{artist}",
        f"ArtistUnicode:{artist_unicode}",
        f"Creator:{creator}",
        f"Version:{version}",
        f"Tags:{tags}",
    ]
    if beatmap_id is not None:
        meta_lines.append(f"BeatmapID:{beatmap_id}")
    if beatmapset_id is not None:
        meta_lines.append(f"BeatmapSetID:{beatmapset_id}")

    sections = [
        "osu file format v14",
        "",
        "[General]",
        f"AudioFilename: {audio_filename}",
        f"PreviewTime: {preview_time}",
        f"SampleSet: {sample_set}",
        f"Mode: {mode}",
        "",
        "[Metadata]",
        *meta_lines,
        "",
        "[Difficulty]",
        f"HPDrainRate:{hp}",
        f"CircleSize:{cs}",
        f"OverallDifficulty:{od}",
        "",
        "[TimingPoints]",
        *timing_lines,
        "",
        "[HitObjects]",
        *hit_lines,
        "",
    ]
    return "\n".join(sections).encode("utf-8")


def _make_pattern_notes(n_rows: int, *, step_ms: float = 100.0, mirror: bool = False, seed: int = 1):
    from liquid_mania.v4.dataset.osu_lossless import LosslessNote

    notes: list[LosslessNote] = []
    for i in range(n_rows):
        lane = (i * 7 + seed * 3 + (i // 4)) % 4
        if mirror:
            lane = 3 - lane
        is_ln = (i % 9 == 0)
        t = 1000.0 + i * step_ms
        notes.append(
            LosslessNote(
                start_time_ms=t,
                end_time_ms=t + step_ms if is_ln else t,
                lane=lane,
                is_ln=is_ln,
                hitsound=0,
                normal_set=1,
                addition_set=1,
                sample_index=0,
                volume=100,
                filename=None,
            )
        )
    return notes


# ---------------------------------------------------------------------------
# Group 1: Schema, Lossless .osu v14 / v3–v9 Codec & Shared Helpers
# ---------------------------------------------------------------------------


def test_schema_vocabularies_and_pyarrow_contracts() -> None:
    from liquid_mania.v4.dataset.schema import (
        CHART_MODES_V4,
        DAN_TIERS,
        SOURCE_TIER_PRIORITY,
        STEM_ORDER,
        STYLE_TAGS,
        CanonicalChartMeta,
        CanonicalSongMeta,
        ablation_subset_pa_schema,
        audio_index_pa_schema,
        charts_pa_schema,
        demucs_index_pa_schema,
        events_pa_schema,
        sidecar_pa_schema,
        songs_pa_schema,
        timing_points_pa_schema,
    )

    assert len(DAN_TIERS) == 18
    assert DAN_TIERS[0] == "1st" and DAN_TIERS[9] == "10th" and DAN_TIERS[-1] == "tachyon"
    assert len(STYLE_TAGS) == 11
    assert "polystream" in STYLE_TAGS and "pitch_relevant" in STYLE_TAGS
    assert STEM_ORDER == ("mix", "drums", "bass", "vocals", "other")
    assert SOURCE_TIER_PRIORITY[0] == "dan_single" and SOURCE_TIER_PRIORITY[-1] == "unsubmitted"
    assert CHART_MODES_V4 == ("PURE_RC", "DECO_LN", "HYBRID", "FULL_LN")

    # Verify all PyArrow schemas instantiate with expected columns
    assert set(songs_pa_schema().names) == {
        "audio_sha256", "source_root", "local_blob_relpath", "duration_sec"
    }
    assert "grouped_rows_1ms" in charts_pa_schema().names
    assert "local_blob_relpath" not in charts_pa_schema().names
    assert set(events_pa_schema().names) == {
        "chart_id", "start_time_ms", "end_time_ms", "lane", "is_ln",
        "hitsound", "normal_set", "addition_set", "sample_index", "volume", "filename",
    }
    assert set(timing_points_pa_schema().names) == {
        "chart_id", "tp_order", "time_ms", "beat_length_ms", "meter",
        "sample_set", "sample_index", "volume", "uninherited", "effects",
    }
    assert "chart_mode_v4" in sidecar_pa_schema().names
    assert "offset_bytes" in audio_index_pa_schema().names
    assert set(demucs_index_pa_schema().names) == {
        "audio_sha256", "stem_name", "shard_name", "offset_bytes", "size_bytes", "codec"
    }
    assert set(ablation_subset_pa_schema().names) == {
        "chart_id", "audio_sha256", "cluster_id", "source_tier", "primary_stratum"
    }

    song = CanonicalSongMeta("a" * 64, "lazer", "files/a/aa/" + "a" * 64, 120.5)
    assert song.duration_sec == 120.5
    chart = CanonicalChartMeta(
        chart_id="b" * 64,
        audio_sha256="a" * 64,
        cluster_id="b" * 64,
        pattern_fp="f" * 24,
        split="train",
        source_tier="ranked",
        keycount=4,
        duration_sec=120.5,
        note_count=500,
        grouped_rows_1ms=350,
        ln_ratio=0.1,
        overall_difficulty=8.0,
        hp_drain_rate=8.0,
        preview_time_ms=10000,
        audio_filename="audio.mp3",
        general_sample_set="Normal",
        has_nontrivial_hitsounds=False,
        title="T",
        title_unicode="T",
        artist="A",
        artist_unicode="A",
        creator="C",
        version="V",
        beatmap_id=1,
        beatmapset_id=2,
        source_origin="lazer",
    )
    assert chart.grouped_rows_1ms == 350


def test_osu_lossless_v14_round_trip_edge_cases() -> None:
    from liquid_mania.v4.dataset.osu_lossless import (
        parse_osu_lossless,
        serialize_osu_lossless,
    )

    raw = _make_osu_v14(
        title="Song: With: Colon",
        sample_set="Drum",
        cs="4.0",
        preview_time="15000.0",
        beatmap_id="not-a-guid-int",
        beatmapset_id="-1",
        timing_lines=[
            # Earliest TP at 500 ms with muted volume=0, Drum(3), idx=4; meter<=0 -> 4
            "500.123456,333.333333333,0,3,4,0,1,8",
            # Simultaneous green SV at same timestamp (tp_order=1), Soft(2), idx=7, vol=45, meter=0 preserved
            "500.123456,-50.0,0,2,7,45,0,1",
            # Later redline with out-of-range clamping tests
            "2000.5,285.714285714,7,9,70000,150,1,300",
        ],
        hit_lines=[
            # Negative timestamp BEFORE earliest TP -> inherits earliest TP (idx 0 in (time_ms, tp_order): Drum/4/vol 0)
            "64,192,-250.5,1,0,0:0:0:0:",
            # Note at 500.123456 -> active TP is simultaneous green line (tp_order=1: Soft/7/vol 45)
            "192,192,500.123456,1,6,0:0:0:0:custom_kick.wav",
            # Overlapping same-lane LNs with sub-ms precision
            "320,192,1000.125,128,8,1600.875:1:3:9:80:snare.ogg",
            "320,192,1200.25,128,0,1800.5:0:0:0:0:",
            # Degenerate LN (end <= start) -> repaired to Rice + counted in stats
            "448,192,2500.0,128,4,2490.0:0:0:0:0:",
            # Explicit muted note when active TP has volume=0 (at t=100 < 500)
            "64,192,100.0,1,0,0:0:0:0:",
        ],
    )

    stats: dict[str, int] = {}
    chart = parse_osu_lossless(raw, stats=stats)
    assert stats["repaired_degenerate_lns"] == 1
    assert chart.title == "Song: With: Colon"
    assert chart.beatmap_id is None
    assert chart.beatmapset_id is None
    assert chart.preview_time_ms == 15000
    assert chart.general_sample_set == "Drum"

    # TimingPoints order & clamping
    assert len(chart.timing_points) == 3
    tp0, tp1, tp2 = chart.timing_points
    assert (tp0.tp_order, tp1.tp_order, tp2.tp_order) == (0, 1, 2)
    assert tp0.meter == 4 and tp0.uninherited is True and tp0.volume == 0
    assert tp1.meter == 0 and tp1.uninherited is False and tp1.volume == 45
    assert tp2.sample_set == 3 and tp2.sample_index == 65535 and tp2.volume == 100 and tp2.effects == 255

    # Notes resolution & preservation
    assert len(chart.notes) == 6
    n_neg = chart.notes[0]
    assert n_neg.start_time_ms == pytest.approx(-250.5, abs=1e-6)
    assert n_neg.normal_set == 3 and n_neg.addition_set == 3 and n_neg.sample_index == 4 and n_neg.volume == 0

    n_sim = chart.notes[2]  # t = 500.123456
    assert n_sim.start_time_ms == pytest.approx(500.123456, abs=1e-6)
    assert n_sim.normal_set == 2 and n_sim.addition_set == 2 and n_sim.sample_index == 7 and n_sim.volume == 45
    assert n_sim.filename == "custom_kick.wav"

    # Overlapping LNs preserved verbatim
    ln1, ln2 = chart.notes[3], chart.notes[4]
    assert ln1.lane == 2 and ln2.lane == 2 and ln1.is_ln and ln2.is_ln
    assert ln1.end_time_ms == pytest.approx(1600.875, abs=1e-6)
    assert ln2.start_time_ms == pytest.approx(1200.25, abs=1e-6)
    assert ln1.normal_set == 1 and ln1.addition_set == 3 and ln1.filename == "snare.ogg"

    # Repaired degenerate LN
    n_rep = chart.notes[5]
    assert n_rep.is_ln is False and n_rep.end_time_ms == n_rep.start_time_ms == 2500.0

    # Exact lossless round-trip (including muted vol=0, sub-ms floats, tp_order, overlapping LNs)
    ser = serialize_osu_lossless(chart, include_green_sv=True)
    stats2: dict[str, int] = {}
    chart2 = parse_osu_lossless(ser.encode("utf-8"), stats=stats2)
    assert stats2.get("repaired_degenerate_lns", 0) == 0
    assert chart2 == chart

    # Export mode (include_green_sv=False): strips green SV and maps muted volume 0 -> 1
    ser_no_sv = serialize_osu_lossless(chart, include_green_sv=False)
    chart_no_sv = parse_osu_lossless(ser_no_sv.encode("utf-8"))
    assert all(tp.uninherited for tp in chart_no_sv.timing_points)
    assert chart_no_sv.notes[0].volume == 1


def test_osu_lossless_legacy_v3_v9_defaults_and_parse_errors() -> None:
    from liquid_mania.v4.dataset.osu_lossless import OsuParseError, parse_osu_lossless

    # Legacy minimal columns + missing metadata -> "" (NOT "Unknown")
    legacy = (
        "osu file format v5\n"
        "[General]\n"
        "Mode: 3\n"
        "SampleSet: None\n"
        "[Difficulty]\n"
        "CircleSize: 4\n"
        "[TimingPoints]\n"
        "0,500\n"
        "1000,-100\n"
        "[HitObjects]\n"
        "64,192,1000,1,0\n"
        "192,192,1500,128,2,2000:\n"
    ).encode("utf-8")
    c = parse_osu_lossless(legacy)
    assert c.title == "" and c.artist == "" and c.creator == "" and c.version == "" and c.tags == ""
    assert c.general_sample_set == "Normal"
    assert c.preview_time_ms == -1 and c.overall_difficulty == 8.0 and c.hp_drain_rate == 8.0
    assert len(c.timing_points) == 2
    assert c.timing_points[0].uninherited is True and c.timing_points[0].meter == 4 and c.timing_points[0].volume == 100
    assert c.timing_points[1].uninherited is False
    assert len(c.notes) == 2
    assert c.notes[0].normal_set == 1 and c.notes[0].volume == 100
    assert c.notes[1].is_ln is True and c.notes[1].end_time_ms == 2000.0

    # Non-mania, non-4K, and malformed lines raise OsuParseError with structured reason
    with pytest.raises(OsuParseError) as exc_mode:
        parse_osu_lossless(_make_osu_v14(mode="0"))
    assert exc_mode.value.reason

    with pytest.raises(OsuParseError) as exc_cs:
        parse_osu_lossless(_make_osu_v14(cs="7"))
    assert exc_cs.value.reason

    with pytest.raises(OsuParseError):
        parse_osu_lossless(_make_osu_v14(timing_lines=["only_one_col"]))

    with pytest.raises(OsuParseError):
        parse_osu_lossless(_make_osu_v14(hit_lines=["64,192,1000,1"]))  # < 5 cols

    with pytest.raises(OsuParseError):
        parse_osu_lossless(_make_osu_v14(hit_lines=["64,192,1000,128,0"]))  # truncated LN endTime


def test_nontrivial_hitsounds_and_sanitize_notes_for_sunny() -> None:
    from liquid_mania.v4.dataset.osu_lossless import (
        LosslessNote,
        compute_grouped_rows_1ms,
        compute_has_nontrivial_hitsounds,
        sanitize_notes_for_sunny,
    )

    # Trivial uniform hitsounds -> False
    uniform = [
        LosslessNote(100.0 * i, 100.0 * i, i % 4, False, 0, 1, 1, 0, 80, None)
        for i in range(40)
    ]
    assert compute_has_nontrivial_hitsounds(uniform) is False

    # < 5% variation (1 row out of 40 = 2.5%) -> False
    tiny_var = list(uniform)
    tiny_var[0] = LosslessNote(0.0, 0.0, 0, False, 8, 1, 1, 0, 80, None)
    assert compute_has_nontrivial_hitsounds(tiny_var) is False

    # >= 5% variation via whistle/clap OR volume bin -> True
    rich = list(uniform)
    for k in range(3):  # 3/40 = 7.5% >= 5%
        rich[k] = LosslessNote(100.0 * k, 100.0 * k, k % 4, False, 2, 1, 1, 0, 80, None)
    assert compute_has_nontrivial_hitsounds(rich) is True

    # Chord rows within <= 1.0 ms collapse into single row
    chord_notes = [
        LosslessNote(-10.0, -10.0, 0, False, 0, 1, 1, 0, 80, None),  # negative excluded from grouped_rows_1ms
        LosslessNote(100.0, 100.0, 0, False, 0, 1, 1, 0, 80, None),
        LosslessNote(100.8, 100.8, 1, False, 0, 1, 1, 0, 80, None),
        LosslessNote(200.0, 200.0, 2, False, 0, 1, 1, 0, 80, None),
    ]
    assert compute_grouped_rows_1ms(chord_notes) == 2

    # sanitize_notes_for_sunny: drops < 0, rounds, trims overlapping same-lane LNs, converts e<=s to Rice
    raw_rows = [
        (-5.0, -5.0, 0, False),          # dropped
        (100.4, 250.6, 0, True),         # s=100, e=251 -> trimmed to 199 by next note at 200
        (200.0, 200.0, 0, False),        # s=200, e=200
        (300.0, 300.4, 1, True),         # rounds to s=300, e=300 -> converted to Rice
        (300.0, 400.0, 2, True),         # trimmed by next note at 301 -> e=300 <= 300 -> Rice!
        (301.0, 301.0, 2, False),
    ]
    clean = sanitize_notes_for_sunny(raw_rows)
    assert clean == [
        (100, 199, 0, True),
        (200, 200, 0, False),
        (300, 300, 1, False),
        (300, 300, 2, False),
        (301, 301, 2, False),
    ]


# ---------------------------------------------------------------------------
# Group 3: Dedup, [0.50, 2.00] Rate Regexes, Holdout Manifest & Zero-Leak Split
# ---------------------------------------------------------------------------


def test_rate_regexes_wide_range_and_pattern_fingerprints() -> None:
    from liquid_mania.v4.dataset.dedup import (
        compute_rate_invariant_pattern_fps,
        extract_rate_factor,
        strip_rate_and_normalize,
    )

    assert extract_rate_factor("Song", "Diff 0.5x") == (pytest.approx(0.5), True)
    assert extract_rate_factor("Song", "Diff 1,75x") == (pytest.approx(1.75), True)
    assert extract_rate_factor("Song", "Diff 2.0x") == (pytest.approx(2.0), True)
    assert extract_rate_factor("Song", "Diff 185%") == (pytest.approx(1.85), True)
    assert extract_rate_factor("Song", "Diff 200%") == (pytest.approx(2.0), True)
    assert extract_rate_factor("Song", "Diff (1.8)") == (pytest.approx(1.8), True)
    assert extract_rate_factor("Song", "Diff [0.65]") == (pytest.approx(0.65), True)
    assert extract_rate_factor("Song", "Diff [DT]") == (pytest.approx(1.5), True)
    assert extract_rate_factor("Song", "Regular 4K") == (pytest.approx(1.0), False)

    assert strip_rate_and_normalize("Fastest Crash [1.85x]") == "fastestcrash"
    assert strip_rate_and_normalize("Fastest Crash 190%") == "fastestcrash"
    assert strip_rate_and_normalize("Fastest Crash (1.75)") == "fastestcrash"

    # Rate-invariant & mirror-invariant fingerprints
    n_base = _make_pattern_notes(120, step_ms=100.0, mirror=False, seed=5)
    n_fast = _make_pattern_notes(120, step_ms=55.0, mirror=True, seed=5)
    fp1 = compute_rate_invariant_pattern_fps(n_base)
    fp2 = compute_rate_invariant_pattern_fps(n_fast)
    assert fp1["pattern_fp"] != "" and fp1["pattern_fp"] == fp2["pattern_fp"]
    assert fp1["pattern_mid80_fp"] != "" and fp1["pattern_mid80_fp"] == fp2["pattern_mid80_fp"]
    assert len(fp1["pattern_anchors"]) >= 2 and fp1["pattern_anchors"] == fp2["pattern_anchors"]

    # < 24 rows -> empty ""
    short = _make_pattern_notes(20, step_ms=100.0, seed=5)
    fp_short = compute_rate_invariant_pattern_fps(short)
    assert fp_short["pattern_fp"] == "" and fp_short["pattern_mid80_fp"] == "" and fp_short["pattern_anchors"] == []


def test_dedup_stage_caps_empty_skip_pinned_holdout_and_guards() -> None:
    from liquid_mania.v4.dataset.dedup import (
        assign_splits_and_collapse_rates,
        load_holdout_manifest,
    )

    # Seed manifest exists & validates cleanly
    manifest_path = Path(__file__).resolve().parents[2] / "configs" / "v4" / "benchmark_holdout.yaml"
    seed_manifest = load_holdout_manifest(manifest_path)
    assert seed_manifest.schema_version == 1
    assert 0.0 < seed_manifest.max_holdout_fraction <= 0.05
    assert any(e.id == "fastest_crash" for e in seed_manifest.entries)

    # Invalid manifests fail fast
    with pytest.raises(ValueError):
        load_holdout_manifest({"schema_version": 2, "max_holdout_fraction": 0.05, "entries": []})
    with pytest.raises(ValueError):
        load_holdout_manifest({
            "schema_version": 1,
            "max_holdout_fraction": 0.05,
            "entries": [{"id": "bad", "title_regex": None, "version_regex": None, "audio_sha256": None, "chart_id": None}],
        })

    # Construct a rich multi-stage corpus:
    # 1. Fastest Crash holdout cluster: 1.0x + 1.8x rate clone + another pack variant sharing pattern_fp,
    #    where ONE specific chart_id is pinned -> pinned stays, unpinned rate sibling drops!
    # 2. 15 unrelated songs sharing a generic stream anchor (> 12 pre-clusters -> anchor MUST be skipped!)
    # 3. 18 unrelated songs sharing generic-ish title bucket (> 16 pre-clusters, non-holdout -> NOT merged!)
    # 4. Two charts with empty pattern_fp="" -> MUST NOT merge on ""!
    # 5. Normal multi-rate cluster (0.9x, 1.0x, 1.85x) -> collapses to 1.0x, recomputes cluster_id!
    # 6. Solo rate-tagged chart (1.2x alone) -> kept!
    records: list[dict] = []

    def _rec(
        cid: str,
        aud: str,
        pfp: str,
        *,
        mid80: str = "",
        anchors: list[str] | None = None,
        artist: str = "Artist",
        title: str = "Title",
        artist_u: str = "",
        title_u: str = "",
        version: str = "Normal",
        tier: str = "ranked",
        origin: str = "lazer",
        bid: int | None = 100,
        note_count: int = 400,
    ) -> dict:
        return {
            "chart_id": cid,
            "audio_sha256": aud,
            "pattern_fp": pfp,
            "pattern_mid80_fp": mid80,
            "pattern_anchors": anchors or [],
            "artist": artist,
            "title": title,
            "artist_unicode": artist_u,
            "title_unicode": title_u,
            "version": version,
            "source_tier": tier,
            "source_origin": origin,
            "beatmap_id": bid,
            "note_count": note_count,
        }

    # Holdout: Fastest Crash (pinned chart_id="fc_pinned" + unpinned rate clone "fc_18x" + distinct chart sharing audio)
    records.append(_rec("fc_18x", "aud_fc_18x", "pfp_fc", artist="Camellia", title="Fastest Crash", version="Gamma 1.8x", tier="dan_single"))
    records.append(_rec("fc_pinned", "aud_fc_10x", "pfp_fc", artist="Camellia", title="Fastest Crash", version="Gamma", tier="dan_single"))
    records.append(_rec("fc_other_diff", "aud_fc_10x", "pfp_fc_diff2", artist="Various Artists", title="Dan ~ REFORM ~ TechMap Pack", version="Fastest Crash ~ Gamma ~", tier="dan_single"))

    # Normal rate cluster where earliest chart_id ("000_clone_185x") is a 1.85x clone that gets DROPPED -> cluster_id MUST recompute!
    records.append(_rec("000_clone_185x", "aud_r_185", "pfp_rate_grp", artist="ArtR", title="RateSong 1.85x", version="Hard 185%", tier="graveyard"))
    records.append(_rec("500_native_10x", "aud_r_100", "pfp_rate_grp", artist="ArtR", title="RateSong", version="Hard", tier="ranked"))
    records.append(_rec("900_clone_090x", "aud_r_090", "pfp_rate_grp", artist="ArtR", title="RateSong [0.9x]", version="Hard", tier="loved"))

    # Solo rate-tagged chart -> kept as singleton
    records.append(_rec("solo_rate_12x", "aud_solo", "pfp_solo", artist="SoloArt", title="SoloSong 1.2x", version="1.2x"))

    # Two charts with empty pattern_fp="" -> MUST NOT merge
    records.append(_rec("empty_fp_1", "aud_e1", "", artist="EmptyA", title="EmptyTitleOne", note_count=60))
    records.append(_rec("empty_fp_2", "aud_e2", "", artist="EmptyB", title="EmptyTitleTwo", note_count=60))

    # 15 distinct pre-clusters sharing generic anchors a1, a2 (>12 -> skipped unconditionally!)
    for i in range(15):
        records.append(
            _rec(
                f"gen_anc_{i:02d}",
                f"aud_ga_{i:02d}",
                f"pfp_ga_{i:02d}",
                anchors=["generic_stream_a1", "generic_stream_a2"],
                artist=f"GAArtist{i}",
                title=f"GATitleUnique{i}",
            )
        )

    # 18 distinct pre-clusters sharing same non-holdout artist/title (>16 -> NOT merged!)
    for i in range(18):
        records.append(
            _rec(
                f"big_t_{i:02d}",
                f"aud_bt_{i:02d}",
                f"pfp_bt_{i:02d}",
                artist="SameArtistBig",
                title="SameTitleBig",
            )
        )

    # Enough extra unique clusters so holdout fraction stays <= 0.05 (total surviving >= 60)
    for i in range(40):
        records.append(
            _rec(
                f"extra_{i:02d}",
                f"aud_ex_{i:02d}",
                f"pfp_ex_{i:02d}",
                artist=f"ExArt{i}",
                title=f"ExTitleUnique{i}",
            )
        )

    manifest = load_holdout_manifest(
        {
            "schema_version": 1,
            "max_holdout_fraction": 0.05,
            "entries": [
                {
                    "id": "fastest_crash",
                    "title_regex": r"(?i)fastest\s*crash",
                    "version_regex": r"(?i)fastest\s*crash",
                    "audio_sha256": None,
                    "chart_id": ["fc_pinned"],
                }
            ],
        }
    )

    surviving, report = assign_splits_and_collapse_rates(records, manifest, seed=42)
    assert report["zero_leak_pass"] is True
    assert report["leak_details"] == []
    assert report["holdout_entry_match_counts"] == {"fastest_crash": 2}

    by_id = {r["chart_id"]: r for r in surviving}
    # Pinned holdout kept, unpinned 1.8x sibling dropped; other diff sharing audio kept in holdout
    assert "fc_pinned" in by_id and by_id["fc_pinned"]["split"] == "benchmark_holdout"
    assert "fc_other_diff" in by_id and by_id["fc_other_diff"]["split"] == "benchmark_holdout"
    assert "fc_18x" not in by_id

    # Rate cluster collapsed to 1.0x native AND cluster_id recomputed post-Step-3 (NOT "000_clone_185x"!)
    assert "500_native_10x" in by_id
    assert "000_clone_185x" not in by_id and "900_clone_090x" not in by_id
    assert by_id["500_native_10x"]["cluster_id"] == "500_native_10x"

    # Solo rate kept & empty_fp charts kept in distinct clusters
    assert "solo_rate_12x" in by_id
    assert by_id["empty_fp_1"]["cluster_id"] != by_id["empty_fp_2"]["cluster_id"]

    # Generic >12 anchors did NOT collapse 15 unrelated songs into 1 cluster
    ga_clusters = {by_id[f"gen_anc_{i:02d}"]["cluster_id"] for i in range(15)}
    assert len(ga_clusters) == 15

    # >16 non-holdout title bucket did NOT collapse into 1 cluster
    bt_clusters = {by_id[f"big_t_{i:02d}"]["cluster_id"] for i in range(18)}
    assert len(bt_clusters) == 18

    # Regression: singular 'Various Artist' skipped as generic AND cross-pack 17->16 Stage-D shrinkage stays zero-leak!
    shrink_records = list(records)
    # 16 unique songs + 1 rate clone inside the same Stage-D bucket whose native 1.0x sits outside the bucket -> 17 pre-clusters -> 16 after Step 3!
    shrink_records.append(_rec("outside_native", "aud_out_nat", "pfp_shrink_clone", artist="StandaloneArt", title="StandaloneNative"))
    shrink_records.append(_rec("inside_clone_11x", "aud_in_11x", "pfp_shrink_clone", artist="ShrinkArtist", title="ShrinkBucketTitle", version="1.1x"))
    for i in range(16):
        shrink_records.append(_rec(f"sh_{i:02d}", f"aud_sh_{i:02d}", f"pfp_sh_{i:02d}", artist="ShrinkArtist", title="ShrinkBucketTitle"))
    # Singular 'Various Artist' must NOT merge unrelated songs in Stage D
    shrink_records.append(_rec("va_sing_1", "aud_vas_1", "pfp_vas_1", artist="Various Artist", title="Super Polska Chordjack"))
    shrink_records.append(_rec("va_sing_2", "aud_vas_2", "pfp_vas_2", artist="Various Artist", title="Super Polska Chordjack"))

    surv_sh, rep_sh = assign_splits_and_collapse_rates(shrink_records, manifest, seed=42)
    assert rep_sh["zero_leak_pass"] is True and rep_sh["leak_details"] == []
    by_id_sh = {r["chart_id"]: r for r in surv_sh}
    assert by_id_sh["va_sing_1"]["cluster_id"] != by_id_sh["va_sing_2"]["cluster_id"]
    assert len({by_id_sh[f"sh_{i:02d}"]["split"] for i in range(16)}) == 1

    # Lower guard: typo entry matching 0 surviving charts raises ValueError
    typo_manifest = load_holdout_manifest(
        {
            "schema_version": 1,
            "max_holdout_fraction": 0.05,
            "entries": [{"id": "typo", "title_regex": "NO_SUCH_SONG_XYZ", "version_regex": None, "audio_sha256": None, "chart_id": None}],
        }
    )
    with pytest.raises(ValueError, match="matched 0"):
        assign_splits_and_collapse_rates(records, typo_manifest, seed=42)

    # Upper guard: runaway holdout regex exceeding max_holdout_fraction raises ValueError
    runaway_manifest = load_holdout_manifest(
        {
            "schema_version": 1,
            "max_holdout_fraction": 0.05,
            "entries": [{"id": "runaway", "title_regex": ".*", "version_regex": None, "audio_sha256": None, "chart_id": None}],
        }
    )
    with pytest.raises(ValueError, match="max_holdout_fraction"):
        assign_splits_and_collapse_rates(records, runaway_manifest, seed=42)


def test_step1_ast_import_isolation() -> None:
    import subprocess
    import sys

    v4_root = Path(__file__).resolve().parents[2] / "src" / "liquid_mania" / "v4"
    ds_root = v4_root / "dataset"
    assert ds_root.is_dir()
    step1_paths = (
        v4_root / "__init__.py",
        ds_root / "__init__.py",
        ds_root / "schema.py",
        ds_root / "osu_lossless.py",
        ds_root / "dedup.py",
        ds_root / "build_canonical.py",
    )
    banned = {"torch", "torchaudio", "ncps", "beat_this", "liquid_mania.data", "liquid_mania.protocol"}

    for fpath in step1_paths:
        assert fpath.is_file(), f"Missing {fpath}"
        tree = ast.parse(fpath.read_text(encoding="utf-8"), filename=str(fpath))
        for node in ast.walk(tree):
            mods: list[str] = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods = [node.module] + [f"{node.module}.{a.name}" for a in node.names if a.name != "*"]
            for mod in mods:
                for bad in banned:
                    assert mod != bad and not mod.startswith(f"{bad}."), (
                        f"Banned import {mod!r} in Step-1 module {fpath.name}"
                    )

    # audio_loader.py: zero module-level torch/demucs/huggingface_hub imports; zero ncps/beat_this anywhere
    al_path = ds_root / "audio_loader.py"
    assert al_path.is_file(), f"Missing {al_path}"
    al_tree = ast.parse(al_path.read_text(encoding="utf-8"), filename=str(al_path))
    for node in ast.walk(al_tree):
        mods = (
            [a.name for a in node.names]
            if isinstance(node, ast.Import)
            else ([node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
        )
        for mod in mods:
            assert mod.split(".")[0] not in {"ncps", "beat_this"}, f"Banned import {mod!r} in audio_loader.py"
    for top_node in al_tree.body:
        mods = (
            [a.name for a in top_node.names]
            if isinstance(top_node, ast.Import)
            else ([top_node.module] if isinstance(top_node, ast.ImportFrom) and top_node.module else [])
        )
        for mod in mods:
            assert mod.split(".")[0] not in {"torch", "torchaudio", "demucs", "huggingface_hub"}, (
                f"Module-level lazy-only import {mod!r} in audio_loader.py"
            )

    # Runtime subprocess isolation check: clean interpreter importing Step-1 + AudioLoader
    # must NEVER pull torch, torchaudio, demucs, huggingface_hub, ncps, beat_this, protocol, or data.
    code = (
        "import sys; "
        "import liquid_mania.v4, liquid_mania.v4.dataset, "
        "liquid_mania.v4.dataset.schema, liquid_mania.v4.dataset.osu_lossless, "
        "liquid_mania.v4.dataset.dedup, liquid_mania.v4.dataset.build_canonical, "
        "liquid_mania.v4.dataset.audio_loader; "
        "bad = [m for m in ('torch','torchaudio','demucs','huggingface_hub','ncps','beat_this',"
        "'liquid_mania.protocol','liquid_mania.data') if m in sys.modules]; "
        "assert not bad, f'Leaked runtime imports: {bad}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30.0)
    assert proc.returncode == 0, f"Runtime isolation failed: {proc.stderr}"


# ---------------------------------------------------------------------------
# Group 2: Two-Pass Streaming Canonical Builder, AI Quarantine & .osz Security
# ---------------------------------------------------------------------------


def _write_wav_fixture(path: Path, *, duration_sec: float, sr: int = 48000, stereo: bool = False, freq_hz: float = 440.0) -> None:
    import math
    import struct
    import wave

    n_samples = int(round(duration_sec * sr))
    n_ch = 2 if stereo else 1
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(n_ch)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        chunk = 4096
        for start in range(0, n_samples, chunk):
            end = min(n_samples, start + chunk)
            buf = bytearray()
            for i in range(start, end):
                v_l = int(round(12000.0 * math.sin(2.0 * math.pi * freq_hz * i / sr)))
                if stereo:
                    v_r = int(round(12000.0 * math.cos(2.0 * math.pi * (freq_hz * 1.25) * i / sr)))
                    buf.extend(struct.pack("<hh", v_l, v_r))
                else:
                    buf.extend(struct.pack("<h", v_l))
            wf.writeframes(bytes(buf))


def _make_dense_hit_lines(n_notes: int = 80, step_ms: float = 200.0, seed: int = 1) -> list[str]:
    out = []
    for i in range(n_notes):
        lane = (i * 5 + seed * 3 + (i // 3)) % 4
        x = int((lane + 0.5) * 128)
        t = 1000.0 + i * step_ms
        out.append(f"{x},192,{t:.3f},1,0,0:0:0:0:")
    return out


def test_build_canonical_ai_quarantine_osz_security_redlines_and_dry_run(tmp_path: Path) -> None:
    import zipfile
    import pyarrow.parquet as pq
    from liquid_mania.v4.dataset.build_canonical import (
        build_canonical_dataset,
        classify_source_tier,
        is_ai_quarantined,
    )
    from liquid_mania.v4.dataset.osu_lossless import parse_osu_lossless

    # AI quarantine unit checks: rejects tool/AI maps, preserves legitimate "Ai" mapper
    c_ai_mapperator = parse_osu_lossless(_make_osu_v14(creator="Mapperatorinator", title="audio", hit_lines=_make_dense_hit_lines(60)))
    assert is_ai_quarantined(c_ai_mapperator, source_origin="lazer") is True

    c_ai_title = parse_osu_lossless(_make_osu_v14(creator="Someone", title="Liquid-Mania Generated", hit_lines=_make_dense_hit_lines(60)))
    assert is_ai_quarantined(c_ai_title, source_origin="lazer") is True

    c_legit_ai = parse_osu_lossless(_make_osu_v14(creator="Ai", title="Sakura (Ai)", tags="jpop anime 4k", hit_lines=_make_dense_hit_lines(60)))
    assert is_ai_quarantined(c_legit_ai, source_origin="lazer") is False

    c_ai_tagged = parse_osu_lossless(_make_osu_v14(creator="Ai", title="Test", tags="ai 4k", hit_lines=_make_dense_hit_lines(60)))
    assert is_ai_quarantined(c_ai_tagged, source_origin="lazer") is True

    # source_tier precedence checks
    assert classify_source_tier("Dan ~ REFORM ~ Gamma", "Fastest Crash", "yzuio", "", "unsubmitted") == "dan_single"
    assert classify_source_tier("Some Song", "Tech Map Pack", "Mapper", "", "graveyard") == "tech_pack"
    assert classify_source_tier("Some Song", "4KWC Finals", "Mapper", "", "graveyard") == "tournament"
    assert classify_source_tier("Some Song", "Normal", "Mapper", "", "ranked") == "ranked"
    assert classify_source_tier("Some Song", "Normal", "Mapper", "", "locally_modified") == "unsubmitted"

    # Build a realistic mini exports_dir with:
    # - valid Dan ~ REFORM ~ Gamma (Marathon) single-song (35 s -> retained!)
    # - valid normal song (32 s -> retained!)
    # - AI-generated song (quarantined!)
    # - Delete junk diff (skipped!)
    # - Chart with ONLY invalid bl < 30.0 ms redline (skipped!)
    # - Zip Slip member (skipped -> zip_slip!)
    # - Unpacked directory + .osk file (ignored!)
    exports_dir = tmp_path / "exports"
    exports_dir.mkdir()
    (exports_dir / "unpacked_folder").mkdir()
    (exports_dir / "unpacked_folder" / "ignored.osu").write_bytes(_make_osu_v14())
    (exports_dir / "skin.osk").write_bytes(b"not-an-osz")

    wav_a = tmp_path / "a.wav"
    wav_b = tmp_path / "b.wav"
    wav_c = tmp_path / "c.wav"
    _write_wav_fixture(wav_a, duration_sec=35.0, sr=48000, freq_hz=330.0)
    _write_wav_fixture(wav_b, duration_sec=32.0, sr=48000, freq_hz=550.0)
    _write_wav_fixture(wav_c, duration_sec=33.0, sr=48000, freq_hz=660.0)

    osz1 = exports_dir / "Dan_Reform_Pack.osz"
    with zipfile.ZipFile(osz1, "w") as zf:
        zf.writestr("sub/fc.wav", wav_a.read_bytes())
        zf.writestr("song2.wav", wav_b.read_bytes())
        zf.writestr("song3.wav", wav_c.read_bytes())
        # 1. Fastest Crash ~ Gamma ~ (Marathon) <= 360s -> RETAINED in benchmark_holdout
        zf.writestr(
            "sub/Fastest Crash [Gamma (Marathon)].osu",
            _make_osu_v14(
                title="Dan ~ REFORM ~ TechMap Pack",
                title_unicode="",
                artist="Various Artists",
                artist_unicode="",
                version="Fastest Crash ~ Gamma ~ (Marathon)",
                audio_filename="fc.wav",
                timing_lines=["514,285.714,4,2,0,80,1,0", "514,-100,4,2,0,80,0,1"],
                hit_lines=_make_dense_hit_lines(80, seed=1),
            ),
        )
        # 2. Normal chart with simultaneous red+green TPs -> RETAINED
        zf.writestr(
            "Normal Song [4K Hard].osu",
            _make_osu_v14(
                title="Alpha Melody",
                title_unicode="",
                artist="ArtistOne",
                artist_unicode="",
                version="4K Hard",
                audio_filename="song2.wav",
                timing_lines=["1000,350,4,1,0,90,1,0", "1000,-50,4,2,0,70,0,1", "5000,300,4,1,0,95,1,0"],
                hit_lines=_make_dense_hit_lines(75, seed=2),
            ),
        )
        # 3. Second normal chart -> RETAINED
        zf.writestr(
            "Beta Song [4K Insane].osu",
            _make_osu_v14(
                title="Beta Rhythm",
                title_unicode="",
                artist="ArtistTwo",
                artist_unicode="",
                version="4K Insane",
                audio_filename="song3.wav",
                timing_lines=["500,400,4,1,0,100,1,0"],
                hit_lines=_make_dense_hit_lines(70, seed=3),
            ),
        )
        # 4. AI chart -> quarantined
        zf.writestr(
            "AI Map [Liquid-Mania].osu",
            _make_osu_v14(
                title="AI Track",
                artist="Bot",
                creator="Mapperatorinator",
                version="AI",
                audio_filename="song2.wav",
                hit_lines=_make_dense_hit_lines(70, seed=4),
            ),
        )
        # 5. Delete junk diff -> skipped
        zf.writestr(
            "Junk [DELETE ME].osu",
            _make_osu_v14(title="Junk", version="DELETE ME", audio_filename="song2.wav", hit_lines=_make_dense_hit_lines(70, seed=5)),
        )
        # 6. Invalid redline only (bl = 5.0 ms > 2000 BPM) -> skipped
        zf.writestr(
            "BadBPM [SV].osu",
            _make_osu_v14(
                title="BadBPM",
                artist="Gimmick",
                version="SV",
                audio_filename="song2.wav",
                timing_lines=["0,5.0,4,1,0,100,1,0"],
                hit_lines=_make_dense_hit_lines(70, seed=6),
            ),
        )
        # 7. Zip Slip member -> skipped
        zf.writestr("../evil_escape.osu", _make_osu_v14(title="Evil", audio_filename="song2.wav", hit_lines=_make_dense_hit_lines(70, seed=7)))

    # Corrupt .osz archive -> archive_invalid skip
    (exports_dir / "broken.osz").write_bytes(b"not a valid zip file")

    manifest_path = tmp_path / "holdout.yaml"
    manifest_path.write_text(
        "schema_version: 1\n"
        "max_holdout_fraction: 0.50\n"
        "entries:\n"
        "  - id: fastest_crash\n"
        "    title_regex: \"(?i)fastest\\\\s*crash\"\n"
        "    version_regex: \"(?i)fastest\\\\s*crash\"\n"
        "    audio_sha256: null\n"
        "    chart_id: null\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "canonical_out"
    dry_scratch = tmp_path / "canonical_out.dryrun_tmp"

    # Dry run: MUST NOT create out_dir and MUST clean dry_scratch!
    dry_report = build_canonical_dataset(
        lazer_dir=None,
        exports_dir=exports_dir,
        holdout_manifest_path=manifest_path,
        out_dir=out_dir,
        dry_run=True,
        seed=42,
    )
    assert not out_dir.exists()
    assert not dry_scratch.exists()
    assert dry_report["zero_leak_pass"] is True
    assert dry_report["retained_canonical_charts"] == 3
    assert dry_report["skip_reasons"].get("ai_quarantine", 0) == 1
    assert dry_report["skip_reasons"].get("delete_diff", 0) == 1
    assert dry_report["skip_reasons"].get("no_valid_redline", 0) == 1
    assert dry_report["skip_reasons"].get("zip_slip", 0) == 1
    assert dry_report["skip_reasons"].get("archive_invalid", 0) == 1

    # Real build: materializes Parquet + extra_blobs + build_report.json with global (chart_id, tp_order) sort
    report = build_canonical_dataset(
        lazer_dir=None,
        exports_dir=exports_dir,
        holdout_manifest_path=manifest_path,
        out_dir=out_dir,
        dry_run=False,
        seed=42,
    )
    assert report["zero_leak_pass"] is True
    assert report["retained_canonical_charts"] == 3
    assert (out_dir / "songs.parquet").is_file()
    assert (out_dir / "charts.parquet").is_file()
    assert (out_dir / "timing_points.parquet").is_file()
    assert (out_dir / "events_train.parquet").is_file()
    assert (out_dir / "events_val.parquet").is_file()
    assert (out_dir / "events_benchmark_holdout.parquet").is_file()
    assert (out_dir / "build_report.json").is_file()
    assert not (out_dir / "_tmp").exists()

    tps_tbl = pq.read_table(out_dir / "timing_points.parquet")
    tp_keys = list(zip(tps_tbl["chart_id"].to_pylist(), tps_tbl["tp_order"].to_pylist()))
    assert tp_keys == sorted(tp_keys)

    songs_tbl = pq.read_table(out_dir / "songs.parquet")
    assert songs_tbl.num_rows == 3
    for rel in songs_tbl["local_blob_relpath"].to_pylist():
        assert rel.startswith("extra_blobs/") and "\\" not in rel
        assert (out_dir / rel).is_file()


# ---------------------------------------------------------------------------
# Group 5A: AudioLoader & Shared Genuine-Stereo D1 Helpers
# ---------------------------------------------------------------------------


def test_audio_loader_local_webdataset_demucs_and_env_redirection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import io
    import os
    import sys
    import tarfile
    import types
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    from liquid_mania.v4.dataset.audio_loader import (
        AudioLoader,
        decode_file_mono_48k,
        decode_file_stereo_44k1,
        separate_stereo_44k1_to_4stems_48k,
    )
    from liquid_mania.v4.dataset.schema import (
        STEM_ORDER,
        audio_index_pa_schema,
        demucs_index_pa_schema,
        songs_pa_schema,
    )

    wav_st = tmp_path / "stereo_2s.wav"
    _write_wav_fixture(wav_st, duration_sec=2.0, sr=44100, stereo=True, freq_hz=440.0)

    mono = decode_file_mono_48k(wav_st)
    assert mono.ndim == 1 and mono.dtype == np.float32
    assert abs(mono.shape[0] - 96000) <= 200

    stereo = decode_file_stereo_44k1(wav_st)
    assert stereo.ndim == 2 and stereo.shape[0] == 2 and stereo.dtype == np.float32
    assert abs(stereo.shape[1] - 88200) <= 200
    # Channels must be genuinely distinct (sine vs cosine at different frequencies)
    assert float(np.mean(np.abs(stereo[0] - stereo[1]))) > 0.05

    # max_duration_sec DoS guard raises ValueError
    with pytest.raises(ValueError):
        decode_file_mono_48k(wav_st, max_duration_sec=1.0)
    with pytest.raises(ValueError):
        decode_file_stereo_44k1(wav_st, max_duration_sec=1.0)

    # Local ref AudioLoader (extra_blobs only -> lazer_dir=None allowed!)
    sha = "a" * 64
    can_dir = tmp_path / "can"
    blob_rel = f"extra_blobs/{sha[0]}/{sha[:2]}/{sha}"
    blob_path = can_dir / blob_rel
    blob_path.parent.mkdir(parents=True, exist_ok=True)
    blob_path.write_bytes(wav_st.read_bytes())
    pq.write_table(
        pa.Table.from_pylist(
            [{"audio_sha256": sha, "source_root": "extra_blobs", "local_blob_relpath": blob_rel, "duration_sec": 2.0}],
            schema=songs_pa_schema(),
        ),
        can_dir / "songs.parquet",
    )

    with AudioLoader(mode="local_ref", canonical_dir=can_dir, lazer_dir=None) as loader:
        assert loader.has_audio(sha) is True
        assert loader.has_audio("b" * 64) is False
        assert loader.has_demucs(sha) is False
        m1 = loader.load_mono_48k(sha)
        s1 = loader.load_stereo_44k1(sha)
        assert m1.ndim == 1 and s1.shape[0] == 2
        with pytest.raises(KeyError):
            loader.load_5ch_48k(sha)

    # WebDataset AudioLoader with canonical_dir=None + PAX-safe TarInfo.offset_data + 4-stem Demucs
    wds_dir = tmp_path / "wds"
    dem_dir = tmp_path / "dem"
    wds_dir.mkdir()
    dem_dir.mkdir()

    shard_path = wds_dir / "shard_0000.tar"
    raw_wav = wav_st.read_bytes()
    with tarfile.open(shard_path, "w", format=tarfile.PAX_FORMAT) as tf:
        ti = tarfile.TarInfo(name=f"{sha}.wav")
        ti.size = len(raw_wav)
        tf.addfile(ti, io.BytesIO(raw_wav))
    with tarfile.open(shard_path, "r") as tf:
        m_info = tf.getmember(f"{sha}.wav")
        off_mix, sz_mix = m_info.offset_data, m_info.size

    pq.write_table(
        pa.Table.from_pylist(
            [{"audio_sha256": sha, "shard_name": "shard_0000.tar", "offset_bytes": off_mix, "size_bytes": sz_mix, "codec": "wav_test"}],
            schema=audio_index_pa_schema(),
        ),
        wds_dir / "audio_index.parquet",
    )

    dem_shard = dem_dir / "demucs_shard_0000.tar"
    dem_rows = []
    with tarfile.open(dem_shard, "w", format=tarfile.PAX_FORMAT) as tf:
        for stem in STEM_ORDER[1:]:
            ti = tarfile.TarInfo(name=f"{sha}.{stem}.wav")
            ti.size = len(raw_wav)
            tf.addfile(ti, io.BytesIO(raw_wav))
    with tarfile.open(dem_shard, "r") as tf:
        for stem in STEM_ORDER[1:]:
            mi = tf.getmember(f"{sha}.{stem}.wav")
            dem_rows.append(
                {
                    "audio_sha256": sha,
                    "stem_name": stem,
                    "shard_name": "demucs_shard_0000.tar",
                    "offset_bytes": mi.offset_data,
                    "size_bytes": mi.size,
                    "codec": "wav_test",
                }
            )
    pq.write_table(pa.Table.from_pylist(dem_rows, schema=demucs_index_pa_schema()), dem_dir / "demucs_index.parquet")

    with AudioLoader(mode="webdataset", canonical_dir=None, webdataset_dir=wds_dir, demucs_dir=dem_dir) as wloader:
        assert wloader.has_audio(sha) is True
        assert wloader.has_demucs(sha) is True
        st5 = wloader.load_5ch_48k(sha)
        assert st5.shape[0] == 5 and st5.dtype == np.float32
        assert st5.shape[1] == wloader.load_mono_48k(sha).shape[0]

    # Verify separate_stereo_44k1_to_4stems_48k:
    # - raises ValueError when torch_home & TORCH_HOME unset
    # - redirects TORCH_HOME, HF_HOME, HF_HUB_CACHE, huggingface_hub.constants
    # - calls model.to(resolved_device) and reorders strictly by model.sources.index(stem) (vocals vs other!)
    monkeypatch.delenv("TORCH_HOME", raising=False)
    with pytest.raises(ValueError, match="TORCH_HOME"):
        separate_stereo_44k1_to_4stems_48k(stereo[:, :4410], torch_home=None)

    fake_hf_const = types.ModuleType("huggingface_hub.constants")
    fake_hf_const.HF_HOME = "C:/old_hf"
    fake_hf_const.HF_HUB_CACHE = "C:/old_hub"
    fake_hf = types.ModuleType("huggingface_hub")
    fake_hf.constants = fake_hf_const

    moved_devices: list[str] = []
    recorded_shifts: list[int] = []

    class _FakeModel:
        # Deliberately swap vocals & other vs STEM_ORDER[1:] ("drums","bass","vocals","other")!
        sources = ["drums", "bass", "other", "vocals"]

        def to(self, dev):
            moved_devices.append(str(dev))
            return self

        def eval(self):
            return self

    fake_pretrained = types.ModuleType("demucs.pretrained")
    fake_pretrained.get_model = lambda name: _FakeModel()

    fake_apply = types.ModuleType("demucs.apply")

    def _fake_apply_model(model, wav, *, shifts=1, split=True, overlap=0.25, progress=False, device="cpu"):
        import torch
        recorded_shifts.append(shifts)
        b, c, t = wav.shape
        out = torch.zeros((b, 4, c, t), dtype=torch.float32)
        # Distinct constant values matching model.sources = ["drums"=0.1, "bass"=0.2, "other"=0.3, "vocals"=0.4]
        out[:, 0] = 0.1
        out[:, 1] = 0.2
        out[:, 2] = 0.3
        out[:, 3] = 0.4
        return out

    fake_apply.apply_model = _fake_apply_model
    fake_demucs = types.ModuleType("demucs")
    fake_demucs.pretrained = fake_pretrained
    fake_demucs.apply = fake_apply

    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)
    monkeypatch.setitem(sys.modules, "huggingface_hub.constants", fake_hf_const)
    monkeypatch.setitem(sys.modules, "demucs", fake_demucs)
    monkeypatch.setitem(sys.modules, "demucs.pretrained", fake_pretrained)
    monkeypatch.setitem(sys.modules, "demucs.apply", fake_apply)

    th_dir = tmp_path / "torch_cache"
    stems_48k = separate_stereo_44k1_to_4stems_48k(
        stereo[:, :4410],
        target_len_48k=4800,
        device="auto",
        torch_home=th_dir,
        offload_to_cpu=True,
    )
    assert stems_48k.shape == (4, 4800) and stems_48k.dtype == np.float32
    assert recorded_shifts == [0]
    assert len(moved_devices) >= 1
    assert Path(os.environ["TORCH_HOME"]) == th_dir
    assert Path(os.environ["HF_HOME"]) == th_dir / "huggingface"
    assert Path(os.environ["HF_HUB_CACHE"]) == th_dir / "huggingface" / "hub"
    assert Path(os.environ["HUGGINGFACE_HUB_CACHE"]) == th_dir / "huggingface" / "hub"
    assert Path(fake_hf_const.HF_HOME) == th_dir / "huggingface"
    assert Path(fake_hf_const.HF_HUB_CACHE) == th_dir / "huggingface" / "hub"
    # Verify STEM_ORDER[1:] = ("drums", "bass", "vocals", "other") -> interior means [0.1, 0.2, 0.4, 0.3]!
    mid = slice(800, 4000)
    assert float(np.mean(stems_48k[0, mid])) == pytest.approx(0.1, abs=0.01)
    assert float(np.mean(stems_48k[1, mid])) == pytest.approx(0.2, abs=0.01)
    assert float(np.mean(stems_48k[2, mid])) == pytest.approx(0.4, abs=0.01)  # vocals!
    assert float(np.mean(stems_48k[3, mid])) == pytest.approx(0.3, abs=0.01)  # other!

    # Pickle round-trip (Windows spawn worker safety) & concurrent ThreadPoolExecutor reads
    import pickle
    from concurrent.futures import ThreadPoolExecutor

    loader_orig = AudioLoader(mode="webdataset", canonical_dir=None, webdataset_dir=wds_dir, demucs_dir=dem_dir)
    loader_unpickled = pickle.loads(pickle.dumps(loader_orig))
    with ThreadPoolExecutor(max_workers=4) as tpool:
        futs = [tpool.submit(loader_unpickled.load_mono_48k, sha) for _ in range(4)]
        outs = [f.result() for f in futs]
    assert all(o.shape == outs[0].shape and np.allclose(o, outs[0]) for o in outs)

    # Boundary validation on Parquet index paths, source_root, and tar bounds
    bad_wds = tmp_path / "bad_wds"
    bad_wds.mkdir()
    pq.write_table(
        pa.Table.from_pylist(
            [{"audio_sha256": sha, "shard_name": "../escape.tar", "offset_bytes": 0, "size_bytes": 16, "codec": "x"}],
            schema=audio_index_pa_schema(),
        ),
        bad_wds / "audio_index.parquet",
    )
    with pytest.raises(ValueError, match="traversal"):
        AudioLoader(mode="webdataset", canonical_dir=None, webdataset_dir=bad_wds)

    pq.write_table(
        pa.Table.from_pylist(
            [{"audio_sha256": sha, "shard_name": "shard_0000.tar", "offset_bytes": 0, "size_bytes": -1, "codec": "x"}],
            schema=audio_index_pa_schema(),
        ),
        bad_wds / "audio_index.parquet",
    )
    with pytest.raises(ValueError, match="size_bytes"):
        AudioLoader(mode="webdataset", canonical_dir=None, webdataset_dir=bad_wds)

    bad_can = tmp_path / "bad_can"
    bad_can.mkdir()
    pq.write_table(
        pa.Table.from_pylist(
            [{"audio_sha256": sha, "source_root": "unknown_root", "local_blob_relpath": "a/b", "duration_sec": 2.0}],
            schema=songs_pa_schema(),
        ),
        bad_can / "songs.parquet",
    )
    with pytest.raises(ValueError, match="source_root"):
        AudioLoader(mode="local_ref", canonical_dir=bad_can)

    pq.write_table(
        pa.Table.from_pylist(
            [{"audio_sha256": sha, "source_root": "extra_blobs", "local_blob_relpath": "../secret", "duration_sec": 2.0}],
            schema=songs_pa_schema(),
        ),
        bad_can / "songs.parquet",
    )
    with pytest.raises(ValueError, match="traversal"):
        AudioLoader(mode="local_ref", canonical_dir=bad_can)


# ---------------------------------------------------------------------------
# Group 6: Real-Corpus Regression (100 Random Real 4K .osu Lossless Round-Trip)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not Path(r"F:\osufile\files").is_dir(),
    reason=r"F:\osufile\files not available in this environment",
)
def test_real_corpus_100_random_osu_semantic_lossless_round_trip() -> None:
    import math
    import random
    from liquid_mania.v4.dataset.osu_lossless import (
        OsuParseError,
        parse_osu_lossless,
        serialize_osu_lossless,
    )

    lazer_files = Path(r"F:\osufile\files")
    canonical_charts = Path(r"E:\liquid_mania_v4\canonical\charts.parquet")
    candidate_paths: list[Path] = []

    if canonical_charts.is_file():
        import pyarrow.parquet as pq

        tbl = pq.read_table(canonical_charts, columns=["chart_id", "source_origin"])
        for cid, origin in zip(tbl["chart_id"].to_pylist(), tbl["source_origin"].to_pylist()):
            if origin == "lazer":
                h = str(cid).lower()
                p = lazer_files / h[0] / h[:2] / h
                if p.is_file():
                    candidate_paths.append(p)
        rng = random.Random(42)
        rng.shuffle(candidate_paths)
        sample_paths = candidate_paths[:100]
    else:
        # Fallback scan: sample 100 valid 4K .osu files directly from read-only F:\osufile\files
        sample_paths = []
        for sub1 in sorted(lazer_files.iterdir()):
            if not sub1.is_dir():
                continue
            for sub2 in sorted(sub1.iterdir()):
                if not sub2.is_dir():
                    continue
                for blob in sorted(sub2.iterdir()):
                    if not blob.is_file() or blob.stat().st_size > 2_000_000:
                        continue
                    with open(blob, "rb") as fh:
                        head = fh.read(32)
                    if b"osu file format" not in head:
                        continue
                    try:
                        parse_osu_lossless(blob.read_bytes())
                    except OsuParseError:
                        continue
                    sample_paths.append(blob)
                    if len(sample_paths) >= 100:
                        break
                if len(sample_paths) >= 100:
                    break
            if len(sample_paths) >= 100:
                break

    assert len(sample_paths) == 100, f"Expected 100 real 4K .osu files, found {len(sample_paths)}"

    for osu_path in sample_paths:
        raw = osu_path.read_bytes()
        c1 = parse_osu_lossless(raw)
        ser = serialize_osu_lossless(c1, include_green_sv=True)
        c2 = parse_osu_lossless(ser.encode("utf-8"))

        assert c2.title == c1.title
        assert c2.title_unicode == c1.title_unicode
        assert c2.artist == c1.artist
        assert c2.artist_unicode == c1.artist_unicode
        assert c2.creator == c1.creator
        assert c2.version == c1.version
        assert c2.tags == c1.tags
        assert c2.beatmap_id == c1.beatmap_id
        assert c2.beatmapset_id == c1.beatmapset_id
        assert c2.audio_filename == c1.audio_filename
        assert c2.preview_time_ms == c1.preview_time_ms
        assert c2.general_sample_set == c1.general_sample_set
        assert math.isclose(c2.overall_difficulty, c1.overall_difficulty, abs_tol=1e-6)
        assert math.isclose(c2.hp_drain_rate, c1.hp_drain_rate, abs_tol=1e-6)
        assert c2.keycount == c1.keycount == 4

        assert len(c2.timing_points) == len(c1.timing_points)
        for tp1, tp2 in zip(c1.timing_points, c2.timing_points):
            assert tp2.tp_order == tp1.tp_order
            assert math.isclose(tp2.time_ms, tp1.time_ms, abs_tol=1e-6)
            assert math.isclose(tp2.beat_length_ms, tp1.beat_length_ms, abs_tol=1e-9)
            assert (tp2.meter, tp2.sample_set, tp2.sample_index, tp2.volume, tp2.uninherited, tp2.effects) == (
                tp1.meter, tp1.sample_set, tp1.sample_index, tp1.volume, tp1.uninherited, tp1.effects
            )

        assert len(c2.notes) == len(c1.notes)
        for n1, n2 in zip(c1.notes, c2.notes):
            assert math.isclose(n2.start_time_ms, n1.start_time_ms, abs_tol=1e-6)
            assert math.isclose(n2.end_time_ms, n1.end_time_ms, abs_tol=1e-6)
            assert (n2.lane, n2.is_ln, n2.hitsound, n2.normal_set, n2.addition_set, n2.sample_index, n2.volume, n2.filename) == (
                n1.lane, n1.is_ln, n1.hitsound, n1.normal_set, n1.addition_set, n1.sample_index, n1.volume, n1.filename
            )


# ---------------------------------------------------------------------------
# Group 4: Audio-Free Sidecar v4, STYLE_TAGS & Stratified ablation_subset_2k
# ---------------------------------------------------------------------------


def test_sidecar_dan_override_grid_tags_ablation_and_mma_fallbacks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json
    import subprocess
    import pyarrow as pa
    import pyarrow.parquet as pq

    from liquid_mania.v4.dataset import build_sidecar as bs
    from liquid_mania.v4.dataset.osu_lossless import LosslessNote, LosslessTimingPoint
    from liquid_mania.v4.dataset.schema import (
        charts_pa_schema,
        events_pa_schema,
        timing_points_pa_schema,
    )

    # 1. Half-up rc_dan_numeric discretization
    assert bs.discretize_rc_dan_numeric(None) is None
    assert bs.discretize_rc_dan_numeric(0.4) is None
    assert bs.discretize_rc_dan_numeric(0.6) == "1st"
    assert bs.discretize_rc_dan_numeric(10.4) == "10th"
    assert bs.discretize_rc_dan_numeric(10.6) == "alpha"
    assert bs.discretize_rc_dan_numeric(13.6) == "delta"
    assert bs.discretize_rc_dan_numeric(17.6) == "tachyon"

    # 2. Priority-outer dan_single Dan-Title override (incl. plural/extended track-slot exclusions)
    assert bs.extract_dan_title_override("dan_single", "Dan ~ REFORM ~ Gamma", "1st Song - Fastest Crash") == "gamma"
    assert bs.extract_dan_title_override("dan_single", "Dan ~ REFORM ~ MissingMap", "Endless Dream ~ 3rd ~") == "3rd"
    assert bs.extract_dan_title_override("dan_single", "Dan ~ REFORM ~ Pack 2025", "1st Song - Track 2025") is None
    assert bs.extract_dan_title_override("dan_single", "Dan ~ REFORM ~ Pack", "1st Version") is None
    assert bs.extract_dan_title_override("dan_single", "Dan ~ REFORM ~ Pack", "2nd Tracks - 3rd Songs") is None
    assert bs.extract_dan_title_override("dan_single", "Dan ~ REFORM ~ Gamma", "Fastest Crash 1.15x ~ Gamma ~") is None
    assert bs.extract_dan_title_override("ranked", "Dan ~ REFORM ~ Gamma", "Fastest Crash ~ Gamma ~") is None

    # 3. Unified _RedlineGrid (bl >= 30.0 ms), dominant_bpm, polystream, and DECO_LN
    tps = [
        LosslessTimingPoint(0, 0.0, 300.0, 4, 1, 0, 100, True, 0),
        LosslessTimingPoint(1, 2000.0, 10.0, 4, 1, 0, 100, True, 0),    # > 2000 BPM filtered
        LosslessTimingPoint(2, 5000.0, 250.0, 4, 1, 0, 100, True, 0),   # 240 BPM
    ]
    grid = bs._RedlineGrid(tps)
    assert len(grid.times) == 2
    assert grid.dominant_bpm(1000.0, 40000.0, 50.0) == pytest.approx(240.0, abs=0.01)

    poly_notes = [
        LosslessNote(i * 300.0 + (k / 5.0) * 300.0, i * 300.0 + (k / 5.0) * 300.0, k % 4, False, 0, 1, 1, 0, 100)
        for i in range(10) for k in range(5)
    ]
    assert bs.compute_non_duple_row_fraction(poly_notes, bs._RedlineGrid([tps[0]])) > 0.70

    # All 4 chart_mode_v4 classes + 0.0 on ln_count == 0
    pure_rc_notes = [LosslessNote(i * 300.0, i * 300.0, i % 4, False, 0, 1, 1, 0, 100) for i in range(60)]
    assert bs.compute_ln_geometry_and_mode(pure_rc_notes, bs._RedlineGrid([tps[0]])) == (0.0, 0.0, "PURE_RC")

    deco_notes = [LosslessNote(i * 300.0, i * 300.0, i % 4, False, 0, 1, 1, 0, 100) for i in range(95)]
    deco_notes += [LosslessNote(30000.0 + i * 600.0, 30000.0 + i * 600.0 + 450.0, i % 4, True, 0, 1, 1, 0, 100) for i in range(5)]
    med_b, stub_f, mode_d = bs.compute_ln_geometry_and_mode(deco_notes, bs._RedlineGrid([tps[0]]))
    assert med_b == pytest.approx(1.5) and stub_f == 0.0 and mode_d == "DECO_LN"

    # <= 10% LNs (even short decorative holds) -> DECO_LN; 10% < ln_ratio < 45% -> HYBRID
    stub_notes = [LosslessNote(i * 300.0, i * 300.0, i % 4, False, 0, 1, 1, 0, 100) for i in range(95)]
    stub_notes += [LosslessNote(30000.0 + i * 600.0, 30000.0 + i * 600.0 + 150.0, i % 4, True, 0, 1, 1, 0, 100) for i in range(5)]
    _, stub_f2, mode_d2 = bs.compute_ln_geometry_and_mode(stub_notes, bs._RedlineGrid([tps[0]]))
    assert stub_f2 == 1.0 and mode_d2 == "DECO_LN"

    hyb_notes = [LosslessNote(i * 300.0, i * 300.0, i % 4, False, 0, 1, 1, 0, 100) for i in range(85)]
    hyb_notes += [LosslessNote(30000.0 + i * 600.0, 30000.0 + i * 600.0 + 450.0, i % 4, True, 0, 1, 1, 0, 100) for i in range(15)]
    _, _, mode_h = bs.compute_ln_geometry_and_mode(hyb_notes, bs._RedlineGrid([tps[0]]))
    assert mode_h == "HYBRID"

    full_ln_notes = [LosslessNote(i * 400.0, i * 400.0 + 300.0, i % 4, True, 0, 1, 1, 0, 100) for i in range(60)]
    assert bs.compute_ln_geometry_and_mode(full_ln_notes, bs._RedlineGrid([tps[0]]))[2] == "FULL_LN"

    # 4. End-to-end build_sidecar_v4 with mocked MMA covering:
    #    - normal MMA ok + etterna_8d: null
    #    - MMA ok: false on dan_single (Dan-Title override still yields "gamma"!)
    #    - TimeoutExpired binary-split isolation (vibro metadata still caught by Layers 3-4!)
    #    - ablation_subset_2k 1-row-per-cluster + eligibility filtering
    can_dir = tmp_path / "canonical"
    can_dir.mkdir()

    def _chart_row(cid: str, sha: str, clus: str, split: str, tier: str, title: str, version: str, grows: int = 100, ln_r: float = 0.0) -> dict:
        return {
            "chart_id": cid, "audio_sha256": sha, "cluster_id": clus, "pattern_fp": "a" * 24,
            "split": split, "source_tier": tier, "keycount": 4, "duration_sec": 150.0,
            "note_count": 80, "grouped_rows_1ms": grows, "ln_ratio": ln_r,
            "overall_difficulty": 5.0, "hp_drain_rate": 8.0, "preview_time_ms": 0,
            "audio_filename": "a.mp3", "general_sample_set": "Normal", "has_nontrivial_hitsounds": False,
            "title": title, "title_unicode": title, "artist": "Art", "artist_unicode": "Art",
            "creator": "C", "version": version, "beatmap_id": None, "beatmapset_id": None,
            "source_origin": "lazer",
        }

    charts_rows = [
        _chart_row("c1_ok_ett_null", "s1" * 32, "cl1", "train", "tech_pack", "Tech Map", "4K"),
        _chart_row("c2_same_clus", "s1" * 32, "cl1", "train", "ranked", "Tech Map Alt", "4K Easy"),
        _chart_row("c3_dan_fail_mma", "s3" * 32, "cl3", "train", "dan_single", "Dan ~ REFORM ~ Gamma", "1st Song - Fastest Crash"),
        _chart_row("c4_timeout_vibro", "s4" * 32, "cl4", "train", "graveyard", "Super Vibro Map", "Vibro 4K"),
        _chart_row("c5_too_long_rows", "s5" * 32, "cl5", "train", "ranked", "Long Map", "4K", grows=9000),
        _chart_row("c6_val_rc", "s6" * 32, "cl6", "val", "ranked", "Val Map", "4K"),
    ]
    pq.write_table(pa.Table.from_pylist(charts_rows, schema=charts_pa_schema()), can_dir / "charts.parquet")

    tp_rows = [
        {"chart_id": r["chart_id"], "tp_order": 0, "time_ms": 0.0, "beat_length_ms": 300.0,
         "meter": 4, "sample_set": 1, "sample_index": 0, "volume": 100, "uninherited": True, "effects": 0}
        for r in charts_rows
    ]
    pq.write_table(pa.Table.from_pylist(tp_rows, schema=timing_points_pa_schema()), can_dir / "timing_points.parquet")

    for sp in ("train", "val", "benchmark_holdout"):
        ev_rows = []
        for r in charts_rows:
            if r["split"] != sp:
                continue
            for i in range(80):
                t = 500.0 + i * 150.0
                ev_rows.append({
                    "chart_id": r["chart_id"], "start_time_ms": t, "end_time_ms": t,
                    "lane": (i * 3 + (i // 4)) % 4, "is_ln": False, "hitsound": 0,
                    "normal_set": 1, "addition_set": 1, "sample_index": 0, "volume": 100, "filename": None,
                })
        pq.write_table(pa.Table.from_pylist(ev_rows, schema=events_pa_schema()), can_dir / f"events_{sp}.parquet")

    # Mock subprocess.run inside build_sidecar to simulate TimeoutExpired on multi-chart batch containing c4_timeout_vibro!
    def _fake_run(cmd, *, capture_output=True, timeout=60.0, check=False):
        in_p = Path(cmd[cmd.index("--input-jsonl") + 1])
        out_p = Path(cmd[cmd.index("--output-jsonl") + 1])
        items = [json.loads(line) for line in in_p.read_text(encoding="utf-8").splitlines() if line.strip()]
        cids = [it["osu_hash"] for it in items]
        if "c4_timeout_vibro" in cids:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=timeout)
        out_lines = []
        for cid in cids:
            if cid == "c3_dan_fail_mma":
                out_lines.append(json.dumps({"osu_hash": cid, "ok": False, "error": "boom"}))
            elif cid == "c1_ok_ett_null":
                out_lines.append(json.dumps({
                    "osu_hash": cid, "ok": True, "rc_dan_numeric": 13.6,
                    "etterna_8d": None,
                    "core_6d": {"Stream": 0.4, "Chordstream": 0.0, "Coordination": 0.0},
                    "subtype_20d": {"Jumpstream": 0.3, "Handstream": 0.0, "Chordjacks": 0.0, "Minijacks": 0.2},
                }))
            else:
                out_lines.append(json.dumps({
                    "osu_hash": cid, "ok": True, "rc_dan_numeric": 5.2,
                    "etterna_8d": {"Overall": 20.0, "Stream": 23.0, "Stamina": 21.0, "Technical": 19.0, "JackSpeed": 10.0},
                    "core_6d": {"Stream": 0.3, "Chordstream": 0.0, "Coordination": 0.0},
                    "subtype_20d": {"Jumpstream": 0.0, "Handstream": 0.3, "Chordjacks": 0.0, "Minijacks": 0.0},
                }))
        out_p.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    # Fail-fast when mma_dir or mma_bridge does not exist (no subprocess storm!)
    with pytest.raises(FileNotFoundError):
        bs.build_sidecar_v4(canonical_dir=can_dir, mma_dir=tmp_path / "no_such_mma", workers=1)

    stub_mma_dir = tmp_path / "stub_mma"
    stub_mma_dir.mkdir()
    stub_bridge = tmp_path / "stub_bridge.mjs"
    stub_bridge.write_text("// stub\n", encoding="utf-8")
    shared_scratch = tmp_path / "shared_scratch"
    shared_scratch.mkdir()
    sentinel = shared_scratch / "keep_me.txt"
    sentinel.write_text("do-not-delete", encoding="utf-8")

    monkeypatch.setattr(bs.subprocess, "run", _fake_run)
    monkeypatch.setattr(bs.shutil, "which", lambda exe: "node" if exe == "node" else None)
    rep = bs.build_sidecar_v4(
        canonical_dir=can_dir,
        mma_dir=stub_mma_dir,
        mma_bridge=stub_bridge,
        scratch_dir=shared_scratch,
        workers=1,
        seed=42,
    )
    # Caller-supplied shared scratch_dir and its sibling files MUST survive!
    assert sentinel.is_file() and sentinel.read_text(encoding="utf-8") == "do-not-delete"
    assert list(shared_scratch.iterdir()) == [sentinel]
    assert rep["total_charts"] == 6
    assert rep["mma_error_count"] == 2  # c3_dan_fail_mma + c4_timeout_vibro (isolated via binary split!)
    assert rep["mma_etterna_null_count"] == 1
    assert rep["vibro_spam_count"] == 1  # c4_timeout_vibro caught by Layer 3 even after MMA TimeoutExpired!

    s_tbl = pq.read_table(can_dir / "sidecar_v4.parquet")
    by_cid = {r["chart_id"]: r for r in s_tbl.to_pylist()}
    # Sunny 6-rate curve at pinned od=8.0 increases monotonically across [0.88..1.18]
    rates = by_cid["c1_ok_ett_null"]["sunny_sr_rates"]
    assert len(rates) == 6 and rates[0] < rates[2] < rates[-1]
    assert by_cid["c1_ok_ett_null"]["sunny_sr"] == pytest.approx(rates[2], abs=1e-5)
    assert by_cid["c1_ok_ett_null"]["dan_tier"] == "delta"
    assert set(by_cid["c1_ok_ett_null"]["tags"]) >= {"tech", "stream", "jumpstream", "minijack"}
    # Priority-outer Dan-Title override beats MMA ok:false!
    assert by_cid["c3_dan_fail_mma"]["dan_tier"] == "gamma"
    assert by_cid["c4_timeout_vibro"]["is_vibro_spam"] is True

    # ablation_subset_2k: strictly 1 per cluster (c1 wins over c2 by SOURCE_TIER_PRIORITY: tech_pack > ranked),
    # excludes vibro (c4), >8000 rows (c5), and val (c6) -> exactly {c1_ok_ett_null, c3_dan_fail_mma}!
    ab_tbl = pq.read_table(can_dir / "ablation_subset_2k.parquet")
    assert set(ab_tbl["chart_id"].to_pylist()) == {"c1_ok_ett_null", "c3_dan_fail_mma"}
    assert len(set(ab_tbl["cluster_id"].to_pylist())) == ab_tbl.num_rows
    assert len(set(ab_tbl["audio_sha256"].to_pylist())) == ab_tbl.num_rows


# ---------------------------------------------------------------------------
# Group 5B: Cloud Portable WebDataset & Conditional Demucs Packager
# ---------------------------------------------------------------------------


def _write_stereo_impulse_wav(
    path: Path,
    *,
    duration_sec: float = 1.5,
    sr: int = 48000,
    impulse_ms: float = 500.0,
    base_freq_hz: float = 330.0,
) -> None:
    """Write a genuine-stereo 16-bit WAV with a crisp impulse at impulse_ms (L/R distinct)."""
    import struct
    import wave
    import numpy as np

    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    left = 0.05 * np.sin(2.0 * np.pi * base_freq_hz * t)
    right = 0.05 * np.cos(2.0 * np.pi * (base_freq_hz * 1.5) * t)
    imp_idx = int(round(impulse_ms * sr / 1000.0))
    # 1 ms crisp positive burst (symmetric around imp_idx) so Opus preserves impulse centroid cleanly
    left[imp_idx - 2 : imp_idx + 3] += np.array([0.3, 0.7, 0.85, 0.7, 0.3])
    right[imp_idx - 2 : imp_idx + 3] -= np.array([0.2, 0.5, 0.65, 0.5, 0.2])
    pcm_l = np.clip(np.round(left * 32767.0), -32768, 32767).astype(np.int16)
    pcm_r = np.clip(np.round(right * 32767.0), -32768, 32767).astype(np.int16)
    interleaved = np.empty(2 * n, dtype=np.int16)
    interleaved[0::2] = pcm_l
    interleaved[1::2] = pcm_r
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(interleaved.tobytes())


def test_pack_webdataset_mix_opus_alignment_resume_and_demucs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ast
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    from liquid_mania.v4.dataset import pack_webdataset as pw
    from liquid_mania.v4.dataset.audio_loader import AudioLoader
    from liquid_mania.v4.dataset.schema import (
        STEM_ORDER,
        charts_pa_schema,
        sidecar_pa_schema,
        songs_pa_schema,
    )

    # 0. AST import boundary on build_sidecar.py and pack_webdataset.py
    ds_root = Path(__file__).resolve().parents[2] / "src" / "liquid_mania" / "v4" / "dataset"
    for fname in ("build_sidecar.py", "pack_webdataset.py"):
        tree = ast.parse((ds_root / fname).read_text(encoding="utf-8"), filename=fname)
        for node in ast.walk(tree):
            mods = (
                [a.name for a in node.names]
                if isinstance(node, ast.Import)
                else ([node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
            )
            for mod in mods:
                assert mod.split(".")[0] not in {"ncps", "beat_this", "torch", "torchaudio", "demucs", "huggingface_hub"}, (
                    f"Banned import {mod!r} in {fname}"
                )

    can_dir = tmp_path / "canonical"
    can_dir.mkdir()

    sha_train = "1" * 64
    sha_val_rc = "2" * 64
    sha_val_hyb = "3" * 64
    sha_vibro = "4" * 64

    songs_rows = []
    for sha, freq in (
        (sha_train, 330.0),
        (sha_val_rc, 440.0),
        (sha_val_hyb, 550.0),
        (sha_vibro, 660.0),
    ):
        rel = f"extra_blobs/{sha[0]}/{sha[:2]}/{sha}.wav"
        _write_stereo_impulse_wav(can_dir / rel, duration_sec=1.5, sr=48000, impulse_ms=500.0, base_freq_hz=freq)
        songs_rows.append(
            {
                "audio_sha256": sha,
                "source_root": "extra_blobs",
                "local_blob_relpath": rel,
                "duration_sec": 1.5,
            }
        )
    pq.write_table(pa.Table.from_pylist(songs_rows, schema=songs_pa_schema()), can_dir / "songs.parquet")

    def _chart(cid: str, sha: str, split: str, grows: int = 200) -> dict:
        return {
            "chart_id": cid, "audio_sha256": sha, "cluster_id": f"cl_{cid}", "pattern_fp": "a" * 24,
            "split": split, "source_tier": "ranked", "keycount": 4, "duration_sec": 1.5,
            "note_count": 80, "grouped_rows_1ms": grows, "ln_ratio": 0.0,
            "overall_difficulty": 8.0, "hp_drain_rate": 8.0, "preview_time_ms": 0,
            "audio_filename": "a.wav", "general_sample_set": "Normal", "has_nontrivial_hitsounds": False,
            "title": cid, "title_unicode": cid, "artist": "Art", "artist_unicode": "Art",
            "creator": "C", "version": "4K", "beatmap_id": None, "beatmapset_id": None,
            "source_origin": "exports_osz",
        }

    charts_rows = [
        _chart("ch_train", sha_train, "train", grows=200),
        _chart("ch_val_rc", sha_val_rc, "val", grows=250),
        _chart("ch_val_hyb", sha_val_hyb, "val", grows=250),
        _chart("ch_vibro", sha_vibro, "train", grows=200),
    ]
    pq.write_table(pa.Table.from_pylist(charts_rows, schema=charts_pa_schema()), can_dir / "charts.parquet")

    mix_dir = tmp_path / "wds_mix"
    # 1. Fail-fast when sidecar_v4.parquet is missing
    with pytest.raises(FileNotFoundError, match="sidecar_v4.parquet"):
        pw.pack_mix_webdataset(canonical_dir=can_dir, lazer_dir=None, out_dir=mix_dir)

    def _sidecar(cid: str, mode_v4: str, vibro: bool = False) -> dict:
        return {
            "chart_id": cid,
            "sunny_sr": 5.0,
            "sunny_sr_rates": [4.0, 4.5, 5.0, 5.5, 6.0, 6.5],
            "dan_tier": "5th",
            "is_vibro_spam": vibro,
            "ln_median_beats": 0.0,
            "ln_stub_frac_095": 0.0,
            "chart_mode_v4": mode_v4,
            "tags": ["stream"],
        }

    # Fail-fast when sidecar_v4.parquet is missing a chart_id
    pq.write_table(
        pa.Table.from_pylist([_sidecar("ch_train", "PURE_RC")], schema=sidecar_pa_schema()),
        can_dir / "sidecar_v4.parquet",
    )
    with pytest.raises(ValueError, match="missing 3 chart_id"):
        pw.pack_mix_webdataset(canonical_dir=can_dir, lazer_dir=None, out_dir=mix_dir)

    # Full 1:1 sidecar
    sidecar_rows = [
        _sidecar("ch_train", "PURE_RC", vibro=False),
        _sidecar("ch_val_rc", "DECO_LN", vibro=False),
        _sidecar("ch_val_hyb", "HYBRID", vibro=False),
        _sidecar("ch_vibro", "PURE_RC", vibro=True),
    ]
    pq.write_table(pa.Table.from_pylist(sidecar_rows, schema=sidecar_pa_schema()), can_dir / "sidecar_v4.parquet")

    # 2. Pack stereo 112k Opus mix shards via CLI main() with parallel workers (tiny max_shard_mb -> 1 song/shard!)
    rc = pw.main(
        [
            "--mode", "mix",
            "--canonical-dir", str(can_dir),
            "--out-dir", str(mix_dir),
            "--bitrate", "112k",
            "--max-shard-mb", "0.001",
            "--workers", "2",
            "--temp-dir", str(tmp_path / "pw_tmp"),
        ]
    )
    assert rc == 0
    idx_tbl = pq.read_table(mix_dir / "audio_index.parquet")
    packed_shas = set(idx_tbl["audio_sha256"].to_pylist())
    # Vibro-only song MUST be excluded; all 3 non-vibro songs MUST be packed
    assert packed_shas == {sha_train, sha_val_rc, sha_val_hyb}
    assert set(idx_tbl["codec"].to_pylist()) == {"opus_112k_stereo_48k"}
    assert len(set(idx_tbl["shard_name"].to_pylist())) == 3

    # 3. Verify PAX TarInfo.offset_data round-trip via AudioLoader(canonical_dir=None)
    #    AND stereo 112k Opus impulse alignment < 0.5 ms + genuine stereo preservation!
    with AudioLoader(mode="webdataset", canonical_dir=None, webdataset_dir=mix_dir) as wloader:
        assert wloader.has_audio(sha_train) is True
        assert wloader.has_audio(sha_vibro) is False
        stereo_dec = wloader.load_stereo_44k1(sha_train)
        assert stereo_dec.ndim == 2 and stereo_dec.shape[0] == 2
        # Left vs right channels must remain genuinely distinct (not collapsed mono)
        assert float(np.mean(np.abs(stereo_dec[0] - stereo_dec[1]))) > 0.02
        # Check impulse peak alignment on left channel (44.1 kHz) & mono (48 kHz) < 0.5 ms!
        peak_l_ms = float(np.argmax(np.abs(stereo_dec[0]))) / 44100.0 * 1000.0
        assert abs(peak_l_ms - 500.0) < 0.5, f"Opus stereo impulse error {peak_l_ms - 500.0:+.3f} ms >= 0.5 ms"
        mono_dec = wloader.load_mono_48k(sha_train)
        assert mono_dec.ndim == 1 and mono_dec.dtype == np.float32

    # 4. Per-shard atomic resume on --mode mix: leave orphan .tmp + delete shard_0001.tar
    orphan_tmp = mix_dir / "shard_0099.tar.tmp"
    orphan_tmp.write_bytes(b"partial-crash")
    (mix_dir / "shard_0001.tar").unlink()
    rep_resume = pw.pack_mix_webdataset(
        canonical_dir=can_dir,
        lazer_dir=None,
        out_dir=mix_dir,
        bitrate="112k",
        max_shard_mb=0.001,
    )
    assert not orphan_tmp.exists()
    assert rep_resume["already_packed"] == 2
    assert rep_resume["newly_packed"] == 1
    assert rep_resume["total_index_rows"] == 3

    # 5. --mode demucs guardrails: mutually exclusive --subset / --allow-full-corpus
    dem_dir = tmp_path / "wds_demucs"
    subset_path = can_dir / "ablation_subset_2k.parquet"
    pq.write_table(pa.table({"audio_sha256": pa.array([sha_train], type=pa.string())}), subset_path)

    with pytest.raises(ValueError, match="mutually exclusive"):
        pw.pack_demucs_webdataset(
            canonical_dir=can_dir,
            subset_path=subset_path,
            allow_full_corpus=True,
            out_dir=dem_dir,
        )
    with pytest.raises(ValueError, match="Must provide --subset"):
        pw.pack_demucs_webdataset(
            canonical_dir=can_dir,
            subset_path=None,
            allow_full_corpus=False,
            out_dir=dem_dir,
        )

    # 6. --mode demucs --audio-mode webdataset --subset --include-val-rc with mocked separation
    sep_calls: list[tuple[int, bool]] = []
    offload_calls: list[Path | None] = []

    def _fake_sep(stereo_44k1, *, target_len_48k=None, device="auto", torch_home=None, offload_to_cpu=True):
        sep_calls.append((stereo_44k1.shape[0], bool(offload_to_cpu)))
        t_len = int(target_len_48k) if target_len_48k is not None else int(round(stereo_44k1.shape[1] * 48000 / 44100))
        t = np.arange(t_len, dtype=np.float32) / 48000.0
        return np.stack(
            [
                0.2 * np.sin(2.0 * np.pi * 110.0 * t),
                0.2 * np.sin(2.0 * np.pi * 220.0 * t),
                0.2 * np.sin(2.0 * np.pi * 440.0 * t),
                0.2 * np.sin(2.0 * np.pi * 880.0 * t),
            ],
            axis=0,
        ).astype(np.float32)

    monkeypatch.setattr(pw, "separate_stereo_44k1_to_4stems_48k", _fake_sep)
    monkeypatch.setattr(pw, "offload_htdemucs_cache", lambda th=None: offload_calls.append(th))

    rc_dem = pw.main(
        [
            "--mode", "demucs",
            "--audio-mode", "webdataset",
            "--canonical-dir", str(can_dir),
            "--webdataset-dir", str(mix_dir),
            "--subset", str(subset_path),
            "--include-val-rc",
            "--out-dir", str(dem_dir),
            "--torch-home", str(tmp_path / "torch_home"),
            "--max-shard-mb", "0.001",
        ]
    )
    assert rc_dem == 0
    # Must include sha_train (subset) + sha_val_rc (val DECO_LN) ONLY (excludes sha_val_hyb & sha_vibro!)
    assert len(sep_calls) == 2
    assert all(ch == 2 and off_flag is False for ch, off_flag in sep_calls)
    assert len(offload_calls) == 1

    dem_tbl = pq.read_table(dem_dir / "demucs_index.parquet")
    assert dem_tbl.num_rows == 8  # 2 songs x 4 stems
    assert set(dem_tbl["audio_sha256"].to_pylist()) == {sha_train, sha_val_rc}
    # All 4 stems of each song MUST live in the exact same shard
    for sha_check in (sha_train, sha_val_rc):
        rows_s = [r for r in dem_tbl.to_pylist() if r["audio_sha256"] == sha_check]
        assert {r["stem_name"] for r in rows_s} == set(STEM_ORDER[1:])
        assert len({r["shard_name"] for r in rows_s}) == 1

    # End-to-end 5-channel load from packed WebDataset + Demucs with canonical_dir=None!
    with AudioLoader(mode="webdataset", canonical_dir=None, webdataset_dir=mix_dir, demucs_dir=dem_dir) as loader5:
        assert loader5.has_demucs(sha_train) is True
        assert loader5.has_demucs(sha_val_rc) is True
        assert loader5.has_demucs(sha_val_hyb) is False
        ch5 = loader5.load_5ch_48k(sha_train)
        assert ch5.shape[0] == 5 and ch5.dtype == np.float32

    # 7. Partial < 4-stem resume pruning + orphan .tmp cleanup on --mode demucs
    # Remove 'other' stem for sha_val_rc from demucs_index.parquet & drop orphan .tmp
    pruned_rows = [
        r for r in dem_tbl.to_pylist() if not (r["audio_sha256"] == sha_val_rc and r["stem_name"] == "other")
    ]
    pq.write_table(pa.Table.from_pylist(pruned_rows, schema=dem_tbl.schema), dem_dir / "demucs_index.parquet")
    dem_orphan = dem_dir / "demucs_shard_0099.tar.tmp"
    dem_orphan.write_bytes(b"orphan")

    sep_calls.clear()
    offload_calls.clear()
    rep_dem_res = pw.pack_demucs_webdataset(
        canonical_dir=can_dir,
        audio_mode="webdataset",
        webdataset_dir=mix_dir,
        subset_path=subset_path,
        include_val_rc=True,
        out_dir=dem_dir,
        torch_home=tmp_path / "torch_home",
        max_shard_mb=0.001,
    )
    assert not dem_orphan.exists()
    assert rep_dem_res["already_packed_complete"] == 1  # sha_train intact
    assert rep_dem_res["pruned_partial_songs"] == 1     # sha_val_rc pruned & re-separated
    assert rep_dem_res["newly_packed"] == 1
    assert rep_dem_res["total_index_rows"] == 8
    assert len(sep_calls) == 1 and len(offload_calls) == 1

    # 8. Deleted shard + 0 todo_shas must still rewrite index (no dangling shard rows!)
    # Remove sha_val_rc from subset/val target by disabling include_val_rc, then delete its shard
    dem_rows_after = pq.read_table(dem_dir / "demucs_index.parquet").to_pylist()
    val_rc_shard = next(r["shard_name"] for r in dem_rows_after if r["audio_sha256"] == sha_val_rc)
    (dem_dir / val_rc_shard).unlink()
    rep_dem_prune = pw.pack_demucs_webdataset(
        canonical_dir=can_dir,
        audio_mode="webdataset",
        webdataset_dir=mix_dir,
        subset_path=subset_path,
        include_val_rc=False,
        out_dir=dem_dir,
        torch_home=tmp_path / "torch_home",
    )
    assert rep_dem_prune["newly_packed"] == 0
    assert rep_dem_prune["total_index_rows"] == 4
    reloaded_dem = pq.read_table(dem_dir / "demucs_index.parquet")
    assert set(reloaded_dem["audio_sha256"].to_pylist()) == {sha_train}


def test_wave1b_security_hardening_scratch_isolation_zip_bombs_marathons_and_int_clamps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import zipfile
    import pyarrow.parquet as pq
    from liquid_mania.v4.dataset import build_canonical as bc
    from liquid_mania.v4.dataset.osu_lossless import parse_osu_lossless

    # 1. Out-of-range PreviewTime (int32) and BeatmapID (> int64) clamp cleanly without ArrowInvalid
    raw_extreme = (
        b"osu file format v14\n[General]\nAudioFilename: a.mp3\nPreviewTime: 3000000000\nMode: 3\n"
        b"[Metadata]\nTitle: T\nArtist: A\nCreator: C\nVersion: V\n"
        b"BeatmapID: 999999999999999999999999\nBeatmapSetID: 999999999999999999999999\n"
        b"[Difficulty]\nCircleSize: 4\nOverallDifficulty: 8\nHPDrainRate: 8\n"
        b"[TimingPoints]\n0,500,4,1,0,100,1,0\n[HitObjects]\n"
        + "\n".join(_make_dense_hit_lines(60)).encode("utf-8")
        + b"\n"
    )
    c_ext = parse_osu_lossless(raw_extreme)
    assert c_ext.preview_time_ms == (1 << 31) - 1
    assert c_ext.beatmap_id is None and c_ext.beatmapset_id is None

    # 2. Shared --scratch-dir sentinel survives + Zip Bomb member/archive caps + archive rollback
    #    + Pass 2 duplicate ZipInfo identity + >360s & >300s 4-song marathon exclusions
    exports_dir = tmp_path / "exports"
    exports_dir.mkdir()
    shared_scratch = tmp_path / "shared_scratch"
    shared_scratch.mkdir()
    keep_sentinel = shared_scratch / "preserve_uv_cache.txt"
    keep_sentinel.write_text("intact", encoding="utf-8")

    # Good archive with 1 normal song, 1 duplicate-filename entry (valid first, oversized second),
    # 1 >360s marathon audio, and 1 >300s 4-song dan course audio
    good_osu = _make_osu_v14(
        title="Good Track", title_unicode="", artist="GoodArt", artist_unicode="",
        version="4K Normal", audio_filename="good.wav", hit_lines=_make_dense_hit_lines(70, seed=11),
    )
    mar_360_osu = _make_osu_v14(
        title="Ultra Long Track", title_unicode="", artist="ArtM1", artist_unicode="",
        version="4K Long", audio_filename="long370.wav", hit_lines=_make_dense_hit_lines(70, seed=12),
    )
    mar_course_osu = _make_osu_v14(
        title="Dan Course 4-Song", title_unicode="", artist="ArtM2", artist_unicode="",
        version="Full Course", audio_filename="course320.wav", hit_lines=_make_dense_hit_lines(70, seed=13),
    )
    oversized_osu = good_osu + (b"//pad\n" * 6000)  # > 32 KB patched member cap

    with zipfile.ZipFile(exports_dir / "good_and_marathons.osz", "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("good.wav", b"AUDIO_GOOD_120S_" * 100)
        zf.writestr("long370.wav", b"AUDIO_LONG_370S_" * 100)
        zf.writestr("course320.wav", b"AUDIO_COURSE_320S_" * 100)
        zf.writestr("dup.osu", good_osu)
        zf.writestr("dup.osu", oversized_osu)  # duplicate filename exceeding member cap!
        zf.writestr("mar360.osu", mar_360_osu)
        zf.writestr("marcourse.osu", mar_course_osu)

    # Bomb archive: 1st chart valid, 2nd member triggers cumulative archive cap -> ENTIRE archive rolled back!
    bomb_osu_1 = _make_osu_v14(
        title="Should Rollback", title_unicode="", artist="BombArt", artist_unicode="",
        version="4K Rollback", audio_filename="small.wav", hit_lines=_make_dense_hit_lines(70, seed=14),
    )
    bomb_osu_2 = _make_osu_v14(
        title="Bomb Trigger", title_unicode="", artist="BombArt2", artist_unicode="",
        version="4K Bomb", audio_filename="big_archive.wav", hit_lines=_make_dense_hit_lines(70, seed=15),
    )
    with zipfile.ZipFile(exports_dir / "bomb_rollback.osz", "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("small.wav", b"S" * 24000)
        zf.writestr("big_archive.wav", b"B" * 26000)
        zf.writestr("a_valid.osu", bomb_osu_1)
        zf.writestr("b_trigger.osu", bomb_osu_2)

    # Patch small streaming caps & fast duration probe (realistic 10:1 archive:member ratio & multi-chunk streaming!)
    monkeypatch.setattr(bc, "_STREAM_CHUNK_BYTES", 4096)
    monkeypatch.setattr(bc, "_MAX_MEMBER_BYTES", 28_000)
    monkeypatch.setattr(bc, "_MAX_ARCHIVE_BYTES", 50_000)
    monkeypatch.setattr(bc.shutil, "which", lambda exe: "ffmpeg" if exe == "ffmpeg" else None)

    def _fake_probe(path: Path, timeout_sec: float = 30.0):
        data = path.read_bytes()
        if data.startswith(b"AUDIO_LONG_370S_"):
            return None, "marathon_gt_360s"
        if data.startswith(b"AUDIO_COURSE_320S_"):
            return 320.0, None
        return 120.0, None

    monkeypatch.setattr(bc, "_probe_audio_duration_ffmpeg", _fake_probe)

    manifest_path = tmp_path / "holdout.yaml"
    manifest_path.write_text(
        "schema_version: 1\nmax_holdout_fraction: 1.0\nentries:\n"
        "  - id: good_only\n    title_regex: \"(?i)good track\"\n    version_regex: null\n    audio_sha256: null\n    chart_id: null\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "can_hardened"
    rep = bc.build_canonical_dataset(
        lazer_dir=None,
        exports_dir=exports_dir,
        holdout_manifest_path=manifest_path,
        out_dir=out_dir,
        scratch_dir=shared_scratch,
        dry_run=False,
        seed=42,
    )
    # Shared scratch dir & sentinel MUST survive intact, with zero leftover run subdir!
    assert keep_sentinel.is_file() and keep_sentinel.read_text(encoding="utf-8") == "intact"
    assert list(shared_scratch.iterdir()) == [keep_sentinel]
    # Only Good Track survives (bomb_rollback rolled back, oversized dup skipped, marathons excluded!)
    assert rep["retained_canonical_charts"] == 1
    assert rep["skip_reasons"].get("member_too_large", 0) >= 1
    assert rep["skip_reasons"].get("archive_invalid", 0) >= 1
    assert rep["skip_reasons"].get("marathon_gt_360s", 0) == 1
    assert rep["skip_reasons"].get("marathon_course_gt_300s", 0) == 1
    charts_tbl = pq.read_table(out_dir / "charts.parquet")
    assert charts_tbl["title"].to_pylist() == ["Good Track"]


def test_derive_audio_free_style_tags_exponential_normalization_shift_invariance_and_separation() -> None:
    """Exponential softmax normalization must be shift-invariant to difficulty and separate dominant styles."""
    from liquid_mania.v4.dataset.build_sidecar import derive_audio_free_style_tags

    # 1) High-SR pure Chordjack (Technical=24.0 >= old 18.0 cutoff!) must NOT get polluted with 'tech'
    cj_high = {
        "ok": True,
        "core_6d": {"Jacks": 0.70, "Chordstream": 0.15, "Stream": 0.05},
        "subtype_20d": {"Chordjacks": 0.65, "Minijacks": 0.08, "Jumpstream": 0.05},
        "etterna_8d": {
            "Overall": 30.2,
            "Stream": 18.0,
            "Jumpstream": 22.0,
            "Handstream": 21.0,
            "Stamina": 26.0,
            "JackSpeed": 22.0,
            "Chordjack": 30.2,
            "Technical": 24.0,
        },
    }
    tags_cj_high = derive_audio_free_style_tags(
        source_tier="ranked",
        duration_sec=110.0,
        dominant_bpm=140.0,
        non_duple_frac=0.01,
        mma_rec=cj_high,
    )
    assert "chordjack" in tags_cj_high
    assert "tech" not in tags_cj_high

    # 2) Strict difficulty shift-invariance: -10 MSD across ALL Etterna skills yields IDENTICAL tags!
    cj_low = {
        "ok": True,
        "core_6d": cj_high["core_6d"],
        "subtype_20d": cj_high["subtype_20d"],
        "etterna_8d": {k: v - 10.0 for k, v in cj_high["etterna_8d"].items()},
    }
    tags_cj_low = derive_audio_free_style_tags(
        source_tier="ranked",
        duration_sec=110.0,
        dominant_bpm=140.0,
        non_duple_frac=0.01,
        mma_rec=cj_low,
    )
    assert tags_cj_low == tags_cj_high

    # 3) Low-Dan pure Tech (Technical=16.5 < old 18.0 cutoff!) MUST still get 'tech'
    tech_low = {
        "ok": True,
        "core_6d": {"Stream": 0.35, "Chordstream": 0.30, "Coordination": 0.20},
        "subtype_20d": {"Jumpstream": 0.45, "Minitrills": 0.25, "Trills": 0.10},
        "etterna_8d": {
            "Overall": 16.5,
            "Stream": 13.5,
            "Jumpstream": 13.0,
            "Handstream": 9.0,
            "Stamina": 15.0,
            "JackSpeed": 8.0,
            "Chordjack": 10.0,
            "Technical": 16.5,
        },
    }
    tags_tech_low = derive_audio_free_style_tags(
        source_tier="dan_single",
        duration_sec=100.0,
        dominant_bpm=145.0,
        non_duple_frac=0.02,
        mma_rec=tech_low,
    )
    assert "tech" in tags_tech_low
    tech_high = {
        "ok": True,
        "core_6d": tech_low["core_6d"],
        "subtype_20d": tech_low["subtype_20d"],
        "etterna_8d": {k: v + 12.0 for k, v in tech_low["etterna_8d"].items()},
    }
    assert derive_audio_free_style_tags(
        source_tier="dan_single",
        duration_sec=100.0,
        dominant_bpm=145.0,
        non_duple_frac=0.02,
        mma_rec=tech_high,
    ) == tags_tech_low

    # 4) Genuine broken coordination & 1/6-triplet polystream Fastest Crash-like tech/speed
    broken_rec = {
        "ok": True,
        "core_6d": {"Coordination": 0.55, "Chordstream": 0.20, "Stream": 0.10},
        "subtype_20d": {"Split Trill": 0.35, "Shield": 0.20, "Jumpstream": 0.15},
        "etterna_8d": {
            "Overall": 26.0, "Stream": 20.0, "Jumpstream": 22.0, "Handstream": 20.0,
            "Stamina": 23.0, "JackSpeed": 15.0, "Chordjack": 18.0, "Technical": 26.0,
        },
    }
    tags_broken = derive_audio_free_style_tags(
        source_tier="ranked", duration_sec=110.0, dominant_bpm=165.0, non_duple_frac=0.03, mma_rec=broken_rec
    )
    assert "broken" in tags_broken and "tech" in tags_broken

    fc_rec = {
        "ok": True,
        "core_6d": {"Stream": 0.45, "Chordstream": 0.18, "Jacks": 0.12},
        "subtype_20d": {"Jumpstream": 0.53, "Minitrills": 0.22, "Chordjacks": 0.13},
        "etterna_8d": {
            "Overall": 31.07, "Stream": 30.90, "Jumpstream": 25.14, "Handstream": 20.98,
            "Stamina": 28.98, "JackSpeed": 15.54, "Chordjack": 19.70, "Technical": 29.67,
        },
    }
    tags_fc = derive_audio_free_style_tags(
        source_tier="dan_single", duration_sec=104.0, dominant_bpm=210.0, non_duple_frac=0.32, mma_rec=fc_rec
    )
    assert set(tags_fc) >= {"tech", "stream", "speed", "polystream"}

    # 5) Minijacktech chart where Jumpstream=0.517 is high-baseline but Minijacks=0.208 is ~P90 MUST keep 'tech' + 'minijack'!
    mj_tech_rec = {
        "ok": True,
        "core_6d": {"Stream": 0.17, "Chordstream": 0.60, "Jacks": 0.24},
        "subtype_20d": {"Jumpstream": 0.517, "Minijacks": 0.208, "Chordjacks": 0.071, "Jumptrill": 0.066},
        "etterna_8d": {
            "Overall": 24.7, "Stream": 22.2, "Jumpstream": 23.5, "Handstream": 20.5,
            "Stamina": 24.1, "JackSpeed": 13.5, "Chordjack": 15.9, "Technical": 24.0,
        },
    }
    tags_mjt = derive_audio_free_style_tags(
        source_tier="tournament", duration_sec=160.0, dominant_bpm=175.0, non_duple_frac=0.04, mma_rec=mj_tech_rec
    )
    assert "tech" in tags_mjt and "minijack" in tags_mjt
    assert "jumpstream" not in tags_mjt  # Background JS must not drown out minijack tech!


def test_v43_hierarchical_style_schema_and_validation() -> None:
    """SPEC-v4_3 §2.1: 3 mutually exclusive majors, 8 valid subtypes, independent tech, zero orphan subtypes."""
    import pytest
    from liquid_mania.v4.dataset.schema import (
        SECTION_SPECIAL_MODES,
        STYLE_MAJORS,
        STYLE_SUBTYPES,
        STYLE_SUBTYPES_BY_MAJOR,
        StyleCondition,
        validate_style_condition,
    )

    assert STYLE_MAJORS == ("stream", "chordstream", "jacks")
    assert STYLE_SUBTYPES_BY_MAJOR == {
        "stream": ("rolls", "minitrills"),
        "chordstream": ("jumpstream", "handstream", "jumptrill"),
        "jacks": ("chordjacks", "minijacks", "longjacks"),
    }
    assert STYLE_SUBTYPES == (
        "rolls",
        "minitrills",
        "jumpstream",
        "handstream",
        "jumptrill",
        "chordjacks",
        "minijacks",
        "longjacks",
    )
    assert "broken" not in STYLE_SUBTYPES
    assert "jumptrill" in STYLE_SUBTYPES
    assert "longjacks" in STYLE_SUBTYPES
    assert SECTION_SPECIAL_MODES == ("auto", "rest")

    # Valid combinations
    auto = StyleCondition()
    assert auto.is_auto is True
    assert auto.to_label_str() == "auto"

    tech_only = StyleCondition(tech=True)
    assert tech_only.is_auto is False
    assert tech_only.major is None and tech_only.subtype is None and tech_only.tech is True

    major_only = StyleCondition(major="stream")
    assert major_only.major == "stream" and major_only.subtype is None and major_only.tech is False

    major_tech = StyleCondition(major="jacks", tech=True)
    assert major_tech.major == "jacks" and major_tech.subtype is None and major_tech.tech is True

    full_mj = StyleCondition(major="jacks", subtype="minijacks", tech=True)
    assert validate_style_condition("jacks", "minijacks", True) == full_mj

    assert StyleCondition(major="chordstream", subtype="jumptrill").subtype == "jumptrill"
    assert StyleCondition(major="jacks", subtype="longjacks").subtype == "longjacks"

    # Invalid combinations must raise ValueError
    with pytest.raises(ValueError, match="subtype"):
        StyleCondition(major=None, subtype="minijacks")
    with pytest.raises(ValueError, match="not valid"):
        StyleCondition(major="stream", subtype="jumpstream")
    with pytest.raises(ValueError, match="not valid"):
        StyleCondition(major="jacks", subtype="jumptrill")
    with pytest.raises(ValueError, match="not valid"):
        StyleCondition(major="chordstream", subtype="longjacks")
    with pytest.raises(ValueError, match="not valid"):
        StyleCondition(major="chordstream", subtype="broken")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="major"):
        StyleCondition(major="speed")  # type: ignore[arg-type]


def test_derive_v43_hierarchical_style_mma_mapping_and_jack_tech_supplement() -> None:
    """SPEC-v4_3 §2.1: Exact MMA native mapping + jack-family secondary-mixed/tech_pack supplement."""
    from liquid_mania.v4.dataset.build_sidecar import derive_v43_hierarchical_style
    from liquid_mania.v4.dataset.schema import StyleCondition

    # Stream family
    assert derive_v43_hierarchical_style(rc_major="Stream", rc_subtype="Rolls", rc_mixed=False) == StyleCondition(
        major="stream", subtype="rolls", tech=False
    )
    assert derive_v43_hierarchical_style(rc_major="Stream", rc_subtype="Minitrills", rc_mixed=True) == StyleCondition(
        major="stream", subtype="minitrills", tech=True
    )
    assert derive_v43_hierarchical_style(rc_major="Stream", rc_subtype="Trills", rc_mixed=False) == StyleCondition(
        major="stream", subtype=None, tech=False
    )
    assert derive_v43_hierarchical_style(rc_major="Stream", rc_subtype="Stream", rc_mixed=False) == StyleCondition(
        major="stream", subtype=None, tech=False
    )

    # Chordstream family (Split Trill & Jumptrill -> jumptrill)
    assert derive_v43_hierarchical_style(
        rc_major="Chordstream", rc_subtype="Jumpstream", rc_mixed=False
    ) == StyleCondition(major="chordstream", subtype="jumpstream", tech=False)
    assert derive_v43_hierarchical_style(
        rc_major="Chordstream", rc_subtype="Handstream", rc_mixed=True
    ) == StyleCondition(major="chordstream", subtype="handstream", tech=True)
    assert derive_v43_hierarchical_style(
        rc_major="Chordstream", rc_subtype="Jumptrill", rc_mixed=False
    ) == StyleCondition(major="chordstream", subtype="jumptrill", tech=False)
    assert derive_v43_hierarchical_style(
        rc_major="Chordstream", rc_subtype="Split Trill", rc_mixed=True
    ) == StyleCondition(major="chordstream", subtype="jumptrill", tech=True)
    assert derive_v43_hierarchical_style(
        rc_major="Chordstream", rc_subtype=None, rc_mixed=False
    ) == StyleCondition(major="chordstream", subtype=None, tech=False)

    # Jacks family (Gluts / Quadstream -> chordjacks; keep longjacks)
    assert derive_v43_hierarchical_style(rc_major="Jacks", rc_subtype="Chordjacks", rc_mixed=False) == StyleCondition(
        major="jacks", subtype="chordjacks", tech=False
    )
    assert derive_v43_hierarchical_style(rc_major="Jacks", rc_subtype="Gluts", rc_mixed=False) == StyleCondition(
        major="jacks", subtype="chordjacks", tech=False
    )
    assert derive_v43_hierarchical_style(rc_major="Jacks", rc_subtype="Quadstream", rc_mixed=False) == StyleCondition(
        major="jacks", subtype="chordjacks", tech=False
    )
    assert derive_v43_hierarchical_style(rc_major="Jacks", rc_subtype="Minijacks", rc_mixed=False) == StyleCondition(
        major="jacks", subtype="minijacks", tech=False
    )
    assert derive_v43_hierarchical_style(rc_major="Jacks", rc_subtype="Longjacks", rc_mixed=False) == StyleCondition(
        major="jacks", subtype="longjacks", tech=False
    )
    assert derive_v43_hierarchical_style(rc_major="Jacks", rc_subtype="Jacks", rc_mixed=False) == StyleCondition(
        major="jacks", subtype=None, tech=False
    )

    # Uncategorised -> Auto
    assert derive_v43_hierarchical_style(rc_category="Uncategorised") == StyleCondition()

    # Fallback parsing from rc_category string alone
    assert derive_v43_hierarchical_style(rc_category="Split Trill Tech") == StyleCondition(
        major="chordstream", subtype="jumptrill", tech=True
    )
    assert derive_v43_hierarchical_style(rc_category="Longjacks") == StyleCondition(
        major="jacks", subtype="longjacks", tech=False
    )

    # Secondary mixed cluster must NOT add +tech (jack_secondary_mixed removed per Gate G0 user review)
    assert derive_v43_hierarchical_style(
        rc_major="Jacks",
        rc_subtype="Chordjacks",
        rc_mixed=False,
        rc_important_clusters=[
            {"pattern": "Jacks", "subtype": "Chordjacks", "mixed": False},
            {"pattern": "Stream", "subtype": "Minitrills", "mixed": True},
        ],
    ) == StyleCondition(major="jacks", subtype="chordjacks", tech=False)

    assert derive_v43_hierarchical_style(
        rc_major="Stream",
        rc_subtype="Minitrills",
        rc_mixed=False,
        rc_important_clusters=[
            {"pattern": "Stream", "subtype": "Minitrills", "mixed": False},
            {"pattern": "Chordstream", "subtype": "Jumpstream", "mixed": True},
        ],
    ) == StyleCondition(major="stream", subtype="minitrills", tech=False)

    # Jack-family tech supplement 2: tech_pack + z_tech >= 0.45
    high_tech_ett = {"Overall": 24.0, "Technical": 22.5}  # rel=-1.5, z=( -1.5 - (-4.216) )/3.997 = +0.68 >= 0.45
    low_tech_ett = {"Overall": 24.0, "Technical": 18.0}   # rel=-6.0, z=-0.45 < 0.45
    assert derive_v43_hierarchical_style(
        rc_major="Jacks",
        rc_subtype="Chordjacks",
        rc_mixed=False,
        source_tier="tech_pack",
        etterna_8d=high_tech_ett,
    ) == StyleCondition(major="jacks", subtype="chordjacks", tech=True)
    assert derive_v43_hierarchical_style(
        rc_major="Jacks",
        rc_subtype="Chordjacks",
        rc_mixed=False,
        source_tier="tech_pack",
        etterna_8d=low_tech_ett,
    ) == StyleCondition(major="jacks", subtype="chordjacks", tech=False)
    assert derive_v43_hierarchical_style(
        rc_major="Jacks",
        rc_subtype="Chordjacks",
        rc_mixed=False,
        source_tier="graveyard",
        etterna_8d=high_tech_ett,
    ) == StyleCondition(major="jacks", subtype="chordjacks", tech=False)

    # Gate G0 finalized rescues: explicit Tech keyword + z_tech >= 0.45 (excluding techno/technorch!)
    assert derive_v43_hierarchical_style(
        rc_major="Chordstream",
        rc_subtype="Handstream",
        rc_mixed=False,
        source_tier="dan_single",
        etterna_8d=high_tech_ett,
        title="Geovanni's EPSILON PRACTICE PACK",
        version="(BOSS TECH) Heki",
    ) == StyleCondition(major="chordstream", subtype="handstream", tech=True)
    assert derive_v43_hierarchical_style(
        rc_major="Chordstream",
        rc_subtype="Jumpstream",
        rc_mixed=False,
        source_tier="graveyard",
        etterna_8d=high_tech_ett,
        title="DJ TECHNORCH - Boss",
        version="Hi-Tech Remix",
    ) == StyleCondition(major="chordstream", subtype="jumpstream", tech=False)

    # Minijack rescue: explicit Minijack pack keyword or high raw subtype_20d["Minijacks"] >= 0.22
    assert derive_v43_hierarchical_style(
        rc_major="Chordstream",
        rc_subtype="Jumpstream",
        rc_mixed=True,
        title="4K Contest Minijacktech Pack 1",
        version="Stage 1",
    ) == StyleCondition(major="jacks", subtype="minijacks", tech=True)
    assert derive_v43_hierarchical_style(
        rc_major="Stream",
        rc_subtype="Minitrills",
        rc_mixed=True,
        subtype_20d={"Minijacks": 0.25, "Minitrills": 0.30},
    ) == StyleCondition(major="jacks", subtype="minijacks", tech=True)


def test_mma_bridge_patterns_only_strips_deco_ln_and_survives_stacked_ln(tmp_path: Path) -> None:
    """analyze_batch.mjs --patterns-only must strip LN tails to rice-equiv and survive stacked notes."""
    import json
    import shutil
    import subprocess
    import pytest

    mma_dir = Path(r"E:\liquid_mania_v4\_deps\osumania_map_analyser")
    bridge = Path(__file__).resolve().parents[2] / "tools" / "mma_bridge" / "analyze_batch.mjs"
    if not mma_dir.is_dir() or shutil.which("node") is None:
        pytest.skip("Local MMA or Node.js unavailable")

    def _make_osu(hit_lines: list[str]) -> str:
        header = [
            "osu file format v14",
            "",
            "[General]",
            "AudioFilename: audio.mp3",
            "Mode: 3",
            "",
            "[Metadata]",
            "Title: Synthetic Test",
            "Artist: Test",
            "Creator: Test",
            "Version: 4K",
            "",
            "[Difficulty]",
            "HPDrainRate:8",
            "CircleSize:4",
            "OverallDifficulty:8",
            "ApproachRate:5",
            "SliderMultiplier:1.4",
            "SliderTickRate:1",
            "",
            "[TimingPoints]",
            "0,333.333333,4,2,1,70,1,0",
            "",
            "[HitObjects]",
        ]
        return "\n".join(header + hit_lines) + "\n"

    # Build a crisp 180 BPM 1/4 zero-jack jumpstream pattern (2-1-2-1... cycle, strictly disjoint consecutive rows)
    lane_x = [64, 192, 320, 448]
    js_cycle = ([0, 2], [3], [0, 1], [2], [1, 3], [0], [2, 3], [1])
    rice_lines: list[str] = []
    deco_ln_lines: list[str] = []
    step_ms = 83  # ~180 BPM 1/4
    for row in range(240):
        t = 1000 + row * step_ms
        lanes = js_cycle[row % len(js_cycle)]
        for ln in lanes:
            rice_lines.append(f"{lane_x[ln]},192,{t},1,0,0:0:0:0:")
            # Make 40% of rows non-overlapping LNs (> 15% MMA LN threshold -> triggers LN mode in raw MMA!)
            if row % 5 < 2:
                deco_ln_lines.append(f"{lane_x[ln]},192,{t},128,0,{t + 60}:0:0:0:0:")
            else:
                deco_ln_lines.append(f"{lane_x[ln]},192,{t},1,0,0:0:0:0:")

    # Stacked duplicate LN variant (crashes raw MMA patternOsuParser with "Stacked LN")
    stacked_lines = list(deco_ln_lines)
    stacked_lines.insert(10, deco_ln_lines[10])  # exact duplicate LN at same (time, lane)

    rice_path = tmp_path / "rice.osu"
    ln_path = tmp_path / "deco_ln.osu"
    stacked_path = tmp_path / "stacked.osu"
    rice_path.write_text(_make_osu(rice_lines), encoding="utf-8")
    ln_path.write_text(_make_osu(deco_ln_lines), encoding="utf-8")
    stacked_path.write_text(_make_osu(stacked_lines), encoding="utf-8")

    in_jsonl = tmp_path / "in.jsonl"
    out_jsonl = tmp_path / "out.jsonl"
    items = [
        {"chart_id": "rice_1", "osu_hash": "rice_1", "osu_path": str(rice_path)},
        {"chart_id": "ln_1", "osu_hash": "ln_1", "osu_path": str(ln_path)},
        {"chart_id": "stacked_1", "osu_hash": "stacked_1", "osu_path": str(stacked_path)},
        {"chart_id": "inline_1", "osu_hash": "inline_1", "osu_text": _make_osu(rice_lines)},
    ]
    in_jsonl.write_text("\n".join(json.dumps(it) for it in items) + "\n", encoding="utf-8")

    proc = subprocess.run(
        [
            "node",
            str(bridge),
            "--mma-dir",
            str(mma_dir),
            "--input-jsonl",
            str(in_jsonl),
            "--output-jsonl",
            str(out_jsonl),
            "--patterns-only",
            "--workers",
            "2",
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}"
    recs = {r["chart_id"]: r for r in (json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip())}

    assert set(recs.keys()) == {"rice_1", "ln_1", "stacked_1", "inline_1"}
    assert recs["rice_1"]["ok"] is True
    assert recs["rice_1"]["rc_major"] in {"Stream", "Chordstream", "Jacks"}
    assert recs["rice_1"]["had_ln"] is False
    assert isinstance(recs["rice_1"]["rc_important_clusters"], list) and len(recs["rice_1"]["rc_important_clusters"]) >= 1

    # LN-stripped rice-equiv MUST match pure rice classification and never leak LN-only core patterns
    assert recs["ln_1"]["ok"] is True
    assert recs["ln_1"]["had_ln"] is True
    assert recs["ln_1"]["rc_major"] == recs["rice_1"]["rc_major"]
    assert recs["ln_1"]["rc_category"] == recs["rice_1"]["rc_category"]

    # Stacked duplicate LN MUST be sanitized rather than crashing MMA
    assert recs["stacked_1"]["ok"] is True
    assert recs["stacked_1"]["deduped_notes"] >= 1
    assert recs["stacked_1"]["rc_major"] == recs["rice_1"]["rc_major"]

    # Inline osu_text mode MUST match file mode identically
    assert recs["inline_1"]["ok"] is True
    assert recs["inline_1"]["rc_category"] == recs["rice_1"]["rc_category"]


def test_audit_v43_tags_deterministic_70_30_sampling_and_reports(tmp_path: Path) -> None:
    """Gate G0 audit: deterministic 70 random + 30 targeted RC sampling without mutating sidecar_v4.parquet."""
    import json
    import pyarrow as pa
    import pyarrow.parquet as pq
    from liquid_mania.v4.dataset.audit_v43_tags import run_v43_tag_audit
    from liquid_mania.v4.dataset.schema import (
        charts_pa_schema,
        mma_patterns_v43_pa_schema,
        sidecar_pa_schema,
    )

    canonical_dir = tmp_path / "canonical"
    canonical_dir.mkdir()

    # Build 160 synthetic charts: 140 valid RC (PURE_RC / DECO_LN), 10 HYBRID/FULL_LN, 10 vibro_spam
    specs = [
        ("Stream", "Minitrills", True, "ranked", "PURE_RC", 0.0, False),
        ("Stream", "Rolls", False, "graveyard", "PURE_RC", 0.0, False),
        ("Chordstream", "Jumpstream", False, "ranked", "DECO_LN", 0.08, False),
        ("Chordstream", "Handstream", True, "tournament", "PURE_RC", 0.0, False),
        ("Chordstream", "Jumptrill", False, "tech_pack", "PURE_RC", 0.0, False),
        ("Jacks", "Chordjacks", False, "dan_single", "DECO_LN", 0.09, False),
        ("Jacks", "Minijacks", True, "tech_pack", "PURE_RC", 0.0, False),
        ("Jacks", "Longjacks", False, "graveyard", "PURE_RC", 0.0, False),
    ]
    charts_rows = []
    sidecar_rows = []
    mma_raw_rows = []
    pat_rows = []

    for i in range(160):
        cid = f"chart_{i:04d}"
        if i < 140:
            rc_maj, rc_sub, rc_mix, tier, mode, ln_r, vibro = specs[i % len(specs)]
        elif i < 150:
            rc_maj, rc_sub, rc_mix, tier, mode, ln_r, vibro = ("Chordstream", "Jumpstream", False, "ranked", "HYBRID", 0.30, False)
        else:
            rc_maj, rc_sub, rc_mix, tier, mode, ln_r, vibro = ("Jacks", "Longjacks", False, "graveyard", "PURE_RC", 0.0, True)

        charts_rows.append(
            {
                "chart_id": cid,
                "audio_sha256": f"sha_{i:04d}",
                "cluster_id": f"cl_{i:04d}",
                "pattern_fp": f"fp_{i:04d}",
                "split": "train" if i % 10 != 0 else "val",
                "source_tier": tier,
                "keycount": 4,
                "duration_sec": 120.0,
                "note_count": 1200,
                "grouped_rows_1ms": 800,
                "ln_ratio": ln_r,
                "overall_difficulty": 8.0,
                "hp_drain_rate": 8.0,
                "preview_time_ms": 30000,
                "audio_filename": "a.mp3",
                "general_sample_set": "Soft",
                "has_nontrivial_hitsounds": False,
                "title": f"Song {i}",
                "title_unicode": f"Song {i}",
                "artist": f"Artist {i % 7}",
                "artist_unicode": f"Artist {i % 7}",
                "creator": "Mapper",
                "version": f"Diff {i}",
                "beatmap_id": 100000 + i,
                "beatmapset_id": 10000 + i,
                "source_origin": "lazer",
            }
        )
        sidecar_rows.append(
            {
                "chart_id": cid,
                "sunny_sr": 5.0 + (i % 5) * 0.7,
                "sunny_sr_rates": [4.5, 4.8, 5.0, 5.3, 5.6, 5.9],
                "dan_tier": "10th",
                "is_vibro_spam": vibro,
                "ln_median_beats": 1.5 if ln_r > 0 else 0.0,
                "ln_stub_frac_095": 0.05 if ln_r > 0 else 0.0,
                "chart_mode_v4": mode,
                "tags": ["stream", "tech"],
            }
        )
        mma_raw_rows.append(
            {
                "chart_id": cid,
                "mma_ok": True,
                "dominant_bpm": 175.0,
                "non_duple_frac": 0.02,
                "core_6d_json": json.dumps({rc_maj: 1.0}),
                "subtype_20d_json": json.dumps({rc_sub: 1.0}),
                "etterna_8d_json": json.dumps({"Overall": 24.0, "Technical": 22.5 if tier == "tech_pack" else 17.0}),
            }
        )
        cat = f"{rc_sub}{' Tech' if rc_mix else ''}"
        pat_rows.append(
            {
                "chart_id": cid,
                "ok": True,
                "raw_category": "JS Density" if mode == "DECO_LN" and i % 3 == 0 else cat,
                "rc_category": cat,
                "rc_major": rc_maj,
                "rc_subtype": rc_sub,
                "rc_mixed": rc_mix,
                "rc_important_clusters_json": json.dumps(
                    [{"pattern": rc_maj, "subtype": rc_sub, "mixed": rc_mix, "importance": 100.0}]
                ),
                "had_ln": ln_r > 0,
                "deduped_notes": 0,
                "error": None,
            }
        )

    pq.write_table(pa.Table.from_pylist(charts_rows, schema=charts_pa_schema()), canonical_dir / "charts.parquet")
    sidecar_path = canonical_dir / "sidecar_v4.parquet"
    pq.write_table(pa.Table.from_pylist(sidecar_rows, schema=sidecar_pa_schema()), sidecar_path)
    sidecar_bytes_before = sidecar_path.read_bytes()

    pq.write_table(pa.Table.from_pylist(mma_raw_rows), canonical_dir / "mma_raw_v4.parquet")
    pq.write_table(
        pa.Table.from_pylist(pat_rows, schema=mma_patterns_v43_pa_schema()),
        canonical_dir / "mma_patterns_v4_3.parquet",
    )

    out_md_1 = tmp_path / "audit_1.md"
    out_json_1 = tmp_path / "summary_1.json"
    out_md_2 = tmp_path / "audit_2.md"
    out_json_2 = tmp_path / "summary_2.json"

    res1 = run_v43_tag_audit(
        canonical_dir=canonical_dir,
        out_md=out_md_1,
        out_json=out_json_1,
        random_n=70,
        targeted_n=30,
        seed=43,
        extract_if_missing=False,
    )
    res2 = run_v43_tag_audit(
        canonical_dir=canonical_dir,
        out_md=out_md_2,
        out_json=out_json_2,
        random_n=70,
        targeted_n=30,
        seed=43,
        extract_if_missing=False,
    )

    # Gate G0 invariant: sidecar_v4.parquet MUST remain byte-for-byte untouched!
    assert sidecar_path.read_bytes() == sidecar_bytes_before

    # Exact determinism & 70+30=100 non-overlapping valid RC charts
    assert res1["valid_rc_total"] == 140
    assert res1["audit_random_ids"] == res2["audit_random_ids"]
    assert res1["audit_targeted_ids"] == res2["audit_targeted_ids"]
    assert len(res1["audit_random_ids"]) == 70
    assert len(res1["audit_targeted_ids"]) == 30
    all_100 = res1["audit_random_ids"] + res1["audit_targeted_ids"]
    assert len(set(all_100)) == 100
    assert all(int(cid.split("_")[1]) < 140 for cid in all_100)  # Zero HYBRID/vibro leaked!
    assert out_md_1.read_text(encoding="utf-8") == out_md_2.read_text(encoding="utf-8")
    assert out_json_1.is_file()
    md_text = out_md_1.read_text(encoding="utf-8")
    assert "| 100 |" in md_text
    assert "jacks" in md_text and "chordstream" in md_text and "stream" in md_text







