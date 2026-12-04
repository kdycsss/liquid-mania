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
    ds_root = Path(__file__).resolve().parents[2] / "src" / "liquid_mania" / "v4" / "dataset"
    assert ds_root.is_dir()
    step1_files = ("schema.py", "osu_lossless.py", "dedup.py")
    banned = {"torch", "torchaudio", "ncps", "beat_this", "liquid_mania.data", "liquid_mania.protocol"}

    for fname in step1_files:
        fpath = ds_root / fname
        assert fpath.is_file(), f"Missing {fpath}"
        tree = ast.parse(fpath.read_text(encoding="utf-8"), filename=str(fpath))
        for node in ast.walk(tree):
            mods: list[str] = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods = [node.module]
            for mod in mods:
                for bad in banned:
                    assert mod != bad and not mod.startswith(f"{bad}."), (
                        f"Banned import {mod!r} in Step-1 module {fname}"
                    )
