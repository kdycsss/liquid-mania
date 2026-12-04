"""Lossless .osu v14 (and legacy v3–v9) 4K osu!mania parser, serializer, and note helpers.

100% pure Python stdlib — zero torch, beat_this, ncps, liquid_mania.data, or liquid_mania.protocol imports.
"""

from __future__ import annotations

import bisect
from collections import Counter
from dataclasses import dataclass
import math
from typing import Sequence

_SAMPLE_SET_MAP: dict[str, tuple[str, int]] = {
    "normal": ("Normal", 1),
    "soft": ("Soft", 2),
    "drum": ("Drum", 3),
}


@dataclass(frozen=True, slots=True)
class LosslessNote:
    start_time_ms: float
    end_time_ms: float
    lane: int
    is_ln: bool
    hitsound: int
    normal_set: int
    addition_set: int
    sample_index: int
    volume: int
    filename: str | None = None


@dataclass(frozen=True, slots=True)
class LosslessTimingPoint:
    tp_order: int
    time_ms: float
    beat_length_ms: float
    meter: int
    sample_set: int
    sample_index: int
    volume: int
    uninherited: bool
    effects: int


@dataclass(frozen=True)
class LosslessOsuChart:
    title: str
    title_unicode: str
    artist: str
    artist_unicode: str
    creator: str
    version: str
    tags: str
    beatmap_id: int | None
    beatmapset_id: int | None
    audio_filename: str
    preview_time_ms: int
    general_sample_set: str
    overall_difficulty: float
    hp_drain_rate: float
    keycount: int
    timing_points: tuple[LosslessTimingPoint, ...]
    notes: tuple[LosslessNote, ...]


class OsuParseError(ValueError):
    """Raised on non-4K, non-Mania, or malformed .osu files with structured `reason`."""

    def __init__(self, reason: str, message: str = "") -> None:
        self.reason = reason
        super().__init__(message or reason)


def _decode_osu_bytes(raw_bytes: bytes) -> str:
    for enc in ("utf-8-sig", "cp932", "gb18030", "latin-1"):
        try:
            return raw_bytes.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("latin-1", errors="replace")


def _parse_finite_float(val: str, reason: str) -> float:
    try:
        x = float(val.strip())
    except ValueError as exc:
        raise OsuParseError(reason, f"Non-numeric float {val!r}") from exc
    if not math.isfinite(x):
        raise OsuParseError(reason, f"Non-finite float {val!r}")
    return 0.0 if x == 0.0 else x


def _parse_finite_int(val: str, reason: str, *, default_if_empty: int | None = None) -> int:
    s = val.strip()
    if not s:
        if default_if_empty is not None:
            return default_if_empty
        raise OsuParseError(reason, "Empty numeric integer field")
    return int(round(_parse_finite_float(s, reason)))


_MIN_INT32 = -(1 << 31)
_MAX_INT32 = (1 << 31) - 1
_MAX_INT64 = (1 << 63) - 1


def _parse_optional_positive_id(val: str | None) -> int | None:
    if val is None:
        return None
    s = val.strip()
    if not s:
        return None
    try:
        v = int(s)
    except ValueError:
        return None
    return v if 0 < v <= _MAX_INT64 else None


def _fmt_float(val: float, decimals: int) -> str:
    if val == 0.0:
        return "0"
    s = f"{val:.{decimals}f}".rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def parse_osu_lossless(
    raw_bytes: bytes,
    *,
    stats: dict[str, int] | None = None,
) -> LosslessOsuChart:
    """Parse raw .osu bytes (v3–v14) into a lossless 4K Mania representation."""
    text = _decode_osu_bytes(raw_bytes)
    lines = text.splitlines()

    general: dict[str, str] = {}
    metadata: dict[str, str] = {}
    difficulty: dict[str, str] = {}
    raw_timing_lines: list[str] = []
    raw_hit_lines: list[str] = []

    section = ""
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("//"):
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip()
            continue
        if section == "General":
            if ":" in line:
                k, v = line.split(":", 1)
                general[k.strip()] = v.strip()
        elif section == "Metadata":
            if ":" in line:
                k, v = line.split(":", 1)
                metadata[k.strip()] = v.strip()
        elif section == "Difficulty":
            if ":" in line:
                k, v = line.split(":", 1)
                difficulty[k.strip()] = v.strip()
        elif section == "TimingPoints":
            raw_timing_lines.append(line)
        elif section == "HitObjects":
            raw_hit_lines.append(line)

    # Validate Mode == 3 (osu!mania) and CircleSize == 4 (4K)
    mode_str = general.get("Mode", "0")
    mode = _parse_finite_int(mode_str, "malformed_general", default_if_empty=0)
    if mode != 3:
        raise OsuParseError("not_mania", f"Unsupported osu! Mode={mode} (require 3)")

    if "CircleSize" not in difficulty or not difficulty["CircleSize"].strip():
        raise OsuParseError("missing_circle_size", "Missing [Difficulty] CircleSize")
    keycount = _parse_finite_int(difficulty["CircleSize"], "malformed_difficulty")
    if keycount != 4:
        raise OsuParseError("not_4k", f"Unsupported Mania keycount={keycount} (require 4)")

    preview_time_ms = max(
        _MIN_INT32,
        min(
            _MAX_INT32,
            _parse_finite_int(
                general.get("PreviewTime", "-1"),
                "malformed_general",
                default_if_empty=-1,
            ),
        ),
    )
    ss_name, general_ss_int = _SAMPLE_SET_MAP.get(
        general.get("SampleSet", "").strip().lower(),
        ("Normal", 1),
    )

    od = (
        _parse_finite_float(difficulty["OverallDifficulty"], "malformed_difficulty")
        if difficulty.get("OverallDifficulty", "").strip()
        else 8.0
    )
    hp = (
        _parse_finite_float(difficulty["HPDrainRate"], "malformed_difficulty")
        if difficulty.get("HPDrainRate", "").strip()
        else 8.0
    )

    # Parse [TimingPoints] preserving exact 0-based file order
    timing_points: list[LosslessTimingPoint] = []
    for tp_order, line in enumerate(raw_timing_lines):
        parts = line.split(",")
        if len(parts) < 2:
            raise OsuParseError("malformed_timing_point", f"TimingPoint has <2 cols: {line!r}")
        time_ms = _parse_finite_float(parts[0], "malformed_timing_point")
        beat_length_ms = _parse_finite_float(parts[1], "malformed_timing_point")

        raw_meter = (
            _parse_finite_int(parts[2], "malformed_timing_point", default_if_empty=4)
            if len(parts) >= 3
            else 4
        )
        raw_ss = (
            _parse_finite_int(parts[3], "malformed_timing_point", default_if_empty=0)
            if len(parts) >= 4
            else 0
        )
        raw_si = (
            _parse_finite_int(parts[4], "malformed_timing_point", default_if_empty=0)
            if len(parts) >= 5
            else 0
        )
        raw_vol = (
            _parse_finite_int(parts[5], "malformed_timing_point", default_if_empty=100)
            if len(parts) >= 6
            else 100
        )
        if len(parts) >= 7 and parts[6].strip() != "":
            uninherited = _parse_finite_int(parts[6], "malformed_timing_point") != 0
        else:
            uninherited = beat_length_ms > 0.0
        raw_eff = (
            _parse_finite_int(parts[7], "malformed_timing_point", default_if_empty=0)
            if len(parts) >= 8
            else 0
        )

        if uninherited:
            meter = 4 if raw_meter <= 0 else max(1, min(255, raw_meter))
        else:
            meter = max(0, min(255, raw_meter))

        timing_points.append(
            LosslessTimingPoint(
                tp_order=tp_order,
                time_ms=time_ms,
                beat_length_ms=beat_length_ms,
                meter=meter,
                sample_set=max(0, min(3, raw_ss)),
                sample_index=max(0, min(65535, raw_si)),
                volume=max(0, min(100, raw_vol)),
                uninherited=uninherited,
                effects=max(0, min(255, raw_eff)),
            )
        )

    # Pre-sort timing points by (time_ms, tp_order) for O(1) amortized active-TP lookup
    sorted_tps = sorted(timing_points, key=lambda tp: (tp.time_ms, tp.tp_order))
    n_tps = len(sorted_tps)
    tp_times = [tp.time_ms for tp in sorted_tps]
    tp_ss_arr = [
        tp.sample_set if tp.sample_set in (1, 2, 3) else general_ss_int for tp in sorted_tps
    ]
    tp_si_arr = [tp.sample_index for tp in sorted_tps]
    tp_vol_arr = [tp.volume for tp in sorted_tps]

    # Parse [HitObjects] with local bindings & fast-path for default "0:0:0:0:" hitsamples
    notes: list[LosslessNote] = []
    append_note = notes.append
    repaired_lns = 0
    _float = float
    _int = int
    _round = round
    _isfinite = math.isfinite
    _floor = math.floor
    _bisect_right = bisect.bisect_right
    _Note = LosslessNote
    tp_cursor = 0
    prev_t = -1e30

    for line in raw_hit_lines:
        parts = line.split(",")
        n_parts = len(parts)
        if n_parts < 5:
            raise OsuParseError("malformed_hitobject", f"HitObject has <5 cols: {line!r}")

        try:
            x = _float(parts[0])
            y_val = _float(parts[1])
            start_time_ms = _float(parts[2])
            obj_type_f = _float(parts[3])
            raw_hs_f = _float(parts[4])
        except ValueError as exc:
            raise OsuParseError("malformed_hitobject", f"Non-numeric HitObject field: {line!r}") from exc

        if not (
            _isfinite(x)
            and _isfinite(y_val)
            and _isfinite(start_time_ms)
            and _isfinite(obj_type_f)
            and _isfinite(raw_hs_f)
        ):
            raise OsuParseError("malformed_hitobject", f"Non-finite HitObject field: {line!r}")

        if start_time_ms == 0.0:
            start_time_ms = 0.0
        obj_type = _int(_round(obj_type_f))
        raw_hs = _int(_round(raw_hs_f))

        lane = _floor(x * 0.0078125)
        if lane < 0:
            lane = 0
        elif lane > 3:
            lane = 3

        hitsound = 0 if raw_hs < 0 else (255 if raw_hs > 255 else raw_hs)
        is_ln = bool(obj_type & 128)

        # Active TimingPoint lookup (O(1) amortized for monotonic notes; bisect fallback otherwise)
        if n_tps == 0:
            tp_ss = general_ss_int
            tp_si = 0
            tp_vol = 100
        else:
            if start_time_ms >= prev_t:
                while tp_cursor + 1 < n_tps and tp_times[tp_cursor + 1] <= start_time_ms:
                    tp_cursor += 1
                idx_tp = tp_cursor if tp_times[tp_cursor] <= start_time_ms else 0
            else:
                idx_tp = _bisect_right(tp_times, start_time_ms) - 1
                if idx_tp < 0:
                    idx_tp = 0
                tp_cursor = idx_tp
            tp_ss = tp_ss_arr[idx_tp]
            tp_si = tp_si_arr[idx_tp]
            tp_vol = tp_vol_arr[idx_tp]
        prev_t = start_time_ms

        if is_ln:
            if n_parts < 6:
                raise OsuParseError("malformed_hitobject", f"Truncated Mania LN missing endTime: {line!r}")
            col5 = parts[5].strip()
            if not col5:
                raise OsuParseError("malformed_hitobject", f"Truncated Mania LN missing endTime: {line!r}")
            colon_pos = col5.find(":")
            if colon_pos == -1:
                end_str = col5
                hs_tail = ""
            else:
                end_str = col5[:colon_pos]
                hs_tail = col5[colon_pos + 1 :]
            if not end_str.strip():
                raise OsuParseError("malformed_hitobject", f"Empty Mania LN endTime: {line!r}")
            try:
                end_time_ms = _float(end_str)
            except ValueError as exc:
                raise OsuParseError("malformed_hitobject", f"Non-numeric LN endTime: {line!r}") from exc
            if not _isfinite(end_time_ms):
                raise OsuParseError("malformed_hitobject", f"Non-finite LN endTime: {line!r}")
            if end_time_ms == 0.0:
                end_time_ms = 0.0
            if end_time_ms <= start_time_ms:
                is_ln = False
                end_time_ms = start_time_ms
                repaired_lns += 1
        else:
            end_time_ms = start_time_ms
            hs_tail = parts[5].strip() if n_parts >= 6 else ""

        # Fast-path for standard default hitsample ("0:0:0:0:" or empty)
        if not hs_tail or hs_tail == "0:0:0:0:":
            append_note(
                _Note(
                    start_time_ms,
                    end_time_ms,
                    lane,
                    is_ln,
                    hitsound,
                    tp_ss,
                    tp_ss,
                    tp_si,
                    tp_vol,
                    None,
                )
            )
            continue

        hs_parts = hs_tail.split(":", 4)
        n_hsp = len(hs_parts)
        raw_normal = (
            _parse_finite_int(hs_parts[0], "malformed_hitobject", default_if_empty=0)
            if n_hsp >= 1
            else 0
        )
        raw_add = (
            _parse_finite_int(hs_parts[1], "malformed_hitobject", default_if_empty=0)
            if n_hsp >= 2
            else 0
        )
        raw_idx = (
            _parse_finite_int(hs_parts[2], "malformed_hitobject", default_if_empty=0)
            if n_hsp >= 3
            else 0
        )
        raw_vol = (
            _parse_finite_int(hs_parts[3], "malformed_hitobject", default_if_empty=0)
            if n_hsp >= 4
            else 0
        )
        raw_fname = hs_parts[4].strip() if n_hsp >= 5 else ""

        normal_set = raw_normal if raw_normal in (1, 2, 3) else tp_ss
        addition_set = raw_add if raw_add in (1, 2, 3) else normal_set
        sample_index = raw_idx if raw_idx > 0 else tp_si
        if sample_index < 0:
            sample_index = 0
        elif sample_index > 65535:
            sample_index = 65535
        volume = raw_vol if raw_vol > 0 else tp_vol
        if volume < 0:
            volume = 0
        elif volume > 100:
            volume = 100

        append_note(
            _Note(
                start_time_ms,
                end_time_ms,
                lane,
                is_ln,
                hitsound,
                normal_set,
                addition_set,
                sample_index,
                volume,
                raw_fname if raw_fname else None,
            )
        )

    if stats is not None and repaired_lns > 0:
        stats["repaired_degenerate_lns"] = stats.get("repaired_degenerate_lns", 0) + repaired_lns

    notes.sort(key=lambda n: (n.start_time_ms, n.lane, n.end_time_ms))

    return LosslessOsuChart(
        title=metadata.get("Title", ""),
        title_unicode=metadata.get("TitleUnicode", ""),
        artist=metadata.get("Artist", ""),
        artist_unicode=metadata.get("ArtistUnicode", ""),
        creator=metadata.get("Creator", ""),
        version=metadata.get("Version", ""),
        tags=metadata.get("Tags", ""),
        beatmap_id=_parse_optional_positive_id(metadata.get("BeatmapID")),
        beatmapset_id=_parse_optional_positive_id(metadata.get("BeatmapSetID")),
        audio_filename=general.get("AudioFilename", ""),
        preview_time_ms=preview_time_ms,
        general_sample_set=ss_name,
        overall_difficulty=od,
        hp_drain_rate=hp,
        keycount=keycount,
        timing_points=tuple(timing_points),
        notes=tuple(notes),
    )


def serialize_osu_lossless(
    chart: LosslessOsuChart,
    *,
    include_green_sv: bool = True,
) -> str:
    """Serialize a LosslessOsuChart back to canonical .osu v14 text."""
    bid = chart.beatmap_id if chart.beatmap_id is not None else 0
    bset = chart.beatmapset_id if chart.beatmapset_id is not None else -1

    out: list[str] = [
        "osu file format v14",
        "",
        "[General]",
        f"AudioFilename: {chart.audio_filename}",
        "AudioLeadIn: 0",
        f"PreviewTime: {chart.preview_time_ms}",
        "Countdown: 0",
        f"SampleSet: {chart.general_sample_set}",
        "StackLeniency: 0.7",
        "Mode: 3",
        "LetterboxInBreaks: 0",
        "SpecialStyle: 0",
        "WidescreenStoryboard: 0",
        "",
        "[Metadata]",
        f"Title:{chart.title}",
        f"TitleUnicode:{chart.title_unicode}",
        f"Artist:{chart.artist}",
        f"ArtistUnicode:{chart.artist_unicode}",
        f"Creator:{chart.creator}",
        f"Version:{chart.version}",
        "Source:",
        f"Tags:{chart.tags}",
        f"BeatmapID:{bid}",
        f"BeatmapSetID:{bset}",
        "",
        "[Difficulty]",
        f"HPDrainRate:{_fmt_float(chart.hp_drain_rate, 6)}",
        f"CircleSize:{chart.keycount}",
        f"OverallDifficulty:{_fmt_float(chart.overall_difficulty, 6)}",
        "ApproachRate:5",
        "SliderMultiplier:1.4",
        "SliderTickRate:1",
        "",
        "[TimingPoints]",
    ]

    ordered_tps = sorted(chart.timing_points, key=lambda tp: tp.tp_order)
    for tp in ordered_tps:
        if not include_green_sv and not tp.uninherited:
            continue
        t_s = _fmt_float(tp.time_ms, 6)
        bl_s = _fmt_float(tp.beat_length_ms, 9)
        u_int = 1 if tp.uninherited else 0
        out.append(
            f"{t_s},{bl_s},{tp.meter},{tp.sample_set},{tp.sample_index},{tp.volume},{u_int},{tp.effects}"
        )

    out.extend(["", "[HitObjects]"])

    ordered_notes = sorted(chart.notes, key=lambda n: (n.start_time_ms, n.lane, n.end_time_ms))
    for n in ordered_notes:
        x = int((n.lane + 0.5) * 128)
        st_s = _fmt_float(n.start_time_ms, 6)
        vol = 1 if (not include_green_sv and n.volume == 0) else n.volume
        fname = n.filename or ""
        hs_str = f"{n.normal_set}:{n.addition_set}:{n.sample_index}:{vol}:{fname}"
        if n.is_ln:
            et_s = _fmt_float(n.end_time_ms, 6)
            out.append(f"{x},192,{st_s},128,{n.hitsound},{et_s}:{hs_str}")
        else:
            out.append(f"{x},192,{st_s},1,{n.hitsound},{hs_str}")

    out.append("")
    return "\n".join(out)


def compute_grouped_rows_1ms(notes: Sequence[LosslessNote]) -> int:
    """Anchor-grouped <= 1.0 ms chord-row count over non-negative start_time_ms >= 0.0."""
    times = sorted(n.start_time_ms for n in notes if n.start_time_ms >= 0.0)
    if not times:
        return 0
    rows = 1
    anchor = times[0]
    for t in times[1:]:
        if (t - anchor) > 1.0:
            rows += 1
            anchor = t
    return rows


def compute_has_nontrivial_hitsounds(notes: Sequence[LosslessNote]) -> bool:
    """Detect non-trivial chord-row hitsound/volume authoring (>= 2 pairs & >= 5% non-modal)."""
    if not notes:
        return False
    ordered = sorted(notes, key=lambda n: (n.start_time_ms, n.lane, n.end_time_ms))

    pair_counts: Counter[tuple[int, int]] = Counter()
    total_rows = 0

    anchor = ordered[0].start_time_ms
    row_mask = (ordered[0].hitsound >> 1) & 0x7
    row_max_vol = ordered[0].volume

    for n in ordered[1:]:
        if (n.start_time_ms - anchor) <= 1.0:
            row_mask |= (n.hitsound >> 1) & 0x7
            if n.volume > row_max_vol:
                row_max_vol = n.volume
        else:
            vol_bin = 0 if row_max_vol == 0 else min(4, (row_max_vol - 1) // 20)
            pair_counts[(row_mask, vol_bin)] += 1
            total_rows += 1
            anchor = n.start_time_ms
            row_mask = (n.hitsound >> 1) & 0x7
            row_max_vol = n.volume

    vol_bin = 0 if row_max_vol == 0 else min(4, (row_max_vol - 1) // 20)
    pair_counts[(row_mask, vol_bin)] += 1
    total_rows += 1

    if len(pair_counts) < 2 or total_rows == 0:
        return False
    max_count = max(pair_counts.values())
    non_modal_frac = 1.0 - (max_count / float(total_rows))
    return non_modal_frac >= 0.05


def sanitize_notes_for_sunny(
    notes: Sequence[tuple[float, float, int, bool]],
) -> list[tuple[int, int, int, bool]]:
    """Pure torch-free note sanitizer shared verbatim by Wave-1 Sidecar & Wave-2 EvalChart.

    Drops start_ms < 0.0, rounds timestamps to integer ms, sorts by (s, lane, e), trims
    overlapping same-lane LNs to next_start - 1, and converts any resulting e <= s to Rice.
    """
    cleaned: list[list[int | bool]] = []
    for start_ms, end_ms, lane, is_ln in notes:
        if start_ms < 0.0:
            continue
        s = int(round(start_ms))
        ln_flag = bool(is_ln)
        e = int(round(end_ms)) if ln_flag else s
        if ln_flag and e <= s:
            ln_flag = False
            e = s
        cleaned.append([s, e, int(lane), ln_flag])

    cleaned.sort(key=lambda row: (int(row[0]), int(row[2]), int(row[1])))

    last_idx_by_lane: dict[int, int] = {}
    for idx, row in enumerate(cleaned):
        lane = int(row[2])
        cur_s = int(row[0])
        prev_idx = last_idx_by_lane.get(lane)
        if prev_idx is not None:
            prev = cleaned[prev_idx]
            if bool(prev[3]) and int(prev[1]) >= cur_s:
                new_end = min(int(prev[1]), cur_s - 1)
                if new_end <= int(prev[0]):
                    prev[1] = int(prev[0])
                    prev[3] = False
                else:
                    prev[1] = new_end
        last_idx_by_lane[lane] = idx

    return [(int(r[0]), int(r[1]), int(r[2]), bool(r[3])) for r in cleaned]
