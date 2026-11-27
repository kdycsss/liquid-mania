"""Dependency-free .osu (v14) parser and serializer for osu!mania."""

from __future__ import annotations

import math
from pathlib import Path

from .schema import ManiaBeatmap, ManiaNote, TimingPoint


def _parse_kv(line: str) -> tuple[str, str] | None:
    if ":" not in line:
        return None
    k, v = line.split(":", 1)
    return k.strip(), v.strip()


def _sanitize_notes(notes: list[ManiaNote], keycount: int) -> list[ManiaNote]:
    """Ensure notes per lane are strictly non-overlapping so state machine legality holds."""
    sorted_notes = sorted(notes, key=lambda n: (n.start_time_ms, n.end_time_ms, n.lane))
    last_busy_ms = [-10**9] * keycount
    cleaned: list[ManiaNote] = []

    for note in sorted_notes:
        lane = max(0, min(keycount - 1, note.lane))
        start = int(note.start_time_ms)
        if start <= last_busy_ms[lane]:
            continue

        if note.is_ln and note.end_time_ms > start:
            end = int(note.end_time_ms)
            cleaned.append(
                ManiaNote(
                    lane=lane,
                    start_time_ms=start,
                    end_time_ms=end,
                    is_ln=True,
                    hitsound=note.hitsound,
                )
            )
            last_busy_ms[lane] = end
        else:
            cleaned.append(
                ManiaNote(
                    lane=lane,
                    start_time_ms=start,
                    end_time_ms=start,
                    is_ln=False,
                    hitsound=note.hitsound,
                )
            )
            last_busy_ms[lane] = start

    return cleaned


def parse_osu_text(text: str, require_mania: bool = True) -> ManiaBeatmap:
    """Parse raw .osu v14 file text into a sanitized ManiaBeatmap."""
    section = ""
    general: dict[str, str] = {}
    metadata: dict[str, str] = {}
    difficulty: dict[str, str] = {}
    timing_points: list[TimingPoint] = []
    raw_notes: list[ManiaNote] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("//"):
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip()
            continue

        if section == "General":
            kv = _parse_kv(line)
            if kv:
                general[kv[0]] = kv[1]
        elif section == "Metadata":
            kv = _parse_kv(line)
            if kv:
                metadata[kv[0]] = kv[1]
        elif section == "Difficulty":
            kv = _parse_kv(line)
            if kv:
                difficulty[kv[0]] = kv[1]
        elif section == "TimingPoints":
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2:
                time_ms = float(parts[0])
                beat_length = float(parts[1])
                meter = int(parts[2]) if len(parts) > 2 and parts[2] else 4
                sample_set = int(parts[3]) if len(parts) > 3 and parts[3] else 0
                sample_index = int(parts[4]) if len(parts) > 4 and parts[4] else 0
                volume = int(parts[5]) if len(parts) > 5 and parts[5] else 100
                uninherited = bool(int(parts[6])) if len(parts) > 6 and parts[6] else (beat_length > 0)
                effects = int(parts[7]) if len(parts) > 7 and parts[7] else 0
                timing_points.append(
                    TimingPoint(
                        time_ms=time_ms,
                        beat_length=beat_length,
                        meter=meter,
                        sample_set=sample_set,
                        sample_index=sample_index,
                        volume=volume,
                        uninherited=uninherited,
                        effects=effects,
                    )
                )
        elif section == "HitObjects":
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 5:
                continue
            x = float(parts[0])
            time_ms = int(round(float(parts[2])))
            obj_type = int(parts[3])
            hitsound = int(parts[4])
            is_ln = (obj_type & 128) != 0
            end_time_ms = time_ms
            if is_ln and len(parts) >= 6:
                end_field = parts[5].split(":", 1)[0].strip()
                if end_field:
                    end_time_ms = int(round(float(end_field)))
                if end_time_ms <= time_ms:
                    is_ln = False
                    end_time_ms = time_ms
            # Store raw x temporarily in lane field; resolved once keycount is finalized.
            raw_notes.append(
                ManiaNote(
                    lane=int(round(x)),
                    start_time_ms=time_ms,
                    end_time_ms=end_time_ms,
                    is_ln=is_ln,
                    hitsound=hitsound,
                )
            )

    mode = int(general.get("Mode", "0"))
    if require_mania and mode != 3:
        raise ValueError(f"Expected osu!mania (Mode: 3), got Mode: {mode}")

    keycount = max(1, int(round(float(difficulty.get("CircleSize", "4")))))
    resolved_notes = [
        ManiaNote(
            lane=max(0, min(keycount - 1, int(math.floor(n.lane * keycount / 512.0)))),
            start_time_ms=n.start_time_ms,
            end_time_ms=n.end_time_ms,
            is_ln=n.is_ln,
            hitsound=n.hitsound,
        )
        for n in raw_notes
    ]
    timing_points.sort(key=lambda tp: (tp.time_ms, 0 if tp.uninherited else 1))
    notes = _sanitize_notes(resolved_notes, keycount)

    return ManiaBeatmap(
        keycount=keycount,
        notes=notes,
        timing_points=timing_points,
        audio_filename=general.get("AudioFilename", "audio.mp3"),
        title=metadata.get("Title", "Unknown"),
        artist=metadata.get("Artist", "Unknown"),
        creator=metadata.get("Creator", "Liquid-Mania"),
        version=metadata.get("Version", f"{keycount}K"),
        mode=mode,
        overall_difficulty=float(difficulty.get("OverallDifficulty", "8.0")),
        hp_drain_rate=float(difficulty.get("HPDrainRate", "8.0")),
        preview_time=int(float(general.get("PreviewTime", "-1"))),
    )


def parse_osu_file(path: str | Path, require_mania: bool = True) -> ManiaBeatmap:
    """Read and parse a .osu file from disk."""
    text = Path(path).read_text(encoding="utf-8-sig", errors="replace")
    return parse_osu_text(text, require_mania=require_mania)


def lane_to_osu_x(lane: int, keycount: int) -> int:
    """Convert 0-based lane index to osu!mania center x coordinate in [0, 511]."""
    return int(math.floor(((lane + 0.5) * 512.0) / float(keycount)))


def serialize_osu(beatmap: ManiaBeatmap) -> str:
    """Serialize a ManiaBeatmap into valid osu file format v14 text."""
    k = beatmap.keycount
    lines: list[str] = [
        "osu file format v14",
        "",
        "[General]",
        f"AudioFilename: {beatmap.audio_filename}",
        "AudioLeadIn: 0",
        f"PreviewTime: {beatmap.preview_time}",
        "Countdown: 0",
        "SampleSet: Soft",
        "StackLeniency: 0.7",
        f"Mode: {beatmap.mode}",
        "LetterboxInBreaks: 0",
        "SpecialStyle: 0",
        "WidescreenStoryboard: 0",
        "",
        "[Metadata]",
        f"Title:{beatmap.title}",
        f"TitleUnicode:{beatmap.title}",
        f"Artist:{beatmap.artist}",
        f"ArtistUnicode:{beatmap.artist}",
        f"Creator:{beatmap.creator}",
        f"Version:{beatmap.version}",
        "Source:",
        "Tags:liquid-mania ai",
        "BeatmapID:0",
        "BeatmapSetID:-1",
        "",
        "[Difficulty]",
        f"HPDrainRate:{beatmap.hp_drain_rate:g}",
        f"CircleSize:{k}",
        f"OverallDifficulty:{beatmap.overall_difficulty:g}",
        "ApproachRate:5",
        "SliderMultiplier:1.4",
        "SliderTickRate:1",
        "",
        "[TimingPoints]",
    ]

    tps = beatmap.timing_points or [TimingPoint(time_ms=0.0, beat_length=500.0, uninherited=True)]
    for tp in tps:
        uninh = 1 if tp.uninherited else 0
        t_str = str(int(round(tp.time_ms))) if abs(tp.time_ms - round(tp.time_ms)) < 1e-4 else f"{tp.time_ms:.3f}"
        lines.append(
            f"{t_str},{tp.beat_length:.6f},{tp.meter},{tp.sample_set},{tp.sample_index},{tp.volume},{uninh},{tp.effects}"
        )

    lines.extend(["", "[HitObjects]"])
    for note in sorted(beatmap.notes, key=lambda n: (n.start_time_ms, n.lane)):
        x = lane_to_osu_x(note.lane, k)
        if note.is_ln and note.end_time_ms > note.start_time_ms:
            lines.append(
                f"{x},192,{note.start_time_ms},128,{note.hitsound},{note.end_time_ms}:0:0:0:0:"
            )
        else:
            lines.append(f"{x},192,{note.start_time_ms},1,{note.hitsound},0:0:0:0:")

    return "\n".join(lines) + "\n"


def write_osu_file(beatmap: ManiaBeatmap, path: str | Path) -> Path:
    """Write ManiaBeatmap to a .osu file on disk."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(serialize_osu(beatmap), encoding="utf-8")
    return out_path
