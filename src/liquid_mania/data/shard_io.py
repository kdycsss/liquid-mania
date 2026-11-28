"""Song-grouped .pt shard writer and reader (Protocol v1.0)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch


def write_song_shards(
    songs: list[dict[str, Any]],
    out_dir: str | Path,
    songs_per_shard: int = 64,
    prefix: str = "shard",
) -> list[Path]:
    """Write song-grouped records into .pt shard files and an index.json manifest."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    shard_paths: list[Path] = []
    manifest: list[dict[str, Any]] = []

    for shard_idx in range(0, len(songs), songs_per_shard):
        chunk = songs[shard_idx : shard_idx + songs_per_shard]
        shard_name = f"{prefix}_{len(shard_paths):04d}.pt"
        shard_file = out_path / shard_name
        torch.save(chunk, shard_file)
        shard_paths.append(shard_file)

        for song_offset, song in enumerate(chunk):
            n_frames = int(
                song["audio_feat_i8"].shape[0]
                if "audio_feat_i8" in song
                else song["audio_feat"].shape[0]
            )
            for chart_offset, chart in enumerate(song["charts"]):
                manifest.append(
                    {
                        "shard": shard_name,
                        "song_offset": song_offset,
                        "chart_offset": chart_offset,
                        "song_id": song["song_id"],
                        "beatmap_id": chart.get("beatmap_id", ""),
                        "keycount": int(chart["keycount"]),
                        "tier": chart.get("tier", "core"),
                        "num_frames": n_frames,
                        "num_events": int(chart["timestamps_ms"].shape[0]),
                    }
                )

    (out_path / "index.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return shard_paths


def read_shard(path: str | Path) -> list[dict[str, Any]]:
    """Load a single .pt shard file."""
    return torch.load(Path(path), map_location="cpu", weights_only=False)


def load_shard_index(shard_dir: str | Path) -> list[dict[str, Any]]:
    """Load index.json from a shard directory, or build it dynamically from shard_*.pt."""
    base = Path(shard_dir)
    index_path = base / "index.json"
    if index_path.exists():
        return json.loads(index_path.read_text(encoding="utf-8"))

    manifest: list[dict[str, Any]] = []
    for shard_file in sorted(base.glob("*.pt")):
        songs = read_shard(shard_file)
        for song_offset, song in enumerate(songs):
            n_frames = int(
                song["audio_feat_i8"].shape[0]
                if "audio_feat_i8" in song
                else song["audio_feat"].shape[0]
            )
            for chart_offset, chart in enumerate(song["charts"]):
                manifest.append(
                    {
                        "shard": shard_file.name,
                        "song_offset": song_offset,
                        "chart_offset": chart_offset,
                        "song_id": song["song_id"],
                        "beatmap_id": chart.get("beatmap_id", ""),
                        "keycount": int(chart["keycount"]),
                        "tier": chart.get("tier", "core"),
                        "num_frames": n_frames,
                        "num_events": int(chart["timestamps_ms"].shape[0]),
                    }
                )
    return manifest
