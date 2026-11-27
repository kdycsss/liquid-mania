"""CLI script to clean osu!lazer 4K mania beatmaps into Protocol v1.1 shards."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from liquid_mania.data.lazer_cleaner import CleanConfig, clean_and_shard_4k


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean osu!lazer 4K mania beatmaps into Protocol v1.1 shards.")
    parser.add_argument("--lazer-dir", type=Path, default=Path(r"F:\osufile"), help="Path to osu!lazer data root.")
    parser.add_argument("--out-dir", type=Path, default=Path(r"E:\liquid_mania_4k_shards"), help="Output shard directory.")
    parser.add_argument(
        "--statuses",
        nargs="+",
        default=["ranked", "approved", "qualified", "loved", "graveyard", "unsubmitted"],
        help="Allowed beatmap statuses (or 'all').",
    )
    parser.add_argument("--min-sr", type=float, default=2.5, help="Minimum star rating.")
    parser.add_argument("--max-sr", type=float, default=9.5, help="Maximum star rating for normal (LN<=0.5) charts.")
    parser.add_argument("--max-sr-ln", type=float, default=11.0, help="Strict upper star rating (<) for LN>0.5 charts.")
    parser.add_argument("--min-sec", type=float, default=30.0, help="Minimum duration in seconds.")
    parser.add_argument("--max-sec", type=float, default=360.0, help="Maximum duration in seconds.")
    parser.add_argument("--min-notes", type=int, default=50, help="Minimum number of notes per chart.")
    parser.add_argument("--max-events", type=int, default=4000, help="Maximum sparse events per chart.")
    parser.add_argument("--songs-per-shard", type=int, default=64, help="Number of songs per .pt shard.")
    parser.add_argument("--val-ratio", type=float, default=0.05, help="Validation song split ratio.")
    parser.add_argument("--audio-storage", choices=["int8", "fp16"], default="int8", help="Audio tensor storage format.")
    parser.add_argument("--with-stems", action="store_true", help="Include Demucs 4-stem features (192-dim instead of 128-dim).")
    parser.add_argument("--no-mma", action="store_true", help="Disable osumania_map_analyser Node.js labeling.")
    parser.add_argument("--mma-dir", type=Path, default=Path(r"E:\liquid_mania_4k_shards\_deps\osumania_map_analyser"))
    parser.add_argument("--limit-songs", type=int, default=None, help="Optional cap on unique songs (for testing).")
    parser.add_argument("--device", type=str, default="auto", help="cpu, cuda, or auto.")
    parser.add_argument("--dry-run", action="store_true", help="Filter and estimate output size without decoding audio.")
    args = parser.parse_args()

    cfg = CleanConfig(
        lazer_dir=args.lazer_dir,
        out_dir=args.out_dir,
        keycount=4,
        allowed_statuses=tuple(args.statuses),
        min_star_rating=args.min_sr,
        max_star_rating=args.max_sr,
        max_star_rating_high_ln=args.max_sr_ln,
        min_duration_sec=args.min_sec,
        max_duration_sec=args.max_sec,
        min_notes=args.min_notes,
        max_events=args.max_events,
        songs_per_shard=args.songs_per_shard,
        val_ratio=args.val_ratio,
        audio_storage=args.audio_storage,
        use_stems=args.with_stems,
        use_mma=not args.no_mma,
        mma_dir=args.mma_dir,
        limit_songs=args.limit_songs,
        device=args.device,
    )
    report = clean_and_shard_4k(cfg, dry_run=args.dry_run)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
