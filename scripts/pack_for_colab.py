"""CLI script to pack filtered 4K audio + .osu + MMA tags into Google Drive .tar bundles."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from liquid_mania.data.colab_packer import PackConfig, pack_lazer_for_colab


def main() -> None:
    parser = argparse.ArgumentParser(description="Pack osu!lazer 4K audio+.osu into core-first .tar packs for Colab.")
    parser.add_argument("--lazer-dir", type=Path, default=Path(r"F:\osufile"), help="Path to osu!lazer data root.")
    parser.add_argument("--out-dir", type=Path, default=Path(r"E:\liquid_mania_colab_upload"), help="Output folder for .tar packs.")
    parser.add_argument("--max-pack-gb", type=float, default=2.0, help="Target max size per .tar pack in GB.")
    parser.add_argument("--no-mma", action="store_true", help="Disable osumania_map_analyser precomputation.")
    parser.add_argument("--mma-dir", type=Path, default=Path(r"E:\liquid_mania_4k_shards\_deps\osumania_map_analyser"))
    parser.add_argument("--limit-songs", type=int, default=None, help="Optional cap on songs (for testing).")
    parser.add_argument("--dry-run", action="store_true", help="Count packs and total upload size without writing .tar files.")
    args = parser.parse_args()

    cfg = PackConfig(
        lazer_dir=args.lazer_dir,
        out_dir=args.out_dir,
        max_pack_gb=args.max_pack_gb,
        use_mma=not args.no_mma,
        mma_dir=args.mma_dir,
        limit_songs=args.limit_songs,
    )
    summary = pack_lazer_for_colab(cfg, dry_run=args.dry_run)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
