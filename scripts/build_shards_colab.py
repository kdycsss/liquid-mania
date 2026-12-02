"""Colab CLI script to build resumable 4-stem 192-dim int8 shards from uploaded .tar packs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from liquid_mania.data.colab_builder import build_shards_from_packs


def main() -> None:
    parser = argparse.ArgumentParser(description="Build resumable train/val shards from .tar packs on Colab.")
    parser.add_argument("--packs-dir", type=Path, required=True, help="Directory containing pack_*.tar files.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output shard directory (e.g. on Google Drive).")
    parser.add_argument("--work-dir", type=Path, default=Path("/content/tmp_pack"), help="Fast local scratch dir.")
    parser.add_argument("--with-stems", action="store_true", help="Run Demucs htdemucs 4-stem separation (192-dim).")
    parser.add_argument("--audio-storage", choices=["int8", "fp16"], default="int8", help="Audio storage dtype.")
    parser.add_argument("--songs-per-shard", type=int, default=64, help="Songs per shard file.")
    parser.add_argument("--max-events", type=int, default=7500, help="Max sparse events per chart.")
    parser.add_argument("--device", type=str, default="auto", help="cpu, cuda, or auto.")
    parser.add_argument("--only-packs", nargs="*", default=None, help="Optional subset of pack filenames (e.g. pack_019.tar).")
    parser.add_argument("--shard-start-idx", type=int, default=0, help="Minimum shard index to prevent collisions (e.g. 1000).")
    parser.add_argument("--index-suffix", type=str, default="", help="Optional sidecar suffix (e.g. 'supp' -> index_supp.json).")
    parser.add_argument("--demucs-batch-size", type=int, default=4, help="Songs per batched Demucs call (1 disables batching).")
    args = parser.parse_args()

    summary = build_shards_from_packs(
        packs_dir=args.packs_dir,
        out_dir=args.out_dir,
        work_dir=args.work_dir,
        use_stems=args.with_stems,
        audio_storage=args.audio_storage,
        songs_per_shard=args.songs_per_shard,
        max_events=args.max_events,
        device=args.device,
        only_packs=args.only_packs,
        shard_start_idx=args.shard_start_idx,
        index_suffix=args.index_suffix,
        demucs_batch_size=args.demucs_batch_size,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
