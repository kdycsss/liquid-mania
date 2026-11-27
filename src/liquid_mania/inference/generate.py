"""CLI inference script to generate playable .osu beatmaps from audio."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from ..config import ProjectConfig, load_yaml_config
from ..model.liquid_mania_net import HybridLiquidManiaNet
from ..protocol.audio_features import AudioFeatureExtractor
from ..protocol.events import build_condition_vector, events_to_beatmap
from ..protocol.osu_parser import write_osu_file
from ..protocol.schema import TimingPoint


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate an osu!mania .osu beatmap with HybridLiquidManiaNet.")
    parser.add_argument("--audio", type=Path, required=True, help="Path to input audio file (.mp3/.ogg/.wav).")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Path to model checkpoint (.pt). Optional for dry-run.")
    parser.add_argument("--config", type=Path, default=None, help="Optional YAML model config path.")
    parser.add_argument("--output", type=Path, default=Path("generated.osu"), help="Output .osu path.")
    parser.add_argument("--keycount", type=int, default=4, help="Target keycount (e.g. 4 or 7).")
    parser.add_argument("--star-rating", type=float, default=4.5, help="Target star rating.")
    parser.add_argument("--nps", type=float, default=None, help="Target notes per second (auto-estimated if omitted).")
    parser.add_argument("--ln-ratio", type=float, default=0.25, help="Target long note ratio in [0, 1].")
    parser.add_argument("--chord-density", type=float, default=0.25, help="Target chord density in [0, 1].")
    parser.add_argument("--bpm", type=float, default=140.0, help="Song BPM for grid snapping and timing point.")
    parser.add_argument("--offset-ms", type=float, default=0.0, help="First beat offset in ms.")
    parser.add_argument("--snap-divisor", type=int, default=4, help="Beat snap divisor (0 disables snapping).")
    parser.add_argument("--onset-threshold", type=float, default=0.35, help="Stage A onset threshold.")
    parser.add_argument("--temperature", type=float, default=0.9, help="Sampling temperature (0 for greedy).")
    parser.add_argument("--title", type=str, default=None, help="Beatmap title metadata.")
    parser.add_argument("--artist", type=str, default="Unknown", help="Beatmap artist metadata.")
    parser.add_argument("--device", type=str, default="auto", help="cpu, cuda, or auto.")
    return parser


def main(argv: list[str] | None = None) -> Path:
    args = build_argparser().parse_args(argv)
    cfg = load_yaml_config(args.config) if args.config else ProjectConfig()

    device_str = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    device = torch.device(device_str)

    extractor = AudioFeatureExtractor(cfg.protocol).to(device)
    audio_feat = extractor.extract_from_file(args.audio, as_fp16=False).to(device)  # (T, 128)

    model = HybridLiquidManiaNet(cfg.protocol, cfg.model).to(device)
    if args.checkpoint is not None:
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        state = ckpt["model_state"] if "model_state" in ckpt else ckpt
        model.load_state_dict(state)
    model.eval()

    nps = args.nps if args.nps is not None else max(1.0, args.star_rating * 1.8)
    cond = build_condition_vector(
        keycount=args.keycount,
        star_rating=args.star_rating,
        nps=nps,
        ln_ratio=args.ln_ratio,
        chord_density=args.chord_density,
        main_bpm=args.bpm,
        style_6d=(0.35, 0.25, 0.1, 0.1, 0.1, 0.1),
    )

    gen = model.generate_from_features(
        audio_feat=audio_feat,
        cond_vec=cond.vector.to(device),
        keycount=args.keycount,
        onset_threshold=args.onset_threshold,
        temperature=args.temperature,
        bpm=args.bpm,
        offset_ms=args.offset_ms,
        snap_divisor=args.snap_divisor,
    )

    tps = [TimingPoint(time_ms=args.offset_ms, beat_length=60000.0 / max(1.0, args.bpm), uninherited=True)]
    beatmap = events_to_beatmap(
        timestamps_ms=gen["timestamps_ms"],
        lane_states=gen["lane_states"],
        keycount=args.keycount,
        timing_points=tps,
        sv_pred=gen["sv_pred"],
        fps=cfg.protocol.fps,
        audio_filename=args.audio.name,
        title=args.title or args.audio.stem,
        artist=args.artist,
        version=f"{args.keycount}K AI {args.star_rating:.1f}*",
    )
    return write_osu_file(beatmap, args.output)


if __name__ == "__main__":
    main()
