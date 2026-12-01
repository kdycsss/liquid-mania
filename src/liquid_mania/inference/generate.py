"""CLI inference script to generate playable .osu beatmaps with optional Protocol v1.1 controls."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from ..config import ProjectConfig, load_yaml_config
from ..model.liquid_mania_net import HybridLiquidManiaNet
from ..protocol.audio_features import AudioFeatureExtractor
from ..protocol.events import build_condition_vector, events_to_beatmap
from ..protocol.osu_parser import write_osu_file
from ..protocol.schema import CORE_PATTERN_NAMES, SUBTYPE_PATTERN_NAMES
from .timing import resolve_timing_points


_PATTERN_ALIASES: dict[str, tuple[dict[str, float], dict[str, float]]] = {
    "jack": ({"Jacks": 1.0}, {"Chordjacks": 0.4, "Longjacks": 0.35, "Minijacks": 0.25}),
    "jacks": ({"Jacks": 1.0}, {}),
    "stamina": ({"Stream": 0.6, "Chordstream": 0.4}, {"Jumpstream": 0.5, "Handstream": 0.5}),
    "speed": (
        {"Stream": 1.0},
        {"Trills": 0.25, "Minitrills": 0.2, "Rolls": 0.2, "Split Trill": 0.15, "Jumptrill": 0.1, "Speedy WC": 0.1},
    ),
    "tech": (
        {"Wildcard": 0.5, "Jacks": 0.5},
        {"Brackets": 0.25, "Chord Rolls": 0.25, "Split Trill": 0.2, "Minijacks": 0.15, "Jacky WC": 0.15},
    ),
    "hybrid": ({"Coordination": 1.0}, {}),
    "wall": ({"Density": 1.0}, {"DCS Density": 0.35, "HS Density": 0.25, "JS Density": 0.25, "Inverse": 0.15}),
}


def _parse_patterns(items: list[str] | None) -> tuple[dict[str, float] | None, dict[str, float] | None]:
    if not items:
        return None, None
    core: dict[str, float] = {}
    sub: dict[str, float] = {}
    core_map = {n.lower(): n for n in CORE_PATTERN_NAMES}
    sub_map = {n.lower(): n for n in SUBTYPE_PATTERN_NAMES}
    for raw in items:
        if "=" in raw:
            name, w_str = raw.split("=", 1)
            weight = float(w_str)
        else:
            name, weight = raw, 1.0
        key = name.strip().lower()
        if key in core_map:
            k_name = core_map[key]
            core[k_name] = core.get(k_name, 0.0) + weight
        elif key in sub_map:
            s_name = sub_map[key]
            sub[s_name] = sub.get(s_name, 0.0) + weight
        elif key in _PATTERN_ALIASES:
            alias_core, alias_sub = _PATTERN_ALIASES[key]
            for ck, cw in alias_core.items():
                core[ck] = core.get(ck, 0.0) + weight * cw
            for sk, sw in alias_sub.items():
                sub[sk] = sub.get(sk, 0.0) + weight * sw
    if core:
        s = sum(core.values())
        if s > 0:
            core = {k: v / s for k, v in core.items()}
    if sub:
        s = sum(sub.values())
        if s > 0:
            sub = {k: v / s for k, v in sub.items()}
    return (core or None), (sub or None)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate an osu!mania .osu beatmap with HybridLiquidManiaNet.")
    parser.add_argument("--audio", type=Path, required=True, help="Path to input audio file (.mp3/.ogg/.wav).")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Path to model checkpoint (.pt).")
    parser.add_argument("--config", type=Path, default=None, help="Optional YAML model config path.")
    parser.add_argument("--output", type=Path, default=Path("generated.osu"), help="Output .osu path.")
    parser.add_argument("--keycount", type=int, default=4, help="Target keycount (e.g. 4 or 7).")

    # All stylistic/difficulty parameters are optional (None => model infers from audio)
    parser.add_argument("--star-rating", type=float, default=None, help="Optional target star rating.")
    parser.add_argument("--dan", type=str, default=None, help="Optional Dan/段位 value: number 0-18 or a name such as Reform5 / Alpha / Delta / Theta.")
    parser.add_argument("--dan-track", choices=["rc", "ln"], default=None, help="Optional Dan track type.")
    parser.add_argument("--ln-ratio", type=float, default=None, help="Optional target LN ratio in [0, 1].")
    parser.add_argument("--mode", choices=["rc", "hb", "mix", "ln"], default=None, help="Optional mode tag.")
    parser.add_argument("--patterns", nargs="*", default=None, help="Optional pattern tags (e.g. Jumpstream=0.6 Chordjacks=0.4).")
    parser.add_argument("--sv-mode", choices=["none", "subtle", "dynamic"], default=None, help="Optional SV mode.")
    parser.add_argument("--nps", type=float, default=None, help="Optional target NPS.")
    parser.add_argument("--chord-density", type=float, default=None, help="Optional chord density in [0, 1].")
    parser.add_argument("--trait", nargs="*", choices=["tournament", "ln_practice", "vibro_or_sv"], default=None, help="Optional special style traits.")

    # Sampling & timing post-process
    parser.add_argument("--timing-mode", choices=["auto", "beat_this", "native", "manual"], default="auto", help="Timing estimation strategy (auto tries Beat This!, falls back to native Stage A head).")
    parser.add_argument("--allow-dynamic-bpm", action="store_true", help="Allow multiple BPM redlines (default locks a single constant BPM redline).")
    parser.add_argument("--export-sv", action="store_true", help="Export greenline SV points from predicted SV curve (default disabled).")
    parser.add_argument("--bpm", type=float, default=None, help="Optional manual song BPM override (implies manual timing).")
    parser.add_argument("--offset-ms", type=float, default=0.0, help="Manual first beat offset in ms (used with --bpm or manual mode).")
    parser.add_argument("--snap-divisor", type=int, default=4, help="Beat snap divisor (4=1/4, 12=1/4+1/3, 24=1/4+1/3+1/8, 0 disables).")
    parser.add_argument("--onset-mode", choices=["grid", "raw"], default="grid", help="Onset selection strategy (grid=hierarchical beat-grid prominence, raw=legacy peaks+snap).")
    parser.add_argument("--onset-threshold", type=float, default=0.35, help="Stage A onset threshold.")
    parser.add_argument("--adaptive-delta", type=float, default=0.02, help="Local prominence delta over baseline for grid onset picking.")
    parser.add_argument("--temperature", type=float, default=0.9, help="Lane sampling temperature (0 for greedy).")
    parser.add_argument("--time-temperature", type=float, default=0.5, help="Continuous inter-event timing temperature (v2 Liquid Hawkes).")
    parser.add_argument("--cfg-scale", type=float, default=1.5, help="Classifier-Free Guidance scale (v2 models, 1.0 disables).")
    parser.add_argument("--min-event-gap-ms", type=float, default=48.0, help="Minimum inter-event interval (ms) in v2 continuous sampling.")
    parser.add_argument("--min-same-lane-gap-ms", type=float, default=90.0, help="Anti-bullet cooldown per lane in ms (0 disables).")
    parser.add_argument("--debias-strength", type=float, default=1.0, help="Log-class-weight prior debias strength (1.0 cancels training class_weights).")
    parser.add_argument("--no-debias", action="store_true", help="Disable Bayes prior debiasing against training class_weights.")
    parser.add_argument("--allow-empty-veto", action="store_true", help="Allow Stage B decoder to emit all-empty rows to filter false onset peaks.")
    parser.add_argument("--title", type=str, default=None, help="Beatmap title metadata.")
    parser.add_argument("--artist", type=str, default="Unknown", help="Beatmap artist metadata.")
    parser.add_argument("--no-ema", action="store_true", help="Load raw model_state instead of ema_state from checkpoint.")
    parser.add_argument("--device", type=str, default="auto", help="cpu, cuda, or auto.")
    return parser


def main(argv: list[str] | None = None) -> Path:
    from .service import parse_dan_value  # local import: service imports _parse_patterns from this module

    args = build_argparser().parse_args(argv)
    args.dan = parse_dan_value(args.dan)
    cfg = load_yaml_config(args.config) if args.config else ProjectConfig()

    device_str = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    device = torch.device(device_str)

    extractor = AudioFeatureExtractor(cfg.protocol).to(device)
    audio_feat = extractor.extract_from_file(args.audio, as_fp16=False).to(device)

    model = HybridLiquidManiaNet(cfg.protocol, cfg.model).to(device)
    if args.checkpoint is not None:
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        if isinstance(ckpt, dict) and "project_config" in ckpt and args.config is None:
            from ..config import LossWeightsConfig, ModelConfig, ProtocolConfig, TrainConfig, _merge_dataclass
            raw_pc = ckpt["project_config"]
            cfg = ProjectConfig(
                protocol=_merge_dataclass(ProtocolConfig, raw_pc.get("protocol")),
                model=_merge_dataclass(ModelConfig, raw_pc.get("model")),
                train=_merge_dataclass(TrainConfig, raw_pc.get("train")),
            )
            model = HybridLiquidManiaNet(cfg.protocol, cfg.model).to(device)
        if isinstance(ckpt, dict) and ("ema_state" in ckpt or "model_state" in ckpt):
            state = ckpt["model_state"] if (args.no_ema or "ema_state" not in ckpt) else ckpt["ema_state"]
        else:
            state = ckpt
        model.load_state_dict(state)
    model.eval()

    core_p, sub_p = _parse_patterns(args.patterns)
    traits = {t: True for t in args.trait} if args.trait else None
    dan_is_ln = (args.dan_track == "ln") if args.dan_track is not None else ((args.ln_ratio or 0.0) > 0.15 if args.dan is not None else None)

    cond = build_condition_vector(
        keycount=args.keycount,
        star_rating=args.star_rating,
        dan_numeric=args.dan,
        dan_is_ln=dan_is_ln,
        ln_ratio=args.ln_ratio,
        mode_tag=args.mode,
        core_patterns=core_p,
        subtype_patterns=sub_p,
        sv_mode=args.sv_mode,
        nps=args.nps,
        chord_density=args.chord_density,
        traits=traits,
    )

    tps_in = resolve_timing_points(
        audio_path=args.audio,
        timing_mode=args.timing_mode,
        bpm=args.bpm,
        offset_ms=args.offset_ms,
        device=device_str,
        constant_bpm=not args.allow_dynamic_bpm,
    )

    class_weights = [
        cfg.train.empty_class_weight,
        1.0,
        cfg.train.ln_head_class_weight,
        cfg.train.ln_tail_class_weight,
    ]
    gen = model.generate_from_features(
        audio_feat=audio_feat,
        cond_vec=cond.vector.to(device),
        keycount=args.keycount,
        onset_threshold=args.onset_threshold,
        temperature=args.temperature,
        bpm=args.bpm,
        offset_ms=args.offset_ms,
        snap_divisor=args.snap_divisor,
        timing_points=tps_in,
        enforce_non_empty=not args.allow_empty_veto,
        class_weights=None if args.no_debias else class_weights,
        debias_strength=0.0 if args.no_debias else args.debias_strength,
        onset_mode=args.onset_mode,
        adaptive_delta=args.adaptive_delta,
        cfg_scale=args.cfg_scale,
        time_temperature=args.time_temperature,
        min_event_gap_ms=args.min_event_gap_ms,
        min_same_lane_gap_ms=args.min_same_lane_gap_ms,
        constant_bpm=not args.allow_dynamic_bpm,
    )

    tps = gen["timing_points"]
    sr_label = f" {args.star_rating:.1f}*" if args.star_rating is not None else ""
    beatmap = events_to_beatmap(
        timestamps_ms=gen["timestamps_ms"],
        lane_states=gen["lane_states"],
        keycount=args.keycount,
        timing_points=tps,
        sv_pred=gen["sv_pred"] if args.export_sv else None,
        fps=cfg.protocol.fps,
        audio_filename=args.audio.name,
        title=args.title or args.audio.stem,
        artist=args.artist,
        version=f"{args.keycount}K Liquid-Mania{sr_label}",
    )
    return write_osu_file(beatmap, args.output)


if __name__ == "__main__":
    main()
