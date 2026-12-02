"""CLI inference script to generate playable .osu beatmaps with optional Protocol v1.1 controls."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from ..config import ProjectConfig, load_yaml_config
from ..model.liquid_mania_net import HybridLiquidManiaNet
from ..protocol.audio_features import AudioFeatureExtractor, DemucsStemSeparator
from ..protocol.events import build_condition_vector, events_to_beatmap
from ..protocol.osu_parser import write_osu_file
from ..protocol.priors_v3 import resolve_v3_condition
from ..protocol.schema import COND_DIM_V3, CORE_PATTERN_NAMES, SUBTYPE_PATTERN_NAMES
from .timing import resolve_timing_points, strip_model_sv_points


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
    parser.add_argument("--sr-scale", choices=["sunny", "osu"], default="sunny", help="Star rating scale for --star-rating (default: sunny).")
    parser.add_argument("--dan", type=str, default=None, help="Optional legacy Dan/段位 value: number 0-18 or a name such as Reform5 / Alpha / Delta / Theta.")
    parser.add_argument("--rc-dan", type=str, default=None, help="v3 independent RC Dan value (2-Theta-, e.g. 14 / Delta / Gamma).")
    parser.add_argument("--ln-dan", type=str, default=None, help="v3 independent LN Dan value (1-18, e.g. 12 / 14.5).")
    parser.add_argument("--dan-track", choices=["rc", "ln"], default=None, help="Optional Dan track type.")
    parser.add_argument("--ln-ratio", type=float, default=None, help="Optional target LN ratio in [0, 1].")
    parser.add_argument("--mode", choices=["rc", "hb", "mix", "ln"], default=None, help="Optional mode tag.")
    parser.add_argument("--patterns", nargs="*", default=None, help="Optional pattern tags (e.g. Jumpstream=0.6 Chordjacks=0.4).")
    parser.add_argument("--sv-mode", choices=["none", "subtle", "dynamic"], default=None, help="Optional SV mode.")
    parser.add_argument("--nps", type=float, default=None, help="Optional target NPS.")
    parser.add_argument("--chord-density", type=float, default=None, help="Optional chord density in [0, 1].")
    parser.add_argument("--trait", nargs="*", choices=["tournament", "ln_practice", "vibro_or_sv"], default=None, help="Optional special style traits.")

    # Sampling & timing post-process
    parser.add_argument("--timing-mode", choices=["smart_multi", "auto", "beat_this", "native", "manual"], default="smart_multi", help="Timing estimation strategy (smart_multi keeps constant visual scroll across genuine multi-BPM changes).")
    parser.add_argument("--allow-dynamic-bpm", action="store_true", help="Allow multiple BPM redlines (default locks a single constant BPM redline outside smart_multi).")
    parser.add_argument("--export-sv", action="store_true", help="Export greenline SV points from predicted SV curve (default disabled).")
    parser.add_argument("--keep-model-sv", action="store_true", help="Keep model-generated SV greenlines (default strips model SV while preserving constant-scroll multi-BPM).")
    parser.add_argument("--bpm", type=float, default=None, help="Optional manual song BPM override (implies manual timing).")
    parser.add_argument("--offset-ms", type=float, default=0.0, help="Manual first beat offset in ms (used with --bpm or manual mode).")
    parser.add_argument("--snap-divisor", type=int, default=48, help="Beat snap divisor (4=1/4, 12=1/4+1/3, 24=1/4+1/3+1/6+1/8, 48=v3, 0 disables).")
    parser.add_argument("--onset-mode", choices=["grid", "raw"], default="grid", help="Onset selection strategy (grid=hierarchical beat-grid prominence, raw=legacy peaks+snap).")
    parser.add_argument("--onset-threshold", type=float, default=0.35, help="Stage A onset threshold.")
    parser.add_argument("--adaptive-delta", type=float, default=0.02, help="Local prominence delta over baseline for grid onset picking.")
    parser.add_argument("--temperature", type=float, default=0.9, help="Lane sampling temperature (0 for greedy).")
    parser.add_argument("--time-temperature", type=float, default=0.5, help="Continuous inter-event timing temperature (v2 Hawkes / v3 Metrical).")
    parser.add_argument("--cfg-scale", type=float, default=1.5, help="Quality/CFG guidance scale (1.0 disables).")
    parser.add_argument("--style-cfg-scale", type=float, default=1.25, help="Style adherence CFG scale in v3 dual guidance (1.0 = pure Autoguidance).")
    parser.add_argument("--guidance-mode", choices=["auto", "dual", "cfg", "autoguidance"], default="auto", help="Guidance strategy (auto uses Dual Quality+Style on v3, CFG on v2).")
    parser.add_argument("--stem-focus", type=str, default=None, help="Optional 4-stem focus preset (drums/bass/vocals/melody/rhythm/balanced).")
    parser.add_argument("--forbid-triplets", action="store_true", help="Disallow 1/3 and 1/6 triplet subdivisions.")
    parser.add_argument("--max-chord-size", type=int, default=None, help="Hard cap on simultaneous note hits per row (e.g. 3 forbids 4K walls).")
    parser.add_argument("--forbid-ln", action="store_true", help="Hard guarantee zero LN heads (pure RC).")
    parser.add_argument("--anti-bullet-mode", choices=["adaptive", "strict"], default="adaptive", help="Anti-bullet guard mode (adaptive allows 1/4-beat 2-jacks at high BPM while blocking Vibro streaks).")
    parser.add_argument("--rerank-n", type=int, default=1, help="Best-of-N first-principles Sunny + playability reranking (1/2/4).")
    parser.add_argument("--min-event-gap-ms", type=float, default=25.0, help="Minimum inter-event interval (ms) in continuous sampling.")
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
    from .service import _clean_micro_lns, _parse_v3_skills_and_subtypes, parse_dan_value

    args = build_argparser().parse_args(argv)
    args.dan = parse_dan_value(args.dan)
    rc_dan_val = parse_dan_value(args.rc_dan) if args.rc_dan else None
    ln_dan_val = parse_dan_value(args.ln_dan) if args.ln_dan else None
    cfg = load_yaml_config(args.config) if args.config else ProjectConfig()

    device_str = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    device = torch.device(device_str)

    # Load checkpoint FIRST so its embedded project_config (audio_dim=192/use_stems, M_BAL layers, v3 class_weights=1.0)
    # drives both audio feature extraction and model instantiation accurately.
    ckpt = None
    if args.checkpoint is not None:
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        if isinstance(ckpt, dict) and isinstance(ckpt.get("project_config"), dict):
            from ..config import ModelConfig, ProtocolConfig, TrainConfig, _merge_dataclass
            raw_pc = ckpt["project_config"]
            cfg = ProjectConfig(
                protocol=_merge_dataclass(ProtocolConfig, raw_pc.get("protocol")),
                model=_merge_dataclass(ModelConfig, raw_pc.get("model")),
                train=_merge_dataclass(TrainConfig, raw_pc.get("train")),
            )

    extractor = AudioFeatureExtractor(cfg.protocol).to(device).eval()
    stem_sep = DemucsStemSeparator(device=device_str) if cfg.protocol.use_stems else None
    audio_feat = extractor.extract_from_file(args.audio, as_fp16=False, stem_separator=stem_sep).to(device)

    model = HybridLiquidManiaNet(cfg.protocol, cfg.model).to(device)
    if ckpt is not None:
        if isinstance(ckpt, dict) and ("ema_state" in ckpt or "model_state" in ckpt):
            state = ckpt["model_state"] if (args.no_ema or "ema_state" not in ckpt) else ckpt["ema_state"]
        else:
            state = ckpt
        model.load_state_dict(state)
    model.eval()

    is_v3 = bool(
        str(cfg.protocol.protocol_version).lower().startswith("v3")
        or int(cfg.protocol.cond_dim) >= COND_DIM_V3
        or str(cfg.model.timing_head_type).lower() == "metrical"
    )
    eff_guidance = ("dual" if is_v3 else "cfg") if args.guidance_mode == "auto" else args.guidance_mode
    eff_style_scale = args.style_cfg_scale if eff_guidance == "dual" else 1.0
    traits_list = list(args.trait or [])

    from .service import InferenceEngine

    tps_in = resolve_timing_points(
        audio_path=args.audio,
        timing_mode=args.timing_mode,
        bpm=args.bpm,
        offset_ms=args.offset_ms,
        device=device_str,
        constant_bpm=not args.allow_dynamic_bpm,
    )
    is_multi_bpm = bool(tps_in and sum(1 for tp in tps_in if tp.uninherited and tp.beat_length > 0) > 1)

    resolved_meta: dict = {}
    sk_d = None
    if is_v3:
        sk_d, sb_d = _parse_v3_skills_and_subtypes(args.patterns)
        v3_mode = "HB" if (args.mode and args.mode.lower() == "mix") else args.mode
        if args.dan is not None and rc_dan_val is None and ln_dan_val is None:
            is_ln_tr = (
                (args.dan_track == "ln")
                if args.dan_track is not None
                else ((args.ln_ratio or 0.0) > 0.15 or (v3_mode or "").upper() in ("HB", "LN"))
            )
            if is_ln_tr:
                ln_dan_val = args.dan
            else:
                rc_dan_val = args.dan
        cond_vec, resolved_meta = resolve_v3_condition(
            keycount=args.keycount,
            star_rating=args.star_rating,
            sr_scale=args.sr_scale,
            rc_dan=rc_dan_val,
            ln_dan=ln_dan_val,
            ln_ratio=args.ln_ratio,
            mode_tag=v3_mode,
            skill_10d=sk_d,
            sub_20d=sb_d,
            nps=args.nps,
            chord_density=args.chord_density,
            sv_mode=args.sv_mode or ("none" if not args.keep_model_sv else None),
            tournament="tournament" in traits_list,
            ln_practice="ln_practice" in traits_list,
            is_multi_bpm=is_multi_bpm,
            quality_score=0.84,
            is_core=True,
            hand_bal_target=0.004,
            stem_focus=InferenceEngine._parse_stem_focus(args.stem_focus),
        )
    else:
        core_p, sub_p = _parse_patterns(args.patterns)
        traits = {t: True for t in traits_list} if traits_list else None
        eff_dan = args.dan if args.dan is not None else (ln_dan_val if ln_dan_val is not None else rc_dan_val)
        dan_is_ln = (args.dan_track == "ln") if args.dan_track is not None else ((args.ln_ratio or 0.0) > 0.15 if eff_dan is not None else None)
        cond_vec = build_condition_vector(
            keycount=args.keycount,
            star_rating=args.star_rating,
            dan_numeric=eff_dan,
            dan_is_ln=dan_is_ln,
            ln_ratio=args.ln_ratio,
            mode_tag=args.mode,
            core_patterns=core_p,
            subtype_patterns=sub_p,
            sv_mode=args.sv_mode,
            nps=args.nps,
            chord_density=args.chord_density,
            traits=traits,
        ).vector

    class_weights = [
        cfg.train.empty_class_weight,
        1.0,
        cfg.train.ln_head_class_weight,
        cfg.train.ln_tail_class_weight,
    ]
    from ..training.grpo_v3 import compute_playability_reward

    raw_pat_lower = {str(x).split("=", 1)[0].strip().lower() for x in (args.patterns or [])}
    is_jack_style = bool(raw_pat_lower & {"jack", "jacks", "rc_jack", "chordjacks", "longjacks", "minijacks", "gluts"})
    best_gen = None
    best_r = -1e9
    for _ in range(max(1, min(4, int(args.rerank_n)))):
        cand = model.generate_from_features(
            audio_feat=audio_feat,
            cond_vec=cond_vec.to(device),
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
            style_cfg_scale=eff_style_scale,
            guidance_mode=eff_guidance,
            time_temperature=args.time_temperature,
            min_event_gap_ms=args.min_event_gap_ms,
            min_same_lane_gap_ms=args.min_same_lane_gap_ms,
            anti_bullet_mode=args.anti_bullet_mode,
            target_is_jack=is_jack_style,
            forbid_triplets=args.forbid_triplets,
            max_chord_size=args.max_chord_size,
            forbid_ln=args.forbid_ln,
            constant_bpm=not args.allow_dynamic_bpm,
        )
        if args.rerank_n <= 1:
            best_gen = cand
            break
        r_sc, _ = compute_playability_reward(
            cand["timestamps_ms"].numpy(),
            cand["lane_states"].numpy(),
            target_sunny_sr=resolved_meta.get("sunny_sr") or args.star_rating,
            target_ln_ratio=resolved_meta.get("ln_ratio") if resolved_meta else args.ln_ratio,
            target_is_jack=is_jack_style,
            target_mode=resolved_meta.get("effective_mode") if args.mode else None,
            target_skill_10d=sk_d,
            keycount=args.keycount,
        )
        if best_gen is None or r_sc > best_r:
            best_gen = cand
            best_r = r_sc
    assert best_gen is not None
    gen = best_gen

    tps = gen["timing_points"]
    sr_label = f" {args.star_rating:.1f}*" if args.star_rating is not None else ""
    beatmap = events_to_beatmap(
        timestamps_ms=gen["timestamps_ms"],
        lane_states=gen["lane_states"],
        keycount=args.keycount,
        timing_points=tps,
        sv_pred=gen["sv_pred"] if (args.export_sv and args.keep_model_sv) else None,
        fps=cfg.protocol.fps,
        audio_filename=args.audio.name,
        title=args.title or args.audio.stem,
        artist=args.artist,
        version=f"{args.keycount}K Liquid-Mania{sr_label}",
    )
    _clean_micro_lns(beatmap, min_ln_ms=40)
    if not args.keep_model_sv:
        beatmap.timing_points = strip_model_sv_points(
            beatmap.timing_points,
            duration_ms=float(audio_feat.shape[0]) * (1000.0 / float(cfg.protocol.fps)),
            preserve_bpm_compensation=True,
        )
    return write_osu_file(beatmap, args.output)


if __name__ == "__main__":
    main()
