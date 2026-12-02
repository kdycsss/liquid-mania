"""Tuning Stage B: Automated Per-Mode Inference Hyperparameter Grid Search (RC / HB / LN).

Sweeps `(temperature, time_temperature, cfg_scale, guidance_mode, min_same_lane_gap_ms, rerank_n)`
on held-out audio shards/files, scoring every generated chart with ChartGenEval non-collapsed
Feasibility Redlines + 10-90% Human Typicality Bands + Sunny SR accuracy.

Outputs `configs/inference_presets_v3.json` with separate optimal presets per mode (RC / HB / LN).
"""

from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from liquid_mania.config import load_yaml_config
from liquid_mania.data.dataset import LiquidManiaDataset
from liquid_mania.model.liquid_mania_net import HybridLiquidManiaNet
from liquid_mania.protocol.events import build_condition_vector_v3, events_to_beatmap
from liquid_mania.protocol.schema import COND_DIM_V3, TimingPoint
from liquid_mania.training.grpo_v3 import compute_playability_reward

# Import evaluator directly from sibling script
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_playability import evaluate_beatmap_playability  # noqa: E402


DEFAULT_GRID: dict[str, list[Any]] = {
    "temperature": [0.80, 0.90, 1.00],
    "time_temperature": [0.40, 0.60],
    "cfg_scale": [1.3, 1.5, 1.8],
    "guidance_mode": ["dual", "autoguidance", "cfg"],
    "min_same_lane_gap_ms": [80.0, 90.0],
    "rerank_n": [1, 2],
}


def _score_eval_dict(ev: dict[str, Any]) -> tuple[bool, float]:
    """Rank candidate strictly: hard Feasibility pass first, then composite typicality."""
    feas = ev.get("feasibility", {})
    typ = ev.get("typicality", {})
    passed = bool(feas.get("pass_all", False))

    sr_err = typ.get("sunny_sr_abs_err")
    sr_score = float(np.exp(-((float(sr_err) / 0.6) ** 2))) if sr_err is not None else 0.7
    band_scores = [
        float(typ.get("gram4_entropy_band_score", 0.5)),
        float(typ.get("gram4_rep_band_score", 0.5)),
        float(typ.get("reciprocity_band_score", 0.5)),
        float(typ.get("variety_band_score", 0.5)),
    ]
    hand_imb = float(typ.get("hand_imbalance", 0.05))
    hand_score = float(np.exp(-((max(0.0, hand_imb - 0.015) / 0.04) ** 2)))
    snap = float(feas.get("snap_rate_6ms", 0.0))
    phase_pen = min(1.0, abs(float(feas.get("grid_phase_offset_ms", 0.0))) / 20.0)

    comp = (
        0.25 * sr_score
        + 0.35 * float(np.mean(band_scores))
        + 0.15 * hand_score
        + 0.15 * snap
        + 0.10 * (1.0 - phase_pen)
    )
    if not passed:
        comp -= 1.0
    return passed, float(comp)


def run_best_of_n_decode(
    model: HybridLiquidManiaNet,
    audio_feat: torch.Tensor,
    cond_vec: torch.Tensor,
    timing_points: list[TimingPoint],
    *,
    keycount: int = 4,
    temperature: float = 0.9,
    time_temperature: float = 0.5,
    cfg_scale: float = 1.5,
    style_cfg_scale: float = 1.25,
    guidance_mode: str = "dual",
    min_same_lane_gap_ms: float = 90.0,
    anti_bullet_mode: str = "adaptive",
    rerank_n: int = 1,
    target_sunny_sr: float | None = None,
    target_ln_ratio: float | None = None,
    target_mode: str | None = None,
    dominant_bpm: float = 140.0,
    human_band: dict[str, dict[str, float]] | None = None,
) -> tuple[dict[str, Any], float]:
    """Decode `rerank_n` candidates and keep the best by first-principles Sunny + Playability."""
    best_out: dict[str, Any] | None = None
    best_r = -1e9
    flux_100 = (
        audio_feat[:, 104:128].mean(dim=-1).detach().cpu().numpy()
        if audio_feat.shape[-1] >= 128
        else None
    )
    eff_style = style_cfg_scale if str(guidance_mode).lower() == "dual" else 1.0
    n_tries = max(1, int(rerank_n))
    for _ in range(n_tries):
        out = model.generate_from_features(
            audio_feat=audio_feat,
            cond_vec=cond_vec,
            keycount=keycount,
            temperature=temperature,
            time_temperature=time_temperature,
            cfg_scale=cfg_scale,
            style_cfg_scale=eff_style,
            guidance_mode=guidance_mode,
            min_event_gap_ms=25.0,
            min_same_lane_gap_ms=min_same_lane_gap_ms,
            anti_bullet_mode=anti_bullet_mode,
            timing_points=timing_points,
            snap_divisor=48 if model.mcfg.timing_head_type == "metrical" else 12,
        )
        r, _ = compute_playability_reward(
            out["timestamps_ms"].numpy(),
            out["lane_states"].numpy(),
            target_sunny_sr=target_sunny_sr,
            target_ln_ratio=target_ln_ratio,
            target_mode=target_mode,
            onset_flux_100hz=flux_100,
            dominant_bpm=dominant_bpm,
            human_band=human_band,
            keycount=keycount,
        )
        if best_out is None or r > best_r:
            best_out = out
            best_r = r
    assert best_out is not None
    return best_out, float(best_r)


def tune_per_mode(
    checkpoint_path: Path,
    model_cfg_path: Path,
    shard_dir: Path,
    sidecar_path: Path | None,
    bands_path: Path,
    out_path: Path,
    samples_per_mode: int = 6,
    device_str: str = "cuda" if torch.cuda.is_available() else "cpu",
    quick: bool = False,
) -> dict[str, Any]:
    """Run Tuning Stage B across RC / HB / LN and write optimal per-mode presets."""
    proj_cfg = load_yaml_config(model_cfg_path)
    pcfg, mcfg = proj_cfg.protocol, proj_cfg.model
    device = torch.device(device_str)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and isinstance(ckpt.get("project_config"), dict):
        pc_d = ckpt["project_config"]
        for k, v in (pc_d.get("model") or {}).items():
            if hasattr(mcfg, k):
                setattr(mcfg, k, tuple(v) if isinstance(v, list) and isinstance(getattr(mcfg, k), tuple) else v)
        for k, v in (pc_d.get("protocol") or {}).items():
            if hasattr(pcfg, k):
                setattr(pcfg, k, v)
    model = HybridLiquidManiaNet(pcfg, mcfg).to(device)
    state = (
        ckpt.get("ema_state")
        or ckpt.get("model_state")
        or ckpt.get("ema_model")
        or ckpt.get("model")
        or ckpt
    )
    model.load_state_dict(state, strict=False)
    model.eval()

    bands_map: dict[str, Any] = {}
    if bands_path.exists():
        bands_map = json.loads(bands_path.read_text(encoding="utf-8")).get("bands", {})

    ds = LiquidManiaDataset(
        shard_dir=shard_dir,
        keycount_filter=4,
        sidecar_path=sidecar_path,
        sidecar_filter_only=(sidecar_path is not None),
        expected_split="val" if sidecar_path is not None else None,
        protocol_version=pcfg.protocol_version,
        timing_in_dim=mcfg.timing_in_dim,
        use_physiological_state=mcfg.use_physiological_state,
        dynamic_cond_train=False,
        compute_section_and_stem_targets=True,
        max_frames=36000,
        max_events=7500,
    )

    # Pick representative validation samples per mode
    by_mode: dict[str, list[int]] = {"RC": [], "HB": [], "LN": []}
    for idx in range(len(ds)):
        entry = ds.entries[idx]
        sc = ds._lookup_sidecar(entry)
        mode = str(sc.get("mode_tag", "RC")) if sc else "RC"
        if mode in by_mode and len(by_mode[mode]) < samples_per_mode:
            by_mode[mode].append(idx)
        if all(len(v) >= samples_per_mode for v in by_mode.values()):
            break

    grid = (
        {
            "temperature": [0.85, 0.95],
            "time_temperature": [0.45],
            "cfg_scale": [1.5],
            "guidance_mode": ["dual", "autoguidance"],
            "min_same_lane_gap_ms": [90.0],
            "rerank_n": [1, 2],
        }
        if quick
        else DEFAULT_GRID
    )
    combos = list(
        product(
            grid["temperature"],
            grid["time_temperature"],
            grid["cfg_scale"],
            grid["guidance_mode"],
            grid["min_same_lane_gap_ms"],
            grid["rerank_n"],
        )
    )

    best_presets: dict[str, Any] = {}
    mode_defaults = {
        "RC": {"mode_tag": "RC", "ln_ratio": 0.008, "rc_dan": 7.0, "ln_dan": None, "sunny_sr": 5.5},
        "HB": {"mode_tag": "HB", "ln_ratio": 0.391, "rc_dan": None, "ln_dan": 12.0, "sunny_sr": 6.0},
        "LN": {"mode_tag": "LN", "ln_ratio": 0.962, "rc_dan": None, "ln_dan": 12.0, "sunny_sr": 6.5},
    }

    for mode, idxs in by_mode.items():
        if not idxs:
            continue
        band = bands_map.get(mode)
        mdef = mode_defaults[mode]
        best_score = -1e9
        best_cfg: dict[str, Any] = {}
        best_metrics: dict[str, Any] = {}

        for temp, t_temp, cfg_s, g_mode, gap_ms, rn in combos:
            pass_cnt = 0
            scores: list[float] = []
            snaps: list[float] = []
            bullets: list[float] = []
            for idx in idxs:
                sample = ds[idx]
                sc = ds._lookup_sidecar(ds.entries[idx])
                audio = sample["audio_feat"].to(device)
                cond = sample["cond_vec"]
                if cond.shape[-1] != pcfg.cond_dim:
                    cond = build_condition_vector_v3(
                        mode_tag=mdef["mode_tag"],
                        sunny_sr=mdef["sunny_sr"],
                        rc_dan=mdef["rc_dan"],
                        ln_dan=mdef["ln_dan"],
                        ln_ratio=mdef["ln_ratio"],
                        is_core=True,
                    )
                cond = cond.to(device)
                dom_bpm = float(sc.get("dominant_bpm", 150.0)) if sc else 150.0
                if sc and sc.get("redlines"):
                    tps = [
                        TimingPoint(
                            time_ms=float(t_ms),
                            beat_length=max(10.0, float(bl)),
                            meter=int(m),
                            uninherited=True,
                        )
                        for (t_ms, bl, m) in sc["redlines"]
                    ]
                else:
                    tps = [TimingPoint(time_ms=0.0, beat_length=60000.0 / max(40.0, dom_bpm), meter=4, uninherited=True)]
                tgt_sr = float(sc["sunny_sr"]) if (sc and sc.get("sunny_sr") is not None) else float(mdef["sunny_sr"])
                tgt_lr = float(sc["ln_ratio"]) if (sc and sc.get("ln_ratio") is not None) else float(mdef["ln_ratio"])
                out, _ = run_best_of_n_decode(
                    model,
                    audio,
                    cond,
                    tps,
                    temperature=temp,
                    time_temperature=t_temp,
                    cfg_scale=cfg_s,
                    style_cfg_scale=1.25 if g_mode == "dual" else 1.0,
                    guidance_mode=g_mode,
                    min_same_lane_gap_ms=gap_ms,
                    anti_bullet_mode="adaptive",
                    rerank_n=rn,
                    target_sunny_sr=tgt_sr,
                    target_ln_ratio=tgt_lr,
                    target_mode=mode,
                    dominant_bpm=dom_bpm,
                    human_band=band,
                )
                bm = events_to_beatmap(
                    out["timestamps_ms"].numpy(),
                    out["lane_states"].numpy(),
                    keycount=4,
                    timing_points=out.get("timing_points", tps),
                )
                ev = evaluate_beatmap_playability(
                    bm,
                    target_sunny_sr=tgt_sr,
                    human_band=band,
                )
                ok, sc_val = _score_eval_dict(ev)
                pass_cnt += int(ok)
                scores.append(sc_val)
                snaps.append(float(ev["feasibility"].get("snap_rate_6ms", 0.0)))
                bullets.append(float(ev["feasibility"].get("bullet_85_rate", 1.0)))

            mean_sc = float(np.mean(scores))
            pass_rate = pass_cnt / float(len(idxs))
            rank_key = pass_rate * 2.0 + mean_sc
            if rank_key > best_score:
                best_score = rank_key
                best_cfg = {
                    "temperature": temp,
                    "time_temperature": t_temp,
                    "cfg_scale": cfg_s,
                    "style_cfg_scale": 1.25 if g_mode == "dual" else 1.0,
                    "guidance_mode": g_mode,
                    "min_same_lane_gap_ms": gap_ms,
                    "anti_bullet_mode": "adaptive",
                    "rerank_n": rn,
                }
                best_metrics = {
                    "feasibility_pass_rate": round(pass_rate, 4),
                    "mean_score": round(mean_sc, 4),
                    "mean_snap_6ms": round(float(np.mean(snaps)), 4),
                    "mean_bullet_85": round(float(np.mean(bullets)), 5),
                }

        best_presets[mode] = {"params": best_cfg, "metrics": best_metrics}
        print(f"[Tuning B | {mode}] best={best_cfg} -> {best_metrics}")

    payload = {"version": "v3.0", "presets": best_presets}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Tuning B] Saved per-mode presets -> {out_path}")
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Tuning Stage B: per-mode RC/HB/LN inference grid search.")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--model-config", type=Path, default=Path("configs/model_4k_stems_v3.yaml"))
    ap.add_argument("--shard-dir", type=Path, required=True)
    ap.add_argument("--sidecar", type=Path, default=None)
    ap.add_argument("--bands", type=Path, default=Path("configs/human_baseline_bands_v3.json"))
    ap.add_argument("--out", type=Path, default=Path("configs/inference_presets_v3.json"))
    ap.add_argument("--samples-per-mode", type=int, default=6)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    tune_per_mode(
        checkpoint_path=args.checkpoint,
        model_cfg_path=args.model_config,
        shard_dir=args.shard_dir,
        sidecar_path=args.sidecar,
        bands_path=args.bands,
        out_path=args.out,
        samples_per_mode=args.samples_per_mode,
        quick=args.quick,
    )


if __name__ == "__main__":
    main()
