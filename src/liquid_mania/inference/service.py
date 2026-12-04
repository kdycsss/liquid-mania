"""Inference service, checkpoint inspector, .osz packager, and MMA analyzer."""

from __future__ import annotations

from collections import Counter, OrderedDict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Any, Callable, Sequence
import uuid
import zipfile

import numpy as np
import torch

from ..config import ModelConfig, ProjectConfig, ProtocolConfig, TrainConfig, _merge_dataclass, load_yaml_config
from ..model.liquid_mania_net import HybridLiquidManiaNet
from ..protocol.audio_features import AudioFeatureExtractor, DemucsStemSeparator, decode_audio_ffmpeg
from ..protocol.events import build_condition_vector, build_condition_vector_v3, events_to_beatmap
from ..protocol.osu_parser import write_osu_file
from ..protocol.priors_v3 import (
    V3_DATASET_COVERAGE_SUMMARY,
    compile_section_cond_sequence,
    resolve_v3_condition,
    validate_v3_controls,
)
from ..protocol.schema import (
    COND_DIM_V3,
    CORE_PATTERN_NAMES,
    MODE_TAG_NAMES,
    MODE_TAG_V3_NAMES,
    SKILL_10D_NAMES,
    STEM_FOCUS_NAMES,
    SUBTYPE_20D_NAMES,
    SUBTYPE_PATTERN_NAMES,
    SV_MODE_NAMES,
    TRAIT_NAMES,
    ManiaBeatmap,
    ManiaNote,
    TimingPoint,
)
from ..protocol.sunny_rebirth import analyze_beatmap_sunny
from ..training.grpo_v3 import compute_playability_reward
from .generate import _parse_patterns
from .timing import (
    apply_constant_scroll_compensation,
    beats_to_smart_multi_timing_points,
    beats_to_timing_points,
    estimate_timing_beat_this,
    extract_raw_beats_beat_this,
    resolve_timing_points,
    strip_model_sv_points,
    verify_timing_with_acoustic_comb,
)

DEFAULT_MMA_DIR = Path(r"E:\liquid_mania_4k_shards\_deps\osumania_map_analyser")
DEFAULT_MMA_COLAB_DIR = Path("/content/osumania_map_analyser")
DEFAULT_MMA_BRIDGE = Path(__file__).resolve().parents[3] / "tools" / "mma_bridge" / "analyze_batch.mjs"


def _resolve_mma_dir(candidate: Path | None = None) -> Path:
    for p in (candidate, DEFAULT_MMA_DIR, DEFAULT_MMA_COLAB_DIR):
        if p is not None and Path(p).exists():
            return Path(p)
    return Path(candidate) if candidate is not None else DEFAULT_MMA_DIR

# Exact statistics computed across the final zero-leak, Vibro-free, rate-deduped v3 corpus (9,231 unique charts).
DATASET_COVERAGE_SUMMARY: dict[str, Any] = V3_DATASET_COVERAGE_SUMMARY


def detect_audio_extension(path: Path) -> str:
    """Infer an appropriate audio file extension when source filename lacks one (e.g. lazer blob)."""
    ext = path.suffix.lower()
    if ext in {".mp3", ".ogg", ".wav", ".flac", ".m4a", ".opus", ".aac"}:
        return ext
    try:
        head = path.read_bytes()[:16]
    except OSError:
        return ".mp3"
    if head.startswith(b"OggS"):
        return ".ogg"
    if head.startswith(b"fLaC"):
        return ".flac"
    if head.startswith(b"RIFF") and head[8:12] == b"WAVE":
        return ".wav"
    if len(head) >= 8 and head[4:8] == b"ftyp":
        return ".m4a"
    return ".mp3"


def sanitize_filename_stem(name: str, fallback: str = "liquid_mania") -> str:
    """Sanitize a string for cross-platform Windows/osu! filenames."""
    cleaned = "".join(c if c not in '<>:"/\\|?*\r\n\t' else "_" for c in name).strip(" .")
    return cleaned[:80] or fallback


# Dan (段位) scale shared by the training data and MMA's `rcDifficultyFormat.js`:
#   Intro = 0.0, Reform 1-10 = 1.0..10.0, Alpha = 11.0 ... Theta = 18.0 ... Kappa = 20.0.
#   Sub-tier suffixes match MMA's `RC_TIER_CANDIDATES`: low (-0.4), mid/low (-0.2), mid (0.0),
#   mid/high (+0.2), high (+0.4).
DAN_NAME_VALUES: dict[str, float] = {
    "intro": 0.0,
    "intro1": 0.0,
    "intro2": 0.0,
    "intro3": 0.0,
    **{f"reform{i}": float(i) for i in range(1, 11)},
    "alpha": 11.0,
    "beta": 12.0,
    "gamma": 13.0,
    "delta": 14.0,
    "epsilon": 15.0,
    "zeta": 16.0,
    "emikzeta": 16.0,
    "eta": 17.0,
    "thaumieleta": 17.0,
    "theta": 18.0,
    "cloverwisptheta": 18.0,
    "iota": 19.0,
    "kappa": 20.0,
}

_DAN_GREEK_ALIASES = {
    "α": "alpha",
    "β": "beta",
    "γ": "gamma",
    "δ": "delta",
    "ε": "epsilon",
    "ζ": "zeta",
    "η": "eta",
    "θ": "theta",
    "ι": "iota",
    "κ": "kappa",
}

_DAN_TIER_OFFSETS: dict[str, float] = {
    "low": -0.4,
    "midlow": -0.2,
    "mid": 0.0,
    "midhigh": 0.2,
    "high": 0.4,
}

_DAN_TIER_RE = re.compile(
    r"(?:^|[\s_-])(mid\s*[/-]\s*high|midhigh|mid\s*[/-]\s*low|midlow|high|low|mid)$",
    re.IGNORECASE,
)

DAN_CHOICES_HINT = "数字 0~20 / Reform 1~10 / Alpha~Kappa（可附加 low/mid/high，如 Delta high）"


def parse_dan_value(value: Any) -> float | None:
    """Parse a 段位 (Dan) value given numerically (0-20) or by MMA name ("Delta", "Delta high", "Reform 5", "δ")."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"无法识别的段位 {value!r}：{DAN_CHOICES_HINT}")
    if isinstance(value, (int, float)):
        num_val = float(value)
        if not math.isfinite(num_val):
            raise ValueError(f"段位数值必须为有限数字：{value!r}")
        return num_val

    text = str(value).strip()
    if not text:
        return None
    try:
        parsed_num = float(text)
    except ValueError:
        parsed_num = None
    if parsed_num is not None:
        if not math.isfinite(parsed_num):
            raise ValueError(f"段位数值必须为有限数字：{value!r}")
        return parsed_num

    work = text.lower()
    tier_offset = 0.0
    m_tier = _DAN_TIER_RE.search(work)
    if m_tier:
        tier_key = re.sub(r"[^a-z]+", "", m_tier.group(1).lower())
        tier_offset = _DAN_TIER_OFFSETS[tier_key]
        work = work[: m_tier.start()].strip()

    work = work.replace("段位", " ").replace("track", " ").replace("dan", " ").replace("段", " ").strip(" -_/\\")
    if work in _DAN_GREEK_ALIASES:
        work = _DAN_GREEK_ALIASES[work]

    try:
        stripped_num = float(work)
    except ValueError:
        stripped_num = None
    if stripped_num is not None:
        if not math.isfinite(stripped_num):
            raise ValueError(f"段位数值必须为有限数字：{value!r}")
        return round(stripped_num + tier_offset, 4)

    key = re.sub(r"[^a-z0-9]+", "", work)
    if key in DAN_NAME_VALUES:
        return round(DAN_NAME_VALUES[key] + tier_offset, 4)
    raise ValueError(f"无法识别的段位 {value!r}：{DAN_CHOICES_HINT}（也支持 δ 等希腊字母）")


def _is_v2_checkpoint(ckpt: Any) -> bool:
    """True when a checkpoint was trained with the V2/V3 continuous-time architecture."""
    if not isinstance(ckpt, dict):
        return False
    raw_pc = ckpt.get("project_config")
    if isinstance(raw_pc, dict):
        return bool((raw_pc.get("model") or {}).get("use_continuous_time", False))
    state = ckpt.get("model_state") or ckpt.get("ema_state")
    keys = state.keys() if isinstance(state, dict) else ckpt.keys()
    return any(
        str(k).startswith(("decoder.hawkes_head.", "decoder.metrical_head.", "encoder.macro_cfc_fwd.")) for k in keys
    )


def _is_v3_checkpoint(ckpt: Any) -> bool:
    """True when a checkpoint uses Liquid-Mania v3 (74-dim dual-Dan + 48-tick Metrical LNN)."""
    if not isinstance(ckpt, dict):
        return False
    raw_pc = ckpt.get("project_config")
    if isinstance(raw_pc, dict):
        proto = raw_pc.get("protocol") or {}
        mdl = raw_pc.get("model") or {}
        if str(proto.get("protocol_version", "")).lower().startswith("v3"):
            return True
        if int(proto.get("cond_dim", 0) or 0) >= COND_DIM_V3:
            return True
        if str(mdl.get("timing_head_type", "")).lower() == "metrical":
            return True
    state = ckpt.get("model_state") or ckpt.get("ema_state")
    keys = state.keys() if isinstance(state, dict) else ckpt.keys()
    return any(str(k).startswith(("decoder.metrical_head.", "onset_head.sunny_phys_proj.")) for k in keys)


_V3_SKILL_ALIASES: dict[str, dict[str, float]] = {
    "jack": {"rc_jack": 1.0},
    "jacks": {"rc_jack": 1.0},
    "chordjacks": {"rc_jack": 0.85, "rc_stamina": 0.15},
    "longjacks": {"rc_jack": 1.0},
    "minijacks": {"rc_jack": 0.65, "rc_tech": 0.35},
    "gluts": {"rc_jack": 0.8, "rc_stamina": 0.2},
    "tech": {"rc_tech": 1.0},
    "brackets": {"rc_tech": 0.8, "rc_speed": 0.2},
    "chord rolls": {"rc_tech": 0.8, "rc_speed": 0.2},
    "speed": {"rc_speed": 1.0},
    "trills": {"rc_speed": 0.8, "rc_tech": 0.2},
    "minitrills": {"rc_speed": 0.7, "rc_tech": 0.3},
    "rolls": {"rc_speed": 0.8, "rc_tech": 0.2},
    "split trill": {"rc_speed": 0.6, "rc_tech": 0.4},
    "jumptrill": {"rc_speed": 0.8, "rc_stamina": 0.2},
    "stamina": {"rc_stamina": 1.0},
    "stream": {"rc_stamina": 0.65, "rc_speed": 0.35},
    "jumpstream": {"rc_stamina": 0.75, "rc_speed": 0.25},
    "handstream": {"rc_stamina": 0.85, "rc_speed": 0.15},
    "chordstream": {"rc_stamina": 0.85, "rc_jack": 0.15},
    "quadstream": {"rc_stamina": 0.85, "rc_jack": 0.15},
    "hybrid": {"hb_coordination": 0.6, "hb_density": 0.4},
    "coordination": {"hb_coordination": 1.0},
    "wildcard": {"hb_wildcard": 1.0},
    "jacky wc": {"hb_wildcard": 0.7, "rc_jack": 0.3},
    "speedy wc": {"hb_wildcard": 0.7, "rc_speed": 0.3},
    "density": {"hb_density": 1.0},
    "js density": {"hb_density": 0.8, "ln_wall": 0.2},
    "hs density": {"hb_density": 0.8, "ln_wall": 0.2},
    "release": {"ln_release": 1.0},
    "shield": {"ln_release": 0.5, "hb_coordination": 0.5},
    "column lock": {"hb_coordination": 0.7, "ln_wall": 0.3},
    "wall": {"ln_wall": 1.0},
    "inverse": {"ln_inverse": 1.0},
}


def _parse_v3_skills_and_subtypes(
    items: Sequence[str] | None,
) -> tuple[dict[str, float] | None, dict[str, float] | None]:
    """Parse 4K community skill/subtype names into v3 10D skill + 20D valid subtype dicts."""
    if not items:
        return None, None
    skills: dict[str, float] = {}
    subs: dict[str, float] = {}
    sk_map = {n.lower(): n for n in SKILL_10D_NAMES}
    sub_map = {n.lower(): n for n in SUBTYPE_20D_NAMES}
    for raw in items:
        if "=" in raw:
            name, w_str = raw.split("=", 1)
            w = float(w_str)
        else:
            name, w = raw, 1.0
        k = name.strip().lower()
        if k in sk_map:
            sk_name = sk_map[k]
            skills[sk_name] = skills.get(sk_name, 0.0) + w
        if k in sub_map:
            sb_name = sub_map[k]
            subs[sb_name] = subs.get(sb_name, 0.0) + w
        if k in _V3_SKILL_ALIASES:
            for ak, aw in _V3_SKILL_ALIASES[k].items():
                skills[ak] = skills.get(ak, 0.0) + w * aw
    if skills:
        s = sum(skills.values())
        if s > 0:
            skills = {k: v / s for k, v in skills.items()}
    if subs:
        s = sum(subs.values())
        if s > 0:
            subs = {k: v / s for k, v in subs.items()}
    return (skills or None), (subs or None)


def _clean_micro_lns(beatmap: ManiaBeatmap, min_ln_ms: int = 40) -> int:
    """Convert accidental ultra-short micro-LNs (<40ms) into clean Tap notes."""
    converted = 0
    for n in beatmap.notes:
        if n.is_ln and n.duration_ms < min_ln_ms:
            n.is_ln = False
            n.end_time_ms = n.start_time_ms
            converted += 1
    return converted


def _load_human_baseline_bands() -> dict[str, Any]:
    p = Path(__file__).resolve().parents[3] / "configs" / "human_baseline_bands_v3.json"
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8")).get("bands", {})
    except Exception:
        return {}


def inspect_checkpoint(path: str | Path) -> dict[str, Any]:
    """Read metadata from a saved trainer checkpoint without loading tensors to GPU."""
    p = Path(path)
    stat = p.stat()
    ckpt = torch.load(p, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        return {
            "name": p.name,
            "path": str(p),
            "size_mb": round(stat.st_size / (1024.0 * 1024.0), 2),
            "modified_time": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
            "epoch": None,
            "global_step": None,
            "best_val_loss": None,
            "has_ema": False,
            "is_v2": False,
            "is_v3": False,
            "extra": {},
        }
    extra_raw = ckpt.get("extra") or {}
    extra: dict[str, Any] = {}
    for k, v in extra_raw.items():
        if isinstance(v, (int, float)) and math.isfinite(float(v)):
            extra[k] = round(float(v), 5)
        elif isinstance(v, (str, bool)):
            extra[k] = v
    best_vl = ckpt.get("best_val_loss")
    return {
        "name": p.name,
        "path": str(p),
        "size_mb": round(stat.st_size / (1024.0 * 1024.0), 2),
        "modified_time": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
        "epoch": int(ckpt["epoch"]) if ckpt.get("epoch") is not None else None,
        "global_step": int(ckpt["global_step"]) if ckpt.get("global_step") is not None else None,
        "best_val_loss": round(float(best_vl), 5) if isinstance(best_vl, (int, float)) and math.isfinite(float(best_vl)) else None,
        "has_ema": "ema_state" in ckpt,
        "is_v2": _is_v2_checkpoint(ckpt),
        "is_v3": _is_v3_checkpoint(ckpt),
        "extra": extra,
    }


def list_checkpoints(checkpoint_dir: str | Path) -> list[dict[str, Any]]:
    """List and inspect all .pt checkpoints in a directory, sorted newest first."""
    d = Path(checkpoint_dir)
    if not d.exists():
        return []
    files = sorted(d.glob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    out: list[dict[str, Any]] = []
    for f in files:
        try:
            out.append(inspect_checkpoint(f))
        except Exception as exc:
            out.append({"name": f.name, "path": str(f), "error": str(exc)})
    return out


def list_checkpoints_multi(checkpoint_dirs: Sequence[str | Path]) -> list[dict[str, Any]]:
    """List checkpoints across several directories, labelling only the `name` collisions as `dir/name`."""
    dirs = [Path(d) for d in checkpoint_dirs]
    entries: list[tuple[Path, dict[str, Any]]] = []
    for d in dirs:
        for entry in list_checkpoints(d):
            entries.append((d, entry))
    counts = Counter(entry["name"] for _, entry in entries)
    out: list[dict[str, Any]] = []
    for d, entry in entries:
        label = f"{d.name}/{entry['name']}" if counts[entry["name"]] > 1 else entry["name"]
        out.append({**entry, "label": label})
    out.sort(key=lambda e: str(e.get("modified_time") or ""), reverse=True)
    return out


def package_osz(
    osu_path: str | Path,
    audio_path: str | Path,
    out_osz_path: str | Path,
    audio_arcname: str | None = None,
) -> Path:
    """Create a standard .osz archive containing the .osu chart and its audio file."""
    osu_p = Path(osu_path)
    audio_p = Path(audio_path)
    out_p = Path(out_osz_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_name(f"{out_p.name}.tmp")
    arc_audio = audio_arcname or audio_p.name

    with zipfile.ZipFile(tmp_p, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(osu_p, arcname=osu_p.name)
        zf.write(audio_p, arcname=arc_audio, compress_type=zipfile.ZIP_STORED)
    os.replace(tmp_p, out_p)
    return out_p


def compute_chart_stats(
    beatmap: ManiaBeatmap,
    gen: dict[str, Any] | None = None,
    fps: float = 100.0,
    target_is_jack: bool = False,
) -> dict[str, Any]:
    """Compute note counts, chord breakdown, peak NPS, and lightweight preview data for the Web UI."""
    notes = beatmap.notes
    total_notes = len(notes)
    ln_notes = sum(1 for n in notes if n.is_ln)
    tap_notes = total_notes - ln_notes
    ln_ratio = float(ln_notes) / float(max(1, total_notes))

    chord_hist: dict[str, int] = {str(i): 0 for i in range(1, beatmap.keycount + 1)}
    by_time: dict[int, int] = {}
    for n in notes:
        by_time[n.start_time_ms] = by_time.get(n.start_time_ms, 0) + 1
    for cnt in by_time.values():
        key = str(min(beatmap.keycount, max(1, cnt)))
        chord_hist[key] = chord_hist.get(key, 0) + 1

    if notes:
        first_ms = min(n.start_time_ms for n in notes)
        last_ms = max(max(n.start_time_ms, n.end_time_ms) for n in notes)
        span_sec = max(1.0, (last_ms - first_ms) / 1000.0)
        avg_nps = float(total_notes) / span_sec
        starts_arr = np.array(sorted(n.start_time_ms for n in notes), dtype=np.float64)
        right_idx = np.searchsorted(starts_arr, starts_arr + 2000.0, side="right")
        peak_nps_2s = float((right_idx - np.arange(len(starts_arr))).max() / 2.0)
    else:
        last_ms = 0
        span_sec = 0.0
        avg_nps = 0.0
        peak_nps_2s = 0.0

    # Fast jack rate (consecutive hits on same lane with dt < 75ms)
    last_lane_t = [-10**9] * beatmap.keycount
    jack_hits = 0
    for n in sorted(notes, key=lambda x: (x.start_time_ms, x.lane)):
        if 0 < (n.start_time_ms - last_lane_t[n.lane]) < 75:
            jack_hits += 1
        last_lane_t[n.lane] = n.start_time_ms
    fast_jack_rate = float(jack_hits) / float(max(1, total_notes))

    redlines = [
        {"t": round(float(tp.time_ms), 2), "bpm": round(float(60000.0 / tp.beat_length), 2), "meter": int(tp.meter)}
        for tp in beatmap.timing_points
        if tp.uninherited and tp.beat_length > 0
    ]
    num_greenlines = sum(1 for tp in beatmap.timing_points if not tp.uninherited)
    bpm_primary = redlines[0]["bpm"] if redlines else None

    preview_notes = [
        {"l": int(n.lane), "t": int(n.start_time_ms), "e": int(n.end_time_ms), "ln": bool(n.is_ln)}
        for n in notes
    ]

    onset_curve_1hz: list[float] = []
    local_diff_1hz: list[float] = []
    if gen is not None:
        step = max(1, int(round(fps)))
        if "onset_probs" in gen and isinstance(gen["onset_probs"], torch.Tensor) and gen["onset_probs"].numel() > 0:
            arr = gen["onset_probs"].detach().float().cpu().numpy()
            n_sec = max(1, int(math.ceil(len(arr) / step)))
            for s in range(n_sec):
                seg = arr[s * step : (s + 1) * step]
                onset_curve_1hz.append(round(float(seg.max()), 3))
        if "local_diff_pred" in gen and isinstance(gen["local_diff_pred"], torch.Tensor) and gen["local_diff_pred"].numel() > 0:
            arr = gen["local_diff_pred"].detach().float().cpu().numpy() * 20.0
            n_sec = max(1, int(math.ceil(len(arr) / step)))
            for s in range(n_sec):
                seg = arr[s * step : (s + 1) * step]
                local_diff_1hz.append(round(float(seg.mean()), 3))

    # First-principles Sunny Rebirth physics + ChartGenEval non-collapsed diagnostics
    sunny_info: dict[str, Any] | None = None
    playability_diag: dict[str, Any] | None = None
    if total_notes >= 8:
        try:
            sunny = analyze_beatmap_sunny(beatmap, with_interlude=True)
            s_curve = sunny.to_2s_curve(window_sec=2.0, normalized=False)
            d_2s = [round(float(x), 3) for x in s_curve[:, 6].tolist()] if s_curve.size > 0 else []
            sunny_info = {
                "star_rating": round(float(sunny.star_rating), 3),
                "axes": {
                    "J": round(float(sunny.p90_j), 2),
                    "X": round(float(sunny.p90_x), 2),
                    "P": round(float(sunny.p90_p), 2),
                    "A": round(float(sunny.mean_a), 3),
                    "R": round(float(sunny.p90_r), 2),
                    "T": round(float(sunny.p90_t), 3),
                    "D": round(float(sunny.p90_d), 3),
                },
                "interlude_variety": round(float(sunny.interlude.mean_variety), 3) if sunny.interlude is not None else None,
                "d_curve_2s": d_2s,
            }
        except Exception:
            sunny_info = None

        try:
            import sys as _sys

            _scripts_dir = str(Path(__file__).resolve().parents[3] / "scripts")
            if _scripts_dir not in _sys.path:
                _sys.path.insert(0, _scripts_dir)
            from eval_playability import evaluate_beatmap_playability  # type: ignore[import-not-found]

            bands = _load_human_baseline_bands()
            m_key = "RC" if ln_ratio <= 0.15 else ("LN" if ln_ratio >= 0.90 else "HB")
            playability_diag = evaluate_beatmap_playability(
                beatmap,
                target_is_jack=target_is_jack,
                human_band=bands.get(m_key),
            )
        except Exception:
            playability_diag = None

    return {
        "total_notes": total_notes,
        "tap_notes": tap_notes,
        "ln_notes": ln_notes,
        "ln_ratio": round(ln_ratio, 4),
        "duration_sec": round(last_ms / 1000.0, 2),
        "active_span_sec": round(span_sec, 2),
        "avg_nps": round(avg_nps, 2),
        "peak_nps_2s": round(peak_nps_2s, 2),
        "fast_jack_rate": round(fast_jack_rate, 4),
        "chord_counts": chord_hist,
        "bpm_primary": bpm_primary,
        "num_redlines": len(redlines),
        "num_greenlines": num_greenlines,
        "redlines": redlines,
        "preview_notes": preview_notes,
        "onset_curve_1hz": onset_curve_1hz,
        "local_diff_1hz": local_diff_1hz,
        "sunny": sunny_info,
        "playability": playability_diag,
    }


def run_mma_analysis(
    osu_path: str | Path,
    mma_dir: Path | None = None,
    bridge_script: Path | None = None,
) -> dict[str, Any]:
    """Run osumania_map_analyser via Node.js bridge on one generated .osu file."""
    mma_root = _resolve_mma_dir(Path(mma_dir) if mma_dir is not None else None)
    bridge = Path(bridge_script) if bridge_script is not None else DEFAULT_MMA_BRIDGE
    node_exe = shutil.which("node")

    if node_exe is None:
        return {"ok": False, "error": "node executable not found on PATH"}
    if not bridge.exists():
        return {"ok": False, "error": f"MMA bridge not found: {bridge}"}
    if not mma_root.exists():
        return {"ok": False, "error": f"MMA directory not found: {mma_root}"}

    osu_p = Path(osu_path)
    try:
        with tempfile.TemporaryDirectory(prefix="lm_mma_") as tmp:
            tmp_dir = Path(tmp)
            in_jsonl = tmp_dir / "in.jsonl"
            out_jsonl = tmp_dir / "out.jsonl"
            in_jsonl.write_text(
                json.dumps(
                    {
                        "beatmap_id": "generated",
                        "osu_hash": "generated",
                        "osu_path": str(osu_p.resolve()),
                    },
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
            subprocess.run(
                [
                    node_exe,
                    str(bridge),
                    "--mma-dir",
                    str(mma_root),
                    "--input-jsonl",
                    str(in_jsonl),
                    "--output-jsonl",
                    str(out_jsonl),
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=60,
            )
            if not out_jsonl.exists():
                return {"ok": False, "error": "MMA produced no output"}
            lines = [ln.strip() for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not lines:
                return {"ok": False, "error": "MMA returned empty output"}
            rec = json.loads(lines[0])
            if not rec.get("ok"):
                return {"ok": False, "error": rec.get("error", "MMA analysis failed")}
            sub_raw = rec.get("subtype_28d") or {}
            top_subtypes = sorted(
                [(k, round(float(v), 4)) for k, v in sub_raw.items() if float(v) > 0.005],
                key=lambda kv: kv[1],
                reverse=True,
            )[:10]
            return {
                "ok": True,
                "dan_label": rec.get("dan_label"),
                "dan_numeric": round(float(rec["dan_numeric"]), 2) if rec.get("dan_numeric") is not None else None,
                "dan_is_ln": bool(rec.get("dan_is_ln", False)),
                "mode_tag": rec.get("mode_tag"),
                "category": rec.get("category"),
                "ln_ratio": round(float(rec["ln_ratio"]), 4) if rec.get("ln_ratio") is not None else None,
                "sv_amount": round(float(rec["sv_amount"]), 1) if rec.get("sv_amount") is not None else None,
                "is_vibro": bool(rec.get("is_vibro", False)),
                "core_6d": {k: round(float(v), 4) for k, v in (rec.get("core_6d") or {}).items()},
                "top_subtypes": [{"name": k, "weight": v} for k, v in top_subtypes],
            }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def _opt_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    return float(val)


def _opt_int(val: Any) -> int | None:
    if val is None or val == "":
        return None
    return int(val)


def _opt_str(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    return s if s else None


class InferenceEngine:
    """Thread-safe GPU inference engine with model, Demucs, and feature caching."""

    def __init__(
        self,
        config_path: str | Path,
        checkpoint_dir: str | Path | Sequence[str | Path],
        output_dir: str | Path,
        device: str = "auto",
        mma_dir: Path | None = None,
        max_feature_cache: int = 8,
    ) -> None:
        self.config_path = Path(config_path)
        self.cfg: ProjectConfig = load_yaml_config(self.config_path)
        raw_dirs = [checkpoint_dir] if isinstance(checkpoint_dir, (str, Path)) else list(checkpoint_dir)
        self.checkpoint_dirs = [Path(d) for d in raw_dirs] or [Path("checkpoints")]
        self.checkpoint_dir = self.checkpoint_dirs[0]
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.device_str = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        self.device = torch.device(self.device_str)
        self.mma_dir = _resolve_mma_dir(mma_dir)
        self.max_feature_cache = max(1, int(max_feature_cache))

        self._lock = threading.Lock()
        self._extractors: dict[tuple[Any, ...], AudioFeatureExtractor] = {}
        self._stem_sep: DemucsStemSeparator | None = None
        self._model_cache: dict[tuple[str, bool, int, int], tuple[HybridLiquidManiaNet, dict[str, Any], ProjectConfig]] = {}
        self._feat_cache: OrderedDict[tuple[str, bool, int, int, int], torch.Tensor] = OrderedDict()
        self._beat_this_cache: OrderedDict[str, tuple[Any, Any]] = OrderedDict()

    def _get_extractor(self, protocol_cfg: ProtocolConfig | None = None) -> AudioFeatureExtractor:
        pcfg = protocol_cfg or self.cfg.protocol
        key = (
            int(pcfg.sample_rate),
            int(pcfg.hop_length),
            int(pcfg.n_fft),
            int(pcfg.n_mels),
            int(pcfg.n_chroma_bands),
            int(pcfg.n_flux_bands),
            bool(pcfg.use_stems),
            int(pcfg.audio_dim),
        )
        ext = self._extractors.get(key)
        if ext is None:
            ext = AudioFeatureExtractor(pcfg).to(self.device).eval()
            self._extractors[key] = ext
        return ext

    def _get_stem_separator(self, use_stems: bool | None = None) -> DemucsStemSeparator | None:
        want_stems = bool(self.cfg.protocol.use_stems if use_stems is None else use_stems)
        if not want_stems:
            return None
        if self._stem_sep is None:
            self._stem_sep = DemucsStemSeparator(device=self.device_str)
        return self._stem_sep

    def _resolve_ckpt_config(self, ckpt: Any, state: dict[str, Any]) -> ProjectConfig:
        if isinstance(ckpt, dict) and isinstance(ckpt.get("project_config"), dict):
            raw_pc = ckpt["project_config"]
            return ProjectConfig(
                protocol=_merge_dataclass(ProtocolConfig, raw_pc.get("protocol")),
                model=_merge_dataclass(ModelConfig, raw_pc.get("model")),
                train=_merge_dataclass(TrainConfig, raw_pc.get("train")),
            )
        if any(k.startswith(("decoder.metrical_head.", "onset_head.sunny_phys_proj.")) for k in state):
            v3_m = Path(__file__).resolve().parents[3] / "configs" / "model_4k_stems_v3.yaml"
            v3_t = Path(__file__).resolve().parents[3] / "configs" / "train_colab_ultra_v3.yaml"
            if v3_m.exists():
                return load_yaml_config(*([v3_m, v3_t] if v3_t.exists() else [v3_m]))
        if any(k.startswith("decoder.hawkes_head.") or k.startswith("encoder.macro_cfc_fwd.") for k in state):
            v2_m = Path(__file__).resolve().parents[3] / "configs" / "model_4k_stems_v2.yaml"
            v2_t = Path(__file__).resolve().parents[3] / "configs" / "train_colab_l4_v2.yaml"
            if v2_m.exists():
                return load_yaml_config(*([v2_m, v2_t] if v2_t.exists() else [v2_m]))
        return self.cfg

    def _load_model(self, checkpoint_path: Path, use_ema: bool) -> tuple[HybridLiquidManiaNet, dict[str, Any], ProjectConfig]:
        resolved = str(checkpoint_path.resolve())
        # Include mtime+size so that an in-place re-trained checkpoint (same path, new weights) is reloaded
        stat = checkpoint_path.stat()
        key = (resolved, bool(use_ema), stat.st_mtime_ns, stat.st_size)
        if key in self._model_cache:
            return self._model_cache[key]

        meta = inspect_checkpoint(checkpoint_path)
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        if isinstance(ckpt, dict) and ("ema_state" in ckpt or "model_state" in ckpt):
            state = ckpt["ema_state"] if (use_ema and "ema_state" in ckpt) else ckpt["model_state"]
        else:
            state = ckpt
        ckpt_cfg = self._resolve_ckpt_config(ckpt, state)
        meta["is_v2"] = bool(ckpt_cfg.model.use_continuous_time)
        meta["is_v3"] = bool(
            str(ckpt_cfg.protocol.protocol_version).lower().startswith("v3")
            or int(ckpt_cfg.protocol.cond_dim) >= COND_DIM_V3
            or str(ckpt_cfg.model.timing_head_type).lower() == "metrical"
        )
        model = HybridLiquidManiaNet(ckpt_cfg.protocol, ckpt_cfg.model).to(self.device)
        model.load_state_dict(state)
        model.eval()
        # Keep up to 2 loaded checkpoints in VRAM/RAM to stay light
        if len(self._model_cache) >= 2:
            self._model_cache.clear()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        self._model_cache[key] = (model, meta, ckpt_cfg)
        return model, meta, ckpt_cfg

    @staticmethod
    def _file_sha256(path: Path) -> str:
        h = hashlib.sha256()
        with path.open("rb") as f:
            while True:
                chunk = f.read(1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
        return h.hexdigest()

    def _extract_features_cached(
        self,
        audio_path: Path,
        audio_hash: str,
        protocol_cfg: ProtocolConfig | None = None,
    ) -> tuple[torch.Tensor, bool]:
        pcfg = protocol_cfg or self.cfg.protocol
        want_stems = bool(pcfg.use_stems)
        cache_key = (
            audio_hash,
            want_stems,
            int(pcfg.sample_rate),
            int(pcfg.hop_length),
            int(pcfg.audio_dim),
        )
        if cache_key in self._feat_cache:
            feat_cpu = self._feat_cache[cache_key]
            self._feat_cache.move_to_end(cache_key)
            return feat_cpu.to(self.device, dtype=torch.float32), True

        # Slice an already-cached stem extraction when a non-stem checkpoint uses the same audio/sr/hop
        if not want_stems:
            for existing_key, existing_feat in reversed(list(self._feat_cache.items())):
                if (
                    existing_key[0] == audio_hash
                    and existing_key[1] is True
                    and existing_key[2] == int(pcfg.sample_rate)
                    and existing_key[3] == int(pcfg.hop_length)
                    and existing_feat.shape[-1] >= int(pcfg.audio_dim)
                ):
                    self._feat_cache.move_to_end(existing_key)
                    return existing_feat[:, : int(pcfg.audio_dim)].to(self.device, dtype=torch.float32), True

        extractor = self._get_extractor(pcfg)
        stem_sep = self._get_stem_separator(use_stems=want_stems)
        feat = extractor.extract_from_file(audio_path, as_fp16=True, stem_separator=stem_sep)
        feat_cpu = feat.detach().cpu()
        self._feat_cache[cache_key] = feat_cpu
        while len(self._feat_cache) > self.max_feature_cache:
            self._feat_cache.popitem(last=False)
        return feat_cpu.to(self.device, dtype=torch.float32), False

    def _call_extract_features(
        self,
        audio_path: Path,
        audio_hash: str,
        protocol_cfg: ProtocolConfig,
    ) -> tuple[torch.Tensor, bool]:
        fn = self._extract_features_cached
        # Preserve backward compatibility with 2-arg test monkeypatches (`lambda p, h: ...`)
        if getattr(fn, "__func__", None) is InferenceEngine._extract_features_cached:
            return fn(audio_path, audio_hash, protocol_cfg=protocol_cfg)
        try:
            return fn(audio_path, audio_hash, protocol_cfg=protocol_cfg)
        except TypeError:
            return fn(audio_path, audio_hash)

    def _dirs_with_same_name(self, label: str) -> list[Path]:
        """Directories whose basename matches `label` (used for the `dir/name` labels)."""
        return [d for d in self.checkpoint_dirs if d.name == label]

    def resolve_checkpoint_path(self, checkpoint_name: str | None) -> Path:
        if checkpoint_name:
            cand = Path(checkpoint_name)
            if cand.exists() and cand.is_file():
                return cand
            for d in self.checkpoint_dirs:
                in_dir = d / checkpoint_name
                if in_dir.exists():
                    return in_dir
            # `dir/name` labels produced by list_checkpoints_multi for colliding filenames
            if "/" in checkpoint_name or "\\" in checkpoint_name:
                label, _, fname = checkpoint_name.replace("\\", "/").rpartition("/")
                for d in self._dirs_with_same_name(label) or [Path(label)]:
                    labelled = d / fname
                    if labelled.exists():
                        return labelled
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_name}")
        for d in self.checkpoint_dirs:
            best = d / "best.pt"
            if best.exists():
                return best
        for d in self.checkpoint_dirs:
            pts = sorted(d.glob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
            if pts:
                return pts[0]
        raise FileNotFoundError(f"No .pt checkpoints found in {[str(d) for d in self.checkpoint_dirs]}")

    def get_system_info(self) -> dict[str, Any]:
        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        return {
            "device": self.device_str,
            "gpu_name": gpu_name,
            "cuda_available": torch.cuda.is_available(),
            "use_stems": self.cfg.protocol.use_stems,
            "audio_dim": self.cfg.protocol.audio_dim,
            "config_path": str(self.config_path),
            "checkpoint_dir": str(self.checkpoint_dir),
            "checkpoint_dirs": [str(d) for d in self.checkpoint_dirs],
            "output_dir": str(self.output_dir),
            "checkpoints": list_checkpoints_multi(self.checkpoint_dirs),
            "mma_available": bool(shutil.which("node") and DEFAULT_MMA_BRIDGE.exists() and self.mma_dir.exists()),
            "schema": {
                "modes": list(MODE_TAG_NAMES),
                "v3_modes": list(MODE_TAG_V3_NAMES),
                "core_patterns": list(CORE_PATTERN_NAMES),
                "subtype_patterns": list(SUBTYPE_PATTERN_NAMES),
                "v3_skills_10d": list(SKILL_10D_NAMES),
                "v3_subtypes_20d": list(SUBTYPE_20D_NAMES),
                "stem_focus": list(STEM_FOCUS_NAMES),
                "sv_modes": list(SV_MODE_NAMES),
                "traits": list(TRAIT_NAMES),
            },
            "dataset_coverage": DATASET_COVERAGE_SUMMARY,
        }

    @staticmethod
    def _parse_stem_focus(raw: Any) -> dict[str, float] | None:
        if raw is None or raw == "" or raw == "auto":
            return None
        if isinstance(raw, str):
            key = raw.strip().lower()
            presets: dict[str, dict[str, float]] = {
                "drums": {"drums": 0.65, "bass": 0.15, "vocals": 0.05, "other": 0.15},
                "bass": {"drums": 0.25, "bass": 0.55, "vocals": 0.05, "other": 0.15},
                "vocals": {"drums": 0.15, "bass": 0.05, "vocals": 0.65, "other": 0.15},
                "melody": {"drums": 0.15, "bass": 0.05, "vocals": 0.20, "other": 0.60},
                "other": {"drums": 0.15, "bass": 0.05, "vocals": 0.15, "other": 0.65},
                "rhythm": {"drums": 0.55, "bass": 0.30, "vocals": 0.05, "other": 0.10},
                "balanced": {"drums": 0.25, "bass": 0.25, "vocals": 0.25, "other": 0.25},
            }
            return presets.get(key)
        if isinstance(raw, dict):
            vals = {k: max(0.0, float(raw.get(k, 0.0) or 0.0)) for k in STEM_FOCUS_NAMES}
            s = sum(vals.values())
            if s <= 1e-6:
                return None
            return {k: round(v / s, 4) for k, v in vals.items()}
        if isinstance(raw, (list, tuple)) and len(raw) >= 4:
            vals = {STEM_FOCUS_NAMES[i]: max(0.0, float(raw[i] or 0.0)) for i in range(4)}
            s = sum(vals.values())
            if s <= 1e-6:
                return None
            return {k: round(v / s, 4) for k, v in vals.items()}
        return None

    @staticmethod
    def _load_mono_waveform(audio_path: Path, target_sr: int = 24000) -> tuple[np.ndarray, int]:
        """Load mono float32 waveform quickly (torchaudio -> ffmpeg fallback -> stdlib wave)."""
        try:
            import torchaudio

            wav, sr = torchaudio.load(str(audio_path))
            if wav.ndim == 2 and wav.shape[0] > 1:
                wav = wav.mean(dim=0, keepdim=True)
            if sr != target_sr:
                wav = torchaudio.functional.resample(wav, sr, target_sr)
            return wav.squeeze(0).float().cpu().numpy(), target_sr
        except Exception:
            pass
        try:
            wav = decode_audio_ffmpeg(audio_path, target_sr=target_sr)
            return wav.squeeze(0).float().cpu().numpy(), target_sr
        except Exception:
            import wave

            with wave.open(str(audio_path), "rb") as wf:
                sr = wf.getframerate()
                n_ch = wf.getnchannels()
                sw = wf.getsampwidth()
                raw = wf.readframes(wf.getnframes())
            dtype = np.int16 if sw == 2 else np.int32
            arr = np.frombuffer(raw, dtype=dtype).astype(np.float32) / float(2 ** (8 * sw - 1))
            if n_ch > 1:
                arr = arr.reshape(-1, n_ch).mean(axis=1)
            return arr, sr

    @staticmethod
    def _estimate_fast_bpm_and_sections(
        wav: np.ndarray,
        sr: int,
        redlines: list[dict[str, Any]] | None = None,
    ) -> tuple[float, float, list[float], list[dict[str, Any]]]:
        """Compute 1Hz RMS energy curve, fallback BPM/offset, and musical auto-sections."""
        dur_sec = max(1.0, float(wav.size) / float(max(1, sr)))
        hop = max(1, int(round(sr / 100.0)))  # 100Hz envelope
        n_frames = max(1, wav.size // hop)
        trimmed = wav[: n_frames * hop].reshape(n_frames, hop)
        rms_100 = np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-10).astype(np.float32)

        # Normalize 1Hz energy curve to [0, 1]
        n_sec = max(1, int(math.ceil(n_frames / 100.0)))
        energy_1hz = np.zeros(n_sec, dtype=np.float32)
        for s in range(n_sec):
            seg = rms_100[s * 100 : min(n_frames, (s + 1) * 100)]
            energy_1hz[s] = float(np.mean(seg)) if seg.size > 0 else 0.0
        p95 = float(np.percentile(energy_1hz, 95)) if energy_1hz.size >= 4 else float(np.max(energy_1hz))
        energy_norm = np.clip(energy_1hz / max(1e-5, p95), 0.0, 1.0)

        # Fallback autocorrelation BPM on onset flux (used only when Beat This! is unavailable)
        flux = np.maximum(0.0, np.diff(rms_100, prepend=rms_100[0]))
        est_bpm = 140.0
        est_offset_ms = 0.0
        if flux.size >= 300:
            f_z = flux - float(np.mean(flux))
            ac = np.correlate(f_z[: min(6000, f_z.size)], f_z[: min(6000, f_z.size)], mode="full")
            ac = ac[ac.size // 2 :]
            # Search BPM in [80, 220] -> lag in [27, 75] frames @ 100Hz
            lo_lag, hi_lag = 27, min(75, ac.size - 1)
            if hi_lag > lo_lag:
                best_lag = int(lo_lag + np.argmax(ac[lo_lag : hi_lag + 1]))
                est_bpm = round(6000.0 / float(best_lag), 1)
                first_hi = np.where(flux > float(np.percentile(flux, 85)))[0]
                if first_hi.size > 0:
                    est_offset_ms = round(float(first_hi[0]) * 10.0, 1)

        # Automatic musical section segmentation via smoothed energy novelty snapped to 4-bar downbeats
        bpm_ref = float(redlines[0]["bpm"]) if (redlines and redlines[0].get("bpm")) else est_bpm
        off_ref_s = float(redlines[0]["t"]) / 1000.0 if (redlines and redlines[0].get("t") is not None) else (est_offset_ms / 1000.0)
        bar4_sec = max(4.0, 16.0 * (60.0 / max(60.0, min(320.0, bpm_ref))))

        def _snap_bar(t_s: float) -> float:
            if t_s <= 1.0:
                return 0.0
            if t_s >= dur_sec - 2.0:
                return round(dur_sec, 1)
            # Snap to nearest 2-bar or 4-bar boundary
            step = bar4_sec / 2.0 if dur_sec < 90.0 else bar4_sec
            n = round((t_s - off_ref_s) / step)
            cand = max(0.0, min(dur_sec, off_ref_s + n * step))
            return round(cand, 1)

        boundaries: list[float] = [0.0]
        if n_sec >= 24:
            win = min(8, max(4, n_sec // 18))
            nov = np.zeros(n_sec, dtype=np.float32)
            for i in range(win, n_sec - win):
                past = float(np.mean(energy_norm[i - win : i]))
                fut = float(np.mean(energy_norm[i : i + win]))
                nov[i] = abs(fut - past)
            min_gap_s = max(12.0, min(22.0, dur_sec / 7.0))
            max_cuts = max(2, min(6, int(round(dur_sec / 28.0))))
            peaks = [
                (float(nov[i]), float(i))
                for i in range(win, n_sec - win)
                if nov[i] >= 0.14 and nov[i] >= nov[i - 1] and nov[i] >= nov[i + 1]
            ]
            peaks.sort(reverse=True)
            chosen: list[float] = []
            for _, t_pk in peaks:
                if len(chosen) >= max_cuts:
                    break
                snapped = _snap_bar(t_pk)
                if snapped < 8.0 or snapped > dur_sec - 8.0:
                    continue
                if all(abs(snapped - c) >= min_gap_s for c in chosen):
                    chosen.append(snapped)
            boundaries.extend(sorted(chosen))
        elif n_sec >= 12:
            boundaries.append(_snap_bar(dur_sec * 0.5))
        boundaries.append(round(dur_sec, 1))
        # Deduplicate & enforce monotonic spacing
        clean_b: list[float] = [0.0]
        for b in boundaries[1:]:
            if b - clean_b[-1] >= 4.0:
                clean_b.append(b)
        if len(clean_b) == 1:
            clean_b.append(round(dur_sec, 1))
        elif clean_b[-1] < dur_sec - 1.0:
            clean_b[-1] = round(dur_sec, 1)

        sections: list[dict[str, Any]] = []
        seg_energies: list[float] = []
        for idx in range(len(clean_b) - 1):
            t0, t1 = clean_b[idx], clean_b[idx + 1]
            i0 = max(0, min(n_sec - 1, int(math.floor(t0))))
            i1 = max(i0 + 1, min(n_sec, int(math.ceil(t1))))
            seg_energies.append(float(np.mean(energy_norm[i0:i1])))
        e_med = float(np.median(seg_energies)) if seg_energies else 0.5
        e_max = max(seg_energies) if seg_energies else 1.0

        chorus_cnt = 0
        verse_cnt = 0
        for idx, e_val in enumerate(seg_energies):
            t0, t1 = clean_b[idx], clean_b[idx + 1]
            is_first = idx == 0
            is_last = idx == len(seg_energies) - 1
            if is_first and e_val < e_med * 0.88 and len(seg_energies) >= 3:
                label = "Intro"
                sr_delta = -0.6
                stem_hint = "melody"
            elif is_last and e_val < e_med * 0.88 and len(seg_energies) >= 3:
                label = "Outro"
                sr_delta = -0.5
                stem_hint = "melody"
            elif e_val >= max(0.62, e_max * 0.82):
                chorus_cnt += 1
                label = f"Chorus {chorus_cnt}" if chorus_cnt > 1 else "Chorus / Drop"
                sr_delta = 0.5
                stem_hint = "drums"
            elif idx >= 2 and e_val < e_med * 0.80:
                label = "Bridge / Break"
                sr_delta = -0.7
                stem_hint = "vocals"
            else:
                verse_cnt += 1
                label = f"Verse {verse_cnt}" if verse_cnt > 1 else "Verse"
                sr_delta = 0.0
                stem_hint = "auto"
            sections.append(
                {
                    "label": label,
                    "start_sec": round(float(t0), 1),
                    "end_sec": round(float(t1), 1),
                    "energy": round(float(e_val), 3),
                    "sr_delta": sr_delta,
                    "stem_hint": stem_hint,
                }
            )
        return est_bpm, est_offset_ms, [round(float(x), 3) for x in energy_norm.tolist()], sections

    def analyze_audio(
        self,
        audio_path: str | Path,
        *,
        timing_mode: str = "smart_multi",
        lock_constant_bpm: bool = False,
        analysis_id: str | None = None,
    ) -> dict[str, Any]:
        """Step 1 Pre-Analysis: extract BPM/Offset/Multi-BPM redlines, energy curve, and musical auto-sections."""
        src = Path(audio_path)
        if not src.exists():
            raise FileNotFoundError(f"Audio file not found: {src}")

        aid = analysis_id or uuid.uuid4().hex[:12]
        a_dir = self.output_dir / f"analysis_{aid}"
        a_dir.mkdir(parents=True, exist_ok=True)
        ext = detect_audio_extension(src)
        safe_stem = sanitize_filename_stem(src.stem, fallback="audio")
        copied = a_dir / f"{safe_stem}{ext}"
        if src.resolve() != copied.resolve():
            shutil.copy2(src, copied)

        with self._lock:
            audio_hash = self._file_sha256(copied)
            wav, sr = self._load_mono_waveform(copied, target_sr=self.cfg.protocol.sample_rate)
            dur_sec = max(1.0, float(wav.size) / float(max(1, sr)))
            dur_ms = dur_sec * 1000.0

            tps: list[TimingPoint] | None = None
            timing_source = timing_mode
            is_multi = False
            if timing_mode in ("smart_multi", "auto", "beat_this"):
                raw_beats = raw_dbs = None
                cached_bt = False
                if audio_hash in self._beat_this_cache:
                    raw_beats, raw_dbs = self._beat_this_cache[audio_hash]
                    self._beat_this_cache.move_to_end(audio_hash)
                    cached_bt = True
                else:
                    try:
                        raw_beats, raw_dbs = extract_raw_beats_beat_this(copied, device=self.device_str)
                        self._beat_this_cache[audio_hash] = (raw_beats, raw_dbs)
                        while len(self._beat_this_cache) > self.max_feature_cache:
                            self._beat_this_cache.popitem(last=False)
                    except Exception:
                        raw_beats = None
                if raw_beats is not None:
                    if timing_mode == "smart_multi" and not lock_constant_bpm:
                        tps, is_multi = beats_to_smart_multi_timing_points(
                            raw_beats, downbeat_times_sec=raw_dbs, duration_ms=dur_ms
                        )
                        timing_source = "beat_this_smart_multi" if is_multi else "beat_this_smart_const"
                    else:
                        tps = beats_to_timing_points(
                            raw_beats, downbeat_times_sec=raw_dbs, bpm_change_threshold=4.0, constant_bpm=lock_constant_bpm
                        )
                        is_multi = sum(1 for tp in tps if tp.uninherited) > 1
                        timing_source = "beat_this_const" if lock_constant_bpm else "beat_this_dyn"
                    if tps:
                        tps, is_multi, comb_meta = verify_timing_with_acoustic_comb(wav, sr, tps, is_multi)
                        if comb_meta.get("corrected"):
                            timing_source = f"acoustic_comb_const"
                    if cached_bt:
                        timing_source += "_cached"

            redlines_out: list[dict[str, Any]] = []
            if tps:
                redlines_out = [
                    {
                        "t": round(float(tp.time_ms), 2),
                        "bpm": round(float(60000.0 / tp.beat_length), 2),
                        "meter": int(tp.meter),
                    }
                    for tp in tps
                    if tp.uninherited and tp.beat_length > 0
                ]

            est_bpm, est_offset_ms, energy_1hz, auto_sections = self._estimate_fast_bpm_and_sections(
                wav, sr, redlines=redlines_out or None
            )
            if not redlines_out:
                redlines_out = [{"t": est_offset_ms, "bpm": est_bpm, "meter": 4}]
                timing_source = "energy_autocorr_fallback"

            bpm_primary = float(redlines_out[0]["bpm"])
            offset_primary = float(redlines_out[0]["t"])

        return {
            "analysis_id": aid,
            "audio_path": str(copied),
            "audio_filename": copied.name,
            "audio_hash": audio_hash,
            "duration_sec": round(dur_sec, 2),
            "bpm_primary": round(bpm_primary, 2),
            "offset_ms": round(offset_primary, 1),
            "is_multi_bpm": bool(len(redlines_out) > 1),
            "timing_source": timing_source,
            "redlines": redlines_out,
            "energy_curve_1hz": energy_1hz,
            "auto_sections": auto_sections,
        }

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        """Validate user controls and return resolved priors + any OOD contradiction warnings."""
        p = dict(params or {})
        star_rating = _opt_float(p.get("star_rating"))
        sr_scale = (_opt_str(p.get("sr_scale")) or "sunny").lower()
        rc_dan = parse_dan_value(p.get("rc_dan")) if p.get("rc_dan") not in (None, "") else None
        ln_dan = parse_dan_value(p.get("ln_dan")) if p.get("ln_dan") not in (None, "") else None
        mode_tag = _opt_str(p.get("mode"))
        ln_ratio = _opt_float(p.get("ln_ratio"))
        nps = _opt_float(p.get("nps"))
        chord_density = _opt_float(p.get("chord_density"))
        patterns_raw = p.get("patterns") or []
        if isinstance(patterns_raw, str):
            patterns_raw = [x.strip() for x in patterns_raw.replace(",", " ").split() if x.strip()]
        sk_d, sb_d = _parse_v3_skills_and_subtypes(patterns_raw)
        _, meta = resolve_v3_condition(
            star_rating=star_rating,
            sr_scale=sr_scale,
            rc_dan=rc_dan,
            ln_dan=ln_dan,
            ln_ratio=ln_ratio,
            mode_tag=mode_tag,
            skill_10d=sk_d,
            sub_20d=sb_d,
            nps=nps,
            chord_density=chord_density,
            sunny_rel=p.get("sunny_rel") if isinstance(p.get("sunny_rel"), dict) else None,
            sunny_axes_raw=p.get("sunny_axes") if isinstance(p.get("sunny_axes"), dict) else None,
            stem_focus=self._parse_stem_focus(p.get("stem_focus")),
        )
        return {
            "ok": len(meta["warnings"]) == 0,
            "resolved": {k: v for k, v in meta.items() if k != "warnings"},
            "warnings": meta["warnings"],
        }

    def _compile_v3_cond_and_sections(
        self,
        p: dict[str, Any],
        *,
        is_v3: bool,
        keycount: int,
        is_multi_bpm_detected: bool,
        eff_sv_mode: str | None,
        audio_dur_sec: float,
    ) -> tuple[torch.Tensor, list[tuple[float, float, torch.Tensor]] | None, dict[str, Any], list[tuple[float, float, float]]]:
        """Build global condition + optional section conditions with zero hidden-zero pollution."""
        star_rating = _opt_float(p.get("star_rating"))
        sr_scale = (_opt_str(p.get("sr_scale")) or "sunny").lower()
        dan = parse_dan_value(p.get("dan"))
        rc_dan = parse_dan_value(p.get("rc_dan")) if p.get("rc_dan") not in (None, "") else None
        ln_dan = parse_dan_value(p.get("ln_dan")) if p.get("ln_dan") not in (None, "") else None
        dan_track = _opt_str(p.get("dan_track"))
        ln_ratio = _opt_float(p.get("ln_ratio"))
        hb_row_ratio = _opt_float(p.get("hb_row_ratio"))
        mode_tag = _opt_str(p.get("mode"))
        nps = _opt_float(p.get("nps"))
        chord_density = _opt_float(p.get("chord_density"))
        sunny_rel = p.get("sunny_rel") if isinstance(p.get("sunny_rel"), dict) else None
        sunny_axes_raw = p.get("sunny_axes") if isinstance(p.get("sunny_axes"), dict) else None
        stem_focus = self._parse_stem_focus(p.get("stem_focus"))
        patterns_raw = p.get("patterns") or []
        if isinstance(patterns_raw, str):
            patterns_raw = [x.strip() for x in patterns_raw.replace(",", " ").split() if x.strip()]
        traits_raw = p.get("traits") or []
        if isinstance(traits_raw, str):
            traits_raw = [x.strip() for x in traits_raw.replace(",", " ").split() if x.strip()]

        def _build_one(
            sr_val: float | None,
            dan_val: float | None,
            rc_dan_val: float | None,
            ln_dan_val: float | None,
            lr_val: float | None,
            hb_val: float | None,
            m_val: str | None,
            pats: list[str],
            sf_val: dict[str, float] | None,
            s_rel_val: dict[str, float] | None,
            nps_val: float | None,
            cd_val: float | None,
            ld_delta: float = 0.0,
            sr_scale_override: str | None = None,
        ) -> tuple[torch.Tensor, dict[str, Any]]:
            if is_v3:
                v3_mode = "HB" if (m_val and m_val.strip().lower() == "mix") else m_val
                eff_rc = rc_dan_val
                eff_ln = ln_dan_val
                if dan_val is not None and eff_rc is None and eff_ln is None:
                    is_ln_tr = (
                        (dan_track == "ln")
                        if dan_track is not None
                        else ((lr_val or 0.0) > 0.15 or (v3_mode or "").upper() in ("HB", "LN"))
                    )
                    if is_ln_tr:
                        eff_ln = dan_val
                    else:
                        eff_rc = dan_val
                sk_d, sb_d = _parse_v3_skills_and_subtypes(pats)
                vec, meta = resolve_v3_condition(
                    keycount=keycount,
                    star_rating=sr_val,
                    sr_scale=sr_scale_override or sr_scale,
                    rc_dan=eff_rc,
                    ln_dan=eff_ln,
                    local_diff_delta=ld_delta,
                    ln_ratio=lr_val,
                    hb_row_ratio=hb_val,
                    mode_tag=v3_mode,
                    skill_10d=sk_d,
                    sub_20d=sb_d,
                    sunny_rel=s_rel_val,
                    sunny_axes_raw=sunny_axes_raw,
                    nps=nps_val,
                    chord_density=cd_val,
                    sv_mode=eff_sv_mode,
                    tournament="tournament" in traits_raw,
                    ln_practice="ln_practice" in traits_raw,
                    is_multi_bpm=is_multi_bpm_detected,
                    quality_score=0.84,
                    is_core=True,
                    hand_bal_target=0.004,
                    pr_polarity=1.0,
                    stem_focus=sf_val,
                )
                meta["skill_10d"] = sk_d
                meta["sub_20d"] = sb_d
                return vec, meta

            core_p, sub_p = _parse_patterns(pats)
            traits_map = {t: True for t in traits_raw} if traits_raw else None
            eff_dan = dan_val if dan_val is not None else (ln_dan_val if ln_dan_val is not None else rc_dan_val)
            dan_is_ln_v1 = (
                (dan_track == "ln")
                if dan_track is not None
                else (
                    ln_dan_val is not None
                    if (ln_dan_val is not None or rc_dan_val is not None)
                    else ((lr_val or 0.0) > 0.15 if eff_dan is not None else None)
                )
            )
            cv = build_condition_vector(
                keycount=keycount,
                star_rating=sr_val,
                dan_numeric=eff_dan,
                dan_is_ln=dan_is_ln_v1,
                ln_ratio=lr_val,
                mode_tag=m_val,
                core_patterns=core_p,
                subtype_patterns=sub_p,
                sv_mode=eff_sv_mode,
                nps=nps_val,
                chord_density=cd_val,
                traits=traits_map,
            ).vector
            return cv, {
                "effective_mode": (m_val or "RC").upper(),
                "expected_sunny_sr": sr_val or 5.5,
                "ln_ratio": lr_val,
                "warnings": [],
                "skill_10d": None,
            }

        base_vec, base_meta = _build_one(
            star_rating, dan, rc_dan, ln_dan, ln_ratio, hb_row_ratio, mode_tag,
            list(patterns_raw), stem_focus, sunny_rel, nps, chord_density, 0.0,
        )

        section_cond_vecs: list[tuple[float, float, torch.Tensor]] | None = None
        target_sec_sr: list[tuple[float, float, float]] = []
        raw_sections = p.get("sections") or []
        if isinstance(raw_sections, list) and raw_sections:
            sec_list: list[tuple[float, float, torch.Tensor]] = []
            base_sun_ref = float(base_meta.get("expected_sunny_sr") or 5.5)
            for sec in raw_sections:
                if not isinstance(sec, dict):
                    continue
                s_t0 = _opt_float(sec.get("start_sec"))
                s_t1 = _opt_float(sec.get("end_sec"))
                if s_t0 is None or s_t1 is None or s_t1 <= s_t0:
                    continue
                s_sr = _opt_float(sec.get("star_rating"))
                s_sr_delta = _opt_float(sec.get("sr_delta"))
                sec_sr_scale = sr_scale
                if s_sr is None and s_sr_delta is not None and abs(s_sr_delta) > 1e-3:
                    # Apply relative section delta (+/- SR) in consistent scale (no osu/sunny double conversion!)
                    if star_rating is not None:
                        s_sr = max(1.5, min(12.0, float(star_rating) + s_sr_delta))
                    else:
                        s_sr = max(1.5, min(12.0, base_sun_ref + s_sr_delta))
                        sec_sr_scale = "sunny"
                s_dan_raw = sec.get("dan")
                s_dan = parse_dan_value(s_dan_raw) if s_dan_raw not in (None, "") else dan
                s_rc_dan = parse_dan_value(sec.get("rc_dan")) if sec.get("rc_dan") not in (None, "") else rc_dan
                s_ln_dan = parse_dan_value(sec.get("ln_dan")) if sec.get("ln_dan") not in (None, "") else ln_dan
                s_mode = _opt_str(sec.get("mode")) or mode_tag
                s_ln = _opt_float(sec.get("ln_ratio"))
                if s_ln is None and s_mode != mode_tag:
                    # Do not carry old mode's ln_ratio into a section with a different mode!
                    s_ln = None
                elif s_ln is None:
                    s_ln = ln_ratio
                s_hb = _opt_float(sec.get("hb_row_ratio"))
                s_pats = sec.get("patterns")
                if isinstance(s_pats, str):
                    s_pats = [x.strip() for x in s_pats.replace(",", " ").split() if x.strip()]
                eff_pats = list(s_pats) if s_pats else list(patterns_raw)
                s_sf = self._parse_stem_focus(sec.get("stem_focus")) or stem_focus
                s_rel = sec.get("sunny_rel") if isinstance(sec.get("sunny_rel"), dict) else sunny_rel
                s_nps = _opt_float(sec.get("nps")) if sec.get("nps") not in (None, "") else nps
                s_cd = _opt_float(sec.get("chord_density")) if sec.get("chord_density") not in (None, "") else chord_density

                # Clear incompatible Dan if section explicitly switched mode
                if s_mode and s_mode.upper() == "RC":
                    s_ln_dan = None
                elif s_mode and s_mode.upper() == "LN" and sec.get("rc_dan") in (None, ""):
                    s_rc_dan = None

                eff_sr_for_sec = s_sr if s_sr is not None else star_rating
                ld_val = float(s_sr_delta or 0.0)

                s_vec, s_meta = _build_one(
                    eff_sr_for_sec, s_dan, s_rc_dan, s_ln_dan, s_ln, s_hb, s_mode,
                    eff_pats, s_sf, s_rel, s_nps, s_cd, ld_val, sec_sr_scale,
                )
                if ld_val == 0.0 and is_v3 and s_vec.shape[-1] >= COND_DIM_V3:
                    sec_sun_v = float(s_meta.get("expected_sunny_sr") or base_sun_ref)
                    s_vec[7] = float(max(-3.0, min(3.0, sec_sun_v - base_sun_ref))) / 3.0
                sec_list.append((float(s_t0), float(s_t1), s_vec))
                target_sec_sr.append((float(s_t0), float(s_t1), float(s_meta.get("expected_sunny_sr") or base_sun_ref)))
            if sec_list:
                section_cond_vecs = sec_list
        _ = audio_dur_sec
        return base_vec, section_cond_vecs, base_meta, target_sec_sr

    def _resolve_timing_points_for_job(
        self,
        copied_audio: Path,
        audio_hash: str,
        audio_dur_ms: float,
        p: dict[str, Any],
    ) -> tuple[list[TimingPoint] | None, str, bool]:
        """Resolve TimingPoints honoring Step 1 user-confirmed redlines first, then manual BPM, then Beat This!."""
        timing_mode = (_opt_str(p.get("timing_mode")) or "smart_multi").lower()
        lock_constant_bpm = bool(p.get("lock_constant_bpm", timing_mode != "smart_multi"))
        bpm = _opt_float(p.get("bpm"))
        offset_ms = float(p.get("offset_ms") or 0.0)

        confirmed = p.get("confirmed_redlines")
        if isinstance(confirmed, list) and confirmed:
            tps_conf: list[TimingPoint] = []
            for item in confirmed:
                if not isinstance(item, dict):
                    continue
                b_val = _opt_float(item.get("bpm"))
                t_val = _opt_float(item.get("t"))
                if b_val is None or b_val <= 10.0:
                    continue
                tps_conf.append(
                    TimingPoint(
                        time_ms=float(t_val or 0.0),
                        beat_length=60000.0 / float(b_val),
                        meter=max(1, int(item.get("meter") or 4)),
                        uninherited=True,
                    )
                )
            if tps_conf:
                tps_conf.sort(key=lambda x: x.time_ms)
                if lock_constant_bpm:
                    tps_conf = [tps_conf[0]]
                is_multi = len(tps_conf) > 1
                if is_multi:
                    tps_conf = apply_constant_scroll_compensation(tps_conf, duration_ms=audio_dur_ms)
                return tps_conf, "user_confirmed_redlines", is_multi

        if bpm is not None and bpm > 0:
            tps_in = resolve_timing_points(
                copied_audio, timing_mode="manual", bpm=bpm, offset_ms=offset_ms, device=self.device_str, constant_bpm=True
            )
            return tps_in, "manual_bpm", False

        if timing_mode in ("smart_multi", "auto", "beat_this"):
            raw_beats = raw_dbs = None
            cached_bt = False
            if audio_hash in self._beat_this_cache:
                raw_beats, raw_dbs = self._beat_this_cache[audio_hash]
                self._beat_this_cache.move_to_end(audio_hash)
                cached_bt = True
            else:
                try:
                    raw_beats, raw_dbs = extract_raw_beats_beat_this(copied_audio, device=self.device_str)
                    self._beat_this_cache[audio_hash] = (raw_beats, raw_dbs)
                    while len(self._beat_this_cache) > self.max_feature_cache:
                        self._beat_this_cache.popitem(last=False)
                except Exception:
                    if timing_mode == "beat_this":
                        raise
                    raw_beats = None
            if raw_beats is not None:
                if timing_mode == "smart_multi" and not bool(p.get("lock_constant_bpm", False)):
                    tps_in, is_multi = beats_to_smart_multi_timing_points(
                        raw_beats, downbeat_times_sec=raw_dbs, duration_ms=audio_dur_ms
                    )
                    tag = "smart_multi_bpm" if is_multi else "smart_const_bpm"
                else:
                    tps_in = beats_to_timing_points(
                        raw_beats, downbeat_times_sec=raw_dbs, bpm_change_threshold=4.0, constant_bpm=lock_constant_bpm
                    )
                    is_multi = False
                    if not lock_constant_bpm:
                        tps_in = apply_constant_scroll_compensation(tps_in, duration_ms=audio_dur_ms)
                        is_multi = sum(1 for tp in tps_in if tp.uninherited) > 1
                    tag = "const" if lock_constant_bpm else "dyn_const_scroll"
                if tps_in:
                    try:
                        wav_v, sr_v = self._load_mono_waveform(copied_audio, target_sr=self.cfg.protocol.sample_rate)
                        tps_in, is_multi, comb_meta = verify_timing_with_acoustic_comb(wav_v, sr_v, tps_in, is_multi)
                        if comb_meta.get("corrected"):
                            tag = "acoustic_comb_const"
                    except Exception:
                        pass
                return tps_in, (f"beat_this_cached_{tag}" if cached_bt else f"beat_this_{tag}"), is_multi
            return None, "native_head", False

        tps_in = resolve_timing_points(
            copied_audio,
            timing_mode=timing_mode,
            bpm=bpm,
            offset_ms=offset_ms,
            device=self.device_str,
            constant_bpm=lock_constant_bpm,
        )
        is_multi = bool(tps_in and sum(1 for tp in tps_in if tp.uninherited) > 1)
        return tps_in, timing_mode, is_multi

    def _export_and_evaluate(
        self,
        *,
        job_id: str,
        job_dir: Path,
        copied_audio: Path,
        audio_filename: str,
        audio_dur_ms: float,
        gen: dict[str, Any],
        keycount: int,
        title: str,
        artist: str,
        ver_label: str,
        export_sv: bool,
        strip_model_sv: bool,
        run_mma: bool,
        ckpt_meta: dict[str, Any],
        ckpt_path: Path,
        params_saved: dict[str, Any],
        resolved_meta: dict[str, Any],
        timing_source: str,
        feat_cached: bool,
        eff_guidance: str,
        rerank_n: int,
        infer_sec: float,
        t_start: float,
        fps: float | None = None,
        progress_cb: Callable[[str, str], None] | None = None,
        extra_fields: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Export .osu/.osz, persist compact state.pt for instant inpainting, and compute Sunny + MMA."""
        eff_fps = float(self.cfg.protocol.fps if fps is None else fps)
        beatmap = events_to_beatmap(
            timestamps_ms=gen["timestamps_ms"],
            lane_states=gen["lane_states"],
            keycount=keycount,
            timing_points=gen["timing_points"],
            sv_pred=gen["sv_pred"] if export_sv else None,
            fps=eff_fps,
            audio_filename=audio_filename,
            title=title,
            artist=artist,
            creator="Liquid-Mania",
            version=ver_label,
        )
        cleaned_micro_lns = _clean_micro_lns(beatmap, min_ln_ms=40)
        if strip_model_sv:
            beatmap.timing_points = strip_model_sv_points(
                beatmap.timing_points,
                duration_ms=audio_dur_ms,
                preserve_bpm_compensation=True,
            )

        if progress_cb:
            progress_cb("packaging", "正在写入 .osu / 打包 .osz 并计算 Sunny 物理与谱面统计...")

        base_name = sanitize_filename_stem(f"{artist} - {title} [{ver_label}]", fallback="beatmap")
        osu_path = job_dir / f"{base_name}.osu"
        osz_path = job_dir / f"{base_name}.osz"
        write_osu_file(beatmap, osu_path)
        package_osz(osu_path, copied_audio, osz_path, audio_arcname=audio_filename)

        # Save lightweight state.pt (~50KB) to power instant causal section inpainting later!
        state_payload = {
            "job_id": job_id,
            "audio_path": str(copied_audio),
            "audio_filename": audio_filename,
            "checkpoint_path": str(ckpt_path),
            "keycount": keycount,
            "title": title,
            "artist": artist,
            "version": ver_label,
            "params": params_saved,
            "timestamps_ms": gen["timestamps_ms"].detach().cpu(),
            "lane_states": gen["lane_states"].detach().cpu(),
            "timing_points": [
                {
                    "time_ms": float(tp.time_ms),
                    "beat_length": float(tp.beat_length),
                    "meter": int(tp.meter),
                    "uninherited": bool(tp.uninherited),
                }
                for tp in beatmap.timing_points
            ],
        }
        torch.save(state_payload, job_dir / "state.pt")

        pats_saved = params_saved.get("patterns") or []
        if isinstance(pats_saved, str):
            pats_saved = [x.strip() for x in pats_saved.replace(",", " ").split() if x.strip()]
        pats_lower = {str(x).split("=", 1)[0].strip().lower() for x in pats_saved}
        stats_is_jack = bool(pats_lower & {"jack", "jacks", "rc_jack", "chordjacks", "longjacks", "minijacks", "gluts"})
        stats = compute_chart_stats(beatmap, gen=gen, fps=eff_fps, target_is_jack=stats_is_jack)
        stats["cleaned_micro_lns"] = cleaned_micro_lns
        stats["strip_model_sv"] = strip_model_sv
        stats["guidance_mode"] = eff_guidance
        stats["rerank_n"] = rerank_n
        if "inpaint_stats" in gen:
            stats["inpaint_stats"] = gen["inpaint_stats"]

        mma_result = None
        if run_mma:
            if progress_cb:
                progress_cb("mma", "正在运行 osumania_map_analyser (MMA) 独立评测...")
            mma_result = run_mma_analysis(osu_path, mma_dir=self.mma_dir)

        total_sec = time.perf_counter() - t_start
        out = {
            "job_id": job_id,
            "checkpoint": ckpt_meta,
            "use_ema": bool(params_saved.get("use_ema", True)),
            "debias_strength": float(params_saved.get("debias_strength", 1.0)),
            "onset_mode": str(params_saved.get("onset_mode", "grid")),
            "adaptive_delta": float(params_saved.get("adaptive_delta", 0.02)),
            "allow_empty_veto": bool(params_saved.get("allow_empty_veto", False)),
            "strip_model_sv": strip_model_sv,
            "guidance_mode": eff_guidance,
            "rerank_n": rerank_n,
            "timing_source": timing_source,
            "feature_cached": feat_cached,
            "resolved_priors": {k: v for k, v in resolved_meta.items() if k not in ("warnings", "skill_10d", "sub_20d")},
            "warnings": resolved_meta.get("warnings") or [],
            "infer_sec": round(infer_sec, 2),
            "total_sec": round(total_sec, 2),
            "title": title,
            "artist": artist,
            "version": ver_label,
            "osu_filename": osu_path.name,
            "osz_filename": osz_path.name,
            "audio_filename": copied_audio.name,
            "osu_path": str(osu_path),
            "osz_path": str(osz_path),
            "audio_path": str(copied_audio),
            "stats": stats,
            "mma": mma_result,
        }
        if extra_fields:
            out.update(extra_fields)
        return out

    def generate(
        self,
        audio_path: str | Path,
        params: dict[str, Any] | None = None,
        progress_cb: Callable[[str, str], None] | None = None,
    ) -> dict[str, Any]:
        """Run end-to-end 4K beatmap generation, package .osz, and compute stats + optional MMA."""
        p = dict(params or {})
        src_audio = Path(audio_path)
        if not src_audio.exists():
            raise FileNotFoundError(f"Audio file not found: {src_audio}")

        t_start = time.perf_counter()
        job_id = str(p.get("job_id") or uuid.uuid4().hex[:12])
        job_dir = self.output_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)

        title = _opt_str(p.get("title")) or sanitize_filename_stem(src_audio.stem, fallback="Untitled")
        artist = _opt_str(p.get("artist")) or "Unknown"
        version = _opt_str(p.get("version"))

        ext = detect_audio_extension(src_audio)
        safe_stem = sanitize_filename_stem(title, fallback="audio")
        audio_filename = f"{safe_stem}{ext}"
        copied_audio = job_dir / audio_filename
        if src_audio.resolve() != copied_audio.resolve():
            shutil.copy2(src_audio, copied_audio)

        keycount = int(p.get("keycount") or 4)
        star_rating = _opt_float(p.get("star_rating"))
        sv_mode = _opt_str(p.get("sv_mode"))
        patterns_raw = p.get("patterns") or []
        if isinstance(patterns_raw, str):
            patterns_raw = [x.strip() for x in patterns_raw.replace(",", " ").split() if x.strip()]

        timing_mode = (_opt_str(p.get("timing_mode")) or "smart_multi").lower()
        lock_constant_bpm = bool(p.get("lock_constant_bpm", timing_mode != "smart_multi"))
        strip_model_sv = bool(p.get("strip_model_sv", p.get("disable_sv", True)))
        disable_sv = bool(p.get("disable_sv", strip_model_sv))
        bpm = _opt_float(p.get("bpm"))
        offset_ms = float(p.get("offset_ms") or 0.0)
        snap_divisor = int(p.get("snap_divisor") if p.get("snap_divisor") not in (None, "") else 48)
        onset_mode = (_opt_str(p.get("onset_mode")) or "grid").lower()
        onset_threshold = float(p.get("onset_threshold") if p.get("onset_threshold") not in (None, "") else 0.50)
        adaptive_delta = float(p.get("adaptive_delta") if p.get("adaptive_delta") not in (None, "") else 0.02)
        min_gap_frames = int(p.get("min_gap_frames") if p.get("min_gap_frames") not in (None, "") else 3)
        min_event_gap_ms = float(p.get("min_event_gap_ms") if p.get("min_event_gap_ms") not in (None, "") else 25.0)
        raw_pat_lower = {str(x).split("=", 1)[0].strip().lower() for x in patterns_raw}
        is_jack_style = bool(raw_pat_lower & {"jack", "jacks", "rc_jack", "chordjacks", "longjacks", "minijacks", "gluts"})
        default_lane_gap = 60.0 if is_jack_style else 90.0
        min_same_lane_gap_ms = float(
            p.get("min_same_lane_gap_ms") if p.get("min_same_lane_gap_ms") not in (None, "") else default_lane_gap
        )
        anti_bullet_mode = (_opt_str(p.get("anti_bullet_mode")) or "adaptive").lower()
        forbid_triplets = bool(p.get("forbid_triplets", False))
        max_chord_size = _opt_int(p.get("max_chord_size"))
        forbid_ln = bool(p.get("forbid_ln", False))
        temperature = float(p.get("temperature") if p.get("temperature") not in (None, "") else 0.9)
        time_temperature = float(p.get("time_temperature") if p.get("time_temperature") not in (None, "") else 0.5)
        cfg_scale = float(p.get("cfg_scale") if p.get("cfg_scale") not in (None, "") else 1.5)
        style_cfg_scale = float(p.get("style_cfg_scale") if p.get("style_cfg_scale") not in (None, "") else 1.25)
        guidance_mode = (_opt_str(p.get("guidance_mode")) or "auto").lower()
        rerank_n = max(1, min(4, int(p.get("rerank_n") or 1)))
        debias_strength = float(p.get("debias_strength") if p.get("debias_strength") not in (None, "") else 1.0)
        allow_empty_veto = bool(p.get("allow_empty_veto", False))
        use_ema = bool(p.get("use_ema", True))
        export_sv = False if (strip_model_sv or disable_sv) else bool(p.get("export_sv", sv_mode in ("subtle", "dynamic")))
        eff_sv_mode = "none" if ((strip_model_sv or disable_sv) and sv_mode is None) else sv_mode
        run_mma = bool(p.get("run_mma", True))
        seed = _opt_int(p.get("seed"))

        ckpt_path = self.resolve_checkpoint_path(_opt_str(p.get("checkpoint")))

        with self._lock:
            if progress_cb:
                progress_cb("loading_model", f"正在加载权重 {ckpt_path.name} ({'EMA' if use_ema else 'Raw'})...")
            model, ckpt_meta, ckpt_cfg = self._load_model(ckpt_path, use_ema=use_ema)

            if progress_cb:
                progress_cb("audio_features", "正在提取音频特征（含 Demucs 4 轨分离，同曲自动命中缓存）...")
            audio_hash = self._file_sha256(copied_audio)
            audio_feat, feat_cached = self._call_extract_features(copied_audio, audio_hash, ckpt_cfg.protocol)
            audio_dur_ms = float(audio_feat.shape[0]) * (1000.0 / float(ckpt_cfg.protocol.fps))
            if audio_feat.shape[-1] > int(ckpt_cfg.protocol.audio_dim):
                audio_feat = audio_feat[:, : int(ckpt_cfg.protocol.audio_dim)]
            is_v3 = bool(ckpt_meta.get("is_v3", False))
            eff_guidance = ("dual" if is_v3 else "cfg") if guidance_mode == "auto" else guidance_mode
            eff_style_scale = style_cfg_scale if eff_guidance == "dual" else 1.0

            if progress_cb:
                progress_cb("timing", f"正在对齐节拍红线 (timing={timing_mode}, strip_model_sv={strip_model_sv})...")
            tps_in, timing_source, is_multi_bpm_detected = self._resolve_timing_points_for_job(
                copied_audio, audio_hash, audio_dur_ms, p
            )

            cond_vec_t, section_cond_vecs, resolved_meta, target_sec_sr = self._compile_v3_cond_and_sections(
                p,
                is_v3=is_v3,
                keycount=keycount,
                is_multi_bpm_detected=is_multi_bpm_detected,
                eff_sv_mode=eff_sv_mode,
                audio_dur_sec=audio_dur_ms / 1000.0,
            )

            if seed is not None:
                torch.manual_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)

            if progress_cb:
                if is_v3:
                    progress_cb("generating", f"正在运行 V3 48-tick Metrical LNN + {eff_guidance} 制谱 (Best-of-{rerank_n})...")
                elif bool(ckpt_cfg.model.use_continuous_time):
                    progress_cb("generating", "正在运行 V2 编码器 + 连续时间 Liquid Hawkes & Event-CfC 自回归制谱...")
                else:
                    progress_cb("generating", "正在进行 V1 Stage A 节拍检测 + Stage B Event-CfC 自回归制谱...")
            t_infer0 = time.perf_counter()
            class_weights = [
                ckpt_cfg.train.empty_class_weight,
                1.0,
                ckpt_cfg.train.ln_head_class_weight,
                ckpt_cfg.train.ln_tail_class_weight,
            ]
            eff_snap = snap_divisor

            best_gen: dict[str, Any] | None = None
            best_rerank_score = -1e9
            flux_100 = (
                audio_feat[:, 104:128].mean(dim=-1).detach().cpu().numpy()
                if (rerank_n > 1 and audio_feat.shape[-1] >= 128)
                else None
            )
            bands_map = _load_human_baseline_bands() if rerank_n > 1 else {}
            eff_mode_key = str(resolved_meta.get("effective_mode") or "RC").upper()
            dom_bpm = 140.0
            if tps_in:
                reds = [tp for tp in tps_in if tp.uninherited and tp.beat_length > 0]
                if reds:
                    dom_bpm = 60000.0 / float(reds[0].beat_length)

            for _ in range(rerank_n):
                cand_gen = model.generate_from_features(
                    audio_feat=audio_feat,
                    cond_vec=cond_vec_t.to(self.device),
                    keycount=keycount,
                    onset_threshold=onset_threshold,
                    min_gap_frames=min_gap_frames,
                    temperature=temperature,
                    bpm=bpm,
                    offset_ms=offset_ms,
                    snap_divisor=eff_snap,
                    timing_points=tps_in,
                    enforce_non_empty=not allow_empty_veto,
                    class_weights=class_weights,
                    debias_strength=debias_strength,
                    onset_mode=onset_mode,
                    adaptive_delta=adaptive_delta,
                    cfg_scale=cfg_scale,
                    style_cfg_scale=eff_style_scale,
                    guidance_mode=eff_guidance,
                    time_temperature=time_temperature,
                    min_event_gap_ms=min_event_gap_ms,
                    min_same_lane_gap_ms=min_same_lane_gap_ms,
                    anti_bullet_mode=anti_bullet_mode,
                    target_is_jack=is_jack_style,
                    forbid_triplets=forbid_triplets,
                    max_chord_size=max_chord_size,
                    forbid_ln=forbid_ln,
                    section_cond_vecs=section_cond_vecs,
                    constant_bpm=lock_constant_bpm,
                )
                if rerank_n == 1:
                    best_gen = cand_gen
                    break
                r_sc, _ = compute_playability_reward(
                    cand_gen["timestamps_ms"].numpy(),
                    cand_gen["lane_states"].numpy(),
                    target_sunny_sr=resolved_meta.get("sunny_sr") or resolved_meta.get("expected_sunny_sr"),
                    target_ln_ratio=resolved_meta.get("ln_ratio"),
                    target_is_jack=is_jack_style,
                    target_mode=eff_mode_key if (p.get("mode") or p.get("ln_ratio") is not None) else None,
                    target_skill_10d=resolved_meta.get("skill_10d"),
                    target_sections=target_sec_sr or None,
                    onset_flux_100hz=flux_100,
                    dominant_bpm=dom_bpm,
                    human_band=bands_map.get(eff_mode_key),
                    keycount=keycount,
                )
                if best_gen is None or r_sc > best_rerank_score:
                    best_gen = cand_gen
                    best_rerank_score = r_sc

            assert best_gen is not None
            gen = best_gen
            infer_sec = time.perf_counter() - t_infer0

        sr_disp = star_rating if star_rating is not None else resolved_meta.get("sunny_sr")
        sr_tag = f" {float(sr_disp):.1f}*" if sr_disp is not None else ""
        ver_label = version or f"{keycount}K Liquid-Mania{sr_tag}".strip()

        return self._export_and_evaluate(
            job_id=job_id,
            job_dir=job_dir,
            copied_audio=copied_audio,
            audio_filename=audio_filename,
            audio_dur_ms=audio_dur_ms,
            gen=gen,
            keycount=keycount,
            title=title,
            artist=artist,
            ver_label=ver_label,
            export_sv=export_sv,
            strip_model_sv=strip_model_sv,
            run_mma=run_mma,
            ckpt_meta=ckpt_meta,
            ckpt_path=ckpt_path,
            params_saved=p,
            resolved_meta=resolved_meta,
            timing_source=timing_source,
            feat_cached=feat_cached,
            eff_guidance=eff_guidance,
            rerank_n=rerank_n,
            infer_sec=infer_sec,
            t_start=t_start,
            fps=float(ckpt_cfg.protocol.fps),
            progress_cb=progress_cb,
        )

    def inpaint(
        self,
        source_job_id: str,
        start_sec: float,
        end_sec: float,
        override_params: dict[str, Any] | None = None,
        progress_cb: Callable[[str, str], None] | None = None,
        new_job_id: str | None = None,
    ) -> dict[str, Any]:
        """Step 3 Causal Section Inpainting: regenerate ONLY `[start_sec, end_sec]` preserving prefix & suffix."""
        src_state_p = self.output_dir / str(source_job_id) / "state.pt"
        if not src_state_p.exists():
            raise FileNotFoundError(f"Source job state not found for inpainting: {source_job_id}")
        if end_sec <= start_sec + 0.25:
            raise ValueError("局部重绘区间长度至少需大于 0.25 秒。")

        t_start = time.perf_counter()
        st = torch.load(src_state_p, map_location="cpu", weights_only=False)
        src_audio = Path(st["audio_path"])
        if not src_audio.exists():
            raise FileNotFoundError(f"Source audio missing: {src_audio}")

        job_id = new_job_id or uuid.uuid4().hex[:12]
        job_dir = self.output_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        audio_filename = str(st["audio_filename"])
        copied_audio = job_dir / audio_filename
        if src_audio.resolve() != copied_audio.resolve():
            shutil.copy2(src_audio, copied_audio)

        base_p = dict(st.get("params") or {})
        ov = dict(override_params or {})
        merged_p = dict(base_p)
        # Merge sampling/constraint/seed overrides globally while placing style/mode/SR overrides into [start_sec, end_sec]
        for k in (
            "temperature", "time_temperature", "cfg_scale", "style_cfg_scale", "guidance_mode",
            "snap_divisor", "min_event_gap_ms", "min_same_lane_gap_ms", "anti_bullet_mode",
            "forbid_triplets", "max_chord_size", "forbid_ln", "seed", "run_mma", "strip_model_sv",
        ):
            if k in ov and ov[k] not in (None, ""):
                merged_p[k] = ov[k]

        sec_override = {
            "start_sec": float(start_sec),
            "end_sec": float(end_sec),
            "star_rating": ov.get("star_rating"),
            "sr_delta": ov.get("sr_delta"),
            "rc_dan": ov.get("rc_dan"),
            "ln_dan": ov.get("ln_dan"),
            "mode": ov.get("mode"),
            "ln_ratio": ov.get("ln_ratio"),
            "patterns": ov.get("patterns"),
            "stem_focus": ov.get("stem_focus"),
            "sunny_rel": ov.get("sunny_rel"),
        }
        prev_secs = list(base_p.get("sections") or [])
        merged_p["sections"] = prev_secs + [sec_override]

        keycount = int(st.get("keycount") or 4)
        title = str(st.get("title") or "Untitled")
        artist = str(st.get("artist") or "Unknown")
        base_ver = str(st.get("version") or "4K Liquid-Mania")
        ver_label = _opt_str(ov.get("version")) or f"{base_ver} (Edit {int(start_sec)}-{int(end_sec)}s)"

        orig_ts = st["timestamps_ms"]
        orig_ls = st["lane_states"]
        tps_saved = [
            TimingPoint(
                time_ms=float(x["time_ms"]),
                beat_length=float(x["beat_length"]),
                meter=int(x.get("meter", 4)),
                uninherited=bool(x.get("uninherited", True)),
            )
            for x in (st.get("timing_points") or [])
        ]

        ckpt_path = self.resolve_checkpoint_path(_opt_str(ov.get("checkpoint")) or str(st.get("checkpoint_path") or ""))
        use_ema = bool(merged_p.get("use_ema", True))
        strip_model_sv = bool(merged_p.get("strip_model_sv", True))
        eff_sv_mode = "none" if strip_model_sv else _opt_str(merged_p.get("sv_mode"))
        is_multi = sum(1 for tp in tps_saved if tp.uninherited) > 1
        snap_divisor = int(merged_p.get("snap_divisor") if merged_p.get("snap_divisor") not in (None, "") else 48)
        min_event_gap_ms = float(merged_p.get("min_event_gap_ms") if merged_p.get("min_event_gap_ms") not in (None, "") else 25.0)
        pats_ov = ov.get("patterns") or merged_p.get("patterns") or []
        if isinstance(pats_ov, str):
            pats_ov = [x.strip() for x in pats_ov.replace(",", " ").split() if x.strip()]
        is_jack_style = bool(
            {str(x).split("=", 1)[0].strip().lower() for x in pats_ov}
            & {"jack", "jacks", "rc_jack", "chordjacks", "longjacks", "minijacks", "gluts"}
        )
        min_same_lane_gap_ms = float(
            merged_p.get("min_same_lane_gap_ms")
            if merged_p.get("min_same_lane_gap_ms") not in (None, "")
            else (60.0 if is_jack_style else 90.0)
        )
        anti_bullet_mode = (_opt_str(merged_p.get("anti_bullet_mode")) or "adaptive").lower()
        forbid_triplets = bool(merged_p.get("forbid_triplets", False))
        max_chord_size = _opt_int(merged_p.get("max_chord_size"))
        forbid_ln = bool(merged_p.get("forbid_ln", False))
        temperature = float(merged_p.get("temperature") if merged_p.get("temperature") not in (None, "") else 0.9)
        time_temperature = float(merged_p.get("time_temperature") if merged_p.get("time_temperature") not in (None, "") else 0.5)
        cfg_scale = float(merged_p.get("cfg_scale") if merged_p.get("cfg_scale") not in (None, "") else 1.5)
        style_cfg_scale = float(merged_p.get("style_cfg_scale") if merged_p.get("style_cfg_scale") not in (None, "") else 1.25)
        guidance_mode = (_opt_str(merged_p.get("guidance_mode")) or "auto").lower()
        debias_strength = float(merged_p.get("debias_strength") if merged_p.get("debias_strength") not in (None, "") else 1.0)
        run_mma = bool(merged_p.get("run_mma", True))
        seed = _opt_int(ov.get("seed"))

        with self._lock:
            if progress_cb:
                progress_cb("loading_model", f"加载权重 {ckpt_path.name}...")
            model, ckpt_meta, ckpt_cfg = self._load_model(ckpt_path, use_ema=use_ema)

            if progress_cb:
                progress_cb("audio_features", "复用同曲音频特征缓存...")
            audio_hash = self._file_sha256(copied_audio)
            audio_feat, feat_cached = self._call_extract_features(copied_audio, audio_hash, ckpt_cfg.protocol)
            audio_dur_ms = float(audio_feat.shape[0]) * (1000.0 / float(ckpt_cfg.protocol.fps))
            if audio_feat.shape[-1] > int(ckpt_cfg.protocol.audio_dim):
                audio_feat = audio_feat[:, : int(ckpt_cfg.protocol.audio_dim)]
            is_v3 = bool(ckpt_meta.get("is_v3", False))
            if not bool(ckpt_cfg.model.use_continuous_time):
                raise RuntimeError("区间局部重绘需要 V2 / V3 连续时间模型权重。")
            eff_guidance = ("dual" if is_v3 else "cfg") if guidance_mode == "auto" else guidance_mode
            eff_style_scale = style_cfg_scale if eff_guidance == "dual" else 1.0

            cond_vec_t, section_cond_vecs, resolved_meta, _ = self._compile_v3_cond_and_sections(
                merged_p,
                is_v3=is_v3,
                keycount=keycount,
                is_multi_bpm_detected=is_multi,
                eff_sv_mode=eff_sv_mode,
                audio_dur_sec=audio_dur_ms / 1000.0,
            )

            if seed is not None:
                torch.manual_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)

            if progress_cb:
                progress_cb("generating", f"正在因果回放前缀并局部重绘 {start_sec:.1f}s ~ {end_sec:.1f}s...")
            t_infer0 = time.perf_counter()
            class_weights = [
                ckpt_cfg.train.empty_class_weight,
                1.0,
                ckpt_cfg.train.ln_head_class_weight,
                ckpt_cfg.train.ln_tail_class_weight,
            ]
            gen = model.inpaint_range_from_features(
                audio_feat=audio_feat,
                cond_vec=cond_vec_t.to(self.device),
                orig_timestamps_ms=orig_ts,
                orig_lane_states=orig_ls,
                inpaint_start_sec=float(start_sec),
                inpaint_end_sec=float(end_sec),
                keycount=keycount,
                timing_points=tps_saved or None,
                snap_divisor=snap_divisor,
                enforce_non_empty=not bool(merged_p.get("allow_empty_veto", False)),
                temperature=temperature,
                time_temperature=time_temperature,
                cfg_scale=cfg_scale,
                style_cfg_scale=eff_style_scale,
                guidance_mode=eff_guidance,
                class_weights=class_weights,
                debias_strength=debias_strength,
                min_event_gap_ms=min_event_gap_ms,
                min_same_lane_gap_ms=min_same_lane_gap_ms,
                anti_bullet_mode=anti_bullet_mode,
                target_is_jack=is_jack_style,
                forbid_triplets=forbid_triplets,
                max_chord_size=max_chord_size,
                forbid_ln=forbid_ln,
                section_cond_vecs=section_cond_vecs,
                constant_bpm=not is_multi,
            )
            infer_sec = time.perf_counter() - t_infer0

        return self._export_and_evaluate(
            job_id=job_id,
            job_dir=job_dir,
            copied_audio=copied_audio,
            audio_filename=audio_filename,
            audio_dur_ms=audio_dur_ms,
            gen=gen,
            keycount=keycount,
            title=title,
            artist=artist,
            ver_label=ver_label,
            export_sv=False,
            strip_model_sv=strip_model_sv,
            run_mma=run_mma,
            ckpt_meta=ckpt_meta,
            ckpt_path=ckpt_path,
            params_saved=merged_p,
            resolved_meta=resolved_meta,
            timing_source="inpaint_preserved_timing",
            feat_cached=feat_cached,
            eff_guidance=eff_guidance,
            rerank_n=1,
            infer_sec=infer_sec,
            t_start=t_start,
            fps=float(ckpt_cfg.protocol.fps),
            progress_cb=progress_cb,
            extra_fields={"parent_job_id": source_job_id, "inpaint_range": [round(float(start_sec), 2), round(float(end_sec), 2)]},
        )
