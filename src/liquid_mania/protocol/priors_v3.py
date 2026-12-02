"""Empirical Protocol v3 priors, contradiction guard, relative Sunny axes, and 3D section compiler.

All regressions and median priors are calibrated directly on the final zero-leak 9,231-chart
Liquid-Mania v3 corpus (RC=6,774 / HB=2,149 / LN=308; 0% Vibro; native 1.0x LN 1-16.5).
"""

from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

from .events import build_condition_vector_v3
from .schema import COND_DIM_V3, MODE_TAG_V3_NAMES, SKILL_10D_NAMES, STEM_FOCUS_NAMES, SUBTYPE_20D_NAMES

# Exact dataset coverage summary for the final zero-leak, Vibro-free, rate-deduped v3 corpus
V3_DATASET_COVERAGE_SUMMARY: dict[str, Any] = {
    "packed_songs": 7820,
    "packed_charts": 9231,
    "sharded_total": 9231,
    "sharded_train": 8769,
    "sharded_val": 462,
    "tiers": {"core": 4389, "extended": 4842},
    "star_rating": {
        "min": 1.84,
        "p5": 2.95,
        "p25": 4.42,
        "p50": 5.68,
        "p75": 6.95,
        "p95": 8.65,
        "max": 10.97,
        "histogram": [
            {"bucket": "2-3*", "count": 387},
            {"bucket": "3-4*", "count": 946},
            {"bucket": "4-5*", "count": 1806},
            {"bucket": "5-6*", "count": 2105},
            {"bucket": "6-7*", "count": 1773},
            {"bucket": "7-8*", "count": 1127},
            {"bucket": "8-9*", "count": 767},
            {"bucket": "9-10*", "count": 260},
            {"bucket": "10+*", "count": 16},
        ],
    },
    "sunny_sr": {"min": 1.44, "p50": 6.53, "max": 11.69},
    "mode_tags": {"RC": 6774, "HB": 2149, "LN": 308},
    "ln_ratio": {"min": 0.0, "p50": 0.02, "p75": 0.25, "p95": 0.85, "max": 1.0},
    "dan_rc": {"n": 9221, "min": 0.0, "p5": 2.6, "p50": 10.8, "p95": 16.4, "max": 17.8},
    "dan_ln": {"n": 2457, "p5": 4.7, "p50": 8.2, "p95": 14.0, "max": 16.8},
    "bpm": {"min": 60.0, "p5": 127.0, "p50": 182.0, "p95": 286.0, "max": 400.0},
    "duration_sec": {
        "train_max_frames": 36000,
        "train_max_events": 7500,
    },
    "notes": [
        "纯净零泄漏 v3 数据集：9,231 张唯一 4K 谱面（Train 8,769 / Val 462 = 5.0%，Song-Cluster 0.0% 泄漏，0% Vibro，已清除 3,104 张倍速克隆）。",
        "v3 训练目标采样：RC 45%（Reform 2~Theta- 倒U）: HB 45%（重点强化 LN 10~13 占 38%）: LN 10%（原生 1.0× 1~16.5，LN 10~13 占 35%）。",
        "完整全曲上下文：360 秒（36,000 帧）与 7,500 事件上限，覆盖超长 Ranked 混条/长条曲，零中途截断。",
        "支持 4 轨采音重心控制（Drums / Bass / Vocals / Other）、3D 分段动态调制与因果区间局部重绘。",
    ],
}

# Mode-specific regressions fitted on the exact 9,231-chart v3 corpus
MODE_PRIORS_V3: dict[str, dict[str, Any]] = {
    "RC": {
        "sunny_to_osu": (0.8268, 0.3428),
        "osu_to_sunny": (1.1051, 0.2126),
        "sunny_to_nps": (2.8448, -0.6544),
        "rc_dan_to_sunny": (0.4233, 2.1916),
        "rc_dan_to_osu": (0.3481, 2.1751),
        "ln_dan_to_sunny": (0.4233, 2.1916),
        "ln_dan_to_osu": (0.3481, 2.1751),
        "ln_ratio_p50": 0.008,
        "hb_row_ratio_p50": 0.002,
        "chord_density_p50": 0.229,
        "sunny_sr_p50": 6.82,
        # [log1p(J), log1p(X), log1p(P), A, log1p(R), T, D/10]
        "sunny_7d_p50": [3.531, 2.412, 3.236, 0.915, 0.342, 0.282, 0.682],
        "sunny_7d_p10": [2.891, 1.860, 2.848, 0.804, 0.000, 0.250, 0.432],
        "sunny_7d_p90": [4.055, 2.816, 3.574, 0.990, 1.359, 0.303, 0.941],
    },
    "HB": {
        "sunny_to_osu": (1.0659, -0.9913),
        "osu_to_sunny": (0.8618, 1.3102),
        "sunny_to_nps": (2.4844, -1.2352),
        "rc_dan_to_sunny": (0.3698, 2.8881),
        "rc_dan_to_osu": (0.3974, 2.0629),
        "ln_dan_to_sunny": (0.4336, 2.0615),
        "ln_dan_to_osu": (0.4693, 1.1476),
        "ln_ratio_p50": 0.391,
        "hb_row_ratio_p50": 0.103,
        "chord_density_p50": 0.158,
        "sunny_sr_p50": 5.71,
        "sunny_7d_p50": [3.043, 2.037, 3.174, 0.981, 1.618, 0.245, 0.571],
        "sunny_7d_p10": [2.134, 1.165, 2.636, 0.935, 1.479, 0.169, 0.340],
        "sunny_7d_p90": [3.459, 2.393, 3.389, 1.000, 1.743, 0.276, 0.754],
    },
    "LN": {
        "sunny_to_osu": (1.3037, -2.7542),
        "osu_to_sunny": (0.6822, 2.6004),
        "sunny_to_nps": (3.6571, -10.1958),
        "rc_dan_to_sunny": (0.3521, 3.1080),
        "rc_dan_to_osu": (0.4595, 1.2929),
        "ln_dan_to_sunny": (0.3498, 3.0124),
        "ln_dan_to_osu": (0.4542, 1.1919),
        "ln_ratio_p50": 0.962,
        "hb_row_ratio_p50": 0.011,
        "chord_density_p50": 0.173,
        "sunny_sr_p50": 6.50,
        "sunny_7d_p50": [3.084, 2.078, 3.310, 0.979, 1.674, 0.224, 0.650],
        "sunny_7d_p10": [2.287, 1.235, 3.191, 0.922, 1.449, 0.107, 0.488],
        "sunny_7d_p90": [3.465, 2.409, 3.469, 1.000, 1.785, 0.252, 0.806],
    },
}

_LN_ONLY_SKILLS = {"ln_release", "ln_wall", "ln_inverse"}
_HB_SKILLS = {"hb_coordination", "hb_wildcard", "hb_density"}
_RC_SKILLS = {"rc_jack", "rc_tech", "rc_speed", "rc_stamina"}
_HEAVY_CHORD_PATS = {"chordjacks", "handstream", "quadstream", "gluts", "hb_density", "ln_wall"}
_LIGHT_STREAM_PATS = {"trills", "minitrills", "rolls", "split trill", "rc_speed"}


def _clamp(val: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, val)))


def infer_effective_mode(
    mode_tag: str | None = None,
    ln_ratio: float | None = None,
    rc_dan: float | None = None,
    ln_dan: float | None = None,
    skill_10d: Mapping[str, float] | None = None,
) -> str:
    """Resolve effective 4K mode in {'RC', 'HB', 'LN'} from available cues."""
    if mode_tag:
        mt = mode_tag.strip().upper()
        if mt == "MIX":
            return "HB"
        if mt in MODE_TAG_V3_NAMES:
            return mt
    if ln_ratio is not None:
        if ln_ratio <= 0.15:
            return "RC"
        if ln_ratio >= 0.90:
            return "LN"
        return "HB"
    if ln_dan is not None and rc_dan is None:
        if skill_10d and any(float(skill_10d.get(k, 0.0)) > 0.35 for k in ("ln_wall", "ln_inverse")):
            return "LN"
        return "HB"
    if skill_10d:
        ln_w = sum(float(skill_10d.get(k, 0.0)) for k in _LN_ONLY_SKILLS)
        hb_w = sum(float(skill_10d.get(k, 0.0)) for k in _HB_SKILLS)
        rc_w = sum(float(skill_10d.get(k, 0.0)) for k in _RC_SKILLS)
        if ln_w > max(hb_w, rc_w) and ln_w >= 0.6:
            return "LN"
        if (hb_w + ln_w) > rc_w and (hb_w + ln_w) >= 0.45:
            return "HB"
    return "RC"


def estimate_sr_pair(
    mode: str,
    *,
    star_rating: float | None = None,
    sr_scale: str = "sunny",
    rc_dan: float | None = None,
    ln_dan: float | None = None,
) -> tuple[float | None, float | None, float]:
    """Return `(osu_sr_cond, sunny_sr_cond, baseline_sunny_sr)` with empirical cross-scale conversion.

    Ensures `osu_sr` and `sunny_sr` stay physically consistent instead of naively setting them equal,
    and fills matched SR priors when only RC Dan or LN Dan is specified (avoiding OOD `has_sr=0`).
    """
    mp = MODE_PRIORS_V3.get(mode, MODE_PRIORS_V3["RC"])
    scale = (sr_scale or "sunny").strip().lower()

    if star_rating is not None and math.isfinite(float(star_rating)):
        sr_v = float(star_rating)
        if scale == "osu":
            a, b = mp["osu_to_sunny"]
            osu_v = _clamp(sr_v, 1.0, 12.5)
            sun_v = _clamp(a * osu_v + b, 1.2, 13.0)
        else:
            a, b = mp["sunny_to_osu"]
            sun_v = _clamp(sr_v, 1.2, 13.0)
            osu_v = _clamp(a * sun_v + b, 1.0, 12.5)
        return round(osu_v, 3), round(sun_v, 3), round(sun_v, 3)

    # Dan-only input: estimate consistent (osu_sr, sunny_sr) so difficulty block stays in-distribution
    if mode in ("HB", "LN") and ln_dan is not None and math.isfinite(float(ln_dan)):
        as_, bs = mp["ln_dan_to_sunny"]
        ao, bo = mp["ln_dan_to_osu"]
        sun_v = _clamp(as_ * float(ln_dan) + bs, 1.5, 12.5)
        osu_v = _clamp(ao * float(ln_dan) + bo, 1.2, 12.0)
        return round(osu_v, 3), round(sun_v, 3), round(sun_v, 3)

    if rc_dan is not None and math.isfinite(float(rc_dan)):
        as_, bs = mp["rc_dan_to_sunny"]
        ao, bo = mp["rc_dan_to_osu"]
        sun_v = _clamp(as_ * float(rc_dan) + bs, 1.5, 12.5)
        osu_v = _clamp(ao * float(rc_dan) + bo, 1.2, 12.0)
        return round(osu_v, 3), round(sun_v, 3), round(sun_v, 3)

    return None, None, float(mp["sunny_sr_p50"])


def estimate_expected_nps(mode: str, sunny_sr: float) -> float:
    mp = MODE_PRIORS_V3.get(mode, MODE_PRIORS_V3["RC"])
    a, b = mp["sunny_to_nps"]
    return _clamp(a * float(sunny_sr) + b, 3.0, 42.0)


def estimate_expected_chord_density(
    mode: str,
    skill_10d: Mapping[str, float] | None = None,
    sub_20d: Mapping[str, float] | None = None,
) -> float:
    mp = MODE_PRIORS_V3.get(mode, MODE_PRIORS_V3["RC"])
    base = float(mp["chord_density_p50"])
    active = set()
    for d in (skill_10d, sub_20d):
        if d:
            for k, v in d.items():
                if float(v or 0.0) > 0.2:
                    active.add(k.strip().lower())
    if active & _HEAVY_CHORD_PATS:
        base = min(0.55, base + 0.12)
    elif active & _LIGHT_STREAM_PATS:
        base = max(0.06, base - 0.09)
    return round(base, 3)


def resolve_sunny_7d(
    mode: str,
    expected_sunny_sr: float,
    *,
    sunny_rel: Mapping[str, float] | None = None,
    sunny_axes_raw: Mapping[str, float] | None = None,
) -> list[float] | None:
    """Resolve 7D Sunny Rebirth vector `[log1pJ, log1pX, log1pP, A, log1pR, T, D/10]`.

    Prefers intuitive relative nudges `sunny_rel` in `[-1.0, +1.0]` anchored to the
    empirical `(mode, expected_sunny_sr)` baseline; falls back to legacy raw `sunny_axes_raw`.
    """
    mp = MODE_PRIORS_V3.get(mode, MODE_PRIORS_V3["RC"])
    if sunny_rel:
        has_nonzero = any(abs(float(sunny_rel.get(k, 0.0) or 0.0)) > 1e-3 for k in ("J", "X", "P", "A", "R"))
        if not has_nonzero:
            return None
        p50 = list(mp["sunny_7d_p50"])
        p10 = list(mp["sunny_7d_p10"])
        p90 = list(mp["sunny_7d_p90"])
        # Shift difficulty-coupled axes smoothly with expected_sunny_sr relative to mode median
        sr_ratio = _clamp((expected_sunny_sr - float(mp["sunny_sr_p50"])) / 4.0, -1.0, 1.0)
        base = list(p50)
        for idx in (0, 1, 2):  # log1p(J), log1p(X), log1p(P)
            span = max(0.2, (p90[idx] - p10[idx]) * 0.5)
            base[idx] = _clamp(p50[idx] + 0.55 * sr_ratio * span, p10[idx] - 0.3, p90[idx] + 0.4)
        base[6] = _clamp(expected_sunny_sr / 10.0, 0.15, 1.35)

        key_to_idx = {"J": 0, "X": 1, "P": 2, "A": 3, "R": 4}
        for key, idx in key_to_idx.items():
            delta = _clamp(float(sunny_rel.get(key, 0.0) or 0.0), -1.0, 1.0)
            span = max(0.05, (p90[idx] - p10[idx]) * 0.55)
            if key == "A":
                # Positive "more technical / awkward" raises A_bar toward 1.0 in Sunny Rebirth physics
                # (uniform chordstream ~0.75-0.85; irregular tech ~0.95-1.00, r=+0.874 with rc_tech)
                base[idx] = _clamp(base[idx] + delta * span, 0.72, 1.0)
            else:
                base[idx] = _clamp(base[idx] + delta * span, max(0.0, p10[idx] - 0.35), p90[idx] + 0.45)
        return [round(float(x), 4) for x in base]

    if sunny_axes_raw:
        j_v = float(sunny_axes_raw.get("J", 20.0))
        x_v = float(sunny_axes_raw.get("X", 6.5))
        p_v = float(sunny_axes_raw.get("P", 20.0))
        a_v = float(sunny_axes_raw.get("A", 0.96))
        r_v = float(sunny_axes_raw.get("R", 2.0))
        t_v = float(sunny_axes_raw.get("T", mp["sunny_7d_p50"][5]))
        d_v = float(sunny_axes_raw.get("D", expected_sunny_sr))
        return [
            math.log1p(max(0.0, j_v)),
            math.log1p(max(0.0, x_v)),
            math.log1p(max(0.0, p_v)),
            _clamp(a_v, 0.70, 1.0),
            math.log1p(max(0.0, r_v)),
            _clamp(t_v, 0.05, 0.60),
            _clamp(d_v / 10.0, 0.1, 1.5),
        ]
    return None


def validate_v3_controls(
    *,
    star_rating: float | None = None,
    sr_scale: str = "sunny",
    rc_dan: float | None = None,
    ln_dan: float | None = None,
    mode_tag: str | None = None,
    ln_ratio: float | None = None,
    nps: float | None = None,
    skill_10d: Mapping[str, float] | None = None,
) -> list[dict[str, str]]:
    """Detect OOD parameter contradictions before generation and return actionable Chinese warnings."""
    warns: list[dict[str, str]] = []
    mode_up = (mode_tag or "").strip().upper()
    if mode_up == "MIX":
        mode_up = "HB"
    eff_mode = infer_effective_mode(mode_up or None, ln_ratio, rc_dan, ln_dan, skill_10d)

    if mode_up == "RC":
        if ln_dan is not None:
            warns.append({
                "level": "warn",
                "code": "rc_with_ln_dan",
                "message": f"当前模式为 RC（纯单），但同时指定了 LN 段位 ({ln_dan})，两者在训练分布中互斥。",
                "suggestion": "如需混条/长条请将模式切为 HB 或 LN；纯单请清空 LN 段位。",
            })
        if ln_ratio is not None and ln_ratio > 0.18:
            warns.append({
                "level": "warn",
                "code": "rc_with_high_ln_ratio",
                "message": f"模式为 RC（纯单），但 LN 占比设为 {ln_ratio:.0%}（>15% 已属 HB 混条范畴）。",
                "suggestion": "建议将模式改为 HB 或降低 LN 占比至 ≤10%。",
            })
        if skill_10d and any(float(skill_10d.get(k, 0.0)) > 0.25 for k in _LN_ONLY_SKILLS):
            warns.append({
                "level": "warn",
                "code": "rc_with_ln_skill",
                "message": "模式为 RC（纯单），但选中了 LN 专属键型（Release / Wall / Inverse）。",
                "suggestion": "建议切换至 HB 或 LN 模式，或移除 LN 键型芯片。",
            })
    elif mode_up == "LN":
        if ln_ratio is not None and ln_ratio < 0.70:
            warns.append({
                "level": "warn",
                "code": "ln_with_low_ln_ratio",
                "message": f"模式为 LN（全长条），但 LN 占比仅设 {ln_ratio:.0%}（全长条通常 ≥90%）。",
                "suggestion": "建议将模式改为 HB（混条），或把 LN 占比调高至 0.90~0.98。",
            })
    elif mode_up == "HB" and ln_ratio is not None and (ln_ratio <= 0.10 or ln_ratio >= 0.93):
        warns.append({
            "level": "warn",
            "code": "hb_extreme_ln_ratio",
            "message": f"模式为 HB（混条），但 LN 占比设为极端值 {ln_ratio:.0%}。",
            "suggestion": "HB 混条最佳区间为 20%~75%，极端值建议直接切为 RC 或 LN。",
        })

    if ln_dan is not None and ln_dan > 16.5:
        warns.append({
            "level": "warn",
            "code": "ln_dan_above_native_cap",
            "message": f"LN 段位 {ln_dan} 超过原速 1.0× 人类上限（16.5，更高通常仅在 1.5× DT 倍速刷分时出现）。",
            "suggestion": "建议控制在 1.0 ~ 16.5 原速区间（HB 主力甜蜜区 10 ~ 13）。",
        })

    # Star rating vs Dan consistency check
    if star_rating is not None:
        _, sun_from_sr, _ = estimate_sr_pair(eff_mode, star_rating=star_rating, sr_scale=sr_scale)
        if rc_dan is not None and eff_mode == "RC":
            _, sun_from_dan, _ = estimate_sr_pair("RC", rc_dan=rc_dan)
            if sun_from_sr is not None and sun_from_dan is not None and abs(sun_from_sr - sun_from_dan) > 2.2:
                warns.append({
                    "level": "warn",
                    "code": "sr_rc_dan_mismatch",
                    "message": f"星数（换算 Sunny {sun_from_sr:.1f}*）与 RC 段位 {rc_dan}（典型 Sunny ~{sun_from_dan:.1f}*）跨度过大。",
                    "suggestion": "建议只锁定一个主难度标尺（星数或段位），留空另一个由系统自动换算。",
                })
        if ln_dan is not None and eff_mode in ("HB", "LN"):
            _, sun_from_dan, _ = estimate_sr_pair(eff_mode, ln_dan=ln_dan)
            if sun_from_sr is not None and sun_from_dan is not None and abs(sun_from_sr - sun_from_dan) > 2.2:
                warns.append({
                    "level": "warn",
                    "code": "sr_ln_dan_mismatch",
                    "message": f"星数（换算 Sunny {sun_from_sr:.1f}*）与 LN 段位 {ln_dan}（典型 Sunny ~{sun_from_dan:.1f}*）跨度过大。",
                    "suggestion": "建议只填星数或只填 LN 段位，避免模型条件打架。",
                })

    # NPS vs Star Rating consistency check
    if nps is not None and (star_rating is not None or rc_dan is not None or ln_dan is not None):
        _, _, exp_sun = estimate_sr_pair(eff_mode, star_rating=star_rating, sr_scale=sr_scale, rc_dan=rc_dan, ln_dan=ln_dan)
        exp_nps = estimate_expected_nps(eff_mode, exp_sun)
        if abs(nps - exp_nps) / max(4.0, exp_nps) > 0.48:
            warns.append({
                "level": "warn",
                "code": "nps_sr_mismatch",
                "message": f"目标 NPS ({nps:.1f}) 与当前难度预期 ({exp_nps:.1f} NPS) 偏离超过 45%。",
                "suggestion": "建议留空 NPS 让模型随音乐和难度自动呼吸，或同步调整星数/段位。",
            })

    return warns


def resolve_v3_condition(
    *,
    keycount: int = 4,
    star_rating: float | None = None,
    sr_scale: str = "sunny",
    rc_dan: float | None = None,
    ln_dan: float | None = None,
    local_diff_delta: float = 0.0,
    ln_ratio: float | None = None,
    hb_row_ratio: float | None = None,
    mode_tag: str | None = None,
    skill_10d: Mapping[str, float] | None = None,
    sub_20d: Mapping[str, float] | None = None,
    sunny_rel: Mapping[str, float] | None = None,
    sunny_axes_raw: Mapping[str, float] | None = None,
    nps: float | None = None,
    chord_density: float | None = None,
    sv_mode: str | None = None,
    tournament: bool = False,
    ln_practice: bool = False,
    is_multi_bpm: bool = False,
    quality_score: float = 0.84,
    is_core: bool = True,
    hand_bal_target: float = 0.004,
    pr_polarity: float = 1.0,
    stem_focus: Mapping[str, float] | Sequence[float] | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Build an in-distribution, zero-pollution 74-dim v3 condition vector + resolved metadata."""
    eff_mode = infer_effective_mode(mode_tag, ln_ratio, rc_dan, ln_dan, skill_10d)
    mp = MODE_PRIORS_V3[eff_mode]

    osu_sr_v, sunny_sr_v, expected_sunny_sr = estimate_sr_pair(
        eff_mode,
        star_rating=star_rating,
        sr_scale=sr_scale,
        rc_dan=rc_dan,
        ln_dan=ln_dan,
    )

    # Zero-pollution mode_ln completion
    mode_specified = bool(mode_tag is not None or ln_ratio is not None)
    eff_ln_ratio: float | None = ln_ratio
    eff_hb_row_ratio: float | None = hb_row_ratio
    if mode_specified:
        if eff_ln_ratio is None:
            eff_ln_ratio = float(mp["ln_ratio_p50"])
        if eff_hb_row_ratio is None:
            if eff_mode == "RC":
                eff_hb_row_ratio = float(mp["hb_row_ratio_p50"])
            elif eff_mode == "LN":
                eff_hb_row_ratio = float(mp["hb_row_ratio_p50"])
            else:
                eff_hb_row_ratio = round(max(0.06, min(0.30, 0.35 * min(eff_ln_ratio, 1.0 - eff_ln_ratio) + 0.04)), 4)

    # Zero-pollution density completion
    eff_nps = nps
    eff_cd = chord_density
    if eff_nps is not None and eff_cd is None:
        eff_cd = estimate_expected_chord_density(eff_mode, skill_10d, sub_20d)
    elif eff_cd is not None and eff_nps is None:
        eff_nps = round(estimate_expected_nps(eff_mode, expected_sunny_sr), 2)

    # Relative Sunny 5-axis (or legacy raw axes)
    sunny_7d = resolve_sunny_7d(
        eff_mode,
        expected_sunny_sr,
        sunny_rel=sunny_rel,
        sunny_axes_raw=sunny_axes_raw,
    )

    # Only assert trait flag when user explicitly asks for a trait or multi-bpm is detected
    has_trait = bool(tournament or ln_practice or is_multi_bpm)

    vec = build_condition_vector_v3(
        keycount=keycount,
        osu_sr=osu_sr_v,
        sunny_sr=sunny_sr_v,
        rc_dan=rc_dan,
        ln_dan=ln_dan,
        local_diff_delta=local_diff_delta,
        ln_ratio=eff_ln_ratio if mode_specified else None,
        hb_row_ratio=eff_hb_row_ratio if mode_specified else None,
        mode_tag=eff_mode if mode_specified else None,
        skill_10d=skill_10d,
        sub_20d=sub_20d,
        sunny_phys_7d=sunny_7d,
        nps=eff_nps,
        chord_density=eff_cd,
        sv_mode=sv_mode,
        tournament=tournament,
        ln_practice=ln_practice,
        is_multi_bpm=is_multi_bpm,
        has_trait=has_trait,
        quality_score=quality_score,
        is_core=is_core,
        hand_bal_target=hand_bal_target,
        pr_polarity=pr_polarity,
        stem_focus=stem_focus,
    )

    warnings = validate_v3_controls(
        star_rating=star_rating,
        sr_scale=sr_scale,
        rc_dan=rc_dan,
        ln_dan=ln_dan,
        mode_tag=mode_tag,
        ln_ratio=ln_ratio,
        nps=nps,
        skill_10d=skill_10d,
    )

    resolved_meta = {
        "effective_mode": eff_mode,
        "osu_sr": osu_sr_v,
        "sunny_sr": sunny_sr_v,
        "expected_sunny_sr": expected_sunny_sr,
        "ln_ratio": eff_ln_ratio,
        "hb_row_ratio": eff_hb_row_ratio,
        "nps": eff_nps,
        "chord_density": eff_cd,
        "warnings": warnings,
    }
    return vec, resolved_meta


def compile_section_cond_sequence(
    base_cond: torch.Tensor,
    duration_sec: float,
    sections: Sequence[tuple[float, float, torch.Tensor]],
    *,
    window_sec: float = 2.0,
    crossfade_windows: int = 1,
) -> torch.Tensor:
    """Render global + per-section conditions into a smooth `(S, cond_dim)` trajectory.

    Matches training's 2-second sidecar grid so Encoder, Stage A, Decoder, and anticipatory
    `cond(t+2b, t+4b)` lookahead ALL receive coherent time-varying conditions simultaneously.
    """
    dim = int(base_cond.shape[-1])
    base = base_cond.detach().float().view(dim)
    s_len = max(2, int(math.ceil(max(window_sec, float(duration_sec)) / float(window_sec))))
    seq = base.unsqueeze(0).expand(s_len, dim).clone()

    for t0, t1, s_vec in sections:
        if t1 <= t0:
            continue
        sv = s_vec.detach().float().view(dim)
        i0 = max(0, int(math.floor(float(t0) / float(window_sec))))
        i1 = min(s_len, int(math.ceil(float(t1) / float(window_sec))))
        if i1 > i0:
            seq[i0:i1] = sv

    # Compute local_diff_delta [dim 7] relative to global song sunny_sr [dim 1] for v3
    if dim >= COND_DIM_V3:
        base_sun = float(base[1].item()) * 10.0
        has_base = float(base[2].item()) > 0.5
        if has_base:
            sec_sun = seq[:, 1] * 10.0
            has_sec = seq[:, 2] > 0.5
            delta = torch.where(has_sec, ((sec_sun - base_sun) / 3.0).clamp(-1.0, 1.0), seq[:, 7])
            seq[:, 7] = delta

    # Smooth 1-window crossfade on continuous channels while preserving crisp presence flags
    # and preventing zero-dilution across inactive->active group boundaries.
    if crossfade_windows >= 1 and s_len >= 3:
        k = 2 * int(crossfade_windows) + 1
        pad = k // 2

        def _pool_1d(x: torch.Tensor) -> torch.Tensor:
            if x.ndim == 1:
                return torch.nn.functional.avg_pool1d(
                    torch.nn.functional.pad(x.view(1, 1, -1), (pad, pad), mode="replicate"),
                    kernel_size=k,
                    stride=1,
                ).view(-1)
            return torch.nn.functional.avg_pool1d(
                torch.nn.functional.pad(x.T.unsqueeze(0), (pad, pad), mode="replicate"),
                kernel_size=k,
                stride=1,
            ).squeeze(0).T

        smoothed = _pool_1d(seq)
        if dim >= COND_DIM_V3:
            out = smoothed.clone()
            # Flag-masked smoothing per presence-gated group: crossfade active<->active smoothly,
            # never dilute active values with 0.0 from adjacent inactive sections, and keep inactive = 0.0.
            gated_groups: tuple[tuple[tuple[int, int], int], ...] = (
                ((0, 2), 2),    # osu_sr, sunny_sr | has_sr
                ((3, 4), 4),    # rc_dan | has_rc_dan
                ((5, 6), 6),    # ln_dan | has_ln_dan
                ((8, 13), 13),  # mode_ln | has_mode
                ((14, 24), 24), # skill_10d | has_skill
                ((25, 45), 45), # sub_20d | has_sub
                ((46, 53), 53), # sunny_phys | has_sunny
                ((54, 56), 56), # density | has_density
                ((57, 60), 60), # sv | has_sv
                ((61, 64), 64), # trait | has_trait
                ((65, 68), 69), # quality_score, is_core, hand_bal | has_quality
            )
            for (lo, hi), fi in gated_groups:
                mask = (seq[:, fi] > 0.5).float()  # (S,)
                denom = _pool_1d(mask).clamp(min=1e-6).unsqueeze(-1)  # (S, 1)
                num = _pool_1d(seq[:, lo:hi] * mask.unsqueeze(-1))    # (S, C)
                masked_avg = num / denom
                out[:, lo:hi] = torch.where(mask.unsqueeze(-1) > 0.5, masked_avg, torch.zeros_like(masked_avg))
                out[:, fi] = mask

            # Keep binary is_core crisp when quality group is active
            out[:, 66] = ((seq[:, 66] > 0.5) & (seq[:, 69] > 0.5)).float()
            # Keep pr_polarity crisp (+1 or -1)
            out[:, 68] = torch.where(seq[:, 68] >= 0.0, torch.ones_like(seq[:, 68]), -torch.ones_like(seq[:, 68]))
            # Flag-masked smoothing for stem_focus simplex [70:74] (all-0 = auto, sum=1 = guided)
            sf_raw = seq[:, 70:74].clamp(min=0.0)
            sf_active = (sf_raw.sum(dim=-1) > 1e-4).float()
            sf_denom = _pool_1d(sf_active).clamp(min=1e-6).unsqueeze(-1)
            sf_avg = (_pool_1d(sf_raw * sf_active.unsqueeze(-1)) / sf_denom).clamp(min=0.0)
            sf_sum = sf_avg.sum(dim=-1, keepdim=True)
            sf_norm = sf_avg / sf_sum.clamp(min=1e-6)
            out[:, 70:74] = torch.where(
                (sf_active.unsqueeze(-1) > 0.5) & (sf_sum > 1e-4),
                sf_norm,
                torch.zeros_like(sf_norm),
            )
            return out
        return smoothed
    return seq
