"""Layer-B Hard Vetoes, stateless GRPO v4 reward assembly, and startup-verified GrpoRewardEngine.

Zero hot-path gate bypass; zero NPS inputs; zero v4.model / ncps / beat_this imports.
Token-level KL penalty lives strictly in Wave-3 trainer_grpo.py.
"""

from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path
from typing import Literal

import numpy as np

from liquid_mania.v4.audio_ssm import (
    AudioSSMResult,
    SharedSpectralFeatures,
    compute_audio_ssm,
    extract_shared_100hz_features,
)
from liquid_mania.v4.eval._corpus_io import sha256_file
from liquid_mania.v4.eval.audio_salience import compute_audio_salience
from liquid_mania.v4.eval.critic import CraftCriticV4
from liquid_mania.v4.eval.diagnostics import (
    _call_compute_audio_ssm,
    compute_drums_3band_100hz,
    compute_offline_diagnostics,
)
from liquid_mania.v4.eval.schema import (
    AudioSalience,
    CalibrationConfig,
    EvalChart,
    GrpoRewardOutput,
    OfflineDiagnostics,
)
from liquid_mania.v4.structure import StructureFeatures


def min_soft(a: float, b: float, eps: float = 1e-4) -> float:
    """Smooth differentiable minimum clamped to [0, 1]."""
    aa = float(a)
    bb = float(b)
    return float(np.clip(0.5 * (aa + bb) - 0.5 * math.sqrt((aa - bb) ** 2 + float(eps)), 0.0, 1.0))


def compute_hard_vetoes(
    diag: OfflineDiagnostics,
    chart: EvalChart,
    calibration: CalibrationConfig,
    *,
    has_active_audio: bool = True,
) -> dict[str, float]:
    """Compute bounded hard vetoes (exact 0.0 at == train P99; closes early-<EOS> truncation)."""
    interior_veto = float(
        np.clip((float(diag.max_active_gap_beats) - float(calibration.active_hole_p99_beats)) / 2.0, 0.0, 1.0)
    )
    boundary_veto = float(
        np.clip(
            (float(diag.boundary_uncovered_beats) - float(calibration.boundary_uncovered_p99_beats)) / 4.0,
            0.0,
            1.0,
        )
    )
    if int(diag.note_count) == 0 and has_active_audio:
        veto_active_hole = 1.0
    else:
        veto_active_hole = max(interior_veto, boundary_veto)

    veto_mechanical_loop = float(
        np.clip(
            (float(diag.mechanical_loop_bars) - float(calibration.mechanical_loop_p99_bars)) / 3.0,
            0.0,
            1.0,
        )
    )

    veto_stub_ln = (
        1.0
        if (
            (chart.rc_ln_mode == "pure_rice" and int(diag.ln_count) > 0)
            or (chart.is_generated_v4_rc and int(diag.stub_ln_count) > 0)
        )
        else 0.0
    )

    out: dict[str, float] = {
        "active_hole": float(veto_active_hole),
        "stub_ln": float(veto_stub_ln),
        "mechanical_loop": float(veto_mechanical_loop),
    }

    if getattr(calibration, "reward_version", "v4.0") in ("v4.2", "v4.3", "v4.4"):
        thr75 = max(3, int(calibration.fast_vibro_p99_streak_75))
        thr95 = max(5, int(calibration.fast_vibro_p99_streak_95))
        v75 = (float(int(diag.fast_vibro_max_streak) - thr75)) / 3.0
        v95 = (float(int(diag.fast_jack_95_max_streak) - thr95)) / 4.0
        veto_vibro = float(np.clip(max(v75, v95), 0.0, 1.0))

        tau_4k = max(0.22, float(calibration.drumless_4k_p99))
        veto_drumless_4k = float(np.clip((float(diag.drumless_4k_ratio) - tau_4k) / 0.25, 0.0, 1.0))

        out["fast_vibro"] = veto_vibro
        out["drumless_4k"] = veto_drumless_4k

    return out


def resolve_target_sunny_sr(chart: EvalChart, calibration: CalibrationConfig) -> float | None:
    """Validate dan_tier and resolve target Sunny SR (target_sunny_sr -> dan_median_sunny_sr -> None)."""
    if chart.dan_tier is not None and chart.dan_tier not in calibration.dan_median_sunny_sr:
        raise ValueError(
            f"Unknown dan_tier={chart.dan_tier!r}; not in calibration.dan_median_sunny_sr "
            f"({sorted(calibration.dan_median_sunny_sr.keys())})"
        )
    if chart.target_sunny_sr is not None:
        return float(chart.target_sunny_sr)
    if chart.dan_tier is not None:
        return float(calibration.dan_median_sunny_sr[chart.dan_tier])
    return None


def compute_grpo_reward(
    chart: EvalChart,
    diag: OfflineDiagnostics,
    r_craft: float,
    calibration: CalibrationConfig,
    *,
    has_active_audio: bool = True,
    reward_profile: Literal["v4.3", "v4.3.1", "v4.4"] = "v4.3",
) -> GrpoRewardOutput:
    """Single canonical stateless GRPO v4 / v4.2 / v4.3 / v4.3.1 / v4.4 reward assembly."""
    if reward_profile not in ("v4.3", "v4.3.1", "v4.4"):
        raise ValueError(f"Unsupported reward_profile={reward_profile!r}; expected 'v4.3', 'v4.3.1', or 'v4.4'")
    target_sr = resolve_target_sunny_sr(chart, calibration)
    r_craft_f = float(r_craft)
    if not math.isfinite(r_craft_f):
        raise ValueError(f"compute_grpo_reward received non-finite r_craft={r_craft!r}")
    r_craft_c = float(np.clip(r_craft_f, 0.0, 1.0))
    veto_flags = compute_hard_vetoes(diag, chart, calibration, has_active_audio=has_active_audio)
    p_floor = float(sum(veto_flags.values()))

    rev = str(getattr(calibration, "reward_version", "v4.0"))
    if reward_profile == "v4.3.1" and rev != "v4.3":
        raise ValueError(
            f"reward_profile='v4.3.1' requires calibration.reward_version='v4.3', got {rev!r}"
        )
    if reward_profile == "v4.4" and rev not in ("v4.3", "v4.4"):
        raise ValueError(
            f"reward_profile='v4.4' requires calibration.reward_version in ('v4.3', 'v4.4'), got {rev!r}"
        )
    if rev not in ("v4.2", "v4.3", "v4.4"):
        if target_sr is None:
            r_diff = 1.0
        else:
            r_diff = float(math.exp(-abs(float(diag.sunny_sr) - target_sr) / 0.65))
        r_env = float(min_soft(r_craft_c, r_diff) - p_floor)
        return GrpoRewardOutput(
            r_craft=r_craft_c,
            r_diff=r_diff,
            p_floor=p_floor,
            r_env=r_env,
            veto_flags=veto_flags,
            diagnostics=diag,
        )

    # v4.2 / v4.3 Difficulty & Energy components (zero NPS inputs!)
    if target_sr is None:
        r_diff_v42 = 1.0
    else:
        r_diff_global = float(math.exp(-abs(float(diag.sunny_sr) - target_sr) / 0.65))
        win_deficit = max(0.0, (target_sr - 1.35) - float(diag.windowed_sr_p10))
        r_diff_win = float(math.exp(-win_deficit / 0.85))
        r_diff_v42 = float(0.65 * r_diff_global + 0.35 * r_diff_win)

    r_energy = float(np.clip(0.5 + 0.5 * float(diag.drum_density_corr), 0.0, 1.0))

    if rev == "v4.2":
        r_style = 1.0
        if target_sr is not None and target_sr >= 6.0 and chart.style_tags:
            tags = {str(t).strip().lower() for t in chart.style_tags}
            if "chordjack" in tags and "stream" not in tags:
                jack_ok = float(np.clip(float(diag.consec_jack_ratio) / 0.42, 0.0, 1.0))
                no_light = float(np.clip(1.0 - max(0.0, float(diag.chord_1k_ratio) - 0.45) / 0.35, 0.0, 1.0))
                r_style = float(0.60 * jack_ok + 0.40 * no_light)
            elif "stream" in tags and "chordjack" not in tags:
                low_jack = float(np.clip(1.0 - max(0.0, float(diag.consec_jack_ratio) - 0.20) / 0.35, 0.0, 1.0))
                light_ch = float(
                    np.clip((float(diag.chord_1k_ratio) + float(diag.chord_2k_ratio)) / 0.70, 0.0, 1.0)
                )
                r_style = float(0.50 * low_jack + 0.50 * light_ch)

        r_quality = float(np.clip(0.75 * r_craft_c + 0.15 * r_energy + 0.10 * r_style, 0.0, 1.0))
        r_env = float(min_soft(r_quality, r_diff_v42) - p_floor)
        return GrpoRewardOutput(
            r_craft=r_craft_c,
            r_diff=r_diff_v42,
            p_floor=p_floor,
            r_env=r_env,
            veto_flags=veto_flags,
            diagnostics=diag,
            r_energy=r_energy,
            r_style=r_style,
            r_struct=0.5,
        )

    # v4.3 Section-Aware Hierarchical r_style (acoustic-corroborated active windows + orthogonal +tech) + r_struct
    s_major = chart.style_major
    s_sub = chart.style_subtype
    s_tech = bool(chart.style_tech)
    if s_major is None and s_sub is None and (not s_tech) and chart.style_tags:
        for raw_t in chart.style_tags:
            t_l = str(raw_t).strip().lower()
            if t_l.startswith("major:"):
                s_major = t_l[6:]
            elif t_l.startswith("sub:"):
                s_sub = t_l[4:]
            elif t_l in ("style:tech", "tech"):
                s_tech = True

    use_v44 = reward_profile == "v4.4"
    use_v431 = reward_profile in ("v4.3.1", "v4.4")
    r_diff_eff = r_diff_v42
    if use_v431 and target_sr is not None:
        err = float(diag.sunny_sr) - target_sr
        if err < 0.0:
            under = -err
            scale = 0.45 if s_major == "stream" else 0.52
            severe = float(np.clip((under - 0.60) / 1.80, 0.0, 0.35))
            r_diff_global = float(math.exp(-under / scale) * (1.0 - severe))
        else:
            r_diff_global = float(math.exp(-err / 0.70))
        win_deficit = max(0.0, (target_sr - 1.35) - float(diag.windowed_sr_p10))
        r_diff_win = float(math.exp(-win_deficit / 0.85))
        r_diff_eff = float(0.65 * r_diff_global + 0.35 * r_diff_win)

    a_jack = float(diag.active_consec_jack_ratio)
    a_c1 = float(diag.active_chord_1k_ratio)
    a_c2 = float(diag.active_chord_2k_ratio)
    a_c3p = float(diag.active_chord_3k_plus_ratio)
    a_mj = float(diag.active_fast_minijack_ratio)
    a_lj = float(diag.active_longjack_run_ratio)

    r_pattern = 1.0
    if s_major == "stream":
        low_jack = float(np.clip(1.0 - max(0.0, a_jack - 0.15) / 0.30, 0.0, 1.0))
        c1_denom = 0.55 if use_v431 else 0.72
        high_1k = float(np.clip(a_c1 / c1_denom, 0.0, 1.0))
        if s_sub == "rolls":
            low_mj = float(np.clip(1.0 - max(0.0, a_mj - 0.10) / 0.25, 0.0, 1.0))
            r_pattern = float(0.45 * low_jack + 0.35 * high_1k + 0.20 * low_mj)
        elif s_sub == "minitrills":
            low_jack_mt = float(np.clip(1.0 - max(0.0, a_jack - 0.18) / 0.30, 0.0, 1.0))
            r_pattern = float(0.50 * low_jack_mt + 0.50 * high_1k)
        else:
            r_pattern = float(0.55 * low_jack + 0.45 * high_1k)
    elif s_major == "chordstream":
        low_mod_jack = float(np.clip(1.0 - max(0.0, a_jack - 0.28) / 0.30, 0.0, 1.0))
        if s_sub == "jumpstream":
            js_2k = float(np.clip(a_c2 / 0.28, 0.0, 1.0))
            js_12 = float(np.clip((a_c1 + a_c2) / 0.75, 0.0, 1.0))
            r_pattern = float(0.45 * js_2k + 0.25 * js_12 + 0.30 * low_mod_jack)
        elif s_sub == "handstream":
            hs_23 = float(np.clip((a_c2 + a_c3p) / 0.38, 0.0, 1.0))
            hs_3 = float(np.clip(a_c3p / 0.10, 0.0, 1.0))
            r_pattern = float(0.45 * hs_23 + 0.30 * hs_3 + 0.25 * low_mod_jack)
        elif s_sub == "jumptrill":
            jt_2 = float(np.clip(a_c2 / 0.20, 0.0, 1.0))
            jt_tr = float(np.clip(float(diag.tech_complexity_score) / 0.40, 0.0, 1.0))
            r_pattern = float(0.40 * jt_2 + 0.30 * jt_tr + 0.30 * low_mod_jack)
        else:
            cs_23 = float(np.clip((a_c2 + a_c3p) / 0.30, 0.0, 1.0))
            r_pattern = float(0.55 * cs_23 + 0.45 * low_mod_jack)
    elif s_major == "jacks":
        if s_sub == "minijacks":
            mj_ok = float(np.clip(a_mj / max(float(calibration.train_mj_p25), 0.05), 0.0, 1.0))
            sp_ok = float(np.clip(float(diag.minijack_spacing_ok) / 0.45, 0.0, 1.0))
            r_pattern = float(0.65 * mj_ok + 0.35 * sp_ok)
        elif s_sub == "longjacks":
            lj_ok = float(np.clip(a_lj / max(float(calibration.train_lj_p25), 0.04), 0.0, 1.0))
            jk_ok = float(np.clip(a_jack / 0.32, 0.0, 1.0))
            r_pattern = float(0.70 * lj_ok + 0.30 * jk_ok)
        else:
            # chordjacks or major-only jacks
            jk_ok = float(np.clip(a_jack / 0.38, 0.0, 1.0))
            no_light = float(np.clip(1.0 - max(0.0, a_c1 - 0.45) / 0.35, 0.0, 1.0))
            r_pattern = float(0.60 * jk_ok + 0.40 * no_light)

    if use_v44:
        r_tech = float(np.clip((float(diag.tech_complexity_score) - 0.48) / 0.32, 0.0, 1.0))
    elif use_v431:
        r_tech = float(np.clip((float(diag.tech_complexity_score) - 0.55) / 0.30, 0.0, 1.0))
    else:
        r_tech = float(
            np.clip(float(diag.tech_complexity_score) / max(float(calibration.train_tech_p25), 0.30), 0.0, 1.0)
        )
    if s_major is not None and s_tech:
        if use_v44:
            r_style_base = float(0.55 * r_pattern + 0.45 * r_tech)
        else:
            r_style_base = float(0.70 * r_pattern + 0.30 * r_tech)
    elif s_major is None and s_tech:
        r_style_base = r_tech
    else:
        r_style_base = r_pattern

    has_rest_override = any(
        str(sec.get("mode", "auto")).strip().lower() == "rest" for sec in (chart.section_overrides or ())
    )
    if has_rest_override:
        if s_major is None and not s_tech:
            r_style = float(diag.rest_section_compliance)
        else:
            r_style = float(0.75 * r_style_base + 0.25 * float(diag.rest_section_compliance))
    else:
        r_style = r_style_base

    r_struct = float(
        np.clip(0.55 * float(diag.structure_boundary_alignment) + 0.45 * float(diag.section_consistency), 0.0, 1.0)
    )
    r_ergo_soft = 1.0
    if use_v431:
        # v4.4 Orthogonal Tech exemption: relax OHT/OHJ soft thresholds ONLY when reward_profile=='v4.4' & s_tech==True!
        oht_thr = 0.12 if (use_v44 and s_tech) else 0.04
        ohj_thr = 0.72 if (use_v44 and s_tech) else 0.58
        p_oht = float(np.clip((float(diag.oht_excess_ratio) - oht_thr) / 0.16, 0.0, 1.0))
        p_ohj = (
            float(np.clip((float(diag.ohjump_ratio) - ohj_thr) / 0.28, 0.0, 1.0))
            if (s_major != "jacks" and int(diag.jump_row_count) >= 20)
            else 0.0
        )
        p_anc = float(np.clip((float(diag.fast_gap1_anchor_max_run) - 10.0) / 8.0, 0.0, 1.0))
        r_ergo_soft = float(np.clip(1.0 - (0.40 * p_oht + 0.30 * p_ohj + 0.30 * p_anc), 0.0, 1.0))
        if use_v44:
            subbeat_fid = float(np.clip(float(diag.subbeat_accent_fidelity), 0.0, 1.0))
            motif_cons = float(np.clip(float(diag.beat_gated_motif_consistency), 0.0, 1.0))
            r_energy = float(np.clip(0.55 * r_energy + 0.45 * subbeat_fid, 0.0, 1.0))
            r_struct = float(
                np.clip(
                    0.45 * float(diag.structure_boundary_alignment)
                    + 0.25 * float(diag.section_consistency)
                    + 0.30 * motif_cons,
                    0.0,
                    1.0,
                )
            )
            r_quality = float(
                np.clip(
                    0.56 * r_craft_c + 0.12 * r_energy + 0.16 * r_style + 0.10 * r_struct + 0.06 * r_ergo_soft,
                    0.0,
                    1.0,
                )
            )
        else:
            r_quality = float(
                np.clip(
                    0.60 * r_craft_c + 0.09 * r_energy + 0.17 * r_style + 0.08 * r_struct + 0.06 * r_ergo_soft,
                    0.0,
                    1.0,
                )
            )
    else:
        r_quality = float(
            np.clip(0.65 * r_craft_c + 0.10 * r_energy + 0.17 * r_style + 0.08 * r_struct, 0.0, 1.0)
        )
    r_env = float(min_soft(r_quality, r_diff_eff) - p_floor)

    return GrpoRewardOutput(
        r_craft=r_craft_c,
        r_diff=r_diff_eff,
        p_floor=p_floor,
        r_env=r_env,
        veto_flags=veto_flags,
        diagnostics=diag,
        r_energy=r_energy,
        r_style=r_style,
        r_struct=r_struct,
        r_ergo_soft=r_ergo_soft,
    )


class GrpoRewardEngine:
    """Startup gate-verified GRPO v4 reward engine (zero hot-path bypass)."""

    def __init__(self, critic: CraftCriticV4, calibration: CalibrationConfig) -> None:
        self._critic = critic
        self._calibration = calibration

    @property
    def calibration(self) -> CalibrationConfig:
        """Read-only access to train-calibrated thresholds & Layer-A quantiles for Wave-3 kill-switch."""
        return self._calibration

    @classmethod
    def from_verified_gate(
        cls,
        gate_report_path: Path,
        critic_ckpt_path: Path,
        calibration_path: Path,
        *,
        device: str = "cuda",
    ) -> GrpoRewardEngine:
        """Verify Real-Chart Gate provenance ONCE via raw-file SHA-256 (raises RuntimeError; NO bypass flag)."""
        g_path = Path(gate_report_path)
        c_path = Path(critic_ckpt_path)
        cal_path = Path(calibration_path)

        for label, p in (("gate_report", g_path), ("critic_ckpt", c_path), ("calibration", cal_path)):
            if not p.is_file():
                raise RuntimeError(f"Missing required {label} file: {p}")

        try:
            report = json.loads(g_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise RuntimeError(f"Failed to parse gate report JSON {g_path}: {exc}") from exc

        if not isinstance(report, dict):
            raise RuntimeError(f"Invalid gate report structure in {g_path}")
        if report.get("schema_version") != "v4.0":
            raise RuntimeError(
                f"Gate report schema_version={report.get('schema_version')!r} != 'v4.0' in {g_path}"
            )
        if report.get("gate_passed") is not True:
            raise RuntimeError(
                f"Real-Chart Validation Gate has NOT passed (gate_passed={report.get('gate_passed')!r}) in {g_path}"
            )

        actual_ckpt_sha = sha256_file(c_path)
        expected_ckpt_sha = report.get("critic_ckpt_sha256")
        if actual_ckpt_sha != expected_ckpt_sha:
            raise RuntimeError(
                f"Critic checkpoint SHA-256 mismatch: expected {expected_ckpt_sha!r}, got {actual_ckpt_sha!r}"
            )

        actual_cal_sha = sha256_file(cal_path)
        expected_cal_sha = report.get("calibration_config_sha256")
        if actual_cal_sha != expected_cal_sha:
            raise RuntimeError(
                f"CalibrationConfig SHA-256 mismatch: expected {expected_cal_sha!r}, got {actual_cal_sha!r}"
            )

        try:
            calibration = CalibrationConfig.from_json(cal_path)
            critic = CraftCriticV4.from_checkpoint(c_path, device=device, weights_only=True)
        except Exception as exc:
            raise RuntimeError(f"Failed to load verified gate artifacts: {exc}") from exc

        return cls(critic=critic, calibration=calibration)

    def score_rollout(
        self,
        chart: EvalChart,
        waveform: np.ndarray | None = None,
        sample_rate: int = 48000,
        *,
        spectral: SharedSpectralFeatures | None = None,
        audio_ssm: AudioSSMResult | None = None,
        salience: AudioSalience | None = None,
        structure: StructureFeatures | None = None,
        drums_3band_100hz: np.ndarray | None = None,
        matched_prior_beat_sim: np.ndarray | None = None,
        reward_profile: Literal["v4.3", "v4.3.1", "v4.4"] = "v4.3",
    ) -> GrpoRewardOutput:
        """Score a generated v4-RC rollout (< 0.4 s cached; osu_text=None -> zero rosu_pp overhead)."""
        if chart.is_generated_v4_rc is not True:
            raise ValueError("GrpoRewardEngine.score_rollout requires chart.is_generated_v4_rc=True")

        sal = salience
        ssm = audio_ssm
        spec = spectral
        drums_wav_auto: np.ndarray | None = None
        mix_wav = waveform
        if waveform is not None:
            raw_w = np.asarray(waveform, dtype=np.float32)
            if raw_w.ndim == 2 and raw_w.shape[0] >= 2:
                mix_wav = raw_w[0]
                drums_wav_auto = raw_w[1]

        if sal is None or ssm is None:
            if spec is None:
                if mix_wav is None:
                    raise ValueError("score_rollout requires waveform or spectral when salience/audio_ssm is None")
                spec = extract_shared_100hz_features(mix_wav, sample_rate=sample_rate)
            if sal is None:
                sal = compute_audio_salience(
                    waveform if drums_wav_auto is not None else None, sample_rate=sample_rate, spectral=spec
                )
            if ssm is None:
                ssm = _call_compute_audio_ssm(
                    mix_wav,
                    chart.beat_grid,
                    sample_rate=sample_rate,
                    spectral=spec,
                    structure=structure,
                    drums_waveform=drums_wav_auto,
                )

        eff_drums_3b = drums_3band_100hz
        if eff_drums_3b is None and sal.drums_3band_100hz is not None:
            eff_drums_3b = sal.drums_3band_100hz
        elif eff_drums_3b is None and drums_wav_auto is not None and sal.times_ms.size > 0:
            eff_drums_3b = compute_drums_3band_100hz(
                drums_wav_auto, sample_rate=sample_rate, n_frames=int(sal.times_ms.size)
            )

        diag = compute_offline_diagnostics(
            chart,
            waveform=None,
            sample_rate=sample_rate,
            audio_ssm=ssm,
            salience=sal,
            structure=structure,
            osu_text=None,
            drums_3band_100hz=eff_drums_3b,
            matched_prior_beat_sim=matched_prior_beat_sim,
        )

        # Map dan_tier-only prompts to train median sunny_sr before calling CraftCriticV4
        resolved_sr = resolve_target_sunny_sr(chart, self._calibration)
        critic_chart = (
            replace(chart, target_sunny_sr=resolved_sr)
            if (chart.target_sunny_sr is None and resolved_sr is not None)
            else chart
        )
        r_craft = self._critic.score(
            critic_chart,
            sal,
            ssm,
            structure=structure,
            drums_3band_100hz=eff_drums_3b,
            matched_prior_beat_sim=matched_prior_beat_sim,
        )
        has_active = bool(np.any(sal.active_mask))
        return compute_grpo_reward(
            chart,
            diag,
            r_craft,
            self._calibration,
            has_active_audio=has_active,
            reward_profile=reward_profile,
        )
