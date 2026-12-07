"""Layer-B Hard Vetoes, stateless GRPO v4 reward assembly, and startup-verified GrpoRewardEngine.

Zero hot-path gate bypass; zero NPS inputs; zero v4.model / ncps / beat_this imports.
Token-level KL penalty lives strictly in Wave-3 trainer_grpo.py.
"""

from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path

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
from liquid_mania.v4.eval.diagnostics import compute_offline_diagnostics
from liquid_mania.v4.eval.schema import (
    AudioSalience,
    CalibrationConfig,
    EvalChart,
    GrpoRewardOutput,
    OfflineDiagnostics,
)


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

    if getattr(calibration, "reward_version", "v4.0") == "v4.2":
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
) -> GrpoRewardOutput:
    """Single canonical stateless GRPO v4 / v4.2 reward assembly reused by GrpoRewardEngine, Gate & Wave 3."""
    target_sr = resolve_target_sunny_sr(chart, calibration)
    r_craft_f = float(r_craft)
    if not math.isfinite(r_craft_f):
        raise ValueError(f"compute_grpo_reward received non-finite r_craft={r_craft!r}")
    r_craft_c = float(np.clip(r_craft_f, 0.0, 1.0))
    veto_flags = compute_hard_vetoes(diag, chart, calibration, has_active_audio=has_active_audio)
    p_floor = float(sum(veto_flags.values()))

    if getattr(calibration, "reward_version", "v4.0") != "v4.2":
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

    # v4.2 Composite Reward (SPEC-v4_2 §2.2.4, zero NPS inputs!)
    if target_sr is None:
        r_diff_v42 = 1.0
    else:
        r_diff_global = float(math.exp(-abs(float(diag.sunny_sr) - target_sr) / 0.65))
        win_deficit = max(0.0, (target_sr - 1.35) - float(diag.windowed_sr_p10))
        r_diff_win = float(math.exp(-win_deficit / 0.85))
        r_diff_v42 = float(0.65 * r_diff_global + 0.35 * r_diff_win)

    r_energy = float(np.clip(0.5 + 0.5 * float(diag.drum_density_corr), 0.0, 1.0))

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
    ) -> GrpoRewardOutput:
        """Score a generated v4-RC rollout (< 0.4 s cached; osu_text=None -> zero rosu_pp overhead)."""
        if chart.is_generated_v4_rc is not True:
            raise ValueError("GrpoRewardEngine.score_rollout requires chart.is_generated_v4_rc=True")

        sal = salience
        ssm = audio_ssm
        spec = spectral
        if sal is None or ssm is None:
            if spec is None:
                if waveform is None:
                    raise ValueError("score_rollout requires waveform or spectral when salience/audio_ssm is None")
                spec = extract_shared_100hz_features(waveform, sample_rate=sample_rate)
            if sal is None:
                sal = compute_audio_salience(None, sample_rate=sample_rate, spectral=spec)
            if ssm is None:
                ssm = compute_audio_ssm(waveform, chart.beat_grid, sample_rate=sample_rate, spectral=spec)

        diag = compute_offline_diagnostics(
            chart,
            waveform=None,
            sample_rate=sample_rate,
            audio_ssm=ssm,
            salience=sal,
            osu_text=None,
        )

        # Map dan_tier-only prompts to train median sunny_sr before calling CraftCriticV4
        resolved_sr = resolve_target_sunny_sr(chart, self._calibration)
        critic_chart = (
            replace(chart, target_sunny_sr=resolved_sr)
            if (chart.target_sunny_sr is None and resolved_sr is not None)
            else chart
        )
        r_craft = self._critic.score(critic_chart, sal, ssm)
        has_active = bool(np.any(sal.active_mask))
        return compute_grpo_reward(chart, diag, r_craft, self._calibration, has_active_audio=has_active)
