"""TDD Unit, Parity, Freeze-Contract, Kill-Switch & CUDA Smoke Tests for Wave-3 Phase-5 GRPO (`trainer_grpo.py`)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from liquid_mania.v4.audio_ssm import compute_audio_ssm, extract_shared_100hz_features
from liquid_mania.v4.eval._corpus_io import sha256_file
from liquid_mania.v4.eval.audio_salience import compute_audio_salience
from liquid_mania.v4.eval.critic import CraftCriticV4
from liquid_mania.v4.eval.schema import CalibrationConfig, OfflineDiagnostics
from liquid_mania.v4.model.cochlear_async import extract_cochlear_events
from liquid_mania.v4.model.liquid_decoder import (
    INFERENCE_RELEASE_BUF_BEATS,
    STEP_EOS,
    STEP_NOTE,
    STEP_SKIP,
)
from liquid_mania.v4.model.liquid_v4_net import LiquidManiaV4Net, V4ModelConfig
from liquid_mania.v4.timing.interface import BeatGrid, RedLine

SR = 48000


def _make_small_v4_config() -> V4ModelConfig:
    return V4ModelConfig(
        sample_rate=SR,
        trigger_variant="A3",
        demucs_variant="D0",
        d_model=64,
        enc_layers=2,
        dec_layers=2,
        d_ff=128,
        n_heads=4,
        d_ptr=32,
        q_chunk_size=16,
        w_look_sec=2.0,
        w_stride_sec=1.5,
        d_z=16,
        sustain_pos_weight=4.0,
        residual_dropout=0.10,
    )


def _synth_clicks(duration_sec: float = 4.0, bpm: float = 150.0) -> np.ndarray:
    n = int(round(duration_sec * SR))
    wav = np.zeros(n, dtype=np.float32)
    step_s = 60.0 / bpm
    t = 0.2
    while t < duration_sec - 0.2:
        i0 = int(round(t * SR))
        i1 = min(n, i0 + 480)
        tt = np.arange(i1 - i0, dtype=np.float32) / SR
        wav[i0:i1] += 0.5 * np.exp(-tt * 60.0) * np.sin(2.0 * math.pi * 440.0 * tt)
        t += step_s
    return wav


def _make_synthetic_calibration(train_ref_lag_ms: float = 26.0) -> CalibrationConfig:
    q_band = {
        "prec_no_air": {"p10": 0.10, "p50": 0.30, "p90": 0.55, "p99": 0.70},
        "anchor_excess_ratio": {"p10": 0.0, "p50": 0.10, "p90": 0.45, "p99": 0.80},
        "wrist_degen_ratio": {"p10": 0.0, "p50": 0.0, "p90": 0.0, "p99": 0.01},
        "max_active_gap_beats": {"p10": 1.0, "p50": 3.0, "p90": 12.0, "p99": 32.0},
    }
    return CalibrationConfig(
        calibration_split="train",
        active_hole_p99_beats=32.0,
        boundary_uncovered_p99_beats=120.0,
        mechanical_loop_p99_bars=4,
        dan_median_sunny_sr={"10th": 6.1, "alpha": 6.5, "beta": 6.8, "gamma": 7.2},
        layer_a_quantiles=q_band,
        train_ref_lag_ms=train_ref_lag_ms,
    )


def _write_verified_gate_bundle(tmp_path: Path, *, gate_passed: bool = True, tamper_critic: bool = False) -> dict[str, Path]:
    cal = _make_synthetic_calibration(train_ref_lag_ms=26.0)
    cal_p = tmp_path / "calibration_v4.json"
    cal.to_json(cal_p)

    critic = CraftCriticV4(d_model=32, d_ff=64, cond_dim=16, grad_checkpoint=False).eval()
    crit_p = tmp_path / "craft_critic_v4.pt"
    critic.save_checkpoint(crit_p)

    gate_p = tmp_path / "eval_real_chart_gate.json"
    gate_payload = {
        "schema_version": "v4.0",
        "gate_passed": gate_passed,
        "critic_ckpt_sha256": ("0" * 64) if tamper_critic else sha256_file(crit_p),
        "calibration_config_sha256": sha256_file(cal_p),
    }
    gate_p.write_text(json.dumps(gate_payload, indent=2), encoding="utf-8")
    return {"gate": gate_p, "critic": crit_p, "cal": cal_p}


class TestPhase5GrpoTrainer:
    def test_grpo_rollout_vs_parallel_logprob_and_kl_exact_parity(self) -> None:
        """Rollout old_logp MUST match parallel teacher-forced logp (<1e-4) and analytical KL==0 when policy==ref."""
        from liquid_mania.v4.training.trainer_grpo import (
            collate_grpo_trajectories,
            evaluate_grpo_policy_and_kl,
        )

        torch.manual_seed(7)
        mcfg = _make_small_v4_config()
        policy = LiquidManiaV4Net(mcfg).eval()
        ref = LiquidManiaV4Net(mcfg).eval()
        ref.load_state_dict(policy.state_dict())

        wav = _synth_clicks(duration_sec=3.0, bpm=150.0)
        bg = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=150.0, meter=4)])
        coch = extract_cochlear_events(wav, mcfg.to_frontend_config(), max_workers=1)
        ssm = compute_audio_ssm(wav, bg, sample_rate=SR)
        beats_np = bg.ms_to_beat(coch.times_ms).astype(np.float64)

        u_t = torch.from_numpy(coch.acoustic_u).unsqueeze(0)
        t_t = torch.from_numpy(coch.times_ms).unsqueeze(0)
        b_t = torch.from_numpy(beats_np).unsqueeze(0)
        len_t = torch.tensor([coch.times_ms.size], dtype=torch.long)
        with torch.no_grad():
            enc_out = policy.encode(u_t, t_t, b_t, len_t)

        # Bias EOS slightly so one trajectory samples <EOS> and one exercises DECO_LN + SKIP/NOTE
        for rc_mode in ("deco_ln_only", "pure_rice"):
            trajs = policy.rollout_from_encoded(
                enc_out=enc_out,
                times_ms_np=coch.times_ms,
                beats_np=beats_np,
                t_song_ms=coch.duration_ms,
                beat_grid=bg,
                audio_ssm=ssm,
                diff_token="dan:alpha",
                rc_ln_mode=rc_mode,
                style_tags=("tech",),
                num_rollouts=2,
                temperature=0.9,
                seeds=(11, 12),
                max_steps=40,
                use_cuda_graphs=False,
            )
            assert len(trajs) == 2
            assert all(tr.step_type.size > 0 for tr in trajs)

            batch = collate_grpo_trajectories(
                trajs,
                times_ms_np=coch.times_ms,
                beats_np=beats_np,
                beat_grid=bg,
                audio_ssm=ssm,
                prefix_vocab=policy.prefix_vocab,
                diff_token="dan:alpha",
                rc_ln_mode=rc_mode,
                style_tags=("tech",),
                q_chunk_size=mcfg.q_chunk_size,
                w_look_ms=mcfg.w_look_sec * 1000.0,
            )
            enc_rep = enc_out.expand(len(trajs), -1, -1)
            out = evaluate_grpo_policy_and_kl(
                policy.decoder,
                ref.decoder,
                enc_rep,
                batch,
                temperature=0.9,
                sustain_pos_weight=mcfg.sustain_pos_weight,
                release_buf_b=INFERENCE_RELEASE_BUF_BEATS,
            )

            valid = out["is_valid_step"]
            note = out["is_note_step"]
            gate_m = out["sustain_gate_mask"]

            # Exact log-prob parity against rollout-recorded old_logp
            assert torch.allclose(
                out["logp_ptr"][valid], batch["old_logp_ptr"][valid], atol=1e-4, rtol=1e-4
            )
            if bool(note.any()):
                assert torch.allclose(
                    out["logp_chord"][note], batch["old_logp_chord"][note], atol=1e-4, rtol=1e-4
                )
                assert torch.allclose(
                    out["logp_hs"][note], batch["old_logp_hs"][note], atol=1e-4, rtol=1e-4
                )
                assert torch.allclose(
                    out["logp_vol"][note], batch["old_logp_vol"][note], atol=1e-4, rtol=1e-4
                )
            if rc_mode == "pure_rice":
                assert not bool(gate_m.any())
            elif bool(gate_m.any()):
                assert torch.allclose(
                    out["logp_sg"][gate_m], batch["old_logp_sg"][gate_m], atol=1e-4, rtol=1e-4
                )

            # Analytical KL == 0 when policy == ref
            for k in ("kl_ptr", "kl_chord", "kl_sg", "kl_hs", "kl_vol"):
                assert float(out[k].abs().max().item()) < 1e-5

            # Perturbing policy yields strictly positive finite KL
            with torch.no_grad():
                policy.decoder.chord_head.bias.add_(0.25)
                policy.decoder.ptr_k_eos.add_(0.25)
            out2 = evaluate_grpo_policy_and_kl(
                policy.decoder,
                ref.decoder,
                enc_rep,
                batch,
                temperature=0.9,
                sustain_pos_weight=mcfg.sustain_pos_weight,
                release_buf_b=INFERENCE_RELEASE_BUF_BEATS,
            )
            assert float(out2["kl_ptr"][valid].sum().item()) > 0.0
            if bool(note.any()):
                assert float(out2["kl_chord"][note].sum().item()) > 0.0
            policy.load_state_dict(ref.state_dict())

    def test_grpo_freeze_contract_and_loss_safety(self) -> None:
        """Encoder, mlp_alpha, sustain_head[0], and dur_beats rows [4:] MUST stay bit-exact immutable after AdamW step."""
        from liquid_mania.v4.training.trainer_grpo import (
            collate_grpo_trajectories,
            compute_grpo_group_advantages,
            compute_v4_grpo_loss,
            evaluate_grpo_policy_and_kl,
            freeze_non_grpo_parameters,
            make_grpo_optimizer,
            restore_frozen_dur_beats_slices,
        )

        torch.manual_seed(13)
        mcfg = _make_small_v4_config()
        policy = LiquidManiaV4Net(mcfg).eval()
        ref = LiquidManiaV4Net(mcfg).eval()
        ref.load_state_dict(policy.state_dict())

        trainable = freeze_non_grpo_parameters(policy)
        assert len(trainable) > 0
        assert all(not p.requires_grad for p in policy.encoder.parameters())
        assert all(not p.requires_grad for p in policy.decoder.mlp_alpha.parameters())
        assert all(not p.requires_grad for p in policy.decoder.sustain_head[0].parameters())

        # Snapshot bit-exact frozen tensors
        enc_snap = {k: v.detach().clone() for k, v in policy.encoder.state_dict().items()}
        alpha_snap = {k: v.detach().clone() for k, v in policy.decoder.mlp_alpha.state_dict().items()}
        sh0_snap = {k: v.detach().clone() for k, v in policy.decoder.sustain_head[0].state_dict().items()}
        sh2_w_dur_snap = policy.decoder.sustain_head[2].weight[4:].detach().clone()
        sh2_b_dur_snap = policy.decoder.sustain_head[2].bias[4:].detach().clone()
        chord_w_before = policy.decoder.chord_head.weight.detach().clone()

        wav = _synth_clicks(duration_sec=3.0, bpm=150.0)
        bg = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=150.0, meter=4)])
        coch = extract_cochlear_events(wav, mcfg.to_frontend_config(), max_workers=1)
        ssm = compute_audio_ssm(wav, bg, sample_rate=SR)
        beats_np = bg.ms_to_beat(coch.times_ms).astype(np.float64)
        with torch.no_grad():
            enc_out = policy.encode(
                torch.from_numpy(coch.acoustic_u).unsqueeze(0),
                torch.from_numpy(coch.times_ms).unsqueeze(0),
                torch.from_numpy(beats_np).unsqueeze(0),
                torch.tensor([coch.times_ms.size], dtype=torch.long),
            )
        trajs = policy.rollout_from_encoded(
            enc_out=enc_out,
            times_ms_np=coch.times_ms,
            beats_np=beats_np,
            t_song_ms=coch.duration_ms,
            beat_grid=bg,
            audio_ssm=ssm,
            diff_token="dan:alpha",
            rc_ln_mode="deco_ln_only",
            style_tags=("tech",),
            num_rollouts=2,
            temperature=0.9,
            seeds=(21, 22),
            max_steps=35,
            use_cuda_graphs=False,
        )
        batch = collate_grpo_trajectories(
            trajs,
            times_ms_np=coch.times_ms,
            beats_np=beats_np,
            beat_grid=bg,
            audio_ssm=ssm,
            prefix_vocab=policy.prefix_vocab,
            diff_token="dan:alpha",
            rc_ln_mode="deco_ln_only",
            style_tags=("tech",),
            q_chunk_size=mcfg.q_chunk_size,
            w_look_ms=mcfg.w_look_sec * 1000.0,
        )

        # Zero-variance advantages -> exact 0.0 (no NaN!)
        adv_zero = compute_grpo_group_advantages([0.5, 0.5, 0.5])
        assert np.allclose(adv_zero, 0.0)

        adv = compute_grpo_group_advantages([0.8, 0.2])
        assert adv[0] > 0.0 and adv[1] < 0.0

        opt = make_grpo_optimizer(policy, lr=1e-3, weight_decay=0.05)
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            out = evaluate_grpo_policy_and_kl(
                policy.decoder,
                ref.decoder,
                enc_out.expand(2, -1, -1),
                batch,
                temperature=0.9,
                sustain_pos_weight=mcfg.sustain_pos_weight,
                release_buf_b=INFERENCE_RELEASE_BUF_BEATS,
            )
            bd = compute_v4_grpo_loss(
                out,
                batch,
                advantages=torch.tensor(adv, dtype=torch.float32),
                clip_eps=0.2,
                beta_kl=0.05,
            )
            assert torch.isfinite(bd.total)
            bd.total.backward()
            opt.step()
            restore_frozen_dur_beats_slices(policy, ref.decoder)

        # Frozen params MUST remain bit-exact identical
        for k, v in enc_snap.items():
            assert torch.equal(policy.encoder.state_dict()[k], v), f"Encoder param drifted: {k}"
        for k, v in alpha_snap.items():
            assert torch.equal(policy.decoder.mlp_alpha.state_dict()[k], v), f"mlp_alpha drifted: {k}"
        for k, v in sh0_snap.items():
            assert torch.equal(policy.decoder.sustain_head[0].state_dict()[k], v), f"sustain_head[0] drifted: {k}"
        assert torch.equal(policy.decoder.sustain_head[2].weight[4:], sh2_w_dur_snap)
        assert torch.equal(policy.decoder.sustain_head[2].bias[4:], sh2_b_dur_snap)
        # Discrete head MUST have updated!
        assert not torch.equal(policy.decoder.chord_head.weight, chord_w_before)

    def test_grpo_startup_gate_verification_and_kill_switch(self, tmp_path: Path) -> None:
        """Gate report verification has NO bypass; online Layer-A kill-switch catches Goodhart drift cleanly."""
        from liquid_mania.v4.eval.grpo_reward import GrpoRewardEngine
        from liquid_mania.v4.training.trainer_grpo import OnlineLayerAKillSwitch

        bad_gate = _write_verified_gate_bundle(tmp_path / "fail_gate", gate_passed=False)
        with pytest.raises(RuntimeError, match="NOT passed"):
            GrpoRewardEngine.from_verified_gate(bad_gate["gate"], bad_gate["critic"], bad_gate["cal"], device="cpu")

        tampered = _write_verified_gate_bundle(tmp_path / "tampered", gate_passed=True, tamper_critic=True)
        with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
            GrpoRewardEngine.from_verified_gate(tampered["gate"], tampered["critic"], tampered["cal"], device="cpu")

        cal = _make_synthetic_calibration()
        ks = OnlineLayerAKillSwitch(cal, window_size=4, consecutive_patience=2, max_kl_abort=0.50)

        def _mk_diag(**over: Any) -> OfflineDiagnostics:
            base = dict(
                note_count=100,
                ln_count=0,
                stub_ln_count=0,
                prec_no_air=0.35,
                recall_skeleton=0.45,
                accent_corr=0.30,
                layer_consistency=0.20,
                section_consistency=0.80,
                section_contrast=0.60,
                pr_corr=0.02,
                sunny_sr=6.5,
                osu_mania_sr=None,
                max_active_gap_beats=2.0,
                boundary_uncovered_beats=4.0,
                mechanical_loop_bars=1,
                anchor_excess_ratio=0.10,
                wrist_degen_ratio=0.0,
                illegal_snap_flip_rate=0.0,
                minijack_spacing_ok=0.8,
            )
            base.update(over)
            return OfflineDiagnostics(**base)

        for _ in range(6):
            tripped, _ = ks.record_step([_mk_diag()], mean_kl=0.03)
            assert not tripped

        # Single outlier break song (40 beats among healthy 2-beat songs) MUST NOT false-trip median/P99 guard!
        ks_out = OnlineLayerAKillSwitch(cal, window_size=4, consecutive_patience=2, max_kl_abort=0.50)
        for _ in range(4):
            tripped_o, _ = ks_out.record_step(
                [_mk_diag(max_active_gap_beats=2.0), _mk_diag(max_active_gap_beats=2.0), _mk_diag(max_active_gap_beats=2.0), _mk_diag(max_active_gap_beats=40.0)],
                mean_kl=0.03,
            )
            assert not tripped_o

        # Genuine systemic hole collapse (all songs > P90=12.0) MUST trip cleanly
        tripped_gap = False
        reason_gap = ""
        for _ in range(4):
            tripped_gap, reason_gap = ks_out.record_step([_mk_diag(max_active_gap_beats=18.0)] * 4, mean_kl=0.03)
            if tripped_gap:
                break
        assert tripped_gap and "median_active_gap" in reason_gap

        # Feed Goodhart air-spam collapse (prec_no_air=0.02 < P10=0.10) across window + patience
        tripped_any = False
        reason = ""
        for _ in range(6):
            tripped, reason = ks.record_step([_mk_diag(prec_no_air=0.02)], mean_kl=0.03)
            if tripped:
                tripped_any = True
                break
        assert tripped_any and "prec_no_air" in reason

        # KL ceiling trip test
        ks_kl = OnlineLayerAKillSwitch(cal, window_size=2, consecutive_patience=2, max_kl_abort=0.50)
        tripped_kl = False
        reason_kl = ""
        for _ in range(4):
            tripped_kl, reason_kl = ks_kl.record_step([_mk_diag()], mean_kl=0.85)
            if tripped_kl:
                break
        assert tripped_kl and "kl" in reason_kl.lower()

    def test_grpo_e2e_synthetic_step_and_critic_bridge(self, tmp_path: Path) -> None:
        """End-to-end GRPO step with verified gate, bridged Critic reward, and weights_only checkpoint roundtrip."""
        from liquid_mania.v4.eval.grpo_reward import GrpoRewardEngine
        from liquid_mania.v4.training.trainer_grpo import (
            freeze_non_grpo_parameters,
            make_grpo_optimizer,
            run_grpo_step_on_song,
        )

        torch.manual_seed(99)
        bundle = _write_verified_gate_bundle(tmp_path / "gate_ok", gate_passed=True)
        engine = GrpoRewardEngine.from_verified_gate(
            bundle["gate"], bundle["critic"], bundle["cal"], device="cpu"
        )

        mcfg = _make_small_v4_config()
        policy = LiquidManiaV4Net(mcfg).eval()
        ref = LiquidManiaV4Net(mcfg).eval()
        ref.load_state_dict(policy.state_dict())
        freeze_non_grpo_parameters(policy)
        opt = make_grpo_optimizer(policy, lr=1e-4, weight_decay=0.01)

        wav = _synth_clicks(duration_sec=3.0, bpm=150.0)
        bg = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=150.0, meter=4)])
        coch = extract_cochlear_events(wav, mcfg.to_frontend_config(), max_workers=1)
        spec = extract_shared_100hz_features(wav, sample_rate=SR)
        sal = compute_audio_salience(None, sample_rate=SR, spectral=spec)
        ssm = compute_audio_ssm(wav, bg, sample_rate=SR, spectral=spec)

        metrics = run_grpo_step_on_song(
            policy=policy,
            ref_decoder=ref.decoder,
            engine=engine,
            times_ms_np=coch.times_ms,
            acoustic_u_np=coch.acoustic_u,
            duration_ms=coch.duration_ms,
            beat_grid=bg,
            salience=sal,
            audio_ssm=ssm,
            diff_token="dan:alpha",
            dan_tier="alpha",
            target_sunny_sr=None,
            rc_ln_mode="deco_ln_only",
            style_tags=("tech",),
            group_size=3,
            temperature=0.9,
            ppo_epochs=2,
            clip_eps=0.2,
            beta_kl=0.05,
            max_steps=35,
            seed=101,
            optimizer=opt,
            grad_clip=1.0,
            use_cuda_graphs=False,
        )
        assert math.isfinite(metrics["loss_total"])
        assert math.isfinite(metrics["mean_r_env"])
        assert math.isfinite(metrics["mean_r_craft"])
        assert math.isfinite(metrics["mean_kl"])
        assert len(metrics["diagnostics"]) == 3

        ckpt_out = tmp_path / "grpo_ckpt.pt"
        policy.save_checkpoint(ckpt_out, ablation_meta={"stage": "grpo_test"})
        reloaded = LiquidManiaV4Net.from_checkpoint(ckpt_out, device="cpu", use_ema=False)
        assert reloaded.config == mcfg

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_grpo_cuda_bf16_smoke(self, tmp_path: Path) -> None:
        """CUDA bf16 GRPO step with _CudaDecodeStepGraphs + parallel logp/KL runs cleanly under 4 GB VRAM."""
        from liquid_mania.v4.eval.grpo_reward import GrpoRewardEngine
        from liquid_mania.v4.training.trainer_grpo import (
            freeze_non_grpo_parameters,
            make_grpo_optimizer,
            run_grpo_step_on_song,
        )

        torch.manual_seed(123)
        device = torch.device("cuda")
        torch.cuda.reset_peak_memory_stats(device)

        bundle = _write_verified_gate_bundle(tmp_path / "gate_cuda", gate_passed=True)
        engine = GrpoRewardEngine.from_verified_gate(
            bundle["gate"], bundle["critic"], bundle["cal"], device="cuda"
        )
        mcfg = _make_small_v4_config()
        policy = LiquidManiaV4Net(mcfg).to(device=device).eval()
        ref = LiquidManiaV4Net(mcfg).to(device=device).eval()
        ref.load_state_dict(policy.state_dict())
        freeze_non_grpo_parameters(policy)
        opt = make_grpo_optimizer(policy, lr=1e-4, weight_decay=0.01)

        wav = _synth_clicks(duration_sec=3.0, bpm=150.0)
        bg = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=150.0, meter=4)])
        coch = extract_cochlear_events(wav, mcfg.to_frontend_config(), max_workers=1)
        spec = extract_shared_100hz_features(wav, sample_rate=SR)
        sal = compute_audio_salience(None, sample_rate=SR, spectral=spec)
        ssm = compute_audio_ssm(wav, bg, sample_rate=SR, spectral=spec)

        metrics = run_grpo_step_on_song(
            policy=policy,
            ref_decoder=ref.decoder,
            engine=engine,
            times_ms_np=coch.times_ms,
            acoustic_u_np=coch.acoustic_u,
            duration_ms=coch.duration_ms,
            beat_grid=bg,
            salience=sal,
            audio_ssm=ssm,
            diff_token="dan:alpha",
            dan_tier="alpha",
            target_sunny_sr=None,
            rc_ln_mode="deco_ln_only",
            style_tags=("tech",),
            group_size=4,
            temperature=0.9,
            ppo_epochs=2,
            clip_eps=0.2,
            beta_kl=0.05,
            max_steps=40,
            seed=777,
            optimizer=opt,
            grad_clip=1.0,
            amp_dtype=torch.bfloat16,
            use_cuda_graphs=True,
        )
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024.0**3)
        assert math.isfinite(metrics["loss_total"])
        assert math.isfinite(metrics["mean_kl"])
        assert peak_gb < 4.0, f"Peak VRAM {peak_gb:.2f} GB >= 4.0 GB"
