from __future__ import annotations

import time
import zipfile
from pathlib import Path

import pytest
import torch

from liquid_mania.config import ProjectConfig, save_yaml_config
from liquid_mania.inference.service import (
    DATASET_COVERAGE_SUMMARY,
    InferenceEngine,
    compute_chart_stats,
    detect_audio_extension,
    inspect_checkpoint,
    package_osz,
)
from liquid_mania.protocol.schema import ManiaBeatmap, ManiaNote, TimingPoint


def test_package_osz_and_chart_stats(tmp_path: Path) -> None:
    audio_path = tmp_path / "track.mp3"
    audio_path.write_bytes(b"ID3dummy-mp3-bytes")
    osu_path = tmp_path / "test.osu"
    osu_path.write_text("osu file format v14\n", encoding="utf-8")
    osz_path = tmp_path / "out.osz"

    package_osz(osu_path, audio_path, osz_path, audio_arcname="song.mp3")
    assert osz_path.exists()
    with zipfile.ZipFile(osz_path, "r") as zf:
        names = set(zf.namelist())
    assert names == {"test.osu", "song.mp3"}

    beatmap = ManiaBeatmap(
        keycount=4,
        notes=[
            ManiaNote(lane=0, start_time_ms=1000, end_time_ms=1000, is_ln=False),
            ManiaNote(lane=2, start_time_ms=1000, end_time_ms=1000, is_ln=False),
            ManiaNote(lane=1, start_time_ms=1500, end_time_ms=2000, is_ln=True),
        ],
        timing_points=[TimingPoint(time_ms=500.0, beat_length=333.333333, meter=4, uninherited=True)],
    )
    gen = {
        "onset_probs": torch.full((250,), 0.4),
        "local_diff_pred": torch.full((250,), 0.5),
    }
    stats = compute_chart_stats(beatmap, gen=gen, fps=100.0)
    assert stats["total_notes"] == 3
    assert stats["tap_notes"] == 2
    assert stats["ln_notes"] == 1
    assert stats["chord_counts"]["2"] == 1
    assert stats["chord_counts"]["1"] == 1
    assert stats["bpm_primary"] == pytest.approx(180.0, abs=0.05)
    assert len(stats["preview_notes"]) == 3
    assert len(stats["onset_curve_1hz"]) == 3
    assert len(stats["local_diff_1hz"]) == 3


def test_inspect_checkpoint_and_detect_audio_ext(tmp_path: Path) -> None:
    ckpt_path = tmp_path / "best.pt"
    torch.save(
        {
            "epoch": 7,
            "global_step": 5285,
            "best_val_loss": 0.5393,
            "model_state": {"w": torch.zeros(2)},
            "ema_state": {"w": torch.zeros(2)},
            "extra": {"val_lane_acc": 0.8558},
        },
        ckpt_path,
    )
    meta = inspect_checkpoint(ckpt_path)
    assert meta["epoch"] == 7
    assert meta["has_ema"] is True
    assert meta["best_val_loss"] == pytest.approx(0.5393)
    assert meta["extra"]["val_lane_acc"] == pytest.approx(0.8558)

    ogg_blob = tmp_path / "abcdef1234"
    ogg_blob.write_bytes(b"OggS\x00\x02")
    assert detect_audio_extension(ogg_blob) == ".ogg"
    assert DATASET_COVERAGE_SUMMARY["sharded_total"] == 12736


def test_web_app_generate_end_to_end_mocked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fastapi = pytest.importorskip("fastapi")
    _ = fastapi
    from fastapi.testclient import TestClient
    from liquid_mania.inference.web_app import create_app

    cfg = ProjectConfig()
    cfg.protocol.use_stems = False
    cfg.protocol.audio_dim = 128
    cfg.model.d_model = 32
    cfg.model.d_cond = 16
    cfg.model.d_cfc = 32
    cfg.model.n_conv_layers = 1
    cfg.model.n_gqa_layers = 1
    cfg.model.event_gqa_layers = 1
    cfg.model.d_lane_ar = 16
    cfg_path = tmp_path / "cfg.yaml"
    save_yaml_config(cfg, cfg_path)

    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir()
    out_dir = tmp_path / "outs"

    from liquid_mania.model.liquid_mania_net import HybridLiquidManiaNet

    m = HybridLiquidManiaNet(cfg.protocol, cfg.model)
    torch.save(
        {"epoch": 1, "global_step": 10, "best_val_loss": 0.9, "model_state": m.state_dict(), "ema_state": m.state_dict()},
        ckpt_dir / "best.pt",
    )

    engine = InferenceEngine(cfg_path, ckpt_dir, out_dir, device="cpu")
    monkeypatch.setattr(engine, "_extract_features_cached", lambda p, h: (torch.zeros(400, 128), False))

    app = create_app(engine)
    client = TestClient(app)

    info_r = client.get("/api/info")
    assert info_r.status_code == 200
    assert info_r.json()["checkpoints"][0]["epoch"] == 1

    audio_bytes = b"RIFF0000WAVEfmt "
    gen_r = client.post(
        "/api/generate",
        files={"audio": ("demo.wav", audio_bytes, "audio/wav")},
        data={"params_json": '{"timing_mode": "manual", "bpm": 180, "run_mma": false, "onset_threshold": 0.05}'},
    )
    assert gen_r.status_code == 200
    job_id = gen_r.json()["job_id"]

    status_data = None
    for _ in range(60):
        jr = client.get(f"/api/jobs/{job_id}").json()
        if jr["status"] in ("done", "error"):
            status_data = jr
            break
        time.sleep(0.05)

    assert status_data is not None and status_data["status"] == "done", status_data
    assert client.get(f"/api/outputs/{job_id}/osz").status_code == 200
    assert client.get(f"/api/outputs/{job_id}/osu").status_code == 200


def test_generate_class_weight_debiasing_reduces_non_empty_and_stays_legal() -> None:
    from liquid_mania.config import ModelConfig, ProtocolConfig
    from liquid_mania.model.liquid_mania_net import HybridLiquidManiaNet
    from liquid_mania.protocol.schema import STATE_EMPTY, STATE_LN_HEAD, STATE_LN_TAIL, STATE_TAP

    pcfg = ProtocolConfig(use_stems=False, audio_dim=128)
    mcfg = ModelConfig(d_model=32, d_cond=16, d_cfc=32, n_conv_layers=1, n_gqa_layers=1, event_gqa_layers=1, d_lane_ar=16)
    model = HybridLiquidManiaNet(pcfg, mcfg).eval()
    with torch.no_grad():
        model.decoder.lane_head.out_proj.weight.zero_()
        model.decoder.lane_head.out_proj.bias.copy_(torch.tensor([0.0, 0.8, 0.9, 1.0]))

    audio = torch.zeros(300, 128)
    cond = torch.zeros(pcfg.cond_dim)
    cw = [0.35, 1.0, 1.15, 1.35]

    torch.manual_seed(0)
    raw = model.generate_from_features(
        audio, cond, keycount=4, onset_threshold=0.1, bpm=150.0, temperature=0.8, class_weights=cw, debias_strength=0.0
    )
    torch.manual_seed(0)
    deb = model.generate_from_features(
        audio, cond, keycount=4, onset_threshold=0.1, bpm=150.0, temperature=0.8, class_weights=cw, debias_strength=1.0
    )

    raw_hits = int((raw["lane_states"] != STATE_EMPTY).sum().item())
    deb_hits = int((deb["lane_states"] != STATE_EMPTY).sum().item())
    assert deb_hits < raw_hits

    holding = [False] * 4
    for row in deb["lane_states"].tolist():
        for lane, act in enumerate(row):
            if act == STATE_LN_TAIL:
                assert holding[lane]
                holding[lane] = False
            elif act in (STATE_TAP, STATE_LN_HEAD):
                assert not holding[lane]
                if act == STATE_LN_HEAD:
                    holding[lane] = True


def test_extract_grid_aware_onsets_suppresses_plateau_noise_and_captures_triplets() -> None:
    from liquid_mania.model.onset_head import extract_grid_aware_onsets

    # 150 BPM -> beat_length = 400ms (1/4 = 100ms, 1/3 = 133.33ms, odd 1/8 = +50ms), offset = 1000ms
    tp = [TimingPoint(time_ms=1000.0, beat_length=400.0, meter=4, uninherited=True)]
    t_len = 500
    probs = torch.full((t_len,), 0.30, dtype=torch.float32)

    # 1) Jittered peaks near 1/4 grid (+20ms off 1000ms and -20ms off 1100ms) -> snap cleanly back to 1000, 1100 (NOT 1050)
    probs[102] = 0.72
    probs[108] = 0.72

    # 2) Genuine sustained dense chorus plateau oscillating around 0.62 -> must NOT be hollowed out
    for f in (120, 130, 140, 150):
        probs[max(0, f - 2) : f + 3] = 0.56
        probs[f] = 0.66

    # 3) Genuine strong 1/3 triplet peaks at beat 2 (1800ms, 1933ms, 2067ms)
    for f in (180, 193, 207):
        probs[f] = 0.78

    # 4) Genuine centered odd-1/8 peak at 2450ms (frame 245) -> preserved under snap_divisor=24
    probs[245] = 0.78

    ts_ms, _ = extract_grid_aware_onsets(
        onset_probs=probs,
        timing_points=tp,
        threshold=0.50,
        snap_divisor=24,
        min_gap_frames=3,
        fps=100.0,
    )
    ts_set = set(ts_ms.tolist())
    assert {1000, 1100, 1200, 1300, 1400, 1500}.issubset(ts_set)
    assert 1933 in ts_set and 2067 in ts_set
    assert 2450 in ts_set
    assert 1050 not in ts_set


def test_enforce_non_empty_false_allows_stage_b_veto() -> None:
    from liquid_mania.config import ModelConfig, ProtocolConfig
    from liquid_mania.model.liquid_mania_net import HybridLiquidManiaNet
    from liquid_mania.protocol.schema import STATE_EMPTY

    pcfg = ProtocolConfig(use_stems=False, audio_dim=128)
    mcfg = ModelConfig(d_model=32, d_cond=16, d_cfc=32, n_conv_layers=1, n_gqa_layers=1, event_gqa_layers=1, d_lane_ar=16)
    model = HybridLiquidManiaNet(pcfg, mcfg).eval()
    with torch.no_grad():
        model.decoder.lane_head.out_proj.weight.zero_()
        # Strongly prefer EMPTY (index 0)
        model.decoder.lane_head.out_proj.bias.copy_(torch.tensor([10.0, -5.0, -5.0, -5.0]))

    audio = torch.zeros(300, 128)
    cond = torch.zeros(pcfg.cond_dim)
    gen = model.generate_from_features(
        audio, cond, keycount=4, onset_threshold=0.1, bpm=150.0, temperature=0.0, enforce_non_empty=False
    )
    assert int((gen["lane_states"] != STATE_EMPTY).sum().item()) == 0

