from __future__ import annotations

import numpy as np
import pytest
import torch

from liquid_mania.config import ModelConfig, ProtocolConfig
from liquid_mania.inference.timing import (
    beats_to_timing_points,
    compute_dt_beats,
    estimate_timing_from_logits,
    resolve_timing_points,
    snap_timestamps_to_timing_points,
)
from liquid_mania.model import HybridLiquidManiaNet
from liquid_mania.protocol import beatmap_to_events, parse_osu_text, serialize_osu
from liquid_mania.protocol.events import events_to_beatmap
from liquid_mania.protocol.schema import TimingPoint


def test_beats_to_timing_points_dynamic_bpm_and_snap() -> None:
    # 12 beats at 120 BPM (500ms step), followed by 12 beats at 160 BPM (375ms step)
    seg1 = np.arange(12, dtype=np.float64) * 0.5
    seg2 = seg1[-1] + 0.375 * np.arange(1, 13, dtype=np.float64)
    beats = np.concatenate([seg1, seg2])
    downbeats = beats[::3]  # 3/4 waltz meter

    tps = beats_to_timing_points(beats, downbeats, bpm_change_threshold=2.0)
    assert len(tps) >= 2
    assert abs((60000.0 / tps[0].beat_length) - 120.0) < 1.5
    assert abs((60000.0 / tps[-1].beat_length) - 160.0) < 2.0
    assert tps[0].meter == 3

    # Snap timestamps inside both BPM regions (1/4 beat grid = 125ms in seg1, 93.75ms in seg2)
    switch_ms = tps[-1].time_ms
    raw_ts = np.array([128, 254, int(switch_ms + 90), int(switch_ms + 190)], dtype=np.int32)
    snapped = snap_timestamps_to_timing_points(raw_ts, tps, snap_divisor=4)
    assert len(snapped) == 4
    assert abs(int(snapped[0]) - 125) <= 2
    assert abs(int(snapped[1]) - 250) <= 2

    dt_sec, dt_beats = compute_dt_beats(snapped, tps)
    assert dt_sec.shape == (4,)
    assert dt_beats.shape == (4,)
    assert np.all(dt_beats > 0.0)


def test_beat_downbeat_and_local_diff_targets() -> None:
    osu_text = """osu file format v14
[General]
AudioFilename: audio.mp3
Mode: 3
[Metadata]
Title:BeatTest
Artist:Tester
Creator:Tester
Version:4K
[Difficulty]
HPDrainRate:8
CircleSize:4
OverallDifficulty:8
[TimingPoints]
0,500,4,0,0,100,1,0
[HitObjects]
64,192,0,1,0,0:0:0:0:
192,192,500,1,0,0:0:0:0:
320,192,1000,1,0,0:0:0:0:
448,192,2000,1,0,0:0:0:0:
"""
    bmap = parse_osu_text(osu_text)
    mma = {
        "ok": True,
        "dan_numeric": 5.0,
        "dan_is_ln": False,
        "ln_ratio": 0.0,
        "mode_tag": "RC",
        "diff_curve_1hz": [2.0, 6.0, 10.0],
    }
    seq, dense, _ = beatmap_to_events(bmap, num_frames=300, mma_metrics=mma)

    # Beats at 0ms, 500ms, 1000ms, 1500ms, 2000ms -> frames 0, 50, 100, 150, 200
    assert dense.beat_target[50].item() > 0.99
    assert dense.beat_target[100].item() > 0.99
    # Meter=4 -> downbeats at beat 0 (frame 0) and beat 4 (frame 200), NOT beat 1 (frame 50)
    assert dense.downbeat_target[0].item() > 0.99
    assert dense.downbeat_target[200].item() > 0.99
    assert dense.downbeat_target[50].item() < 0.05

    # Local diff matches MMA 1Hz curve / 20.0
    assert abs(dense.local_diff_target[100].item() - (6.0 / 20.0)) < 1e-3
    assert abs(dense.local_diff_target[200].item() - (10.0 / 20.0)) < 1e-3

    # Fallback curve works even without MMA metrics
    _, dense_fb, _ = beatmap_to_events(bmap, num_frames=300, mma_metrics=None)
    assert dense_fb.local_diff_target.shape == (300,)
    assert torch.isfinite(dense_fb.local_diff_target).all()


def test_estimate_timing_from_logits_and_native_generation() -> None:
    fps = 100.0
    t_len = 400
    beat_logits = torch.full((t_len,), -6.0)
    downbeat_logits = torch.full((t_len,), -6.0)

    # Inject clean 150 BPM beats (every 400ms = 40 frames) and 4/4 downbeats (every 160 frames)
    for k, f in enumerate(range(0, t_len, 40)):
        beat_logits[f] = 6.0
        if k % 4 == 0:
            downbeat_logits[f] = 6.0

    tps = estimate_timing_from_logits(beat_logits, downbeat_logits, fps=fps)
    assert len(tps) >= 1
    est_bpm = 60000.0 / tps[0].beat_length
    assert abs(est_bpm - 150.0) < 1.5
    assert tps[0].meter == 4

    # Auto-mode falls back gracefully to None when Beat This! is absent
    assert resolve_timing_points("dummy.mp3", timing_mode="native") is None
    manual_tps = resolve_timing_points("dummy.mp3", timing_mode="manual", bpm=180.0, offset_ms=50.0)
    assert manual_tps is not None and abs(60000.0 / manual_tps[0].beat_length - 180.0) < 1e-3

    # End-to-end native generation without manual BPM
    pcfg = ProtocolConfig()
    mcfg = ModelConfig(
        max_keycount=10,
        d_cond=32,
        d_model=64,
        n_conv_layers=2,
        conv_dilations=[1, 2],
        conv_kernel_size=5,
        downsample_factor=8,
        n_gqa_layers=1,
        n_heads=4,
        n_kv_heads=2,
        d_cfc=64,
        cfc_layers=1,
        lookahead_offsets=[0, 4],
        motif_top_k=2,
        motif_min_gap=2,
        d_lane_ar=32,
        dropout=0.0,
    )
    model = HybridLiquidManiaNet(pcfg, mcfg)
    gen = model.generate_from_features(
        audio_feat=torch.randn(160, pcfg.audio_dim),
        cond_vec=torch.zeros(pcfg.cond_dim),
        keycount=4,
        onset_threshold=0.2,
        bpm=None,
        timing_points=None,
    )
    assert len(gen["timing_points"]) >= 1
    assert gen["local_diff_pred"].shape == (160,)
    osu_txt = serialize_osu(
        events_to_beatmap(
            gen["timestamps_ms"],
            gen["lane_states"],
            keycount=4,
            timing_points=gen["timing_points"],
            sv_pred=gen["sv_pred"],
        )
    )
    assert "[TimingPoints]" in osu_txt
    assert "[HitObjects]" in osu_txt


def test_constant_bpm_redline_and_musical_resnap() -> None:
    import numpy as np
    from liquid_mania.model.liquid_mania_net import _resnap_preserving_events

    # Jittered 180 BPM beat stream (true beat = 333.333ms) -> must collapse cleanly to 1 constant redline
    rng = np.random.default_rng(123)
    true_beats_sec = np.arange(0.12, 30.0, 60.0 / 180.0)
    jittered_sec = true_beats_sec + rng.normal(0.0, 0.008, size=len(true_beats_sec))
    downbeats_sec = jittered_sec[::4]

    tps_const = beats_to_timing_points(jittered_sec, downbeats_sec, constant_bpm=True)
    assert len(tps_const) == 1
    assert abs(60000.0 / tps_const[0].beat_length - 180.0) < 0.25

    # Two close timestamps colliding on 120 BPM 1/4 grid (step=125ms) -> must snap to next musical slot, NOT +10ms
    tp_120 = [TimingPoint(time_ms=0.0, beat_length=500.0, meter=4, uninherited=True)]
    resnapped = _resnap_preserving_events(np.array([124, 130, 250], dtype=np.int32), tp_120, snap_divisor=4)
    assert list(resnapped) == [125, 250, 375]

    # Native beat logits with slight drift + constant_bpm=True must still collapse to 1 redline
    fps = 100.0
    t_len = 2000
    b_logits = torch.full((t_len,), -6.0)
    for k in range(45):
        f = int(round((0.1 + k * (60.0 / 180.0 + (0.006 if k > 20 else 0.0))) * fps))
        if f < t_len:
            b_logits[f] = 6.0
    tps_native_const = estimate_timing_from_logits(b_logits, fps=fps, constant_bpm=True)
    assert len(tps_native_const) == 1
