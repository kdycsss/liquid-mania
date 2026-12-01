"""ChartGenEval Evaluator Corruption Sanity Tests (arXiv:2607.12857 methodology).

Verifies that our non-collapsed evaluator (`scripts/eval_playability.py`) and anti-hack
GRPO reward (`compute_playability_reward`) monotonically detect EVERY structural failure:
  1. Random timing jitter -> timing_p99 & snap_rate_6ms fail
  2. Global +30ms phase shift -> 3-level grid phase offset delta_hat catches it
  3. Non-jack <85ms same-lane bullets -> bullet_85_rate fails
  4. Micro-LNs (<40ms) -> micro_ln_rate fails
  5. Loop collapse (L=16, R=4) -> loop_collapse_detected == True & reward drops
  6. Local density spike & PR-destroying lane scramble -> pass_density_spike fails & PR drops
  7. Audio Contribution Score (ACS) formula verification
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from eval_playability import (  # noqa: E402
    compute_3level_grid_phase_offset,
    compute_audio_contribution_score,
    detect_loop_collapse,
    evaluate_beatmap_playability,
)
from liquid_mania.protocol.schema import ManiaBeatmap, ManiaNote, TimingPoint  # noqa: E402
from liquid_mania.training.grpo_v3 import compute_playability_reward  # noqa: E402


def _make_clean_4k_beatmap(seed: int = 42) -> tuple[ManiaBeatmap, np.ndarray, np.ndarray]:
    """Construct a realistic, musical, balanced 150 BPM 4K chart (~38s, 300 rows) + synthetic audio curves."""
    rng = np.random.default_rng(seed)
    bpm = 150.0
    beat_ms = 60000.0 / bpm  # 400 ms
    step_ms = beat_ms / 4.0  # 100 ms (1/4 stream, safe >= 100ms per note)

    # Create 2-bar motif (32 steps) with musical variety + balanced L/R hands, then vary it across 10 2-bar phrases
    # Use phrase-level return (phrase 0 == phrase 4, phrase 1 == phrase 5) for natural non-adjacent Reciprocity
    notes: list[ManiaNote] = []
    n_frames = 4200  # 42 seconds at 100Hz
    centroid = np.full(n_frames, 0.5, dtype=np.float32)
    flux = np.full(n_frames, 0.1, dtype=np.float32)

    phrase_patterns: list[list[list[int]]] = []
    for p in range(5):
        seq: list[list[int]] = []
        prev_lanes = {-1}
        for s in range(32):
            if s in (14, 15, 30, 31):
                seq.append([])  # breathing gap for Run-Head Onset Support
                prev_lanes = set()
                continue
            # Alternate hands smoothly & avoid same-lane consecutive (<100ms)
            avail = [k for k in range(4) if k not in prev_lanes]
            if not avail:
                avail = [0, 1, 2, 3]
            if s % 4 == 0:
                # 2-note balanced jump
                l_opt = [k for k in (0, 1) if k in avail] or [0]
                r_opt = [k for k in (2, 3) if k in avail] or [2]
                lanes = [int(rng.choice(l_opt)), int(rng.choice(r_opt))]
            else:
                lanes = [int(rng.choice(avail))]
            seq.append(lanes)
            prev_lanes = set(lanes)
        phrase_patterns.append(seq)

    # Repeat phrases with non-adjacent return: [0, 1, 2, 3, 0, 1, 4, 2, 3, 4]
    order = [0, 1, 2, 3, 0, 1, 4, 2, 3, 4]
    t_cur = 1000.0
    for p_idx in order:
        seq = phrase_patterns[p_idx]
        for s_idx, lanes in enumerate(seq):
            if lanes:
                t_i = int(round(t_cur))
                fi = min(n_frames - 1, max(0, int(round(t_i / 10.0))))
                # Correlate spectral centroid positively with mean lane index for Pitch Relevance
                mean_l = float(np.mean(lanes)) / 3.0
                centroid[max(0, fi - 2) : min(n_frames, fi + 3)] = 0.2 + 0.7 * mean_l
                # Boost flux on run heads (start of each half-phrase after gap)
                if s_idx in (0, 16):
                    flux[max(0, fi - 1) : min(n_frames, fi + 2)] = 3.5
                for lane in lanes:
                    # Make every 16th step a clean 200ms LN
                    if s_idx == 8 and lane == lanes[0]:
                        notes.append(ManiaNote(lane=lane, start_time_ms=t_i, end_time_ms=t_i + 200, is_ln=True))
                    else:
                        notes.append(ManiaNote(lane=lane, start_time_ms=t_i, end_time_ms=t_i, is_ln=False))
            t_cur += step_ms

    tps = [TimingPoint(time_ms=1000.0, beat_length=beat_ms, meter=4, uninherited=True)]
    return ManiaBeatmap(keycount=4, notes=notes, timing_points=tps), centroid, flux


def test_clean_chart_passes_all_feasibility_redlines() -> None:
    bm, cent, flux = _make_clean_4k_beatmap()
    res = evaluate_beatmap_playability(bm, audio_centroid_100hz=cent, audio_flux_100hz=flux)
    feas = res["feasibility"]
    typ = res["typicality"]

    assert feas["pass_all"] is True, f"Clean chart failed feasibility: {feas}"
    assert abs(feas["grid_phase_offset_ms"]) <= 2.0
    assert feas["snap_rate_6ms"] >= 0.99
    assert feas["bullet_85_rate"] == 0.0
    assert feas["micro_ln_rate"] == 0.0
    assert feas["loop_collapse_detected"] is False
    assert typ["pr_correlation"] is not None and typ["pr_correlation"] > 0.35
    assert typ["run_head_onset_z"] is not None and typ["run_head_onset_z"] > 1.0
    assert typ["reciprocity"] > 0.30


def test_corruption_1_timing_jitter_and_2_global_phase_shift() -> None:
    bm, _, _ = _make_clean_4k_beatmap()

    # Corruption 1: random ±22ms timing jitter
    rng = np.random.default_rng(7)
    bm_jitter = copy.deepcopy(bm)
    for n in bm_jitter.notes:
        shift = int(rng.choice([-22, -18, 18, 22]))
        n.start_time_ms = max(0, n.start_time_ms + shift)
        if n.end_time_ms is not None:
            n.end_time_ms = max(n.start_time_ms + 80, n.end_time_ms + shift)
    ev_j = evaluate_beatmap_playability(bm_jitter)
    assert ev_j["feasibility"]["pass_timing_p99"] is False
    assert ev_j["feasibility"]["snap_rate_6ms"] < 0.20
    assert ev_j["feasibility"]["pass_all"] is False

    # Corruption 2: global +30ms phase offset (every note shifted uniformly off beat grid!)
    bm_shift = copy.deepcopy(bm)
    for n in bm_shift.notes:
        n.start_time_ms += 30
        if n.end_time_ms is not None:
            n.end_time_ms += 30
    ev_s = evaluate_beatmap_playability(bm_shift)
    assert abs(ev_s["feasibility"]["grid_phase_offset_ms"] - 30.0) <= 2.5
    assert ev_s["feasibility"]["pass_phase_offset"] is False
    assert ev_s["feasibility"]["pass_all"] is False


def test_corruption_3_bullets_and_4_micro_lns() -> None:
    bm, _, _ = _make_clean_4k_beatmap()

    # Corruption 3: inject 45ms same-lane bullets into 15% of notes
    bm_bul = copy.deepcopy(bm)
    extra = [
        ManiaNote(lane=n.lane, start_time_ms=n.start_time_ms + 45, end_time_ms=n.start_time_ms + 45, is_ln=False)
        for n in bm.notes[::6]
    ]
    bm_bul.notes.extend(extra)
    ev_b = evaluate_beatmap_playability(bm_bul, target_is_jack=False)
    assert ev_b["feasibility"]["bullet_85_rate"] > 0.08
    assert ev_b["feasibility"]["pass_bullet"] is False
    assert ev_b["feasibility"]["pass_all"] is False

    # Corruption 4: shorten all LNs to 20ms micro-LNs
    bm_mln = copy.deepcopy(bm)
    for n in bm_mln.notes:
        if n.is_ln:
            n.end_time_ms = n.start_time_ms + 20
    ev_m = evaluate_beatmap_playability(bm_mln)
    assert ev_m["feasibility"]["micro_ln_rate"] == 1.0
    assert ev_m["feasibility"]["pass_micro_ln"] is False
    assert ev_m["feasibility"]["pass_all"] is False


def test_corruption_5_loop_collapse_and_6_density_spike_and_pr_scramble() -> None:
    bm, cent, flux = _make_clean_4k_beatmap()
    clean_ev = evaluate_beatmap_playability(bm, audio_centroid_100hz=cent, audio_flux_100hz=flux)

    # Corruption 5: L=16, R=6 exact loop collapse
    loop_notes: list[ManiaNote] = []
    pat16 = [0, 1, 2, 3, 2, 1, 0, 2, 1, 3, 0, 3, 1, 2, 3, 0]
    for r in range(6):
        for j, lane in enumerate(pat16):
            t_i = 1000 + (r * 16 + j) * 100
            loop_notes.append(ManiaNote(lane=lane, start_time_ms=t_i, end_time_ms=t_i, is_ln=False))
    bm_loop = ManiaBeatmap(keycount=4, notes=loop_notes, timing_points=bm.timing_points)
    ev_l = evaluate_beatmap_playability(bm_loop)
    assert ev_l["feasibility"]["loop_collapse_detected"] is True
    assert ev_l["feasibility"]["pass_no_loop_collapse"] is False
    assert ev_l["feasibility"]["pass_all"] is False

    # Verify anti-hack GRPO reward strictly penalizes loop collapse vs clean chart
    from liquid_mania.protocol.events import beatmap_to_events

    ev_c_struct = beatmap_to_events(bm, num_frames=4200)[0]
    ev_l_struct = beatmap_to_events(bm_loop, num_frames=1600)[0]
    r_clean, _ = compute_playability_reward(ev_c_struct.timestamps_ms, ev_c_struct.lane_states, dominant_bpm=150.0)
    r_loop, parts_l = compute_playability_reward(ev_l_struct.timestamps_ms, ev_l_struct.lane_states, dominant_bpm=150.0)
    assert parts_l["p_loop_collapse"] < -1.0
    assert r_clean > r_loop + 1.0

    # Corruption 6a: PR-destroying lane scramble
    rng = np.random.default_rng(123)
    bm_scr = copy.deepcopy(bm)
    for n in bm_scr.notes:
        n.lane = int(rng.integers(0, 4))
    ev_scr = evaluate_beatmap_playability(bm_scr, audio_centroid_100hz=cent, audio_flux_100hz=flux)
    assert ev_scr["typicality"]["pr_correlation"] is not None
    assert ev_scr["typicality"]["pr_correlation"] < clean_ev["typicality"]["pr_correlation"] - 0.25

    # Corruption 6b: local 1-second density spike (52 notes in 1s)
    bm_spk = copy.deepcopy(bm)
    for j in range(52):
        bm_spk.notes.append(ManiaNote(lane=j % 4, start_time_ms=15000 + j * 18, end_time_ms=15000 + j * 18, is_ln=False))
    ev_spk = evaluate_beatmap_playability(bm_spk)
    assert ev_spk["feasibility"]["peak_nps"] >= 50.0
    assert ev_spk["feasibility"]["pass_density_spike"] is False


def test_audio_contribution_score_formula() -> None:
    assert abs(compute_audio_contribution_score(0.8, 0.2, 1.0) - 0.75) < 1e-4
    assert compute_audio_contribution_score(0.3, 0.3, 1.0) == 0.0
    assert compute_audio_contribution_score(0.5, 0.5, 0.5) == 0.0
