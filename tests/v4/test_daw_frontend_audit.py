"""Unit tests for Gate G0.5 DAW Ground-Truth Frontend Audit Bench (fast CPU < 10 s)."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import struct

import numpy as np
import pytest
from scipy.signal import butter, sosfiltfilt
import soundfile as sf

from liquid_mania.v4.dataset import daw_frontend_audit as dfa
from liquid_mania.v4.model import cochlear_async


# ---------------------------------------------------------------------------
# 1. AST & Zero-Leakage Hygiene
# ---------------------------------------------------------------------------


def test_daw_frontend_audit_ast_isolation() -> None:
    """Ensure daw_frontend_audit.py has zero forbidden or module-level heavy imports."""
    fpath = Path(__file__).resolve().parents[2] / "src" / "liquid_mania" / "v4" / "dataset" / "daw_frontend_audit.py"
    tree = ast.parse(fpath.read_text(encoding="utf-8"), filename=str(fpath))

    banned_anywhere = {"ncps", "beat_this", "torchaudio", "audio_separator", "liquid_mania.inference"}
    lazy_only_top = {"torch", "demucs", "huggingface_hub"}

    for node in ast.walk(tree):
        mods = (
            [a.name for a in node.names]
            if isinstance(node, ast.Import)
            else ([node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
        )
        for mod in mods:
            root = mod.split(".")[0]
            assert mod not in banned_anywhere and root not in banned_anywhere, f"Banned import {mod!r}"

    for node in tree.body:
        mods = (
            [a.name for a in node.names]
            if isinstance(node, ast.Import)
            else ([node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
        )
        for mod in mods:
            assert mod.split(".")[0] not in lazy_only_top, f"Module-level heavy import {mod!r}"


@pytest.fixture(scope="module")
def synthetic_suite() -> list[dfa.AuditTrack]:
    return dfa.build_synthetic_stress_suite(seed=4405)


# ---------------------------------------------------------------------------
# 2. Deterministic 6-Fixture Synthetic Stress Suite Verification
# ---------------------------------------------------------------------------


def test_synthetic_stress_suite_determinism_and_physical_properties(
    synthetic_suite: list[dfa.AuditTrack],
) -> None:
    suite_a = synthetic_suite
    suite_b = dfa.build_synthetic_stress_suite(seed=4405)

    expected_ids = [
        "syn_hardstyle_masked_fills",
        "syn_speedcore_triplet_rolls",
        "syn_dense_arp_under_bass",
        "syn_abrupt_brakes",
        "syn_vocal_chops_and_silent_guard",
        "syn_accent_velocity_ladder",
    ]
    assert [t.track_id for t in suite_a] == expected_ids
    assert [t.track_id for t in suite_b] == expected_ids

    # Exact bit-for-bit determinism across runs
    for ta, tb in zip(suite_a, suite_b):
        assert np.array_equal(ta.mix_stereo_48k, tb.mix_stereo_48k)
        assert ta.events == tb.events

    by_id = {t.track_id: t for t in suite_a}

    # Fixture 1: kick-only beats have minimal >200 Hz energy, -6 dB & -9 dB fills present, vocals silent
    f1 = by_id["syn_hardstyle_masked_fills"]
    assert len(f1.kick_only_times_ms) >= 6
    assert any("masked_fill" in e.tags for e in f1.events)
    assert any("masked_fill_9db" in e.tags for e in f1.events)
    assert np.max(np.abs(f1.gt_stems_mono_48k["vocals"])) == 0.0
    # Verify kick spectral purity (above 200 Hz is >20 dB below kick peak)
    sos_hi = butter(4, [200.0, 2500.0], btype="bandpass", fs=48000, output="sos")
    kick_mid = sosfiltfilt(sos_hi, f1.gt_stems_mono_48k["kick"].astype(np.float64))
    ratio_db = 20.0 * np.log10(max(float(np.sqrt(np.mean(kick_mid**2))), 1e-12) / max(float(np.sqrt(np.mean(f1.gt_stems_mono_48k["kick"] ** 2))), 1e-12))
    assert ratio_db < -20.0, f"Synthetic kick has unexpected snare-band energy: {ratio_db:.1f} dB"

    # Fixture 2: speedcore rolls cover 1/4 (62.5ms), 1/6 (41.7ms), and 1/8 (31.25ms)
    f2 = by_id["syn_speedcore_triplet_rolls"]
    labels = {rp.subdivision_label for rp in f2.roll_pairs}
    assert {"1/4_62.5ms", "1/6_41.7ms", "1/8_31.25ms"}.issubset(labels)
    assert len(f2.roll_pairs) >= 24

    # Fixture 3: melody attacks + foreground + non-drum bleed probes
    f3 = by_id["syn_dense_arp_under_bass"]
    assert sum(1 for e in f3.events if "melody_attack" in e.tags) >= 40
    assert sum(1 for e in f3.events if "foreground_melody" in e.tags) >= 20
    assert sum(1 for e in f3.events if "non_drum_bleed_probe" in e.tags) >= 16

    # Fixture 4: abrupt brakes drop to exact digital 0.0 inside every brake window
    f4 = by_id["syn_abrupt_brakes"]
    assert len(f4.brake_windows) >= 6
    for bw in f4.brake_windows:
        s0 = int(round((bw.t_stop_ms + 1.0) * 48.0))
        s1 = int(round((bw.t_resume_ms - 1.0) * 48.0))
        assert float(np.max(np.abs(f4.mix_stereo_48k[:, s0:s1]))) == 0.0

    # Fixture 5: vocal chops + silent instrumental & drumless break
    f5 = by_id["syn_vocal_chops_and_silent_guard"]
    assert sum(1 for e in f5.events if "vocal_attack" in e.tags) >= 15
    assert any(s.stem == "vocals" for s in f5.silent_sections)
    assert any(s.stem == "drums" for s in f5.silent_sections)

    # Fixture 6: all 4 accent velocity tiers present
    f6 = by_id["syn_accent_velocity_ladder"]
    tiers = {e.accent_tier for e in f6.events if e.accent_tier is not None}
    assert tiers == {0, 1, 2, 3}


# ---------------------------------------------------------------------------
# 3. Dual-Master Loudness & Zero-Lag MP3 Round-Trip
# ---------------------------------------------------------------------------


def test_dual_master_lufs_and_zero_lag_mp3_roundtrip(
    tmp_path: Path,
    synthetic_suite: list[dfa.AuditTrack],
) -> None:
    raw_mix = synthetic_suite[0].mix_stereo_48k[:, 48000 * 2 : 48000 * 6]  # 4 s active hardstyle fill section

    dyn = dfa.render_dynamic_master(raw_mix, target_lufs=-14.0)
    bw = dfa.render_brickwall_master(raw_mix, target_lufs=-5.0)
    lufs_dyn = dfa.measure_lufs(dyn)
    lufs_bw = dfa.measure_lufs(bw)

    assert -14.5 <= lufs_dyn <= -13.5, f"Dynamic master LUFS out of range: {lufs_dyn:.2f}"
    assert -5.5 <= lufs_bw <= -4.5, f"Brickwall master LUFS out of range: {lufs_bw:.2f}"
    assert float(np.max(np.abs(bw))) <= 0.98

    # Verify MP3 round-trip introduces 0.0 ms timing lag on an impulse
    imp = np.zeros((2, 48000 * 2), dtype=np.float32)
    imp[:, 48000] = 0.85
    st44, mono48 = dfa.mp3_roundtrip_stereo_44k1_and_mono_48k(imp, tmp_dir=tmp_path, tag="imp_test")
    assert st44.ndim == 2 and st44.shape[0] == 2
    assert mono48.shape == (48000 * 2,)
    pk = int(np.argmax(np.abs(mono48)))
    assert abs(pk - 48000) <= 2, f"MP3 round-trip shifted impulse by {pk - 48000} samples"
    # Temp files cleaned up
    assert not list(tmp_path.glob("imp_test_*"))


# ---------------------------------------------------------------------------
# 4. Pure-Python MIDI Parser & Real DAW Discovery
# ---------------------------------------------------------------------------


def _write_test_midi(path: Path) -> None:
    """Write a minimal Format-1 SMF with 120 BPM (tick 0) -> 200 BPM (tick 480), drums + lead."""
    def _vlq(n: int) -> bytes:
        out = [n & 0x7F]
        n >>= 7
        while n:
            out.append((n & 0x7F) | 0x80)
            n >>= 7
        return bytes(reversed(out))

    # Track 0: tempo map (tpq=480; 120 BPM = 500000 us/q, at tick 480 -> 200 BPM = 300000 us/q)
    t0 = b"".join([
        _vlq(0), b"\xFF\x51\x03", (500_000).to_bytes(3, "big"),
        _vlq(480), b"\xFF\x51\x03", (300_000).to_bytes(3, "big"),
        _vlq(0), b"\xFF\x2F\x00",
    ])
    # Track 1: Drums on channel 9 (kick at tick 0 = 0ms, snare at tick 480 = 500ms, kick at tick 960 = 800ms)
    t1 = b"".join([
        _vlq(0), b"\xFF\x03\x05Drums",
        _vlq(0), b"\x99\x24\x7F",  # kick 36 @ 0 ms
        _vlq(480), b"\x99\x26\x64",  # snare 38 @ 500 ms
        _vlq(480), b"\x99\x24\x7F",  # kick 36 @ 800 ms (at 200 BPM, 480 ticks = 300 ms)
        _vlq(0), b"\xFF\x2F\x00",
    ])
    # Track 2: Lead synth on channel 0 (note 69 @ tick 240 = 250 ms)
    t2 = b"".join([
        _vlq(0), b"\xFF\x03\x0ALead Synth",
        _vlq(240), b"\x90\x45\x70",  # A4 @ 250 ms
        _vlq(0), b"\xFF\x2F\x00",
    ])

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        return tag + struct.pack(">I", len(payload)) + payload

    hdr = _chunk(b"MThd", struct.pack(">HHH", 1, 3, 480))
    path.write_bytes(hdr + _chunk(b"MTrk", t0) + _chunk(b"MTrk", t1) + _chunk(b"MTrk", t2))


def test_midi_parser_and_daw_bench_autodiscovery(tmp_path: Path) -> None:
    mid_path = tmp_path / "demo.mid"
    _write_test_midi(mid_path)
    evs = dfa.parse_midi_onsets(mid_path)
    assert len(evs) == 4
    assert evs[0].sub_role == "kick" and abs(evs[0].time_ms - 0.0) < 1e-3
    assert evs[1].stem == "other" and abs(evs[1].time_ms - 250.0) < 1e-3
    assert evs[2].sub_role == "snare" and abs(evs[2].time_ms - 500.0) < 1e-3
    assert evs[3].sub_role == "kick" and abs(evs[3].time_ms - 800.0) < 1e-3

    # Build miniature real DAW folder with manifest.json + unlisted subfolder
    bench = tmp_path / "daw_bench"
    t1_dir = bench / "real_manifest_track"
    t2_dir = bench / "real_unlisted_user_daw"
    t1_dir.mkdir(parents=True)
    t2_dir.mkdir(parents=True)

    sr = 48000
    n = sr * 2
    rng = np.random.default_rng(7)
    kick = np.zeros((2, n), dtype=np.float32)
    snare = np.zeros((2, n), dtype=np.float32)
    other = np.zeros((2, n), dtype=np.float32)
    dfa._place_stereo(kick, dfa._synth_kick(0.18), int(0.500 * sr), 0.9)
    dfa._place_stereo(snare, dfa._synth_snare(rng, 0.14), int(1.000 * sr), 0.85)
    dfa._place_stereo(other, dfa._synth_lead_arp(660.0, 0.18), int(1.500 * sr), 0.75)
    mix = kick + snare + other

    for d in (t1_dir, t2_dir):
        sf.write(str(d / "kick.wav"), kick.T, sr)
        sf.write(str(d / "snare.wav"), snare.T, sr)
        sf.write(str(d / "other.wav"), other.T, sr)
        sf.write(str(d / "mix_dynamic.wav"), mix.T, sr)

    manifest = {
        "tracks": [
            {
                "track_id": "real_manifest_track",
                "dir": "real_manifest_track",
                "genre": "EDM",
                "bpm": 120.0,
                "mix_dynamic": "mix_dynamic.wav",
            }
        ]
    }
    (bench / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    discovered = dfa.discover_daw_bench_tracks(bench)
    ids = {t.track_id for t in discovered}
    assert ids == {"real_manifest_track", "real_unlisted_user_daw"}
    for t in discovered:
        k_times = [e.time_ms for e in t.events if e.sub_role == "kick"]
        s_times = [e.time_ms for e in t.events if e.sub_role == "snare"]
        o_times = [e.time_ms for e in t.events if e.stem == "other"]
        assert any(abs(x - 500.0) <= 3.0 for x in k_times), f"kick onset missed: {k_times}"
        assert any(abs(x - 1000.0) <= 3.0 for x in s_times), f"snare onset missed: {s_times}"
        assert any(abs(x - 1500.0) <= 3.0 for x in o_times), f"other onset missed: {o_times}"
        assert any("non_drum_bleed_probe" in e.tags for e in t.events if e.stem == "other")


# ---------------------------------------------------------------------------
# 5. Honest Gate Scoring (Oracle Perfect Tensor PASS vs Corrupted Tensor FAIL)
# ---------------------------------------------------------------------------


def _build_synthetic_429d_tensor(track: dfa.AuditTrack, *, corrupt: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Build an ideal (or deliberately corrupted) 429D acoustic_u tensor to verify metric math."""
    cmap = dfa.resolve_channel_map("v4.4", "D1")
    n_frames = int(track.duration_ms / 10.0) + 1
    times_ms = np.arange(n_frames, dtype=np.float64) * 10.0
    u = np.zeros((n_frames, 429), dtype=np.float32)

    lag_shift = 4.2 if corrupt else 0.0

    for ev in track.events:
        t_eff = ev.time_ms + lag_shift
        k = int(round(t_eff / 10.0))
        if not (0 <= k < n_frames):
            continue
        delta = np.clip((t_eff - times_ms[k]) / 5.0, -1.0, 1.0)
        strength = 1.8 * ev.velocity + 0.4
        if ev.accent_tier is not None:
            # Tier 0..3 strictly increasing unless corrupted (inverted!)
            tier_val = (3 - ev.accent_tier) if corrupt else ev.accent_tier
            strength = 0.6 + 0.7 * tier_val

        u[k, cmap["mix_slope"]] = strength
        u[k, cmap["peak_offset_mix"]] = delta

        if ev.stem == "drums":
            u[k, cmap["drums_slope"]] = strength
            u[k, cmap["peak_offset_drums"]] = delta
            if ev.sub_role == "kick":
                u[k, cmap["drums_kick_slope"]] = strength
                u[k, cmap["drums_kick_env"]] = 2.0
            elif ev.sub_role in ("snare", "tom"):
                u[k, cmap["drums_snare_slope"]] = strength
                u[k, cmap["drums_snare_env"]] = -0.3 if corrupt else 2.1
            if ev.accent_tier == 3:
                u[k, cmap["drums_hat_slope"]] = strength
                u[k, cmap["drums_kick_slope"]] = strength
        elif ev.stem == "other":
            u[k, cmap["other_slope"]] = 1.6
            u[k, cmap["peak_offset_other"]] = delta
        elif ev.stem == "vocals":
            u[k, cmap["vocals_slope"]] = 1.6
            u[k, cmap["peak_offset_vocals"]] = delta

    if corrupt:
        # Inject roll smearing, brake ghost ringing, kick->snare leak, bleed, and silent-stem noise
        for rp in track.roll_pairs:
            k1 = int(round(rp.t1_ms / 10.0))
            k2 = int(round(rp.t2_ms / 10.0))
            u[min(k1, k2) : max(k1, k2) + 1, cmap["drums_snare_slope"]] = 1.8
            u[min(k1, k2) : max(k1, k2) + 1, cmap["drums_kick_slope"]] = 1.8
        for bw in track.brake_windows:
            kg = int(round((bw.t_stop_ms + 60.0) / 10.0))
            if 0 <= kg < n_frames:
                u[kg, cmap["mix_slope"]] = 1.5
        for tk in track.kick_only_times_ms:
            kk = int(round(tk / 10.0))
            if 0 <= kk < n_frames:
                u[kk, cmap["drums_snare_slope"]] = 1.2
        for ev in track.events:
            if "non_drum_bleed_probe" in ev.tags:
                kb = int(round(ev.time_ms / 10.0))
                if 0 <= kb < n_frames:
                    u[kb, cmap["drums_slope"]] = 1.4
        # Silent vocals noise explosion
        if float(np.max(np.abs(track.gt_stems_mono_48k["vocals"]))) == 0.0:
            u[10, cmap["vocals_fast"]] = 1.1
    return times_ms, u


def test_gate_metrics_pass_oracle_and_catch_all_corruptions(
    synthetic_suite: list[dfa.AuditTrack],
) -> None:
    suite = synthetic_suite
    cmap = dfa.resolve_channel_map("v4.4", "D1")

    for corrupt in (False, True):
        pooled: dict[str, list] = {}
        drifts: list[float] = []
        for trk in suite:
            times_ms, u = _build_synthetic_429d_tensor(trk, corrupt=corrupt)
            _, rb, _ = dfa.evaluate_track_metrics(trk, times_ms, u, master_type="dynamic", cmap=cmap)
            for k, vals in rb["acc"].items():
                pooled.setdefault(k, []).extend(vals)
            if rb["phase_drift_ms"] is not None:
                drifts.append(rb["phase_drift_ms"])
        metrics = dfa._summarize_accumulators(pooled, phase_drifts=drifts, is_real_daw=False)
        passed, failures = dfa.evaluate_gate_thresholds(metrics)
        if not corrupt:
            assert passed, f"Oracle perfect 429D tensor unexpectedly failed Gate G0.5: {failures}"
            assert metrics["onset_lag_median_ms"] <= 0.05
            assert metrics["subframe_peak_offset_mae_ms"] <= 0.05
            assert metrics["primary_kick_recall_10ms"] == 1.0
            assert metrics["primary_snare_clap_recall_10ms"] == 1.0
            assert metrics["masked_fill_recall_15ms"] == 1.0
            assert metrics["fast_roll_separation_rate"] == 1.0
            assert metrics["accent_tier_pairwise_acc"] == 1.0
            assert metrics["brake_stop_clean_rate"] == 1.0
            assert metrics["stem_bleed_false_alarm"] == 0.0
            assert metrics["kick_to_snare_leakage"] == 0.0
            assert metrics["silent_stem_noise_ceiling"] == 0.0
        else:
            assert not passed
            fail_str = " | ".join(failures)
            for expected_key in (
                "onset_lag_median_ms",
                "fast_roll_separation_rate",
                "accent_tier_pairwise_acc",
                "brake_stop_clean_rate",
                "stem_bleed_false_alarm",
                "kick_to_snare_leakage",
                "active_snare_z_min",
                "silent_stem_noise_ceiling",
            ):
                assert expected_key in fail_str, f"Expected corruption failure {expected_key!r} missing from: {fail_str}"


# ---------------------------------------------------------------------------
# 6. End-to-End Fast CPU Harness Smoke Test (Mock Separator + JSON + Raw Slices MD)
# ---------------------------------------------------------------------------


def test_end_to_end_audit_runner_and_raw_slice_markdown(tmp_path: Path) -> None:
    """Run full orchestrator on CPU (< 5 s) with mock separator and validate JSON + MD outputs."""
    # Mock separator returning lightweight band-split stems purely from stereo_44k1 (zero GT access!)
    def _mock_sep(stereo_44k1: np.ndarray, target_len_48k: int) -> np.ndarray:
        mono44 = stereo_44k1.mean(axis=0).astype(np.float32)
        idx = np.linspace(0, max(0, mono44.size - 1), target_len_48k, dtype=np.float32)
        base = np.interp(idx, np.arange(mono44.size, dtype=np.float32), mono44).astype(np.float32)
        # 4 stems: drums, bass, vocals, other (purely derived from mix)
        return np.stack([base * 0.7, base * 0.3, np.zeros_like(base), base * 0.5], axis=0)

    fv = "v4.4" if "v4.4" in cochlear_async.FRONTEND_VERSIONS else "v4.2"
    out_json = tmp_path / "daw_frontend_audit_round1.json"
    out_md = tmp_path / "daw_g05_raw_slices_round1.md"

    # Run on a tiny 1-track synthetic bench folder so CPU execution completes in ~2 seconds
    bench = tmp_path / "bench"
    tdir = bench / "mini_real"
    tdir.mkdir(parents=True)
    sr = 48000
    n = sr * 2
    rng = np.random.default_rng(11)
    kick = np.zeros((2, n), dtype=np.float32)
    snare = np.zeros((2, n), dtype=np.float32)
    dfa._place_stereo(kick, dfa._synth_kick(0.15), int(0.4 * sr), 0.9)
    dfa._place_stereo(snare, dfa._synth_snare(rng, 0.12), int(0.9 * sr), 0.85)
    mix = kick + snare
    sf.write(str(tdir / "kick.wav"), kick.T, sr)
    sf.write(str(tdir / "snare.wav"), snare.T, sr)
    sf.write(str(tdir / "mix_dynamic.wav"), mix.T, sr)

    report = dfa.run_gate_g05_audit(
        round_num=1,
        bench_dir=bench,
        june_audio_path=None,
        out_report=out_json,
        out_raw_slices=out_md,
        tmp_dir=tmp_path / "tmp",
        frontend_version=fv,
        include_synthetic=False,
        skip_mp3_codec=True,
        separator_fn=_mock_sep,
    )

    assert out_json.is_file()
    assert out_md.is_file()
    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed["round"] == 1
    assert parsed["llm_forensic_signoff"] == "PENDING_LLM_REVIEW"
    assert "real_daw_multitracks" in parsed["suites"]
    assert "dynamic" in parsed["suites"]["real_daw_multitracks"]
    assert "brickwall_mp3" in parsed["suites"]["real_daw_multitracks"]
    assert report["dsp_params"]["frontend_version"] == fv

    md_text = out_md.read_text(encoding="utf-8")
    assert "# Gate G0.5 Raw-Signal Forensic Slices — Round 1" in md_text
    assert "| t_k | mix_s | drm_s |" in md_text
    assert "2 ms Envelope Strip" in md_text


# ---------------------------------------------------------------------------
# 7. Verifier B1-B3 Strictness Regression Tests
# ---------------------------------------------------------------------------


def test_verifier_b1_b2_b3_strictness_fixes(tmp_path: Path) -> None:
    # B3a: empty "tags": [] in manifest dict falls back to default role tags
    parsed = dfa._parse_manifest_events({"kick": [{"t_ms": 500.0, "tags": []}], "snare": [{"t_ms": 1000.0, "tags": []}]})
    assert len(parsed) == 2
    assert "primary_kick" in parsed[0].tags
    assert "primary_snare" in parsed[1].tags

    # B2 & B3b: manifest pure_nondrum_onsets_ms rejects timestamps over active drums,
    # and sparse MIDI kick track supplements missing dry-stem kicks
    bench = tmp_path / "b23_bench"
    tdir = bench / "sparse_midi_track"
    tdir.mkdir(parents=True)
    sr = 48000
    n = sr * 3
    drums = np.zeros((2, n), dtype=np.float32)
    other = np.zeros((2, n), dtype=np.float32)
    # 3 real kicks at 400ms, 1000ms, 1600ms (MIDI will only list 400ms!)
    for t_s in (0.4, 1.0, 1.6):
        dfa._place_stereo(drums, dfa._synth_kick(0.16), int(t_s * sr), 0.9)
    # Pure non-drum attack at 2400ms (drums completely silent!)
    dfa._place_stereo(other, dfa._synth_lead_arp(660.0, 0.16), int(2.4 * sr), 0.7)
    mix = drums + other
    sf.write(str(tdir / "drums.wav"), drums.T, sr)
    sf.write(str(tdir / "other.wav"), other.T, sr)
    sf.write(str(tdir / "mix_dynamic.wav"), mix.T, sr)

    # Sparse MIDI with only 1 kick at 400 ms (480 ticks @ 120 BPM = 500 ms; 384 ticks = 400 ms)
    def _vlq(v: int) -> bytes:
        out = [v & 0x7F]
        v >>= 7
        while v:
            out.append((v & 0x7F) | 0x80)
            v >>= 7
        return bytes(reversed(out))

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        return tag + struct.pack(">I", len(payload)) + payload

    t0 = _vlq(0) + b"\xFF\x51\x03" + (500_000).to_bytes(3, "big") + _vlq(0) + b"\xFF\x2F\x00"
    t1 = _vlq(384) + b"\x99\x24\x7F" + _vlq(0) + b"\xFF\x2F\x00"
    (tdir / "notes.mid").write_bytes(_chunk(b"MThd", struct.pack(">HHH", 1, 2, 480)) + _chunk(b"MTrk", t0) + _chunk(b"MTrk", t1))

    manifest = {
        "tracks": [
            {
                "track_id": "sparse_midi_track",
                "dir": "sparse_midi_track",
                "mix_dynamic": "mix_dynamic.wav",
                "midi_path": "notes.mid",
                # 1000.0 ms sits right on top of a loud kick (MUST be rejected by B2!); 2400.0 ms is genuinely drumless!
                "pure_nondrum_onsets_ms": [1000.0, 2400.0],
                "silent_intervals_ms": {"drums": [[2100.0, 2900.0]]},
            }
        ]
    }
    (bench / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    tracks = dfa.discover_daw_bench_tracks(bench)
    assert len(tracks) == 1
    trk = tracks[0]
    kick_ts = sorted(e.time_ms for e in trk.events if e.sub_role == "kick")
    assert len(kick_ts) == 3, f"Expected MIDI + 2 supplemented dry kicks, got {kick_ts}"
    bleed_ts = [e.time_ms for e in trk.events if "non_drum_bleed_probe" in e.tags]
    assert not any(abs(t - 1000.0) < 30.0 for t in bleed_ts), f"Active drum timestamp leaked into bleed probes: {bleed_ts}"
    assert any(abs(t - 2400.0) < 15.0 for t in bleed_ts), f"Valid drumless probe missing: {bleed_ts}"

    # B1: SilentSectionGT MUST populate silent_stem_noise_ceiling for BOTH |stem_fast| AND stem_slope
    cmap = dfa.resolve_channel_map("v4.4", "D1")
    times_ms = np.arange(301, dtype=np.float64) * 10.0
    u = np.zeros((301, 429), dtype=np.float32)
    u[250, cmap["drums_fast"]] = -0.75  # spike in |stem_fast| inside silent_intervals_ms [2100, 2900]
    summary, _, diags = dfa.evaluate_track_metrics(trk, times_ms, u, master_type="dynamic", cmap=cmap)
    assert summary["silent_stem_noise_ceiling"] is not None
    assert summary["silent_stem_noise_ceiling"] >= 0.74
    passed, fails = dfa.evaluate_gate_thresholds(summary)
    assert not passed and any("silent_stem_noise_ceiling" in f for f in fails)
    assert any(d.kind == "silent_noise" for d in diags)

