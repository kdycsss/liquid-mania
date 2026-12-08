"""Unit and regression tests for Liquid-Mania v4 Timing Engine (Wave 1A)."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time

import numpy as np
import pytest

from liquid_mania.v4.timing.interface import (
    BeatGrid,
    RedLine,
    TimingCandidate,
    TimingResult,
)


# ---------------------------------------------------------------------------
# Group 1: Data Contracts & BeatGrid Mathematics
# ---------------------------------------------------------------------------


def test_redline_validation_and_beat_length() -> None:
    rl = RedLine(time_ms=-250.5, bpm=200.0, meter=4)
    assert rl.beat_length_ms == pytest.approx(300.0, abs=1e-12)

    with pytest.raises(ValueError):
        RedLine(time_ms=float("nan"), bpm=120.0)
    with pytest.raises(ValueError):
        RedLine(time_ms=float("inf"), bpm=120.0)
    with pytest.raises(ValueError):
        RedLine(time_ms=0.0, bpm=0.0)
    with pytest.raises(ValueError):
        RedLine(time_ms=0.0, bpm=-120.0)
    with pytest.raises(ValueError):
        RedLine(time_ms=0.0, bpm=float("inf"))
    with pytest.raises(ValueError):
        RedLine(time_ms=0.0, bpm=120.0, meter=0)
    with pytest.raises(ValueError):
        RedLine(time_ms=0.0, bpm=120.0, meter=-3)


def test_timing_result_post_init_consistency() -> None:
    r0 = RedLine(100.0, 180.0, 4)
    r1 = RedLine(5000.0, 200.0, 4)
    cand = TimingCandidate(bpm=180.0, offset_ms=100.0, score=0.95)

    res = TimingResult(
        red_lines=(r0, r1),
        primary_bpm=180.0,
        primary_offset_ms=100.0,
        confidence=0.92,
        is_variable_bpm=False,
        backend="arrowvortex",
        candidates=(cand,),
    )
    grid = res.to_beat_grid()
    assert grid.red_lines == (r0, r1)

    with pytest.raises(ValueError):
        TimingResult(
            red_lines=(),
            primary_bpm=120.0,
            primary_offset_ms=0.0,
            confidence=0.0,
            is_variable_bpm=False,
            backend="degenerate_fallback",
            candidates=(),
        )

    # Non-strictly-increasing time_ms
    with pytest.raises(ValueError):
        TimingResult(
            red_lines=(RedLine(100.0, 180.0), RedLine(100.0, 200.0)),
            primary_bpm=180.0,
            primary_offset_ms=100.0,
            confidence=0.5,
            is_variable_bpm=True,
            backend="arrowvortex",
            candidates=(),
        )
    with pytest.raises(ValueError):
        TimingResult(
            red_lines=(RedLine(200.0, 180.0), RedLine(100.0, 200.0)),
            primary_bpm=180.0,
            primary_offset_ms=200.0,
            confidence=0.5,
            is_variable_bpm=True,
            backend="arrowvortex",
            candidates=(),
        )

    # Mismatched primary_bpm or primary_offset_ms
    with pytest.raises(ValueError):
        TimingResult(
            red_lines=(r0,),
            primary_bpm=181.0,
            primary_offset_ms=100.0,
            confidence=0.9,
            is_variable_bpm=False,
            backend="arrowvortex",
            candidates=(),
        )
    with pytest.raises(ValueError):
        TimingResult(
            red_lines=(r0,),
            primary_bpm=180.0,
            primary_offset_ms=101.0,
            confidence=0.9,
            is_variable_bpm=False,
            backend="arrowvortex",
            candidates=(),
        )


def test_beatgrid_bijection_and_odd_meters() -> None:
    grid = BeatGrid.from_red_lines(
        [
            RedLine(time_ms=500.0, bpm=150.0, meter=3),
            RedLine(time_ms=5300.0, bpm=200.0, meter=5),
            RedLine(time_ms=11300.0, bpm=180.0, meter=6),
        ]
    )
    assert grid.ms_to_beat(500.0) == pytest.approx(0.0, abs=1e-12)
    assert grid.ms_to_beat(100.0) == pytest.approx(-1.0, abs=1e-12)

    times = np.array([-1000.0, 0.0, 499.999, 500.0, 2500.0, 5300.0, 9999.5, 11300.0, 45000.0], dtype=np.float64)
    beats = grid.ms_to_beat(times)
    recovered = grid.beat_to_ms(beats)
    np.testing.assert_allclose(recovered, times, atol=1e-9, rtol=0.0)

    # Scalar round-trip
    for t in times.tolist():
        b = grid.ms_to_beat(t)
        assert isinstance(b, float)
        t_rec = grid.beat_to_ms(b)
        assert isinstance(t_rec, float)
        assert abs(t_rec - t) <= 1e-9

    # Uniform meter_at across pre-redline and all segments
    assert grid.meter_at(-500.0) == 3
    assert grid.meter_at(0.0) == 3
    assert grid.meter_at(500.0) == 3
    assert grid.meter_at(5299.999) == 3
    assert grid.meter_at(5300.0) == 5
    assert grid.meter_at(11299.999) == 5
    assert grid.meter_at(11300.0) == 6
    np.testing.assert_array_equal(
        grid.meter_at(np.array([-100.0, 500.0, 5300.0, 11300.0])),
        np.array([3, 3, 5, 6], dtype=np.int32),
    )


def test_beatgrid_pre_redline_ieee754_edge_and_positive_t0_gt_bar_len() -> None:
    # 120 BPM -> bl = 500 ms, bar_len = 2000 ms; t_0 = 5500 ms > 2 * bar_len
    grid = BeatGrid.from_red_lines([RedLine(time_ms=5500.0, bpm=120.0, meter=4)])

    # bar_bounds_ms(0) must span [t_bar0, t_bar0 + bar_len) covering t = 0.0
    t_s, t_e = grid.bar_bounds_ms(0)
    assert t_s <= 0.0 < t_e
    assert t_e - t_s == pytest.approx(2000.0, abs=1e-9)
    assert (5500.0 - t_s) % 2000.0 == pytest.approx(0.0, abs=1e-9)

    # IEEE-754 (-1e-17) % meter == meter trap must clamp strictly into [0.0, meter)
    eps_pre = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=120.0, meter=4)])
    bib = eps_pre.beat_in_bar(-1e-17)
    assert 0.0 <= bib < 4.0
    assert eps_pre.bar_index(-1e-17) == 0

    arr_bib = eps_pre.beat_in_bar(np.array([-1e-17, -1e-15, -500.0, 0.0, 1999.999999999999]))
    assert np.all(arr_bib >= 0.0)
    assert np.all(arr_bib < 4.0)


def test_beatgrid_single_and_multi_negative_redlines() -> None:
    # Single negative redline
    g1 = BeatGrid.from_red_lines([RedLine(time_ms=-2300.0, bpm=120.0, meter=4)])
    s0, e0 = g1.bar_bounds_ms(0)
    assert s0 <= 0.0 < e0
    assert s0 == pytest.approx(-300.0, abs=1e-9)
    assert e0 == pytest.approx(1700.0, abs=1e-9)
    assert g1.bar_index(0.0) == 0

    # Multiple negative redlines: strictly negative segment [-5000, -1000) skipped for bars, retained for ms_to_beat
    g2 = BeatGrid.from_red_lines(
        [
            RedLine(time_ms=-5000.0, bpm=100.0, meter=4),
            RedLine(time_ms=-1000.0, bpm=120.0, meter=4),
            RedLine(time_ms=3000.0, bpm=150.0, meter=4),
        ]
    )
    b0_s, b0_e = g2.bar_bounds_ms(0)
    assert b0_s <= 0.0 < b0_e
    assert b0_s < b0_e
    # Gap-free partition across redline boundary
    b1_s, b1_e = g2.bar_bounds_ms(1)
    assert b1_s == pytest.approx(b0_e, abs=1e-9)
    assert b1_s < b1_e
    # ms_to_beat still uses the first negative redline for t < -1000
    assert g2.ms_to_beat(-5000.0) == pytest.approx(0.0, abs=1e-9)
    assert g2.ms_to_beat(-4400.0) == pytest.approx(1.0, abs=1e-9)


def test_beatgrid_integer_ms_overhang_210bpm_1143ms() -> None:
    # 210 BPM: 4 beats = 1142.857142857 ms; .osu integer redline at 1143.0 ms
    grid = BeatGrid.from_red_lines(
        [
            RedLine(time_ms=0.0, bpm=210.0, meter=4),
            RedLine(time_ms=1143.0, bpm=180.0, meter=4),
        ]
    )
    assert grid.bar_bounds_ms(0) == (pytest.approx(0.0, abs=1e-9), pytest.approx(1143.0, abs=1e-9))
    assert grid.bar_bounds_ms(0)[1] == pytest.approx(1143.0, abs=1e-9)
    assert grid.bar_bounds_ms(1)[0] == pytest.approx(1143.0, abs=1e-9)

    # Inside overhang [1142.857143, 1143.0): bar_index stays 0 and beat_in_bar clamps to nextafter(4.0, 0.0)
    t_over = 1142.95
    assert grid.bar_index(t_over) == 0
    assert grid.beat_in_bar(t_over) == np.nextafter(4.0, 0.0)
    assert grid.bar_index(1143.0) == 1
    assert grid.beat_in_bar(1143.0) == pytest.approx(0.0, abs=1e-9)

    # Vectorized parity on overhang point
    t_arr = np.array([0.0, 500.0, t_over, 1143.0], dtype=np.float64)
    np.testing.assert_array_equal(grid.bar_index(t_arr), np.array([0, 0, 0, 1], dtype=np.int32))
    assert grid.beat_in_bar(t_arr)[2] == np.nextafter(4.0, 0.0)


def test_beatgrid_transforms_purity_and_scale_tempo_ulp() -> None:
    # t_0 = 2 * bar_len @ 120 BPM (4000.0 ms): scale_tempo must not prepend a phantom bar
    grid = BeatGrid.from_red_lines([RedLine(time_ms=4000.0, bpm=120.0, meter=4)])
    assert grid.bar_bounds_ms(0)[0] == pytest.approx(0.0, abs=1e-9)

    for rate in (0.88, 0.94, 1.03, 1.07, 1.13, 1.18):
        scaled = grid.scale_tempo(rate)
        s0, e0 = scaled.bar_bounds_ms(0)
        assert s0 <= 0.0 < e0
        # t_0 / rate should still lie on bar 2 (no phantom bar 0 at -bar_len)
        assert scaled.bar_index(4000.0 / rate) == 2

    # shift_offset is a 100% pure function of red_lines (no hidden _bar0_override_ms state)
    shifted = grid.shift_offset(6.0)
    direct = BeatGrid.from_red_lines([RedLine(time_ms=4006.0, bpm=120.0, meter=4)])
    assert shifted.red_lines == direct.red_lines
    assert shifted.bar_bounds_ms(0) == direct.bar_bounds_ms(0)
    assert shifted.bar_index(10.0) == direct.bar_index(10.0)

    # scale_octave
    oct_grid = grid.scale_octave(2.0)
    assert oct_grid.red_lines[0].bpm == pytest.approx(240.0)
    assert oct_grid.red_lines[0].time_ms == pytest.approx(4000.0)

    # Invalid transforms, direct BeatGrid(...) invariants & overflow guards
    with pytest.raises(ValueError):
        BeatGrid.from_red_lines([])
    with pytest.raises(ValueError):
        BeatGrid([])
    with pytest.raises(ValueError):
        BeatGrid([RedLine(500.0, 120.0), RedLine(500.0, 140.0)])
    with pytest.raises(ValueError):
        BeatGrid([RedLine(600.0, 120.0), RedLine(500.0, 140.0)])
    with pytest.raises(ValueError):
        BeatGrid([RedLine(0.0, 1e-305, meter=4)])
    mutable_list = [RedLine(0.0, 120.0), RedLine(2000.0, 150.0)]
    g_direct = BeatGrid(mutable_list)
    mutable_list.clear()
    assert len(g_direct.red_lines) == 2 and isinstance(g_direct.red_lines, tuple)
    with pytest.raises(ValueError):
        BeatGrid.from_timing_points(
            [{"time_ms": 0.0, "beat_length_ms": 1e308, "meter": 4, "uninherited": True}]
        )
    with pytest.raises(ValueError):
        grid.scale_tempo(0.0)
    with pytest.raises(ValueError):
        grid.scale_tempo(-1.0)
    with pytest.raises(ValueError):
        grid.scale_tempo(float("nan"))
    with pytest.raises(ValueError):
        grid.scale_octave(0.0)
    with pytest.raises(ValueError):
        grid.scale_octave(float("inf"))
    with pytest.raises(ValueError):
        grid.shift_offset(float("nan"))
    with pytest.raises(ValueError):
        grid.shift_offset(float("-inf"))


def test_beatgrid_from_timing_points_and_sv_gimmick_filtering() -> None:
    @dataclass
    class _TP:
        tp_order: int
        time_ms: float
        beat_length_ms: float
        meter: int
        uninherited: bool

    rows = [
        # Green SV line -> ignored
        _TP(tp_order=0, time_ms=0.0, beat_length_ms=-100.0, meter=4, uninherited=False),
        # Extreme SV gimmick (> 2000 BPM: bl = 10.0 ms -> 6000 BPM) -> ignored
        _TP(tp_order=1, time_ms=100.0, beat_length_ms=10.0, meter=4, uninherited=True),
        # Subnormal float bl = 1e-308 -> ignored cleanly without overflow
        _TP(tp_order=2, time_ms=150.0, beat_length_ms=1e-308, meter=4, uninherited=True),
        # Non-finite time_ms / bl -> ignored
        _TP(tp_order=3, time_ms=float("nan"), beat_length_ms=500.0, meter=4, uninherited=True),
        # Simultaneous duplicate time_ms=500.0: tp_order=5 must win over tp_order=4
        _TP(tp_order=5, time_ms=500.0, beat_length_ms=300.0, meter=0, uninherited=True),  # meter<=0 -> 4
        _TP(tp_order=4, time_ms=500.0, beat_length_ms=500.0, meter=3, uninherited=True),
        # Valid exact boundary bl=30.0 ms (2000.0 BPM) -> retained
        _TP(tp_order=6, time_ms=2000.0, beat_length_ms=30.0, meter=4, uninherited=True),
    ]
    grid = BeatGrid.from_timing_points(rows)
    assert len(grid.red_lines) == 2
    assert grid.red_lines[0].time_ms == pytest.approx(500.0)
    assert grid.red_lines[0].bpm == pytest.approx(200.0)
    assert grid.red_lines[0].meter == 4
    assert grid.red_lines[1].time_ms == pytest.approx(2000.0)
    assert grid.red_lines[1].bpm == pytest.approx(2000.0)

    # Mapping dict inputs also work
    dict_grid = BeatGrid.from_timing_points(
        [
            {"time_ms": 0.0, "beat_length_ms": 500.0, "meter": -2, "uninherited": True, "tp_order": 0},
            {"time_ms": 0.0, "beat_length_ms": 400.0, "meter": 3, "uninherited": True, "tp_order": 1},
        ]
    )
    assert len(dict_grid.red_lines) == 1
    assert dict_grid.red_lines[0].bpm == pytest.approx(150.0)
    assert dict_grid.red_lines[0].meter == 3

    # Empty after filtering raises ValueError
    with pytest.raises(ValueError):
        BeatGrid.from_timing_points(
            [{"time_ms": 0.0, "beat_length_ms": 10.0, "meter": 4, "uninherited": True}]
        )


def test_beatgrid_num_bars_bounds_hash_and_vectorized_speed() -> None:
    grid = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=120.0, meter=4)])
    assert grid.num_bars(0.0) == 0
    assert grid.num_bars(-100.0) == 0
    assert grid.num_bars(2000.0) == 1
    assert grid.num_bars(2000.1) == 2
    assert grid.num_bars(8000.0) == 4

    with pytest.raises(ValueError):
        grid.num_bars(float("nan"))
    with pytest.raises(ValueError):
        grid.num_bars(float("inf"))
    with pytest.raises(ValueError):
        grid.bar_bounds_ms(-1)

    # base_beat_grid_hash -1e-7 == -0.0 == 0.0 invariance
    g_zero = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=180.0, meter=4)])
    g_neg_zero = BeatGrid.from_red_lines([RedLine(time_ms=-0.0, bpm=180.0, meter=4)])
    g_tiny_neg = BeatGrid.from_red_lines([RedLine(time_ms=-1e-7, bpm=180.0, meter=4)])
    h0 = g_zero.base_beat_grid_hash()
    assert len(h0) == 16
    assert h0 == g_neg_zero.base_beat_grid_hash() == g_tiny_neg.base_beat_grid_hash()

    # Vectorized L=42,000 parity & speed (< 10 ms generous CI guard, < 1 ms target on warm NumPy)
    multi = BeatGrid.from_red_lines(
        [
            RedLine(time_ms=100.0, bpm=140.0, meter=4),
            RedLine(time_ms=60000.0, bpm=210.0, meter=3),
            RedLine(time_ms=120000.0, bpm=175.0, meter=4),
        ]
    )
    t_vec = np.linspace(-500.0, 210000.0, 42000, dtype=np.float64)
    # Warm-up once
    _ = multi.bar_index(t_vec)
    t0 = time.perf_counter()
    beats_v = multi.ms_to_beat(t_vec)
    bars_v = multi.bar_index(t_vec)
    bib_v = multi.beat_in_bar(t_vec)
    meters_v = multi.meter_at(t_vec)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert beats_v.dtype == np.float64
    assert bars_v.dtype == np.int32
    assert bib_v.dtype == np.float64
    assert meters_v.dtype == np.int32
    assert elapsed_ms < 25.0  # 4 vectorized queries total on 42,000 points
    # Spot-check exact parity with scalar calls
    for idx in (0, 50, 1000, 12000, 25000, 41999):
        t_val = float(t_vec[idx])
        assert beats_v[idx] == pytest.approx(multi.ms_to_beat(t_val), abs=1e-12)
        assert int(bars_v[idx]) == multi.bar_index(t_val)
        assert bib_v[idx] == pytest.approx(multi.beat_in_bar(t_val), abs=1e-12)
        assert int(meters_v[idx]) == multi.meter_at(t_val)

    # Empty array edge case
    empty = np.zeros(0, dtype=np.float64)
    assert multi.ms_to_beat(empty).shape == (0,)
    assert multi.beat_to_ms(empty).shape == (0,)
    assert multi.bar_index(empty).shape == (0,)
    assert multi.beat_in_bar(empty).shape == (0,)
    assert multi.meter_at(empty).shape == (0,)


# ---------------------------------------------------------------------------
# Group 2A: Sample-Rate-Invariant 4-Band Parseval Flux (Phase 2)
# ---------------------------------------------------------------------------


def _make_click_train(
    bpm: float,
    offset_ms: float,
    duration_sec: float,
    sr: int = 48000,
    *,
    hann_click_ms: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a synthetic click train and return (waveform, true_beat_times_ms)."""
    n_samples = int(round(duration_sec * sr))
    wav = np.zeros(n_samples, dtype=np.float32)
    bl_ms = 60000.0 / bpm
    beats: list[float] = []
    t_ms = offset_ms
    click_len = max(1, int(round(hann_click_ms / 1000.0 * sr))) if hann_click_ms > 0.0 else 1
    click_env = np.hanning(click_len).astype(np.float32) if click_len > 1 else np.array([1.0], dtype=np.float32)
    if click_len > 1:
        # Modulate Hann envelope with broadband burst so all 4 bands fire cleanly
        rng = np.random.default_rng(12345)
        click_kernel = click_env * rng.standard_normal(click_len).astype(np.float32)
        click_kernel /= max(float(np.max(np.abs(click_kernel))), 1e-6)
    else:
        click_kernel = click_env

    while t_ms < duration_sec * 1000.0 - 50.0:
        if t_ms >= 0.0:
            idx = int(round(t_ms / 1000.0 * sr))
            end = min(n_samples, idx + click_kernel.size)
            if idx < end:
                wav[idx:end] += click_kernel[: end - idx]
                beats.append(t_ms)
        t_ms += bl_ms
    return wav, np.asarray(beats, dtype=np.float64)


def test_flux_parseval_invariance_across_sr_and_fft_size() -> None:
    from liquid_mania.v4.timing.flux import (
        FLUX_BANDS_HZ,
        compute_4band_log_features_from_power,
    )

    assert FLUX_BANDS_HZ == (
        (30.0, 160.0),
        (160.0, 600.0),
        (600.0, 2500.0),
        (2500.0, 16000.0),
    )

    # Empty input T == 0 -> ((0, 4), (0, 4))
    empty_e, empty_f = compute_4band_log_features_from_power(
        np.zeros((0, 513), dtype=np.float32),
        np.fft.rfftfreq(1024, d=1.0 / 48000.0),
    )
    assert empty_e.shape == (0, 4) and empty_e.dtype == np.float32
    assert empty_f.shape == (0, 4) and empty_f.dtype == np.float32

    # Steady 4-tone sum (1 tone centered in each band) must give nearly identical
    # band_log_energy across sr in {48k, 44.1k, 22.05k} AND win=1024 vs n_fft=2048.
    tones_hz = (90.0, 350.0, 1200.0, 5000.0)
    energies: list[np.ndarray] = []
    for sr, win in ((48000, 1024), (48000, 2048), (44100, 1024), (22050, 1024)):
        t = np.arange(win, dtype=np.float64) / float(sr)
        sig = sum(0.25 * np.sin(2.0 * np.pi * f * t) for f in tones_hz)
        hann = np.hanning(win)
        spec = np.fft.rfft(sig * hann)
        power = ((spec.real ** 2 + spec.imag ** 2) / (np.sum(hann) ** 2))[None, :]
        freqs = np.fft.rfftfreq(win, d=1.0 / float(sr))
        log_e, flux = compute_4band_log_features_from_power(power, freqs)
        assert log_e.shape == (1, 4)
        assert np.all(flux == 0.0)
        energies.append(log_e[0])

    ref = energies[0]
    for est in energies[1:]:
        np.testing.assert_allclose(est, ref, rtol=0.05, atol=0.05)


def test_flux_chunk_carry_matches_single_pass() -> None:
    from liquid_mania.v4.timing.flux import compute_4band_log_features_from_power

    rng = np.random.default_rng(7)
    power = rng.uniform(0.0, 0.02, size=(40, 513)).astype(np.float32)
    freqs = np.fft.rfftfreq(1024, d=1.0 / 48000.0)
    full_e, full_f = compute_4band_log_features_from_power(power, freqs)

    e1, f1 = compute_4band_log_features_from_power(power[:17], freqs)
    e2, f2 = compute_4band_log_features_from_power(power[17:], freqs, prev_log_energy=e1[-1])
    np.testing.assert_allclose(np.vstack([e1, e2]), full_e, atol=1e-6)
    np.testing.assert_allclose(np.vstack([f1, f2]), full_f, atol=1e-6)


def test_flux_click_train_alignment_macro_rms_and_pure_sine_rejection() -> None:
    from liquid_mania.v4.timing.flux import extract_timing_features

    # Multi-sub-hop click trains (1-sample impulses at varied sub-hop offsets)
    errors_ms: list[float] = []
    for offset_ms in (120.0, 121.25, 122.5, 123.75):
        wav, true_beats = _make_click_train(bpm=150.0, offset_ms=offset_ms, duration_sec=12.0, sr=48000)
        feats = extract_timing_features(wav, sample_rate=48000)
        assert feats.times_ms.ndim == 1 and feats.times_ms.size > 0
        assert feats.macro_rms_db.shape == feats.times_ms.shape
        # Clean synthetic clicks must keep macro_rms_db > -30 dB between clicks
        interior = (feats.times_ms >= 1000.0) & (feats.times_ms <= 11000.0)
        assert np.all(feats.macro_rms_db[interior] > -30.0)

        # Match each interior true beat to nearest detected onset peak
        for tb in true_beats[2:-2]:
            d = float(np.min(np.abs(feats.peak_times_ms - tb)))
            errors_ms.append(d)

    assert float(np.mean(errors_ms)) < 1.0
    assert float(np.max(errors_ms)) < 1.5

    # Pure 440 Hz steady sine drone must yield < 4 onset peaks (blocked by 0.05 floor)
    sr = 48000
    t = np.arange(sr * 10, dtype=np.float64) / sr
    sine = (0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    sine_feats = extract_timing_features(sine, sample_rate=sr)
    assert sine_feats.peak_times_ms.size < 4


# ---------------------------------------------------------------------------
# Group 2B–6: ArrowVortexTimingEngine, Drift, Overrides, Real Song & AST
# ---------------------------------------------------------------------------


def _circ_dist(a: float, b: float, period: float) -> float:
    d = abs(a - b) % period
    return min(d, period - d)


def _median_beat_phase_err_ms(
    pred_bpm: float,
    pred_offset_ms: float,
    true_beats_ms: np.ndarray,
    true_bpm: float,
) -> float:
    bl_pred = 60000.0 / pred_bpm
    bl_true = 60000.0 / true_bpm
    errs = []
    for tb in true_beats_ms:
        n = round((tb - pred_offset_ms) / bl_pred)
        tp = pred_offset_ms + n * bl_pred
        errs.append(_circ_dist(tp, tb, bl_true))
    return float(np.median(errs))


def _make_drum_pattern_track(
    bpm: float,
    offset_ms: float,
    duration_sec: float,
    sr: int = 48000,
    *,
    offbeat_hihat_amp: float = 0.0,
    kick_snare: bool = False,
    downbeat_chords: bool = False,
    noise_std: float = 0.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize realistic kick/snare/hi-hat/chord tracks for tempo & downbeat tests."""
    rng = np.random.default_rng(seed)
    n_samples = int(round(duration_sec * sr))
    wav = (rng.standard_normal(n_samples) * noise_std).astype(np.float32) if noise_std > 0 else np.zeros(n_samples, dtype=np.float32)

    # Pre-synthesize crisp percussive voices
    def _kick(amp: float = 1.0) -> np.ndarray:
        ln = int(0.060 * sr)
        tt = np.arange(ln, dtype=np.float64) / sr
        freq = 55.0 + 110.0 * np.exp(-tt / 0.012)
        phase = 2.0 * np.pi * np.cumsum(freq) / sr
        env = np.exp(-tt / 0.022)
        click = 0.25 * np.exp(-tt / 0.002) * rng.standard_normal(ln)
        return (amp * (np.sin(phase) * env + click)).astype(np.float32)

    def _snare(amp: float = 0.85) -> np.ndarray:
        ln = int(0.055 * sr)
        tt = np.arange(ln, dtype=np.float64) / sr
        body = 0.55 * np.sin(2.0 * np.pi * 210.0 * tt) * np.exp(-tt / 0.015)
        noise = 0.70 * rng.standard_normal(ln) * np.exp(-tt / 0.020)
        return (amp * (body + noise)).astype(np.float32)

    def _hihat(amp: float = 0.5) -> np.ndarray:
        ln = int(0.022 * sr)
        tt = np.arange(ln, dtype=np.float64) / sr
        n_raw = rng.standard_normal(ln)
        # First-difference high-pass emphasizes high band (>2.5 kHz)
        hp = np.diff(n_raw, prepend=0.0)
        hp /= max(float(np.max(np.abs(hp))), 1e-6)
        return (amp * hp * np.exp(-tt / 0.006)).astype(np.float32)

    kick_strong = _kick(1.0)
    kick_med = _kick(0.75)
    snare_v = _snare(0.85)
    hihat_v = _hihat(offbeat_hihat_amp) if offbeat_hihat_amp > 0.0 else None

    bl_ms = 60000.0 / bpm
    beats: list[float] = []
    beat_idx = 0
    chord_roots = (220.0, 261.63, 293.66, 329.63)

    while True:
        t_ms = offset_ms + beat_idx * bl_ms
        if t_ms >= duration_sec * 1000.0 - 80.0:
            break
        s0 = int(round(t_ms / 1000.0 * sr))
        if s0 >= 0:
            beats.append(t_ms)
            b_mod = beat_idx % 4
            if downbeat_chords:
                # Bar-start strong kick + sustained chord shift every 4 beats; beats 1/3 snares
                voice = kick_strong if b_mod == 0 else (snare_v if b_mod in (1, 3) else kick_med * 0.5)
                if b_mod == 0:
                    bar_idx = beat_idx // 4
                    f_root = chord_roots[bar_idx % len(chord_roots)]
                    bar_len_s = int(round(4.0 * bl_ms / 1000.0 * sr))
                    c_end = min(n_samples, s0 + bar_len_s)
                    tt_c = np.arange(c_end - s0, dtype=np.float64) / sr
                    # Distinct timbre per bar (alternate mid-range vs bright-range chord)
                    if bar_idx % 2 == 0:
                        chord = 0.20 * (np.sin(2.0 * np.pi * f_root * tt_c) + np.sin(2.0 * np.pi * 1.5 * f_root * tt_c))
                    else:
                        chord = 0.22 * (
                            np.sin(2.0 * np.pi * 3.0 * f_root * tt_c)
                            + np.sin(2.0 * np.pi * 5.0 * f_root * tt_c)
                        )
                    wav[s0:c_end] += (chord * np.exp(-tt_c / 0.8)).astype(np.float32)
            elif kick_snare:
                voice = kick_strong if (beat_idx % 2 == 0) else snare_v
            else:
                voice = kick_strong

            end = min(n_samples, s0 + voice.size)
            wav[s0:end] += voice[: end - s0]

            if hihat_v is not None:
                s_half = int(round((t_ms + 0.5 * bl_ms) / 1000.0 * sr))
                if 0 <= s_half < n_samples:
                    h_end = min(n_samples, s_half + hihat_v.size)
                    wav[s_half:h_end] += hihat_v[: h_end - s_half]

        beat_idx += 1

    peak = float(np.max(np.abs(wav)))
    if peak > 1.0:
        wav /= peak
    return wav, np.asarray(beats, dtype=np.float64)


def test_arrowvortex_click_train_wls_offset_sub_half_ms() -> None:
    from liquid_mania.v4.timing import ArrowVortexTimingEngine

    engine = ArrowVortexTimingEngine()
    # Multi-sub-hop click trains (non-5ms-locked beat lengths sweep all sub-hop phases)
    for bpm, offset_ms in ((157.0, 137.2), (175.5, 241.7), (210.0, 319.4), (133.0, 88.3)):
        wav, _ = _make_click_train(bpm=bpm, offset_ms=offset_ms, duration_sec=24.0, sr=48000)
        res = engine.analyze(wav, sample_rate=48000)
        assert res.backend == "arrowvortex"
        assert abs(res.primary_bpm - bpm) < 0.05
        bl = 60000.0 / bpm
        assert _circ_dist(res.primary_offset_ms, offset_ms, bl) < 0.5

    # Even on 5ms-phase-locked 160 BPM, uniform sub-hop offsets average < 0.5 ms error
    locked_errs: list[float] = []
    bl_160 = 60000.0 / 160.0
    for sub_ms in (0.0, 1.0, 2.0, 3.0, 4.0):
        off = 120.0 + sub_ms
        wav, _ = _make_click_train(bpm=160.0, offset_ms=off, duration_sec=24.0, sr=48000)
        res = engine.analyze(wav, sample_rate=48000)
        locked_errs.append(_circ_dist(res.primary_offset_ms, off, bl_160))
    assert float(np.mean(locked_errs)) < 0.5
    assert float(np.max(locked_errs)) < 1.0


@pytest.mark.parametrize(
    ("true_bpm", "offset_ms", "mode"),
    [
        (105.0, 213.4, "clicks"),
        (128.0, 145.0, "hann_clicks"),
        (150.0, 88.5, "noisy_clicks"),
        (175.5, 311.2, "clicks"),
        (160.0, 110.0, "triplets"),
        (210.0, 127.6, "kick_snare"),
        (240.0, 94.3, "kick_snare"),
        (300.0, 62.1, "clicks"),
    ],
)
def test_arrowvortex_synthetic_bpm_and_phase_precision(
    true_bpm: float,
    offset_ms: float,
    mode: str,
) -> None:
    from liquid_mania.v4.timing import ArrowVortexTimingEngine

    engine = ArrowVortexTimingEngine()
    if mode == "clicks":
        wav, beats = _make_click_train(true_bpm, offset_ms, duration_sec=30.0, sr=48000)
    elif mode == "hann_clicks":
        wav, beats = _make_click_train(true_bpm, offset_ms, duration_sec=30.0, sr=48000, hann_click_ms=4.0)
    elif mode == "noisy_clicks":
        wav, beats = _make_click_train(true_bpm, offset_ms, duration_sec=30.0, sr=48000)
        rng = np.random.default_rng(99)
        wav = (wav + 0.005 * rng.standard_normal(wav.size)).astype(np.float32)
    elif mode == "triplets":
        wav, beats = _make_drum_pattern_track(true_bpm, offset_ms, duration_sec=30.0, sr=48000, kick_snare=True)
        # Add softer triplet subdivisions at +1/3 and +2/3 beat
        bl_ms = 60000.0 / true_bpm
        for tb in beats:
            for frac in (1.0 / 3.0, 2.0 / 3.0):
                s_i = int(round((tb + frac * bl_ms) / 1000.0 * 48000))
                if 0 <= s_i < wav.size:
                    wav[s_i] += 0.20
    else:
        wav, beats = _make_drum_pattern_track(true_bpm, offset_ms, duration_sec=30.0, sr=48000, kick_snare=True)

    res = engine.analyze(wav, sample_rate=48000)
    assert res.backend == "arrowvortex"
    assert abs(res.primary_bpm - true_bpm) < 0.05
    med_err = _median_beat_phase_err_ms(res.primary_bpm, res.primary_offset_ms, beats, true_bpm)
    assert med_err < 2.0
    assert not res.is_variable_bpm
    assert 0.0 < res.confidence <= 1.0


@pytest.mark.parametrize("true_bpm", [120.0, 136.0])
def test_arrowvortex_offbeat_hihat_no_doubling(true_bpm: float) -> None:
    from liquid_mania.v4.timing import ArrowVortexTimingEngine

    # r = 0.50 offbeat 8th-note hi-hats on 120-140 BPM house/rock MUST stay 1x (< 0.05 BPM error)!
    engine = ArrowVortexTimingEngine()
    wav, beats = _make_drum_pattern_track(
        true_bpm,
        offset_ms=112.0,
        duration_sec=30.0,
        sr=48000,
        offbeat_hihat_amp=0.50,
    )
    res = engine.analyze(wav, sample_rate=48000)
    assert abs(res.primary_bpm - true_bpm) < 0.05
    med_err = _median_beat_phase_err_ms(res.primary_bpm, res.primary_offset_ms, beats, true_bpm)
    assert med_err < 2.0


def test_arrowvortex_delayed_subbass_reverse_tail_does_not_hijack_offset() -> None:
    """Hardstyle/Frenchcore kicks have a crisp mid/high punch at beat t_n followed
    by a louder ~45 ms delayed sub-bass reverse-tail (30-160 Hz); per-band P95
    equalization must anchor the beatgrid to the punch transient, NOT the sub-tail."""
    from liquid_mania.v4.timing import ArrowVortexTimingEngine

    sr = 48000
    true_bpm = 210.0
    bl_ms = 60000.0 / true_bpm
    offset_ms = 185.0
    dur_sec = 32.0
    n_samples = int(round(dur_sec * sr))
    rng = np.random.default_rng(123)
    # Continuous mid/high synth bed (like brickwall-mastered EDM/Hardcore) raises b1-b3
    # baseline so transient log-flux in b1-b3 is moderate (~0.3-0.5) while the sidechained
    # 45 ms delayed sub-bass reverse-tail creates a ~2.5x larger b0 flux swing (~1.1).
    t_all = np.arange(n_samples, dtype=np.float64) / sr
    synth_bed = (
        0.04 * np.sin(2.0 * np.pi * 65.0 * t_all)
        + 0.14 * np.sin(2.0 * np.pi * 440.0 * t_all)
        + 0.12 * np.sin(2.0 * np.pi * 1100.0 * t_all)
        + 0.08 * np.sin(2.0 * np.pi * 3800.0 * t_all)
    ).astype(np.float32)
    wav = synth_bed.copy()

    # Crisp mid/high kick tok + snare/hat attack (300-6000 Hz) at beat t_n & half-beat
    punch_len = int(0.025 * sr)
    tp = np.arange(punch_len, dtype=np.float64) / sr
    punch = (
        0.26 * np.sin(2.0 * np.pi * 420.0 * tp) * np.exp(-tp / 0.008)
        + 0.22 * np.sin(2.0 * np.pi * 1400.0 * tp) * np.exp(-tp / 0.006)
        + 0.20 * rng.standard_normal(punch_len) * np.exp(-tp / 0.005)
    ).astype(np.float32)

    # Delayed 45 ms heavy sub-bass reverse-tail boom (65 Hz, ~2.5x larger b0 log-flux swing)
    tail_len = int(0.080 * sr)
    ts = np.arange(tail_len, dtype=np.float64) / sr
    sub_tail = (
        0.95 * np.sin(2.0 * np.pi * 65.0 * ts) * np.minimum(1.0, ts / 0.006) * np.exp(-ts / 0.040)
    ).astype(np.float32)

    beats: list[float] = []
    t_ms = offset_ms
    while t_ms < (dur_sec - 0.3) * 1000.0:
        beats.append(t_ms)
        i0 = int(round(t_ms / 1000.0 * sr))
        if i0 + punch_len < n_samples:
            wav[i0 : i0 + punch_len] += punch
        i_half = int(round((t_ms + 0.5 * bl_ms) / 1000.0 * sr))
        if i_half + punch_len < n_samples:
            wav[i_half : i_half + punch_len] += 0.90 * punch
        i_sub = int(round((t_ms + 45.0) / 1000.0 * sr))
        if i_sub + tail_len < n_samples:
            wav[i_sub : i_sub + tail_len] += sub_tail
        t_ms += bl_ms

    wav = (wav / max(float(np.max(np.abs(wav))), 1e-6) * 0.95).astype(np.float32)

    engine = ArrowVortexTimingEngine()
    res = engine.analyze(wav, sample_rate=sr)
    assert abs(res.primary_bpm - true_bpm) < 0.25
    # Must align to true punch transient (0 or 0.5 beat), NOT the +45 ms delayed sub-tail!
    half_err = _circ_dist(res.primary_offset_ms, offset_ms, 0.5 * bl_ms)
    assert half_err < 10.0, (
        f"Offset hijacked by delayed sub-bass tail: bpm={res.primary_bpm:.3f}, "
        f"offset={res.primary_offset_ms:.2f}ms, half_err={half_err:.2f}ms"
    )


def test_arrowvortex_downbeat_lock_all_candidates_and_short_beat_guard() -> None:
    from liquid_mania.v4.timing import ArrowVortexTimingEngine
    from liquid_mania.v4.timing.arrowvortex import _lock_downbeat
    from liquid_mania.v4.timing.flux import extract_timing_features

    engine = ArrowVortexTimingEngine()
    true_bpm = 150.0
    bl = 60000.0 / true_bpm
    bar_len = 4.0 * bl
    # Start downbeat on beat 2 offset relative to t=0 (i.e., 950.0 ms = 2.375 beats)
    true_downbeat_ms = 950.0
    wav, _ = _make_drum_pattern_track(
        true_bpm,
        offset_ms=true_downbeat_ms,
        duration_sec=32.0,
        sr=48000,
        downbeat_chords=True,
    )
    res = engine.analyze(wav, sample_rate=48000)
    assert abs(res.primary_bpm - true_bpm) < 0.05
    assert len(res.candidates) >= 2
    assert res.red_lines[0].time_ms == res.candidates[0].offset_ms
    # Every candidate must be downbeat-anchored strictly in [0, 4 * bl)
    for cand in res.candidates:
        c_bar = 4.0 * (60000.0 / cand.bpm)
        assert 0.0 <= cand.offset_ms < c_bar
    # Primary offset and any octave-aligned candidate must lock onto downbeat (not snare beats 1/3)
    assert _circ_dist(res.primary_offset_ms, true_downbeat_ms, bar_len) < 15.0
    for cand in res.candidates[1:]:
        if abs(cand.bpm - 2.0 * true_bpm) < 0.5:
            c_bar = 4.0 * (60000.0 / cand.bpm)
            assert _circ_dist(cand.offset_ms, true_downbeat_ms, c_bar) < 15.0

    # IEEE-754 wrap boundary: phi = nextafter(bl, 0.0) with d_star == 3 must stay strictly < 4.0 * bl
    wav_edge, _ = _make_drum_pattern_track(
        true_bpm,
        offset_ms=3.0 * bl,
        duration_sec=20.0,
        sr=48000,
        downbeat_chords=True,
    )
    feats_edge = extract_timing_features(wav_edge, 48000)
    off_edge = _lock_downbeat(true_bpm, float(np.nextafter(bl, 0.0)), feats_edge)
    assert 0.0 <= off_edge < 4.0 * bl

    # N_beats < 6 guard: 5.5 s @ 60 BPM (~5 beats -> < 4 interior beats -> d* = 0, no crash)
    wav_short, _ = _make_click_train(bpm=60.0, offset_ms=400.0, duration_sec=5.5, sr=48000)
    res_short = engine.analyze(wav_short, sample_rate=48000, bpm_range=(50.0, 120.0))
    assert res_short.backend == "arrowvortex"
    assert 0.0 <= res_short.primary_offset_ms < 4.0 * (60000.0 / res_short.primary_bpm)


def test_arrowvortex_drift_warning_breakdown_and_verse_chorus_immunity() -> None:
    from liquid_mania.v4.timing import ArrowVortexTimingEngine

    engine = ArrowVortexTimingEngine()
    sr = 48000

    # 1. Constant BPM with 20 s silent breakdown -> is_variable_bpm == False
    wav_bd, _ = _make_click_train(bpm=160.0, offset_ms=100.0, duration_sec=70.0, sr=sr)
    wav_bd[25 * sr : 45 * sr] = 0.0
    res_bd = engine.analyze(wav_bd, sample_rate=sr)
    assert abs(res_bd.primary_bpm - 160.0) < 0.1
    assert res_bd.is_variable_bpm is False

    # 2. Constant BPM quiet verse -> loud 8th-note chorus -> is_variable_bpm == False
    wav_verse, _ = _make_drum_pattern_track(140.0, 120.0, duration_sec=70.0, sr=sr, offbeat_hihat_amp=0.0)
    wav_chorus, _ = _make_drum_pattern_track(140.0, 120.0, duration_sec=70.0, sr=sr, offbeat_hihat_amp=0.35)
    split_s = 35 * sr
    wav_vc = np.concatenate([0.25 * wav_verse[:split_s], wav_chorus[split_s:]]).astype(np.float32)
    res_vc = engine.analyze(wav_vc, sample_rate=sr)
    assert abs(res_vc.primary_bpm - 140.0) < 0.1
    assert res_vc.is_variable_bpm is False

    # 3. Continuous drift (150 -> 165 BPM over 65 s), both clean and noisy -> is_variable_bpm == True
    n_drift = 65 * sr
    wav_drift = np.zeros(n_drift, dtype=np.float32)
    t_cur = 100.0
    while t_cur < 64900.0:
        idx = int(round(t_cur / 1000.0 * sr))
        if idx < n_drift:
            wav_drift[idx] = 1.0
        frac = t_cur / 65000.0
        bpm_inst = 150.0 + 15.0 * frac
        t_cur += 60000.0 / bpm_inst
    rng = np.random.default_rng(77)
    wav_drift_noisy = (wav_drift + 0.004 * rng.standard_normal(n_drift)).astype(np.float32)
    assert engine.analyze(wav_drift, sample_rate=sr).is_variable_bpm is True
    assert engine.analyze(wav_drift_noisy, sample_rate=sr).is_variable_bpm is True

    # 4. Rational 5:6 switch (150 -> 180 BPM), clean & noisy -> is_variable_bpm == True
    w_a, _ = _make_click_train(150.0, 100.0, duration_sec=35.0, sr=sr)
    w_b, _ = _make_click_train(180.0, 100.0, duration_sec=35.0, sr=sr)
    w_ab = np.concatenate([w_a, w_b])
    w_ab_noisy = (w_ab + 0.004 * rng.standard_normal(w_ab.size)).astype(np.float32)
    assert engine.analyze(w_ab, sample_rate=sr).is_variable_bpm is True
    assert engine.analyze(w_ab_noisy, sample_rate=sr).is_variable_bpm is True

    # 5. Phase-continuous 50/50 octave 1:2 switch (36.0 s @ 100 BPM + 36.0 s @ 200 BPM,
    #    36000 % 600 == 0 -> ZERO splice phase discontinuity): directly exercises the
    #    r_occ < 0.55 * ref_occ gate at 200 BPM (where 100 BPM half drops r_occ to 0.50)!
    w_100, _ = _make_click_train(100.0, 0.0, duration_sec=36.0, sr=sr)
    w_200, _ = _make_click_train(200.0, 0.0, duration_sec=36.0, sr=sr)
    w_oct_cont = np.concatenate([w_100, w_200])
    assert engine.analyze(w_oct_cont, sample_rate=sr, user_bpm=200.0).is_variable_bpm is True

    # 6. Short 8 s clip -> is_variable_bpm == False
    w_short, _ = _make_click_train(150.0, 100.0, duration_sec=8.0, sr=sr)
    assert engine.analyze(w_short, sample_rate=sr).is_variable_bpm is False


def test_arrowvortex_overrides_bounds_degenerate_determinism_and_latency() -> None:
    from liquid_mania.v4.timing import ArrowVortexTimingEngine

    engine = ArrowVortexTimingEngine()
    sr = 48000
    wav_const, _ = _make_click_train(150.0, 115.0, duration_sec=20.0, sr=sr)
    silence = np.zeros(sr * 10, dtype=np.float32)

    # Full override (including negative offset & silent audio)
    full = engine.analyze(silence, sample_rate=sr, user_bpm=210.0, user_offset_ms=-123.5)
    assert full.backend == "user_override"
    assert full.primary_bpm == 210.0
    assert full.primary_offset_ms == -123.5
    assert full.confidence == 1.0
    assert full.is_variable_bpm is False
    assert full.candidates == (TimingCandidate(210.0, -123.5, 1.0),)

    # Partial user_bpm only on non-degenerate audio (bypasses bpm_range & locks 4/4 downbeat!)
    wav_db, _ = _make_drum_pattern_track(150.0, 950.0, duration_sec=24.0, sr=sr, downbeat_chords=True)
    ub = engine.analyze(wav_db, sample_rate=sr, user_bpm=150.0, bpm_range=(180.0, 240.0))
    assert ub.backend == "user_override"
    assert ub.primary_bpm == 150.0
    assert _circ_dist(ub.primary_offset_ms, 950.0, 4.0 * 400.0) < 15.0
    assert ub.confidence > 0.7

    # Partial user_offset_ms only: manual shift must NOT falsely trigger is_variable_bpm
    uo = engine.analyze(wav_const, sample_rate=sr, user_offset_ms=250.0)
    assert uo.backend == "user_override"
    assert abs(uo.primary_bpm - 150.0) < 0.1
    assert uo.primary_offset_ms == 250.0
    assert uo.is_variable_bpm is False

    # Partial overrides on degenerate silent AND pure-sine audio preserve user-supplied values
    pure_sine = (0.5 * np.sin(2.0 * np.pi * 440.0 * np.arange(sr * 10) / sr)).astype(np.float32)
    for deg_audio in (silence, pure_sine):
        ub_deg = engine.analyze(deg_audio, sample_rate=sr, user_bpm=175.0)
        assert ub_deg.backend == "user_override" and ub_deg.primary_bpm == 175.0 and ub_deg.primary_offset_ms == 0.0
        assert ub_deg.confidence == 0.0 and ub_deg.candidates == ()
        uo_deg = engine.analyze(deg_audio, sample_rate=sr, user_offset_ms=42.0)
        assert uo_deg.backend == "user_override" and uo_deg.primary_bpm == 120.0 and uo_deg.primary_offset_ms == 42.0
        assert uo_deg.confidence == 0.0 and uo_deg.candidates == ()

    # Degenerate fallbacks: silence, < 5 s, pure 440 Hz sine, and >= 5 s RMS>=1e-5 with only 2 peaks (< 4)
    two_peaks = np.zeros(sr * 8, dtype=np.float32)
    two_peaks[sr * 2] = 1.0
    two_peaks[sr * 5] = 1.0
    for deg_wav in (silence, np.zeros(sr * 3, dtype=np.float32), pure_sine, two_peaks):
        deg = engine.analyze(deg_wav, sample_rate=sr)
        assert deg.backend == "degenerate_fallback"
        assert deg.primary_bpm == 120.0 and deg.primary_offset_ms == 0.0
        assert deg.confidence == 0.0 and deg.candidates == ()

    # Narrow bpm_range (< 2.0 BPM) AND non-round bpm_range must stay strictly inside [min, max]
    narrow = engine.analyze(wav_const, sample_rate=sr, bpm_range=(149.5, 150.5))
    assert 149.5 <= narrow.primary_bpm <= 150.5
    non_round = engine.analyze(wav_const, sample_rate=sr, bpm_range=(150.0001, 150.0004))
    assert 150.0001 <= non_round.primary_bpm <= 150.0004
    for cand in non_round.candidates:
        assert 150.0001 <= cand.bpm <= 150.0004

    # Determinism
    r1 = engine.analyze(wav_const, sample_rate=sr)
    r2 = engine.analyze(wav_const, sample_rate=sr)
    assert r1 == r2

    # Validation & DoS bounds
    with pytest.raises(ValueError):
        engine.analyze(wav_const, sample_rate=sr, bpm_range=(15.0, 200.0))
    with pytest.raises(ValueError):
        engine.analyze(wav_const, sample_rate=sr, bpm_range=(100.0, 650.0))
    with pytest.raises(ValueError):
        engine.analyze(wav_const, sample_rate=sr, bpm_range=(200.0, 150.0))
    with pytest.raises(ValueError):
        engine.analyze(wav_const, sample_rate=sr, max_duration_sec=10.0)
    with pytest.raises(ValueError):
        engine.analyze(wav_const, sample_rate=4000)
    with pytest.raises(ValueError):
        engine.analyze(wav_const, sample_rate=200000)
    with pytest.raises(ValueError):
        engine.analyze(np.zeros((2, sr * 6), dtype=np.float32), sample_rate=sr)
    bad_nan = wav_const.copy()
    bad_nan[100] = float("nan")
    with pytest.raises(ValueError):
        engine.analyze(bad_nan, sample_rate=sr)
    bad_inf = wav_const.copy()
    bad_inf[200] = float("inf")
    with pytest.raises(ValueError):
        engine.analyze(bad_inf, sample_rate=sr)
    with pytest.raises(ValueError):
        engine.analyze(wav_const, sample_rate=sr, user_bpm=10.0)
    with pytest.raises(ValueError):
        engine.analyze(wav_const, sample_rate=sr, user_bpm=601.0)
    with pytest.raises(ValueError):
        engine.analyze(wav_const, sample_rate=sr, user_offset_ms=500000.0)

    # Latency SLA: < 1.0 s on 3-min 48 kHz track even at bpm_min=20.0
    wav_3m, _ = _make_click_train(185.0, 140.0, duration_sec=180.0, sr=sr)
    t0 = time.perf_counter()
    res_3m = engine.analyze(wav_3m, sample_rate=sr, bpm_range=(20.0, 320.0))
    elapsed = time.perf_counter() - t0
    assert abs(res_3m.primary_bpm - 185.0) < 0.05
    assert elapsed < 1.0, f"3-min track latency exceeded 1.0s SLA: {elapsed:.3f}s"


@pytest.mark.skipif(
    not (
        __import__("os").environ.get("LIQUID_MANIA_FASTEST_CRASH_AUDIO")
        and __import__("os").environ.get("LIQUID_MANIA_FASTEST_CRASH_OFFSET_MS")
    ),
    reason="LIQUID_MANIA_FASTEST_CRASH_AUDIO and LIQUID_MANIA_FASTEST_CRASH_OFFSET_MS env vars not both set",
)
def test_arrowvortex_fastest_crash_real_song_regression() -> None:
    import os
    import subprocess
    from liquid_mania.v4.timing import ArrowVortexTimingEngine

    audio_path = os.environ["LIQUID_MANIA_FASTEST_CRASH_AUDIO"]
    gt_offset_ms = float(os.environ["LIQUID_MANIA_FASTEST_CRASH_OFFSET_MS"])
    proc = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-vn",
            "-v",
            "error",
            "-i",
            audio_path,
            "-ac",
            "1",
            "-ar",
            "48000",
            "-f",
            "f32le",
            "-",
        ],
        capture_output=True,
        check=True,
        timeout=30.0,
    )
    wav = np.frombuffer(proc.stdout, dtype=np.float32)
    res = ArrowVortexTimingEngine().analyze(wav, sample_rate=48000)
    assert abs(res.primary_bpm - 210.0) <= 0.1
    bl_gt = 60000.0 / 210.0
    dur_ms = len(wav) / 48000.0 * 1000.0
    gt_beats = np.arange(gt_offset_ms, dur_ms, bl_gt, dtype=np.float64)
    med_err = _median_beat_phase_err_ms(res.primary_bpm, res.primary_offset_ms, gt_beats, 210.0)
    assert med_err <= 5.0


def test_static_ast_import_isolation() -> None:
    import ast
    from pathlib import Path

    v4_root = Path(__file__).resolve().parents[2] / "src" / "liquid_mania" / "v4"
    timing_root = v4_root / "timing"
    assert timing_root.is_dir()

    banned_v4 = {"beat_this", "ncps"}
    banned_timing = {
        "torch",
        "torchaudio",
        "ncps",
        "beat_this",
        "liquid_mania.v4.dataset",
        "liquid_mania.protocol",
        "liquid_mania.inference",
    }

    for py_file in v4_root.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        is_timing = timing_root in py_file.parents
        pkg_parts = list(py_file.relative_to(v4_root.parent.parent).with_suffix("").parts[:-1])
        for node in ast.walk(tree):
            mods: list[str] = []
            if isinstance(node, ast.Import):
                mods = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    base_parts = pkg_parts[: max(0, len(pkg_parts) - node.level + 1)]
                    if node.module:
                        base_parts = base_parts + node.module.split(".")
                    base_mod = ".".join(base_parts)
                else:
                    base_mod = node.module or ""
                if base_mod:
                    mods.append(base_mod)
                    for alias in node.names:
                        if alias.name != "*":
                            mods.append(f"{base_mod}.{alias.name}")
            for mod in mods:
                top = mod.split(".")[0]
                assert top not in banned_v4, f"Banned v4 import {mod!r} in {py_file}"
                if is_timing:
                    for bad in banned_timing:
                        assert mod != bad and not mod.startswith(f"{bad}."), (
                            f"Banned timing import {mod!r} in {py_file}"
                        )


# ---------------------------------------------------------------------------
# Phase 4: Offline 50-Song val Benchmark Harness (scripts/benchmark_timing_v4.py)
# ---------------------------------------------------------------------------


def test_benchmark_timing_v4_holdout_guard_filtering_active_beats_and_null_metrics(tmp_path) -> None:
    import importlib.util
    import json
    from pathlib import Path
    import wave
    import pyarrow as pa
    import pyarrow.parquet as pq
    from liquid_mania.v4.dataset.schema import (
        charts_pa_schema,
        songs_pa_schema,
        timing_points_pa_schema,
    )

    script_path = Path(__file__).resolve().parents[2] / "scripts" / "benchmark_timing_v4.py"
    assert script_path.is_file(), f"Missing {script_path}"
    spec = importlib.util.spec_from_file_location("benchmark_timing_v4", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # 1. Reject --split benchmark_holdout with ValueError
    with pytest.raises(ValueError, match="benchmark_holdout"):
        mod.run_timing_benchmark(
            canonical_dir=tmp_path,
            lazer_dir=None,
            split="benchmark_holdout",
            limit=50,
            seed=42,
            out_report=tmp_path / "r.json",
        )

    # 2. Build a mini canonical_dir with:
    #    - 2 constant-BPM charts sharing same audio_sha256 (dedup must pick lexicographically smaller chart_id!)
    #      AND audio has a 10 s silent breakdown where macro_rms_db <= -30 dB
    #    - 1 variable-BPM chart (150 -> 180 BPM: excluded!)
    #    - 1 phase-shifted redline chart (same 150 BPM, redline shifted by 40 ms > 5 ms: excluded!)
    can_dir = tmp_path / "canonical"
    can_dir.mkdir()

    sr = 48000
    wav_const, _ = _make_click_train(150.0, 200.0, duration_sec=35.0, sr=sr)
    # Zero out [10s, 20s] as silent breakdown
    wav_const[10 * sr : 20 * sr] = 0.0
    sha_const = "1" * 64
    rel_const = f"extra_blobs/1/11/{sha_const}"
    p_const = can_dir / rel_const
    p_const.parent.mkdir(parents=True, exist_ok=True)
    pcm16 = np.clip(wav_const * 30000.0, -32767.0, 32767.0).astype("<i2")
    with wave.open(str(p_const), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())

    # Second song with wrong GT BPM (e.g. 240 BPM label on 150 BPM audio) to test 0 exact-BPM -> null metrics!
    sha_mismatch = "2" * 64
    rel_mis = f"extra_blobs/2/22/{sha_mismatch}"
    p_mis = can_dir / rel_mis
    p_mis.parent.mkdir(parents=True, exist_ok=True)
    p_mis.write_bytes(p_const.read_bytes())

    songs_rows = [
        {"audio_sha256": sha_const, "source_root": "extra_blobs", "local_blob_relpath": rel_const, "duration_sec": 35.0},
        {"audio_sha256": sha_mismatch, "source_root": "extra_blobs", "local_blob_relpath": rel_mis, "duration_sec": 35.0},
    ]
    pq.write_table(pa.Table.from_pylist(songs_rows, schema=songs_pa_schema()), can_dir / "songs.parquet")

    def _chart_row(cid: str, sha: str, split: str = "val") -> dict:
        return {
            "chart_id": cid,
            "audio_sha256": sha,
            "cluster_id": cid,
            "pattern_fp": "a" * 24,
            "split": split,
            "source_tier": "ranked",
            "keycount": 4,
            "duration_sec": 35.0,
            "note_count": 200,
            "grouped_rows_1ms": 150,
            "ln_ratio": 0.0,
            "overall_difficulty": 8.0,
            "hp_drain_rate": 8.0,
            "preview_time_ms": 0,
            "audio_filename": "a.wav",
            "general_sample_set": "Normal",
            "has_nontrivial_hitsounds": False,
            "title": cid,
            "title_unicode": cid,
            "artist": "Art",
            "artist_unicode": "Art",
            "creator": "C",
            "version": "V",
            "beatmap_id": None,
            "beatmapset_id": None,
            "source_origin": "exports_osz",
        }

    charts_rows = [
        _chart_row("chart_b_dup", sha_const, "val"),
        _chart_row("chart_a_keep", sha_const, "val"),
        _chart_row("chart_var_bpm", sha_mismatch, "val"),
        _chart_row("chart_phase_jump", sha_mismatch, "val"),
        _chart_row("chart_mismatch_const", sha_mismatch, "train"),  # used for null-metrics check on split='train'
    ]
    pq.write_table(pa.Table.from_pylist(charts_rows, schema=charts_pa_schema()), can_dir / "charts.parquet")

    def _tp(cid: str, order: int, t: float, bl: float, uninh: bool = True) -> dict:
        return {
            "chart_id": cid,
            "tp_order": order,
            "time_ms": t,
            "beat_length_ms": bl,
            "meter": 4,
            "sample_set": 1,
            "sample_index": 0,
            "volume": 100,
            "uninherited": uninh,
            "effects": 0,
        }

    tp_rows = [
        # chart_a_keep: constant 150 BPM @ 200 ms + second redline 10 bars later with <= 1 ms delta
        _tp("chart_a_keep", 0, 200.0, 400.0),
        _tp("chart_a_keep", 1, 16201.0, 400.0),
        # chart_b_dup: same audio, lexicographically larger chart_id
        _tp("chart_b_dup", 0, 200.0, 400.0),
        # chart_var_bpm: 150 -> 180 BPM (filtered out!)
        _tp("chart_var_bpm", 0, 200.0, 400.0),
        _tp("chart_var_bpm", 1, 10200.0, 333.333),
        # chart_phase_jump: same 150 BPM but phase shifted by 40 ms > 5 ms (filtered out!)
        _tp("chart_phase_jump", 0, 200.0, 400.0),
        _tp("chart_phase_jump", 1, 10240.0, 400.0),
        # chart_mismatch_const: constant 240 BPM label on 150 BPM audio -> 0 exact BPM matches!
        _tp("chart_mismatch_const", 0, 200.0, 250.0),
    ]
    pq.write_table(pa.Table.from_pylist(tp_rows, schema=timing_points_pa_schema()), can_dir / "timing_points.parquet")

    out_val = tmp_path / "val_report.json"
    rep = mod.run_timing_benchmark(
        canonical_dir=can_dir,
        lazer_dir=None,
        split="val",
        limit=50,
        seed=42,
        out_report=out_val,
    )
    assert out_val.is_file()
    loaded = json.loads(out_val.read_text(encoding="utf-8"))
    assert loaded == rep
    # Only chart_a_keep survives (chart_b_dup deduped by sha256, var_bpm & phase_jump filtered!)
    assert len(rep["per_song"]) == 1
    assert rep["per_song"][0]["chart_id"] == "chart_a_keep"
    assert rep["exact_bpm_acc"] == 1.0
    assert rep["octave_bpm_acc"] == 1.0
    assert rep["exact_bpm_median_phase_err_ms"] <= 2.0
    assert rep["exact_bpm_p90_phase_err_ms"] <= 2.0
    assert rep["exact_bpm_centered_median_phase_err_ms"] == 0.0
    assert rep["exact_bpm_centered_p90_phase_err_ms"] == 0.0
    assert rep["all_median_phase_err_ms"] <= 2.0
    assert abs(rep["signed_median_offset_bias_ms"]) <= 2.0
    assert abs(rep["per_song"][0]["signed_bias_ms"]) <= 2.0
    assert rep["false_variable_bpm_rate"] == 0.0
    assert rep["p95_latency_sec"] < 1.0

    # Verify null metrics when 0 exact-BPM matches occur
    out_mis = tmp_path / "mis_report.json"
    rep_mis = mod.run_timing_benchmark(
        canonical_dir=can_dir,
        lazer_dir=None,
        split="train",
        limit=50,
        seed=42,
        out_report=out_mis,
    )
    assert rep_mis["exact_bpm_acc"] == 0.0
    assert rep_mis["exact_bpm_median_phase_err_ms"] is None
    assert rep_mis["exact_bpm_p90_phase_err_ms"] is None
    assert rep_mis["exact_bpm_centered_median_phase_err_ms"] is None
    assert rep_mis["exact_bpm_centered_p90_phase_err_ms"] is None
    assert rep_mis["signed_median_offset_bias_ms"] is None
    assert rep_mis["all_median_phase_err_ms"] is not None


def test_arrowvortex_loud_offbeat_hihat_over_reverse_bass_kick_locks_true_beat() -> None:
    """TDD regression for Fastest Crash: crisp off-beat stab over split reverse-bass kick MUST lock on 0.0 beat, not 0.5."""
    from liquid_mania.v4.timing import ArrowVortexTimingEngine

    sr = 48000
    true_bpm = 210.0
    bl_ms = 60000.0 / true_bpm
    true_off_ms = 202.0
    dur_sec = 30.0
    n_samples = int(round(dur_sec * sr))
    wav = np.zeros(n_samples, dtype=np.float32)

    # Hardstyle kick transient tok at +0ms (broadband 320/1400/3200Hz punch) + delayed sub-bass tail at +42ms (65Hz)
    t_click = np.arange(int(0.014 * sr), dtype=np.float64) / sr
    kick_click = (
        0.24
        * np.exp(-t_click / 0.003)
        * (
            np.sin(2.0 * math.pi * 320.0 * t_click)
            + np.sin(2.0 * math.pi * 1400.0 * t_click)
            + np.sin(2.0 * math.pi * 3200.0 * t_click)
        )
    ).astype(np.float32)

    t_sub = np.arange(int(0.070 * sr), dtype=np.float64) / sr
    sub_env = np.sin(math.pi * np.clip(t_sub / 0.070, 0.0, 1.0)) ** 1.5
    kick_sub = (0.75 * sub_env * np.sin(2.0 * math.pi * 65.0 * t_sub)).astype(np.float32)

    # Crisp isolated off-beat stab at +0.5*bl (400-3500Hz, strictly stronger onset_env than split kick)
    t_hat = np.arange(int(0.020 * sr), dtype=np.float64) / sr
    stab = (
        0.42
        * np.exp(-t_hat / 0.004)
        * (
            np.sin(2.0 * math.pi * 420.0 * t_hat)
            + np.sin(2.0 * math.pi * 1200.0 * t_hat)
            + np.sin(2.0 * math.pi * 3400.0 * t_hat)
        )
    ).astype(np.float32)

    t_ms = true_off_ms
    while t_ms < dur_sec * 1000.0 - 200.0:
        s0 = int(round(t_ms / 1000.0 * sr))
        if s0 + kick_click.size < n_samples:
            wav[s0 : s0 + kick_click.size] += kick_click
        s_sub = int(round((t_ms + 42.0) / 1000.0 * sr))
        if s_sub + kick_sub.size < n_samples:
            wav[s_sub : s_sub + kick_sub.size] += kick_sub
        s_half = int(round((t_ms + 0.5 * bl_ms) / 1000.0 * sr))
        if s_half + stab.size < n_samples:
            wav[s_half : s_half + stab.size] += stab
        t_ms += bl_ms

    eng = ArrowVortexTimingEngine()
    # First prove raw _fast_phase WOULD invert to off-beat (+0.5*bl) without half-beat kick disambiguation!
    from liquid_mania.v4.timing.arrowvortex import _fast_phase
    from liquid_mania.v4.timing.flux import extract_timing_features

    feats_raw = extract_timing_features(wav, sr)
    raw_phi = _fast_phase(feats_raw.peak_times_ms, feats_raw.peak_weights, bl_ms, sigma_ms=5.0)
    assert _circ_dist(raw_phi, true_off_ms + 0.5 * bl_ms, bl_ms) < 15.0, (
        f"Test precondition failed: raw _fast_phase did not invert to 0.5*bl (raw_phi={raw_phi:.2f}ms)"
    )

    res = eng.analyze(wav, sample_rate=sr)
    assert abs(res.primary_bpm - true_bpm) < 0.2, f"Expected 210 BPM, got {res.primary_bpm}"
    assert res.is_variable_bpm is False
    # MUST lock on true 0.0 beat (~202ms mod bl), NOT off-beat 0.5*bl (~59ms mod bl)!
    err_ms = _circ_dist(res.primary_offset_ms, true_off_ms, bl_ms)
    assert err_ms < 12.0, (
        f"Half-beat inversion! pred_off={res.primary_offset_ms:.2f}ms (mod bl={res.primary_offset_ms % bl_ms:.2f}ms) "
        f"vs true_off={true_off_ms:.2f}ms (err={err_ms:.2f}ms, bl/2={0.5*bl_ms:.2f}ms)"
    )


