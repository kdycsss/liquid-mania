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

    # Invalid transforms & empty redlines
    with pytest.raises(ValueError):
        BeatGrid.from_red_lines([])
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
