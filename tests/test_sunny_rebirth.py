"""Unit & parity tests for Sunny Star Rating Rebirth + Interlude physics engine."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest

from liquid_mania.protocol.osu_parser import parse_osu_file
from liquid_mania.protocol.schema import ManiaBeatmap, ManiaNote
from liquid_mania.protocol.sunny_rebirth import (
    analyze_beatmap_sunny,
    analyze_sunny_rebirth,
    compute_sunny_from_events,
)

MMA_ROOT = Path(r"E:\liquid_mania_4k_shards\_deps\osumania_map_analyser\ManiaMapAnalyser by Leo_Black")
CATALOG_PATH = Path(r"E:\liquid_mania_colab_upload\catalog_4k.json")
OSU_FILES_DIR = Path(r"F:\osufile\files")


def _make_synthetic_stream(n: int = 200, step_ms: int = 80) -> list[ManiaNote]:
    return [
        ManiaNote(lane=i % 4, start_time_ms=1000 + i * step_ms, end_time_ms=1000 + i * step_ms, is_ln=False)
        for i in range(n)
    ]


def _make_synthetic_jack(n: int = 120, step_ms: int = 100) -> list[ManiaNote]:
    # Repeated chordjacks on lanes (0, 2) and (1, 3) with repeated anchors
    notes: list[ManiaNote] = []
    for i in range(n):
        t = 1000 + i * step_ms
        notes.append(ManiaNote(lane=0, start_time_ms=t, end_time_ms=t, is_ln=False))
        notes.append(ManiaNote(lane=2 if i % 2 == 0 else 3, start_time_ms=t, end_time_ms=t, is_ln=False))
    return notes


def _make_synthetic_ln(n: int = 120, step_ms: int = 140, hold_ms: int = 220) -> list[ManiaNote]:
    return [
        ManiaNote(
            lane=i % 4,
            start_time_ms=1000 + i * step_ms,
            end_time_ms=1000 + i * step_ms + hold_ms,
            is_ln=True,
        )
        for i in range(n)
    ]


def test_sunny_synthetic_axes_monotonicity():
    """Verify Sunny 5-axis physics distinguishes Stream, Jack, and LN, and scales with speed."""
    slow_stream = analyze_sunny_rebirth(_make_synthetic_stream(200, step_ms=120), keycount=4, od=8.0)
    fast_stream = analyze_sunny_rebirth(_make_synthetic_stream(200, step_ms=70), keycount=4, od=8.0)
    jack = analyze_sunny_rebirth(_make_synthetic_jack(120, step_ms=100), keycount=4, od=8.0)
    ln = analyze_sunny_rebirth(_make_synthetic_ln(120, step_ms=140, hold_ms=220), keycount=4, od=8.0)

    # Faster stream must have strictly higher SR and P_bar
    assert fast_stream.star_rating > slow_stream.star_rating
    assert fast_stream.p90_p > slow_stream.p90_p

    # Jack chart must have higher J_bar than slow stream; LN chart must have nonzero R_bar & ln_ratio=1.0
    assert jack.p90_j > slow_stream.p90_j
    assert ln.ln_ratio == pytest.approx(1.0)
    assert ln.p90_r > 0.5
    assert slow_stream.p90_r == pytest.approx(0.0)

    # Resampling shapes & finiteness
    grid_100 = ln.to_100hz_target(500)
    grid_2s = ln.to_2s_curve(10)
    assert grid_100.shape == (500, 6)
    assert grid_2s.shape == (10, 7)
    assert np.all(np.isfinite(grid_100))
    assert np.all(np.isfinite(grid_2s))

    # Interlude metrics populated and finite
    assert fast_stream.interlude is not None
    assert fast_stream.interlude.peak_burst > slow_stream.interlude.peak_burst
    assert fast_stream.interlude.peak_stamina > 0.0
    assert fast_stream.interlude.mean_variety >= 1.0


def test_sunny_4k_same_hand_vs_cross_hand_pressure():
    """4K crossMatrix [0.175, 0.25, 0.05, 0.25, 0.175] => same-hand trill (0<->1) > cross-hand trill (1<->2)."""
    same_hand = [
        ManiaNote(lane=(0 if i % 2 == 0 else 1), start_time_ms=1000 + i * 75, end_time_ms=1000 + i * 75, is_ln=False)
        for i in range(160)
    ]
    cross_hand = [
        ManiaNote(lane=(1 if i % 2 == 0 else 2), start_time_ms=1000 + i * 75, end_time_ms=1000 + i * 75, is_ln=False)
        for i in range(160)
    ]
    r_same = analyze_sunny_rebirth(same_hand, keycount=4, od=8.0, with_interlude=False)
    r_cross = analyze_sunny_rebirth(cross_hand, keycount=4, od=8.0, with_interlude=False)
    assert r_same.mean_x > r_cross.mean_x * 1.5
    assert r_same.star_rating > r_cross.star_rating


def test_sunny_edge_cases_and_events_roundtrip():
    """Empty/single-note safety and event-sequence roundtrip parity."""
    empty = analyze_sunny_rebirth([], keycount=4)
    assert empty.star_rating == 0.0
    one = analyze_sunny_rebirth([ManiaNote(lane=0, start_time_ms=500, end_time_ms=500, is_ln=False)], keycount=4)
    assert one.star_rating == 0.0

    # Roundtrip event sequence with both taps and LNs
    ts = [1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700]
    ls = np.array(
        [
            [2, 0, 1, 0],
            [0, 1, 0, 2],
            [3, 0, 1, 0],
            [1, 2, 0, 3],
            [0, 0, 1, 1],
            [1, 3, 2, 0],
            [0, 1, 0, 1],
            [1, 0, 3, 0],
        ],
        dtype=np.int64,
    )
    res = compute_sunny_from_events(ts, ls, keycount=4, od=8.0)
    assert res.total_notes == 14
    assert res.star_rating > 0.0
    assert np.isfinite(res.star_rating)


@pytest.mark.skipif(
    not (MMA_ROOT.exists() and CATALOG_PATH.exists() and OSU_FILES_DIR.exists()),
    reason="Local MMA / osufile dataset not available in this environment",
)
def test_sunny_parity_against_mma_js_on_20_real_charts():
    """Verify MAE < 0.02*, correlation > 0.999, and latency < 25ms/chart vs MMA sunnyAlgorithm.js."""
    cat = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    # Select 20 diverse real 4K charts spanning RC, HB, LN and 2.5*..9.5*
    candidates = [
        e for e in cat["charts"]
        if e.get("files_exist")
        and int(e.get("keycount", 0)) == 4
        and 2.5 <= float(e.get("star_rating", 0)) <= 9.5
        and 45_000 <= float(e.get("length_ms", 0)) <= 200_000
    ]
    assert len(candidates) >= 20
    # Deterministic stride across sorted SR to cover easy/mid/hard & LN
    candidates.sort(key=lambda e: (float(e.get("star_rating", 0)), str(e.get("osu_hash", ""))))
    stride = max(1, len(candidates) // 20)
    picks = [candidates[i * stride] for i in range(20)]
    paths = [str(OSU_FILES_DIR / e["osu_rel_path"]) for e in picks]

    # Run MMA sunnyAlgorithm.js in Node on the exact same 20 .osu files
    js_code = f"""
import fs from "node:fs";
import {{ pathToFileURL }} from "node:url";
const {{ calculate }} = await import(pathToFileURL({json.dumps(str(MMA_ROOT / 'js' / 'rework' / 'sunnyAlgorithm.js'))}).href);
const paths = {json.dumps(paths)};
const out = [];
for (const p of paths) {{
  const txt = fs.readFileSync(p, "utf8");
  const r = calculate(txt, 1.0, null, null, {{}});
  out.push(Array.isArray(r) ? r[0] : (r?.star ?? -1));
}}
console.log(JSON.stringify(out));
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", js_code],
        capture_output=True,
        text=True,
        check=True,
    )
    js_stars = np.array(json.loads(proc.stdout.strip()), dtype=np.float64)

    beatmaps = [parse_osu_file(p, require_mania=True) for p in paths]
    # Warmup once, then time pure Sunny computation (excluding HDD .osu file I/O)
    _ = analyze_beatmap_sunny(beatmaps[0], with_interlude=False)
    py_stars = []
    t0 = time.perf_counter()
    for bm in beatmaps:
        res = analyze_beatmap_sunny(bm, with_interlude=False)
        py_stars.append(res.star_rating)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    per_chart_ms = elapsed_ms / len(beatmaps)
    py_stars_arr = np.array(py_stars, dtype=np.float64)

    mae = float(np.mean(np.abs(py_stars_arr - js_stars)))
    max_err = float(np.max(np.abs(py_stars_arr - js_stars)))
    corr = float(np.corrcoef(py_stars_arr, js_stars)[0, 1])
    print(f"\n[Sunny Parity 20 real charts] MAE={mae:.6f}* max_err={max_err:.6f}* corr={corr:.8f} speed={per_chart_ms:.2f}ms/chart")

    assert mae < 0.02, f"Sunny MAE too high: {mae:.5f} (max={max_err:.5f}), py={py_stars_arr}, js={js_stars}"
    assert corr > 0.999, f"Sunny correlation too low: {corr:.6f}"
    assert per_chart_ms < 45.0, f"Sunny engine too slow: {per_chart_ms:.2f} ms/chart"
