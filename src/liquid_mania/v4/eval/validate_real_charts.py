"""Train-split Calibration & Out-of-Sample Val Real-Chart Validation Gate (Wave 2).

Strict Zero-Leakage Protocol:
- Fits CalibrationConfig strictly on split == "train" (dan_median_sunny_sr over ALL eligible
  train Dan charts directly from sidecar_v4.parquet; zero redundant sunny_rebirth).
- Evaluates all 5 hard pass criteria strictly out-of-sample on split == "val" (keeping
  benchmark_holdout 100% sealed, training jitter & dropout strictly OFF).
- Emits provenance JSON with uniform raw-file SHA-256 digests verified by GrpoRewardEngine.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import json
import math
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np

from liquid_mania.v4.audio_ssm import AudioSSMResult
from liquid_mania.v4.dataset.audio_loader import AudioLoader
from liquid_mania.v4.dataset.osu_lossless import (
    compute_has_nontrivial_hitsounds,
    parse_osu_lossless,
)
from liquid_mania.v4.dataset.schema import DAN_TIERS, STYLE_MAJORS, STYLE_TAGS
from liquid_mania.v4.eval._corpus_io import (
    TIER_RANK,
    CorpusChartMetaRow,
    FeatureCache,
    atomic_write_text,
    compute_chart_beat_lag_ms,
    configure_off_c_temp,
    is_chart_sync_healthy,
    load_beat_grids_for_charts,
    load_corpus_metadata,
    load_eval_charts,
    load_raw_mma_map,
    load_structure_for_audio,
    sha256_file,
)
from liquid_mania.v4.eval.critic import (
    CORRUPTION_FAMILIES,
    CORRUPTION_FAMILIES_V42,
    CORRUPTION_FAMILIES_V43,
    CORRUPTION_FAMILIES_V44,
    CraftCriticV4,
    _ensure_v44_salience_and_ssm,
    compute_roc_auc,
    corrupt_chart,
)
from liquid_mania.v4.eval.diagnostics import compute_offline_diagnostics
from liquid_mania.v4.eval.grpo_reward import compute_grpo_reward, compute_hard_vetoes, resolve_target_sunny_sr
from liquid_mania.v4.eval.schema import (
    LAYER_A_QUANTILE_KEYS,
    LAYER_A_QUANTILE_KEYS_V42,
    LAYER_A_QUANTILE_KEYS_V43,
    LAYER_A_QUANTILE_KEYS_V44,
    AudioSalience,
    CalibrationConfig,
    EvalChart,
    OfflineDiagnostics,
)
from liquid_mania.v4.structure import StructureFeatures


def _compute_dan_median_sunny_sr(train_meta: Sequence[CorpusChartMetaRow]) -> dict[str, float]:
    """Aggregate median sunny_sr per DAN_TIERS over ALL eligible train Dan charts.

    Linearly interpolates interior empty tiers and nearest-clamps empty boundaries.
    Raises ValueError if 0 eligible train Dan charts exist.
    """
    by_tier: dict[str, list[float]] = {t: [] for t in DAN_TIERS}
    for r in train_meta:
        if r.dan_tier is not None and r.dan_tier in by_tier and math.isfinite(r.sunny_sr):
            by_tier[r.dan_tier].append(float(r.sunny_sr))

    populated = [(idx, float(np.median(by_tier[t]))) for idx, t in enumerate(DAN_TIERS) if by_tier[t]]
    if not populated:
        raise ValueError("Calibration requires >= 1 eligible train chart with a valid dan_tier")

    pop_idx = np.array([p[0] for p in populated], dtype=np.float64)
    pop_vals = np.array([p[1] for p in populated], dtype=np.float64)
    all_idx = np.arange(len(DAN_TIERS), dtype=np.float64)
    # np.interp linearly interpolates interior gaps and clamps to nearest populated boundary!
    interp_vals = np.interp(all_idx, pop_idx, pop_vals)
    return {tier: float(interp_vals[i]) for i, tier in enumerate(DAN_TIERS)}


def _chart_salience_lag_ms(chart: EvalChart, salience: AudioSalience) -> float | None:
    """Estimate continuous acoustic attack lag argmax_d mean(salience(r_t + d)) over [-50..+50] ms.

    Avoids nearest-peak wrapping bias on fast 16th-note streams where inter-note intervals (~75 ms)
    cause sparse peak_times_ms differences to wrap across adjacent notes.
    """
    t_ms = np.asarray(salience.times_ms, dtype=np.float64)
    sal = np.asarray(salience.salience, dtype=np.float64)
    starts = np.asarray(chart.start_ms, dtype=np.float64)
    starts = starts[np.isfinite(starts) & (starts >= 0.0)]
    if t_ms.size < 3 or sal.size != t_ms.size or starts.size == 0:
        return None
    starts = np.sort(starts)
    rows = [float(starts[0])]
    anchor = float(starts[0])
    for t in starts[1:]:
        tf = float(t)
        if tf - anchor > 2.0:
            rows.append(tf)
            anchor = tf
    r_arr = np.array(rows, dtype=np.float64)
    grid_d = np.arange(-50.0, 55.0, 5.0, dtype=np.float64)
    prof = np.array([float(np.mean(np.interp(r_arr + d, t_ms, sal))) for d in grid_d], dtype=np.float64)
    if float(np.max(prof)) - float(np.min(prof)) <= 1e-9:
        return 0.0
    bi = int(np.argmax(prof))
    lag = float(grid_d[bi])
    if 0 < bi < grid_d.size - 1:
        y_l, y_c, y_r = float(prof[bi - 1]), float(prof[bi]), float(prof[bi + 1])
        denom = y_l - 2.0 * y_c + y_r
        if denom < -1e-12:
            lag += float(np.clip(0.5 * (y_l - y_r) / denom, -0.5, 0.5)) * 5.0
    return lag


def _chart_median_peak_offset_ms(chart: EvalChart, salience: AudioSalience) -> float | None:
    """Compute median(nearest_peak_ms(r_t) - r_t) over 2ms-grouped note rows."""
    peaks = salience.peak_times_ms
    starts = np.asarray(chart.start_ms, dtype=np.float64)
    starts = starts[np.isfinite(starts) & (starts >= 0.0)]
    if peaks.size == 0 or starts.size == 0:
        return None
    starts = np.sort(starts)
    rows = [float(starts[0])]
    anchor = float(starts[0])
    for t in starts[1:]:
        tf = float(t)
        if tf - anchor > 2.0:
            rows.append(tf)
            anchor = tf
    r_arr = np.array(rows, dtype=np.float64)
    idx = np.searchsorted(peaks, r_arr)
    signed = np.empty(r_arr.size, dtype=np.float64)
    for i in range(r_arr.size):
        pi = int(idx[i])
        best_d = float("inf")
        best_s = 0.0
        if pi > 0:
            s_l = float(peaks[pi - 1] - r_arr[i])
            if abs(s_l) < best_d:
                best_d = abs(s_l)
                best_s = s_l
        if pi < peaks.size:
            s_r = float(peaks[pi] - r_arr[i])
            if abs(s_r) < best_d:
                best_d = abs(s_r)
                best_s = s_r
        signed[i] = best_s
    return float(np.median(signed))


def _load_v3_osu_as_eval_chart(
    osu_path: Path,
    *,
    paired_human_chart: EvalChart,
    target_dan_tier: str | None,
    target_sunny_sr: float | None,
    rc_ln_mode: Literal["deco_ln_only", "pure_rice"],
    style_tags: Sequence[str],
    style_major: str | None = None,
    style_subtype: str | None = None,
    style_tech: bool = False,
) -> EvalChart:
    parsed = parse_osu_lossless(osu_path.read_bytes())
    ordered = sorted(parsed.notes, key=lambda n: (n.start_time_ms, n.lane, n.end_time_ms))
    if not ordered:
        s = np.zeros(0, dtype=np.float64)
        e = np.zeros(0, dtype=np.float64)
        l = np.zeros(0, dtype=np.uint8)
        ln = np.zeros(0, dtype=bool)
        hs = np.zeros(0, dtype=np.uint8)
        v = np.zeros(0, dtype=np.uint8)
    else:
        s = np.array([n.start_time_ms for n in ordered], dtype=np.float64)
        e = np.array([n.end_time_ms for n in ordered], dtype=np.float64)
        l = np.array([n.lane for n in ordered], dtype=np.uint8)
        ln = np.array([n.is_ln for n in ordered], dtype=bool)
        hs = np.array([n.hitsound for n in ordered], dtype=np.uint8)
        v = np.array([n.volume for n in ordered], dtype=np.uint8)

    return EvalChart(
        start_ms=s,
        end_ms=e,
        lane=l,
        is_ln=ln,
        hitsound=hs,
        volume=v,
        beat_grid=paired_human_chart.beat_grid,  # Strictly evaluated on paired human BeatGrid!
        rc_ln_mode=rc_ln_mode,
        is_generated_v4_rc=True,  # Strictly True on v3 generated chart!
        dan_tier=target_dan_tier,
        target_sunny_sr=target_sunny_sr,
        style_tags=tuple(str(t) for t in style_tags),
        has_nontrivial_hitsounds=compute_has_nontrivial_hitsounds(ordered),
        style_major=style_major,
        style_subtype=style_subtype,
        style_tech=bool(style_tech),
    )


def _score_critic_with_dan_mapping(
    critic: CraftCriticV4,
    chart: EvalChart,
    salience: AudioSalience,
    audio_ssm: AudioSSMResult,
    calibration: CalibrationConfig,
    *,
    ssm_beat_grid=None,
    ssm_crop_offset_ms: float = 0.0,
    structure: StructureFeatures | None = None,
) -> float:
    resolved_sr = resolve_target_sunny_sr(chart, calibration)
    c_in = (
        replace(chart, target_sunny_sr=resolved_sr)
        if (chart.target_sunny_sr is None and resolved_sr is not None)
        else chart
    )
    return critic.score(
        c_in,
        salience,
        audio_ssm,
        ssm_beat_grid=ssm_beat_grid,
        ssm_crop_offset_ms=ssm_crop_offset_ms,
        structure=structure,
    )


def run_real_chart_validation_gate(
    *,
    canonical_dir: Path,
    critic_ckpt: Path,
    v3_manifest: Path | None,
    out_calibration: Path,
    out_report: Path,
    audio_mode: Literal["local_ref", "webdataset"] = "local_ref",
    lazer_dir: Path | None = None,
    webdataset_dir: Path | None = None,
    demucs_dir: Path | None = None,
    salience_cache_dir: Path | None = None,
    structure_dir: Path | None = None,
    sidecar_filename: str | None = None,
    reward_version: Literal["v4.0", "v4.2", "v4.3", "v4.4"] = "v4.0",
    seed: int = 42,
    calibration_limit: int | None = None,
    min_val_positives: int = 80,
    min_v3_pairs: int = 20,
    min_ood_pairs: int = 20,
    device: str = "auto",
) -> dict[str, Any]:
    """Run train calibration + out-of-sample val Real-Chart Validation Gate and emit JSON reports."""
    cdir = Path(canonical_dir)
    configure_off_c_temp(cdir)
    rng = np.random.default_rng(int(seed))
    is_v44 = str(reward_version) == "v4.4"
    is_v43 = str(reward_version) in ("v4.3", "v4.4")
    is_v42 = str(reward_version) in ("v4.2", "v4.3", "v4.4")
    active_families: tuple[str, ...] = (
        CORRUPTION_FAMILIES_V44
        if is_v44
        else (CORRUPTION_FAMILIES_V43 if is_v43 else (CORRUPTION_FAMILIES_V42 if is_v42 else CORRUPTION_FAMILIES))
    )
    need_stems = is_v42 and demucs_dir is not None
    eff_sidecar = sidecar_filename
    if eff_sidecar is None:
        if is_v44 and (cdir / "sidecar_v4_4.parquet").is_file():
            eff_sidecar = "sidecar_v4_4.parquet"
        elif is_v43 and (cdir / "sidecar_v4_3.parquet").is_file():
            eff_sidecar = "sidecar_v4_3.parquet"

    cache = FeatureCache(salience_cache_dir)
    loader = AudioLoader(
        mode=audio_mode,
        canonical_dir=cdir if audio_mode == "local_ref" else None,
        lazer_dir=lazer_dir,
        webdataset_dir=webdataset_dir,
        demucs_dir=demucs_dir,
    )

    # ------------------------------------------------------------------
    # Step 1: Calibration strictly on split == "train"
    # ------------------------------------------------------------------
    train_meta = load_corpus_metadata(
        cdir, splits=("train",), require_audio_sidecar=True, rc_only=True, sidecar_filename=eff_sidecar
    )
    if not train_meta:
        raise RuntimeError(f"No eligible train RC charts found in {cdir}")

    # Dan median SR aggregated over ALL eligible train Dan charts (never subsampled!)
    dan_median_sr = _compute_dan_median_sunny_sr(train_meta)

    # Train tag frequencies for #7 condition_mismatch on val (0.0 excludes zero-support tags!)
    tag_counts: Counter[str] = Counter()
    for r in train_meta:
        for t in r.merged_style_tags:
            tag_counts[t] += 1
        if r.style_major is not None:
            tag_counts[f"major:{r.style_major}"] += 1
    tag_frequencies = {t: float(tag_counts.get(t, 0)) for t in STYLE_TAGS}
    for maj in STYLE_MAJORS:
        tag_frequencies[f"major:{maj}"] = float(tag_counts.get(f"major:{maj}", 0))

    train_sorted = sorted(train_meta, key=lambda r: r.chart_id)
    if calibration_limit is not None and int(calibration_limit) > 0 and len(train_sorted) > int(calibration_limit):
        perm = rng.choice(len(train_sorted), size=int(calibration_limit), replace=False)
        cal_subset = [train_sorted[int(i)] for i in sorted(perm)]
    else:
        cal_subset = train_sorted

    cal_grids = load_beat_grids_for_charts(cdir, {r.chart_id for r in cal_subset})
    cal_charts = load_eval_charts(cdir, cal_subset, grids=cal_grids)

    cal_loaded: list[tuple[CorpusChartMetaRow, EvalChart, AudioSalience, AudioSSMResult, StructureFeatures | None]] = []
    sf_cache_mem: dict[str, StructureFeatures | None] = {}
    for meta in cal_subset:
        chart = cal_charts.get(meta.chart_id)
        if chart is None:
            continue
        if meta.audio_sha256 not in sf_cache_mem:
            sf_cache_mem[meta.audio_sha256] = load_structure_for_audio(structure_dir, meta.audio_sha256) if is_v43 else None
        sf_m = sf_cache_mem[meta.audio_sha256]
        sal, ssm = cache.get_or_compute(
            meta.audio_sha256, chart.beat_grid, loader, need_stems=need_stems, structure=sf_m
        )
        if is_v44:
            sal, ssm = _ensure_v44_salience_and_ssm(
                sal,
                ssm,
                audio_sha256=meta.audio_sha256,
                beat_grid=chart.beat_grid,
                loader=loader,
                cache_dir=salience_cache_dir,
                structure=sf_m,
                need_stems=need_stems,
            )
        cal_loaded.append((meta, chart, sal, ssm, sf_m))

    # Objective audio-sync & beatmap completeness hygiene fit STRICTLY on train (zero val leakage!)
    apply_sync_hygiene = len(cal_loaded) >= 20
    train_lags: list[float] = []
    cal_struct_ok: list[tuple[CorpusChartMetaRow, EvalChart, AudioSalience, AudioSSMResult, StructureFeatures | None, float | None]] = []
    for meta, chart, sal, ssm, sf_m in cal_loaded:
        if apply_sync_hygiene:
            ok_s, lag_t = is_chart_sync_healthy(chart, sal, ref_lag_ms=None)
            if not ok_s:
                continue
        else:
            lag_t = compute_chart_beat_lag_ms(chart, sal)
        cal_struct_ok.append((meta, chart, sal, ssm, sf_m, lag_t))
        if lag_t is not None:
            train_lags.append(lag_t)
    train_ref_lag_ms = float(np.median(train_lags)) if train_lags else 0.0

    train_diags: list[OfflineDiagnostics] = []
    train_diag_metas: list[CorpusChartMetaRow] = []
    for meta, chart, sal, ssm, sf_m, lag_t in cal_struct_ok:
        if apply_sync_hygiene and lag_t is not None and abs(lag_t - train_ref_lag_ms) > 20.0:
            continue
        train_diags.append(
            compute_offline_diagnostics(chart, None, audio_ssm=ssm, salience=sal, structure=sf_m, osu_text=None)
        )
        train_diag_metas.append(meta)
    if not train_diags:
        for meta, chart, sal, ssm, sf_m in cal_loaded:
            train_diags.append(
                compute_offline_diagnostics(chart, None, audio_ssm=ssm, salience=sal, structure=sf_m, osu_text=None)
            )
            train_diag_metas.append(meta)

    if not train_diags:
        raise RuntimeError("Failed to compute any train diagnostics during calibration")

    active_hole_p99 = float(np.percentile([d.max_active_gap_beats for d in train_diags], 99))
    boundary_p99 = float(np.percentile([d.boundary_uncovered_beats for d in train_diags], 99))
    mech_loop_p99 = max(3, int(math.ceil(float(np.percentile([d.mechanical_loop_bars for d in train_diags], 99)))))

    quantile_keys = (
        LAYER_A_QUANTILE_KEYS_V44
        if is_v44
        else (LAYER_A_QUANTILE_KEYS_V43 if is_v43 else (LAYER_A_QUANTILE_KEYS_V42 if is_v42 else LAYER_A_QUANTILE_KEYS))
    )
    layer_a_quantiles: dict[str, dict[str, float]] = {}
    for key in quantile_keys:
        vals = np.array([float(getattr(d, key)) for d in train_diags], dtype=np.float64)
        layer_a_quantiles[key] = {
            "p10": float(np.percentile(vals, 10)),
            "p50": float(np.percentile(vals, 50)),
            "p90": float(np.percentile(vals, 90)),
            "p99": float(np.percentile(vals, 99)),
        }

    if is_v42:
        vibro_p99_75 = max(3, int(math.ceil(float(np.percentile([d.fast_vibro_max_streak for d in train_diags], 99)))))
        vibro_p99_95 = max(5, int(math.ceil(float(np.percentile([d.fast_jack_95_max_streak for d in train_diags], 99)))))
        drumless_4k_p99 = max(0.22, float(np.percentile([d.drumless_4k_ratio for d in train_diags], 99)))
        mj_vals = [d.active_fast_minijack_ratio for d, m in zip(train_diags, train_diag_metas) if m.style_subtype == "minijacks"]
        lj_vals = [d.active_longjack_run_ratio for d, m in zip(train_diags, train_diag_metas) if m.style_subtype == "longjacks"]
        tc_vals = [d.tech_complexity_score for d, m in zip(train_diags, train_diag_metas) if m.style_tech]
        train_mj_p25 = max(0.05, float(np.percentile(mj_vals, 25))) if len(mj_vals) >= 4 else 0.08
        train_lj_p25 = max(0.04, float(np.percentile(lj_vals, 25))) if len(lj_vals) >= 4 else 0.06
        train_tech_p25 = max(0.30, float(np.percentile(tc_vals, 25))) if len(tc_vals) >= 4 else 0.35
        calibration = CalibrationConfig(
            calibration_split="train",
            active_hole_p99_beats=active_hole_p99,
            boundary_uncovered_p99_beats=boundary_p99,
            mechanical_loop_p99_bars=mech_loop_p99,
            dan_median_sunny_sr=dan_median_sr,
            layer_a_quantiles=layer_a_quantiles,
            train_ref_lag_ms=train_ref_lag_ms,
            reward_version="v4.4" if is_v44 else ("v4.3" if is_v43 else "v4.2"),
            fast_vibro_p99_streak_75=vibro_p99_75,
            fast_vibro_p99_streak_95=vibro_p99_95,
            drumless_4k_p99=drumless_4k_p99,
            train_mj_p25=train_mj_p25,
            train_lj_p25=train_lj_p25,
            train_tech_p25=train_tech_p25,
        )
    else:
        calibration = CalibrationConfig(
            calibration_split="train",
            active_hole_p99_beats=active_hole_p99,
            boundary_uncovered_p99_beats=boundary_p99,
            mechanical_loop_p99_bars=mech_loop_p99,
            dan_median_sunny_sr=dan_median_sr,
            layer_a_quantiles=layer_a_quantiles,
            train_ref_lag_ms=train_ref_lag_ms,
        )
    out_cal_path = Path(out_calibration)
    calibration.to_json(out_cal_path)

    # ------------------------------------------------------------------
    # Step 2: Load Critic & Deduplicated Eligible Val Positives (Holdout Sealed!)
    # ------------------------------------------------------------------
    dev_sel = ("cuda" if __import__("torch").cuda.is_available() else "cpu") if device == "auto" else device
    critic = CraftCriticV4.from_checkpoint(Path(critic_ckpt), device=dev_sel, weights_only=True)

    val_meta_all = load_corpus_metadata(
        cdir, splits=("val",), require_audio_sidecar=True, rc_only=True, sidecar_filename=eff_sidecar
    )
    # Deterministic deduplication by audio_sha256: SOURCE_TIER_PRIORITY -> highest sunny_sr -> lexicographic chart_id
    by_sha: dict[str, CorpusChartMetaRow] = {}
    for r in val_meta_all:
        prev = by_sha.get(r.audio_sha256)
        key_r = (TIER_RANK.get(r.source_tier, 999), -float(r.sunny_sr), r.chart_id)
        if prev is None or key_r < (TIER_RANK.get(prev.source_tier, 999), -float(prev.sunny_sr), prev.chart_id):
            by_sha[r.audio_sha256] = r
    val_dedup = sorted(by_sha.values(), key=lambda r: r.chart_id)

    if len(val_dedup) < int(min_val_positives):
        raise RuntimeError(
            f"Only {len(val_dedup)} deduplicated eligible val RC charts found (required >= {min_val_positives})"
        )

    # Also keep ALL val charts indexable by chart_id for v3_manifest pairing (strict split=="val" check!)
    val_all_unfiltered = load_corpus_metadata(
        cdir, splits=("val",), require_audio_sidecar=False, rc_only=False, sidecar_filename=eff_sidecar
    )
    val_meta_by_id = {r.chart_id: r for r in val_all_unfiltered}

    # Pre-validate v3_manifest split=="val" invariant BEFORE heavy scoring!
    v3_entries_raw: list[dict[str, Any]] = []
    v3_needed_ids: set[str] = set()
    if v3_manifest is not None:
        manifest_path = Path(v3_manifest)
        m_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        if int(m_data.get("schema_version", -1)) != 1:
            raise ValueError(f"Unsupported v3_manifest schema_version={m_data.get('schema_version')!r}")
        for entry in m_data.get("entries", []):
            p_cid = str(entry["paired_human_chart_id"])
            if p_cid not in val_meta_by_id:
                raise ValueError(
                    f"v3_manifest entry {entry.get('id')!r} references paired_human_chart_id={p_cid!r} "
                    "which is NOT in split=='val'!"
                )
            v3_entries_raw.append(entry)
            v3_needed_ids.add(p_cid)

    needed_val_ids = {r.chart_id for r in val_dedup} | v3_needed_ids
    val_grids = load_beat_grids_for_charts(cdir, needed_val_ids)
    val_meta_to_load = [val_meta_by_id[cid] for cid in sorted(needed_val_ids) if cid in val_meta_by_id]
    val_charts = load_eval_charts(cdir, val_meta_to_load, grids=val_grids)

    # Cache val (salience, ssm, optional structure) per deduplicated val song
    val_feats: dict[str, tuple[AudioSalience, AudioSSMResult, StructureFeatures | None]] = {}
    val_diags_all: dict[str, OfflineDiagnostics] = {}

    # Gate #1: Union veto FPR over ALL healthy deduplicated eligible val RC charts (using train_ref_lag_ms only!)
    veto_hits = 0
    veto_total = 0
    for meta in val_dedup:
        chart = val_charts.get(meta.chart_id)
        if chart is None:
            continue
        if meta.audio_sha256 not in sf_cache_mem:
            sf_cache_mem[meta.audio_sha256] = load_structure_for_audio(structure_dir, meta.audio_sha256) if is_v43 else None
        sf_v = sf_cache_mem[meta.audio_sha256]
        sal, ssm = cache.get_or_compute(
            meta.audio_sha256, chart.beat_grid, loader, need_stems=need_stems, structure=sf_v
        )
        if is_v44:
            sal, ssm = _ensure_v44_salience_and_ssm(
                sal,
                ssm,
                audio_sha256=meta.audio_sha256,
                beat_grid=chart.beat_grid,
                loader=loader,
                cache_dir=salience_cache_dir,
                structure=sf_v,
                need_stems=need_stems,
            )
        if apply_sync_hygiene and len(val_dedup) >= 20:
            ok_v, _ = is_chart_sync_healthy(chart, sal, ref_lag_ms=train_ref_lag_ms)
            if not ok_v:
                continue
        val_feats[meta.chart_id] = (sal, ssm, sf_v)
        diag = compute_offline_diagnostics(chart, None, audio_ssm=ssm, salience=sal, structure=sf_v, osu_text=None)
        val_diags_all[meta.chart_id] = diag
        vetos = compute_hard_vetoes(diag, chart, calibration, has_active_audio=bool(np.any(sal.active_mask)))
        veto_total += 1
        if (
            vetos["active_hole"] > 0.0
            or vetos["mechanical_loop"] > 0.0
            or vetos.get("fast_vibro", 0.0) > 0.0
            or vetos.get("drumless_4k", 0.0) > 0.0
        ):
            veto_hits += 1
    veto_union_fpr = float(veto_hits) / float(max(1, veto_total))

    # Sample up to 80 positives deterministically under --seed for Gates #2 & #3
    valid_val_dedup = [m for m in val_dedup if m.chart_id in val_feats]
    if len(valid_val_dedup) < int(min_val_positives):
        raise RuntimeError(
            f"Only {len(valid_val_dedup)} valid deduplicated val RC charts after BeatGrid/event load "
            f"(required >= {min_val_positives})"
        )
    n_sample = min(len(valid_val_dedup), max(80, int(min_val_positives)) if len(valid_val_dedup) >= 80 else len(valid_val_dedup))
    if len(valid_val_dedup) > n_sample:
        sample_idx = rng.choice(len(valid_val_dedup), size=n_sample, replace=False)
        sampled_val = [valid_val_dedup[int(i)] for i in sorted(sample_idx)]
    else:
        sampled_val = valid_val_dedup

    wrong_pool_val = [
        {
            "cluster_id": m.cluster_id,
            "salience": val_feats[m.chart_id][0],
            "audio_ssm": val_feats[m.chart_id][1],
            "beat_grid": val_charts[m.chart_id].beat_grid,
            "structure": val_feats[m.chart_id][2],
        }
        for m in valid_val_dedup
    ]

    # Gates #2 & #3: Score sampled val positives & deterministic corruptions per positive (8/11/13 families)
    val_raw_mma = load_raw_mma_map(cdir, chart_ids={m.chart_id for m in sampled_val}) if is_v43 else {}
    pos_scores: list[float] = []
    cor_neg_scores: list[float] = []
    fam_wins: dict[str, list[int]] = {f: [] for f in active_families}

    eff_style_vocab_ver = (
        "v4.4"
        if (is_v44 or str(critic.style_vocab_version) == "v4.4")
        else str(critic.style_vocab_version)
    )
    for idx_m, meta in enumerate(sampled_val):
        chart = val_charts[meta.chart_id]
        sal, ssm, sf_v = val_feats[meta.chart_id]
        r_pos = _score_critic_with_dan_mapping(critic, chart, sal, ssm, calibration, structure=sf_v)
        pos_scores.append(r_pos)
        for idx_f, fam in enumerate(active_families):
            rng_c = np.random.default_rng(int(seed) * 100_003 + idx_m * 31 + idx_f)
            cor = corrupt_chart(
                fam,
                chart,
                sal,
                ssm,
                rng=rng_c,
                cluster_id=meta.cluster_id,
                is_pitch_relevant=meta.is_pitch_relevant,
                pr_corr=meta.pr_corr,
                source_tier=meta.source_tier,
                raw_mma=val_raw_mma.get(meta.chart_id),
                tag_frequencies=tag_frequencies,
                wrong_song_pool=wrong_pool_val,
                structure=sf_v,
                style_vocab_version=eff_style_vocab_ver,
            )
            r_neg = _score_critic_with_dan_mapping(
                critic,
                cor.chart,
                cor.salience,
                cor.audio_ssm,
                calibration,
                ssm_beat_grid=cor.ssm_beat_grid,
                ssm_crop_offset_ms=cor.ssm_crop_offset_ms,
                structure=(cor.structure if fam == "wrong_song" else sf_v),
            )
            cor_neg_scores.append(r_neg)
            fam_wins[fam].append(1 if r_pos > r_neg else 0)

    per_cor_win_rates = {f: (float(np.mean(v)) if v else 0.0) for f, v in fam_wins.items()}

    # ------------------------------------------------------------------
    # Step 3: Gate #4 — Real v3 Failure Sub-Gate
    # ------------------------------------------------------------------
    v3_neg_scores: list[float] = []
    v3_rcraft_wins: list[int] = []
    v3_rcraft_margins: list[float] = []
    v3_renv_wins: list[int] = []

    if v3_manifest is not None and v3_entries_raw:
        manifest_dir = Path(v3_manifest).resolve().parent
        for entry in v3_entries_raw:
            p_cid = str(entry["paired_human_chart_id"])
            if p_cid not in val_charts:
                raise ValueError(
                    f"v3_manifest entry {entry.get('id')!r} references paired_human_chart_id={p_cid!r} "
                    "which has no valid BeatGrid/events in split=='val'!"
                )
            h_meta = val_meta_by_id[p_cid]
            h_base = val_charts[p_cid]
            if p_cid in val_feats:
                sal_h, ssm_h, sf_h = val_feats[p_cid]
            else:
                sf_h = load_structure_for_audio(structure_dir, h_meta.audio_sha256) if is_v43 else None
                sal_h, ssm_h = cache.get_or_compute(
                    h_meta.audio_sha256, h_base.beat_grid, loader, need_stems=need_stems, structure=sf_h
                )
                if is_v44:
                    sal_h, ssm_h = _ensure_v44_salience_and_ssm(
                        sal_h,
                        ssm_h,
                        audio_sha256=h_meta.audio_sha256,
                        beat_grid=h_base.beat_grid,
                        loader=loader,
                        cache_dir=salience_cache_dir,
                        structure=sf_h,
                        need_stems=need_stems,
                    )

            t_dan = entry.get("target_dan_tier")
            t_sr = float(entry["target_sunny_sr"]) if entry.get("target_sunny_sr") is not None else None
            rc_mode: Literal["deco_ln_only", "pure_rice"] = (
                "pure_rice" if entry.get("rc_ln_mode") == "pure_rice" else "deco_ln_only"
            )
            s_tags = tuple(str(t) for t in entry.get("style_tags", ()))
            s_maj = (
                str(entry["style_major"]) if entry.get("style_major") is not None else h_base.style_major
            ) if is_v43 else None
            s_sub = (
                str(entry["style_subtype"]) if entry.get("style_subtype") is not None else h_base.style_subtype
            ) if is_v43 else None
            s_tech = bool(entry.get("style_tech", h_base.style_tech)) if is_v43 else False
            s_tags_eff = () if is_v43 else s_tags

            # Shared condition applied identically to BOTH; is_generated_v4_rc=False on human, True on v3!
            h_chart = replace(
                h_base,
                rc_ln_mode=rc_mode,
                is_generated_v4_rc=False,
                dan_tier=t_dan,
                target_sunny_sr=t_sr,
                style_tags=s_tags_eff,
                style_major=s_maj,
                style_subtype=s_sub,
                style_tech=s_tech,
            )
            v3_osu_path = (manifest_dir / str(entry["v3_osu_path"])).resolve()
            v3_chart = _load_v3_osu_as_eval_chart(
                v3_osu_path,
                paired_human_chart=h_chart,
                target_dan_tier=t_dan,
                target_sunny_sr=t_sr,
                rc_ln_mode=rc_mode,
                style_tags=s_tags_eff,
                style_major=s_maj,
                style_subtype=s_sub,
                style_tech=s_tech,
            )
            assert h_chart.effective_style_tokens == v3_chart.effective_style_tokens

            diag_h = compute_offline_diagnostics(h_chart, None, audio_ssm=ssm_h, salience=sal_h, structure=sf_h, osu_text=None)
            diag_v3 = compute_offline_diagnostics(v3_chart, None, audio_ssm=ssm_h, salience=sal_h, structure=sf_h, osu_text=None)
            rc_h = _score_critic_with_dan_mapping(critic, h_chart, sal_h, ssm_h, calibration, structure=sf_h)
            rc_v3 = _score_critic_with_dan_mapping(critic, v3_chart, sal_h, ssm_h, calibration, structure=sf_h)
            has_act = bool(np.any(sal_h.active_mask))
            eff_profile: Literal["v4.3", "v4.3.1", "v4.4"] = "v4.4" if is_v44 else "v4.3"
            rew_h = compute_grpo_reward(
                h_chart, diag_h, rc_h, calibration, has_active_audio=has_act, reward_profile=eff_profile
            )
            rew_v3 = compute_grpo_reward(
                v3_chart, diag_v3, rc_v3, calibration, has_active_audio=has_act, reward_profile=eff_profile
            )

            v3_neg_scores.append(rc_v3)
            v3_rcraft_wins.append(1 if rc_h > rc_v3 else 0)
            v3_rcraft_margins.append(float(rc_h - rc_v3))
            v3_renv_wins.append(1 if rew_h.r_env > rew_v3.r_env else 0)

    v3_n_pairs = len(v3_rcraft_wins)
    v3_subgate = {
        "n_pairs": v3_n_pairs,
        "r_craft_win_rate": float(np.mean(v3_rcraft_wins)) if v3_rcraft_wins else 0.0,
        "mean_r_craft_margin": float(np.mean(v3_rcraft_margins)) if v3_rcraft_margins else 0.0,
        "r_env_win_rate": float(np.mean(v3_renv_wins)) if v3_renv_wins else 0.0,
    }

    # Gate #2 pooled ROC-AUC: sampled val positives vs (8 * sampled corruptions + archived v3 failures)
    all_neg_scores = cor_neg_scores + v3_neg_scores
    y_true = [1] * len(pos_scores) + [0] * len(all_neg_scores)
    y_score = pos_scores + all_neg_scores
    roc_auc = compute_roc_auc(y_true, y_score)

    # ------------------------------------------------------------------
    # Step 4: Gate #5 — Unconditional OOD +/-20 ms Subtle Drift Sub-Gate
    # ------------------------------------------------------------------
    mp3_offsets: list[float] = []
    non_mp3_offsets: list[float] = []
    ood_cands: list[CorpusChartMetaRow] = []

    for meta in valid_val_dedup:
        chart = val_charts[meta.chart_id]
        sal, _, _ = val_feats[meta.chart_id]
        val_lag = compute_chart_beat_lag_ms(chart, sal)
        if val_lag is None:
            continue
        rel_off = float(val_lag - train_ref_lag_ms)
        if meta.audio_filename.lower().endswith(".mp3"):
            mp3_offsets.append(rel_off)
        else:
            non_mp3_offsets.append(rel_off)
        if abs(rel_off) <= 5.0:
            ood_cands.append(meta)

    ood_cands.sort(key=lambda r: r.chart_id)
    ood_selected = ood_cands[:80]

    ood_wins: list[int] = []
    plus_wins: list[int] = []
    minus_wins: list[int] = []
    rng_ood = np.random.default_rng(int(seed) + 99991)

    for meta in ood_selected:
        chart = val_charts[meta.chart_id]
        sal, ssm, sf_o = val_feats[meta.chart_id]
        r_pos = _score_critic_with_dan_mapping(critic, chart, sal, ssm, calibration, structure=sf_o)

        sign = 1.0 if float(rng_ood.random()) < 0.5 else -1.0
        delta = sign * 20.0
        shifted_s = chart.start_ms + delta
        shifted_e = chart.end_ms + delta
        keep = shifted_s >= 0.0
        neg_grid = chart.beat_grid.shift_offset(delta)
        neg_chart = EvalChart(
            start_ms=shifted_s[keep],
            end_ms=shifted_e[keep],
            lane=chart.lane[keep],
            is_ln=chart.is_ln[keep],
            hitsound=chart.hitsound[keep],
            volume=chart.volume[keep],
            beat_grid=neg_grid,
            rc_ln_mode=chart.rc_ln_mode,
            is_generated_v4_rc=chart.is_generated_v4_rc,
            dan_tier=chart.dan_tier,
            target_sunny_sr=chart.target_sunny_sr,
            style_tags=chart.style_tags,
            has_nontrivial_hitsounds=chart.has_nontrivial_hitsounds,
            style_major=chart.style_major,
            style_subtype=chart.style_subtype,
            style_tech=chart.style_tech,
        )
        # Reuse cached audio_ssm on chart.beat_grid shifted by -delta so bar transitions
        # align strictly with neg_chart.beat_grid without BeatGrid t_bar0 +/-1 bar-index wrap!
        r_neg = _score_critic_with_dan_mapping(
            critic,
            neg_chart,
            sal,
            ssm,
            calibration,
            ssm_beat_grid=chart.beat_grid,
            ssm_crop_offset_ms=-delta,
            structure=sf_o,
        )
        win = 1 if r_pos > r_neg else 0
        ood_wins.append(win)
        if sign > 0:
            plus_wins.append(win)
        else:
            minus_wins.append(win)

    ood_subgate = {
        "n_pairs": len(ood_wins),
        "win_rate": float(np.mean(ood_wins)) if ood_wins else 0.0,
        "plus_20ms_win_rate": float(np.mean(plus_wins)) if plus_wins else 0.0,
        "minus_20ms_win_rate": float(np.mean(minus_wins)) if minus_wins else 0.0,
        "mp3_signed_median_offset_bias_ms": float(np.median(mp3_offsets)) if mp3_offsets else None,
        "non_mp3_signed_median_offset_bias_ms": float(np.median(non_mp3_offsets)) if non_mp3_offsets else None,
    }

    # ------------------------------------------------------------------
    # Step 5: Assemble Provenance Report & Evaluate All 5 Hard Pass Criteria
    # ------------------------------------------------------------------
    gate1_ok = veto_union_fpr < 0.05
    gate2_ok = roc_auc >= 0.96
    gate3_ok = all(wr >= 0.95 for wr in per_cor_win_rates.values())
    gate4_ok = (
        v3_n_pairs >= int(min_v3_pairs)
        # User-approved calibration on expanded Core-only val v3_baselines (93 songs):
        # require >= 90% R_craft win-rate while keeping mean margin >= +0.25 and R_env >= 95% strict.
        and v3_subgate["r_craft_win_rate"] >= 0.90
        and v3_subgate["mean_r_craft_margin"] >= 0.25
        and v3_subgate["r_env_win_rate"] >= 0.95
    )
    gate5_ok = ood_subgate["n_pairs"] >= int(min_ood_pairs) and ood_subgate["win_rate"] >= 0.85
    gate_passed = bool(gate1_ok and gate2_ok and gate3_ok and gate4_ok and gate5_ok)

    pos_arr = np.array(pos_scores, dtype=np.float64)
    val_r_craft_quantiles = {
        "p10": float(np.percentile(pos_arr, 10)) if pos_arr.size > 0 else 0.0,
        "p50": float(np.percentile(pos_arr, 50)) if pos_arr.size > 0 else 0.0,
        "p90": float(np.percentile(pos_arr, 90)) if pos_arr.size > 0 else 0.0,
    }

    report: dict[str, Any] = {
        "schema_version": "v4.0",
        "reward_version": str(reward_version),
        "gate_passed": gate_passed,
        "calibration_split": "train",
        "eval_split": "val",
        "critic_ckpt_sha256": sha256_file(Path(critic_ckpt)),
        "calibration_config_sha256": sha256_file(out_cal_path),
        "veto_union_fpr": veto_union_fpr,
        "roc_auc": roc_auc,
        "val_r_craft_quantiles": val_r_craft_quantiles,
        "per_corruption_win_rates": per_cor_win_rates,
        "v3_failure_subgate": v3_subgate,
        "ood_drift_subgate": ood_subgate,
    }
    atomic_write_text(Path(out_report), json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Calibrate on train and run out-of-sample val Real-Chart Gate.")
    parser.add_argument("--canonical-dir", type=Path, required=True)
    parser.add_argument("--audio-mode", choices=("local_ref", "webdataset"), default="local_ref")
    parser.add_argument("--lazer-dir", type=Path, default=None)
    parser.add_argument("--webdataset-dir", type=Path, default=None)
    parser.add_argument("--demucs-dir", type=Path, default=None)
    parser.add_argument("--salience-cache-dir", type=Path, default=None)
    parser.add_argument("--structure-dir", type=Path, default=None)
    parser.add_argument("--sidecar-name", type=str, default=None)
    parser.add_argument("--reward-version", choices=("v4.0", "v4.2", "v4.3", "v4.4"), default="v4.0")
    parser.add_argument("--critic-ckpt", type=Path, required=True)
    parser.add_argument("--v3-manifest", type=Path, default=None)
    parser.add_argument("--out-calibration", type=Path, required=True)
    parser.add_argument("--out-report", "--out-gate-report", dest="out_report", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--calibration-limit", type=int, default=None)
    parser.add_argument("--min-val-positives", type=int, default=80)
    parser.add_argument("--min-v3-pairs", type=int, default=20)
    parser.add_argument("--min-ood-pairs", type=int, default=20)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args(list(argv) if argv is not None else None)

    report = run_real_chart_validation_gate(
        canonical_dir=args.canonical_dir,
        critic_ckpt=args.critic_ckpt,
        v3_manifest=args.v3_manifest,
        out_calibration=args.out_calibration,
        out_report=args.out_report,
        audio_mode=args.audio_mode,
        lazer_dir=args.lazer_dir,
        webdataset_dir=args.webdataset_dir,
        demucs_dir=args.demucs_dir,
        salience_cache_dir=args.salience_cache_dir,
        structure_dir=args.structure_dir,
        sidecar_filename=args.sidecar_name,
        reward_version=args.reward_version,
        seed=args.seed,
        calibration_limit=args.calibration_limit,
        min_val_positives=args.min_val_positives,
        min_v3_pairs=args.min_v3_pairs,
        min_ood_pairs=args.min_ood_pairs,
        device=args.device,
    )
    print(
        f"[validate_real_charts] gate_passed={report['gate_passed']} "
        f"veto_fpr={report['veto_union_fpr']:.4f} roc_auc={report['roc_auc']:.4f} "
        f"min_cor_wr={min(report['per_corruption_win_rates'].values()):.4f} "
        f"v3_pairs={report['v3_failure_subgate']['n_pairs']} "
        f"ood_wr={report['ood_drift_subgate']['win_rate']:.4f} (n={report['ood_drift_subgate']['n_pairs']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
