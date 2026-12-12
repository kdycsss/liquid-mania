"""Comprehensive unit, parity, and AST isolation tests for Liquid-Mania v4.4 Orthogonal Tech Precision (Rev 5).

Covers all 6 orthogonal Tech upgrades AND strict zero-regression when style_tech=False:
  1. Purified v4.4 Tech labeling (major/subtype 100% unchanged), fast sidecar_v4_4 rebuilder + v4.3 fallback, section tech gate.
  2. Sharper SFT Tech contrast boundary (p_tech_drop=0.08 for v4.4 vs 0.30 for v4.3) on global prefix & section channel.
  3. Factorized Dual-Axis Tech CFG (B=3 CPU + CUDA Graphs bit-exact parity) & exact zero-diff identity when style_tech=False.
  4. CraftCriticV4 v4.4 high-confidence tech_mismatch flips strictly on z_tech extremes (never borderline, v4.3 untouched).
  5. Upgraded 4K tech_complexity_score strictly ranking audio-aligned Tech > flat stream AND > offbeat random spam.
  6. GRPO reward v4.4 r_ergo_soft Tech exemption & r_tech weight 0.45 (zero diff when style_tech=False / v4.3.1) + 35% Tech quota.
  7. Studio Best-of-3 Tech-aware reranker (+0.25*r_tech, T<=0.55 anchor), tech_cfg_scale forwarding & accessible UI controls.
  8. Strict AST isolation across all 25 restricted files (0 violations).
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import time
from typing import Any
import wave

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import yaml

from liquid_mania.v4.audio_ssm import compute_audio_ssm
from liquid_mania.v4.dataset.build_sidecar import (
    compute_etterna_z_tech,
    derive_v43_hierarchical_style_with_reason,
    derive_v44_hierarchical_style,
    derive_v44_hierarchical_style_with_reason,
    rebuild_v44_tech_sidecar,
)
from liquid_mania.v4.dataset.schema import StyleCondition
from liquid_mania.v4.dataset.section_labeling import gate_v44_section_tech
from liquid_mania.v4.eval._corpus_io import load_corpus_metadata, resolve_sidecar_path
from liquid_mania.v4.eval.audio_salience import compute_audio_salience
from liquid_mania.v4.eval.critic import (
    CraftCriticV4,
    corrupt_chart,
    train_craft_critic,
)
from liquid_mania.v4.eval.diagnostics import (
    attach_drums_3band_to_salience,
    compute_offline_diagnostics,
)
from liquid_mania.v4.eval.grpo_reward import compute_grpo_reward
from liquid_mania.v4.eval.schema import (
    CalibrationConfig,
    EvalChart,
    OfflineDiagnostics,
)
from liquid_mania.v4.inference.schemas import CreateGenerationJobInput
from liquid_mania.v4.inference.service import V4InferenceEngine, build_generation_request
from liquid_mania.v4.model.liquid_decoder import SEC_TECH_ID
from liquid_mania.v4.model.liquid_v4_net import (
    EncodedSongContext,
    LiquidManiaV4Net,
    V4GeneratedChart,
    V4GenerationRequest,
    V4ModelConfig,
)
from liquid_mania.v4.model.prefix_cond import (
    DEFAULT_V43_P_TECH_DROP,
    DEFAULT_V44_P_TECH_DROP,
    DualAxisCFGPrefixes,
    PrefixVocab,
    blend_dual_axis_cfg_logits,
    build_dual_axis_tech_cfg_prefixes,
)
from liquid_mania.v4.timing.interface import BeatGrid, RedLine
from liquid_mania.v4.training.dataset import (
    SyncIndexEntry,
    V4ChartMeta,
    V4SFTDataset,
)
from liquid_mania.v4.training.trainer_grpo import compute_style_balanced_probs

REPO_ROOT = Path(__file__).resolve().parents[2]
SR = 48000


def _etterna_with_z_tech(target_z: float, overall: float = 24.0) -> dict[str, float]:
    """Construct exact Etterna 8D dict matching target relative Technical Z-score."""
    tech_rel = -4.216 + float(target_z) * 3.997
    return {"Overall": float(overall), "Technical": float(overall + tech_rel)}


def _make_dummy_diag(**overrides: Any) -> OfflineDiagnostics:
    base = dict(
        prec_no_air=0.90,
        recall_skeleton=0.90,
        max_active_gap_beats=2.0,
        boundary_uncovered_beats=1.0,
        accent_corr=0.60,
        layer_consistency=0.80,
        section_consistency=0.70,
        section_contrast=0.50,
        sunny_sr=7.5,
        osu_mania_sr=None,
        note_count=400,
        ln_count=0,
        stub_ln_count=0,
        mechanical_loop_bars=0,
        anchor_excess_ratio=0.01,
        illegal_snap_flip_rate=0.0,
        pr_corr=0.10,
        minijack_spacing_ok=0.80,
        wrist_degen_ratio=0.01,
        fast_vibro_max_streak=2,
        fast_jack_95_max_streak=3,
        windowed_sr_p10=7.0,
        drum_density_corr=0.50,
        drumless_4k_ratio=0.0,
        consec_jack_ratio=0.25,
        chord_1k_ratio=0.40,
        chord_2k_ratio=0.35,
        chord_3k_plus_ratio=0.25,
        fast_minijack_ratio=0.15,
        longjack_run_ratio=0.05,
        structure_boundary_alignment=0.75,
        rest_section_compliance=1.0,
        active_consec_jack_ratio=0.22,
        active_chord_1k_ratio=0.45,
        active_chord_2k_ratio=0.35,
        active_chord_3k_plus_ratio=0.20,
        active_fast_minijack_ratio=0.15,
        active_longjack_run_ratio=0.05,
        tech_complexity_score=0.72,
        oht_excess_ratio=0.10,
        ohjump_ratio=0.68,
        jump_row_count=40,
        fast_gap1_anchor_max_run=6,
        subbeat_accent_fidelity=0.78,
        beat_gated_motif_consistency=0.82,
    )
    base.update(overrides)
    return OfflineDiagnostics(**base)


def _make_cal(reward_version: str = "v4.4") -> CalibrationConfig:
    return CalibrationConfig(
        calibration_split="train",
        active_hole_p99_beats=12.0,
        boundary_uncovered_p99_beats=16.0,
        mechanical_loop_p99_bars=4,
        dan_median_sunny_sr={"alpha": 7.0, "beta": 7.5},
        layer_a_quantiles={},
        train_ref_lag_ms=0.0,
        reward_version=reward_version,  # type: ignore[arg-type]
        fast_vibro_p99_streak_75=5,
        fast_vibro_p99_streak_95=7,
        drumless_4k_p99=0.25,
        train_mj_p25=0.12,
        train_lj_p25=0.08,
        train_tech_p25=0.45,
    )


def _write_click_wav(path: Path, duration_sec: float = 8.0, bpm: float = 160.0) -> Path:
    n = int(round(duration_sec * SR))
    sig = np.zeros(n, dtype=np.float32)
    step_s = 60.0 / bpm
    t = 0.05
    while t < duration_sec - 0.05:
        i0 = int(round(t * SR))
        ln = min(int(0.025 * SR), n - i0)
        if ln > 0:
            env = np.exp(-np.linspace(0.0, 5.0, ln, dtype=np.float32))
            sig[i0 : i0 + ln] += (0.75 * env * np.sin(2.0 * np.pi * 800.0 * np.arange(ln) / SR)).astype(np.float32)
        t += step_s
    pcm = np.clip(np.round(sig * 32767.0), -32768, 32767).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
    return path


def _make_small_v44_model(device: str = "cpu") -> LiquidManiaV4Net:
    torch.manual_seed(1044)
    cfg = V4ModelConfig(
        trigger_variant="A3",
        demucs_variant="D0",
        frontend_version="v4.4",
        use_section_channel=True,
        d_model=32,
        enc_layers=4,
        dec_layers=2,
        d_ff=64,
        n_heads=2,
        d_ptr=16,
        q_chunk_size=16,
        d_z=8,
        residual_dropout=0.0,
        ssm_version="v4.4",
        use_subframe_anchor_lerp=True,
        use_aux_future_size_head=True,
    )
    return LiquidManiaV4Net(cfg).to(device).eval()


# ---------------------------------------------------------------------------
# 1. Point 1 — Purified Tech Labeling, Sidecar Rebuilder & Section Gating
# ---------------------------------------------------------------------------


def test_point1_purified_tech_labeling_preserves_major_subtype_and_rejects_loose_ranked(
    tmp_path: Path,
) -> None:
    ett_low = _etterna_with_z_tech(0.10)
    ett_mid = _etterna_with_z_tech(0.40)
    ett_hi = _etterna_with_z_tech(0.85)
    assert compute_etterna_z_tech(ett_low) == pytest.approx(0.10, abs=1e-3)
    assert compute_etterna_z_tech(ett_mid) == pytest.approx(0.40, abs=1e-3)
    assert compute_etterna_z_tech(ett_hi) == pytest.approx(0.85, abs=1e-3)

    # 1. Loose 3.0-5.0* Ranked map with rc_mixed=True and low z_tech is REJECTED in v4.4 (v4.3 accepted it)
    c43_loose, _ = derive_v43_hierarchical_style_with_reason(
        rc_major="Chordstream",
        rc_subtype="Jumpstream",
        rc_mixed=True,
        source_tier="ranked",
        etterna_8d=ett_low,
    )
    c44_loose, src_loose = derive_v44_hierarchical_style_with_reason(
        rc_major="Chordstream",
        rc_subtype="Jumpstream",
        rc_mixed=True,
        source_tier="ranked",
        etterna_8d=ett_low,
        sunny_sr=4.2,
    )
    assert c43_loose == StyleCondition(major="chordstream", subtype="jumpstream", tech=True)
    assert c44_loose == StyleCondition(major="chordstream", subtype="jumpstream", tech=False)
    assert src_loose == "none"

    # Even with z_tech=0.40, a Ranked map with sunny_sr=4.1 < 4.5 is rejected!
    c44_low_sr_ranked = derive_v44_hierarchical_style(
        rc_major="Stream",
        rc_subtype="Minitrills",
        rc_mixed=True,
        source_tier="ranked",
        etterna_8d=ett_mid,
        sunny_sr=4.1,
    )
    assert c44_low_sr_ranked == StyleCondition(major="stream", subtype="minitrills", tech=False)

    # 2. High-confidence confirmations PASS:
    # (a) tech_pack / tournament with rc_mixed=True
    assert derive_v44_hierarchical_style(
        rc_major="Stream", rc_subtype="Rolls", rc_mixed=True, source_tier="tech_pack", etterna_8d=ett_low, sunny_sr=4.0
    ) == StyleCondition(major="stream", subtype="rolls", tech=True)
    assert derive_v44_hierarchical_style(
        rc_major="Jacks", rc_subtype="Chordjacks", rc_mixed=True, source_tier="tournament", etterna_8d=ett_low, sunny_sr=4.0
    ) == StyleCondition(major="jacks", subtype="chordjacks", tech=True)

    # (b) Explicit tech keyword (post-FP filter) with rc_mixed=True
    assert derive_v44_hierarchical_style(
        rc_major="Chordstream",
        rc_subtype="Handstream",
        rc_mixed=True,
        source_tier="ranked",
        etterna_8d=ett_low,
        title="Boss Track",
        version="[Tech] 4K",
        sunny_sr=4.0,
    ) == StyleCondition(major="chordstream", subtype="handstream", tech=True)
    # False-positive keyword ("Techno" / "Hi-Tech") must NOT confirm!
    assert derive_v44_hierarchical_style(
        rc_major="Chordstream",
        rc_subtype="Handstream",
        rc_mixed=True,
        source_tier="ranked",
        etterna_8d=ett_low,
        title="DJ TECHNORCH",
        version="Hi-Tech Mix",
        sunny_sr=4.0,
    ) == StyleCondition(major="chordstream", subtype="handstream", tech=False)

    # (c) z_tech >= 0.35 AND (sunny_sr >= 4.5 or non-ranked)
    assert derive_v44_hierarchical_style(
        rc_major="Chordstream",
        rc_subtype="Jumpstream",
        rc_mixed=True,
        source_tier="ranked",
        etterna_8d=ett_mid,
        sunny_sr=5.2,
    ) == StyleCondition(major="chordstream", subtype="jumpstream", tech=True)
    assert derive_v44_hierarchical_style(
        rc_major="Stream",
        rc_subtype="Minitrills",
        rc_mixed=True,
        source_tier="graveyard",
        etterna_8d=ett_mid,
        sunny_sr=4.1,
    ) == StyleCondition(major="stream", subtype="minitrills", tech=True)

    # Supplements 1 & 2 preserved when rc_mixed=False
    assert derive_v44_hierarchical_style(
        rc_major="Jacks",
        rc_subtype="Chordjacks",
        rc_mixed=False,
        source_tier="tech_pack",
        etterna_8d=ett_hi,
        sunny_sr=6.5,
    ) == StyleCondition(major="jacks", subtype="chordjacks", tech=True)
    assert derive_v44_hierarchical_style(
        rc_major="Stream",
        rc_subtype="Rolls",
        rc_mixed=False,
        source_tier="dan_single",
        etterna_8d=ett_hi,
        title="Dan Pack",
        version="Stream Tech",
        sunny_sr=7.0,
    ) == StyleCondition(major="stream", subtype="rolls", tech=True)

    # 3. Exhaustive check: major and subtype are 100% identical to v4.3 across all combos!
    combos = [
        ("Stream", "Rolls"),
        ("Stream", "Minitrills"),
        ("Stream", None),
        ("Chordstream", "Jumpstream"),
        ("Chordstream", "Handstream"),
        ("Chordstream", "Split Trill"),
        ("Jacks", "Chordjacks"),
        ("Jacks", "Minijacks"),
        ("Jacks", "Longjacks"),
    ]
    for maj, sub in combos:
        for mixed in (False, True):
            c43, _ = derive_v43_hierarchical_style_with_reason(
                rc_major=maj, rc_subtype=sub, rc_mixed=mixed, source_tier="ranked", etterna_8d=ett_low
            )
            c44, _ = derive_v44_hierarchical_style_with_reason(
                rc_major=maj, rc_subtype=sub, rc_mixed=mixed, source_tier="ranked", etterna_8d=ett_low, sunny_sr=4.2
            )
            assert c44.major == c43.major
            assert c44.subtype == c43.subtype

    # 4. Fast standalone rebuild_v44_tech_sidecar + automatic v4.4 -> v4.3 fallback!
    cdir = tmp_path / "canonical"
    cdir.mkdir(parents=True)
    charts_rows = [
        {"chart_id": "loose_ranked", "audio_sha256": "a" * 64, "cluster_id": "c1", "split": "train", "source_tier": "ranked", "note_count": 400, "duration_sec": 60.0, "audio_filename": "a.ogg", "has_nontrivial_hitsounds": False, "title": "Pop Song", "version": "Normal"},
        {"chart_id": "true_tech_pack", "audio_sha256": "b" * 64, "cluster_id": "c2", "split": "train", "source_tier": "tech_pack", "note_count": 600, "duration_sec": 60.0, "audio_filename": "b.ogg", "has_nontrivial_hitsounds": False, "title": "Tech Map", "version": "4K"},
        {"chart_id": "high_z_ranked", "audio_sha256": "c" * 64, "cluster_id": "c3", "split": "train", "source_tier": "ranked", "note_count": 700, "duration_sec": 60.0, "audio_filename": "c.ogg", "has_nontrivial_hitsounds": False, "title": "Complex", "version": "Insane"},
    ]
    sc43_rows = [
        {"chart_id": "loose_ranked", "sunny_sr": 4.2, "sunny_sr_rates": [4.2] * 6, "dan_tier": None, "is_vibro_spam": False, "ln_median_beats": 0.0, "ln_stub_frac_095": 0.0, "chart_mode_v4": "PURE_RC", "style_major": "chordstream", "style_subtype": "jumpstream", "style_tech": True, "tech_source": "mma_mixed", "tags": ["major:chordstream", "sub:jumpstream", "style:tech"]},
        {"chart_id": "true_tech_pack", "sunny_sr": 6.8, "sunny_sr_rates": [6.8] * 6, "dan_tier": None, "is_vibro_spam": False, "ln_median_beats": 0.0, "ln_stub_frac_095": 0.0, "chart_mode_v4": "PURE_RC", "style_major": "jacks", "style_subtype": "minijacks", "style_tech": True, "tech_source": "mma_mixed", "tags": ["major:jacks", "sub:minijacks", "style:tech"]},
        {"chart_id": "high_z_ranked", "sunny_sr": 6.0, "sunny_sr_rates": [6.0] * 6, "dan_tier": None, "is_vibro_spam": False, "ln_median_beats": 0.0, "ln_stub_frac_095": 0.0, "chart_mode_v4": "PURE_RC", "style_major": "stream", "style_subtype": "rolls", "style_tech": True, "tech_source": "mma_mixed", "tags": ["major:stream", "sub:rolls", "style:tech"]},
    ]
    mma_raw_rows = [
        {"chart_id": "loose_ranked", "etterna_8d_json": json.dumps(ett_low)},
        {"chart_id": "true_tech_pack", "etterna_8d_json": json.dumps(ett_low)},
        {"chart_id": "high_z_ranked", "etterna_8d_json": json.dumps(ett_hi)},
    ]
    pq.write_table(pa.Table.from_pylist(charts_rows), cdir / "charts.parquet")
    pq.write_table(pa.Table.from_pylist(sc43_rows), cdir / "sidecar_v4_3.parquet")
    pq.write_table(pa.Table.from_pylist(mma_raw_rows), cdir / "mma_raw_v4.parquet")

    # Before sidecar_v4_4.parquet exists, automatic fallback resolves to sidecar_v4_3.parquet!
    assert resolve_sidecar_path(cdir, "sidecar_v4_4.parquet") == cdir / "sidecar_v4_3.parquet"
    meta_fb = load_corpus_metadata(cdir, splits=("train",), rc_only=True, sidecar_filename="sidecar_v4_4.parquet")
    assert len(meta_fb) == 3
    assert all(m.style_tech is True for m in meta_fb)

    # Rebuild sidecar_v4_4.parquet and verify purification + major/subtype identity!
    rep = rebuild_v44_tech_sidecar(cdir)
    assert rep["total_rows"] == 3
    assert rep["v43_tech_count"] == 3
    assert rep["v44_tech_count"] == 2
    assert rep["purified_removed_count"] == 1
    assert resolve_sidecar_path(cdir, "sidecar_v4_4.parquet") == cdir / "sidecar_v4_4.parquet"

    meta_v44 = {
        m.chart_id: m
        for m in load_corpus_metadata(cdir, splits=("train",), rc_only=True, sidecar_filename="sidecar_v4_4.parquet")
    }
    assert meta_v44["loose_ranked"].style_major == "chordstream"
    assert meta_v44["loose_ranked"].style_subtype == "jumpstream"
    assert meta_v44["loose_ranked"].style_tech is False
    assert meta_v44["true_tech_pack"].style_tech is True
    assert meta_v44["high_z_ranked"].style_tech is True

    # 5. Section-level density gate blocks flat low-density sections from sec_tech=True
    assert gate_v44_section_tech(cond_tech=True, section_note_count=18, section_duration_sec=8.0) is False
    assert gate_v44_section_tech(cond_tech=True, section_note_count=30, section_duration_sec=10.0) is False  # 3.0 NPS < 5.0
    assert gate_v44_section_tech(cond_tech=True, section_note_count=80, section_duration_sec=8.0) is True   # 10.0 NPS >= 5.0
    assert gate_v44_section_tech(cond_tech=False, section_note_count=120, section_duration_sec=8.0) is False


def test_point1_rebuild_v44_tech_sidecar_defensive_missing_columns_and_nulls(tmp_path: Path) -> None:
    """rebuild_v44_tech_sidecar must cleanly handle missing mma_raw_v4, missing source_tier, and null SR/LN fields."""
    cdir = tmp_path / "canonical_sparse"
    cdir.mkdir(parents=True)

    # charts.parquet missing `source_tier` column; mma_raw_v4.parquet intentionally absent!
    charts_rows = [
        {"chart_id": "kw_null_sr", "title": "Boss Track", "version": "[Tech] 4K"},
        {"chart_id": "plain_null_sr", "title": "Pop Song", "version": "Normal"},
    ]
    sc43_schema = pa.schema(
        [
            pa.field("chart_id", pa.string(), nullable=False),
            pa.field("sunny_sr", pa.float32(), nullable=True),
            pa.field("sunny_sr_rates", pa.list_(pa.float32()), nullable=True),
            pa.field("dan_tier", pa.string(), nullable=True),
            pa.field("is_vibro_spam", pa.bool_(), nullable=True),
            pa.field("ln_median_beats", pa.float32(), nullable=True),
            pa.field("ln_stub_frac_095", pa.float32(), nullable=True),
            pa.field("chart_mode_v4", pa.string(), nullable=False),
            pa.field("style_major", pa.string(), nullable=True),
            pa.field("style_subtype", pa.string(), nullable=True),
            pa.field("style_tech", pa.bool_(), nullable=False),
            pa.field("tech_source", pa.string(), nullable=False),
            pa.field("tags", pa.list_(pa.string()), nullable=False),
        ]
    )
    sc43_rows = [
        {
            "chart_id": "kw_null_sr",
            "sunny_sr": None,
            "sunny_sr_rates": None,
            "dan_tier": None,
            "is_vibro_spam": False,
            "ln_median_beats": None,
            "ln_stub_frac_095": None,
            "chart_mode_v4": "PURE_RC",
            "style_major": "jacks",
            "style_subtype": "minijacks",
            "style_tech": True,
            "tech_source": "mma_mixed",
            "tags": ["major:jacks", "sub:minijacks", "style:tech"],
        },
        {
            "chart_id": "plain_null_sr",
            "sunny_sr": None,
            "sunny_sr_rates": [5.0] * 6,
            "dan_tier": None,
            "is_vibro_spam": False,
            "ln_median_beats": None,
            "ln_stub_frac_095": None,
            "chart_mode_v4": "PURE_RC",
            "style_major": "stream",
            "style_subtype": "rolls",
            "style_tech": True,
            "tech_source": "mma_mixed",
            "tags": ["major:stream", "sub:rolls", "style:tech"],
        },
    ]
    pq.write_table(pa.Table.from_pylist(charts_rows), cdir / "charts.parquet")
    pq.write_table(pa.Table.from_pylist(sc43_rows, schema=sc43_schema), cdir / "sidecar_v4_3.parquet")

    rep = rebuild_v44_tech_sidecar(cdir)
    assert rep["total_rows"] == 2
    assert rep["v44_tech_count"] == 1
    assert rep["purified_removed_count"] == 1

    out_tbl = {r["chart_id"]: r for r in pq.read_table(cdir / "sidecar_v4_4.parquet").to_pylist()}
    assert out_tbl["kw_null_sr"]["style_tech"] is True
    assert out_tbl["kw_null_sr"]["sunny_sr"] == pytest.approx(0.0)
    assert out_tbl["kw_null_sr"]["ln_median_beats"] == pytest.approx(0.0)
    assert out_tbl["kw_null_sr"]["ln_stub_frac_095"] == pytest.approx(0.0)
    assert out_tbl["plain_null_sr"]["style_tech"] is False
    assert out_tbl["plain_null_sr"]["style_major"] == "stream"
    assert out_tbl["plain_null_sr"]["style_subtype"] == "rolls"


# ---------------------------------------------------------------------------
# 2. Point 2 — Sharper SFT Tech Contrast Boundary (p_tech_drop=0.08 vs 0.30)
# ---------------------------------------------------------------------------


def test_point2_sft_p_tech_drop_v44_vs_v43_global_and_section(tmp_path: Path) -> None:
    assert DEFAULT_V43_P_TECH_DROP == pytest.approx(0.30)
    assert DEFAULT_V44_P_TECH_DROP == pytest.approx(0.08)

    vocab = PrefixVocab.for_version("v4.3")
    rng_43 = np.random.default_rng(101)
    rng_44 = np.random.default_rng(101)
    kept_43 = 0
    kept_44 = 0
    trials = 2500
    for _ in range(trials):
        t43 = vocab.apply_hierarchical_training_dropout(
            "sunny:7.00", "pure_rice", style_major="jacks", style_subtype="chordjacks", style_tech=True,
            rng=rng_43, p_style_drop_all=0.0, p_tech_only=0.0, p_tech_drop=DEFAULT_V43_P_TECH_DROP,
        )
        t44 = vocab.apply_hierarchical_training_dropout(
            "sunny:7.00", "pure_rice", style_major="jacks", style_subtype="chordjacks", style_tech=True,
            rng=rng_44, p_style_drop_all=0.0, p_tech_only=0.0, p_tech_drop=DEFAULT_V44_P_TECH_DROP,
        )
        if "style:tech" in t43:
            kept_43 += 1
        if "style:tech" in t44:
            kept_44 += 1
    drop_43 = 1.0 - kept_43 / trials
    drop_44 = 1.0 - kept_44 / trials
    assert 0.26 <= drop_43 <= 0.34
    assert 0.05 <= drop_44 <= 0.11

    # Verify V4SFTDataset automatically resolves p_tech_drop=0.08 for v4.4 vs 0.30 for v4.3
    # AND applies it to BOTH global prefix dropout and section-level sec_tech dropout!
    cdir = tmp_path / "c_sft"
    cdir.mkdir(parents=True)
    sec_rows = [
        {
            "chart_id": "ch_t",
            "audio_sha256": "f" * 64,
            "n_sections": 1,
            "n_rest": 0,
            "n_edm_subsplit": 0,
            "sections_json": json.dumps(
                [{"start_sec": 0.0, "end_sec": 12.0, "mode": "style", "major": "jacks", "subtype": "minijacks", "tech": True}]
            ),
        }
    ]
    pq.write_table(pa.Table.from_pylist(sec_rows), cdir / "section_labels_v4_3.parquet")

    bg = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=160.0, meter=4)])
    starts = np.arange(500.0, 5500.0, 100.0, dtype=np.float64)
    ev_chart = EvalChart(
        start_ms=starts,
        end_ms=starts.copy(),
        lane=(np.arange(starts.size) % 4).astype(np.uint8),
        is_ln=np.zeros(starts.size, dtype=bool),
        hitsound=np.zeros(starts.size, dtype=np.uint8),
        volume=np.full(starts.size, 80, dtype=np.uint8),
        beat_grid=bg,
        rc_ln_mode="pure_rice",
        is_generated_v4_rc=False,
        target_sunny_sr=7.0,
        style_tags=("major:jacks", "sub:minijacks", "style:tech"),
        style_major="jacks",
        style_subtype="minijacks",
        style_tech=True,
    )
    meta = V4ChartMeta(
        chart_id="ch_t",
        audio_sha256="f" * 64,
        cluster_id="cl_t",
        split="train",
        source_tier="tech_pack",
        note_count=int(starts.size),
        grouped_rows_1ms=int(starts.size),
        duration_sec=8.0,
        audio_filename="a.wav",
        has_nontrivial_hitsounds=False,
        chart_mode_v4="PURE_RC",
        is_vibro_spam=False,
        sunny_sr=7.0,
        sunny_sr_rates=(7.0,) * 6,
        dan_tier=None,
        tags=("major:jacks", "sub:minijacks", "style:tech"),
        pr_corr=0.0,
        is_pitch_relevant=False,
        style_major="jacks",
        style_subtype="minijacks",
        style_tech=True,
    )
    sync_idx = {
        "ch_t": SyncIndexEntry(
            chart_id="ch_t",
            audio_sha256="f" * 64,
            is_synced=True,
            sync_reason="ok",
            coverage=1.0,
            offgrid_ratio=0.0,
            lame_mode="0x",
            lag_ms=0.0,
            shift_ms=0.0,
            contrast=10.0,
        )
    }

    wav = np.sin(2.0 * np.pi * 220.0 * np.arange(int(8.0 * SR), dtype=np.float32) / SR).astype(np.float32) * 0.2

    class _MemAudioLoader:
        def has_audio(self, _sha: str) -> bool:
            return True

        def has_demucs(self, _sha: str) -> bool:
            return False

        def load_mono_48k(self, _sha: str) -> np.ndarray:
            return wav

    cfg_v44 = V4ModelConfig(
        trigger_variant="A3", demucs_variant="D0", frontend_version="v4.4", use_section_channel=True, d_model=32, enc_layers=2, dec_layers=2, d_ff=64, n_heads=2, d_ptr=16, d_z=8
    )
    cfg_v43 = V4ModelConfig(
        trigger_variant="A3", demucs_variant="D0", frontend_version="v4.3", use_section_channel=True, d_model=32, enc_layers=2, dec_layers=2, d_ff=64, n_heads=2, d_ptr=16, d_z=8
    )
    ds_v44 = V4SFTDataset(
        [meta],
        sync_index=sync_idx,
        canonical_dir=cdir,
        audio_loader=_MemAudioLoader(),  # type: ignore[arg-type]
        salience_cache_dir=None,
        cache_dir=tmp_path / "cache44",
        model_config=cfg_v44,
        is_train=True,
        p_varispeed=0.0,
        p_mirror=0.0,
        p_grid_jitter=0.0,
        p_octave_relabel=0.0,
        p_sec_song_drop=0.0,
        p_sec_item_drop=0.0,
        grids={"ch_t": bg},
        charts={"ch_t": ev_chart},
        seed=777,
    )
    ds_v43 = V4SFTDataset(
        [meta],
        sync_index=sync_idx,
        canonical_dir=cdir,
        audio_loader=_MemAudioLoader(),  # type: ignore[arg-type]
        salience_cache_dir=None,
        cache_dir=tmp_path / "cache43",
        model_config=cfg_v43,
        is_train=True,
        p_varispeed=0.0,
        p_mirror=0.0,
        p_grid_jitter=0.0,
        p_octave_relabel=0.0,
        p_sec_song_drop=0.0,
        p_sec_item_drop=0.0,
        grids={"ch_t": bg},
        charts={"ch_t": ev_chart},
        seed=777,
    )
    assert ds_v44.p_tech_drop == pytest.approx(0.08)
    assert ds_v43.p_tech_drop == pytest.approx(0.30)

    # Sample 120 items each and verify section-level sec_tech retention is strictly higher for v4.4 (~92% vs ~70%)!
    sec_tech_44 = 0
    sec_tech_43 = 0
    n_draws = 120
    for _ in range(n_draws):
        it44 = ds_v44[0]
        it43 = ds_v43[0]
        if bool(np.any(it44["step_section_ids"][:, 2] == SEC_TECH_ID)):
            sec_tech_44 += 1
        if bool(np.any(it43["step_section_ids"][:, 2] == SEC_TECH_ID)):
            sec_tech_43 += 1
    assert sec_tech_44 / n_draws >= 0.84
    assert sec_tech_43 / n_draws <= 0.80
    assert sec_tech_44 > sec_tech_43


# ---------------------------------------------------------------------------
# 3. Point 3 — Factorized Dual-Axis Tech CFG (CPU + CUDA Graphs Bit-Exact Parity)
# ---------------------------------------------------------------------------


def test_point3_dual_axis_tech_cfg_prefixes_formula_parity_and_nontech_identity() -> None:
    vocab = PrefixVocab.for_version("v4.4")
    assert vocab.is_hierarchical is True
    assert PrefixVocab(vocab_version="v4.4").is_hierarchical is True
    assert PrefixVocab.for_version("v4.3").tokens == vocab.tokens

    # Ensure zero duplicate method definitions in prefix_cond.py
    pc_tree = ast.parse(
        (REPO_ROOT / "src" / "liquid_mania" / "v4" / "model" / "prefix_cond.py").read_text(encoding="utf-8")
    )
    for node in ast.walk(pc_tree):
        if isinstance(node, ast.ClassDef) and node.name == "PrefixVocab":
            meth_names = [n.name for n in node.body if isinstance(n, ast.FunctionDef)]
            assert meth_names.count("build_dual_axis_tech_cfg_prefixes") == 1

    # 1. Dual-Axis prefix construction
    dual = build_dual_axis_tech_cfg_prefixes(
        vocab,
        "sunny:8.00",
        "pure_rice",
        style_major="chordstream",
        style_subtype="handstream",
        style_tech=True,
    )
    assert isinstance(dual, DualAxisCFGPrefixes)
    assert dual.is_dual_axis is True
    assert dual.pos_tokens == ["sunny:8.00", "rc_mode:pure_rice", "pr_pol:pos", "major:chordstream", "sub:handstream", "style:tech"]
    assert dual.mid_tokens == ["sunny:8.00", "rc_mode:pure_rice", "pr_pol:pos", "major:chordstream", "sub:handstream"]
    assert dual.uncond_tokens == ["sunny:8.00", "rc_mode:pure_rice", "pr_pol:pos", "style:unk"]

    # Degenerates cleanly when style_tech=False or style_major is None
    non_tech = build_dual_axis_tech_cfg_prefixes(
        vocab, "sunny:8.00", "pure_rice", style_major="chordstream", style_subtype="handstream", style_tech=False
    )
    assert non_tech.is_dual_axis is False
    assert non_tech.mid_tokens == non_tech.pos_tokens

    standalone_tech = build_dual_axis_tech_cfg_prefixes(
        vocab, "sunny:8.00", "pure_rice", style_major=None, style_subtype=None, style_tech=True
    )
    assert standalone_tech.is_dual_axis is False
    assert standalone_tech.mid_tokens == standalone_tech.pos_tokens

    # 2. Exact mathematical blending formula
    p = torch.tensor([1.0, 2.0, -0.5, 3.0])
    m = torch.tensor([0.2, 1.5, 0.1, 1.0])
    u = torch.tensor([-0.3, 0.5, 0.4, 0.2])
    out = blend_dual_axis_cfg_logits(p, m, u, cfg_scale=1.2, tech_cfg_scale=1.6)
    expected = u + 1.2 * (m - u) + 1.6 * (p - m)
    assert torch.allclose(out, expected, atol=1e-6)
    # When w_tech == w_cfg, collapses algebraically to standard 2-branch CFG: u + w*(p - u)
    out_eq = blend_dual_axis_cfg_logits(p, m, u, cfg_scale=1.5, tech_cfg_scale=1.5)
    assert torch.allclose(out_eq, u + 1.5 * (p - u), atol=1e-6)

    # 3. End-to-end model verification on CPU:
    model = _make_small_v44_model("cpu")
    bg = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=160.0, meter=4)])
    wav = (0.3 * np.sin(2.0 * np.pi * 440.0 * np.arange(int(3.0 * SR), dtype=np.float32) / SR)).astype(np.float32)

    # (a) Exact ZERO-DIFF identity when style_tech=False across tech_cfg_scale=0.0 vs 1.6 vs 2.8!
    req_nt_0 = V4GenerationRequest(
        waveform=wav, beat_grid=bg, diff_token="sunny:7.00", rc_ln_mode="pure_rice",
        style_major="jacks", style_subtype="chordjacks", style_tech=False,
        cfg_scale=1.4, tech_cfg_scale=0.0, temperature=0.7, seed=42,
    )
    ctx_nt = model.encode_song(req_nt_0)
    assert ctx_nt.use_dual_tech_cfg is False
    c_nt_0 = model.decode_from_encoded(ctx_nt, req_nt_0, max_steps=40, use_cuda_graphs=False)
    c_nt_16 = model.decode_from_encoded(ctx_nt, replace(req_nt_0, tech_cfg_scale=1.6), max_steps=40, use_cuda_graphs=False)
    c_nt_28 = model.decode_from_encoded(ctx_nt, replace(req_nt_0, tech_cfg_scale=2.8), max_steps=40, use_cuda_graphs=False)
    assert c_nt_0.metadata["dual_axis_tech_cfg"] is False
    assert c_nt_16.metadata["dual_axis_tech_cfg"] is False
    np.testing.assert_array_equal(c_nt_0.note_start_ms, c_nt_16.note_start_ms)
    np.testing.assert_array_equal(c_nt_0.lanes, c_nt_16.lanes)
    np.testing.assert_array_equal(c_nt_0.note_start_ms, c_nt_28.note_start_ms)
    np.testing.assert_array_equal(c_nt_0.lanes, c_nt_28.lanes)

    # (b) Dual-axis B=3 active when style_tech=True, style_major!=None, tech_cfg_scale>0, cfg_scale>1
    req_tech = V4GenerationRequest(
        waveform=wav, beat_grid=bg, diff_token="sunny:7.00", rc_ln_mode="deco_ln_only",
        style_major="jacks", style_subtype="minijacks", style_tech=True,
        cfg_scale=1.3, tech_cfg_scale=1.8, temperature=0.0, seed=7,
    )
    ctx_t = model.encode_song(req_tech)
    assert ctx_t.use_dual_tech_cfg is True
    assert ctx_t.q_init_all is not None and ctx_t.q_init_all.shape == (3, model.config.d_ptr)
    c_t_dual = model.decode_from_encoded(ctx_t, req_tech, max_steps=45, use_cuda_graphs=False)
    assert c_t_dual.metadata["dual_axis_tech_cfg"] is True
    assert c_t_dual.metadata["tech_cfg_scale"] == pytest.approx(1.8)
    # Exact parity between encode_song+decode_from_encoded and generate()
    c_t_gen = model.generate(req_tech, max_steps=45)
    np.testing.assert_array_equal(c_t_dual.note_start_ms, c_t_gen.note_start_ms)
    np.testing.assert_array_equal(c_t_dual.lanes, c_t_gen.lanes)
    np.testing.assert_array_equal(c_t_dual.note_end_ms, c_t_gen.note_end_ms)

    # (c) Step-0 mathematical check of B=3 pointer query blending against 3 independent single-branch calls!
    with torch.inference_mode():
        assert ctx_t.h_init is not None
        q_pos = model.decoder.project_pointer_query(ctx_t.h_init[0:1])[0]
        q_mid = model.decoder.project_pointer_query(ctx_t.h_init[1:2])[0]
        q_unc = model.decoder.project_pointer_query(ctx_t.h_init[2:3])[0]
        assert torch.allclose(ctx_t.q_init_all[0], q_pos, atol=1e-6)
        assert torch.allclose(ctx_t.q_init_all[1], q_mid, atol=1e-6)
        assert torch.allclose(ctx_t.q_init_all[2], q_unc, atol=1e-6)
        enc_k_sub = ctx_t.enc_k_2d[:16]
        dots_b3 = torch.matmul(enc_k_sub, ctx_t.q_init_all.T)
        blended_b3 = dots_b3[:, 2] + 1.3 * (dots_b3[:, 1] - dots_b3[:, 2]) + 1.8 * (dots_b3[:, 0] - dots_b3[:, 1])
        blended_ref = (
            torch.mv(enc_k_sub, q_unc)
            + 1.3 * (torch.mv(enc_k_sub, q_mid) - torch.mv(enc_k_sub, q_unc))
            + 1.8 * (torch.mv(enc_k_sub, q_pos) - torch.mv(enc_k_sub, q_mid))
        )
        assert torch.allclose(blended_b3, blended_ref, atol=1e-5)


    # (d) Reject non-finite / negative tech_cfg_scale across encode_song, decode_from_encoded, and generate
    for bad_val in (float("nan"), float("inf"), float("-inf"), -0.5):
        with pytest.raises(ValueError, match="tech_cfg_scale"):
            model.encode_song(replace(req_tech, tech_cfg_scale=bad_val))
        with pytest.raises(ValueError, match="tech_cfg_scale"):
            model.decode_from_encoded(ctx_t, req_tech, tech_cfg_scale=bad_val, max_steps=16, use_cuda_graphs=False)
        with pytest.raises(ValueError, match="tech_cfg_scale"):
            model.generate(replace(req_tech, tech_cfg_scale=bad_val), max_steps=16)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for B=3 CUDA Graph parity test")
def test_point3_dual_axis_tech_cfg_cuda_graphs_bit_exact_parity() -> None:
    model = _make_small_v44_model("cuda")
    bg = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=170.0, meter=4)])
    wav = (0.3 * np.sin(2.0 * np.pi * 330.0 * np.arange(int(4.0 * SR), dtype=np.float32) / SR)).astype(np.float32)

    req_tech = V4GenerationRequest(
        waveform=wav,
        beat_grid=bg,
        diff_token="sunny:7.50",
        rc_ln_mode="deco_ln_only",
        style_major="jacks",
        style_subtype="minijacks",
        style_tech=True,
        cfg_scale=1.3,
        tech_cfg_scale=1.7,
        temperature=0.75,
        seed=2044,
    )
    ctx = model.encode_song(req_tech)
    c_eager = model.decode_from_encoded(ctx, req_tech, max_steps=64, use_cuda_graphs=False)
    c_graph = model.decode_from_encoded(ctx, req_tech, max_steps=64, use_cuda_graphs=True)
    # Replay cached B=3 graph a second time with same seed -> still bit-exact!
    c_graph_2 = model.decode_from_encoded(ctx, req_tech, max_steps=64, use_cuda_graphs=True)

    assert c_eager.metadata["dual_axis_tech_cfg"] is True
    assert c_graph.metadata["dual_axis_tech_cfg"] is True
    np.testing.assert_array_equal(c_eager.note_start_ms, c_graph.note_start_ms)
    np.testing.assert_array_equal(c_eager.note_end_ms, c_graph.note_end_ms)
    np.testing.assert_array_equal(c_eager.lanes, c_graph.lanes)
    np.testing.assert_array_equal(c_eager.hitsound, c_graph.hitsound)
    np.testing.assert_array_equal(c_eager.volume, c_graph.volume)
    np.testing.assert_array_equal(c_eager.note_start_ms, c_graph_2.note_start_ms)
    np.testing.assert_array_equal(c_eager.lanes, c_graph_2.lanes)

    # Verify B=2 non-tech CUDA graph on same ctx NEVER collides with B=3 graph and matches eager bit-exact!
    req_nt = replace(req_tech, style_tech=False, tech_cfg_scale=1.7)
    c_nt_eager = model.decode_from_encoded(ctx, req_nt, max_steps=64, use_cuda_graphs=False)
    c_nt_graph = model.decode_from_encoded(ctx, req_nt, max_steps=64, use_cuda_graphs=True)
    assert c_nt_graph.metadata["dual_axis_tech_cfg"] is False
    np.testing.assert_array_equal(c_nt_eager.note_start_ms, c_nt_graph.note_start_ms)
    np.testing.assert_array_equal(c_nt_eager.lanes, c_nt_graph.lanes)
    assert len(ctx._cuda_graph_cache) == 2


# ---------------------------------------------------------------------------
# 4. Point 4 — CraftCriticV4 v4.4 High-Confidence tech_mismatch Negatives
# ---------------------------------------------------------------------------


def test_point4_critic_v44_high_confidence_tech_mismatch_only_on_extremes(tmp_path: Path) -> None:
    bg = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=160.0, meter=4)])
    wav = (0.35 * np.sin(2.0 * np.pi * 220.0 * np.arange(int(6.0 * SR), dtype=np.float32) / SR)).astype(np.float32)
    sal = compute_audio_salience(wav, SR)
    ssm = compute_audio_ssm(wav, bg, sample_rate=SR)

    starts = np.arange(200.0, 5200.0, 100.0, dtype=np.float64)
    base_chart = EvalChart(
        start_ms=starts,
        end_ms=starts.copy(),
        lane=(np.arange(starts.size) % 4).astype(np.uint8),
        is_ln=np.zeros(starts.size, dtype=bool),
        hitsound=np.zeros(starts.size, dtype=np.uint8),
        volume=np.full(starts.size, 80, dtype=np.uint8),
        beat_grid=bg,
        rc_ln_mode="pure_rice",
        is_generated_v4_rc=False,
        target_sunny_sr=7.0,
        style_tags=("major:stream", "sub:rolls", "style:tech"),
        style_major="stream",
        style_subtype="rolls",
        style_tech=True,
    )

    def _count_tech_flips(
        chart: EvalChart,
        *,
        z_tech: float,
        source_tier: str,
        vocab_ver: str,
        n_trials: int = 400,
    ) -> tuple[int, list[Any]]:
        raw_mma = {
            "core_6d": {"Stream": 0.85, "Chordstream": 0.02, "Jacks": 0.01},
            "subtype_20d": {"Rolls": 0.50, "Jumpstream": 0.01, "Chordjacks": 0.01},
            "etterna_8d": _etterna_with_z_tech(z_tech),
        }
        flips = 0
        samples = []
        for i in range(n_trials):
            cor = corrupt_chart(
                "condition_mismatch",
                chart,
                sal,
                ssm,
                rng=np.random.default_rng(1000 + i),
                source_tier=source_tier,
                raw_mma=raw_mma,
                style_vocab_version=vocab_ver,
            )
            if cor.meta.get("tech_mismatch"):
                flips += 1
                samples.append(cor)
                # Major & subtype MUST stay identical when tech flips!
                assert cor.chart.style_major == chart.style_major
                assert cor.chart.style_subtype == chart.style_subtype
                assert cor.chart.style_tech is (not chart.style_tech)
                assert cor.disable_dropout_slot == "style"
        return flips, samples

    # 1. High-confidence tech=True (z_tech >= 0.75 on ranked) -> ~25% flips to tech=False
    flips_hi, _ = _count_tech_flips(base_chart, z_tech=0.90, source_tier="ranked", vocab_ver="v4.4")
    assert 65 <= flips_hi <= 135  # ~25% of 400

    # 2. tech_pack with z_tech >= 0.50 -> ~25% flips to tech=False
    flips_tp, _ = _count_tech_flips(base_chart, z_tech=0.55, source_tier="tech_pack", vocab_ver="v4.4")
    assert 65 <= flips_tp <= 135

    # 3. High-confidence non-tech (tech=False, z_tech <= -0.50) -> ~25% flips to tech=True
    nontech_chart = replace(base_chart, style_tech=False, style_tags=("major:stream", "sub:rolls"))
    flips_nt, _ = _count_tech_flips(nontech_chart, z_tech=-0.65, source_tier="ranked", vocab_ver="v4.4")
    assert 65 <= flips_nt <= 135

    # 4. NEVER flip borderline charts!
    flips_b1, _ = _count_tech_flips(base_chart, z_tech=0.60, source_tier="ranked", vocab_ver="v4.4")
    flips_b2, _ = _count_tech_flips(nontech_chart, z_tech=-0.20, source_tier="ranked", vocab_ver="v4.4")
    flips_b3, _ = _count_tech_flips(nontech_chart, z_tech=0.95, source_tier="ranked", vocab_ver="v4.4")
    flips_b4, _ = _count_tech_flips(base_chart, z_tech=-0.80, source_tier="ranked", vocab_ver="v4.4")
    assert flips_b1 == 0
    assert flips_b2 == 0
    assert flips_b3 == 0
    assert flips_b4 == 0

    # 5. Legacy v4.3 style_vocab_version stays 100% untouched (0 tech flips even on extremes!)
    flips_v43_hi, _ = _count_tech_flips(base_chart, z_tech=1.50, source_tier="tech_pack", vocab_ver="v4.3")
    flips_v43_lo, _ = _count_tech_flips(nontech_chart, z_tech=-1.50, source_tier="ranked", vocab_ver="v4.3")
    assert flips_v43_hi == 0
    assert flips_v43_lo == 0

    # 6. CraftCriticV4 v4.4 preserves style_vocab_version="v4.4" across checkpoint save/load
    c44 = CraftCriticV4(
        in_channels=37,
        global_align_dim=37,
        num_style_tokens=13,
        style_vocab_version="v4.4",
        d_model=16,
        d_ff=32,
        cond_dim=16,
        dilations=(1, 2),
        dropout=0.0,
        grad_checkpoint=False,
    ).eval()
    ckpt_p = tmp_path / "critic_v44_sv.pt"
    c44.save_checkpoint(ckpt_p)
    c44_re = CraftCriticV4.from_checkpoint(ckpt_p, device="cpu", weights_only=True)
    assert c44_re.style_vocab_version == "v4.4"
    assert 0.0 <= c44_re.score(base_chart, sal, ssm) <= 1.0


# ---------------------------------------------------------------------------
# 5. Point 5a — Upgraded True 4K Tech Score (diagnostics.py)
# ---------------------------------------------------------------------------


def test_point5a_upgraded_tech_complexity_score_ranks_aligned_tech_above_flat_and_offbeat_spam() -> None:
    bpm = 180.0
    beat_ms = 60000.0 / bpm  # 333.333 ms
    bg = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=bpm, meter=4)])
    n_bars = 8
    dur_s = (n_bars * 4 + 1) * beat_ms / 1000.0
    n_samp = int(round(dur_s * SR))
    wav = np.zeros(n_samp, dtype=np.float32)

    # Build a rich, audio-aligned 4K Tech pattern:
    # Mixes 1/4, 1/2, 1/3, 1/6, 3/8, 3/4 subdivisions + L/R hand-load shifts + controlled minijack-shifts + 1K/2K/3K/4K modulation
    bar_offsets_beats = [
        # Bar rhythm skeleton (beats within a 4-beat bar)
        (0.00, [0, 1, 2, 3]),        # 4K downbeat
        (0.25, [0, 2]),              # 2K (1/4)
        (0.50, [0, 3]),              # 2K left-anchor 0 minijack + right shift 2->3 (1/4)
        (0.875, [1, 2]),             # 2K (3/8 syncopation!)
        (1.00, [1]),                 # 1K left-anchor 1 + right drop (1/8 grace!)
        (1.1667, [0]),               # 1K (1/6 triplet burst, left-heavy window)
        (1.3333, [1, 0]),            # 2K (1/6 left-heavy)
        (1.6667, [2, 3]),            # 2K (1/3 shift to right-heavy window!)
        (2.00, [2, 3, 1]),           # 3K accent (1/3)
        (2.25, [3]),                 # 1K right-anchor 3 + left drop (1/4)
        (2.50, [2, 3]),              # 2K right-heavy (1/4)
        (2.75, [0, 3]),              # 2K right-anchor 3 minijack + left shift ->0 (1/4)
        (3.50, [0, 1, 2]),           # 3K (3/4 syncopated accent!)
    ]

    tech_s: list[float] = []
    tech_l: list[int] = []
    onset_times_ms: list[float] = []

    for b in range(n_bars):
        for off_b, lanes in bar_offsets_beats:
            t_ms = float(bg.beat_to_ms(b * 4.0 + off_b))
            onset_times_ms.append(t_ms)
            # Place crisp 15 ms snare/kick acoustic transient at exact onset time!
            i0 = int(round(t_ms * SR / 1000.0))
            ln = min(int(0.018 * SR), n_samp - i0)
            if ln > 0:
                env = np.exp(-np.linspace(0.0, 5.5, ln, dtype=np.float32))
                freq = 120.0 if len(lanes) >= 3 else 1100.0
                wav[i0 : i0 + ln] += (0.85 * env * np.sin(2.0 * np.pi * freq * np.arange(ln) / SR)).astype(np.float32)
            for l_i in lanes:
                tech_s.append(t_ms)
                tech_l.append(l_i)

    sal = attach_drums_3band_to_salience(compute_audio_salience(wav, SR), drums_waveform=wav, sample_rate=SR)
    ssm = compute_audio_ssm(wav, bg, sample_rate=SR, drums_waveform=wav)

    def _to_chart(starts_l: list[float], lanes_l: list[int]) -> EvalChart:
        s_arr = np.asarray(starts_l, dtype=np.float64)
        l_arr = np.asarray(lanes_l, dtype=np.uint8)
        order = np.lexsort((l_arr, s_arr))
        s_arr = s_arr[order]
        l_arr = l_arr[order]
        return EvalChart(
            start_ms=s_arr,
            end_ms=s_arr.copy(),
            lane=l_arr,
            is_ln=np.zeros(s_arr.size, dtype=bool),
            hitsound=np.zeros(s_arr.size, dtype=np.uint8),
            volume=np.full(s_arr.size, 80, dtype=np.uint8),
            beat_grid=bg,
            rc_ln_mode="pure_rice",
            is_generated_v4_rc=True,
            target_sunny_sr=7.5,
        )

    # Chart 1: Genuine audio-aligned 4K Tech
    ch_tech = _to_chart(tech_s, tech_l)

    # Chart 2: Flat uniform 1/4th stream (0-1-2-3 1K on every 1/4 beat)
    flat_s: list[float] = []
    flat_l: list[int] = []
    for k in range(n_bars * 16):
        flat_s.append(float(bg.beat_to_ms(k * 0.25)))
        flat_l.append(k % 4)
    ch_flat = _to_chart(flat_s, flat_l)

    # Chart 3: Offbeat random spam (unaligned non-1/4th timings strictly > 30 ms away from acoustic peaks!)
    rng_spam = np.random.default_rng(999)
    onset_arr = np.asarray(onset_times_ms, dtype=np.float64)
    spam_s: list[float] = []
    spam_l: list[int] = []
    t_cur = 35.0
    max_t = float(onset_arr[-1])
    while t_cur < max_t:
        step = float(rng_spam.choice([0.1667, 0.3333, 0.375, 0.125])) * beat_ms + float(rng_spam.uniform(-12.0, 12.0))
        t_cur += max(55.0, step)
        if t_cur >= max_t:
            break
        # Shift away from any acoustic onset peak if accidentally within 30 ms
        if float(np.min(np.abs(onset_arr - t_cur))) < 30.0:
            t_cur += 42.0
            if t_cur >= max_t or float(np.min(np.abs(onset_arr - t_cur))) < 25.0:
                continue
        k_sz = int(rng_spam.choice([1, 2, 3]))
        for l_i in rng_spam.choice(4, size=k_sz, replace=False):
            spam_s.append(t_cur)
            spam_l.append(int(l_i))
    ch_spam = _to_chart(spam_s, spam_l)

    d_tech = compute_offline_diagnostics(ch_tech, audio_ssm=ssm, salience=sal, drums_3band_100hz=sal.drums_3band_100hz)
    d_flat = compute_offline_diagnostics(ch_flat, audio_ssm=ssm, salience=sal, drums_3band_100hz=sal.drums_3band_100hz)
    d_spam = compute_offline_diagnostics(ch_spam, audio_ssm=ssm, salience=sal, drums_3band_100hz=sal.drums_3band_100hz)

    assert 0.0 <= d_tech.tech_complexity_score <= 1.0
    assert 0.0 <= d_flat.tech_complexity_score <= 1.0
    assert 0.0 <= d_spam.tech_complexity_score <= 1.0
    assert d_tech.tech_complexity_score >= 0.65
    assert d_tech.tech_complexity_score > d_flat.tech_complexity_score + 0.35
    assert d_tech.tech_complexity_score > d_spam.tech_complexity_score + 0.30


# ---------------------------------------------------------------------------
# 6. Point 5b/c — GRPO Reward v4.4 Tech Exemption, 0.45 Weight & 35% Quota
# ---------------------------------------------------------------------------


def test_point5bc_grpo_reward_tech_exemption_and_35pct_tech_prompt_quota() -> None:
    cal_v44 = _make_cal("v4.4")
    cal_v43 = _make_cal("v4.3")
    bg = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=180.0, meter=4)])

    ch_nt = EvalChart(
        start_ms=np.array([100.0], dtype=np.float64),
        end_ms=np.array([100.0], dtype=np.float64),
        lane=np.array([0], dtype=np.uint8),
        is_ln=np.array([False], dtype=bool),
        hitsound=np.array([0], dtype=np.uint8),
        volume=np.array([80], dtype=np.uint8),
        beat_grid=bg,
        rc_ln_mode="pure_rice",
        is_generated_v4_rc=True,
        target_sunny_sr=7.5,
        style_major="chordstream",
        style_subtype="handstream",
        style_tech=False,
    )
    ch_tech = replace(ch_nt, style_tech=True)

    # Diagnostic with oht=0.11, ohjump=0.70 (between non-tech 0.04/0.58 and tech 0.12/0.72!)
    diag = _make_dummy_diag(
        oht_excess_ratio=0.11,
        ohjump_ratio=0.70,
        jump_row_count=40,
        fast_gap1_anchor_max_run=6,
        tech_complexity_score=0.64,  # v4.4 r_tech = (0.64-0.48)/0.32 = 0.50
    )

    # 1. v4.4 + style_tech=True -> relaxed r_ergo_soft == 1.0 AND r_tech weight 0.45!
    out_v44_t = compute_grpo_reward(ch_tech, diag, 0.85, cal_v44, reward_profile="v4.4")
    out_v44_nt = compute_grpo_reward(ch_nt, diag, 0.85, cal_v44, reward_profile="v4.4")
    assert out_v44_t.r_ergo_soft == pytest.approx(1.0, abs=1e-6)
    # Non-tech gets exact legacy 0.04 / 0.58 penalty!
    exp_p_oht_nt = (0.11 - 0.04) / 0.16
    exp_p_ohj_nt = (0.70 - 0.58) / 0.28
    exp_ergo_nt = 1.0 - (0.40 * exp_p_oht_nt + 0.30 * exp_p_ohj_nt)
    assert out_v44_nt.r_ergo_soft == pytest.approx(exp_ergo_nt, abs=1e-6)
    assert out_v44_t.r_ergo_soft > out_v44_nt.r_ergo_soft

    # Verify exact r_style_base = 0.55*r_pattern + 0.45*r_tech for v4.4 tech vs r_pattern for non-tech
    r_pattern = out_v44_nt.r_style
    exp_r_tech_v44 = (0.64 - 0.48) / 0.32
    assert out_v44_t.r_style == pytest.approx(0.55 * r_pattern + 0.45 * exp_r_tech_v44, abs=1e-6)

    # Extreme anti-ergo guardrail STILL fires even when style_tech=True (oht=0.28, ohj=1.0)
    diag_extreme = replace(diag, oht_excess_ratio=0.28, ohjump_ratio=1.0)
    out_v44_t_ext = compute_grpo_reward(ch_tech, diag_extreme, 0.85, cal_v44, reward_profile="v4.4")
    assert out_v44_t_ext.r_ergo_soft < 0.40

    # 2. v4.3.1 stays 100% untouched even when style_tech=True!
    out_v431_t = compute_grpo_reward(ch_tech, diag, 0.85, cal_v43, reward_profile="v4.3.1")
    assert out_v431_t.r_ergo_soft == pytest.approx(exp_ergo_nt, abs=1e-6)
    exp_r_tech_v431 = (0.64 - 0.55) / 0.30
    assert out_v431_t.r_style == pytest.approx(0.70 * r_pattern + 0.30 * exp_r_tech_v431, abs=1e-6)

    # 3. GRPO prompt sampler hits exact 35% tech quota balanced across stream/chordstream/jacks/standalone tech!
    @dataclass
    class _Row:
        style_major: str | None
        style_tech: bool

    rows = (
        [_Row("stream", False)] * 50
        + [_Row("chordstream", False)] * 30
        + [_Row("jacks", False)] * 10
        + [_Row("stream", True)] * 4
        + [_Row("chordstream", True)] * 3
        + [_Row("jacks", True)] * 2
        + [_Row(None, True)] * 1
    )
    base_w = np.ones(len(rows), dtype=np.float64)
    probs = compute_style_balanced_probs(rows, base_w, target_tech_prompt_frac=0.35)
    assert float(np.sum(probs)) == pytest.approx(1.0, abs=1e-9)

    tech_mass = sum(float(probs[i]) for i, r in enumerate(rows) if r.style_tech)
    assert tech_mass == pytest.approx(0.35, abs=1e-6)

    # Each of the 4 tech buckets gets equal share (0.35 / 4 = 0.0875)
    for maj_key in ("stream", "chordstream", "jacks", None):
        m_mass = sum(float(probs[i]) for i, r in enumerate(rows) if r.style_tech and r.style_major == maj_key)
        assert m_mass == pytest.approx(0.35 / 4.0, abs=1e-6)

    # Non-tech majors stay strictly 1:1:1 balanced (0.65 / 3 each)
    for maj_key in ("stream", "chordstream", "jacks"):
        m_mass = sum(float(probs[i]) for i, r in enumerate(rows) if (not r.style_tech) and r.style_major == maj_key)
        assert m_mass == pytest.approx(0.65 / 3.0, abs=1e-6)

    # Verify YAML configs carry the exact v4.4 parameters
    sft_cfg = yaml.safe_load((REPO_ROOT / "configs" / "v4" / "train_v4_4_sft.yaml").read_text(encoding="utf-8"))
    grpo_cfg = yaml.safe_load((REPO_ROOT / "configs" / "v4" / "train_v4_4_grpo.yaml").read_text(encoding="utf-8"))
    critic_cfg = yaml.safe_load((REPO_ROOT / "configs" / "v4" / "critic_v4_4.yaml").read_text(encoding="utf-8"))
    assert sft_cfg["data"]["sidecar_name"] == "sidecar_v4_4.parquet"
    assert sft_cfg["data"]["p_tech_drop"] == pytest.approx(0.08)
    assert grpo_cfg["data"]["sidecar_name"] == "sidecar_v4_4.parquet"
    assert grpo_cfg["grpo"]["target_tech_prompt_frac"] == pytest.approx(0.35)
    assert critic_cfg["sidecar_name"] == "sidecar_v4_4.parquet"


# ---------------------------------------------------------------------------
# 7. Point 6 — Studio Best-of-3 Tech Reranker, Anchor T<=0.55 & UI Controls
# ---------------------------------------------------------------------------


def test_point6_studio_best_of_3_tech_reranker_anchor_temp_and_ui(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Schema defaults & range validation
    sample_tok = "11111111-1111-4111-8111-111111111111"
    inp_def = CreateGenerationJobInput(
        audio_token=sample_tok,
        difficulty={"type": "sunny", "value": 7.0},
    )
    assert inp_def.cfg_scale == pytest.approx(1.0)
    assert inp_def.tech_cfg_scale == pytest.approx(1.4)
    assert inp_def.temperature == pytest.approx(0.85)
    with pytest.raises(Exception):
        CreateGenerationJobInput(
            audio_token=sample_tok, difficulty={"type": "sunny", "value": 7.0}, tech_cfg_scale=-0.1
        )
    with pytest.raises(Exception):
        CreateGenerationJobInput(
            audio_token=sample_tok, difficulty={"type": "sunny", "value": 7.0}, tech_cfg_scale=3.5
        )

    # 2. build_generation_request forwards tech_cfg_scale
    bg = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=160.0, meter=4)])
    greq = build_generation_request(
        CreateGenerationJobInput(
            audio_token=sample_tok,
            difficulty={"type": "sunny", "value": 7.0},
            style_major="jacks",
            style_tech=True,
            cfg_scale=1.3,
            tech_cfg_scale=2.1,
        ),
        np.zeros(4800, dtype=np.float32),
        bg,
        model_supports_v43=True,
    )
    assert greq.tech_cfg_scale == pytest.approx(2.1)

    # 3. Best-of-3 Studio E2E spy verifying:
    #    - style_tech=True: Candidate 0 uses T=0.55 (NOT 0.45), tech_cfg_scale forwarded, highest r_tech wins!
    #    - style_tech=False: Candidate 0 uses T=0.45, ZERO r_tech bonus in best_of_n_scores!
    wav_p = _write_click_wav(tmp_path / "studio_tech.wav", duration_sec=10.0, bpm=160.0)

    def _make_clean_gen(n_rows: int = 80, offset_ms: float = 200.0) -> V4GeneratedChart:
        ts = np.asarray([offset_ms + i * 100.0 for i in range(n_rows)], dtype=np.float64)
        lanes = (np.arange(n_rows) % 4).astype(np.uint8)
        return V4GeneratedChart(
            note_start_ms=ts,
            note_end_ms=ts.copy(),
            lanes=lanes,
            hitsound=np.zeros(n_rows, dtype=np.uint8),
            volume=np.full(n_rows, 80, dtype=np.uint8),
            metadata={"eos_reason": "t_song_reached", "steps_executed": n_rows},
        )

    class _TechSpyModel:
        def __init__(self) -> None:
            self.config = V4ModelConfig(
                trigger_variant="A3", demucs_variant="D0", frontend_version="v4.4", use_section_channel=True
            )
            self.prefix_vocab = PrefixVocab.for_version("v4.3")
            self.encode_calls: int = 0
            self.decode_calls: list[dict[str, Any]] = []
            self._idx = 0

        def encode_song(self, req: V4GenerationRequest) -> Any:
            self.encode_calls += 1
            return {"req": req, "audio_ssm": req.audio_ssm}

        def decode_from_encoded(
            self,
            _ctx: Any,
            req: V4GenerationRequest | None = None,
            *,
            seed: int | None = None,
            temperature: float | None = None,
            tech_cfg_scale: float | None = None,
            diff_token: str | None = None,
            max_steps: int = 8000,
        ) -> V4GeneratedChart:
            self.decode_calls.append(
                {
                    "seed": seed,
                    "temperature": temperature,
                    "tech_cfg_scale": tech_cfg_scale,
                    "req_tech_cfg": req.tech_cfg_scale if req is not None else None,
                }
            )
            self._idx += 1
            return _make_clean_gen(n_rows=70 + self._idx, offset_ms=200.0)

    # Stub compute_offline_diagnostics so Candidate 0/1/2 have identical SR/accent/motif,
    # differing ONLY in tech_complexity_score (0.40, 0.80, 0.52) -> Candidate 1 wins ONLY when style_tech=True!
    cand_tech_seq = [0.40, 0.80, 0.52]
    call_ctr = {"n": 0}

    def _fake_diag(*_args: Any, **_kwargs: Any) -> OfflineDiagnostics:
        idx = call_ctr["n"] % len(cand_tech_seq)
        call_ctr["n"] += 1
        return _make_dummy_diag(
            sunny_sr=7.0,
            subbeat_accent_fidelity=0.70,
            beat_gated_motif_consistency=0.70,
            tech_complexity_score=cand_tech_seq[idx],
            mechanical_loop_bars=0,
            stub_ln_count=0,
        )

    import liquid_mania.v4.inference.service as svc_mod

    monkeypatch.setattr(svc_mod, "compute_offline_diagnostics", _fake_diag)

    def _wait_job(eng: V4InferenceEngine, jid: str) -> Any:
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 20.0:
            rec = eng.get_job(jid)
            if rec.status in ("COMPLETED", "FAILED"):
                return rec
            time.sleep(0.02)
        raise TimeoutError(f"Job {jid} did not finish")

    spy = _TechSpyModel()
    eng = V4InferenceEngine(
        checkpoint_path=None,
        work_dir=tmp_path / "studio_w",
        torch_home=tmp_path / "th",
        device="cpu",
        model=spy,
        max_rerolls=0,
    )
    try:
        t_res = eng.analyze_timing(wav_p, "studio_tech.wav")

        # Run A: style_tech=True -> Candidate 0 anchor T == 0.75, tech_cfg_scale=2.2 forwarded, Candidate 1 wins!
        call_ctr["n"] = 0
        _, job_t = eng.submit_job(
            CreateGenerationJobInput(
                audio_token=t_res.audio_token,
                difficulty={"type": "sunny", "value": 7.0},
                style_major="jacks",
                style_tech=True,
                cfg_scale=1.0,
                tech_cfg_scale=2.2,
                temperature=0.85,
                best_of_n=3,
                seed=None,
            ),
            idempotency_key=None,
        )
        done_t = _wait_job(eng, job_t.job_id)
        assert done_t.status == "COMPLETED"
        assert spy.encode_calls == 1
        assert len(spy.decode_calls) == 3
        assert spy.decode_calls[0]["temperature"] == pytest.approx(0.75)
        assert spy.decode_calls[1]["temperature"] == pytest.approx(0.85)
        assert all(c["tech_cfg_scale"] == pytest.approx(2.2) for c in spy.decode_calls)
        assert done_t.measured_metrics is not None
        assert done_t.measured_metrics.best_of_n_selected_idx == 1
        scores_t = done_t.measured_metrics.best_of_n_scores
        assert scores_t is not None and len(scores_t) == 3
        # Candidate 1 (tech=0.80 -> r_tech=1.0 -> +0.25) beats Candidate 0 (tech=0.40 -> r_tech=0.0 -> +0.0) by 0.25!
        assert scores_t[1] - scores_t[0] == pytest.approx(0.25, abs=1e-3)

        # Run B: style_tech=False -> Candidate 0 anchor T == 0.75, ZERO tech bonus (all 3 scores tied!)
        spy.decode_calls.clear()
        call_ctr["n"] = 0
        _, job_nt = eng.submit_job(
            CreateGenerationJobInput(
                audio_token=t_res.audio_token,
                difficulty={"type": "sunny", "value": 7.0},
                style_major="jacks",
                style_tech=False,
                cfg_scale=1.0,
                tech_cfg_scale=2.2,
                temperature=0.85,
                best_of_n=3,
                seed=None,
            ),
            idempotency_key=None,
        )
        done_nt = _wait_job(eng, job_nt.job_id)
        assert done_nt.status == "COMPLETED"
        assert len(spy.decode_calls) == 3
        assert spy.decode_calls[0]["temperature"] == pytest.approx(0.75)
        assert done_nt.measured_metrics is not None
        scores_nt = done_nt.measured_metrics.best_of_n_scores
        assert scores_nt is not None and len(scores_nt) == 3
        assert scores_nt[0] == pytest.approx(scores_nt[1], abs=1e-4)
        assert scores_nt[0] == pytest.approx(scores_nt[2], abs=1e-4)
        assert done_nt.measured_metrics.best_of_n_selected_idx == 0
    finally:
        eng.shutdown()

    # 4. Studio UI HTML & JS checks (accessible native range slider, zero .innerHTML, unified diff slider intact)
    static_dir = REPO_ROOT / "src" / "liquid_mania" / "v4" / "inference" / "static"
    html = (static_dir / "index_v4.html").read_text(encoding="utf-8")
    js = (static_dir / "studio.js").read_text(encoding="utf-8")
    assert 'id="sunny-sr-slider"' in html
    assert 'id="tech-cfg-scale-slider"' in html
    assert 'id="tech-cfg-scale-output"' in html
    assert 'for="tech-cfg-scale-slider"' in html
    assert 'value="1.4"' in html
    assert 'value="1.0"' in html
    assert 'value="0.85"' in html
    assert "techCfgSlider" in js
    assert "syncTechCfgSlider" in js
    assert "tech_cfg_scale:" in js
    assert ".innerHTML" not in js
    assert "http://" not in html and "https://" not in html
    assert "http://" not in js and "https://" not in js


# ---------------------------------------------------------------------------
# 8. Strict AST Isolation Across All 25 Restricted Files
# ---------------------------------------------------------------------------


def test_point8_strict_ast_isolation_all_25_restricted_files() -> None:
    v4_root = REPO_ROOT / "src" / "liquid_mania" / "v4"
    model_files = sorted((v4_root / "model").glob("*.py"))
    eval_files = sorted((v4_root / "eval").glob("*.py"))
    timing_files = sorted((v4_root / "timing").glob("*.py"))
    ssm_file = v4_root / "audio_ssm.py"

    restricted = [*model_files, *eval_files, *timing_files, ssm_file]
    assert len(restricted) == 25, f"Expected 25 restricted files, got {len(restricted)}: {[p.name for p in restricted]}"

    forbidden_roots = {
        "demucs",
        "transformers",
        "songformer",
        "audio_separator",
        "torchaudio",
        "ncps",
        "beat_this",
    }
    forbidden_prefixes = ("liquid_mania.inference", "liquid_mania.v4.inference")

    violations: list[str] = []
    for fpath in restricted:
        is_model = fpath.parent.name == "model"
        is_eval = fpath.parent.name == "eval"
        tree = ast.parse(fpath.read_text(encoding="utf-8"), filename=str(fpath))
        for node in ast.walk(tree):
            mods: list[str] = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods = [node.module]
            for mod in mods:
                root = mod.split(".")[0]
                if root in forbidden_roots or mod.startswith(forbidden_prefixes):
                    violations.append(f"{fpath.relative_to(v4_root)}:{node.lineno} imports {mod}")
                if is_model and mod.startswith("liquid_mania.v4.eval"):
                    violations.append(f"{fpath.relative_to(v4_root)}:{node.lineno} model imports eval ({mod})")
                if is_eval and mod.startswith("liquid_mania.v4.model"):
                    violations.append(f"{fpath.relative_to(v4_root)}:{node.lineno} eval imports model ({mod})")

    assert not violations, f"Strict AST isolation violations across 25 restricted files: {violations}"


# ---------------------------------------------------------------------------
# 9. v4.4 Inference Bug-Fix Regressions (Zero-Note EOS Guard & CFG=1.0 Tech)
# ---------------------------------------------------------------------------


def test_v44_zero_note_premature_eos_guard_in_decode_from_encoded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _make_small_v44_model("cpu")
    bg = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=160.0, meter=4)])
    wav = (0.3 * np.sin(2.0 * np.pi * 440.0 * np.arange(int(6.0 * SR), dtype=np.float32) / SR)).astype(np.float32)

    req = V4GenerationRequest(
        waveform=wav,
        beat_grid=bg,
        diff_token="sunny:7.00",
        rc_ln_mode="pure_rice",
        style_major="stream",
        style_tech=False,
        cfg_scale=1.0,
        temperature=0.0,
        seed=123,
    )
    # Force constant pointer query e_0 = [1, 0, ...] so ptr_k_eos dominates on EVERY step!
    d_ptr = model.config.d_ptr
    monkeypatch.setattr(
        model.decoder,
        "project_pointer_query",
        lambda h_prev: torch.cat(
            [
                torch.ones((h_prev.shape[0], 1), device=h_prev.device, dtype=h_prev.dtype),
                torch.zeros((h_prev.shape[0], d_ptr - 1), device=h_prev.device, dtype=h_prev.dtype),
            ],
            dim=-1,
        ),
    )
    with torch.no_grad():
        model.decoder.ptr_k_eos.zero_()
        model.decoder.ptr_k_eos[0] = 200.0
        model.decoder.ptr_k_skip.zero_()
        model.decoder.ptr_k_skip[0] = -200.0

    ctx = model.encode_song(req)
    # Step 0 has len(note_starts) == 0 and t_cur < 0.75 * t_song_ms -> <EOS> MUST be masked so notes are emitted!
    # Step 1 has len(note_starts) >= 1 -> <EOS> is allowed and terminates cleanly!
    chart = model.decode_from_encoded(ctx, req, max_steps=16, use_cuda_graphs=False)
    assert chart.note_start_ms.size >= 1, "Zero-note premature <EOS> guard failed: emitted 0 notes!"
    assert chart.metadata["eos_reason"] == "eos_sampled"
    assert chart.metadata["steps_executed"] == 1

    # Verify once t_cur >= 0.75 * t_song_ms, <EOS> IS allowed even when len(note_starts) == 0:
    # Make <SKIP_BREAK> dominate intervals (50.0) while <EOS> is 200.0, with max_active_skip_steps=None.
    # For t_cur < 0.75 * t_song_ms: <EOS> masked -> skips forward; once t_cur >= 0.75 * t_song_ms: <EOS> unmasked!
    with torch.no_grad():
        model.decoder.ptr_k_skip[0] = 50.0
    req_skip = replace(req, max_active_skip_steps=None)
    ctx_skip = model.encode_song(req_skip)
    chart_late = model.decode_from_encoded(ctx_skip, req_skip, max_steps=64, use_cuda_graphs=False)
    assert chart_late.note_start_ms.size == 0
    assert chart_late.metadata["eos_reason"] == "eos_sampled"
    assert chart_late.metadata["skip_steps"] >= 1


def test_v44_dual_axis_tech_cfg_enabled_at_cfg_scale_1_0() -> None:
    model = _make_small_v44_model("cpu")
    bg = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=160.0, meter=4)])
    wav = (0.3 * np.sin(2.0 * np.pi * 440.0 * np.arange(int(3.0 * SR), dtype=np.float32) / SR)).astype(np.float32)

    # 1. Exact algebraic identity at cfg_scale=1.0: u + 1.0*(m - u) + w_tech*(p - m) == m + w_tech*(p - m)
    p = torch.tensor([1.0, 2.0, -0.5, 3.0])
    m = torch.tensor([0.2, 1.5, 0.1, 1.0])
    u1 = torch.tensor([-0.3, 0.5, 0.4, 0.2])
    u2 = torch.tensor([9.9, -8.8, 7.7, -6.6])
    out1 = blend_dual_axis_cfg_logits(p, m, u1, cfg_scale=1.0, tech_cfg_scale=1.4)
    out2 = blend_dual_axis_cfg_logits(p, m, u2, cfg_scale=1.0, tech_cfg_scale=1.4)
    expected = m + 1.4 * (p - m)
    assert torch.allclose(out1, expected, atol=1e-6)
    assert torch.allclose(out2, expected, atol=1e-6)

    # 2. cfg_scale=1.0 + style_major="jacks" + style_tech=True + tech_cfg_scale=1.4 -> dual_axis_tech_cfg=True!
    req_tech_10 = V4GenerationRequest(
        waveform=wav,
        beat_grid=bg,
        diff_token="sunny:7.00",
        rc_ln_mode="deco_ln_only",
        style_major="jacks",
        style_subtype="minijacks",
        style_tech=True,
        cfg_scale=1.0,
        tech_cfg_scale=1.4,
        temperature=0.0,
        seed=17,
    )
    ctx_t = model.encode_song(req_tech_10)
    assert ctx_t.use_dual_tech_cfg is True
    assert ctx_t.use_cfg is True
    assert ctx_t.q_init_all is not None and ctx_t.q_init_all.shape == (3, model.config.d_ptr)

    chart_t = model.decode_from_encoded(ctx_t, req_tech_10, max_steps=32, use_cuda_graphs=False)
    assert chart_t.metadata["dual_axis_tech_cfg"] is True
    assert chart_t.metadata["cfg_scale"] == pytest.approx(1.0)
    assert chart_t.metadata["tech_cfg_scale"] == pytest.approx(1.4)

    # Step-0 pointer query blend matches exact orthogonal formula mid + 1.4*(pos - mid)!
    with torch.inference_mode():
        assert ctx_t.h_init is not None
        q_pos = model.decoder.project_pointer_query(ctx_t.h_init[0:1])[0]
        q_mid = model.decoder.project_pointer_query(ctx_t.h_init[1:2])[0]
        enc_k_sub = ctx_t.enc_k_2d[:16]
        dots_b3 = torch.matmul(enc_k_sub, ctx_t.q_init_all.T)
        blended_b3 = (
            dots_b3[:, 2]
            + 1.0 * (dots_b3[:, 1] - dots_b3[:, 2])
            + 1.4 * (dots_b3[:, 0] - dots_b3[:, 1])
        )
        blended_ortho = torch.mv(enc_k_sub, q_mid) + 1.4 * (
            torch.mv(enc_k_sub, q_pos) - torch.mv(enc_k_sub, q_mid)
        )
        assert torch.allclose(blended_b3, blended_ortho, atol=1e-5)

    # 3. style_tech=False + cfg_scale=1.0 STILL short-circuits cleanly to B=1 (zero overhead!)
    req_nt_10 = replace(req_tech_10, style_tech=False)
    ctx_nt = model.encode_song(req_nt_10)
    assert ctx_nt.use_dual_tech_cfg is False
    assert ctx_nt.use_cfg is False
    assert ctx_nt.q_init_all is None
    chart_nt = model.decode_from_encoded(ctx_nt, req_nt_10, max_steps=32, use_cuda_graphs=False)
    assert chart_nt.metadata["dual_axis_tech_cfg"] is False
    assert chart_nt.metadata["cfg_two_pass"] is False

    # 4. style_tech=True + cfg_scale=1.0 + tech_cfg_scale=0.0 ALSO short-circuits cleanly to B=1!
    req_t_zero = replace(req_tech_10, tech_cfg_scale=0.0)
    ctx_tz = model.encode_song(req_t_zero)
    assert ctx_tz.use_dual_tech_cfg is False
    assert ctx_tz.use_cfg is False

    # 5. If CUDA available, verify B=3 CUDA Graph bit-exact parity at cfg_scale=1.0!
    if torch.cuda.is_available():
        model_cuda = _make_small_v44_model("cuda")
        ctx_c = model_cuda.encode_song(req_tech_10)
        assert ctx_c.use_dual_tech_cfg is True
        c_eager = model_cuda.decode_from_encoded(ctx_c, req_tech_10, max_steps=48, use_cuda_graphs=False)
        c_graph = model_cuda.decode_from_encoded(ctx_c, req_tech_10, max_steps=48, use_cuda_graphs=True)
        assert c_eager.metadata["dual_axis_tech_cfg"] is True
        assert c_graph.metadata["dual_axis_tech_cfg"] is True
        np.testing.assert_array_equal(c_eager.note_start_ms, c_graph.note_start_ms)
        np.testing.assert_array_equal(c_eager.lanes, c_graph.lanes)

