"""Wave-3 SFT Dataset, Discrete Tri-Modal LAME 0 ms Alignment, 6-Anchor Cache & Dual-Budget Sampler.

Implements ``SPEC-liquid-v4-model.md §4–§5``:
- Wave-3 RC corpus eligibility via ``load_corpus_metadata(..., rc_only=False)`` (including
  ``unsubmitted`` at ``1.0x`` weight alongside 7-tier ``CORE_RC_TIERS`` at ``2.0x``, filtering
  ``PURE_RC``/``DECO_LN``, ``not is_vibro_spam``, ``3.0 <= sunny_sr <= 9.5``,
  ``dan_tier != 'tachyon'``, ``note_count >= 100``, ``grouped_rows_1ms <= 8000``).
- Non-contradictory dual sampling caps: cluster cap ``<= 2.5 * max_chart_weight_in_cluster``
  FIRST (proportional within cluster), THEN per-chart ``<= 3.5x`` water-filling cap using
  ``RC_INVERTED_U_SR_BINS``.
- Discrete Tri-Modal LAME ``0 ms`` alignment (``0x`` locked for ``.ogg/.wav``; narrow ``0x/1x/2x``
  windows for ``.mp3`` weighted by downbeat + chord size to defeat ``240 BPM`` 1/4-beat aliasing,
  contrast floor ``>= 3.0``) persisted lazily to ``<cache_dir>/sync_index_v4.parquet`` (zero
  mutation to Wave-2 ``audio_sidecar_v4.parquet``!).
- 6-anchor ``SUNNY_RATE_ANCHORS`` cacheable polyphase varispeed + lock-free write-once Stage-1
  NVMe cache keyed by ``(audio_sha256, rate_pct, frontend_cfg_hash)`` + Wave-2 ``AudioSSMResult``
  reuse keyed on unshifted ``raw_grid`` at ``t_note * rate - shift_ms``.
- ``V4WindowedLengthBucketBatchSampler`` (``L_est + 4 * N``) + dual-budget runtime micro-splitting
  (``max_n_budget=18000``, ``max_l_budget=96000``).

Zero ``ncps``, ``beat_this``, ``torchaudio``, or legacy ``liquid_mania.{protocol,data,training}`` imports.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
import inspect
import json
import math
import os
from pathlib import Path
import random
import shutil
import threading
from typing import Any, Literal

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.signal import resample_poly
import torch
from torch import Tensor
from torch.utils.data import Dataset, Sampler, WeightedRandomSampler

from liquid_mania.v4.audio_ssm import AudioSSMResult, compute_audio_ssm
from liquid_mania.v4.dataset.audio_loader import AudioLoader
from liquid_mania.v4.dataset.build_sidecar import SUNNY_RATE_ANCHORS
from liquid_mania.v4.eval._corpus_io import (
    CORE_RC_TIERS,
    RC_INVERTED_U_SR_BINS,
    CorpusChartMetaRow,
    FeatureCache,
    compute_chart_audio_coverage,
    compute_chart_offgrid_ratio,
    load_beat_grids_for_charts,
    load_corpus_metadata,
    load_eval_charts,
    load_structure_for_audio,
    resolve_sidecar_path,
)
from liquid_mania.v4.eval.schema import AudioSalience, EvalChart
from liquid_mania.v4.model.cochlear_async import (
    CochlearFrontendConfig,
    extract_cochlear_events,
    frontend_cfg_hash,
)
from liquid_mania.v4.model.liquid_decoder import (
    N_LANES,
    SSM_MAX_NOTES_PER_CHUNK,
    STEP_NOTE,
    STEP_PAD,
    build_decoder_step_targets,
    compute_crossed_bar_novelty,
    encode_hitsound_class,
    encode_volume_bucket,
    lanes_to_chord_class,
    precompute_pointer_chunk_spans,
    precompute_ssm_recall_plan,
    resolve_step_section_ids,
    sanitize_deco_ln_targets,
)
from liquid_mania.v4.model.liquid_v4_net import V4ModelConfig
from liquid_mania.v4.model.prefix_cond import (
    DEFAULT_P_DIFF_DROP,
    DEFAULT_P_STYLE_DROP_ALL,
    DEFAULT_P_STYLE_DROP_EACH,
    DEFAULT_V43_P_TECH_DROP,
    DEFAULT_V44_P_TECH_DROP,
    PR_POL_NEG,
    PR_POL_POS,
    PrefixVocab,
)
from liquid_mania.v4.structure import StructureFeatures, evaluate_structure_at_events
from liquid_mania.v4.timing.interface import BeatGrid

# ---------------------------------------------------------------------------
# Locked Wave-3 Alignment & Cache Constants
# ---------------------------------------------------------------------------

TARGET_ZERO_LAG_MS: float = 3.0
TARGET_ZERO_LAG_MS_V44: float = 0.0
STAGE1_CACHE_VERSION: str = "v4.0"
STAGE1_CACHE_VERSION_U8: str = "v4.0-u8"
STAGE1_CACHE_VERSION_U8Z: str = "v4.0-u8z"
SSM_V44_CACHE_VERSION: str = "v4.4"
DRUMS_3BAND_CACHE_VERSION: str = "v4.4"
_VALID_STAGE1_STORAGE_MODES: frozenset[str] = frozenset({"fp16", "u8", "u8z"})
_ZSTD_TLS = threading.local()

# Extended v4.4 SR target weights spanning 3.0*..11.5* (stronger high-SR Zeta+/Eta mass)
RC_V44_SR_BINS: tuple[tuple[str, float, float, float], ...] = (
    ("sr_3_4", 3.0, 4.0, 0.06),
    ("sr_4_5", 4.0, 5.0, 0.10),
    ("sr_5_6", 5.0, 6.0, 0.14),
    ("sr_6_7", 6.0, 7.0, 0.18),
    ("sr_7_8", 7.0, 8.0, 0.19),
    ("sr_8_9", 8.0, 9.0, 0.16),
    ("sr_9_10", 9.0, 10.0, 0.10),
    ("sr_10_115", 10.0, 11.5001, 0.07),
)


def resolve_prefix_vocab(frontend_version: str) -> PrefixVocab:
    """Resolve PrefixVocab cleanly for v4.0/v4.2 (77-tok) and v4.3/v4.4 (78-tok hierarchical)."""
    ver = "v4.3" if str(frontend_version) in ("v4.3", "v4.4") else str(frontend_version)
    return PrefixVocab.for_version(ver)


def compute_audio_ssm_v44(
    waveform: np.ndarray,
    beat_grid: BeatGrid,
    *,
    sample_rate: int = 48000,
    spectral: Any = None,
    structure: StructureFeatures | None = None,
    drums_waveform: np.ndarray | None = None,
) -> AudioSSMResult:
    """Call ``compute_audio_ssm`` passing ``drums_waveform`` when supported by the installed API."""
    kwargs: dict[str, Any] = {
        "sample_rate": int(sample_rate),
        "spectral": spectral,
        "structure": structure,
    }
    if drums_waveform is not None:
        sig = inspect.signature(compute_audio_ssm)
        if "drums_waveform" in sig.parameters:
            kwargs["drums_waveform"] = np.ascontiguousarray(drums_waveform, dtype=np.float32)
    return compute_audio_ssm(waveform, beat_grid, **kwargs)


def save_v44_ssm_npz(path: Path, ssm: AudioSSMResult) -> None:
    """Atomically save a v4.4 ``AudioSSMResult`` preserving ``matched_prior_beat_sim``."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.stem}.{os.getpid()}.{threading.get_ident()}.tmp"
    payload: dict[str, np.ndarray] = {
        "cache_version": np.asarray(SSM_V44_CACHE_VERSION),
        "matched_prior_bar": np.asarray(ssm.matched_prior_bar, dtype=np.int32),
        "matched_prior_sim": np.asarray(ssm.matched_prior_sim, dtype=np.float32),
        "adjacent_bar_sim": np.asarray(ssm.adjacent_bar_sim, dtype=np.float32),
        "novelty": np.asarray(ssm.novelty, dtype=np.float32),
    }
    beat_sim = getattr(ssm, "matched_prior_beat_sim", None)
    if beat_sim is not None:
        payload["matched_prior_beat_sim"] = np.asarray(beat_sim, dtype=np.float32)
    try:
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, **payload)
        try:
            os.replace(tmp, dest)
        except OSError:
            if not dest.is_file():
                raise
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def load_v44_ssm_npz(path: Path) -> AudioSSMResult | None:
    """Load a v4.4 ``AudioSSMResult`` (including ``matched_prior_beat_sim``) or return ``None``."""
    p = Path(path)
    if not p.is_file():
        return None
    try:
        with np.load(p, allow_pickle=False) as data:
            if "cache_version" not in data or str(data["cache_version"].item()) != SSM_V44_CACHE_VERSION:
                return None
            kwargs: dict[str, Any] = {
                "matched_prior_bar": np.asarray(data["matched_prior_bar"], dtype=np.int32),
                "matched_prior_sim": np.asarray(data["matched_prior_sim"], dtype=np.float32),
                "adjacent_bar_sim": np.asarray(data["adjacent_bar_sim"], dtype=np.float32),
                "novelty": np.asarray(data["novelty"], dtype=np.float32),
            }
            if "matched_prior_beat_sim" in data:
                beat_sim = np.asarray(data["matched_prior_beat_sim"], dtype=np.float32)
                sig = inspect.signature(AudioSSMResult)
                if "matched_prior_beat_sim" in sig.parameters:
                    kwargs["matched_prior_beat_sim"] = beat_sim
            return AudioSSMResult(**kwargs)
    except Exception:
        return None


def save_drums_3band_v44_npz(path: Path, drums_3band_100hz: np.ndarray) -> None:
    """Atomically cache pure-DSP ``compute_drums_3band_100hz`` ``(T, 3)`` curves for GRPO/val Critic parity."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.stem}.{os.getpid()}.{threading.get_ident()}.tmp"
    arr = np.ascontiguousarray(drums_3band_100hz, dtype=np.float32)
    try:
        with open(tmp, "wb") as fh:
            np.savez_compressed(
                fh,
                cache_version=np.asarray(DRUMS_3BAND_CACHE_VERSION),
                drums_3band_100hz=arr,
            )
        try:
            os.replace(tmp, dest)
        except OSError:
            if not dest.is_file():
                raise
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def load_drums_3band_v44_npz(path: Path) -> np.ndarray | None:
    """Load cached pure-DSP ``drums_3band_100hz`` ``(T, 3)`` float32 array or return ``None``."""
    p = Path(path)
    if not p.is_file():
        return None
    try:
        with np.load(p, allow_pickle=False) as data:
            if "cache_version" not in data or str(data["cache_version"].item()) != DRUMS_3BAND_CACHE_VERSION:
                return None
            arr = np.asarray(data["drums_3band_100hz"], dtype=np.float32)
            if arr.ndim != 2 or arr.shape[1] != 3:
                return None
            return np.ascontiguousarray(arr, dtype=np.float32)
    except Exception:
        return None


def _get_zstd_codec() -> tuple[Any, Any] | None:
    """Return thread-local ``(ZstdCompressor(level=1), ZstdDecompressor())`` or ``None`` if unavailable."""
    pair = getattr(_ZSTD_TLS, "pair", False)
    if pair is not False:
        return pair
    try:
        import zstandard as zstd  # type: ignore[import-untyped]

        pair = (zstd.ZstdCompressor(level=1), zstd.ZstdDecompressor())
    except Exception:
        pair = None
    _ZSTD_TLS.pair = pair
    return pair

# Discrete LAME 26.122 ms Tri-Modal windows around target_zero_lag_ms = 3.0 ms:
#   0x: [-9, +15] ms (gapless / lazer / .ogg / .wav)
#   1x: [+17, +41] ms (osu! stable BASS 1x LAME frame delay ~+26.1 ms)
#   2x: [+42, +58] ms (2nd-pass rate-changed 1.05x-1.4x MP3s)
LAME_MODE_WINDOWS: tuple[tuple[str, float, float], ...] = (
    ("0x", -9.0, 16.0),
    ("1x", 16.0, 41.0),
    ("2x", 42.0, 58.0),
)
_LOCKED_0X_EXTS: frozenset[str] = frozenset({".ogg", ".wav"})
_LAG_SEARCH_GRID_MS: np.ndarray = np.arange(-60.0, 81.0, 1.0, dtype=np.float64)

NON_UNIT_ANCHOR_INDICES: tuple[int, ...] = tuple(
    i for i, r in enumerate(SUNNY_RATE_ANCHORS) if abs(r - 1.0) > 1e-6
)
UPSPEED_ANCHOR_INDICES: tuple[int, ...] = tuple(
    i for i, r in enumerate(SUNNY_RATE_ANCHORS) if r > 1.0 + 1e-6
)
_UNIT_ANCHOR_INDEX: int = next(i for i, r in enumerate(SUNNY_RATE_ANCHORS) if abs(r - 1.0) <= 1e-6)


# ---------------------------------------------------------------------------
# Corpus Eligibility & Non-Contradictory Dual Sampling Caps
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class V4ChartMeta:
    """Wave-3 RC training/eval chart metadata combining charts + sidecar + read-only audio_sidecar."""

    chart_id: str
    audio_sha256: str
    cluster_id: str
    split: str
    source_tier: str
    note_count: int
    grouped_rows_1ms: int
    duration_sec: float
    audio_filename: str
    has_nontrivial_hitsounds: bool
    chart_mode_v4: str
    is_vibro_spam: bool
    sunny_sr: float
    sunny_sr_rates: tuple[float, ...]
    dan_tier: str | None
    tags: tuple[str, ...]
    pr_corr: float | None = None
    is_pitch_relevant: bool = False
    dominant_bpm: float | None = None
    style_major: str | None = None
    style_subtype: str | None = None
    style_tech: bool = False
    subbeat_accent_fidelity: float | None = None

    @property
    def rc_ln_mode(self) -> Literal["deco_ln_only", "pure_rice"]:
        return "pure_rice" if self.chart_mode_v4 == "PURE_RC" else "deco_ln_only"

    @property
    def merged_style_tags(self) -> tuple[str, ...]:
        if self.is_pitch_relevant and "pitch_relevant" not in self.tags:
            return tuple((*self.tags, "pitch_relevant"))
        return self.tags

    @property
    def initial_pr_polarity(self) -> str:
        if self.pr_corr is not None and math.isfinite(self.pr_corr) and self.pr_corr <= -0.35:
            return PR_POL_NEG
        return PR_POL_POS

    def to_corpus_meta_row(self) -> CorpusChartMetaRow:
        """Convert to Wave-2 ``CorpusChartMetaRow`` for read-only ``load_eval_charts`` reuse."""
        return CorpusChartMetaRow(
            chart_id=self.chart_id,
            audio_sha256=self.audio_sha256,
            cluster_id=self.cluster_id,
            split=self.split,
            source_tier=self.source_tier,
            note_count=self.note_count,
            duration_sec=self.duration_sec,
            audio_filename=self.audio_filename,
            has_nontrivial_hitsounds=self.has_nontrivial_hitsounds,
            chart_mode_v4=self.chart_mode_v4,
            is_vibro_spam=self.is_vibro_spam,
            sunny_sr=self.sunny_sr,
            dan_tier=self.dan_tier,
            tags=self.tags,
            pr_corr=self.pr_corr,
            is_pitch_relevant=self.is_pitch_relevant,
            style_major=self.style_major,
            style_subtype=self.style_subtype,
            style_tech=self.style_tech,
        )


def is_v4_rc_eligible(
    *,
    chart_mode_v4: str,
    is_vibro_spam: bool,
    sunny_sr: float,
    dan_tier: str | None,
    note_count: int,
    grouped_rows_1ms: int,
    min_sunny_sr: float = 3.0,
    max_sunny_sr: float = 9.5,
    min_note_count: int = 100,
    max_grouped_rows: int = 8000,
) -> bool:
    """Wave-3 RC eligibility predicate (includes ``unsubmitted`` at 1.0x weight!)."""
    if str(chart_mode_v4) not in ("PURE_RC", "DECO_LN"):
        return False
    if bool(is_vibro_spam):
        return False
    sr_f = float(sunny_sr)
    if (not math.isfinite(sr_f)) or sr_f < float(min_sunny_sr) or sr_f > float(max_sunny_sr):
        return False
    if dan_tier == "tachyon":
        return False
    if int(note_count) < int(min_note_count):
        return False
    if int(grouped_rows_1ms) > int(max_grouped_rows):
        return False
    return True


_ABOVE_EPSILON_DAN_TIERS: frozenset[str] = frozenset({"zeta", "eta", "tachyon"})
_GE_EPSILON_DAN_TIERS: frozenset[str] = frozenset({"epsilon", "zeta", "eta", "tachyon"})


def load_v4_rc_corpus_metadata(
    canonical_dir: Path | str,
    *,
    splits: Sequence[str] | None = None,
    subset_path: Path | str | None = None,
    min_sunny_sr: float = 3.0,
    max_sunny_sr: float = 9.5,
    min_note_count: int = 100,
    max_grouped_rows: int = 8000,
    drop_packs_all: Sequence[str] | None = None,
    drop_packs_le_epsilon: Sequence[str] | None = None,
    drop_packs_lt_epsilon: Sequence[str] | None = None,
    sidecar_filename: str | None = None,
    musicality_scores_path: Path | str | None = None,
) -> list[V4ChartMeta]:
    """Load Wave-3 eligible RC metadata (left-joining read-only ``audio_sidecar_v4.parquet``)."""
    cdir = Path(canonical_dir)
    base_rows = load_corpus_metadata(
        cdir,
        splits=splits,
        require_audio_sidecar=False,
        rc_only=False,
        sidecar_filename=sidecar_filename,
    )

    drop_all_pats = tuple(str(p).strip().lower() for p in (drop_packs_all or ()) if str(p).strip())
    drop_le_eps_pats = tuple(str(p).strip().lower() for p in (drop_packs_le_epsilon or ()) if str(p).strip())
    drop_lt_eps_pats = tuple(str(p).strip().lower() for p in (drop_packs_lt_epsilon or ()) if str(p).strip())
    need_pack_text = bool(drop_all_pats or drop_le_eps_pats or drop_lt_eps_pats)

    # Read grouped_rows_1ms (and optional metadata strings for train pack hygiene) from charts.parquet
    ch_cols = ["chart_id", "grouped_rows_1ms"]
    if need_pack_text:
        ch_cols.extend(["artist", "title", "version", "creator"])
    ch_tbl = pq.read_table(cdir / "charts.parquet", columns=ch_cols)
    ch_ids_py = ch_tbl["chart_id"].to_pylist()
    grouped_map: dict[str, int] = {
        str(cid): int(gr)
        for cid, gr in zip(
            ch_ids_py,
            ch_tbl["grouped_rows_1ms"].to_pylist(),
        )
    }
    pack_text_map: dict[str, str] = {}
    if need_pack_text:
        for cid, art, tit, ver, cre in zip(
            ch_ids_py,
            ch_tbl["artist"].to_pylist(),
            ch_tbl["title"].to_pylist(),
            ch_tbl["version"].to_pylist(),
            ch_tbl["creator"].to_pylist(),
        ):
            pack_text_map[str(cid)] = f"{art or ''} {tit or ''} {ver or ''} {cre or ''}".lower()

    sc_path_rates = resolve_sidecar_path(cdir, sidecar_filename)
    sc_schema_names = set(pq.read_schema(sc_path_rates).names)
    sc_cols = ["chart_id", "sunny_sr_rates"]
    has_sc_mus = "subbeat_accent_fidelity" in sc_schema_names
    if has_sc_mus:
        sc_cols.append("subbeat_accent_fidelity")
    sc_tbl = pq.read_table(sc_path_rates, columns=sc_cols)
    rates_map: dict[str, tuple[float, ...]] = {}
    mus_map: dict[str, float] = {}
    sc_ids_py = sc_tbl["chart_id"].to_pylist()
    for cid, rates in zip(
        sc_ids_py,
        sc_tbl["sunny_sr_rates"].to_pylist(),
    ):
        if rates is not None and len(rates) == len(SUNNY_RATE_ANCHORS):
            rates_map[str(cid)] = tuple(float(v) for v in rates)
    if has_sc_mus:
        for cid, val in zip(sc_ids_py, sc_tbl["subbeat_accent_fidelity"].to_pylist()):
            if val is not None:
                vf = float(val)
                if math.isfinite(vf):
                    mus_map[str(cid)] = vf
    if musicality_scores_path is not None:
        mus_map.update(load_musicality_scores_map(musicality_scores_path))

    bpm_map: dict[str, float] = {}
    tp_path = cdir / "timing_points.parquet"
    if tp_path.is_file():
        tp_tbl = pq.read_table(tp_path, columns=["chart_id", "uninherited", "beat_length_ms"])
        bpm_lists: dict[str, list[float]] = defaultdict(list)
        for cid, uninh, bl_ms in zip(
            tp_tbl["chart_id"].to_pylist(),
            tp_tbl["uninherited"].to_pylist(),
            tp_tbl["beat_length_ms"].to_pylist(),
        ):
            if uninh and bl_ms is not None and float(bl_ms) > 0.0:
                bpm_val = 60000.0 / float(bl_ms)
                if 20.0 <= bpm_val <= 1000.0:
                    bpm_lists[str(cid)].append(bpm_val)
        for cid, vals in bpm_lists.items():
            bpm_map[cid] = float(np.median(vals))

    subset_ids: set[str] | None = None
    if subset_path is not None:
        sp = Path(subset_path)
        if not sp.is_file():
            raise FileNotFoundError(f"Missing subset parquet: {sp}")
        sub_tbl = pq.read_table(sp, columns=["chart_id"])
        subset_ids = {str(cid) for cid in sub_tbl["chart_id"].to_pylist()}

    out: list[V4ChartMeta] = []
    for r in base_rows:
        if subset_ids is not None and r.split == "train" and r.chart_id not in subset_ids:
            continue
        if r.split == "train" and need_pack_text:
            haystack = pack_text_map.get(r.chart_id, "")
            if drop_all_pats and any(pat in haystack for pat in drop_all_pats):
                continue
            if drop_le_eps_pats and any(pat in haystack for pat in drop_le_eps_pats):
                if r.dan_tier not in _ABOVE_EPSILON_DAN_TIERS:
                    continue
            if drop_lt_eps_pats and any(pat in haystack for pat in drop_lt_eps_pats):
                if r.dan_tier not in _GE_EPSILON_DAN_TIERS:
                    continue
        gr_1ms = grouped_map.get(r.chart_id, int(r.note_count))
        if not is_v4_rc_eligible(
            chart_mode_v4=r.chart_mode_v4,
            is_vibro_spam=r.is_vibro_spam,
            sunny_sr=r.sunny_sr,
            dan_tier=r.dan_tier,
            note_count=r.note_count,
            grouped_rows_1ms=gr_1ms,
            min_sunny_sr=min_sunny_sr,
            max_sunny_sr=max_sunny_sr,
            min_note_count=min_note_count,
            max_grouped_rows=max_grouped_rows,
        ):
            continue
        sr_rates = rates_map.get(r.chart_id, (float(r.sunny_sr),) * len(SUNNY_RATE_ANCHORS))
        out.append(
            V4ChartMeta(
                chart_id=r.chart_id,
                audio_sha256=r.audio_sha256,
                cluster_id=r.cluster_id,
                split=r.split,
                source_tier=r.source_tier,
                note_count=r.note_count,
                grouped_rows_1ms=gr_1ms,
                duration_sec=r.duration_sec,
                audio_filename=r.audio_filename,
                has_nontrivial_hitsounds=r.has_nontrivial_hitsounds,
                chart_mode_v4=r.chart_mode_v4,
                is_vibro_spam=r.is_vibro_spam,
                sunny_sr=r.sunny_sr,
                sunny_sr_rates=sr_rates,
                dan_tier=r.dan_tier,
                tags=r.tags,
                pr_corr=r.pr_corr,
                is_pitch_relevant=r.is_pitch_relevant,
                dominant_bpm=bpm_map.get(r.chart_id),
                style_major=r.style_major,
                style_subtype=r.style_subtype,
                style_tech=r.style_tech,
                subbeat_accent_fidelity=mus_map.get(r.chart_id),
            )
        )
    return out


def load_musicality_scores_map(path: Path | str | None) -> dict[str, float]:
    """Load precomputed per-chart ``subbeat_accent_fidelity`` scores from Parquet or JSON (returns {} if absent)."""
    if path is None:
        return {}
    p = Path(path)
    if not p.is_file():
        return {}
    out: dict[str, float] = {}
    suf = p.suffix.lower()
    if suf == ".json":
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return {}
        if isinstance(raw, Mapping):
            src = raw.get("scores", raw) if isinstance(raw.get("scores"), Mapping) else raw
            for k, v in src.items():
                if isinstance(v, (int, float)):
                    vf = float(v)
                    if math.isfinite(vf):
                        out[str(k)] = vf
        elif isinstance(raw, list):
            for entry in raw:
                if not isinstance(entry, Mapping) or "chart_id" not in entry:
                    continue
                v = entry.get("subbeat_accent_fidelity", entry.get("musicality_score"))
                if v is not None and isinstance(v, (int, float)):
                    vf = float(v)
                    if math.isfinite(vf):
                        out[str(entry["chart_id"])] = vf
        return out
    if suf == ".parquet":
        try:
            names = set(pq.read_schema(p).names)
            score_col = (
                "subbeat_accent_fidelity"
                if "subbeat_accent_fidelity" in names
                else ("musicality_score" if "musicality_score" in names else None)
            )
            if "chart_id" not in names or score_col is None:
                return {}
            tbl = pq.read_table(p, columns=["chart_id", score_col])
            for cid, val in zip(tbl["chart_id"].to_pylist(), tbl[score_col].to_pylist()):
                if val is not None:
                    vf = float(val)
                    if math.isfinite(vf):
                        out[str(cid)] = vf
        except Exception:
            return {}
    return out


def compute_musicality_hygiene_multipliers(
    rows: Sequence[V4ChartMeta],
    *,
    musicality_scores: Mapping[str, float] | Sequence[float] | None = None,
    musicality_low_pct: float = 0.10,
    musicality_low_weight: float = 0.40,
) -> np.ndarray:
    """Compute per-chart musicality multipliers downweighting bottom-``low_pct`` charts to ``low_weight``.

    Returns all ``1.0`` cleanly when disabled (``musicality_low_pct <= 0``), unavailable (< 2 finite
    scores), or constant across all charts. Missing individual scores default gracefully to ``1.0``.
    """
    n = len(rows)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    low_pct = float(musicality_low_pct)
    low_w = float(musicality_low_weight)
    if not (0.0 <= low_pct < 1.0):
        raise ValueError(f"musicality_low_pct must be in [0, 1), got {musicality_low_pct}")
    if not (math.isfinite(low_w) and low_w > 0.0):
        raise ValueError(f"musicality_low_weight must be finite and > 0, got {musicality_low_weight}")

    mult = np.ones(n, dtype=np.float64)
    if low_pct <= 0.0 or abs(low_w - 1.0) <= 1e-12:
        return mult

    scores = np.full(n, np.nan, dtype=np.float64)
    if isinstance(musicality_scores, Mapping):
        for i, r in enumerate(rows):
            val = musicality_scores.get(r.chart_id, r.subbeat_accent_fidelity)
            if val is not None and math.isfinite(float(val)):
                scores[i] = float(val)
    elif musicality_scores is not None:
        seq_arr = np.asarray(musicality_scores, dtype=np.float64)
        if seq_arr.ndim != 1 or seq_arr.size != n:
            raise ValueError(
                f"musicality_scores sequence length ({seq_arr.size}) != rows length ({n})"
            )
        scores = np.where(np.isfinite(seq_arr), seq_arr, np.nan)
    else:
        for i, r in enumerate(rows):
            if r.subbeat_accent_fidelity is not None and math.isfinite(float(r.subbeat_accent_fidelity)):
                scores[i] = float(r.subbeat_accent_fidelity)

    finite_mask = np.isfinite(scores)
    if int(np.sum(finite_mask)) < 2:
        return mult
    finite_vals = scores[finite_mask]
    s_min = float(np.min(finite_vals))
    s_max = float(np.max(finite_vals))
    if (s_max - s_min) <= 1e-12:
        return mult

    thresh = float(np.quantile(finite_vals, low_pct))
    if thresh >= s_max - 1e-12:
        low_mask = finite_mask & (scores < thresh)
    else:
        low_mask = finite_mask & (scores <= thresh)
    mult[low_mask] = low_w
    return mult


def load_section_labels_map(
    canonical_dir: Path | str,
    *,
    filename: str = "section_labels_v4_3.parquet",
) -> dict[str, list[dict[str, Any]]]:
    """Load per-section refined MMA/REST labels grouped by chart_id (returns {} if absent).

    Supports the canonical 1-row-per-chart ``sections_json`` schema written by
    ``build_structure_cache.py`` (``section_labels_v43_pa_schema()``), plus an
    optional legacy flat-row fallback if ``start_sec`` / ``sec_mode`` columns are used.
    """
    path = Path(canonical_dir) / filename
    if not path.is_file():
        return {}
    schema_names = set(pq.read_schema(path).names)
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if "sections_json" in schema_names:
        tbl = pq.read_table(path, columns=["chart_id", "sections_json"])
        for cid, raw_json in zip(
            tbl["chart_id"].to_pylist(),
            tbl["sections_json"].to_pylist(),
        ):
            if not raw_json:
                continue
            try:
                sec_list = json.loads(raw_json) if isinstance(raw_json, str) else raw_json
            except Exception:
                continue
            if not isinstance(sec_list, list):
                continue
            cid_s = str(cid)
            for item in sec_list:
                if not isinstance(item, Mapping):
                    continue
                s0 = item.get("start_sec")
                s1 = item.get("end_sec")
                if s0 is None or s1 is None:
                    continue
                mode = item.get("mode", item.get("sec_mode", "auto"))
                maj = item.get("major", item.get("sec_major"))
                sub = item.get("subtype", item.get("sec_subtype"))
                tech = item.get("tech", item.get("sec_tech", False))
                out[cid_s].append(
                    {
                        "start_sec": float(s0),
                        "end_sec": float(s1),
                        "mode": str(mode or "auto"),
                        "major": str(maj) if maj is not None else None,
                        "subtype": str(sub) if sub is not None else None,
                        "tech": bool(tech),
                    }
                )
        return dict(out)

    tbl = pq.read_table(
        path,
        columns=["chart_id", "start_sec", "end_sec", "sec_mode", "sec_major", "sec_subtype", "sec_tech"],
    )
    for cid, s0, s1, mode, maj, sub, tech in zip(
        tbl["chart_id"].to_pylist(),
        tbl["start_sec"].to_pylist(),
        tbl["end_sec"].to_pylist(),
        tbl["sec_mode"].to_pylist(),
        tbl["sec_major"].to_pylist(),
        tbl["sec_subtype"].to_pylist(),
        tbl["sec_tech"].to_pylist(),
    ):
        out[str(cid)].append(
            {
                "start_sec": float(s0),
                "end_sec": float(s1),
                "mode": str(mode or "auto"),
                "major": str(maj) if maj is not None else None,
                "subtype": str(sub) if sub is not None else None,
                "tech": bool(tech),
            }
        )
    return dict(out)


def compute_v4_sampling_weights(
    rows: Sequence[V4ChartMeta],
    *,
    core_multiplier: float = 2.0,
    max_cluster_mult: float = 2.5,
    max_oversample_cap: float = 3.5,
    high_bpm_chordjack_mult: float = 1.0,
    high_bpm_threshold: float = 195.0,
    rare_combo_boost: bool = False,
    max_sunny_sr: float = 10.5,
    high_sr_base_mult: float = 1.0,
    high_sr_base_lo: float = 8.0,
    high_sr_base_hi: float = 9.5,
    musicality_scores: Mapping[str, float] | Sequence[float] | None = None,
    musicality_low_pct: float = 0.0,
    musicality_low_weight: float = 0.40,
) -> np.ndarray:
    """Compute non-contradictory dual-capped sampling probabilities summing to 1.0.

    1. Build raw inverted-U SR bin (``RC_INVERTED_U_SR_BINS`` or extended ``RC_V44_SR_BINS``
       when ``max_sunny_sr > 10.5``) x ``CORE_RC_TIERS`` boost (``2.0x`` Core vs ``1.0x``
       graveyard/unsubmitted), optional ``8.0-9.5*`` high-SR boost, and optional bottom-10%
       musicality hygiene downweighting (``0.4x``).
    2. Cap total raw weight per ``cluster_id`` at ``<= max_cluster_mult * max_chart_weight_in_cluster``
       FIRST, scaling charts inside that cluster proportionally.
    3. Apply iterative ``<= max_oversample_cap / N`` per-chart water-filling cap SECOND.
    """
    n = len(rows)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if n == 1:
        return np.ones(1, dtype=np.float64)

    sr_bins = RC_V44_SR_BINS if float(max_sunny_sr) > 10.5 else RC_INVERTED_U_SR_BINS
    bin_members: dict[int, list[int]] = {}
    qual_w = np.ones(n, dtype=np.float64)
    for i, r in enumerate(rows):
        sr = float(r.sunny_sr)
        b_idx = len(sr_bins) - 1
        for k, (_, lo, hi, _) in enumerate(sr_bins):
            if lo <= sr < hi:
                b_idx = k
                break
        if sr < sr_bins[0][1]:
            b_idx = 0
        bin_members.setdefault(b_idx, []).append(i)
        w_i = float(core_multiplier) if str(r.source_tier) in CORE_RC_TIERS else 1.0
        if (
            float(high_sr_base_mult) != 1.0
            and float(high_sr_base_lo) <= sr <= float(high_sr_base_hi)
        ):
            w_i *= float(high_sr_base_mult)
        if (
            float(high_bpm_chordjack_mult) != 1.0
            and r.dominant_bpm is not None
            and math.isfinite(float(r.dominant_bpm))
            and float(r.dominant_bpm) >= float(high_bpm_threshold)
            and ("chordjack" in r.tags or r.style_subtype == "chordjacks")
        ):
            w_i *= float(high_bpm_chordjack_mult)
        if rare_combo_boost:
            # Gate G0 anti-tech-dilution cell-balanced rare-combo oversampling (still capped by max_oversample_cap=3.5!)
            if r.style_tech:
                if r.style_major == "jacks" and r.style_subtype == "minijacks":
                    w_i *= 2.0
                elif r.style_major == "jacks" and r.style_subtype in ("chordjacks", "longjacks"):
                    w_i *= 2.5
                elif r.style_subtype in ("handstream", "jumptrill", "rolls"):
                    w_i *= 3.0
            elif r.style_subtype in ("jumptrill", "longjacks"):
                w_i *= 1.5
        qual_w[i] = w_i

    present = [(k, sr_bins[k][3]) for k in sorted(bin_members)]
    w_sum = sum(w for _, w in present)
    raw = np.zeros(n, dtype=np.float64)
    for k, bw in present:
        idxs = bin_members[k]
        q_sub = qual_w[idxs]
        q_tot = float(np.sum(q_sub))
        target_p = bw / max(w_sum, 1e-12)
        if q_tot > 0.0:
            raw[idxs] = target_p * (q_sub / q_tot)
        else:
            raw[idxs] = target_p / float(len(idxs))

    if float(musicality_low_pct) > 0.0:
        mus_mult = compute_musicality_hygiene_multipliers(
            rows,
            musicality_scores=musicality_scores,
            musicality_low_pct=musicality_low_pct,
            musicality_low_weight=musicality_low_weight,
        )
        raw = raw * mus_mult

    # Step 1: Cluster cap FIRST (<= max_cluster_mult * max_chart_weight_in_cluster, proportional)
    if float(max_cluster_mult) > 0.0:
        by_cluster: dict[str, list[int]] = defaultdict(list)
        for i, r in enumerate(rows):
            by_cluster[r.cluster_id].append(i)
        for c_idxs in by_cluster.values():
            if len(c_idxs) <= 1:
                continue
            sub = raw[c_idxs]
            c_sum = float(np.sum(sub))
            c_max = float(np.max(sub))
            c_cap = float(max_cluster_mult) * c_max
            if c_sum > c_cap and c_sum > 1e-15:
                raw[c_idxs] = sub * (c_cap / c_sum)

    raw /= max(float(np.sum(raw)), 1e-12)

    # Step 2: Per-chart water-filling cap SECOND (<= max_oversample_cap / N)
    cap_p = float(max_oversample_cap) / float(n)
    if cap_p < 1.0:
        for _ in range(24):
            over = raw > cap_p
            if not np.any(over):
                break
            excess = float(np.sum(raw[over] - cap_p))
            raw[over] = cap_p
            under = ~over
            u_sum = float(np.sum(raw[under]))
            if u_sum <= 1e-12 or excess <= 1e-12:
                break
            raw[under] += excess * (raw[under] / u_sum)
        raw /= max(float(np.sum(raw)), 1e-12)

    return raw


# ---------------------------------------------------------------------------
# Discrete Tri-Modal LAME 0 ms Alignment & Lazy sync_index_v4.parquet
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SyncIndexEntry:
    """Single chart Tri-Modal LAME sync audit entry persisted in ``<cache_dir>/sync_index_v4.parquet``."""

    chart_id: str
    audio_sha256: str
    is_synced: bool
    sync_reason: str
    coverage: float
    offgrid_ratio: float
    lame_mode: str
    lag_ms: float
    shift_ms: float
    contrast: float


def _sync_index_pa_schema() -> pa.Schema:
    return pa.schema(
        [
            pa.field("chart_id", pa.string(), nullable=False),
            pa.field("audio_sha256", pa.string(), nullable=False),
            pa.field("is_synced", pa.bool_(), nullable=False),
            pa.field("sync_reason", pa.string(), nullable=False),
            pa.field("coverage", pa.float32(), nullable=False),
            pa.field("offgrid_ratio", pa.float32(), nullable=False),
            pa.field("lame_mode", pa.string(), nullable=False),
            pa.field("lag_ms", pa.float64(), nullable=False),
            pa.field("shift_ms", pa.float64(), nullable=False),
            pa.field("contrast", pa.float32(), nullable=False),
        ]
    )


def estimate_discrete_lame_lag_ms(
    chart: EvalChart,
    salience: AudioSalience,
    audio_filename: str,
    *,
    chart_id: str = "",
    audio_sha256: str = "",
    coverage: float = 1.0,
    offgrid_ratio: float = 0.0,
    target_zero_lag_ms: float = TARGET_ZERO_LAG_MS,
    min_contrast: float = 3.0,
) -> SyncIndexEntry:
    """Discrete Tri-Modal LAME lag estimator with downbeat x chord-size anti-aliasing.

    - Locks ``.ogg`` / ``.wav`` strictly to mode ``0x`` (``[-9.0, +15.0] ms``).
    - Searches 3 discrete windows (``0x``, ``1x``, ``2x``) on ``.mp3`` and other containers.
    - Evaluates weighted salience cross-correlation on a ``1 ms`` grid over ``[-60, +80] ms``
      with 3-point parabolic refinement and explicit contrast floor ``>= min_contrast`` (``3.0``).
    - Rejects charts whose dominant peak lies outside the allowed discrete windows or whose
      contrast falls below ``min_contrast``.
    """
    t_sal = np.asarray(salience.times_ms, dtype=np.float64)
    v_sal = np.asarray(salience.salience, dtype=np.float64)
    starts = np.asarray(chart.start_ms, dtype=np.float64)
    lanes = np.asarray(chart.lane, dtype=np.uint8)
    valid = np.isfinite(starts) & (starts >= 0.0)
    if t_sal.size < 3 or v_sal.size != t_sal.size or not np.any(valid):
        return SyncIndexEntry(
            chart_id=chart_id,
            audio_sha256=audio_sha256,
            is_synced=False,
            sync_reason="empty_chart",
            coverage=float(coverage),
            offgrid_ratio=float(offgrid_ratio),
            lame_mode="none",
            lag_ms=float(target_zero_lag_ms),
            shift_ms=0.0,
            contrast=0.0,
        )

    s_v = starts[valid]
    l_v = lanes[valid]
    order = np.argsort(s_v, kind="mergesort")
    s_v = s_v[order]
    l_v = l_v[order]

    # Group sorted notes within <= 1.0 ms into deduplicated chord rows
    row_times_l: list[float] = []
    chord_sizes_l: list[int] = []
    anchor = float(s_v[0])
    cur_lanes = {int(l_v[0]) & 0x3}
    for i in range(1, s_v.size):
        t_i = float(s_v[i])
        if (t_i - anchor) <= 1.0:
            cur_lanes.add(int(l_v[i]) & 0x3)
        else:
            row_times_l.append(anchor)
            chord_sizes_l.append(len(cur_lanes))
            anchor = t_i
            cur_lanes = {int(l_v[i]) & 0x3}
    row_times_l.append(anchor)
    chord_sizes_l.append(len(cur_lanes))

    r_times = np.asarray(row_times_l, dtype=np.float64)
    k_sizes = np.asarray(chord_sizes_l, dtype=np.float64)

    # Anti-aliasing weights: downbeat (2.0) / half-beat (1.3) / other (1.0) x (1 + 0.5*(k - 1))
    beats = chart.beat_grid.ms_to_beat(r_times)
    frac_full = np.abs(beats - np.rint(beats))
    frac_half = np.abs((beats % 1.0) - 0.5)
    w_beat = np.where(frac_full < 0.08, 2.0, np.where(frac_half < 0.08, 1.3, 1.0))
    w_chord = 1.0 + 0.5 * (k_sizes - 1.0)
    w_tot = w_beat * w_chord
    w_sum = float(np.sum(w_tot))
    if w_sum <= 1e-12:
        return SyncIndexEntry(
            chart_id=chart_id,
            audio_sha256=audio_sha256,
            is_synced=False,
            sync_reason="empty_chart",
            coverage=float(coverage),
            offgrid_ratio=float(offgrid_ratio),
            lame_mode="none",
            lag_ms=float(target_zero_lag_ms),
            shift_ms=0.0,
            contrast=0.0,
        )
    w_norm = w_tot / w_sum

    grid_d = _LAG_SEARCH_GRID_MS
    prof = np.empty(grid_d.size, dtype=np.float64)
    for idx_d, d_ms in enumerate(grid_d):
        prof[idx_d] = float(np.dot(w_norm, np.interp(r_times + d_ms, t_sal, v_sal, left=0.0, right=0.0)))

    if float(np.max(prof) - np.min(prof)) <= 1e-9:
        return SyncIndexEntry(
            chart_id=chart_id,
            audio_sha256=audio_sha256,
            is_synced=False,
            sync_reason="low_contrast",
            coverage=float(coverage),
            offgrid_ratio=float(offgrid_ratio),
            lame_mode="none",
            lag_ms=float(target_zero_lag_ms),
            shift_ms=0.0,
            contrast=0.0,
        )

    baseline_median = float(np.median(prof))
    baseline_mad = float(np.median(np.abs(prof - baseline_median)))

    ext = Path(str(audio_filename)).suffix.lower()
    allowed_windows = (LAME_MODE_WINDOWS[0],) if ext in _LOCKED_0X_EXTS else LAME_MODE_WINDOWS

    global_idx = int(np.argmax(prof))
    global_d = float(grid_d[global_idx])
    in_allowed = any(lo <= global_d <= hi for _, lo, hi in allowed_windows)
    if not in_allowed:
        raw_contrast = (float(prof[global_idx]) - baseline_median) / max(baseline_mad, 1e-6)
        return SyncIndexEntry(
            chart_id=chart_id,
            audio_sha256=audio_sha256,
            is_synced=False,
            sync_reason="peak_outside_windows",
            coverage=float(coverage),
            offgrid_ratio=float(offgrid_ratio),
            lame_mode="none",
            lag_ms=global_d,
            shift_ms=0.0,
            contrast=float(raw_contrast),
        )

    best_mode = "0x"
    best_lo = -9.0
    best_hi = 15.0
    best_idx = global_idx
    best_val = -math.inf
    for mode_name, lo_ms, hi_ms in allowed_windows:
        mask = (grid_d >= lo_ms) & (grid_d <= hi_ms)
        cand_idxs = np.flatnonzero(mask)
        if cand_idxs.size == 0:
            continue
        loc_best = int(cand_idxs[int(np.argmax(prof[cand_idxs]))])
        val = float(prof[loc_best])
        if val > best_val:
            best_val = val
            best_idx = loc_best
            best_mode = mode_name
            best_lo = lo_ms
            best_hi = hi_ms

    # 3-point parabolic refinement on 1 ms grid
    lag_ms = float(grid_d[best_idx])
    if 0 < best_idx < grid_d.size - 1:
        y_l, y_c, y_r = float(prof[best_idx - 1]), float(prof[best_idx]), float(prof[best_idx + 1])
        denom = y_l - 2.0 * y_c + y_r
        if denom < -1e-12:
            lag_ms += float(np.clip(0.5 * (y_l - y_r) / denom, -0.5, 0.5))
    lag_ms = float(np.clip(lag_ms, best_lo, best_hi))

    contrast = (best_val - baseline_median) / max(baseline_mad, 1e-6)
    if contrast < float(min_contrast):
        return SyncIndexEntry(
            chart_id=chart_id,
            audio_sha256=audio_sha256,
            is_synced=False,
            sync_reason="low_contrast",
            coverage=float(coverage),
            offgrid_ratio=float(offgrid_ratio),
            lame_mode=best_mode,
            lag_ms=lag_ms,
            shift_ms=0.0,
            contrast=float(contrast),
        )

    return SyncIndexEntry(
        chart_id=chart_id,
        audio_sha256=audio_sha256,
        is_synced=True,
        sync_reason="ok",
        coverage=float(coverage),
        offgrid_ratio=float(offgrid_ratio),
        lame_mode=best_mode,
        lag_ms=lag_ms,
        shift_ms=float(lag_ms - float(target_zero_lag_ms)),
        contrast=float(contrast),
    )


def _write_parquet_atomic(table: pa.Table, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        pq.write_table(table, tmp, compression="zstd")
        os.replace(tmp, dest)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def build_or_load_sync_index(
    meta_rows: Sequence[V4ChartMeta],
    *,
    canonical_dir: Path | str,
    salience_cache_dir: Path | str | None,
    cache_dir: Path | str,
    audio_loader: AudioLoader | None = None,
    grids: Mapping[str, BeatGrid] | None = None,
    charts: Mapping[str, EvalChart] | None = None,
    target_zero_lag_ms: float = TARGET_ZERO_LAG_MS,
    min_coverage: float = 0.50,
    max_offgrid_ratio: float = 0.50,
    min_contrast: float = 3.0,
) -> dict[str, SyncIndexEntry]:
    """Lazily compute/load ``<cache_dir>/sync_index_v4.parquet`` (never mutates ``audio_sidecar_v4.parquet``)."""
    c_dir = Path(cache_dir)
    c_dir.mkdir(parents=True, exist_ok=True)
    tz = float(target_zero_lag_ms)
    if abs(tz - TARGET_ZERO_LAG_MS) <= 1e-6:
        sync_path = c_dir / "sync_index_v4.parquet"
    else:
        lag_tag = f"{tz:g}".replace("-", "m").replace(".", "p")
        sync_path = c_dir / f"sync_index_v4_lag{lag_tag}.parquet"

    cached: dict[str, SyncIndexEntry] = {}
    if sync_path.is_file():
        tbl = pq.read_table(sync_path)
        for row in tbl.to_pylist():
            cid = str(row["chart_id"])
            is_synced_v = bool(row["is_synced"])
            lag_v = float(row["lag_ms"])
            shift_v = float(lag_v - tz) if is_synced_v else float(row["shift_ms"])
            cached[cid] = SyncIndexEntry(
                chart_id=cid,
                audio_sha256=str(row["audio_sha256"]),
                is_synced=is_synced_v,
                sync_reason=str(row["sync_reason"]),
                coverage=float(row["coverage"]),
                offgrid_ratio=float(row["offgrid_ratio"]),
                lame_mode=str(row["lame_mode"]),
                lag_ms=lag_v,
                shift_ms=shift_v,
                contrast=float(row["contrast"]),
            )

    missing_meta = [m for m in meta_rows if m.chart_id not in cached]
    if not missing_meta:
        return {m.chart_id: cached[m.chart_id] for m in meta_rows}

    fcache = FeatureCache(Path(salience_cache_dir) if salience_cache_dir is not None else None)
    missing_ids = {m.chart_id for m in missing_meta}

    grid_map = dict(grids) if grids is not None else {}
    need_grids = missing_ids - set(grid_map.keys())
    if need_grids:
        grid_map.update(load_beat_grids_for_charts(Path(canonical_dir), need_grids))

    chart_map = dict(charts) if charts is not None else {}
    need_charts = [m.to_corpus_meta_row() for m in missing_meta if m.chart_id not in chart_map]
    if need_charts:
        chart_map.update(load_eval_charts(Path(canonical_dir), need_charts, grids=grid_map))

    sal_mem: dict[str, AudioSalience | None] = {}
    for m in missing_meta:
        chart = chart_map.get(m.chart_id)
        if chart is None or chart.start_ms.size == 0:
            cached[m.chart_id] = SyncIndexEntry(
                chart_id=m.chart_id,
                audio_sha256=m.audio_sha256,
                is_synced=False,
                sync_reason="empty_chart",
                coverage=0.0,
                offgrid_ratio=1.0,
                lame_mode="none",
                lag_ms=float(target_zero_lag_ms),
                shift_ms=0.0,
                contrast=0.0,
            )
            continue

        sha = m.audio_sha256.lower()
        if sha not in sal_mem:
            sal = fcache.load_salience(sha)
            if sal is None and audio_loader is not None and audio_loader.has_audio(sha):
                bg_raw = grid_map.get(m.chart_id, chart.beat_grid)
                sal, _ = fcache.get_or_compute(sha, bg_raw, audio_loader)
            sal_mem[sha] = sal
        sal = sal_mem[sha]
        if sal is None:
            cached[m.chart_id] = SyncIndexEntry(
                chart_id=m.chart_id,
                audio_sha256=sha,
                is_synced=False,
                sync_reason="missing_salience",
                coverage=0.0,
                offgrid_ratio=float(compute_chart_offgrid_ratio(chart)),
                lame_mode="none",
                lag_ms=float(target_zero_lag_ms),
                shift_ms=0.0,
                contrast=0.0,
            )
            continue

        cov = float(compute_chart_audio_coverage(chart, sal))
        offg = float(compute_chart_offgrid_ratio(chart))
        if cov < float(min_coverage):
            cached[m.chart_id] = SyncIndexEntry(
                chart_id=m.chart_id,
                audio_sha256=sha,
                is_synced=False,
                sync_reason="low_coverage",
                coverage=cov,
                offgrid_ratio=offg,
                lame_mode="none",
                lag_ms=float(target_zero_lag_ms),
                shift_ms=0.0,
                contrast=0.0,
            )
            continue
        if offg > float(max_offgrid_ratio):
            cached[m.chart_id] = SyncIndexEntry(
                chart_id=m.chart_id,
                audio_sha256=sha,
                is_synced=False,
                sync_reason="high_offgrid",
                coverage=cov,
                offgrid_ratio=offg,
                lame_mode="none",
                lag_ms=float(target_zero_lag_ms),
                shift_ms=0.0,
                contrast=0.0,
            )
            continue

        cached[m.chart_id] = estimate_discrete_lame_lag_ms(
            chart,
            sal,
            m.audio_filename,
            chart_id=m.chart_id,
            audio_sha256=sha,
            coverage=cov,
            offgrid_ratio=offg,
            target_zero_lag_ms=target_zero_lag_ms,
            min_contrast=min_contrast,
        )

    rows_py = [
        {
            "chart_id": e.chart_id,
            "audio_sha256": e.audio_sha256,
            "is_synced": bool(e.is_synced),
            "sync_reason": e.sync_reason,
            "coverage": float(e.coverage),
            "offgrid_ratio": float(e.offgrid_ratio),
            "lame_mode": e.lame_mode,
            "lag_ms": float(e.lag_ms),
            "shift_ms": float(e.shift_ms),
            "contrast": float(e.contrast),
        }
        for e in sorted(cached.values(), key=lambda x: x.chart_id)
    ]
    _write_parquet_atomic(pa.Table.from_pylist(rows_py, schema=_sync_index_pa_schema()), sync_path)
    return {m.chart_id: cached[m.chart_id] for m in meta_rows}


# ---------------------------------------------------------------------------
# Alignment, 6-Anchor Varispeed & Lock-Free Write-Once Stage-1 NVMe Cache
# ---------------------------------------------------------------------------


def apply_trimodal_alignment_to_notes(
    start_ms: np.ndarray,
    end_ms: np.ndarray,
    shift_ms: float,
    *,
    early_clamp_window_ms: float = 15.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shift note timestamps by ``shift_ms``, safely clamping early ``[0, 15) ms`` notes to ``>= 0.0``."""
    raw_s = np.asarray(start_ms, dtype=np.float64)
    raw_e = np.asarray(end_ms, dtype=np.float64)
    raw_ok = np.isfinite(raw_s) & (raw_s >= 0.0)

    sh = float(shift_ms)
    s_new = raw_s + sh
    e_new = np.where(np.isfinite(raw_e), raw_e + sh, s_new)

    # Clamp early [0, 15) ms notes that dip slightly below 0.0 ms after negative shift
    early_dip = raw_ok & (raw_s < float(early_clamp_window_ms)) & (s_new < 0.0)
    s_new = np.where(early_dip, 0.0, s_new)
    e_new = np.maximum(e_new, s_new)

    keep = raw_ok & np.isfinite(s_new) & (s_new >= 0.0)
    return s_new[keep], e_new[keep], keep


def resample_varispeed_anchor(waveform: np.ndarray, rate: float) -> np.ndarray:
    """Synchronous polyphase varispeed resampling across 1D ``(S,)`` or 5-ch ``(5, S)`` audio."""
    wav = np.asarray(waveform, dtype=np.float32)
    rate_pct = int(round(float(rate) * 100.0))
    if rate_pct <= 0:
        raise ValueError(f"Varispeed rate must be positive, got {rate}")
    if rate_pct == 100:
        return wav
    g = math.gcd(100, rate_pct)
    up = 100 // g
    down = rate_pct // g
    return resample_poly(wav, up=up, down=down, axis=-1).astype(np.float32, copy=False)


class Stage1FeatureCache:
    """Lock-free, write-once (populate-until-cap, zero-eviction) Stage-1 NVMe feature cache.

    Stores uncompressed ``.npz`` keyed strictly by ``(audio_sha256, rate_pct, frontend_cfg_hash)``.
    """

    def __init__(
        self,
        cache_dir: Path | str | None,
        *,
        max_gb: float = 30.0,
        min_free_gb: float = 0.5,
        check_interval_writes: int = 32,
        storage_mode: Literal["fp16", "u8", "u8z"] = "fp16",
    ) -> None:
        if storage_mode not in _VALID_STAGE1_STORAGE_MODES:
            raise ValueError(
                f"Unsupported storage_mode={storage_mode!r}; expected one of {sorted(_VALID_STAGE1_STORAGE_MODES)}"
            )
        self.storage_mode: Literal["fp16", "u8", "u8z"] = storage_mode
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.stage1_dir = (self.cache_dir / "stage1") if self.cache_dir is not None else None
        if self.stage1_dir is not None:
            self.stage1_dir.mkdir(parents=True, exist_ok=True)
        self.max_bytes: int = int(max(0.0, float(max_gb)) * (1024.0**3))
        self.min_free_bytes: int = int(max(0.0, float(min_free_gb)) * (1024.0**3))
        self.check_interval: int = max(1, int(check_interval_writes))
        self._writes_since_check: int = 0
        self._est_bytes: int = 0
        self._cap_reached: bool = self.max_bytes <= 0

    def _entry_path(self, audio_sha256: str, rate_pct: int, cfg_hash: str) -> Path:
        assert self.stage1_dir is not None
        return self.stage1_dir / f"{audio_sha256.lower()}_r{int(rate_pct):03d}_{cfg_hash}.npz"

    def _refresh_cap_state(self) -> None:
        if self.stage1_dir is None or self.max_bytes <= 0:
            self._cap_reached = True
            return
        try:
            usage = shutil.disk_usage(self.stage1_dir)
            if usage.free < self.min_free_bytes:
                self._cap_reached = True
                return
        except OSError:
            pass

        total_sz = 0
        try:
            with os.scandir(self.stage1_dir) as it:
                for entry in it:
                    if entry.name.endswith(".npz"):
                        try:
                            total_sz += entry.stat(follow_symlinks=False).st_size
                        except OSError:
                            continue
        except OSError:
            return
        self._est_bytes = total_sz
        if self._est_bytes >= self.max_bytes:
            self._cap_reached = True

    def load(
        self,
        audio_sha256: str,
        rate_pct: int,
        cfg_hash: str,
    ) -> tuple[np.ndarray, np.ndarray, float] | None:
        """Load cached ``(times_ms: float64, acoustic_u: float32, duration_ms: float)`` or ``None``."""
        if self.stage1_dir is None:
            return None
        path = self._entry_path(audio_sha256, rate_pct, cfg_hash)
        if not path.is_file():
            return None
        try:
            with np.load(path, allow_pickle=False) as data:
                if "cache_version" not in data:
                    return None
                ver = str(data["cache_version"].item())
                times_ms = np.asarray(data["times_ms"], dtype=np.float64)
                duration_ms = float(data["duration_ms"].item())
                if ver == STAGE1_CACHE_VERSION:
                    acoustic_u = np.asarray(data["acoustic_u"], dtype=np.float32)
                    return times_ms, acoustic_u, duration_ms
                if ver == STAGE1_CACHE_VERSION_U8:
                    u_q = np.asarray(data["u_q"], dtype=np.uint8)
                    u_min = np.asarray(data["u_min"], dtype=np.float32)
                    u_scale = np.asarray(data["u_scale"], dtype=np.float32)
                    acoustic_u = u_q.astype(np.float32) * u_scale + u_min
                    return times_ms, acoustic_u, duration_ms
                if ver == STAGE1_CACHE_VERSION_U8Z:
                    codec = _get_zstd_codec()
                    if codec is None:
                        return None
                    _, dctx = codec
                    raw_q = dctx.decompress(data["u_q_zstd"].tobytes())
                    u_shape = tuple(int(x) for x in data["u_shape"])
                    u_q = np.frombuffer(raw_q, dtype=np.uint8).reshape(u_shape)
                    u_min = np.asarray(data["u_min"], dtype=np.float32)
                    u_scale = np.asarray(data["u_scale"], dtype=np.float32)
                    acoustic_u = u_q.astype(np.float32) * u_scale + u_min
                    return times_ms, acoustic_u, duration_ms
                return None
        except Exception:
            return None

    def save(
        self,
        audio_sha256: str,
        rate_pct: int,
        cfg_hash: str,
        times_ms: np.ndarray,
        acoustic_u: np.ndarray,
        duration_ms: float,
        *,
        overwrite: bool = False,
    ) -> bool:
        """Write-once atomic ``.npz`` save (supports ``fp16``, ``u8``, and ``u8z``; returns True if written)."""
        if self.stage1_dir is None or (self._cap_reached and not overwrite):
            return False
        dest = self._entry_path(audio_sha256, rate_pct, cfg_hash)
        if (not overwrite) and dest.is_file():
            return False

        if not overwrite:
            if self._writes_since_check == 0 or (self._writes_since_check % self.check_interval == 0):
                self._refresh_cap_state()
                if self._cap_reached:
                    return False

            if self._est_bytes >= self.max_bytes:
                self._cap_reached = True
                return False

        u32 = np.clip(
            np.nan_to_num(
                np.asarray(acoustic_u, dtype=np.float32),
                nan=0.0,
                posinf=65000.0,
                neginf=-65000.0,
            ),
            -65000.0,
            65000.0,
        )
        t64 = np.asarray(times_ms, dtype=np.float64)
        dur64 = np.asarray(float(duration_ms), dtype=np.float64)

        tmp_path = dest.parent / f".{dest.stem}.{os.getpid()}.{threading.get_ident()}.tmp"
        written = 0
        try:
            with open(tmp_path, "wb") as fh:
                if self.storage_mode == "fp16":
                    np.savez(
                        fh,
                        cache_version=np.asarray(STAGE1_CACHE_VERSION),
                        times_ms=t64,
                        acoustic_u=u32.astype(np.float16),
                        duration_ms=dur64,
                    )
                else:
                    if u32.ndim == 2 and u32.shape[0] > 0:
                        u_min = u32.min(axis=0).astype(np.float32)
                        u_max = u32.max(axis=0).astype(np.float32)
                        span = u_max - u_min
                        u_scale = np.where(span > 1e-8, span / 255.0, 1.0).astype(np.float32)
                        u_q = np.clip(np.rint((u32 - u_min) / u_scale), 0.0, 255.0).astype(np.uint8)
                    else:
                        d_dim = int(u32.shape[1]) if u32.ndim == 2 else 0
                        u_min = np.zeros((d_dim,), dtype=np.float32)
                        u_scale = np.ones((d_dim,), dtype=np.float32)
                        u_q = np.zeros(u32.shape, dtype=np.uint8)

                    codec = _get_zstd_codec() if self.storage_mode == "u8z" else None
                    if codec is not None:
                        cctx, _ = codec
                        comp_bytes = cctx.compress(u_q.tobytes())
                        np.savez(
                            fh,
                            cache_version=np.asarray(STAGE1_CACHE_VERSION_U8Z),
                            times_ms=t64,
                            duration_ms=dur64,
                            u_shape=np.asarray(u_q.shape, dtype=np.int64),
                            u_min=u_min,
                            u_scale=u_scale,
                            u_q_zstd=np.frombuffer(comp_bytes, dtype=np.uint8),
                        )
                    else:
                        np.savez(
                            fh,
                            cache_version=np.asarray(STAGE1_CACHE_VERSION_U8),
                            times_ms=t64,
                            duration_ms=dur64,
                            u_min=u_min,
                            u_scale=u_scale,
                            u_q=u_q,
                        )
            try:
                written = tmp_path.stat().st_size
            except OSError:
                written = 0
            try:
                os.replace(tmp_path, dest)
            except OSError:
                if not dest.is_file():
                    raise
                return False
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

        if not overwrite:
            self._writes_since_check += 1
            self._est_bytes += written
            if self._est_bytes >= self.max_bytes:
                self._cap_reached = True
        return True


# ---------------------------------------------------------------------------
# Row Grouping (<= 1.0 ms) & Wave-3 SFT Dataset
# ---------------------------------------------------------------------------


def group_notes_to_rows_1ms(
    start_ms: np.ndarray,
    end_ms: np.ndarray,
    lanes: np.ndarray,
    is_ln: np.ndarray,
    hitsound: np.ndarray,
    volume: np.ndarray,
) -> dict[str, np.ndarray]:
    """Defensively filter ``start >= 0``, sort, and group notes within ``<= 1.0 ms`` into 4K rows."""
    s = np.asarray(start_ms, dtype=np.float64)
    e = np.asarray(end_ms, dtype=np.float64)
    l = np.asarray(lanes, dtype=np.uint8)
    ln = np.asarray(is_ln, dtype=bool)
    hs = np.asarray(hitsound, dtype=np.uint8)
    vol = np.asarray(volume, dtype=np.uint8)

    keep = np.isfinite(s) & (s >= 0.0)
    if not np.any(keep):
        return {
            "row_times_ms": np.zeros(0, dtype=np.float64),
            "active_lanes": np.zeros((0, N_LANES), dtype=bool),
            "chord_classes": np.zeros(0, dtype=np.int64),
            "sustain_gate": np.zeros((0, N_LANES), dtype=bool),
            "end_times_ms": np.zeros((0, N_LANES), dtype=np.float64),
            "hitsound_class": np.zeros(0, dtype=np.int64),
            "volume_bucket": np.zeros(0, dtype=np.int64),
        }

    s = s[keep]
    e = np.where(np.isfinite(e[keep]), np.maximum(e[keep], s), s)
    l = (l[keep] & 0x3).astype(np.uint8)
    ln = ln[keep] & (e > s)
    hs = hs[keep]
    vol = vol[keep]

    order = np.lexsort((e, l, s))
    s = s[order]
    e = e[order]
    l = l[order]
    ln = ln[order]
    hs = hs[order]
    vol = vol[order]

    row_times_l: list[float] = []
    active_l: list[np.ndarray] = []
    chord_l: list[int] = []
    sustain_l: list[np.ndarray] = []
    end_l: list[np.ndarray] = []
    hs_l: list[int] = []
    vol_l: list[int] = []

    anchor = float(s[0])
    cur_active = np.zeros(N_LANES, dtype=bool)
    cur_sustain = np.zeros(N_LANES, dtype=bool)
    cur_end = np.full(N_LANES, anchor, dtype=np.float64)
    cur_hs = 0
    cur_vol = 0

    def _add(idx: int) -> None:
        nonlocal cur_hs, cur_vol
        li = int(l[idx])
        cur_active[li] = True
        if bool(ln[idx]):
            cur_sustain[li] = True
            cur_end[li] = max(cur_end[li], float(e[idx]))
        cur_hs |= int(hs[idx])
        if int(vol[idx]) > cur_vol:
            cur_vol = int(vol[idx])

    def _flush() -> None:
        row_times_l.append(anchor)
        active_l.append(cur_active.copy())
        chord_l.append(lanes_to_chord_class(cur_active))
        sustain_l.append(cur_sustain.copy())
        end_l.append(np.where(cur_sustain, np.maximum(cur_end, anchor), anchor))
        hs_l.append(int(encode_hitsound_class(cur_hs)))
        vol_l.append(int(encode_volume_bucket(cur_vol)))

    _add(0)
    for i in range(1, s.size):
        t_i = float(s[i])
        if (t_i - anchor) <= 1.0:
            _add(i)
        else:
            _flush()
            anchor = t_i
            cur_active = np.zeros(N_LANES, dtype=bool)
            cur_sustain = np.zeros(N_LANES, dtype=bool)
            cur_end = np.full(N_LANES, anchor, dtype=np.float64)
            cur_hs = 0
            cur_vol = 0
            _add(i)
    _flush()

    return {
        "row_times_ms": np.asarray(row_times_l, dtype=np.float64),
        "active_lanes": np.stack(active_l, axis=0),
        "chord_classes": np.asarray(chord_l, dtype=np.int64),
        "sustain_gate": np.stack(sustain_l, axis=0),
        "end_times_ms": np.stack(end_l, axis=0),
        "hitsound_class": np.asarray(hs_l, dtype=np.int64),
        "volume_bucket": np.asarray(vol_l, dtype=np.int64),
    }


class V4SFTDataset(Dataset[dict[str, Any]]):
    """Wave-3 SFT Dataset enforcing exact 7-step augmentation order & zero ``t_bar0`` SSM wrap."""

    def __init__(
        self,
        meta_rows: Sequence[V4ChartMeta],
        *,
        sync_index: Mapping[str, SyncIndexEntry],
        canonical_dir: Path | str,
        audio_loader: AudioLoader,
        salience_cache_dir: Path | str | None,
        cache_dir: Path | str | None,
        model_config: V4ModelConfig,
        is_train: bool = True,
        cache_max_gb: float = 30.0,
        cache_storage_mode: Literal["fp16", "u8", "u8z"] = "fp16",
        p_varispeed: float = 0.30,
        p_mirror: float = 0.50,
        p_grid_jitter: float = 0.30,
        p_octave_relabel: float = 0.05,
        p_diff_drop: float = DEFAULT_P_DIFF_DROP,
        p_style_drop_all: float = DEFAULT_P_STYLE_DROP_ALL,
        p_style_drop_each: float = DEFAULT_P_STYLE_DROP_EACH,
        p_tech_drop: float | None = None,
        structure_dir: Path | str | None = None,
        p_struct_drop: float = 0.15,
        p_sec_song_drop: float = 0.35,
        p_sec_item_drop: float = 0.50,
        section_labels_filename: str = "section_labels_v4_3.parquet",
        high_sr_varispeed_boost: bool = False,
        high_sr_p_varispeed: float | None = None,
        high_sr_upspeed_bias: float = 0.75,
        high_sr_base_lo: float = 8.0,
        high_sr_base_hi: float = 9.5,
        max_sunny_sr: float = 10.5,
        seed: int = 42,
        stage1_max_workers: int | None = None,
        grids: Mapping[str, BeatGrid] | None = None,
        charts: Mapping[str, EvalChart] | None = None,
    ) -> None:
        self.canonical_dir = Path(canonical_dir)
        self.audio_loader = audio_loader
        self.model_config = model_config
        self.frontend_cfg: CochlearFrontendConfig = model_config.to_frontend_config()
        self.cfg_hash: str = frontend_cfg_hash(self.frontend_cfg)
        self.prefix_vocab = resolve_prefix_vocab(model_config.frontend_version)
        self._is_v44: bool = str(model_config.frontend_version) == "v4.4"
        self._uses_structure: bool = str(model_config.frontend_version) in ("v4.3", "v4.4")
        self.structure_dir: Path | None = Path(structure_dir) if structure_dir is not None else None
        self.stage1_max_workers: int | None = (
            None if stage1_max_workers is None else max(1, int(stage1_max_workers))
        )

        self.is_train = bool(is_train)
        self.p_varispeed = float(p_varispeed) if self.is_train else 0.0
        self.high_sr_varispeed_boost = bool(high_sr_varispeed_boost) if self.is_train else False
        self.high_sr_p_varispeed = (
            float(high_sr_p_varispeed)
            if high_sr_p_varispeed is not None
            else min(0.85, max(self.p_varispeed, 0.70))
        )
        self.high_sr_upspeed_bias = float(np.clip(high_sr_upspeed_bias, 0.0, 1.0))
        self.high_sr_base_lo = float(high_sr_base_lo)
        self.high_sr_base_hi = float(high_sr_base_hi)
        self.max_sunny_sr = float(max_sunny_sr)
        self.p_mirror = float(p_mirror) if self.is_train else 0.0
        self.p_grid_jitter = float(p_grid_jitter) if self.is_train else 0.0
        self.p_octave_relabel = float(p_octave_relabel) if self.is_train else 0.0
        self.p_diff_drop = float(p_diff_drop) if self.is_train else 0.0
        self.p_style_drop_all = float(p_style_drop_all) if self.is_train else 0.0
        self.p_style_drop_each = float(p_style_drop_each) if self.is_train else 0.0
        eff_p_tech_drop = (
            float(p_tech_drop)
            if p_tech_drop is not None
            else (DEFAULT_V44_P_TECH_DROP if self._is_v44 else DEFAULT_V43_P_TECH_DROP)
        )
        self.p_tech_drop = eff_p_tech_drop if self.is_train else 0.0
        self.p_struct_drop = float(p_struct_drop) if self.is_train else 0.0
        self.p_sec_song_drop = float(p_sec_song_drop) if self.is_train else 1.0
        self.p_sec_item_drop = float(p_sec_item_drop) if self.is_train else 1.0
        self.seed = int(seed)
        self._call_counter = 0
        self._section_labels: dict[str, list[dict[str, Any]]] = (
            load_section_labels_map(self.canonical_dir, filename=section_labels_filename)
            if model_config.has_section_channel
            else {}
        )

        eff_cache_mode: Literal["fp16", "u8", "u8z"] = cache_storage_mode if self.is_train else "fp16"
        self.stage1_cache = Stage1FeatureCache(cache_dir, max_gb=cache_max_gb, storage_mode=eff_cache_mode)
        self.feature_cache = FeatureCache(Path(salience_cache_dir) if salience_cache_dir is not None else None)
        self._ssm_v44_dir: Path | None = (Path(cache_dir) / "ssm_v4_4") if cache_dir is not None else None
        if self._ssm_v44_dir is not None and self._is_v44:
            self._ssm_v44_dir.mkdir(parents=True, exist_ok=True)

        # Keep strictly synced charts that have audio (+ Demucs stems if D1)
        require_d1 = model_config.demucs_variant == "D1"
        filtered_meta: list[V4ChartMeta] = []
        for m in meta_rows:
            se = sync_index.get(m.chart_id)
            if se is None or not se.is_synced:
                continue
            if not audio_loader.has_audio(m.audio_sha256):
                continue
            if require_d1 and not audio_loader.has_demucs(m.audio_sha256):
                continue
            filtered_meta.append(m)

        needed_ids = {m.chart_id for m in filtered_meta}
        self._grids: dict[str, BeatGrid] = (
            {cid: grids[cid] for cid in needed_ids if cid in grids}
            if grids is not None
            else load_beat_grids_for_charts(self.canonical_dir, needed_ids)
        )
        missing_g = needed_ids - set(self._grids.keys())
        if missing_g:
            self._grids.update(load_beat_grids_for_charts(self.canonical_dir, missing_g))

        corpus_rows = [m.to_corpus_meta_row() for m in filtered_meta if m.chart_id in self._grids]
        self._charts: dict[str, EvalChart] = (
            {cid: charts[cid] for cid in needed_ids if cid in charts}
            if charts is not None
            else {}
        )
        missing_c = [r for r in corpus_rows if r.chart_id not in self._charts]
        if missing_c:
            self._charts.update(load_eval_charts(self.canonical_dir, missing_c, grids=self._grids))

        self.meta_rows: list[V4ChartMeta] = [
            m for m in filtered_meta if (m.chart_id in self._grids and m.chart_id in self._charts)
        ]
        self.sync_index: dict[str, SyncIndexEntry] = {m.chart_id: sync_index[m.chart_id] for m in self.meta_rows}

    def __len__(self) -> int:
        return len(self.meta_rows)

    def get_raw_grid(self, chart_id: str) -> BeatGrid:
        """Return unshifted raw ``BeatGrid`` for a chart."""
        return self._grids[chart_id]

    def get_eval_chart(self, chart_id: str) -> EvalChart:
        """Return unshifted raw ``EvalChart`` for a chart."""
        return self._charts[chart_id]

    def estimate_length_costs(self) -> list[float]:
        """Estimate ``L_est + 4 * N`` per chart for ``V4WindowedLengthBucketBatchSampler``."""
        rate_hz = 100.0 if self.model_config.trigger_variant == "A3" else 67.0
        max_l = float(
            self.model_config.m_max_a3
            if self.model_config.trigger_variant == "A3"
            else self.model_config.m_max
        )
        costs: list[float] = []
        for m in self.meta_rows:
            l_est = min(max_l, float(m.duration_sec) * rate_hz)
            costs.append(l_est + 4.0 * float(m.grouped_rows_1ms))
        return costs

    def _next_rng(self, idx: int) -> np.random.Generator:
        self._call_counter += 1
        worker_info = torch.utils.data.get_worker_info()
        w_seed = int(worker_info.seed) if worker_info is not None else 0
        s = (self.seed + w_seed + self._call_counter * 1_000_003 + idx * 97) & 0xFFFFFFFFFFFFFFFF
        return np.random.default_rng(s)

    def _get_or_compute_stage1_with_wav(
        self,
        audio_sha256: str,
        rate: float,
    ) -> tuple[np.ndarray, np.ndarray, float, np.ndarray | None]:
        """Load/extract Stage-1 features and return the base ``rate=1.0`` waveform if decoded on miss.

        Sharing the already-decoded base waveform with ``_get_or_compute_ssm`` eliminates redundant
        double 5-channel Opus tar decodes when both Stage-1 and ``ssm_v4_4`` miss cache on a song.
        """
        rate_pct = int(round(float(rate) * 100.0))
        cached = self.stage1_cache.load(audio_sha256, rate_pct, self.cfg_hash)
        if cached is not None:
            return cached[0], cached[1], cached[2], None

        if self.model_config.demucs_variant == "D1":
            base_wav = self.audio_loader.load_5ch_48k(audio_sha256)
        else:
            base_wav = self.audio_loader.load_mono_48k(audio_sha256)
        wav = resample_varispeed_anchor(base_wav, rate) if rate_pct != 100 else base_wav

        eff_workers = (
            self.stage1_max_workers
            if self.stage1_max_workers is not None
            else (1 if torch.utils.data.get_worker_info() is not None else None)
        )
        out = extract_cochlear_events(wav, self.frontend_cfg, max_workers=eff_workers)
        self.stage1_cache.save(
            audio_sha256,
            rate_pct,
            self.cfg_hash,
            out.times_ms,
            out.acoustic_u,
            out.duration_ms,
        )
        return out.times_ms, out.acoustic_u, out.duration_ms, base_wav

    def _get_or_compute_stage1(self, audio_sha256: str, rate: float) -> tuple[np.ndarray, np.ndarray, float]:
        times_ms, acoustic_u, duration_ms, _ = self._get_or_compute_stage1_with_wav(audio_sha256, rate)
        return times_ms, acoustic_u, duration_ms

    def _get_or_compute_ssm(
        self,
        audio_sha256: str,
        raw_grid: BeatGrid,
        *,
        structure: StructureFeatures | None = None,
        preloaded_wav: np.ndarray | None = None,
    ) -> AudioSSMResult:
        g_hash = raw_grid.base_beat_grid_hash()
        use_v44_ssm = self._is_v44 or (getattr(self.model_config, "ssm_version", None) == "v4.4")
        if use_v44_ssm:
            ssm_key = f"{g_hash}_sf_v44" if structure is not None else f"{g_hash}_v44"
            ssm_path = (
                (self._ssm_v44_dir / f"{audio_sha256.lower()}_{ssm_key}.npz")
                if self._ssm_v44_dir is not None
                else None
            )
            if ssm_path is not None:
                cached = load_v44_ssm_npz(ssm_path)
                if cached is not None:
                    return cached
            drums_wav: np.ndarray | None = None
            want_d1 = self.model_config.demucs_variant == "D1" and self.audio_loader.has_demucs(audio_sha256)
            if want_d1:
                if (
                    preloaded_wav is not None
                    and preloaded_wav.ndim == 2
                    and preloaded_wav.shape[0] >= 5
                ):
                    wav5 = preloaded_wav
                else:
                    wav5 = self.audio_loader.load_5ch_48k(audio_sha256)
                mix = np.ascontiguousarray(wav5[0], dtype=np.float32)
                drums_wav = np.ascontiguousarray(wav5[1], dtype=np.float32)
            elif preloaded_wav is not None and preloaded_wav.ndim == 1:
                mix = np.ascontiguousarray(preloaded_wav, dtype=np.float32)
            elif preloaded_wav is not None and preloaded_wav.ndim == 2 and preloaded_wav.shape[0] >= 1:
                mix = np.ascontiguousarray(preloaded_wav[0], dtype=np.float32)
            else:
                mix = self.audio_loader.load_mono_48k(audio_sha256)
            ssm = compute_audio_ssm_v44(
                mix,
                raw_grid,
                sample_rate=self.model_config.sample_rate,
                structure=structure,
                drums_waveform=drums_wav,
            )
            if ssm_path is not None:
                save_v44_ssm_npz(ssm_path, ssm)
            return ssm

        ssm_key = f"{g_hash}_sf" if structure is not None else g_hash
        ssm = self.feature_cache.load_ssm(audio_sha256, ssm_key)
        if ssm is not None:
            return ssm
        _, ssm = self.feature_cache.get_or_compute(
            audio_sha256, raw_grid, self.audio_loader, structure=structure
        )
        return ssm

    def __getitem__(self, idx: int) -> dict[str, Any]:
        meta = self.meta_rows[idx]
        sync_entry = self.sync_index[meta.chart_id]
        raw_grid = self._grids[meta.chart_id]
        chart = self._charts[meta.chart_id]
        rng = self._next_rng(idx)

        # Step 1: Tri-Modal 0 ms shift across BOTH train and val
        shift_ms = float(sync_entry.shift_ms)
        s_al, e_al, keep = apply_trimodal_alignment_to_notes(chart.start_ms, chart.end_ms, shift_ms)
        lanes_al = chart.lane[keep]
        is_ln_al = chart.is_ln[keep]
        hs_al = chart.hitsound[keep]
        vol_al = chart.volume[keep]
        grid = raw_grid.shift_offset(shift_ms)

        # Step 2: 6-Anchor cacheable varispeed (train only; v4.4 boosts upspeed anchors on 8.0-9.5* base charts)
        is_high_sr_base = (
            self.is_train
            and self.high_sr_varispeed_boost
            and (self.high_sr_base_lo <= float(meta.sunny_sr) <= self.high_sr_base_hi)
        )
        eff_p_varispeed = max(self.p_varispeed, self.high_sr_p_varispeed) if is_high_sr_base else self.p_varispeed
        if self.is_train and eff_p_varispeed > 0.0 and float(rng.random()) < eff_p_varispeed:
            if is_high_sr_base and UPSPEED_ANCHOR_INDICES:
                up_cands = [
                    i
                    for i in UPSPEED_ANCHOR_INDICES
                    if float(meta.sunny_sr_rates[i]) <= self.max_sunny_sr + 0.25
                ] or list(UPSPEED_ANCHOR_INDICES)
                all_cands = [
                    i
                    for i in NON_UNIT_ANCHOR_INDICES
                    if float(meta.sunny_sr_rates[i]) <= self.max_sunny_sr + 0.25
                ] or list(NON_UNIT_ANCHOR_INDICES)
                if float(rng.random()) < self.high_sr_upspeed_bias:
                    anchor_idx = int(up_cands[int(rng.integers(0, len(up_cands)))])
                else:
                    anchor_idx = int(all_cands[int(rng.integers(0, len(all_cands)))])
            else:
                anchor_idx = int(NON_UNIT_ANCHOR_INDICES[int(rng.integers(0, len(NON_UNIT_ANCHOR_INDICES)))])
            rate = float(SUNNY_RATE_ANCHORS[anchor_idx])
            s_al = s_al / rate
            e_al = e_al / rate
            grid = grid.scale_tempo(rate)
            anchor_sr = float(meta.sunny_sr_rates[anchor_idx])
            # Varispeed drops dan:* strictly to exact anchor sunny:<bin>
            diff_tok = self.prefix_vocab.format_sunny_token(anchor_sr)
        else:
            rate = 1.0
            if self.is_train:
                diff_tok = self.prefix_vocab.sample_diff_token(meta.dan_tier, meta.sunny_sr, rng=rng)
            elif meta.dan_tier is not None:
                diff_tok = self.prefix_vocab.format_dan_token(meta.dan_tier)
            else:
                diff_tok = self.prefix_vocab.format_sunny_token(meta.sunny_sr)

        # Load / extract cached Stage-1 features at exact (audio_sha256, rate_pct, cfg_hash)
        times_ms_cached, acoustic_u, duration_ms, preloaded_base_wav = self._get_or_compute_stage1_with_wav(
            meta.audio_sha256, rate
        )
        times_ms = np.array(times_ms_cached, dtype=np.float64, copy=True)

        # Step 3: Defensive filter (start >= 0), <= 1.0 ms row grouping & pre-jitter DECO_LN sanitization
        grouped = group_notes_to_rows_1ms(s_al, e_al, lanes_al, is_ln_al, hs_al, vol_al)
        row_times = grouped["row_times_ms"]
        active_lanes = grouped["active_lanes"]
        chord_classes = grouped["chord_classes"]
        sustain_gate = grouped["sustain_gate"]
        end_times = grouped["end_times_ms"]
        row_hs_class = grouped["hitsound_class"]
        row_vol_bucket = grouped["volume_bucket"]

        if meta.rc_ln_mode == "pure_rice":
            sustain_gate = np.zeros_like(sustain_gate, dtype=bool)
            end_times = np.broadcast_to(row_times[:, None], end_times.shape).copy()

        sustain_gate, end_times, dur_beats = sanitize_deco_ln_targets(
            row_times, active_lanes, sustain_gate, end_times, grid
        )

        # Step 4: 4K Horizontal Mirror (0123 <-> 3210, p = 0.50, train only)
        pr_polarity = meta.initial_pr_polarity
        if self.is_train and self.p_mirror > 0.0 and float(rng.random()) < self.p_mirror:
            active_lanes = active_lanes[:, ::-1].copy()
            sustain_gate = sustain_gate[:, ::-1].copy()
            end_times = end_times[:, ::-1].copy()
            dur_beats = dur_beats[:, ::-1].copy()
            if row_times.size > 0:
                chord_classes = np.array(
                    [lanes_to_chord_class(active_lanes[r]) for r in range(row_times.size)],
                    dtype=np.int64,
                )
            pr_polarity = self.prefix_vocab.flip_pr_polarity(pr_polarity)

        # Step 5: BeatGrid robustness jitter (train only: +-6 ms phase p=0.30, octave 0.5x/2x p=0.05)
        ssm_disabled = False
        if self.is_train and self.p_grid_jitter > 0.0 and float(rng.random()) < self.p_grid_jitter:
            phase_delta = float(rng.uniform(-6.0, 6.0))
            grid = grid.shift_offset(phase_delta)
        if self.is_train and self.p_octave_relabel > 0.0 and float(rng.random()) < self.p_octave_relabel:
            oct_factor = 0.5 if float(rng.random()) < 0.5 else 2.0
            grid = grid.scale_octave(oct_factor)
            ssm_disabled = True

        # Step 6: Post-jitter DECO_LN sanitization (strips 0.5x-shrunk < 1.0 beat LNs to Rice)
        sustain_gate, end_times, dur_beats = sanitize_deco_ln_targets(
            row_times, active_lanes, sustain_gate, end_times, grid
        )
        ln_end_beats_rows = grid.ms_to_beat(end_times).astype(np.float64)

        # Step 7: Trailing-note extension, dynamic v4.3 12-dim StructureFeatures, SSM lookup, prefix & targets
        if row_times.size > 0 and float(row_times[-1]) >= float(times_ms[-1]):
            times_ms[-1] = float(row_times[-1]) + 1.0
        enc_beats = grid.ms_to_beat(times_ms).astype(np.float64)

        sf_raw: StructureFeatures | None = None
        if self._uses_structure:
            sf_raw = load_structure_for_audio(self.structure_dir, meta.audio_sha256)
            sf_use: StructureFeatures | None = None
            if sf_raw is not None and not (self.is_train and float(rng.random()) < self.p_struct_drop):
                # SongFormer is anchored to audio time (0 ms); only varispeed `rate` scales audio timeline!
                sf_use = sf_raw.remap_time(rate=rate, shift_ms=0.0) if abs(rate - 1.0) > 1e-6 else sf_raw
            struct_12 = evaluate_structure_at_events(sf_use, times_ms, beat_grid=grid)
            acoustic_u = np.concatenate([acoustic_u, struct_12], axis=1)

        ssm = self._get_or_compute_ssm(
            meta.audio_sha256,
            raw_grid,
            structure=(sf_raw if self._uses_structure else None),
            preloaded_wav=preloaded_base_wav,
        )
        del preloaded_base_wav

        if self.prefix_vocab.is_hierarchical:
            if self.is_train:
                prefix_toks = self.prefix_vocab.apply_hierarchical_training_dropout(
                    diff_tok,
                    meta.rc_ln_mode,
                    pr_polarity=pr_polarity,
                    style_major=meta.style_major,
                    style_subtype=meta.style_subtype,
                    style_tech=meta.style_tech,
                    rng=rng,
                    p_diff_drop=self.p_diff_drop,
                    p_tech_drop=self.p_tech_drop,
                )
            else:
                prefix_toks = self.prefix_vocab.build_hierarchical_prefix_tokens(
                    diff_tok,
                    meta.rc_ln_mode,
                    style_major=meta.style_major,
                    style_subtype=meta.style_subtype,
                    style_tech=meta.style_tech,
                    pr_polarity=pr_polarity,
                )
        elif self.is_train:
            prefix_toks = self.prefix_vocab.apply_training_dropout(
                diff_tok,
                meta.rc_ln_mode,
                pr_polarity,
                meta.merged_style_tags,
                rng=rng,
                p_diff_drop=self.p_diff_drop,
                p_style_drop_all=self.p_style_drop_all,
                p_style_drop_each=self.p_style_drop_each,
            )
        else:
            prefix_toks = self.prefix_vocab.build_prefix_tokens(
                diff_tok,
                meta.rc_ln_mode,
                pr_polarity,
                meta.merged_style_tags,
            )
        prefix_ids = self.prefix_vocab.encode_tokens(prefix_toks)

        targets = build_decoder_step_targets(
            row_times_ms=row_times,
            chord_classes=chord_classes,
            sustain_gate=sustain_gate,
            dur_beats=dur_beats,
            times_ms=times_ms,
            beat_grid=grid,
            raw_beat_grid=raw_grid,
            rate=rate,
            shift_ms=shift_ms,
            w_look_ms=self.model_config.w_look_sec * 1000.0,
            w_stride_ms=self.model_config.w_stride_sec * 1000.0,
        )

        step_type = targets["step_type"]
        n_steps = int(step_type.size)
        note_pos = np.flatnonzero(step_type == STEP_NOTE)

        step_section_ids: np.ndarray | None = None
        if self.model_config.has_section_channel:
            raw_secs = self._section_labels.get(meta.chart_id, ())
            if (not self.is_train) or (not raw_secs) or (float(rng.random()) < self.p_sec_song_drop):
                step_section_ids = np.zeros((n_steps, 3), dtype=np.int64)
            else:
                kept_secs: list[dict[str, Any]] = []
                shift_s = float(shift_ms) / 1000.0
                for sec in raw_secs:
                    if float(rng.random()) < self.p_sec_item_drop:
                        continue
                    s_mode = str(sec.get("mode", "auto"))
                    s_maj = sec.get("major")
                    s_sub = sec.get("subtype")
                    s_tech = bool(sec.get("tech", False))
                    if s_mode == "style":
                        if s_maj is None:
                            s_sub = None
                        else:
                            if s_sub is not None and float(rng.random()) < 0.30:
                                s_sub = None
                            if s_tech and float(rng.random()) < self.p_tech_drop:
                                s_tech = False
                    kept_secs.append(
                        {
                            "start_sec": max(0.0, (float(sec["start_sec"]) + shift_s) / float(rate)),
                            "end_sec": max(0.0, (float(sec["end_sec"]) + shift_s) / float(rate)),
                            "mode": s_mode,
                            "major": s_maj,
                            "subtype": s_sub,
                            "tech": s_tech,
                        }
                    )
                step_section_ids = resolve_step_section_ids(targets["t_after_ms"], kept_secs)

        step_hs = np.zeros(n_steps, dtype=np.int64)
        step_vol = np.zeros(n_steps, dtype=np.int64)
        step_active = np.zeros((n_steps, N_LANES), dtype=bool)
        step_ln_end_beats = np.full((n_steps, N_LANES), -math.inf, dtype=np.float64)
        if note_pos.size > 0:
            step_hs[note_pos] = row_hs_class
            step_vol[note_pos] = row_vol_bucket
            step_active[note_pos] = active_lanes
            step_ln_end_beats[note_pos] = np.where(sustain_gate, ln_end_beats_rows, -math.inf)

        n_bars_ssm = int(ssm.matched_prior_bar.size)
        raw_beat_sim = getattr(ssm, "matched_prior_beat_sim", None)
        if raw_beat_sim is not None:
            beat_sim_arr = np.asarray(raw_beat_sim, dtype=np.float32)
            if beat_sim_arr.ndim != 2 or beat_sim_arr.shape[0] != n_bars_ssm or beat_sim_arr.shape[1] < 1:
                beat_sim_arr = np.zeros((n_bars_ssm, 4), dtype=np.float32)
        else:
            beat_sim_arr = np.zeros((n_bars_ssm, 4), dtype=np.float32)

        item_out: dict[str, Any] = {
            "chart_id": meta.chart_id,
            "enc_len": int(times_ms.size),
            "dec_len": n_steps,
            "acoustic_u": acoustic_u,  # (L, D) float32
            "times_ms": times_ms,  # (L,) float64
            "beats": enc_beats,  # (L,) float64
            "prefix_ids": prefix_ids,  # list[int]
            "step_type": step_type,
            "target_k": targets["target_k"],
            "k_anchor": targets["k_anchor"],
            "t_before_ms": targets["t_before_ms"],
            "b_before": targets["b_before"],
            "t_after_ms": targets["t_after_ms"],
            "b_after": targets["b_after"],
            "chord_class": targets["chord_class"],
            "sustain_gate": targets["sustain_gate"],
            "dur_beats": targets["dur_beats"],
            "step_bars": targets["step_bars"],
            "step_beat_in_bar": targets["step_beat_in_bar"],
            "step_meter": targets["step_meter"],
            "ln_end_beats": step_ln_end_beats,
            "target_hitsound": step_hs,
            "target_volume": step_vol,
            "active_lanes": step_active,
            "is_deco_ln": bool(meta.chart_mode_v4 == "DECO_LN"),
            "has_nontrivial_hitsounds": bool(meta.has_nontrivial_hitsounds),
            "ssm_matched_prior_bar": np.asarray(ssm.matched_prior_bar, dtype=np.int64),
            "ssm_matched_prior_sim": np.asarray(ssm.matched_prior_sim, dtype=np.float32),
            "ssm_matched_prior_beat_sim": beat_sim_arr,
            "matched_prior_beat_sim": beat_sim_arr,
            "ssm_novelty": np.asarray(ssm.novelty, dtype=np.float32),
            "ssm_n_bars": n_bars_ssm,
            "ssm_disabled": bool(ssm_disabled),
            "rate": float(rate),
            "shift_ms": float(shift_ms),
            "duration_ms": float(duration_ms),
        }
        if step_section_ids is not None:
            item_out["step_section_ids"] = step_section_ids
        return item_out


# ---------------------------------------------------------------------------
# Collation, Dual-Budget Runtime Micro-Splitting & Windowed Length Bucketing
# ---------------------------------------------------------------------------


def _item_enc_len(item: Mapping[str, Any]) -> int:
    if "enc_len" in item:
        return int(item["enc_len"])
    return int(np.asarray(item["times_ms"]).shape[0])


def _item_dec_len(item: Mapping[str, Any]) -> int:
    if "dec_len" in item:
        return int(item["dec_len"])
    return int(np.asarray(item["step_type"]).shape[0])


def split_batch_to_token_budget(
    items: Sequence[dict[str, Any]],
    *,
    max_n_budget: int = 18000,
    max_l_budget: int = 96000,
) -> list[list[dict[str, Any]]]:
    """Recursively split an oversized bucket into sub-batches satisfying dual (N, L) budgets.

    Every returned sub-batch either has ``len == 1`` or obeys BOTH:
    ``len(sub) * max_N <= max_n_budget`` AND ``len(sub) * max_L <= max_l_budget``.
    """
    if not items:
        return []
    ordered = sorted(items, key=lambda x: (_item_dec_len(x), _item_enc_len(x)))

    def _fits(sub: list[dict[str, Any]]) -> bool:
        if len(sub) <= 1:
            return True
        max_n = max(_item_dec_len(x) for x in sub)
        max_l = max(_item_enc_len(x) for x in sub)
        return (len(sub) * max_n <= int(max_n_budget)) and (len(sub) * max_l <= int(max_l_budget))

    def _split(sub: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
        if _fits(sub):
            return [sub]
        mid = len(sub) // 2
        return _split(sub[:mid]) + _split(sub[mid:])

    return _split(ordered)


_COLLATE_PAD_VOCAB: PrefixVocab = PrefixVocab()


def collate_v4_sft_batch(
    items: Sequence[Mapping[str, Any]],
    *,
    q_chunk_size: int = 128,
    w_look_ms: float = 3000.0,
) -> dict[str, Any]:
    """Pad variable-length Wave-3 items into exact ``LiquidManiaV4Net.forward(batch)`` tensors + loss masks."""
    if not items:
        raise ValueError("collate_v4_sft_batch requires >= 1 item")
    bsz = len(items)
    enc_lens = [int(it["times_ms"].shape[0]) for it in items]
    dec_lens = [int(it["step_type"].shape[0]) for it in items]
    max_l = max(enc_lens)
    max_n = max(dec_lens)
    ac_dim = int(items[0]["acoustic_u"].shape[1])
    max_bars = max(1, max(int(it["ssm_n_bars"]) for it in items))

    acoustic_u = torch.zeros((bsz, max_l, ac_dim), dtype=torch.float32)
    times_ms = torch.zeros((bsz, max_l), dtype=torch.float64)
    beats = torch.zeros((bsz, max_l), dtype=torch.float64)
    enc_lengths = torch.tensor(enc_lens, dtype=torch.long)

    step_type = torch.full((bsz, max_n), STEP_PAD, dtype=torch.long)
    dec_lengths = torch.tensor(dec_lens, dtype=torch.long)
    target_k = torch.zeros((bsz, max_n), dtype=torch.long)
    k_anchor = torch.zeros((bsz, max_n), dtype=torch.long)
    t_before_ms = torch.full((bsz, max_n), -1.0, dtype=torch.float64)
    b_before = torch.zeros((bsz, max_n), dtype=torch.float64)
    t_after_ms = torch.zeros((bsz, max_n), dtype=torch.float64)
    b_after = torch.zeros((bsz, max_n), dtype=torch.float64)
    chord_class = torch.zeros((bsz, max_n), dtype=torch.long)
    sustain_gate = torch.zeros((bsz, max_n, N_LANES), dtype=torch.bool)
    dur_beats = torch.zeros((bsz, max_n, N_LANES), dtype=torch.float32)
    ln_end_beats = torch.full((bsz, max_n, N_LANES), -math.inf, dtype=torch.float64)
    step_bars = torch.zeros((bsz, max_n), dtype=torch.long)
    step_beat_in_bar = torch.zeros((bsz, max_n), dtype=torch.float32)
    step_meter = torch.full((bsz, max_n), 4.0, dtype=torch.float32)
    has_section_ids = any("step_section_ids" in it for it in items)
    step_section_ids_t = torch.zeros((bsz, max_n, 3), dtype=torch.long) if has_section_ids else None

    target_hitsound = torch.zeros((bsz, max_n), dtype=torch.long)
    target_volume = torch.zeros((bsz, max_n), dtype=torch.long)
    active_lanes = torch.zeros((bsz, max_n, N_LANES), dtype=torch.bool)
    is_deco_ln = torch.zeros((bsz,), dtype=torch.bool)
    has_nontrivial_hitsounds = torch.zeros((bsz,), dtype=torch.bool)

    ssm_matched_prior_bar = torch.full((bsz, max_bars), -1, dtype=torch.long)
    ssm_matched_prior_sim = torch.zeros((bsz, max_bars), dtype=torch.float32)
    item_beat_sims: list[np.ndarray | None] = []
    max_meter = 4
    for it in items:
        raw_bs = it.get("ssm_matched_prior_beat_sim", it.get("matched_prior_beat_sim"))
        if raw_bs is not None:
            bs_arr = np.asarray(raw_bs, dtype=np.float32)
            if bs_arr.ndim == 2 and bs_arr.shape[1] >= 1:
                max_meter = max(max_meter, int(bs_arr.shape[1]))
                item_beat_sims.append(bs_arr)
            else:
                item_beat_sims.append(None)
        else:
            item_beat_sims.append(None)
    ssm_matched_prior_beat_sim = torch.zeros((bsz, max_bars, max_meter), dtype=torch.float32)
    ssm_novelty = torch.zeros((bsz, max_bars), dtype=torch.float32)
    ssm_n_bars = torch.zeros((bsz,), dtype=torch.long)
    ssm_disabled = torch.zeros((bsz,), dtype=torch.bool)

    for b, it in enumerate(items):
        l_b = enc_lens[b]
        n_b = dec_lens[b]

        acoustic_u[b, :l_b] = torch.from_numpy(np.asarray(it["acoustic_u"], dtype=np.float32))
        t_arr = np.asarray(it["times_ms"], dtype=np.float64)
        b_arr = np.asarray(it["beats"], dtype=np.float64)
        times_ms[b, :l_b] = torch.from_numpy(t_arr)
        beats[b, :l_b] = torch.from_numpy(b_arr)
        if l_b < max_l:
            # Stage-2 padded tail replication invariant
            times_ms[b, l_b:] = float(t_arr[-1])
            beats[b, l_b:] = float(b_arr[-1])

        step_type[b, :n_b] = torch.from_numpy(np.asarray(it["step_type"], dtype=np.int64))
        target_k[b, :n_b] = torch.from_numpy(np.asarray(it["target_k"], dtype=np.int64))
        k_anchor[b, :n_b] = torch.from_numpy(np.asarray(it["k_anchor"], dtype=np.int64))
        t_before_ms[b, :n_b] = torch.from_numpy(np.asarray(it["t_before_ms"], dtype=np.float64))
        b_before[b, :n_b] = torch.from_numpy(np.asarray(it["b_before"], dtype=np.float64))
        t_after_ms[b, :n_b] = torch.from_numpy(np.asarray(it["t_after_ms"], dtype=np.float64))
        b_after[b, :n_b] = torch.from_numpy(np.asarray(it["b_after"], dtype=np.float64))
        chord_class[b, :n_b] = torch.from_numpy(np.asarray(it["chord_class"], dtype=np.int64))
        sustain_gate[b, :n_b] = torch.from_numpy(np.asarray(it["sustain_gate"], dtype=bool))
        dur_beats[b, :n_b] = torch.from_numpy(np.asarray(it["dur_beats"], dtype=np.float32))
        ln_end_beats[b, :n_b] = torch.from_numpy(np.asarray(it["ln_end_beats"], dtype=np.float64))
        step_bars[b, :n_b] = torch.from_numpy(np.asarray(it["step_bars"], dtype=np.int64))
        step_beat_in_bar[b, :n_b] = torch.from_numpy(np.asarray(it["step_beat_in_bar"], dtype=np.float32))
        step_meter[b, :n_b] = torch.from_numpy(np.asarray(it["step_meter"], dtype=np.float32))
        target_hitsound[b, :n_b] = torch.from_numpy(np.asarray(it["target_hitsound"], dtype=np.int64))
        target_volume[b, :n_b] = torch.from_numpy(np.asarray(it["target_volume"], dtype=np.int64))
        active_lanes[b, :n_b] = torch.from_numpy(np.asarray(it["active_lanes"], dtype=bool))
        if step_section_ids_t is not None and "step_section_ids" in it and n_b > 0:
            step_section_ids_t[b, :n_b] = torch.from_numpy(np.asarray(it["step_section_ids"], dtype=np.int64))

        if n_b < max_n and n_b > 0:
            k_anchor[b, n_b:] = int(k_anchor[b, n_b - 1].item())
            t_after_ms[b, n_b:] = float(t_after_ms[b, n_b - 1].item())
            b_after[b, n_b:] = float(b_after[b, n_b - 1].item())
            t_before_ms[b, n_b:] = float(t_after_ms[b, n_b - 1].item())
            b_before[b, n_b:] = float(b_after[b, n_b - 1].item())
            step_bars[b, n_b:] = int(step_bars[b, n_b - 1].item())

        is_deco_ln[b] = bool(it["is_deco_ln"])
        has_nontrivial_hitsounds[b] = bool(it["has_nontrivial_hitsounds"])

        nb = int(it["ssm_n_bars"])
        ssm_n_bars[b] = nb
        ssm_disabled[b] = bool(it["ssm_disabled"])
        if nb > 0:
            ssm_matched_prior_bar[b, :nb] = torch.from_numpy(
                np.asarray(it["ssm_matched_prior_bar"], dtype=np.int64)
            )
            ssm_matched_prior_sim[b, :nb] = torch.from_numpy(
                np.asarray(it["ssm_matched_prior_sim"], dtype=np.float32)
            )
            if item_beat_sims[b] is not None:
                bs_arr = item_beat_sims[b]
                assert bs_arr is not None
                r_bars = min(nb, int(bs_arr.shape[0]))
                r_met = int(bs_arr.shape[1])
                if r_bars > 0 and r_met > 0:
                    ssm_matched_prior_beat_sim[b, :r_bars, :r_met] = torch.from_numpy(bs_arr[:r_bars, :r_met])
            ssm_novelty[b, :nb] = torch.from_numpy(np.asarray(it["ssm_novelty"], dtype=np.float32))

    prefix_ids, prefix_mask = _COLLATE_PAD_VOCAB.pad_prefix_batch([it["prefix_ids"] for it in items])

    # Precompute pointer chunk spans, crossed-bar novelty, and bar-grouped SSM plan on CPU
    # (0 GPU->CPU syncs and 0 Dynamo graph breaks during CUDA forward!)
    ptr_chunk_k_min, ptr_chunk_s_max = precompute_pointer_chunk_spans(
        times_ms,
        enc_lengths,
        t_before_ms,
        step_type != STEP_PAD,
        q_chunk_size=q_chunk_size,
        w_look_ms=w_look_ms,
    )
    bar_boundary, v_nov_crossed = compute_crossed_bar_novelty(
        step_bars,
        ssm_novelty,
        ssm_n_bars,
        ssm_disabled=ssm_disabled,
    )
    ssm_plan = precompute_ssm_recall_plan(
        step_type == STEP_NOTE,
        step_bars,
        ssm_matched_prior_bar,
        ssm_matched_prior_sim,
        ssm_n_bars,
        ssm_disabled=ssm_disabled,
        max_notes_per_chunk=SSM_MAX_NOTES_PER_CHUNK,
    )

    out_batch: dict[str, Any] = {
        "acoustic_u": acoustic_u,
        "times_ms": times_ms,
        "beats": beats,
        "enc_lengths": enc_lengths,
        "prefix_ids": prefix_ids,
        "prefix_mask": prefix_mask,
        "step_type": step_type,
        "dec_lengths": dec_lengths,
        "target_k": target_k,
        "k_anchor": k_anchor,
        "t_before_ms": t_before_ms,
        "b_before": b_before,
        "t_after_ms": t_after_ms,
        "b_after": b_after,
        "chord_class": chord_class,
        "sustain_gate": sustain_gate,
        "dur_beats": dur_beats,
        "ln_end_beats": ln_end_beats,
        "step_bars": step_bars,
        "step_beat_in_bar": step_beat_in_bar,
        "step_meter": step_meter,
        "ssm_matched_prior_bar": ssm_matched_prior_bar,
        "ssm_matched_prior_sim": ssm_matched_prior_sim,
        "ssm_matched_prior_beat_sim": ssm_matched_prior_beat_sim,
        "matched_prior_beat_sim": ssm_matched_prior_beat_sim,
        "ssm_novelty": ssm_novelty,
        "ssm_n_bars": ssm_n_bars,
        "ssm_disabled": ssm_disabled,
        "bar_boundary": bar_boundary,
        "v_nov_crossed": v_nov_crossed,
        "ssm_q_idx": ssm_plan["ssm_q_idx"],
        "ssm_k_idx": ssm_plan["ssm_k_idx"],
        "ssm_q_mask": ssm_plan["ssm_q_mask"],
        "ssm_k_mask": ssm_plan["ssm_k_mask"],
        "ssm_group_sim": ssm_plan["ssm_group_sim"],
        "ssm_chunk_group_id": ssm_plan["ssm_chunk_group_id"],
        "ptr_chunk_k_min": ptr_chunk_k_min,
        "ptr_chunk_s_max": ptr_chunk_s_max,
        "is_deco_ln": is_deco_ln,
        "has_nontrivial_hitsounds": has_nontrivial_hitsounds,
        "target_hitsound": target_hitsound,
        "target_volume": target_volume,
        "active_lanes": active_lanes,
        "chart_ids": [str(it["chart_id"]) for it in items],
    }
    if step_section_ids_t is not None:
        out_batch["step_section_ids"] = step_section_ids_t
    return out_batch


class V4MicroBatchCollator:
    """DataLoader ``collate_fn`` performing runtime micro-splitting + CPU pointer-span collation."""

    def __init__(
        self,
        *,
        max_n_budget: int = 18000,
        max_l_budget: int = 96000,
        q_chunk_size: int = 128,
        w_look_ms: float = 3000.0,
    ) -> None:
        self.max_n_budget = int(max_n_budget)
        self.max_l_budget = int(max_l_budget)
        self.q_chunk_size = int(q_chunk_size)
        self.w_look_ms = float(w_look_ms)

    def __call__(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        sub_groups = split_batch_to_token_budget(
            items,
            max_n_budget=self.max_n_budget,
            max_l_budget=self.max_l_budget,
        )
        return [
            collate_v4_sft_batch(sub, q_chunk_size=self.q_chunk_size, w_look_ms=self.w_look_ms)
            for sub in sub_groups
        ]


class V4WindowedLengthBucketBatchSampler(Sampler[list[int]]):
    """Self-contained windowed length-bucket batch sampler wrapping ``WeightedRandomSampler``.

    Draws weighted indices into windows of ``window_size``, sorts each window by joint
    ``L_est + 4 * N`` length cost, partitions into ``batch_size`` buckets, and shuffles
    bucket order within the window deterministically.
    """

    def __init__(
        self,
        weights: Sequence[float] | np.ndarray,
        length_costs: Sequence[float],
        *,
        batch_size: int = 4,
        num_samples: int | None = None,
        window_size: int = 64,
        seed: int = 42,
        drop_last: bool = False,
    ) -> None:
        w_arr = np.asarray(weights, dtype=np.float64)
        if w_arr.ndim != 1 or w_arr.size == 0:
            raise ValueError("weights must be a non-empty 1D sequence")
        if len(length_costs) != w_arr.size:
            raise ValueError(f"length_costs len ({len(length_costs)}) != weights len ({w_arr.size})")
        if int(batch_size) <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")

        self._weights = torch.as_tensor(w_arr, dtype=torch.double)
        self._costs = [float(c) for c in length_costs]
        self.batch_size = int(batch_size)
        self.num_samples = int(num_samples) if num_samples is not None else int(w_arr.size)
        self.window_size = max(self.batch_size, int(window_size))
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __len__(self) -> int:
        if self.drop_last:
            return self.num_samples // self.batch_size
        return (self.num_samples + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[list[int]]:
        gen = torch.Generator()
        gen.manual_seed(self.seed + self._epoch * 1009)
        py_rng = random.Random(self.seed + self._epoch * 2029)
        self._epoch += 1

        base_sampler = WeightedRandomSampler(
            weights=self._weights,
            num_samples=self.num_samples,
            replacement=True,
            generator=gen,
        )

        window: list[int] = []

        def _flush_window(win: list[int]) -> list[list[int]]:
            win.sort(key=lambda idx: self._costs[idx])
            batches = [
                win[i : i + self.batch_size]
                for i in range(0, len(win), self.batch_size)
                if (not self.drop_last) or (len(win) - i >= self.batch_size)
            ]
            py_rng.shuffle(batches)
            return batches

        for idx in base_sampler:
            window.append(int(idx))
            if len(window) >= self.window_size:
                for b in _flush_window(window):
                    yield b
                window = []
        if window:
            for b in _flush_window(window):
                yield b


__all__ = [
    "DRUMS_3BAND_CACHE_VERSION",
    "LAME_MODE_WINDOWS",
    "NON_UNIT_ANCHOR_INDICES",
    "RC_V44_SR_BINS",
    "SSM_V44_CACHE_VERSION",
    "STAGE1_CACHE_VERSION",
    "TARGET_ZERO_LAG_MS",
    "TARGET_ZERO_LAG_MS_V44",
    "UPSPEED_ANCHOR_INDICES",
    "Stage1FeatureCache",
    "SyncIndexEntry",
    "V4ChartMeta",
    "V4MicroBatchCollator",
    "V4SFTDataset",
    "V4WindowedLengthBucketBatchSampler",
    "apply_trimodal_alignment_to_notes",
    "build_or_load_sync_index",
    "collate_v4_sft_batch",
    "compute_audio_ssm_v44",
    "compute_musicality_hygiene_multipliers",
    "compute_v4_sampling_weights",
    "estimate_discrete_lame_lag_ms",
    "group_notes_to_rows_1ms",
    "is_v4_rc_eligible",
    "load_drums_3band_v44_npz",
    "load_musicality_scores_map",
    "load_v44_ssm_npz",
    "load_v4_rc_corpus_metadata",
    "resample_varispeed_anchor",
    "resolve_prefix_vocab",
    "save_drums_3band_v44_npz",
    "save_v44_ssm_npz",
    "split_batch_to_token_budget",
]
