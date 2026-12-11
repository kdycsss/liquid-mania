"""Internal offline FeatureCache, Parquet-to-EvalChart, shared RC eligibility & temp-redirect helpers.

Owned strictly by Wave 2 offline CLIs (build_audio_sidecar, critic, validate_real_charts)
so audio_salience.py stays 100% pure in-memory DSP.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import sys
import tempfile
import threading
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import pyarrow.parquet as pq

from liquid_mania.v4.audio_ssm import (
    AudioSSMResult,
    SharedSpectralFeatures,
    compute_audio_ssm,
    extract_shared_100hz_features,
)
from liquid_mania.v4.dataset.audio_loader import AudioLoader
from liquid_mania.v4.dataset.schema import SOURCE_TIER_PRIORITY
from liquid_mania.v4.eval.audio_salience import (
    SALIENCE_BAND_WEIGHTS,
    attach_stem_envelopes_to_salience,
    compute_audio_salience,
)
from liquid_mania.v4.eval.schema import AudioSalience, EvalChart
from liquid_mania.v4.structure import StructureFeatures
from liquid_mania.v4.timing.interface import BeatGrid

CACHE_VERSION: str = "v4.0"

# Corpus-verified Wave-2 shared RC eligibility predicate (excludes unsubmitted WIPs; includes
# curated community graveyard packs alongside dan_single/tech_pack/tournament/ranked/loved/approved/qualified).
ELIGIBLE_RC_TIERS: frozenset[str] = frozenset(
    {
        "dan_single",
        "tech_pack",
        "tournament",
        "ranked",
        "loved",
        "approved",
        "qualified",
        "graveyard",
    }
)
ELIGIBLE_RC_MODES: frozenset[str] = frozenset({"PURE_RC", "DECO_LN"})
CORE_RC_TIERS: frozenset[str] = frozenset(
    {"dan_single", "tech_pack", "tournament", "ranked", "loved", "approved", "qualified"}
)
RC_MIN_SUNNY_SR: float = 3.0   # 3* lower bound (excludes beginner 1-2* charts)
RC_MAX_SUNNY_SR: float = 9.5   # ~Theta- upper bound (excludes >Theta- meme/shitmap outliers)
# Inverted-U SR target weights spanning 3*..Theta- (peaking at 6-8* ~ Alpha-Gamma!)
RC_INVERTED_U_SR_BINS: tuple[tuple[str, float, float, float], ...] = (
    ("sr_3_4", 3.0, 4.0, 0.07),
    ("sr_4_5", 4.0, 5.0, 0.11),
    ("sr_5_6", 5.0, 6.0, 0.16),
    ("sr_6_7", 6.0, 7.0, 0.21),
    ("sr_7_8", 7.0, 8.0, 0.21),
    ("sr_8_9", 8.0, 9.0, 0.16),
    ("sr_9_95", 9.0, 9.5001, 0.08),
)
TIER_RANK: dict[str, int] = {t: idx for idx, t in enumerate(SOURCE_TIER_PRIORITY)}


def is_eligible_rc_row(
    *,
    source_tier: str,
    chart_mode_v4: str,
    is_vibro_spam: bool,
    note_count: int,
    sunny_sr: float | None = None,
    dan_tier: str | None = None,
    enforce_sr_window: bool = True,
) -> bool:
    """Shared RC eligibility predicate used identically across critic, train calibration, and val Gate."""
    if not (
        str(source_tier) in ELIGIBLE_RC_TIERS
        and str(chart_mode_v4) in ELIGIBLE_RC_MODES
        and (not bool(is_vibro_spam))
        and int(note_count) >= 100
    ):
        return False
    if enforce_sr_window:
        if dan_tier == "tachyon":
            return False
        if sunny_sr is not None:
            sr_f = float(sunny_sr)
            if (not math.isfinite(sr_f)) or sr_f < RC_MIN_SUNNY_SR or sr_f > RC_MAX_SUNNY_SR:
                return False
    return True


def compute_rc_inverted_u_weights(
    rows: Sequence[CorpusChartMetaRow],
    *,
    core_multiplier: float = 2.0,
    max_oversample_cap: float = 3.5,
) -> np.ndarray:
    """Compute capped inverted-U (3*..Theta-) x Core-tier sampling probabilities summing to 1.0."""
    n = len(rows)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if n == 1:
        return np.ones(1, dtype=np.float64)

    bin_members: dict[int, list[int]] = {}
    qual_w = np.ones(n, dtype=np.float64)
    for i, r in enumerate(rows):
        sr = float(r.sunny_sr)
        b_idx = len(RC_INVERTED_U_SR_BINS) - 1
        for k, (_, lo, hi, _) in enumerate(RC_INVERTED_U_SR_BINS):
            if lo <= sr < hi:
                b_idx = k
                break
        if sr < RC_INVERTED_U_SR_BINS[0][1]:
            b_idx = 0
        bin_members.setdefault(b_idx, []).append(i)
        qual_w[i] = float(core_multiplier) if str(r.source_tier) in CORE_RC_TIERS else 1.0

    present = [(k, RC_INVERTED_U_SR_BINS[k][3]) for k in sorted(bin_members)]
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

    raw /= max(float(np.sum(raw)), 1e-12)
    cap_p = float(max_oversample_cap) / float(n)
    if cap_p < 1.0:
        # Iterative water-filling redistribution so no chart exceeds max_oversample_cap * (1/n)
        for _ in range(12):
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


def compute_chart_beat_lag_ms(chart: EvalChart, salience: AudioSalience) -> float | None:
    """Estimate parabolic-refined acoustic attack lag using on-beat rows (anti-aliasing fast 16th streams).

    Uses rows near integer beats (|beat - round(beat)| < 0.08, falling back to all rows if < 12)
    and evaluates argmax_d mean(salience(r_t + d)) over [-55..+55] ms in 5 ms steps.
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
    beats = chart.beat_grid.ms_to_beat(r_arr)
    on_beat = np.abs(beats - np.rint(beats)) < 0.08
    r_use = r_arr[on_beat] if int(np.sum(on_beat)) >= 12 else r_arr

    grid_d = np.arange(-55.0, 60.0, 5.0, dtype=np.float64)
    prof = np.array([float(np.mean(np.interp(r_use + d, t_ms, sal))) for d in grid_d], dtype=np.float64)
    if float(np.max(prof)) - float(np.min(prof)) <= 1e-9:
        return None
    bi = int(np.argmax(prof))
    lag = float(grid_d[bi])
    if 0 < bi < grid_d.size - 1:
        y_l, y_c, y_r = float(prof[bi - 1]), float(prof[bi]), float(prof[bi + 1])
        denom = y_l - 2.0 * y_c + y_r
        if denom < -1e-12:
            lag += float(np.clip(0.5 * (y_l - y_r) / denom, -0.5, 0.5)) * 5.0
    return lag


def compute_chart_offgrid_ratio(chart: EvalChart) -> float:
    """Fraction of valid notes > 0.04 beats from BOTH nearest 1/4-beat (16th) and 1/6-beat (triplet/24th)."""
    starts = np.asarray(chart.start_ms, dtype=np.float64)
    starts = starts[np.isfinite(starts) & (starts >= 0.0)]
    if starts.size == 0:
        return 1.0
    beats = chart.beat_grid.ms_to_beat(starts)
    d4 = np.abs(beats * 4.0 - np.rint(beats * 4.0)) / 4.0
    d6 = np.abs(beats * 6.0 - np.rint(beats * 6.0)) / 6.0
    return float(np.mean(np.minimum(d4, d6) > 0.04))


def compute_chart_audio_coverage(chart: EvalChart, salience: AudioSalience) -> float:
    """Fraction of active song audio span covered between [first_note_ms, last_note_ms]."""
    starts = np.asarray(chart.start_ms, dtype=np.float64)
    starts = starts[np.isfinite(starts) & (starts >= 0.0)]
    t_ms = np.asarray(salience.times_ms, dtype=np.float64)
    if starts.size < 2 or t_ms.size < 2:
        return 0.0
    act = np.asarray(salience.active_mask, dtype=bool)
    if act.size == t_ms.size and np.any(act):
        act_t = t_ms[act]
        span_ms = float(act_t[-1] - act_t[0])
    else:
        span_ms = float(t_ms[-1] - t_ms[0])
    if span_ms <= 1.0:
        return 1.0
    note_span = float(np.max(starts) - np.min(starts))
    return float(np.clip(note_span / span_ms, 0.0, 1.0))


def is_chart_sync_healthy(
    chart: EvalChart,
    salience: AudioSalience,
    *,
    ref_lag_ms: float | None = None,
    max_lag_err_ms: float = 20.0,
    max_offgrid_ratio: float = 0.50,
    min_coverage: float = 0.50,
) -> tuple[bool, float | None]:
    """Objective audio-sync & beatmap completeness check (zero tier cherry-picking; reusable in Wave 3).

    Rejects:
      1. Partial practice cuts / single-stage Dan slices embedded in multi-song audio (coverage < 0.50);
      2. Broken timing-point redlines detached from notes (offgrid_ratio > 0.50);
      3. Corrupt global audio offsets (|beat_lag - train_ref_lag_ms| > 20.0 ms when ref_lag_ms is provided).
    """
    cov = compute_chart_audio_coverage(chart, salience)
    if cov < float(min_coverage):
        return False, None
    offg = compute_chart_offgrid_ratio(chart)
    if offg > float(max_offgrid_ratio):
        return False, None
    lag = compute_chart_beat_lag_ms(chart, salience)
    if ref_lag_ms is not None and lag is not None:
        if abs(lag - float(ref_lag_ms)) > float(max_lag_err_ms):
            return False, lag
    return True, lag


def configure_off_c_temp(
    canonical_dir: Path | None = None,
    temp_dir: Path | None = None,
) -> Path | None:
    """Redirect TMP/TEMP/TMPDIR/tempfile.tempdir off C: on Windows or when explicitly requested."""
    target: Path | None = None
    if temp_dir is not None:
        target = Path(temp_dir)
    elif sys.platform.startswith("win") and canonical_dir is not None:
        target = Path(canonical_dir) / "_tmp"
    if target is None:
        return None
    target.mkdir(parents=True, exist_ok=True)
    target_str = str(target)
    os.environ["TMP"] = target_str
    os.environ["TEMP"] = target_str
    os.environ["TMPDIR"] = target_str
    tempfile.tempdir = target_str
    return target


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 over raw file bytes in 1 MB streaming chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def atomic_write_bytes(path: Path, data: bytes) -> Path:
    """Atomically write bytes via same-dir PID/TID temp file + os.replace."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.parent / f".{out_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        with open(tmp_path, "wb") as fh:
            fh.write(data)
        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return out_path


def atomic_write_text(path: Path, text: str) -> Path:
    """Atomically write UTF-8 text via same-dir PID/TID temp file + os.replace."""
    return atomic_write_bytes(path, text.encode("utf-8"))


def _atomic_savez_compressed(dest: Path, **arrays: Any) -> None:
    """Write compressed .npz via open(tmp, 'wb') handle so NumPy never appends '.npz' to tmp."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.parent / f".{dest.stem}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        with open(tmp_path, "wb") as fh:
            np.savez_compressed(fh, **arrays)
        try:
            os.replace(tmp_path, dest)
        except OSError:
            # Cleanly ignore benign concurrent writer race when destination already materialized
            if not dest.is_file():
                raise
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def load_structure_for_audio(
    structure_dir: Path | str | None,
    audio_sha256: str,
) -> StructureFeatures | None:
    """Load cached SongFormer StructureFeatures (.npz) for audio_sha256, returning None if unavailable."""
    if structure_dir is None:
        return None
    root = Path(structure_dir)
    sha = str(audio_sha256).strip().lower()
    if not sha:
        return None
    p_sharded = root / sha[:2] / f"{sha}.npz"
    if p_sharded.is_file():
        return StructureFeatures.load_npz(p_sharded)
    p_flat = root / f"{sha}.npz"
    if p_flat.is_file():
        return StructureFeatures.load_npz(p_flat)
    return None


class FeatureCache:
    """Shared read-through disk cache for AudioSalience and AudioSSMResult (.npz, versioned v4.0)."""

    def __init__(self, cache_dir: Path | None) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            (self.cache_dir / "salience").mkdir(parents=True, exist_ok=True)
            (self.cache_dir / "ssm").mkdir(parents=True, exist_ok=True)

    def _salience_path(self, audio_sha256: str) -> Path:
        assert self.cache_dir is not None
        return self.cache_dir / "salience" / f"{audio_sha256.lower()}.npz"

    def _ssm_path(self, audio_sha256: str, beat_grid_hash: str) -> Path:
        assert self.cache_dir is not None
        return self.cache_dir / "ssm" / f"{audio_sha256.lower()}_{beat_grid_hash}.npz"

    def load_salience(self, audio_sha256: str) -> AudioSalience | None:
        if self.cache_dir is None:
            return None
        path = self._salience_path(audio_sha256)
        if not path.is_file():
            return None
        try:
            with np.load(path, allow_pickle=False) as data:
                if "cache_version" not in data or str(data["cache_version"].item()) != CACHE_VERSION:
                    return None
                band_flux = np.asarray(data["band_flux"], dtype=np.float32)
                frame_rms_db = np.asarray(data["frame_rms_db"], dtype=np.float32)
                melody_pitch_hz = np.asarray(data["melody_pitch_hz"], dtype=np.float32)
                active_mask = np.asarray(data["active_mask"], dtype=bool)
                peak_times_ms = np.asarray(data["peak_times_ms"], dtype=np.float64)
                skeleton_times_ms = np.asarray(data["skeleton_times_ms"], dtype=np.float64)
                t_len = int(band_flux.shape[0])
                times_ms = np.arange(t_len, dtype=np.float64) * 10.0
                salience = (band_flux @ SALIENCE_BAND_WEIGHTS).astype(np.float32)
                return AudioSalience(
                    times_ms=times_ms,
                    band_flux=band_flux,
                    salience=salience,
                    frame_rms_db=frame_rms_db,
                    active_mask=active_mask,
                    peak_times_ms=peak_times_ms,
                    skeleton_times_ms=skeleton_times_ms,
                    melody_pitch_hz=melody_pitch_hz,
                    drums_rms_db_10hz=(
                        np.asarray(data["drums_rms_db_10hz"], dtype=np.float32)
                        if "drums_rms_db_10hz" in data
                        else None
                    ),
                    bass_rms_db_10hz=(
                        np.asarray(data["bass_rms_db_10hz"], dtype=np.float32)
                        if "bass_rms_db_10hz" in data
                        else None
                    ),
                )
        except Exception:
            return None

    def save_salience(self, audio_sha256: str, sal: AudioSalience) -> None:
        if self.cache_dir is None:
            return
        payload: dict[str, np.ndarray] = {
            "cache_version": np.asarray(CACHE_VERSION),
            "band_flux": np.asarray(sal.band_flux, dtype=np.float32),
            "frame_rms_db": np.asarray(sal.frame_rms_db, dtype=np.float16),
            "melody_pitch_hz": np.asarray(sal.melody_pitch_hz, dtype=np.float16),
            "active_mask": np.asarray(sal.active_mask, dtype=bool),
            "peak_times_ms": np.asarray(sal.peak_times_ms, dtype=np.float64),
            "skeleton_times_ms": np.asarray(sal.skeleton_times_ms, dtype=np.float64),
        }
        if sal.drums_rms_db_10hz is not None and sal.drums_rms_db_10hz.size > 0:
            payload["drums_rms_db_10hz"] = np.asarray(sal.drums_rms_db_10hz, dtype=np.float16)
        if sal.bass_rms_db_10hz is not None and sal.bass_rms_db_10hz.size > 0:
            payload["bass_rms_db_10hz"] = np.asarray(sal.bass_rms_db_10hz, dtype=np.float16)
        _atomic_savez_compressed(self._salience_path(audio_sha256), **payload)

    def load_ssm(self, audio_sha256: str, beat_grid_hash: str) -> AudioSSMResult | None:
        if self.cache_dir is None:
            return None
        path = self._ssm_path(audio_sha256, beat_grid_hash)
        if not path.is_file():
            return None
        try:
            with np.load(path, allow_pickle=False) as data:
                if "cache_version" not in data or str(data["cache_version"].item()) != CACHE_VERSION:
                    return None
                return AudioSSMResult(
                    matched_prior_bar=np.asarray(data["matched_prior_bar"], dtype=np.int32),
                    matched_prior_sim=np.asarray(data["matched_prior_sim"], dtype=np.float32),
                    adjacent_bar_sim=np.asarray(data["adjacent_bar_sim"], dtype=np.float32),
                    novelty=np.asarray(data["novelty"], dtype=np.float32),
                )
        except Exception:
            return None

    def save_ssm(self, audio_sha256: str, beat_grid_hash: str, ssm: AudioSSMResult) -> None:
        if self.cache_dir is None:
            return
        _atomic_savez_compressed(
            self._ssm_path(audio_sha256, beat_grid_hash),
            cache_version=np.asarray(CACHE_VERSION),
            matched_prior_bar=np.asarray(ssm.matched_prior_bar, dtype=np.int32),
            matched_prior_sim=np.asarray(ssm.matched_prior_sim, dtype=np.float16),
            adjacent_bar_sim=np.asarray(ssm.adjacent_bar_sim, dtype=np.float16),
            novelty=np.asarray(ssm.novelty, dtype=np.float16),
        )

    def get_or_compute(
        self,
        audio_sha256: str,
        beat_grid: BeatGrid,
        audio_loader: AudioLoader | None,
        *,
        sample_rate: int = 48000,
        waveform: np.ndarray | None = None,
        spectral: SharedSpectralFeatures | None = None,
        need_stems: bool = False,
        structure: StructureFeatures | None = None,
    ) -> tuple[AudioSalience, AudioSSMResult]:
        """Load cached AudioSalience & AudioSSMResult, computing SharedSpectralFeatures at most once on miss."""
        sha = audio_sha256.lower()
        grid_hash = beat_grid.base_beat_grid_hash()
        ssm_key = f"{grid_hash}_sf" if structure is not None else grid_hash
        sal = self.load_salience(sha)
        ssm = self.load_ssm(sha, ssm_key)
        if sal is not None and need_stems and sal.drums_rms_db_10hz is None:
            wav5 = None
            if waveform is not None and np.asarray(waveform).ndim == 2 and np.asarray(waveform).shape[0] >= 3:
                wav5 = np.asarray(waveform, dtype=np.float32)
            elif audio_loader is not None and getattr(audio_loader, "demucs_dir", None) is not None:
                try:
                    wav5 = audio_loader.load_5ch_48k(sha)
                except Exception:
                    wav5 = None
            if wav5 is not None:
                sal = attach_stem_envelopes_to_salience(sal, wav5[1], wav5[2], sample_rate=sample_rate)
                self.save_salience(sha, sal)
        if sal is not None and ssm is not None:
            return sal, ssm

        spec = spectral
        wav = waveform
        wav5_for_stems: np.ndarray | None = None
        if wav is not None and np.asarray(wav).ndim == 2 and np.asarray(wav).shape[0] >= 3:
            wav5_for_stems = np.asarray(wav, dtype=np.float32)
            wav = wav5_for_stems[0]
        if spec is None:
            if wav is None:
                if audio_loader is None:
                    raise RuntimeError(f"Cache miss for {sha}/{ssm_key} and no audio_loader provided")
                if need_stems and getattr(audio_loader, "demucs_dir", None) is not None:
                    try:
                        wav5_for_stems = audio_loader.load_5ch_48k(sha)
                        wav = wav5_for_stems[0]
                    except Exception:
                        wav = audio_loader.load_mono_48k(sha)
                else:
                    wav = audio_loader.load_mono_48k(sha)
            spec = extract_shared_100hz_features(wav, sample_rate=sample_rate)

        if sal is None:
            sal = compute_audio_salience(None, sample_rate=sample_rate, spectral=spec)
            if wav5_for_stems is not None:
                sal = attach_stem_envelopes_to_salience(
                    sal, wav5_for_stems[1], wav5_for_stems[2], sample_rate=sample_rate
                )
            self.save_salience(sha, sal)
        if ssm is None:
            ssm = compute_audio_ssm(
                wav, beat_grid, sample_rate=sample_rate, spectral=spec, structure=structure
            )
            self.save_ssm(sha, ssm_key, ssm)
        return sal, ssm


@dataclass(frozen=True)
class CorpusChartMetaRow:
    """Merged charts + sidecar (+ optional audio_sidecar) metadata row for Wave-2 offline CLIs."""

    chart_id: str
    audio_sha256: str
    cluster_id: str
    split: str
    source_tier: str
    note_count: int
    duration_sec: float
    audio_filename: str
    has_nontrivial_hitsounds: bool
    chart_mode_v4: str
    is_vibro_spam: bool
    sunny_sr: float
    dan_tier: str | None
    tags: tuple[str, ...]
    pr_corr: float | None = None
    is_pitch_relevant: bool = False
    style_major: str | None = None
    style_subtype: str | None = None
    style_tech: bool = False

    @property
    def rc_ln_mode(self) -> Literal["deco_ln_only", "pure_rice"]:
        return "pure_rice" if self.chart_mode_v4 == "PURE_RC" else "deco_ln_only"

    @property
    def merged_style_tags(self) -> tuple[str, ...]:
        if self.is_pitch_relevant and "pitch_relevant" not in self.tags:
            return tuple((*self.tags, "pitch_relevant"))
        return self.tags

    @property
    def hierarchical_style_tokens(self) -> tuple[str, ...]:
        out: list[str] = []
        if self.style_major is not None:
            out.append(f"major:{self.style_major}")
        if self.style_subtype is not None:
            out.append(f"sub:{self.style_subtype}")
        if self.style_tech:
            out.append("style:tech")
        return tuple(out)


def resolve_sidecar_path(
    canonical_dir: Path | str,
    sidecar_filename: str | None = None,
) -> Path:
    """Resolve canonical sidecar parquet path with automatic v4.4 -> v4.3 fallback when sidecar_v4_4 is absent."""
    cdir = Path(canonical_dir)
    if sidecar_filename is not None:
        cand = cdir / sidecar_filename
        if cand.is_file():
            return cand
        if sidecar_filename == "sidecar_v4_4.parquet":
            fallback = cdir / "sidecar_v4_3.parquet"
            if fallback.is_file():
                return fallback
        return cand
    return cdir / "sidecar_v4.parquet"


def load_corpus_metadata(
    canonical_dir: Path,
    *,
    splits: Sequence[str] | None = None,
    require_audio_sidecar: bool = False,
    rc_only: bool = True,
    sidecar_filename: str | None = None,
) -> list[CorpusChartMetaRow]:
    """Load merged charts.parquet + sidecar_v4[_3|_4].parquet (+ optional audio_sidecar_v4.parquet)."""
    cdir = Path(canonical_dir)
    charts_path = cdir / "charts.parquet"
    sidecar_path = resolve_sidecar_path(cdir, sidecar_filename)
    audio_sidecar_path = cdir / "audio_sidecar_v4.parquet"

    if not charts_path.is_file():
        raise FileNotFoundError(f"Missing charts.parquet: {charts_path}")
    if not sidecar_path.is_file():
        raise FileNotFoundError(f"Missing sidecar parquet: {sidecar_path}")
    if require_audio_sidecar and not audio_sidecar_path.is_file():
        raise FileNotFoundError(
            f"Missing audio_sidecar_v4.parquet: {audio_sidecar_path}. "
            "Run `python -m liquid_mania.v4.eval.build_audio_sidecar` first."
        )

    split_set = set(splits) if splits is not None else None
    sc_schema_names = set(pq.read_schema(sidecar_path).names)
    has_v43_cols = {"style_major", "style_subtype", "style_tech"}.issubset(sc_schema_names)
    sc_cols = ["chart_id", "sunny_sr", "dan_tier", "is_vibro_spam", "chart_mode_v4", "tags"]
    if has_v43_cols:
        sc_cols.extend(["style_major", "style_subtype", "style_tech"])
    sc_tbl = pq.read_table(sidecar_path, columns=sc_cols)
    sc_map: dict[str, tuple[float, str | None, bool, str, tuple[str, ...], str | None, str | None, bool]] = {}
    maj_col = sc_tbl["style_major"].to_pylist() if has_v43_cols else [None] * sc_tbl.num_rows
    sub_col = sc_tbl["style_subtype"].to_pylist() if has_v43_cols else [None] * sc_tbl.num_rows
    tech_col = sc_tbl["style_tech"].to_pylist() if has_v43_cols else [False] * sc_tbl.num_rows
    for cid, sr, dan, vibro, mode, tags, smaj, ssub, stech in zip(
        sc_tbl["chart_id"].to_pylist(),
        sc_tbl["sunny_sr"].to_pylist(),
        sc_tbl["dan_tier"].to_pylist(),
        sc_tbl["is_vibro_spam"].to_pylist(),
        sc_tbl["chart_mode_v4"].to_pylist(),
        sc_tbl["tags"].to_pylist(),
        maj_col,
        sub_col,
        tech_col,
    ):
        sc_map[str(cid)] = (
            float(sr),
            str(dan) if dan is not None else None,
            bool(vibro),
            str(mode),
            tuple(str(t) for t in (tags or ())),
            str(smaj) if smaj is not None else None,
            str(ssub) if ssub is not None else None,
            bool(stech),
        )

    audio_sc_map: dict[str, tuple[float, bool]] = {}
    if audio_sidecar_path.is_file():
        asc_tbl = pq.read_table(
            audio_sidecar_path,
            columns=["chart_id", "pr_corr", "is_pitch_relevant"],
        )
        for cid, pr_c, is_pr in zip(
            asc_tbl["chart_id"].to_pylist(),
            asc_tbl["pr_corr"].to_pylist(),
            asc_tbl["is_pitch_relevant"].to_pylist(),
        ):
            audio_sc_map[str(cid)] = (float(pr_c), bool(is_pr))

    ch_tbl = pq.read_table(
        charts_path,
        columns=[
            "chart_id",
            "audio_sha256",
            "cluster_id",
            "split",
            "source_tier",
            "note_count",
            "duration_sec",
            "audio_filename",
            "has_nontrivial_hitsounds",
        ],
    )
    rows: list[CorpusChartMetaRow] = []
    for cid, sha, cl, sp, tier, nc, dur, afn, hs in zip(
        ch_tbl["chart_id"].to_pylist(),
        ch_tbl["audio_sha256"].to_pylist(),
        ch_tbl["cluster_id"].to_pylist(),
        ch_tbl["split"].to_pylist(),
        ch_tbl["source_tier"].to_pylist(),
        ch_tbl["note_count"].to_pylist(),
        ch_tbl["duration_sec"].to_pylist(),
        ch_tbl["audio_filename"].to_pylist(),
        ch_tbl["has_nontrivial_hitsounds"].to_pylist(),
    ):
        sp_s = str(sp)
        if split_set is not None and sp_s not in split_set:
            continue
        cid_s = str(cid)
        sc_entry = sc_map.get(cid_s)
        if sc_entry is None:
            continue
        sr, dan, vibro, mode, tags, smaj, ssub, stech = sc_entry
        tier_s = str(tier)
        nc_i = int(nc)
        if rc_only and not is_eligible_rc_row(
            source_tier=tier_s,
            chart_mode_v4=mode,
            is_vibro_spam=vibro,
            note_count=nc_i,
            sunny_sr=sr,
            dan_tier=dan,
        ):
            continue
        pr_info = audio_sc_map.get(cid_s)
        if require_audio_sidecar and pr_info is None:
            raise RuntimeError(
                f"Chart {cid_s!r} (split={sp_s!r}) is missing from {audio_sidecar_path}. "
                "Re-run `python -m liquid_mania.v4.eval.build_audio_sidecar` covering all required splits."
            )
        rows.append(
            CorpusChartMetaRow(
                chart_id=cid_s,
                audio_sha256=str(sha).lower(),
                cluster_id=str(cl),
                split=sp_s,
                source_tier=tier_s,
                note_count=nc_i,
                duration_sec=float(dur),
                audio_filename=str(afn),
                has_nontrivial_hitsounds=bool(hs),
                chart_mode_v4=mode,
                is_vibro_spam=vibro,
                sunny_sr=sr,
                dan_tier=dan,
                tags=tags,
                pr_corr=pr_info[0] if pr_info is not None else None,
                is_pitch_relevant=pr_info[1] if pr_info is not None else False,
                style_major=smaj,
                style_subtype=ssub,
                style_tech=stech,
            )
        )
    return rows


def load_beat_grids_for_charts(
    canonical_dir: Path,
    chart_ids: set[str],
) -> dict[str, BeatGrid]:
    """Load BeatGrid per chart_id via predicate-pushdown query on timing_points.parquet."""
    if not chart_ids:
        return {}
    tp_path = Path(canonical_dir) / "timing_points.parquet"
    if not tp_path.is_file():
        raise FileNotFoundError(f"Missing timing_points.parquet: {tp_path}")

    id_list = sorted(chart_ids)
    by_chart: dict[str, list[dict[str, Any]]] = {}
    batch_sz = 1000
    for i in range(0, len(id_list), batch_sz):
        sub = id_list[i : i + batch_sz]
        tbl = pq.read_table(
            tp_path,
            columns=["chart_id", "tp_order", "time_ms", "beat_length_ms", "meter", "uninherited"],
            filters=[("chart_id", "in", sub), ("uninherited", "=", True)],
        )
        for cid, order, t_ms, bl_ms, meter, uninh in zip(
            tbl["chart_id"].to_pylist(),
            tbl["tp_order"].to_pylist(),
            tbl["time_ms"].to_pylist(),
            tbl["beat_length_ms"].to_pylist(),
            tbl["meter"].to_pylist(),
            tbl["uninherited"].to_pylist(),
        ):
            by_chart.setdefault(str(cid), []).append(
                {
                    "tp_order": int(order),
                    "time_ms": float(t_ms),
                    "beat_length_ms": float(bl_ms),
                    "meter": int(meter),
                    "uninherited": bool(uninh),
                }
            )

    grids: dict[str, BeatGrid] = {}
    for cid, tp_rows in by_chart.items():
        try:
            grids[cid] = BeatGrid.from_timing_points(tp_rows)
        except ValueError:
            continue
    return grids


def load_eval_charts(
    canonical_dir: Path,
    meta_rows: Sequence[CorpusChartMetaRow],
    *,
    grids: Mapping[str, BeatGrid] | None = None,
) -> dict[str, EvalChart]:
    """Load EvalChart instances for the requested metadata rows from events_{split}.parquet."""
    if not meta_rows:
        return {}
    cdir = Path(canonical_dir)
    needed_ids = {r.chart_id for r in meta_rows}
    grid_map = dict(grids) if grids is not None else load_beat_grids_for_charts(cdir, needed_ids)

    by_split: dict[str, list[CorpusChartMetaRow]] = {}
    for r in meta_rows:
        if r.chart_id in grid_map:
            by_split.setdefault(r.split, []).append(r)

    charts_out: dict[str, EvalChart] = {}
    cols = ["chart_id", "start_time_ms", "end_time_ms", "lane", "is_ln", "hitsound", "volume"]
    for split, s_rows in by_split.items():
        ev_path = cdir / f"events_{split}.parquet"
        if not ev_path.is_file():
            raise FileNotFoundError(f"Missing {ev_path}")
        meta_by_id = {r.chart_id: r for r in s_rows}
        id_list = sorted(meta_by_id.keys())
        ev_acc: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {}
        for i in range(0, len(id_list), 500):
            sub = id_list[i : i + 500]
            tbl = pq.read_table(ev_path, columns=cols, filters=[("chart_id", "in", sub)])
            if tbl.num_rows == 0:
                continue
            cids = tbl["chart_id"].to_pylist()
            s_arr = tbl["start_time_ms"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
            e_arr = tbl["end_time_ms"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
            l_arr = tbl["lane"].to_numpy(zero_copy_only=False).astype(np.uint8, copy=False)
            ln_arr = tbl["is_ln"].to_numpy(zero_copy_only=False).astype(bool, copy=False)
            hs_arr = tbl["hitsound"].to_numpy(zero_copy_only=False).astype(np.uint8, copy=False)
            v_arr = tbl["volume"].to_numpy(zero_copy_only=False).astype(np.uint8, copy=False)

            # Group contiguous runs by chart_id (events_{split}.parquet is globally sorted by chart_id!)
            run_start = 0
            n_rows = len(cids)
            while run_start < n_rows:
                cur = str(cids[run_start])
                run_end = run_start + 1
                while run_end < n_rows and cids[run_end] == cur:
                    run_end += 1
                ev_acc.setdefault(cur, []).append(
                    (
                        s_arr[run_start:run_end],
                        e_arr[run_start:run_end],
                        l_arr[run_start:run_end],
                        ln_arr[run_start:run_end],
                        hs_arr[run_start:run_end],
                        v_arr[run_start:run_end],
                    )
                )
                run_start = run_end

        for cid, meta in meta_by_id.items():
            chunks = ev_acc.get(cid)
            if not chunks:
                s_v = np.zeros(0, dtype=np.float64)
                e_v = np.zeros(0, dtype=np.float64)
                l_v = np.zeros(0, dtype=np.uint8)
                ln_v = np.zeros(0, dtype=bool)
                hs_v = np.zeros(0, dtype=np.uint8)
                v_v = np.zeros(0, dtype=np.uint8)
            else:
                if len(chunks) == 1:
                    s_v, e_v, l_v, ln_v, hs_v, v_v = chunks[0]
                    s_v = s_v.copy()
                    e_v = e_v.copy()
                    l_v = l_v.copy()
                    ln_v = ln_v.copy()
                    hs_v = hs_v.copy()
                    v_v = v_v.copy()
                else:
                    s_v = np.concatenate([c[0] for c in chunks])
                    e_v = np.concatenate([c[1] for c in chunks])
                    l_v = np.concatenate([c[2] for c in chunks])
                    ln_v = np.concatenate([c[3] for c in chunks])
                    hs_v = np.concatenate([c[4] for c in chunks])
                    v_v = np.concatenate([c[5] for c in chunks])
                order = np.lexsort((e_v, l_v, s_v))
                s_v = s_v[order]
                e_v = np.maximum(e_v[order], s_v)
                l_v = l_v[order]
                ln_v = ln_v[order]
                hs_v = hs_v[order]
                v_v = v_v[order]

            charts_out[cid] = EvalChart(
                start_ms=s_v,
                end_ms=e_v,
                lane=l_v,
                is_ln=ln_v,
                hitsound=hs_v,
                volume=v_v,
                beat_grid=grid_map[cid],
                rc_ln_mode=meta.rc_ln_mode,
                is_generated_v4_rc=False,
                dan_tier=meta.dan_tier,
                target_sunny_sr=meta.sunny_sr,
                style_tags=meta.merged_style_tags,
                has_nontrivial_hitsounds=meta.has_nontrivial_hitsounds,
                style_major=meta.style_major,
                style_subtype=meta.style_subtype,
                style_tech=meta.style_tech,
            )
    return charts_out


def load_raw_mma_map(
    canonical_dir: Path,
    *,
    chart_ids: set[str] | None = None,
    filename: str = "mma_raw_v4.parquet",
) -> dict[str, dict[str, Any]]:
    """Load optional per-chart MMA core_6d/subtype_20d/etterna_8d dicts from mma_raw_v4.parquet.

    Returns an empty dict cleanly if the parquet file does not exist (e.g., synthetic fixtures).
    """
    import json as _json

    p = Path(canonical_dir) / filename
    if not p.is_file():
        return {}
    tbl = pq.read_table(
        p,
        columns=["chart_id", "mma_ok", "core_6d_json", "subtype_20d_json", "etterna_8d_json"],
    )
    out: dict[str, dict[str, Any]] = {}
    for row in tbl.to_pylist():
        cid = str(row.get("chart_id") or "")
        if not cid or (chart_ids is not None and cid not in chart_ids):
            continue
        if not bool(row.get("mma_ok", False)):
            continue
        rec: dict[str, Any] = {}
        for col, key in (
            ("core_6d_json", "core_6d"),
            ("subtype_20d_json", "subtype_20d"),
            ("etterna_8d_json", "etterna_8d"),
        ):
            raw = row.get(col)
            if isinstance(raw, str) and raw.strip():
                try:
                    parsed = _json.loads(raw)
                    if isinstance(parsed, dict):
                        rec[key] = parsed
                except _json.JSONDecodeError:
                    pass
        if rec:
            out[cid] = rec
    return out
