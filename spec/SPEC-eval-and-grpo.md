# Spec: Evaluation & GRPO v4 (`eval-and-grpo`) — V4

> **Capability Map ID**: `eval-and-grpo`  
> **Depends On**: `canonical-dataset`, `timing-engine` (Wave 2)  
> **Consumers**: `liquid-v4-model`, `studio-inference`

---

## 1. Objective

Design and **empirically validate on real human 4K charts from `F:\osufile`** an anti-reward-hacking evaluation suite, shared Wave-2 Audio Self-Similarity primitive (`v4/audio_ssm.py`), Keysound-Only audition renderer (`v4/eval/keysound_render.py`), Wave-2 audio-sidecar builder (`v4/eval/build_audio_sidecar.py`), and on-demand GRPO v4 reward engine measuring:
1. **Keysound-Only Song Recognizability** ("if you mute the song and listen only to keysounds, can you recognize the track?");
2. **Sectional Form & Layer Consistency** (coherent phrasing, chorus-to-chorus recall, no mid-phrase instrument flip-flopping);
3. **4K Tech & Mapping Craft** grounded in 度受行人's 19-article 4K curriculum (subtraction/留白, forced flow, anchor discipline, snap stability, Pitch Relevance, anti-wrist-degeneration);
4. **Difficulty Accuracy via Sunny SR / Dan Tier only** — **NPS is permanently removed** as an input target or optimization reward.

**Ironclad Engineering Rule (User-Mandated Gate)**:
> **NO metric, threshold, or GRPO reward in this module may unlock Phase-5 GRPO training of `liquid-v4-model` until `eval_real_chart_gate.json["gate_passed"] == True` is empirically verified out-of-sample on REAL human charts from `F:\osufile` (`val` split; thresholds calibrated strictly on `train`, keeping `benchmark_holdout` sealed!) vs archived v3 failures and controlled corruptions.**

---

## 2. Tech Stack & Reuse Boundaries

- Python `>=3.10`, PyTorch `>=2.2.0`, NumPy, SciPy (`>=1.11`), `pyarrow` (`>=15.0`), `pyyaml` (`>=6.0`, already in `pyproject.toml:17`) — all core deps already declared in Wave 1! WAV I/O uses Python stdlib `wave` (zero `soundfile` dependency); ROC-AUC uses pure NumPy/SciPy Mann–Whitney U rank-sum (zero `scikit-learn`); zero `ncps` / `beat_this` / `v4.model` imports.
- **Official `osu!mania SR` (Optional Only)**: **`tools/mma_bridge/analyze_batch.mjs` is NOT used here**. `osu_mania_sr: float | None` is computed **strictly when `osu_text is not None`** and optional `eval = ["rosu-pp-py>=3.0.0"]` extra is installed (probed via `is_rosu_pp_available() -> bool` in `v4/eval/diagnostics.py`, re-exported by `v4/eval/__init__.py`; calls `rosu_pp_py.Beatmap(content=osu_text)` → `rosu_pp_py.Difficulty().calculate(bm).stars`), cleanly returning `None` otherwise (decoupling `diagnostics.py` from `osu_lossless` dummy `.osu` serialization, zero Node.js runtime dependency!).
- **Read-Only Codebase Reuse**:
  - `src/liquid_mania/protocol/sunny_rebirth.py`: **`analyze_sunny_rebirth(notes, keycount=4, od=8.0, speed_rate=1.0, with_interlude=False)`** (NOTE: NOT `analyze_beatmap_sunny`, which takes a `ManiaBeatmap` and rejects `od=`; pinned `od=8.0` + shared Wave-1 `osu_lossless.sanitize_notes_for_sunny(...)` guarantees 100% parity with `sidecar_v4.parquet`!).
  - Wave-1 `v4/dataset/audio_loader.py` (`AudioLoader`), `v4/dataset/osu_lossless.py` (`parse_osu_lossless`, `sanitize_notes_for_sunny`, `compute_has_nontrivial_hitsounds`), `v4/dataset/schema.py` (`DAN_TIERS`, `STYLE_TAGS`, `SOURCE_TIER_PRIORITY`), and Wave-1 `v4/timing/` (`BeatGrid`, `FLUX_BANDS_HZ`, `compute_4band_log_features_from_power`).
  - Standalone v4 craft diagnostics (`v4/eval/diagnostics.py`) & self-contained v4 synthetic `48 kHz` audio+chart test fixtures (`tests/v4/test_eval_and_grpo.py`) — never importing legacy `scripts/eval_playability.py` or `tests/test_eval_corruption_sanity.py` (which couple to `grpo_v3` and lack `48 kHz` waveforms).

---

## 3. Shared Wave-2 Audio-SSM & Chunked Spectral Contract (`src/liquid_mania/v4/audio_ssm.py`)

Owned by Wave 2 and imported **read-only** by Wave 3 (`liquid-v4-model`) with zero `v4/eval/` RL dependency:

```python
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from liquid_mania.v4.timing.interface import BeatGrid

@dataclass(frozen=True)
class SharedSpectralFeatures:
    """Single chunked (10 s blocks, < 80 MB RAM, center=True) 100 Hz waveform pass with dual-resolution STFTs
    (win=2048 for sharp flux + win=4096/n_fft=8192 for chroma/pitch/mel) shared by compute_audio_ssm() AND compute_audio_salience()!"""
    duration_ms: float          # exact waveform duration in ms (enables waveform=None cached compute_audio_ssm!)
    times_ms: np.ndarray        # (T,) float64 at 100 Hz (t_n = n * 10.0 ms)
    mel_64: np.ndarray          # (T, 64) float32 log1p(power_8192_mel / 1e-5)
    chroma_24: np.ndarray       # (T, 24) float32 L2-normalized semitone chroma
    band_flux_4: np.ndarray     # (T, 4) float32 RMS-normalized Parseval 4-band log-flux over FLUX_BANDS_HZ (exact (T,) & 0.0 ms alignment!)
    melody_pitch_hz: np.ndarray # (T,) float32 FFT-bin power-weighted centroid over C4-B6 (65.0 Hz silence floor)
    frame_rms_db: np.ndarray    # (T,) float32 raw 20 * log10(max(raw_rms_2048, 1e-6)) (-120.0 dBFS silence floor)

@dataclass(frozen=True)
class AudioSSMResult:
    matched_prior_bar: np.ndarray  # (n_bars,) int32, -1 sentinel if no prior bar matches
    matched_prior_sim: np.ndarray  # (n_bars,) float32 in [0.0, 1.0] (0.0 when matched_prior_bar == -1)
    adjacent_bar_sim: np.ndarray   # (n_bars,) float32 in [0.0, 1.0] (clamped S[b, b-1]; 0.0 at b==0)
    novelty: np.ndarray            # (n_bars,) float32 >= 0.0 (unit-std normalized checkerboard novelty)

def build_semitone_filterbank(
    sample_rate: int = 48000,
    n_fft: int = 8192,
    n_chroma_bands: int = 24,
) -> np.ndarray:
    """Returns (n_fft // 2 + 1, 24) float32 triangular semitone filterbank covering MIDI 36..95.
    Each of the 60 semitone triangles is unit-sum normalized BEFORE octave averaging
    (bands 0..11 = mean of 2 octaves C2..B3; bands 12..23 = mean of 3 octaves C4..B6) so
    low/high registers and low/high octaves have strictly equal gain."""

def extract_shared_100hz_features(
    waveform: np.ndarray,
    sample_rate: int = 48000,
) -> SharedSpectralFeatures: ...

def compute_audio_ssm(
    waveform: np.ndarray | None,
    beat_grid: BeatGrid,
    sample_rate: int = 48000,
    *,
    spectral: SharedSpectralFeatures | None = None,
) -> AudioSSMResult: ...  # Raises ValueError if both waveform and spectral are None!
```

**Exact `compute_audio_ssm` Algorithm (Zero Repeating-Bar Collapse, Zero Positive-Cone Compression, Exact 50/50 Balance)**:
1. **Single Chunked Dual-Resolution 100 Hz Pass (`extract_shared_100hz_features`)**: Computes `10 s` overlapped chunks (`< 80 MB` peak RAM, `hop = round(0.010 * sr)`, `T = 1 + len(waveform) // hop`, `center=True` via `np.pad(..., mode="reflect")` so `t_n = n * 10.0 ms`), recording exact `duration_ms = len(waveform) / sample_rate * 1000.0` and raw **`frame_rms_db = 20.0 * log10(max(raw_rms_2048, 1e-6))`** (`-120 dBFS` floor) FIRST, then RMS-normalizing a working copy of the waveform to `-14 dBFS` (with `+24 dB` gain cap, `0` gain when `global_rms < 1e-6`) before **BOTH** STFTs (`win=2048` and `win=4096/n_fft=8192`) so `band_flux_4`, `chroma_24`, `mel_64`, and `melody_pitch_hz` are 100% loudness-invariant across quiet and loud masters (only `frame_rms_db` stays raw!):
   - **`band_flux_4`** (`(T, 4) float32`): derived from `win=2048, n_fft=2048` coherent-gain Hann power `|rfft(norm_frame * hann)|^2 / (sum(hann) ** 2)` via Wave-1 `v4/timing/flux.py:compute_4band_log_features_from_power` (Parseval-equivalent band sum `E_b = (4.0/3.0) * sum P`, carrying `prev_log_energy` across `10 s` chunks — eliminating `1000×` band-scale collapse AND guaranteeing exact `(T, 4)` shape & `0.0 ms` alignment!);
   - **`chroma_24`**, **`mel_64`**, & **`melody_pitch_hz`** from `win=4096` Hann zero-padded to `n_fft=8192` coherent-gain power `power_8192 = |rfft(norm_frame_4096 * hann_4096, n=8192)|^2 / (sum(hann_4096) ** 2)`: `24`-band chroma via `build_semitone_filterbank(sr, 8192, 24)` (`log1p(power / 1e-5)` + L2 norm `clamp_min(1e-6)`), `64`-band Slaney-scale (linear below `1 kHz`, logarithmic above `1 kHz`, unit-sum triangles) log-mel (`f_min=30 Hz, f_max=min(18000.0, sr/2.0)`, `log1p(power / 1e-5)`), and `melody_pitch_hz` FFT-bin power-weighted centroid over `C4–B6` filterbank support `w_f = fb_24[:, 12:24].sum(axis=1)` (`65.0 Hz` floor when high-register power `< 1e-8`).
2. **Bar Count & Boxcar Sub-Bar Pooling (`waveform=None` Safe!)**: `duration_ms = spectral.duration_ms`; `n_bars = beat_grid.num_bars(duration_ms)`. Check silence via `peak < 1e-6` if `waveform is not None`, else `spectral.frame_rms_db.size == 0 or float(np.max(spectral.frame_rms_db)) <= -119.9`; if `n_bars == 0` or silent, return zero arrays (`matched_prior_bar = -1`). For each bar `b`, clip `t_start_c = max(0.0, min(t_start, duration_ms))` and `t_end_c = max(t_start_c, min(t_end, duration_ms))` from `beat_grid.bar_bounds_ms(b)` and compute 8 tempo-aligned sub-bar vectors via **boxcar mean pooling** of all `100 Hz` frames inside each `1/8`-bar sub-interval `[t_j, t_{j+1})` (falling back to linear interpolation at the sub-interval midpoint ONLY when a sub-interval contains `0` frames, e.g., `< 80 ms` redline bars — capturing every beat/half-beat drum transient with zero empty-bin `NaN`!).
3. **Feature-Axis-Centered Group-Balanced Bar Vectors (NO Cross-Bar Mean Subtraction AND NO Positive-Cone Compression!)**: Before flattening each bar's `(8, 64)` mel and `(8, 24)` chroma patches, subtract the **per-frame (within-bar) feature-axis mean** (`mel_c = mel - mean_f(mel)`, `chroma_c = chroma - mean_f(chroma)`), then flatten (`512`-d mel, `192`-d chroma), **L2-normalize mel and chroma independently per bar** (`clamp_min(1e-6)`), and scale each by **`1 / sqrt(2)`** (`V_b = [mel_l2 / sqrt(2), chroma_l2 / sqrt(2)]`, unit L2 norm!).
4. **Cosine Similarity & Adjacent-Bar Similarity**: `S = np.clip(V @ V.T, 0.0, 1.0)`. Set `adjacent_bar_sim[0] = 0.0`, `adjacent_bar_sim[b] = S[b, b - 1]` for `b >= 1`.
5. **Even `8 × 8` Barline-Aligned Checkerboard Novelty (Zero Early-Bar Double-Peak!)**: Compute barline-aligned novelty for each bar `b >= 1` (`novelty[0] = 0.0`) using an **even `8 × 8` zero-mean unit-L1 Gaussian checkerboard kernel** comparing past bars `[b-4 .. b-1]` against `[b .. b+3]` (`u, v ∈ {-3.5, -2.5, -1.5, -0.5, +0.5, +1.5, +2.5, +3.5}`, `K[u, v] = sign(u) * sign(v) * exp(-(u^2 + v^2) / (2 * 1.5^2))`, padded via `np.pad(S, 4, mode="edge")` safe for `n_bars == 1`), half-wave rectify `raw_pos = max(0.0, raw)`, and divide by **`max(std(raw_pos), 0.05)`** — peaking **uniquely on the first Drop bar `b_drop`** (never double-peaking on `b_drop - 1`!). An intervening novelty peak between `b'` and `b` exists iff **`max(novelty[b'+1 : b+1]) >= 1.5`**.
6. **Top-1 Prior Bar Match**: Compute **`tau_85 = float(np.clip(percentile(S[strict_lower_triangle (b' < b)], 85), 0.70, 0.90))`** (upper `0.90` cap prevents repetitive 4-chorus EDM songs from rejecting valid reprises!; if `n_bars < 5`, all `-1`). For each bar `b`, let `b_max = (b - 4) if (b >= 4 and intervening_novelty_peak(b - 4, b)) else (b - 8)`. Valid `b'` satisfy `0 <= b' <= b_max`, `S[b, b'] >= tau_85`, and boundary-guarded local maximum (`(b' == 0 or S[b, b'] >= S[b, b' - 1]) and (b' == b_max or S[b, b'] >= S[b, b' + 1])`). Pick `b'* = argmax S[b, b']` (earliest `b'` on exact tie; else `-1`, `matched_prior_sim[b] = 0.0`).

---

## 4. Strict 2-Layer Evaluation & GRPO v4 Architecture

Why v3 GRPO failed: it piled 18 competing SFT losses with a 12-term RL reward soup (`src/liquid_mania/training/grpo_v3.py`), triggering Goodhart's Law. **v4 enforces a hard firewall between offline diagnostics and RL training rewards:**

```mermaid
flowchart LR
    W["48 kHz Waveform"] --> SF["SharedSpectralFeatures (100 Hz)"]
    SF --> SSM["AudioSSMResult (Bar-Level)"]
    SF --> SAL["AudioSalience (Pure DSP)"]
    SSM --> DIAG["Layer A: OfflineDiagnostics (14 Core + 5 Advisory)"]
    SAL --> DIAG
    SSM --> CRIT["Layer B: CraftCriticV4 (R_craft)"]
    SAL --> CRIT
    DIAG --> VETO["Hard Vetoes + R_diff (Sunny SR)"]
    CRIT --> GRPO["GrpoRewardEngine (Startup Gate-Verified)"]
    VETO --> GRPO
```

### 4.1 Core Public Contracts (`src/liquid_mania/v4/eval/schema.py`)

```python
@dataclass(frozen=True)
class EvalChart:
    """Model-agnostic Wave-2 chart contract (zero Wave-3 imports!)."""
    start_ms: np.ndarray        # (M,) float64 sorted
    end_ms: np.ndarray          # (M,) float64 (>= start_ms)
    lane: np.ndarray            # (M,) uint8 in 0..3
    is_ln: np.ndarray           # (M,) bool
    hitsound: np.ndarray        # (M,) uint8 (raw .osu bitmask)
    volume: np.ndarray          # (M,) uint8 in 0..100
    beat_grid: BeatGrid
    rc_ln_mode: Literal["deco_ln_only", "pure_rice"] = "deco_ln_only"
    is_generated_v4_rc: bool = False  # True on model/GRPO rollouts (enables strict <0.95 beat veto_stub_ln)
    dan_tier: str | None = None
    target_sunny_sr: float | None = None
    style_tags: tuple[str, ...] = ()
    has_nontrivial_hitsounds: bool = False

    def to_sunny_notes(self) -> list:
        """Calls shared Wave-1 v4/dataset/osu_lossless.py:sanitize_notes_for_sunny(...) and maps each returned
        (s, e, lane, is_ln) tuple to ManiaNote(lane=lane, start_time_ms=s, end_time_ms=e, is_ln=is_ln)
        for analyze_sunny_rebirth(..., keycount=4, od=8.0, with_interlude=False) (100% parity with sidecar_v4.parquet!)."""

@dataclass(frozen=True)
class AudioSalience:
    times_ms: np.ndarray        # (T,) float64 at 100 Hz (t_n = n * 10.0 ms)
    band_flux: np.ndarray       # (T, 4) float32 P95-normalized flux over FLUX_BANDS_HZ
    salience: np.ndarray        # (T,) float32 weighted sum [0.35, 0.25, 0.25, 0.15] in [0, +inf)
    frame_rms_db: np.ndarray    # (T,) float32 raw loudness in dBFS (-120 dBFS floor; self-contained for cached diagnostics/sidecar!)
    active_mask: np.ndarray     # (T,) bool: frame_rms_db > max(P90(rms_db > -70) - 18.0, -50.0) (brickwall-safe!)
    peak_times_ms: np.ndarray   # (P,) float64 impulse-calibrated parabolic sub-frame local salience peaks
    skeleton_times_ms: np.ndarray  # (P_skel,) float64 top-25% salience peaks inside active_mask
    melody_pitch_hz: np.ndarray # (T,) float32 FFT-bin C4-B6 centroid (65.0 Hz floor)

@dataclass(frozen=True)
class OfflineDiagnostics:
    # --- Core Diagnostics (14 Wave 2–4 metrics: vetoes, Studio summary, GRPO kill-switch) ---
    prec_no_air: float               # [0, 1]
    recall_skeleton: float           # [0, 1]
    max_active_gap_beats: float      # >= 0.0 (interior [first_note_ms, last_note_ms] active hole — zero intro/outro P99 inflation!)
    boundary_uncovered_beats: float  # >= 0.0 (max active intro/outro gap outside [first_note_ms, last_note_ms])
    accent_corr: float               # [-1, 1] (0.0 fallback on constant/empty)
    layer_consistency: float         # [0, 1] = 1.0 - mean_p(H_unigram(B_p) / log(4))
    section_consistency: float       # [0, 1] (0.5 neutral fallback if 0 prior bars matched)
    section_contrast: float          # [0, 1]
    sunny_sr: float                  # pinned od=8.0 via analyze_sunny_rebirth(..., with_interlude=False)
    osu_mania_sr: float | None       # computed strictly when osu_text is not None and is_rosu_pp_available(); else None
    note_count: int
    ln_count: int
    stub_ln_count: int               # LNs with dur_beats < 0.95 (integer-ms rounding tolerant)
    mechanical_loop_bars: int        # max consecutive identical 1-bar pattern run over non-identical audio (adjacent_bar_sim < 0.80)
    # --- Advisory Craft Diagnostics (5 offline 度受行人 4K curriculum metrics; zero direct RL reward coupling) ---
    anchor_excess_ratio: float       # [0, 1]
    illegal_snap_flip_rate: float    # [0, 1]
    pr_corr: float                   # [-1, 1] (0.0 fallback on empty/flat)
    minijack_spacing_ok: float       # [0, 1] (1.0 fallback when 0 minijacks)
    wrist_degen_ratio: float         # [0, 1]

@dataclass(frozen=True)
class CalibrationConfig:
    calibration_split: Literal["train"]
    active_hole_p99_beats: float
    boundary_uncovered_p99_beats: float  # train P99 boundary gap (closes early-<EOS> GRPO truncation hole!)
    mechanical_loop_p99_bars: int        # ceil(train P99), >= 3
    dan_median_sunny_sr: dict[str, float]  # train median od=8.0 sunny_sr per DAN_TIERS (linear interp interior; nearest-tier clamp on empty boundary)
    layer_a_quantiles: dict[str, dict[str, float]]  # train {"p10","p50","p90","p99"} over the 18 non-nullable numeric OfflineDiagnostics fields (excluding osu_mania_sr; consumed by Wave-3 kill-switch & Wave-4 Studio badges!)

    def to_json(self, path: Path) -> None: ...
    @classmethod
    def from_json(cls, path: Path) -> CalibrationConfig: ...  # Plain JSON load (provenance verified via raw-file SHA-256 in GrpoRewardEngine.from_verified_gate!)

@dataclass(frozen=True)
class GrpoRewardOutput:
    r_craft: float                   # [0, 1] CraftCriticV4 score
    r_diff: float                    # [0, 1] exp(-|sunny_sr - target| / 0.65)
    p_floor: float                   # >= 0.0 sum of bounded vetoes
    r_env: float                     # stateless trajectory reward: min_soft(r_craft, r_diff) - p_floor
    veto_flags: dict[str, float]     # {"active_hole": v1, "stub_ln": v2, "mechanical_loop": v3}
    diagnostics: OfflineDiagnostics  # returned directly so Wave-3 GRPO online kill-switch incurs zero duplicate compute!
```

### 4.2 Layer A — Pure Offline Diagnostic Suite (`audio_salience.py`, `diagnostics.py`, `keysound_render.py` — Zero Training Gradients!)

All entrypoints accept precomputed `spectral`, `audio_ssm`, and `salience` so `studio-inference` and `G=6` GRPO rollouts run the 48 kHz spectral pass **at most once per song** (and cached runs pass `waveform=None` with zero audio decode!). *(Numeric heuristic/synth thresholds below are initial calibrated defaults tunable during `val` gate verification; public API contracts and gate SLAs remain locked.)*
1. **`compute_audio_salience(waveform: np.ndarray | None = None, sample_rate: int = 48000, *, spectral: SharedSpectralFeatures | None = None) -> AudioSalience`** (`audio_salience.py` stays **100% pure in-memory DSP** with zero Parquet/disk/CLI dependencies!): Consumes `spectral` (computing `extract_shared_100hz_features(waveform, sample_rate)` only if `spectral is None`; raises `ValueError` if both are `None`). **Brickwall-Safe `active_mask`**: select `nonzero = frame_rms_db[frame_rms_db > -70.0]`; if empty, `active_mask = all False`, else `frame_rms_db > max(P90(nonzero) - 18.0, -50.0)` smoothed by odd `size=51` (`500 ms`) median filter. Normalize each column `b` of `spectral.band_flux_4` by **`scale_b = max(p95_b, 0.15 * max_k(p95_k), 0.02)`** (where `p95_b` is the active-frame P95, falling back to all-frame P95 when `active_mask` is all `False`, preventing `10^5×` dead-band noise amplification!) → `band_flux`, then compute weighted sum `[0.35, 0.25, 0.25, 0.15]` → `salience`. **`peak_times_ms`**: find local maxima via `scipy.signal.find_peaks` (`30 ms` refractory) above `max(median(salience) + 2.0 * 1.4826 * MAD(salience), 0.10 * P95(raw_local_max), 1e-6)`, **then post-filter detected peak indices by `frame_rms_db[idx] > -65.0`**, and refine each surviving peak with 3-point parabolic sub-frame interpolation plus initial **`+10.0 ms`** rising-edge shift (tunable during calibration for `< 2.0 ms` mean error on synthetic click trains!); **`skeleton_times_ms`**: active peaks with `salience >= P75(active_peak_salience)`.
2. **`is_rosu_pp_available() -> bool`** & **`compute_offline_diagnostics(chart, waveform=None, sample_rate=48000, *, audio_ssm=None, salience=None, spectral=None, osu_text=None) -> OfflineDiagnostics`**:
   - Drop `start_ms < 0.0` notes first, then anchor-group sorted notes within `<= 2.0 ms` into rows (`r_t = earliest start_ms`, deduplicated lanes, `chord_size ∈ 1..4`, `lane_centroid`, `has_accent_hs = bool((row_hs_mask & 0x0E) != 0)`). If `M == 0`: finite defaults (`0.0`, `layer_consistency=0.0` [vs `0.5` when `M > 0` with `0` qualifying phrases], `section_consistency=0.5`, `minijack_spacing_ok=1.0`, `recall_skeleton=1.0` if `len(skeleton_times_ms) == 0` else `0.0`, `max_active_gap_beats=0.0`, `boundary_uncovered_beats=longest_active_span`).
   - `prec_no_air`: fraction of rows within `±18.0 ms` of any `peak_times_ms`; `recall_skeleton`: fraction of `skeleton_times_ms` covered within `±25.0 ms` (`1.0` if `len(skeleton_times_ms) == 0`); **`max_active_gap_beats`**: longest contiguous beat span inside `active_mask == True` with 0 rows **strictly within `[first_note_ms, last_note_ms]`** (`0.0` if `M < 2` or `active_mask` all `False`, preventing unmapped song intros/outros from inflating `train` P99!); **`boundary_uncovered_beats`**: longest contiguous active gap strictly before `first_note_ms` or after `last_note_ms` (fed into `veto_active_hole` against `boundary_uncovered_p99_beats` to block early-`<EOS>` truncation!).
   - `accent_corr`: Spearman correlation between row accent weight (`chord_size + 0.5 * has_accent_hs` if `has_nontrivial_hitsounds`, else `chord_size`) and `max(salience)` within `±18.0 ms` (`0.0` if variance `== 0`).
   - **`layer_consistency ∈ [0, 1]`**: Using `salience.band_flux` (already P95-normalized!), per note row `i` take the **local `±18.0 ms` max** per band, **skipping silent/air rows where `max_b < 0.05`**, and assign `b_i = argmax_b`. Within every 4-bar phrase with `>= 8` qualifying rows, compute unigram 4-band Shannon entropy `H_unigram(B_p) ∈ [0, log(4)]`; `layer_consistency = 1.0 - mean_p(H_unigram(B_p) / log(4)) ∈ [0, 1]` (`0.5` fallback if `M > 0` with `0` qualifying phrases).
   - `section_consistency ∈ [0, 1]`: mean 16-bin bar note-density cosine similarity across all bars with `matched_prior_bar[b] >= 0` (`1.0` if both matched bars have `0` notes, `0.0` if exactly one is empty; `0.5` neutral fallback if 0 bars matched).
   - `section_contrast ∈ [0, 1]`: using linear-energy bar RMS `bar_mean_rms = sqrt(mean(10 ** (frame_rms_db / 10.0)))` (zero `-120 dBFS` dB-averaging drag!) and `bar_note_density = notes_in_bar / max(bar_dur_sec, 1e-3)`, `0.5 * (1.0 + spearman(bar_note_density, bar_mean_rms)) * min(1.0, (P90_dens - P10_dens) / max(P90_dens, 1e-6))` (`0.0` if constant/empty).
   - **4K Craft Metrics**:
     - `sunny_sr`: **`analyze_sunny_rebirth(chart.to_sunny_notes(), keycount=4, od=8.0, with_interlude=False).star_rating`**; `osu_mania_sr`: strictly when `osu_text is not None` and `is_rosu_pp_available()`, computes `rosu_pp_py.Difficulty().calculate(rosu_pp_py.Beatmap(content=osu_text)).stars`, else `None`.
     - `ln_count` & `stub_ln_count`: LNs with `beat_grid.ms_to_beat(end) - beat_grid.ms_to_beat(start) < 0.95`.
     - `anchor_excess_ratio`: fraction of unique rows participating in an excess same-lane run (`dt <= 250 ms` between lane hits), splitting **consecutive-row jacks (`row_gap == 1`)** exceeding `> 4` (when centered density `rows[max(0, i-4) : min(R, i+4)]` mean `>= 1.5` notes/row) or `> 2` (`< 1.5`) from **alternating anchors (`row_gap == 2`)** exceeding `> 5` (excluding symmetric 2-lane trills where the alternating lane also stays fixed, so `240 BPM` staircases and `180 BPM` trills score `0.0`!).
     - `illegal_snap_flip_rate`: strictly disjoint tolerance **`tol_ms = min(6.0, 0.018 * local_beat_ms)`** (looking up `local_beat_ms` from active `BeatGrid.red_lines[idx].beat_length_ms`, excluding shared `0.0` & `0.5`-beat positions and assigning to the closer grid), classifying each `0.5`-beat window as `1/6`-only or `1/8`-only; rate = flips strictly between **temporally contiguous `(w, w + 1)`** classified `0.5`-beat windows divided by total contiguous classified pairs (`0.0` if `0` contiguous pairs).
     - `pr_corr`: within `±18.0 ms` of each row `r_t`, consider ONLY frames with **`melody_pitch_hz > 65.5 Hz` AND `active_mask == True`**, select the frame maximizing **`band_flux[:, 2] + band_flux[:, 3]`** (`600–16000 Hz`, tie-breaking on max `salience` — 100% cold-vs-cached parity using existing `AudioSalience` fields!), and compute Spearman correlation between `Δlane_centroid` and `Δlog2(pitch_hz)` across consecutive qualifying rows (`0.0` if `< 10` rows or zero variance).
     - `minijack_spacing_ok`: for every rapid same-lane 2-hit minijack (`dt_jack <= 140 ms`), check recovery gap in ms to next hit on that lane **`>= max(0.375 * local_beat_ms, 1.5 * dt_jack)`** (trailing minijack passes; `1.0` when 0 minijacks).
     - `wrist_degen_ratio`: fraction of rows participating in consecutive **exact 2-key same-hand chord-to-chord jumps** (`{0,1}->{0,1}` or `{2,3}->{2,3}`, `dt <= 120 ms`, never flagging 1-key trills `0->1->0->1`!) exceeding ergonomic burst length `> 4`.
     - `mechanical_loop_bars`: convert shifted beat back to ms via **`t_shifted = beat_grid.beat_to_ms(beat_grid.ms_to_beat(r_t) + 1.0 / 32.0)`**, query `bar_idx = beat_grid.bar_index(t_shifted)` and `meter = beat_grid.meter_at(t_shifted)`, and quantize with **`floor` (NEVER `round`!)**: **`q = int(math.floor(beat_grid.beat_in_bar(t_shifted) * 16.0)) % (meter * 16)`** (placing bin boundaries safely `±1/32` beat from every `k/16` grid line; guard `n_bars == 0 -> 0`, `bar_idx < n_bars`); count max consecutive non-empty bars `(b-k+1..b)` with identical `(q, lane_mask)` pattern sets where **`audio_ssm.adjacent_bar_sim[j] < 0.80`** for EVERY transition `j ∈ [b - k + 2 .. b]`.
3. **`render_keysound_wav(chart, original_waveform=None, *, sample_rate=48000, mix="keysound_only") -> bytes`** & **`render_keysound_to_file(chart, out_path, original_waveform=None, *, sample_rate=48000, mix="keysound_only") -> Path`** (`keysound_render.py`, stdlib `wave`):
   - Raises `ValueError` on unknown `mix` or `mix="stereo_ab"` when `original_waveform is None`; drops `start_ms < 0` notes. `48,000 Hz` 16-bit PCM WAV via deterministic procedural synth (fixed `np.random.default_rng(42)`, osu! additive hitsound layering scaled by `volume / 100.0`: Normal = `220→90 Hz` exp-pitch sine `45 ms` decay gain `0.35`, Whistle = `1800 Hz` sine `60 ms` decay gain `0.25`, Finish = `90 Hz` sub-sine + bandpass noise `120 ms` decay gain `0.40`, Clap = `1.2–6.0 kHz` bandpass noise burst `35 ms` decay gain `0.30`; `-1 dBFS` `tanh` limiter; non-empty duration = `last_start_ms + 500 ms` tail; empty charts emit `1.0 s` silence). `stereo_ab` zero-pads the shorter channel to `max(len(L), len(R))` without truncating audio (`L = original` RMS-matched to `-14 dBFS` with `+24 dB` gain cap and `rms < 1e-6 -> 0` gain, `R = keysound`).

### 4.3 Layer B — Self-Contained `CraftCriticV4`, Hard Vetoes & Startup-Verified GRPO Engine (`critic.py`, `grpo_reward.py`)

**SFT-First Rule**: Train clean 3-Loss SFT first. `GrpoRewardEngine` is Wave 2's gate-verified Phase-5 reward interface (zero Phase-5 trainer logic lives here); enable Phase-5 GRPO **ONLY IF** pure SFT leaves concrete defects AND `eval_real_chart_gate.json["gate_passed"] == True`.

1. **`CraftCriticV4` (`~2.9M` params, `chart RF = 7.6 s (+ song-wide audio SSM context)`, Self-Contained Wave-2 Model — ZERO Wave-3 `ContinuousLiquidScan`/`ncps` Imports!)**:
   - **Inputs (`100 Hz` aligned, `1 <= T <= 36,100` frames [raises `ValueError` if `T == 0` or `T > 36,100`], masked padding; `start_ms < 0` clipped/dropped; lean `23`-ch frame tensor + `30`-dim pad-invariant global alignment/structure summary `g_align`)**:
     - `audio_feat` (`10` dims, ch `0..9`): `[band_flux_4(4, P95-normalized), active_mask(1), audio_bar_rms_z(1), log2_pitch_norm(1), pitch_valid(1), audio_adj_bar_sim(1), audio_matched_prior_sim(1)]` where **`log2_pitch_norm = np.where(hz > 65.5, np.clip((log2(hz) - log2(261.63)) / 3.0, 0.0, 1.0), 0.0)`** and **`pitch_valid = (hz > 65.5).astype(float32)`** (preserving pitch contour across arbitrary staccato rests without `65.0 Hz` silence-floor cliffs!) and bar-level SSM/RMS broadcast via `bar_idx = np.clip(ssm_beat_grid.bar_index(times_ms + ssm_crop_offset_ms), 0, n_bars - 1)` (zero-filled if `n_bars == 0`!, invariant: bar transitions ALWAYS align with `chart.beat_grid`!);
     - `chart_feat` (`13` dims, ch `10..22`, **hitsound & volume STRICTLY EXCLUDED** — zero Dan/Tech vs Ranked leak!): `[lane_onset_4(4, linear sub-frame splatting), lane_hold_4(4), beat_phase_sin_cos_P1(2, period P=1.0 beat), chart_adj_bar_sim(1), chart_matched_prior_sim_16slot(1, lane-invariant 16-slot rhythm cosine), chart_bar_density(1, peak-normalized relative bar density)]`;
     - `g_align` (`30` dims, computed pad-invariantly in `fp32` purely from the `23`-ch frame tensor): `11`-lag unweighted + `11`-lag downbeat-weighted onset-vs-salience cross-correlation (`-50..+50 ms`), plus `8` structural scalars (`span-weighted section_contrast`, `16-slot section_consistency`, `mechanical_loop mean & 16-beat peak`, `accent_corr`, `chart_bar_density std`, `alternating-row anchor excess`, and `stream-embedded micro-LN stub rate`);
     - `condition_emb` (`cond_dim=128`, additive `diff_emb + mode_emb + mean_pool(style_embs)` + zero-init FiLM `h * (1 + gamma) + beta`): **single unified `sunny:<0.25-bin>`** (`[2.00, 12.00]` via `round(v * 4) / 4`, or `diff:unk` when absent — call sites `validate_real_charts.py` & `GrpoRewardEngine` map `dan_tier`-only charts via `calibration.dan_median_sunny_sr[dan_tier]`, eliminating dual-format 50/50 sampling & `(dan, sunny)` self-consistency shortcuts!) + `rc_ln_mode` + pooled `STYLE_TAGS` (`style:unk` when empty), with training-only condition-dropout (`p=0.15` diff, `p=0.20` all-styles, `p=0.25` per-tag matching Wave-3; **OFF on `critic_dev` and `validate_real_charts.py`**!).
   - **Architecture (`grad_checkpoint: true` → `< 3.5 GB` worst-case VRAM on `batch_size=8` pairs / `16 × 360 s` buckets!)**: `Conv1d(23, 256, k=5, s=2)` (`50 Hz`) + **6 Multi-Scale 1D ConvNeXt-ResNet Blocks** (`d=256`, `d_ff=768`, `LayerNorm`, `GELU`, depthwise `k=7`, dilations **`[1, 2, 4, 8, 16, 32]`** → `chart RF = 7.6 s (+ song-wide audio SSM context)`, `~2.89M` params, FiLM after every block, **explicitly zeroing padded timesteps before every ConvNeXt block!**) + **Dual Masked-Attention-Mean (`Linear(256, 1)` scorer + masked softmax) + Masked-Max MIL Pooling** + **`g_align` projection (`LayerNorm(30) -> Linear(30, 32) -> SiLU`)** (`concat[attn_mean(256), masked_max(256), g_align_emb(32)] -> Linear(544, 128) -> SiLU -> Linear(128, 1) -> logit`; inference applies scalar temperature `T_cal` fit on `critic_dev` NLL: `sigmoid(logit / T_cal) → R_craft ∈ [0, 1]`).
   - **Public API**: `score(chart: EvalChart, salience: AudioSalience, audio_ssm: AudioSSMResult, *, ssm_beat_grid: BeatGrid | None = None, ssm_crop_offset_ms: float = 0.0) -> float` (defaults `ssm_beat_grid = chart.beat_grid`), `CraftCriticV4.from_checkpoint(path, device=..., weights_only=True)` (checkpoint dict stores `"config"` as plain JSON-primitive `dict` plus calibrated `"temperature": float`: `{"schema_version": "v4.0", "config": ..., "temperature": ..., "weights": ...}`).
   - **Shared RC Eligibility, Training-Only Symmetric `±5 ms` Jitter & 8 Deterministic Corruption Families (`CORRUPTION_FAMILIES`)**:
     - Shared RC eligibility & sampling contract (owned by `_corpus_io.py` and used identically by `critic.py`, `train` calibration, and `val` Gate): `chart_mode_v4 in {"PURE_RC", "DECO_LN"}` (`ln_ratio <= 0.10`), `is_vibro_spam == False`, `note_count >= 100`, and on real corpora **`3.0 <= sunny_sr <= 9.5` (`3★ ~ Theta-`)** with **`dan_tier != "tachyon"`** (merging Wave-2 `audio_sidecar_v4.parquet` for `"pitch_relevant"`; `critic.py` fails fast if `audio_sidecar_v4.parquet` is missing!). Training applies **inverted-U difficulty weighting** (peaking `6–8★`) × **`2.0×` Core-tier boost** (`dan_single`, `tournament`, `tech_pack`, `ranked`, `loved`) with a **`3.5×` water-filling oversample cap** (`compute_rc_inverted_u_weights`) inside exact weighted length-bucket sampling.
     - **Tri-Modal LAME Frame-Delay Hygiene (Wave-2 Single-Mode vs Wave-3 Rescue)**: Empirical audit on real osu! 4K charts shows a sharp `0× / 1× / 2× 26.12 ms` (`1152/44100 s` LAME MP3 frame) tri-modal acoustic lag distribution: `0..+6 ms` (modern gapless/lazer/`.ogg` charts such as `JHC 2025`, `TTI`, `TRRST`), `+26.3 ms` (osu! stable BASS median `train_ref_lag_ms`), and `+47..+55 ms` (2nd-pass rate-changed MP3s). Because Wave-2 `CraftCriticV4` must detect uncalibrated `±20 ms` global shift without auto-realigning its input (Gate #5), Wave-2 retains strict single-mode `|beat_lag - train_ref_lag_ms| <= 20.0 ms` (alongside `coverage >= 0.50` and `offgrid_ratio <= 0.50`) and persists **`train_ref_lag_ms`** in `CalibrationConfig` (`calibration_v4.json`) so Wave-3 GRPO bridges its `0 ms`-normalized rollouts cleanly into the Critic's exact offset convention!
     - During **training only** (strictly OFF on `critic_dev` and `validate_real_charts.py`!), apply the **identical sampled `±5 ms` `BeatGrid`-only jitter (`p = 0.5`) to BOTH `pos` and `neg`** after grid-snapped corruptions (and before #1's note-only shift), reusing the cached unjittered `1.0×` `AudioSSMResult` (preventing both editor-snap shortcuts AND positive-only jitter inversion!). Every chart corruption runs post-edit LN-overlap & same-lane `<= 2 ms` collision cleanup:
     1. `"time_shift"`: `±25..65 ms` uniform or jittered shift, **split 50/50 between note-only off-grid drift AND joint `(chart + beat_grid)` shift relative to audio** — on joint shift, pass **`ssm_beat_grid = neg.beat_grid`** so `bar_broadcast_ssm` stays aligned with `neg.beat_grid` (zero barline-offset shortcut, matching real deployment!);
     2. `"chorus_hole"`: delete all notes inside a **`3.0–8.0`-beat window** placed strictly inside `[first_note_ms, last_note_ms]` & `active_mask == True` containing `>= 12` notes and `>= 1` `skeleton_times_ms` peak per beat (respecting 4K 留白; truncating boundary-crossing LNs cleanly; widen up to `10.0` beats if sparse);
     3. `"air_stuffing"`: fill quiet gaps (`active_mask == False` or inter-row gap `> 0.5` beats) with uniform `1/4`-beat 2–3-key chords (fallback on wall-to-wall streams: insert `1/8`-beat off-grid chords across 20% of active bars);
     4. `"broken_flow"`: sample across 25% of bars from 3 unconditional structural defects — (a) `> 6` consecutive same-lane anchors (reassign 7–10 consecutive rows onto 1 lane), (b) `> 4` same-hand 2-key wrist-degen bursts (replace 5–8 consecutive rows `dt <= 120 ms` with `{0,1}`/`{2,3}` jumps), or (c) `1/6 ↔ 1/8` snap thrashing (alternate `1/6` and `1/8` beat quantization across contiguous `0.5`-beat windows) — plus (d) **PR lane inversion strictly gated to `is_pitch_relevant == True` charts (`|local_pr_corr| >= 0.45`)** (falling back to (a)–(c) otherwise);
     5. `"mechanical_loop"`: copy a source bar with `>= 4` notes across `4–12` contiguous bars where `adjacent_bar_sim < 0.80` (clamping bar-crossing LNs; fallback: copy across the lowest-`adjacent_bar_sim` `4`-bar run);
     6. `"layer_flip"`: shift `40%` of qualifying rows inside 4-bar phrases onto off-beat non-dominant-band peaks **snapped to the nearest unoccupied `1/4` or `1/8` grid beat** (falling back to the nearest unoccupied `1/8`-beat slot `±0.125` beat if occupied);
     7. `"condition_mismatch"`: **disable condition dropout on the corrupted slot for BOTH `pos` and `neg` symmetrically**! With `p = 0.5` (or `1.0` when `len(pos.style_tags) == 0` or no strongly absent candidate tags exist), corrupt `sunny_sr` by `>= 2.0*` choosing the direction inside `[2.00, 12.00]` with `>= 2.0*` headroom; else swap `style_tags` with **matched cardinality `k = min(len(pos.style_tags), len(candidates))`** sampled weighted by `train` tag frequencies strictly from **strongly absent** tags (`core_6d`/`subtype_20d` `< 0.05`, `etterna_8d["Technical"] < 12.0`, `|pr_corr| < 0.15`);
     8. `"wrong_song"`: sample another distinct song `B` from the same split with **`cluster_id_B != cluster_id_A`**; when `T_B < T_A`, tile **BOTH `salience_B` frames AND `AudioSSMResult_B` bar arrays over whole bar boundaries** (with matching tiled `BeatGrid_B`); crop a `T_A`-frame window (`ssm_crop_offset_ms`) and **project Song B's `AudioSSMResult` onto `BeatGrid_A`'s bar grid** (for each bar `b` of `BeatGrid_A` with midpoint `t_mid_A`, sample `ssm_B[tiled_BeatGrid_B.bar_index(t_mid_A + ssm_crop_offset_ms)]` and broadcast uniformly across `BeatGrid_A`'s bar `b` — eliminating barline-mismatch shortcuts cleanly!).
   - **Training Objective, Internal `critic_dev` Split & Config (`configs/v4/critic_v4.yaml`)**:
     - Exact loss with **BCE label smoothing (`eps = 0.05`, targets `0.95 / 0.05`)**: `L = 0.7 * 0.5 * (BCEWithLogits(z_pos, 0.95) + BCEWithLogits(z_neg, 0.05)) + 0.3 * relu(0.35 - (sigmoid(z_pos) - sigmoid(z_neg))).mean()`, optimized with `AdamW(lr=3e-4, weight_decay=0.01)`, `500`-step linear warmup + cosine decay to `min_lr=1.0e-5`, `grad_clip=1.0`, uniform `1/8` family sampling per 8-pair batch (`amp_dtype: "bf16"` falling back to `fp16` on non-Ampere CUDA and `fp32` on CPU). **Strict Out-of-Sample Hygiene**: `critic.py` carves a deterministic cluster-disjoint internal validation split (`internal_val_frac: 0.05` of `train` `cluster_id`s, capped deterministically at `val_max_charts: 200` sorted by `chart_id`, `val_every: 1000`, `eval_seed: 42`, 1 fixed-seed corruption per family × 8, **jitter & condition-dropout strictly OFF**), selects best checkpoint by **lexicographic `(min_family_win_rate, pooled_roc_auc)`**, and fits scalar calibration temperature `T_cal > 0` minimizing `critic_dev` NLL post-training — keeping `split == "val"` **100% untouched** until `validate_real_charts.py` runs!
     - Config keys: `seed`, `internal_val_frac: 0.05`, `val_every: 1000`, `val_max_charts: 200`, `eval_seed: 42`, `batch_size: 16` (`8` matched pairs), `amp_dtype: "bf16"`, `grad_checkpoint: true`, `length_bucket: true`, `lr: 3e-4`, `min_lr: 1.0e-5`, `weight_decay: 0.01`, `warmup_steps: 500`, `total_steps: 15000`, `grad_clip: 1.0`, `label_smoothing: 0.05`, `bce_weight: 0.7`, `margin_weight: 0.3`, `prob_margin: 0.35`, **`salience_cache_dir: null`** (configured via CLI `--salience-cache-dir` for cross-OS Windows/Colab portability!), `--audio-mode local_ref|webdataset` + `--webdataset-dir` (`< 3.5 GB` worst-case VRAM, `~25 min` GPU).
2. **`compute_hard_vetoes`, `compute_grpo_reward` & Startup-Verified `GrpoRewardEngine` (`grpo_reward.py` — Zero Hot-Path Bypass!)**:
   - `compute_hard_vetoes(diag: OfflineDiagnostics, chart: EvalChart, calibration: CalibrationConfig, *, has_active_audio: bool = True) -> dict[str, float]` (folded into `grpo_reward.py` & re-exported in `v4/eval/__init__.py`):
     - `interior_veto = clip((diag.max_active_gap_beats - calibration.active_hole_p99_beats) / 2.0, 0.0, 1.0)`;
     - `boundary_veto = clip((diag.boundary_uncovered_beats - calibration.boundary_uncovered_p99_beats) / 4.0, 0.0, 1.0)`;
     - `veto_active_hole = 1.0 if (diag.note_count == 0 and has_active_audio) else max(interior_veto, boundary_veto)` (`0.0` at `<= P99`, closes early-`<EOS>` truncation completely!);
     - `veto_mechanical_loop = clip((diag.mechanical_loop_bars - calibration.mechanical_loop_p99_bars) / 3.0, 0.0, 1.0)` (`0.0` at `<= P99`!);
     - `veto_stub_ln = 1.0 if ((chart.rc_ln_mode == "pure_rice" and diag.ln_count > 0) or (chart.is_generated_v4_rc and diag.stub_ln_count > 0)) else 0.0`.
```python
def min_soft(a: float, b: float, eps: float = 1e-4) -> float:
    return float(np.clip(0.5 * (a + b) - 0.5 * math.sqrt((a - b) ** 2 + eps), 0.0, 1.0))

def compute_grpo_reward(
    chart: EvalChart,
    diag: OfflineDiagnostics,
    r_craft: float,
    calibration: CalibrationConfig,
    *,
    has_active_audio: bool = True,
) -> GrpoRewardOutput:
    """Single canonical stateless reward assembly reused by GrpoRewardEngine.score_rollout,
    validate_real_charts.py, and Wave-3 final SFT evaluation! Validates dan_tier in calibration.dan_median_sunny_sr
    (raising ValueError if invalid); R_diff precedence: target_sunny_sr -> dan_median_sunny_sr[dan_tier] -> 1.0."""

class GrpoRewardEngine:
    @property
    def calibration(self) -> CalibrationConfig: ...  # read-only access for Wave-3 online Layer-A kill-switch!

    @classmethod
    def from_verified_gate(
        cls,
        gate_report_path: Path,
        critic_ckpt_path: Path,
        calibration_path: Path,
        *,
        device: str = "cuda",
    ) -> GrpoRewardEngine:
        """Verifies ONCE at startup via uniform raw-file SHA-256 (raises RuntimeError on any failure; NO bypass flag!):
        1. gate_report.get("schema_version") == "v4.0" and gate_report.get("gate_passed") is True;
        2. sha256(critic_ckpt_path.read_bytes()) == gate_report["critic_ckpt_sha256"];
        3. sha256(calibration_path.read_bytes()) == gate_report["calibration_config_sha256"]."""

    def score_rollout(
        self,
        chart: EvalChart,
        waveform: np.ndarray | None = None,
        sample_rate: int = 48000,
        *,
        spectral: SharedSpectralFeatures | None = None,
        audio_ssm: AudioSSMResult | None = None,
        salience: AudioSalience | None = None,
    ) -> GrpoRewardOutput: ...
    # Asserts chart.is_generated_v4_rc is True; calls compute_offline_diagnostics(..., osu_text=None) (zero rosu_pp_py
    # overhead -> strictly < 0.4 s!), maps dan_tier-only prompts via calibration.dan_median_sunny_sr before calling
    # critic.score(...), and delegates to compute_grpo_reward(...) returning GrpoRewardOutput (including diagnostics!).
    # Token-level KL (-beta_KL * KL(pi_theta || pi_sft)) lives strictly in Wave-3 trainer_grpo.py!
```

---

## 5. Shared Cache, Wave-2 Audio Sidecar (`build_audio_sidecar.py`) & Mandatory Real-Chart Gate (`validate_real_charts.py`)

**Shared Read-Through Cache Protocol (`--salience-cache-dir`, `~1.0–1.5 GB` total; internal helper owned by `v4/eval/_corpus_io.py`, keeping `audio_salience.py` pure DSP!)**:
- `salience/<audio_sha256>.npz` (`cache_version = "v4.0"`, **`float32` `band_flux`** [zero `float16` subnormal underflow!], `float16` `frame_rms_db` / `melody_pitch_hz`, `bool` `active_mask`, `float64` `peak_times_ms` / `skeleton_times_ms`; `times_ms` & `salience` reconstructed deterministically on load) and `ssm/<audio_sha256>_<base_beat_grid_hash>.npz` (`cache_version = "v4.0"`, `int32`/`float16`), written via **`with open(tmp_path, "wb") as f: np.savez_compressed(f, ...)`** (per-worker `<stem>.<pid>.<tid>.tmp → os.replace`, preventing NumPy's implicit `.npz` suffix append, cleanly ignoring destination-exists races and treating mismatched `cache_version` as cache miss!). Accepted symmetrically by ALL 3 Wave-2 CLIs (`build_audio_sidecar.py`, `critic.py`, `validate_real_charts.py`, populate-on-miss via `AudioLoader`!).

1. **Step 1 — `build_audio_sidecar.py` (Run BEFORE `critic.py` so `"pitch_relevant"` Has Full Support & BOTH `salience/` + `ssm/` Caches Are Warmed!)**:
   - Accepts `--canonical-dir`, `--audio-mode local_ref|webdataset`, `--lazer-dir`, `--webdataset-dir`, `--splits train,val`, `--workers 4`, `--salience-cache-dir`, and optional `--all-modes` (defaults strictly to `chart_mode_v4 in {"PURE_RC", "DECO_LN"}` with `is_vibro_spam == False`, avoiding wasted compute on deferred v4.1 `HYBRID`/`FULL_LN`!).
   - Partitions worker tasks by **`audio_sha256`** (1 decode per song, zero Windows multi-worker `WinError 32` race!), populates **BOTH** `salience/<audio_sha256>.npz` AND `ssm/<audio_sha256>_<base_beat_grid_hash>.npz` from the single per-song `SharedSpectralFeatures` pass, computes deterministic per-chart `pr_corr` and `is_pitch_relevant` (`|pr_corr| >= 0.35`) without running `sunny_rebirth`, and atomically writes **`<canonical_dir>/audio_sidecar_v4.parquet`** with exact Arrow schema **`(chart_id: string [PK], pr_corr: float32, is_pitch_relevant: bool)`**.
2. **Step 2 — `critic.py`**: Trains `CraftCriticV4` strictly on `train` (carving internal 5% `critic_dev` from `train` `cluster_id`s, failing fast if `audio_sidecar_v4.parquet` is missing, reusing warm `salience/` + unjittered `1.0×` `ssm/` caches with zero `val` access!).
3. **Step 3 — Real-Chart Validation Gate (`validate_real_charts.py`) — Strict Zero-Leakage Protocol**:
   - **Calibration (Strictly `train`)**: Fit `CalibrationConfig` (`active_hole_p99_beats`, `boundary_uncovered_p99_beats`, `mechanical_loop_p99_bars = max(3, ceil(P99))`, **`dan_median_sunny_sr` aggregated directly from `sidecar_v4.parquet["sunny_sr"]` over ALL eligible `train` charts with `dan_tier is not None`** [never subsampled by `--calibration-limit` and zero redundant `sunny_rebirth` recompute; raises `ValueError` if `0` eligible `train` Dan charts!], and `layer_a_quantiles` `p10`/`p50`/`p90`/`p99` over the 18 non-nullable numeric `OfflineDiagnostics` fields with `osu_text=None`, excluding `osu_mania_sr`) strictly on `train` charts matching the shared RC eligibility predicate (mapping `PURE_RC -> rc_ln_mode="pure_rice"`, `DECO_LN -> rc_ln_mode="deco_ln_only"`; optional `--calibration-limit` caps only audio-dependent Layer-A calibration).
   - **Out-of-Sample Evaluation (Strictly `val` — `benchmark_holdout` Sealed!; training jitter & dropout strictly OFF!)**:
     - **Positives**: Deduplicate all `val` charts matching the shared RC eligibility predicate by `audio_sha256` (deterministic tie-break: `SOURCE_TIER_PRIORITY` → highest `sunny_sr` → lexicographic `chart_id`). Gate #1 veto FPR evaluates over ALL deduplicated eligible `val` RC charts (`~250–500`); Gates #2 & #3 sample `80` positives deterministically under `--seed 42` (CLI supports `--min-val-positives 80`, `--min-v3-pairs 20`, `--min-ood-pairs 20` overridable strictly for synthetic unit tests!).
     - **Negatives**: `8 × 80 = 640` in-distribution corruptions + **OOD `±20 ms` subtle timing-drift negatives** evaluated unconditionally on ALL deduplicated eligible `val` RC charts satisfying **`|median(nearest_peak_ms(r_t) - r_t)| <= 5.0 ms`** (NO `.ogg/.wav` bypass!, capped deterministically at `80` charts, requiring `n_pairs >= 20`, sampling 1 deterministic random `±20.0 ms` sign per chart, shifting `(chart + beat_grid)` jointly AND passing **`ssm_beat_grid = neg.beat_grid`**, zero artificial peak-snapping of positives!) + **`>= 20` archived v3 failures** from `--v3-manifest E:\liquid_mania_v4\v3_baselines\manifest.json`.
     - **Exact `--v3-manifest` JSON Schema & Core-Only Provisioning**: `{"schema_version": 1, "entries": [{"id": str, "v3_osu_path": str, "paired_human_chart_id": str, "target_dan_tier": str | None, "target_sunny_sr": float | None, "rc_ln_mode": "deco_ln_only"|"pure_rice", "style_tags": list[str]}]}` (`v3_osu_path` resolved relative to manifest dir; provisioned strictly from sync-healthy **Core `val`** charts [`dan_single`, `tournament`, `tech_pack`, `ranked`, `loved`], `3.0★–9.0★` inverted-U, **up to 100 unique songs**, **zero `graveyard`/`unsubmitted` meme/shitmaps**!). Hard assertion: every `paired_human_chart_id` MUST belong strictly to `split == "val"`; sort parsed v3 `.osu` notes by `(start_ms, lane, end_ms)` when constructing `EvalChart`; apply the entry's shared `(target_dan_tier, target_sunny_sr, rc_ln_mode, style_tags)` identically to BOTH charts, setting **`is_generated_v4_rc=False`** on the paired human chart and **`is_generated_v4_rc=True`** strictly on the v3 `.osu` (evaluated on the paired human `BeatGrid`!).
   - **Hard Pass Criteria (`eval_real_chart_gate.json["gate_passed"] == True` iff ALL pass; strict `>` on pairwise win-rates)**:
     1. Union out-of-sample false-positive rate `(veto_active_hole > 0 or veto_mechanical_loop > 0)` (including `boundary_uncovered_p99_beats`!) over ALL deduplicated eligible `val` RC charts: **`< 5.0%`**;
     2. **`CraftCriticV4` (`R_craft` alone)** pooled ROC-AUC (positives = the `80` sampled `val` positives; negatives = the `640` 8-family corruptions + `>= 20` archived v3 failures): **`>= 0.96`**;
     3. **`CraftCriticV4` (`R_craft` alone)** pairwise win-rate **`>= 95.0%`** individually on **EVERY one** of the 8 `CORRUPTION_FAMILIES`;
     4. **Real v3 Failure Sub-Gate** (calibrated with explicit user approval on the expanded `93`-song pure-Core `val` `v3_baselines` benchmark): Paired real human charts beat archived v3 baselines **`>= 90.0%`** on `R_craft` (with mean margin **`>= +0.25`**) AND **`>= 95.0%`** per-pair win on `R_env` (via `compute_grpo_reward`);
     5. **OOD `±20 ms` Drift Sub-Gate**: `n_pairs >= 20` and `R_craft` pairwise win-rate **`>= 85.0%`**.
   - **Provenance JSON (`eval_real_chart_gate.json`)**: Emits `schema_version: "v4.0"`, `gate_passed: bool`, `calibration_split: "train"`, `eval_split: "val"`, `critic_ckpt_sha256` (raw `.pt` SHA-256), `calibration_config_sha256` (raw `calibration_v4.json` SHA-256 — `layer_a_quantiles` lives solely in `calibration_v4.json`, zero duplication!), `veto_union_fpr`, `roc_auc`, `val_r_craft_quantiles` (`{p10, p50, p90}` over sampled `val` positives), `per_corruption_win_rates` (keyed by `CORRUPTION_FAMILIES`), `v3_failure_subgate` (`{n_pairs, r_craft_win_rate, mean_r_craft_margin, r_env_win_rate}`), and `ood_drift_subgate` (`{n_pairs, win_rate, plus_20ms_win_rate, minus_20ms_win_rate, mp3_signed_median_offset_bias_ms, non_mp3_signed_median_offset_bias_ms}` using `charts.parquet["audio_filename"]`).

---

## 6. Commands, File Allowlist & Incremental Build Phases

*(All 3 Wave-2 CLI entrypoints share `FeatureCache` + Parquet-to-`EvalChart` + shared RC eligibility + Windows/CLI off-`C:` temp-redirect helpers from internal `v4/eval/_corpus_io.py`, redirecting `TMP`/`TEMP`/`TMPDIR`/`tempfile.tempdir` to `<canonical_dir>/_tmp` on Windows or when specified, and writing artifacts atomically via same-dir `*.tmp → os.replace`!)*

```text
Modify:
  pyproject.toml                                    # Add optional extra: [project.optional-dependencies] eval = ["rosu-pp-py>=3.0.0"]
Create:
  configs/v4/critic_v4.yaml                         # CraftCriticV4 architecture, label_smoothing=0.05, internal_val_frac=0.05, grad_checkpoint=true, batch_size=16, bf16, salience_cache_dir=null
  src/liquid_mania/v4/audio_ssm.py                  # Single chunked dual-res 100 Hz spectral/chroma/band_flux (+duration_ms) + even 8x8 barline-aligned AudioSSMResult
  src/liquid_mania/v4/eval/__init__.py              # __all__ exporting schemas, is_rosu_pp_available, diagnostics, keysound, critic, compute_hard_vetoes, compute_grpo_reward, GrpoRewardEngine
  src/liquid_mania/v4/eval/schema.py                # EvalChart, AudioSalience (+frame_rms_db), OfflineDiagnostics (14 Core + 5 Advisory), CalibrationConfig, GrpoRewardOutput (+diagnostics)
  src/liquid_mania/v4/eval/audio_salience.py        # 100% pure in-memory DSP consuming SharedSpectralFeatures (brickwall-safe active_mask, dead-band P95 floor, +10 ms shift)
  src/liquid_mania/v4/eval/_corpus_io.py            # Internal offline FeatureCache (wb-handle savez_compressed), Parquet-to-EvalChart, shared RC eligibility & Windows temp-redirect helpers
  src/liquid_mania/v4/eval/diagnostics.py           # Layer A bounded diagnostics (od=8.0 analyze_sunny_rebirth, is_rosu_pp_available, osu_text-only rosu_pp_py>=3.0)
  src/liquid_mania/v4/eval/keysound_render.py       # Deterministic 48 kHz stdlib wave PCM16 keysound_only & stereo_ab renderer (+24 dB cap, zero truncation)
  src/liquid_mania/v4/eval/build_audio_sidecar.py   # Wave-2 Step-1 producer of audio_sidecar_v4.parquet (chart_id, pr_corr, is_pitch_relevant) + salience/ & ssm/ warmer
  src/liquid_mania/v4/eval/critic.py                # ~2.89M 6-block ConvNeXt+SSM+MIL CraftCriticV4 (23-ch + 30-dim g_align, T_cal, unified sunny_sr), 8-family corruptor & train CLI
  src/liquid_mania/v4/eval/grpo_reward.py           # compute_hard_vetoes (0.0 at == P99, early-<EOS> closed), compute_grpo_reward, startup-verified GrpoRewardEngine (Phase-5 interface)
  src/liquid_mania/v4/eval/validate_real_charts.py  # Train calibration + out-of-sample val Real-Chart Validation Gate
  tests/v4/test_eval_and_grpo.py
```

```powershell
# 0. Optional: install rosu-pp-py via uv (.venv has no pip.exe; cache & temp strictly on E:)
$env:UV_CACHE_DIR = "E:\liquid_mania_v4\tmp\uv-cache"
$env:TEMP = $env:TMP = "E:\liquid_mania_v4\tmp\pip-tmp"
New-Item -ItemType Directory -Force -Path $env:UV_CACHE_DIR, $env:TEMP | Out-Null
uv pip install --python C:\Users\DDyc\.gemini\antigravity\scratch\liquid-mania\.venv\Scripts\python.exe -e ".[eval,dev]"

# 1. Build Wave-2 audio_sidecar_v4.parquet FIRST (warms BOTH salience/ & ssm/ caches & populates is_pitch_relevant across RC train+val!)
C:\Users\DDyc\.gemini\antigravity\scratch\liquid-mania\.venv\Scripts\python.exe -m liquid_mania.v4.eval.build_audio_sidecar `
  --canonical-dir E:\liquid_mania_v4\canonical `
  --audio-mode local_ref --lazer-dir F:\osufile `
  --splits train,val --workers 4 `
  --salience-cache-dir E:\liquid_mania_v4\cache\critic_salience

# 2. Train ~2.9M CraftCriticV4 strictly on train split (internal 5% critic_dev; val untouched! Pass --audio-mode webdataset on Colab)
C:\Users\DDyc\.gemini\antigravity\scratch\liquid-mania\.venv\Scripts\python.exe -m liquid_mania.v4.eval.critic `
  --config configs/v4/critic_v4.yaml `
  --canonical-dir E:\liquid_mania_v4\canonical `
  --audio-mode local_ref --lazer-dir F:\osufile `
  --salience-cache-dir E:\liquid_mania_v4\cache\critic_salience `
  --out-ckpt E:\liquid_mania_v4\checkpoints\craft_critic_v4.pt

# 3. Calibrate on train & run out-of-sample val Real-Chart Validation Gate (reusing warm salience/ + ssm/ cache)
C:\Users\DDyc\.gemini\antigravity\scratch\liquid-mania\.venv\Scripts\python.exe -m liquid_mania.v4.eval.validate_real_charts `
  --canonical-dir E:\liquid_mania_v4\canonical `
  --audio-mode local_ref --lazer-dir F:\osufile `
  --salience-cache-dir E:\liquid_mania_v4\cache\critic_salience `
  --critic-ckpt E:\liquid_mania_v4\checkpoints\craft_critic_v4.pt `
  --v3-manifest E:\liquid_mania_v4\v3_baselines\manifest.json `
  --out-calibration E:\liquid_mania_v4\reports\calibration_v4.json `
  --out-report E:\liquid_mania_v4\reports\eval_real_chart_gate.json `
  --seed 42

# 4. Run unit tests (basetemp strictly on E:, never C:)
C:\Users\DDyc\.gemini\antigravity\scratch\liquid-mania\.venv\Scripts\python.exe -m pytest tests/v4/test_eval_and_grpo.py -q --basetemp=E:\liquid_mania_v4\tmp\pytest
```

**Incremental Build Phases**: Phase 1 (`audio_ssm.py` + `schema.py` + `audio_salience.py` + `_corpus_io.py` → Tests 1–2) → Phase 2 (`diagnostics.py` + `keysound_render.py` + `build_audio_sidecar.py` → Tests 2–3) → Phase 3 (`critic.py` + 8-family corruptor → Test 5) → Phase 4 (`grpo_reward.py` + `validate_real_charts.py` → Tests 4, 6–7 & Real-Chart Gate).

---

## 7. Testing Strategy (`tests/v4/test_eval_and_grpo.py`)

Uses a **self-contained v4 synthetic `48 kHz` audio + `EvalChart` fixture builder** (zero imports from `scripts/eval_playability.py` or `tests/test_eval_corruption_sanity.py`):
1. **`v4/audio_ssm.py`**: `build_semitone_filterbank(48000, 8192, 24)` shape `(4097, 24)` `float32`, non-zero `C2`/`F2`, equal per-octave gain; loudness invariance (`-30 dBFS` vs `-10 dBFS` yield identical `band_flux_4`/`chroma_24`/`mel_64`/`melody_pitch_hz` while preserving raw `frame_rms_db`); identical repeating bars give **`adjacent_bar_sim === 1.0`** while unrelated broadband bars drop `< 0.35`, and Verse→Drop even `8×8` checkerboard yields **`argmax(novelty) == b_drop`** with `novelty[b_drop] > novelty[b_drop - 1]` and `novelty[b_drop] >= 1.5`; `compute_audio_ssm(None, beat_grid, spectral=spectral)` works with zero audio decode; `band_flux_4` has exact `(T, 4)` length & `0.0 ms` alignment; short `< 80 ms` redline & negative-`t_0` bars yield zero `NaN`; `n_bars == 1`, `< 5`-bar & silent audio finite; `melody_pitch_hz` monotonic across `C4→C6` (no `B→C` wrap jump!).
2. **`audio_salience.py`, `build_audio_sidecar.py`, & Layer-A `diagnostics.py`**: Brickwalled loud track (`85%` at `-8 dBFS`) keeps `active_mask == True` on body and `False` on `-35 dBFS` breakdown; dead-band P95 floor prevents silent-band amplification; click-train `peak_times_ms` mean alignment error `< 2.0 ms`; `AudioSalience.frame_rms_db` enables cached `waveform=None` `compute_offline_diagnostics` with **bit-exact cold-vs-cached `pr_corr` parity**; `build_audio_sidecar.py` synthetic end-to-end test emits `(chart_id, pr_corr, is_pitch_relevant)` & warms `salience/` + `ssm/` caches; `layer_consistency` ignores silent/air rows and stays `∈ [0, 1]`; interior `max_active_gap_beats` is immune to loud unmapped intros (`boundary_uncovered_beats` captures intro/outro separately); `±2 ms`-jittered 1-bar loop across `>= 4` bars gives `mechanical_loop_bars >= 4` (verifying `floor()` + `beat_to_ms` fix!); `illegal_snap_flip_rate` detects contiguous `1/6 ↔ 1/8` flips without bridging distant bars; `pr_corr` ignores `65.0 Hz` silence-floor frames; `240 BPM` staircases & `180 BPM` trills score `anchor_excess_ratio == 0.0` while `> 2` single-stream jacks flag `> 0`; flat-hitsound/empty/1-note/negative-`start_ms` charts produce zero `NaN`; infinite `1/4` vibro fails `minijack_spacing_ok` (`< 0.1`); standard trill `0->1->0->1` gives `wrist_degen_ratio == 0.0`; `285 ms` 1-beat LN at 210 BPM gives `stub_ln_count == 0`; `analyze_sunny_rebirth(..., od=8.0)` matches Wave-1 `sanitize_notes_for_sunny`; `osu_mania_sr is None` when `osu_text is None`; zero gradients created.
3. **`keysound_render.py`**: Valid `48 kHz` stdlib `wave` PCM16 headers (mono `keysound_only` with `+ 500 ms` tail & 2-ch `stereo_ab` zero-padded without truncation + `+24 dB` silence gain cap), peak `<= 0.99`, drops `start_ms < 0`, raises `ValueError` on invalid `mix` or `stereo_ab` without `original_waveform`, additive hitsound layering, deterministic across calls.
4. **`compute_hard_vetoes` (`grpo_reward.py`)**: Exact `0.0` at `== P99` for interior `active_hole`, `boundary_uncovered`, and `mechanical_loop`; early-`<EOS>` truncated chart fires `veto_active_hole > 0` via `boundary_uncovered_p99_beats`; `veto_mechanical_loop` fires ONLY when `adjacent_bar_sim < 0.80`; `veto_stub_ln` fires on `PURE_RICE` `ln_count > 0` and `is_generated_v4_rc=True` stubs without falsely vetoing human `DECO_LN`.
5. **8 Corruption Families & `CraftCriticV4`**: All 8 `CORRUPTION_FAMILIES` produce collision-free non-empty corruptions (including #1 50/50 joint shift with `ssm_beat_grid=neg.beat_grid`, #2 `3.0–8.0`-beat hole, #4 PR inversion gated strictly to `is_pitch_relevant`, #7 matched-cardinality strongly-absent swap with symmetric dropout disabled, #8 `cluster_id_B != cluster_id_A` + `AudioSSMResult_B` bar-projected onto `BeatGrid_A` & tiled bar-boundary fallback — asserting `bar_broadcast_ssm` step alignment with `chart.beat_grid` on both `pos` and `neg`!); `log2_pitch_norm` + `pitch_valid` preserve pitch across staccato rests; hitsound/volume edits yield **bit-identical** Critic logits; `T = 0` & `T > 36,100` raise `ValueError` (`T = 36,001` passes); unified `sunny_sr` FiLM & `UNK` dropout work cleanly; `from_checkpoint(..., weights_only=True)` round-trips identically with plain-dict `"config"` and calibrated `"temperature"`.
6. **`GrpoRewardEngine`, `FeatureCache` & `validate_real_charts.py`**: `CalibrationConfig.to_json/from_json` round-trip (`boundary_uncovered_p99_beats`, 18-key `layer_a_quantiles` excluding `osu_mania_sr`, `dan_median_sunny_sr` aggregated from `sidecar_v4.parquet`); rejects `gate_passed == False`, wrong `schema_version`, or tampered raw-file `critic_ckpt_sha256`/`calibration_config_sha256` with `RuntimeError`; enforces `split == "val"` on `v3_manifest` (`is_generated_v4_rc=False` on human, `True` on v3) & unconditional `|median_offset| <= 5.0 ms` on Gate #5 (`--min-*-pairs` overrides in synthetic test); verifies `min_soft(eps=1e-4) ∈ [0, 1]`, `GrpoRewardOutput.diagnostics` populated, `FeatureCache` `cache_version` invalidation, wb-handle atomic `savez_compressed`, & `float32` `band_flux`, and zero NPS inputs.
7. **Latency & Isolation**: Shared-spectral `compute_audio_ssm + diagnostics + keysound_render < 2.0 s` CPU on 3-min track; static AST test asserts zero `ncps`, `beat_this`, or `v4.model` imports in `v4/eval/` and `v4/audio_ssm.py`.

---

## 8. Success Criteria & Boundaries

- **Success Criteria**:
  1. `eval_real_chart_gate.json["gate_passed"] == True` on out-of-sample `val` (all 5 hard pass criteria met with `train`-calibrated thresholds and sealed `benchmark_holdout`).
  2. Local CPU latency: shared-spectral `audio_ssm + diagnostics + keysound_render < 2.0 s` per 3–4 min song; cached-salience GRPO `score_rollout < 0.4 s`.
  3. `100%` of `tests/v4/test_eval_and_grpo.py` pass with zero writes to `C:`.
- **Always**: Re-run `validate_real_charts.py` whenever any metric, threshold, or Critic checkpoint changes; keep `benchmark_holdout` sealed out of Critic training and calibration.
- **Ask First**: Adding any new reward term to `grpo_reward.py` or loosening the `>= 95%` win-rate gates.
- **Never**: Include NPS as a reward target; bypass `GrpoRewardEngine.from_verified_gate` hash checks; feed hitsound/volume into `CraftCriticV4`; write temp files to `C:`.

---

## 9. Alternatives Considered

| Choice | Rejected Alternative(s) | Why Rejected |
| :--- | :--- | :--- |
| **6-block ConvNeXt (`chart RF = 7.6 s + song-wide SSM`) + Dual MIL `CraftCriticV4`** | 4-block `1.82 s` RF / Wave-3 `ContinuousLiquidScan` / mean-only pooling | `1.82 s` RF cannot see multi-bar loops; Wave-3 scan creates a DAG cycle; mean-only pooling dilutes localized 3-beat holes `100×`. |
| **Feature-axis-centered group L2 (`1/sqrt(2)`) in `compute_audio_ssm`** | Cross-bar Z-norm OR uncentered non-negative L2 | Cross-bar mean subtraction zeroes identical bars (`adjacent_bar_sim = 0.0`); uncentered non-negative L2 compresses unrelated broadband bars to `~0.94`, blinding loops & novelty! |
| **FFT-bin `C4–B6` centroid for `melody_pitch_hz`** | Folded 12-band chroma centroid | Folded chroma has no scalar Hz frequency and creates `B→C` octave-wrap discontinuities corrupting `pr_corr`. |
| **Startup-verified `GrpoRewardEngine.from_verified_gate`** | Per-rollout JSON/hash check with `verify_gate=False` flag | Eliminates hot-path I/O overhead and removes any accidental bypass of the Real-Chart Validation Gate. |

---

## 10. Risks & Mitigations

| Risk | Likelihood / Impact | Mitigation |
| :--- | :--- | :--- |
| **On-policy GRPO Goodhart-hacks frozen `CraftCriticV4`** | Medium / High | GRPO is strictly on-demand post-SFT; `GrpoRewardOutput.diagnostics` feeds Wave-3 GRPO's **online Layer-A divergence kill-switch** (aborting if `prec_no_air` drops below human `P10`, or `anchor_excess_ratio`/`wrist_degen_ratio`/`max_active_gap_beats` exceed human `P90`) + `boundary_uncovered_p99_beats` blocks early-`<EOS>` truncation. |
| **Brickwalled EDM makes `active_mask` empty or MP3 offset blurs OOD drift** | High / High | Upper-loudness anchor `P90 - 18 dB` (`-50 dBFS` floor) guarantees loud bodies stay active; Gate #5 evaluates un-mutated `±20 ms` OOD drift strictly on naturally in-sync `val` songs (`|median(nearest_peak_ms - r_t)| <= 5.0 ms` unconditionally, logging `.mp3` vs `.ogg`/`.wav` offset bias). |
| **Critic learns Dan/Tech vs Ranked hitsound or condition shortcut** | High / High | Hitsound/volume strictly excluded (verified by bit-identical logit test); unified `sunny_sr` FiLM + symmetric `±5 ms` `BeatGrid` jitter + symmetric #7 dropout prevent `(dan, sunny)` and grid-alignment shortcuts. |
| **`G=6` GRPO rollouts or `Studio` bottlenecked by duplicate 48 kHz STFT** | High / Medium | Single chunked dual-res `100 Hz` `SharedSpectralFeatures` pass (`< 80 MB` RAM) passed to `audio_ssm`, `audio_salience`, and `diagnostics`. |

---

## 11. Out of Scope (Deferred)

- LN-specific release timing & LN-rice spacing craft rewards (deferred to v4.1 `v4-HB` delta spec).
