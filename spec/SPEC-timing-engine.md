# Spec: Timing Engine (`timing-engine`) — V4

> **Capability Map ID**: `timing-engine`  
> **Depends On**: None (Wave 1; core library has zero dataset/PyTorch dependency; optional offline benchmark script lives in `scripts/benchmark_timing_v4.py` and runs post-`canonical-dataset`)  
> **Consumers**: `eval-and-grpo`, `liquid-v4-model`, `studio-inference`

---

## 1. Objective

Deliver a deterministic, pure-CPU, sub-second **ArrowVortex-grade non-causal constant-BPM, downbeat & offset tracker** (with non-circular variable-BPM drift warning) plus an exact continuous `float64` **`BeatGrid`** coordinate system (supporting multi-redline `.osu` ground truth) for 4K rhythm game audio (EDM, BMS, J-Core, Speedcore, Rock, Instrumental), with **zero `beat_this` usage anywhere inside `src/liquid_mania/v4/`** (legacy v3 code under `src/liquid_mania/inference/` remains untouched per `capability-map.md §4`).

Why this exists: `beat_this` failed chronically on high-BPM electronic/BMS tracks. Existing pure-NumPy global comb verification in `src/liquid_mania/protocol/timing.py:458–764` (`_eval_bpm_comb_curve`, `_circ_phase_dist_ms`, FFT autocorrelation seeder) already proved `< 150 ms` CPU speed on 210 BPM tracks, but ran at `10 ms` hops and lived inside a `torch`-importing package. In v4, we port and upgrade its proven pure-NumPy beat-normalized `bincount` comb primitives into a standalone, `torch`-free `v4/timing/` package (`< 0.8 s` typical, `< 1.0 s` hard gate, `0 MB` VRAM).

---

## 2. Tech Stack

- Python `>=3.10`, NumPy, **SciPy (`scipy>=1.11`, added to `pyproject.toml` in Wave 1; used for `scipy.signal.find_peaks` and `scipy.ndimage.uniform_filter1d`)**
- Canonical Input: 1D `float32` mono waveform + `sample_rate` (`48,000 Hz` canonical v4 rate; sample-rate-agnostic millisecond parameterization supports `8–192 kHz` cleanly)
- Offline benchmark/regression harness (`scripts/benchmark_timing_v4.py`, outside runtime `src/`): `ffmpeg`, `pyarrow`, and Wave-1 `v4.dataset.audio_loader.AudioLoader(mode="local_ref", ...)` (reusing unified `lazer` + `extra_blobs` path resolution!)
- **Zero PyTorch / `torchaudio` / `ncps` / `beat_this` / `v4.dataset` dependency inside `src/liquid_mania/v4/timing/` (`0 MB` VRAM, pure CPU)**

---

## 3. Public API Contracts & Algorithm Specification

### 3.1 Data Contracts & `BeatGrid` (`src/liquid_mania/v4/timing/interface.py`)

```python
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Literal, Sequence
import numpy as np

@dataclass(frozen=True)
class RedLine:
    time_ms: float           # exact float64 downbeat / measure anchor (may be < 0.0 for .osu lead-ins)
    bpm: float               # beats per minute (> 0.0, finite)
    meter: int = 4           # time signature numerator (>= 1)

    def __post_init__(self) -> None:
        if not (math.isfinite(self.time_ms) and math.isfinite(self.bpm) and self.bpm > 0.0):
            raise ValueError(f"Invalid RedLine(time_ms={self.time_ms}, bpm={self.bpm})")
        if self.meter < 1:
            raise ValueError(f"Invalid RedLine meter={self.meter}")

    @property
    def beat_length_ms(self) -> float:
        return 60000.0 / self.bpm

@dataclass(frozen=True)
class TimingCandidate:
    bpm: float
    offset_ms: float         # downbeat-anchored measure offset in [0.0, meter * beat_length_ms) for detected candidates (incl. partial overrides); verbatim user_offset_ms ONLY for full (user_bpm + user_offset_ms) override
    score: float             # unified alignment * prior score in [0.0, 1.0] (raw alignment score on user_bpm-only override; 1.0 on full override)

@dataclass(frozen=True)
class TimingResult:
    red_lines: tuple[RedLine, ...]           # >= 1 red line, strictly increasing time_ms
    primary_bpm: float                       # red_lines[0].bpm (constant-BPM tracker in v4.0)
    primary_offset_ms: float                 # red_lines[0].time_ms (downbeat-anchored unless user_offset_ms is supplied, in which case verbatim user_offset_ms)
    confidence: float                        # [0.0, 1.0] calibrated absolute score * non-harmonic margin
    is_variable_bpm: bool                    # True iff >=2 temporally adjacent active windows fail phase, inlier, or occupancy stability
    backend: Literal["arrowvortex", "user_override", "degenerate_fallback"]
    candidates: tuple[TimingCandidate, ...]  # top-K (K <= 5), descending score, >= 1.5 BPM NMS separation

    def __post_init__(self) -> None:
        if len(self.red_lines) < 1:
            raise ValueError("TimingResult requires >= 1 RedLine")
        for i in range(1, len(self.red_lines)):
            if not (self.red_lines[i].time_ms > self.red_lines[i - 1].time_ms):
                raise ValueError("TimingResult.red_lines must have strictly increasing time_ms")
        if self.primary_bpm != self.red_lines[0].bpm or self.primary_offset_ms != self.red_lines[0].time_ms:
            raise ValueError("TimingResult primary_bpm/primary_offset_ms must match red_lines[0]")

    def to_beat_grid(self) -> BeatGrid: ...

class BeatGrid:
    """Immutable, pure-float64 continuous beat-time coordinate mapper (scalar AND vectorized np.ndarray).
    Strictly a pure function of `red_lines` (zero hidden override state!)."""
    red_lines: tuple[RedLine, ...]

    @classmethod
    def from_red_lines(cls, red_lines: Sequence[RedLine]) -> BeatGrid:
        """Stable-sorts by time_ms; deduplicates identical time_ms (last-wins); raises ValueError if empty."""

    @classmethod
    def from_timing_points(cls, rows: Sequence[dict | object]) -> BeatGrid:
        """Accepts Mapping rows or LosslessTimingPoint dataclasses; filters uninherited==True, math.isfinite(time_ms),
        math.isfinite(bl) and bl >= 30.0 (enforcing 0.0 < 60000.0/bl <= 2000.0 BPM and defending against subnormal
        float overflow or extreme SV-gimmick redlines that would overflow int32 bar indices or OOM downstream O(n_bars^2)
        SSM!), clamps meter = 4 if int(meter) <= 0 else int(meter) BEFORE constructing RedLine, sorts stably by
        (time_ms, tp_order) when tp_order is present (last-wins on duplicate time_ms); raises ValueError if empty."""

    # Scalar OR 1D float64 np.ndarray -> float/int OR 1D float64/int32 np.ndarray (< 1 ms for L = 42,000; int64 internal bar accumulation):
    def ms_to_beat(self, t_ms: float | np.ndarray) -> float | np.ndarray: ...
    def beat_to_ms(self, beat: float | np.ndarray) -> float | np.ndarray: ...
    def bar_index(self, t_ms: float | np.ndarray) -> int | np.ndarray: ...      # int32 array covering [0, +inf)
    def beat_in_bar(self, t_ms: float | np.ndarray) -> float | np.ndarray: ...  # strictly in [0.0, meter) EVERYWHERE!
    def meter_at(self, t_ms: float | np.ndarray) -> int | np.ndarray: ...       # int32 array: active segment meter m_i (m_0 for t < t_0)

    # Bar-boundary utilities for Wave-2 audio_ssm.py:
    def num_bars(self, duration_ms: float) -> int: ...                          # raises ValueError if not math.isfinite(duration_ms); 0 if <= 0.0, else bar_index(duration_ms - 1e-6) + 1
    def bar_bounds_ms(self, bar_idx: int) -> tuple[float, float]: ...           # raises ValueError if bar_idx < 0; gap-free partition of [t_bar0, +inf)

    # Immutable training augmentation transforms (raise ValueError on non-finite / <=0 rate or factor, or non-finite delta_ms):
    def scale_tempo(self, rate: float) -> BeatGrid: ...        # time_ms /= rate, bpm *= rate
    def shift_offset(self, delta_ms: float) -> BeatGrid: ...   # pure time_ms += delta_ms (Wave-3 indexes cached 1.0x AudioSSMResult via unaugmented base_grid.bar_index!)
    def scale_octave(self, factor: float) -> BeatGrid: ...     # bpm *= factor

    def base_beat_grid_hash(self) -> str:
        """Deterministic 16-hex SHA-256 of canonical UTF-8 '\\n'-joined lines
        f'{round(t, 3) + 0.0:.3f},{round(bpm, 4) + 0.0:.4f},{meter}' (normalizing -1e-9 / -0.000 -> 0.000)."""
```

### 3.2 Detector & Shared Flux API (`src/liquid_mania/v4/timing/arrowvortex.py` & `flux.py`, re-exported by `v4/timing/__init__.py`)

```python
# src/liquid_mania/v4/timing/flux.py (shared band constants & pure Parseval power-to-flux primitive reused by Wave-2 audio_ssm.py!)
FLUX_BANDS_HZ: tuple[tuple[float, float], ...] = (
    (30.0, 160.0), (160.0, 600.0), (600.0, 2500.0), (2500.0, 16000.0),
)

def compute_4band_log_features_from_power(
    power: np.ndarray,              # (T, F) float32/float64 coherent-gain Hann power |rfft(frame*win)|^2 / sum(win)^2
    freqs_hz: np.ndarray,           # (F,) float64 FFT bin frequencies (nyq = float(freqs_hz[-1]))
    *,
    prev_log_energy: np.ndarray | None = None,  # (4,) float32 chunk boundary carry
) -> tuple[np.ndarray, np.ndarray]:
    """Pure, framing-agnostic helper reused directly inside Wave-2 extract_shared_100hz_features (zero duplicate STFT,
    zero +30.72 ms skew!). Computes Parseval-equivalent physical band power E_b = (4.0 / 3.0) * sum_{k in [f_lo, min(f_hi, nyq))} power[t, k]
    (100% invariant across sr in [8k, 192k], win=1024 timing, and n_fft=2048 Wave-2!; 0.0 for empty bands; T==0 -> ((0,4),(0,4))),
    band_log_energy = log1p(100.0 * E_b), and half-wave-rectified temporal diff band_flux (frame 0 = 0.0 if no carry).
    Returns (band_log_energy: float32[T, 4], band_flux: float32[T, 4])."""

# src/liquid_mania/v4/timing/arrowvortex.py
class ArrowVortexTimingEngine:
    def analyze(
        self,
        waveform: np.ndarray,          # 1D float32 mono
        sample_rate: int,              # 8000 <= sample_rate <= 192000
        *,
        bpm_range: tuple[float, float] = (70.0, 320.0),   # wide default covers Speedcore out-of-the-box!
        user_bpm: float | None = None,                    # finite, 20.0 <= user_bpm <= 600.0 (bypasses bpm_range)
        user_offset_ms: float | None = None,              # finite, |user_offset_ms| <= max_duration_sec * 1000.0
        max_duration_sec: float = 360.0,                  # > 0.0; raises ValueError if audio exceeds cap
    ) -> TimingResult: ...
```

### 3.3 Exact `BeatGrid` Pre-Redline & Multi-Redline Mathematics (Zero Contradictions)

Let sorted, deduplicated uninherited red lines be $\{(t_i, \text{bl}_i, m_i)\}_{i=0}^{R-1}$ with cumulative segment start beats $B_0 = 0.0$, $B_i = B_{i-1} + (t_i - t_{i-1}) / \text{bl}_{i-1}$:
1. **Continuous Bijection (`ms_to_beat` / `beat_to_ms`)**:
   - For $t < t_0$: $b(t) = (t - t_0) / \text{bl}_0 < 0.0$ (inverse $t(b) = t_0 + b \cdot \text{bl}_0$; `ms_to_beat(t_0) == 0.0` always preserved!).
   - For $t_i \le t < t_{i+1}$ ($t_R = +\infty$): $b(t) = B_i + (t - t_i) / \text{bl}_i$ (strictly increasing bijection).
2. **Non-Negative Bar-Index Origin `t_bar0`, Monotonic `beat_in_bar`, & Gap-Free `bar_bounds_ms`**:
   - **Branchless ULP-Safe Bar-0 Anchor Covering `[0, +∞)` (100% Pure Value-Object)**: Let `s0` be the first segment overlapping `[0, +∞)` (smallest index `i` with `t_{i+1} > 0.0`, where `t_R = +∞`; advancing past strictly negative segments `t_{i+1} <= 0.0` guarantees zero phantom negative bars even on multi-negative-redline `.osu` files, while `ms_to_beat` retains all redlines!). With `bar_len = m_{s0} * bl_{s0}`: compute the unified branchless shift **`k_shift = math.floor(-t_{s0} / bar_len + 1e-9)`** (when `s0 < R - 1` and `k_shift > 0`, cap `k_shift = min(k_shift, max(0, math.floor((t_{s0+1} - t_{s0}) / bar_len - 1e-9)))`), setting **`t_bar0 = t_{s0} + k_shift * bar_len`**. The `+1e-9` ULP guard prevents `scale_tempo` float64 rounding from prepending phantom bars at `t_0 = k * bar_len` while guaranteeing `t_bar0 <= 0.0 < t_bar0 + bar_len` unconditionally everywhere! (`BeatGrid` holds zero hidden override state: `shift_offset(delta_ms)` validates `math.isfinite(delta_ms)` and shifts `red_lines` purely, while Wave-3 `dataset.py` indexes cached `1.0×` `AudioSSMResult` via unaugmented `base_grid.bar_index(t_note)`.)
   - **Segment Bar Origins**: For all `i <= s0`, `bar_i = 0` (bar `0` anchored at `t_bar0`); for `i = s0 + 1`, `bar_{s0+1} = max(1, ceil((t_{s0+1} - t_bar0) / (m_{s0} * bl_{s0}) - 0.02 / m_{s0}))` (`int64` accumulation); for `i >= s0 + 2`, `bar_i = bar_{i-1} + max(1, ceil((B_i - B_{i-1}) / m_{i-1} - 0.02 / m_{i-1}))` (the `0.02`-beat tolerance eliminates zero-frame phantom micro-bars from integer-ms `.osu` redlines!).
   - **`bar_index(t)`, `meter_at(t)`, & `beat_in_bar(t)`**:
     - `meter_at(t)` uniformly returns the active segment's meter `m_i` (`m_0` for `t < t_0`, `m_i` for `t_i <= t < t_{i+1}`).
     - For $t < t_{\text{bar0}}$: `bar_index(t) = 0`, `rem = ((t - t_i) / bl_i) % m_i` (using active segment `i`, or `0` for `t < t_0`), `beat_in_bar(t) = np.where(rem >= m_i, 0.0, rem)` (fixes IEEE-754 `(-1e-17) % m == m`!).
     - For segment $i = s_0$ ($t_{\text{bar0}} \le t < t_{s_0+1}$): let $\Delta b_{\text{eff}} = (t - t_{\text{bar0}}) / \text{bl}_{s_0} \ge 0$; for segment $i > s_0$ ($t_i \le t < t_{i+1}$): $\Delta b_{\text{eff}} = (t - t_i) / \text{bl}_i \ge 0$. Set `raw_bar = bar_i + floor(Δb_eff / m_i)`. If $i < R - 1$ AND `raw_bar > bar_{i+1} - 1` (integer-ms segment overhang), clamp **`bar_index(t) = bar_{i+1} - 1`** AND clamp **`beat_in_bar(t) = np.nextafter(float(m_i), 0.0)`** (preventing backward wrap from `3.9999` to `0.00015` inside the same bar!); otherwise `bar_index(t) = raw_bar`, `rem = Δb_eff % m_i`, `beat_in_bar(t) = np.where(rem >= m_i, 0.0, rem)`.
   - **`num_bars(duration_ms)`**: raises `ValueError` if `not math.isfinite(duration_ms)`; returns `0` if `duration_ms <= 0.0`, else `int(bar_index(duration_ms - 1e-6)) + 1`.
   - **`bar_bounds_ms(bar_idx)`**: raises `ValueError` if `bar_idx < 0`; finds segment `i >= s0` with `bar_i <= bar_idx < bar_{i+1}` (`bar_R = +inf`), sets `anchor = t_bar0 if i == s0 else t_i`, `t_start = anchor + (bar_idx - bar_i) * m_i * bl_i`, and **`t_end = t_{i+1}` directly when `i < R - 1 and bar_idx == bar_{i+1} - 1`, else `t_start + m_i * bl_i`** — guaranteeing an exact gap-free, overlap-free partition of `[t_bar0, +∞)`!

### 3.4 Core Algorithm: Upgraded ArrowVortex Beat & Downbeat Tracker (`arrowvortex.py`)

Upgrades the proven `< 150 ms` pure-NumPy global comb primitives in `src/liquid_mania/protocol/timing.py:458–764` with full mathematical soundness *(numeric DSP constants below are initial defaults tunable during Phase-4 50-song `val` calibration; public contracts & SLAs remain locked)*:
1. **Strict Input Validation & Degenerate / Override Precedence**:
   - Validate 1D finite (`np.isfinite`) `waveform`, `8000 <= sample_rate <= 192000`, `max_duration_sec > 0.0`, `len(waveform) / sample_rate <= max_duration_sec` (raising `ValueError` on overflow — DoS guard!), `20.0 <= bpm_range[0] < bpm_range[1] <= 600.0`, and finite bounds on `user_bpm ∈ [20.0, 600.0]` / `|user_offset_ms| <= max_duration_sec * 1000.0`.
   - **Full Override Short-Circuit**: If BOTH `user_bpm` and `user_offset_ms` are supplied, immediately return `TimingResult(red_lines=(RedLine(user_offset_ms, user_bpm, 4),), primary_bpm=user_bpm, primary_offset_ms=user_offset_ms, confidence=1.0, is_variable_bpm=False, backend="user_override", candidates=(TimingCandidate(user_bpm, user_offset_ms, 1.0),))` (even on short/silent test fixtures).
   - **Degenerate Guard & Partial Override Precedence**: If `duration_sec < 5.0` or `len(waveform) < win` or global RMS `< 1e-5` (or Step 2 yields `< 4` onset peaks, e.g., pure sine drone): if neither override is set, return `backend="degenerate_fallback"` (`120.0 BPM, offset=0.0, confidence=0.0, is_variable_bpm=False, candidates=()`); if a **partial override** (`user_bpm` only or `user_offset_ms` only) IS supplied on degenerate audio, preserve the user-supplied value (`(user_bpm, 0.0)` or `(120.0, user_offset_ms)`) with `confidence=0.0, is_variable_bpm=False, backend="user_override", candidates=()`.
2. **Sample-Rate-Invariant Chunked 4-Band Flux (`flux.py`, `< 50 MB` RAM)**:
   - Pin `win_ms = 20.0`, `hop_ms = 5.0`, `next_pow2(n) = 1 << (max(1, n) - 1).bit_length()`, `win = next_pow2(round(win_ms / 1000.0 * sr))` (`1024` @ 48 kHz), `hop = max(1, round(hop_ms / 1000.0 * sr))` (`240` @ 48 kHz), uncentered framing (`center=False`, `n_frames = (len(x_norm) - win) // hop + 1`), and `np.hanning(win)`. Normalize waveform by `max(global_rms, 1e-6)` so flux and track-relative activity are level-invariant across `-36..0 dBFS`; compute unwindowed per-frame RMS `norm_frame_rms = sqrt(mean(frame ** 2))` and **`3.5 s` macro linear-energy RMS envelope `macro_rms_db = 10.0 * log10(max(uniform_filter1d(norm_frame_rms ** 2, size=max(1, round(3.5 * fps)), mode="nearest"), 1e-12))`** (keeps empty beats active on clean synthetic click tracks down to `bpm_min = 20.0` while masking `>= 10–20 s` silent breakdowns cleanly!).
   - Run frame-index chunked (`[n_start, n_end)` over `~10 s` blocks) `np.hanning(win)` STFT with prior-frame `band_log_energy` carry, coherent-gain power `P[t, k] = |rfft(frame * hann)|^2 / (sum(hann) ** 2)`, and `compute_4band_log_features_from_power` (Parseval-equivalent band sum `E_b = (4.0 / 3.0) * sum P[t, k]`, truly invariant across `sr ∈ [8k, 192k]`, `win=1024`, and Wave-2 `n_fft=2048`!).
   - **Impulse-Calibrated Timestamp Alignment**: Shift frame timestamps by the rising-edge offset `t_n = (n * hop + 0.72 * win) / sr * 1000.0` (verified on multi-sub-hop click trains: `< 1.0 ms` mean / `< 1.5 ms` max individual peak error, `< 0.5 ms` WLS click-train offset!).
   - Combine 4 bands with weights `[0.35, 0.25, 0.25, 0.15]` (retaining `O_low = F_0` and `band_log_energy`), subtract centered `150 ms` `uniform_filter1d` local mean + half-wave rectify (`O = max(0, O_raw - local_mean)`). Compute unfiltered local maxima `O_local_max = O[find_peaks(O)[0]]`; if `len(O_local_max) == 0`, trigger degenerate guard. Pick peaks via `scipy.signal.find_peaks` (`40 ms` refractory) above **`max(median(O) + 1.5 * 1.4826 * MAD(O), 0.15 * P95(O_local_max), 0.05)`** (computing `median`/`MAD` over **ALL frames `O`**, NOT `O_pos` — so 100% of uniform click-train impulses pass cleanly while pure `440 Hz` sine ripples stay blocked below `0.05`!) with 3-point parabolic sub-frame `t_p` and discrete height `w_p = O[idx]`.
3. **Fast 1-Way Beat-Grid Tempo Search & WLS Refinement (`< 350` Evals, `< 150 ms` CPU, Zero `2×` Offbeat Doubling!)**:
   - **Bounded FFT Autocorrelation Seeder (`O(N log N)`)**: Compute FFT onset autocorrelation over lags `[max(2, floor(fps * 60 / bpm_max)), min(N // 2, ceil(fps * 60 / bpm_min))]`, pick top-12 peaks (`distance >= 2`) + parabolic sub-lag interpolation × `{0.5, 1.0, 2.0}`, filtered strictly to `[bpm_min, bpm_max]` (if empty, generate `>= 1` uniform seed across `[bpm_min, bpm_max]` at `<= 2.0 BPM` spacing, falling back to `[(bpm_min + bpm_max) / 2.0]` when `bpm_max - bpm_min < 2.0`).
   - **Monotonic Partial-Credit `P_subdiv(c = 0.60)` Scoring**: For any candidate `(bpm, φ)` (`φ*(bpm)` found in `O(N_p + M)` via single-`σ` `M = 200` `bincount` circular Gaussian convolution, `σ = 9 ms` coarse / `5 ms` fine):
     - Define **`w_near(t_n) = max_{p: |t_p - t_n| <= tol} w_p`** (`0.0` if none, `tol = min(25.0, 0.12 * bl)` ms) and **candidate-invariant strong-peak reference `ref_w = max(P90(w_p), 1e-6)`** (evaluated over all detected peaks `w_p` in the window — immune to `4×` hi-hat `P75` collapse!).
     - **`P_subdiv(c = 0.60)`**: weight on-beat hits (`|t_p - (φ + k*bl)| <= tol`) by `1.0` and half-beat-only hits (not on-beat, within `±tol` of `φ + (k + 0.5)*bl`) by **`0.60`**: `P_subdiv = (sum_beat w_p + 0.60 * sum_halfbeat_only w_p) / max(sum_all w_p, 1e-6)` (cleanly breaks `1×` vs `2×` ties monotonically without any post-hoc odd/even flip!).
     - **`R_occ`**: mean over active grid beats (**`macro_rms_db(t_n) > -30.0`**, nearest clamped frame inside the evaluation window) of clamped hit weight `min(1.0, w_near(t_n) / ref_w)` (`0.0` if 0 active beats);
     - Base alignment **`F1_grid(bpm, φ) = 2 * P_subdiv * R_occ / max(P_subdiv + R_occ, 1e-6) ∈ [0, 1]`** (algebraically verified with `σ_hi = 0.85` prior below: `300 BPM` four-on-the-floor `0.931 > 0.889`, `240 BPM` kick-snare `0.961 > 0.899`, `210 BPM` kick-snare `0.947 > 0.865`, `120–140 BPM` `r = 0.50` offbeat hi-hats `0.929 >> 0.857` [natural crossover `r ≈ 0.69`], `105 BPM` clicks `0.959 >> 0.667`, and 4 isolated clicks in 3 min `R_occ ≈ 0.01 → F1 ≈ 0.02`!).
   - **Zero-Smear 1-Way Refinement (`< 350` Evals → `< 150 ms` CPU!)**:
     1. Screen deduplicated AC seeds and run a coarse local sweep (`±max(2.0, 0.025 * seed_bpm)` @ `0.20 BPM`) on the highest-salience contiguous **`min(15.0, dur)`** window (maximized by `sum(O)`, zero `60 s` phase smear!) using single-`σ` (`9 ms`) `F1_grid` → apply **`>= 1.5 BPM` NMS** to keep **top-6 seeds**;
     2. Run narrow local polish `±0.40 BPM @ 0.05 BPM` on `min(60.0, dur)` around each of the top-6 seeds (`~102` evals);
     3. Run **3 iterations of closed-form `O(N_p)` full-track WLS beat-line fit** on each top-6 seed (`tol = min(25.0, 0.12 * bl)` on iter 1, `15.0 ms` on iters 2–3; `n_p = round((t_p - phi) / bl)`, weighted OLS of `t_p` on `n_p` with weights `w_p`: `bl_fit = sum(w*(n-n_bar)*(t-t_bar)) / sum(w*(n-n_bar)^2)`, `phi_raw = (t_bar - bl_fit * n_bar) % bl_fit`, `phi_fit = 0.0 if phi_raw >= bl_fit else phi_raw`; skipped if `< 2` distinct inlier beat indices, `denom <= 1e-12`, `not math.isfinite(bl_fit) or bl_fit <= 0.0`, or `60000.0 / bl_fit ∉ bpm_range`), then keep the **top-4 WLS-refined candidates**;
     4. Expand those WLS-refined **top-4** across harmonic ratios `R = {0.5, 2/3, 3/4, 1.0, 4/3, 3/2, 2.0}` (filtering strictly to `bpm_range`, deduplicating within `0.5 BPM`) and run **2 full-track WLS iterations** per in-range harmonic (total budget `< 350` comb evaluations, `< 150 ms` CPU!).
4. **Harmonic Disambiguation & Calibrated Confidence**:
   - **Piecewise Flat-Top Plateau Prior (`σ_hi = 0.85`)**: Let `lo = max(115.0, bpm_min)`, `hi = min(240.0, bpm_max)`. If `lo >= hi`, `prior(bpm) = 1.0`; else `prior(bpm) = 1.0` on `[lo, hi]`, `exp(-0.5 * (log2(bpm / lo) / 0.45)^2)` for `bpm < lo`, and `exp(-0.5 * (log2(bpm / hi) / 0.85)^2)` for `bpm > hi` (`prior(300) = 0.931`).
   - Score every refined unique candidate directly on the full track via **`candidate_score = clamp(F1_grid(bpm, φ) * prior(bpm), 0.0, 1.0)`** (zero post-hoc odd/even promotion gate!).
   - Run `>= 1.5 BPM` NMS to select top-`K <= 5` `candidates`, and compute `confidence = clamp(score_top1 * clamp(0.5 + 2.0 * (score_top1 - score_top2_non_harmonic), 0.0, 1.0), 0.0, 1.0)` where `score_top2_non_harmonic` excludes any candidate in the full Step-4 pool satisfying `min_{r in R} abs(b / (r * bpm_top1) - 1.0) <= 0.03` (`0.0` if none).
5. **Global Phase Polish & Phase-Sensitive Downbeat Lock Across All Top-`K` `candidates` (`meter = 4`)**:
   - For fixed-slope `user_bpm` overrides (and optional final phase polish on candidates), refine `φ ∈ [0, bl)` via **5 iterations of Gaussian-weighted circular mean-shift** (`σ = 5.0 ms`: `d_p = signed_circ_dist_ms(t_p, φ, bl)`, `k_p = exp(-0.5 * (d_p / 5.0)^2)`, `φ_raw = (φ + sum(w_p * k_p * d_p) / max(sum(w_p * k_p), 1e-12)) % bl`, `φ = 0.0 if φ_raw >= bl else φ_raw`; `O(N_p)`, `< 0.05 ms` precision!).
   - Run the downbeat lock on **all top-`K` `candidates`**: partition interior beats `1 <= n <= N_beats - 2` (truncated to complete 4-beat bars `(N_interior // 4) * 4`; if **`N_beats < 6`** [`< 4` interior beats], skip rotation and set **`d* = 0`**!) into $d \in \{0, 1, 2, 3\}$ (`n ≡ d mod 4`). Compute low-band kick onset `O_low(t_n)` (max within `±25 ms`) and **coarse inter-beat timbral change `Δ_spec(t_n)`** (L1 distance between mean `band_log_energy` over `[t_n, t_n + bl]` vs `[t_n - bl, t_n]`, zero second STFT!), robustly normalize each series by `max(P95, 1e-6)`, and pick `d* = argmax_d mean_{n ≡ d} (0.6 * O_low_norm + 0.4 * Δ_spec_norm)` → `candidate.offset_ms = phi + d* * bl` (setting `red_lines[0].time_ms = candidates[0].offset_ms` unless `user_offset_ms` overrides it!).
6. **`O(1)`-Per-Window Non-Circular Drift Warning (Detects Continuous Drift, `150→180`, & `100→200` Switches; Verse/Chorus Safe!)**:
   - Slide full `15.0 s` windows (`start + 15.0 <= dur`, `7.5 s` hop). Compute window loudness in the **linear energy domain** `win_norm_rms_db[w] = 10.0 * log10(max(mean(norm_frame_rms[w]^2), 1e-12))` (preserving `-36..0 dBFS` invariance AND clean synthetic click tracks where frame-level dB averaging fails!). Retain active window $w$ iff `mean_sal(O)[w] >= 0.35 * P75(all_window_sal(O))` AND `win_norm_rms_db[w] > -30.0`. If `< 2` active windows exist (including `5–14 s` clips), set `is_variable_bpm = False`.
   - Per active window $w$, evaluate ONLY the global grid `(pred_bpm, auto_phi)` (`O(1)`, `< 1 ms` total!) at unified tolerance `tol_w = min(15.0, 0.12 * bl)`: compute local circular Gaussian mode `φ_w*` (`M = 200`, `σ = 5 ms`) → `|Δφ_w| = _circ_phase_dist_ms(φ_w*, auto_phi, bl)` (`0.0` if `0` peaks in window), partial-credit subdivision alignment **`P_subdiv_w`** (same `c = 0.60` beat + half-beat formula at `±tol_w`, `0.0` if `0` peaks — immune to 8th-note chorus density!), and local active-beat occupancy **`R_occ_w`** using **window-local `ref_w_w = max(P90(w_p in window w), 1e-6)`** and **`macro_rms_db(t_n) > -30.0`** (immune to quiet-verse vs loud-chorus amplitude contrast!). Compare against **non-diluted upper active-window references** `ref_subdiv = max(P90_active(P_subdiv_w), 0.5)` and `ref_occ = max(P90_active(R_occ_w), 0.5)` (preventing 50/50 split self-dilution!): flag window $w$ iff ANY of: (a) `|Δφ_w| > 15.0 ms` (continuous drift), (b) `P_subdiv_w < 0.65 * ref_subdiv` (`150 → 180` drops sharply below `0.65`!), OR (c) `R_occ_w < 0.65 * ref_occ` (`100 → 200` drops to `0.50 << 0.65` under BOTH 100 and 200 BPM global picks!). Set **`is_variable_bpm = True`** iff `>= 2` **temporally adjacent** (`w` and `w + 1`, never bridged across an inactive breakdown!) active windows are flagged.
7. **Partial User Overrides (Non-Degenerate Audio)**:
   - `user_bpm` only: bypasses `bpm_range`, runs Step 2 (4-band flux + onset peaks) + Step 3 fast phase search `φ*(user_bpm)` → Step 5 circular mean-shift phase refine & downbeat lock → Step 6 drift check (`backend="user_override"`, `confidence = F1_grid(user_bpm, phi)`, `candidates=(TimingCandidate(user_bpm, primary_offset_ms, confidence),)`).
   - `user_offset_ms` only: detects `(pred_bpm, auto_phi)` via Steps 2–5, runs Step 6 drift strictly against auto-detected `(pred_bpm, auto_phi)` (so manual user offset shifts never falsely trigger `is_variable_bpm`!), locks `red_lines[0] = RedLine(user_offset_ms, pred_bpm, 4)`, `backend="user_override"`, retaining detected `confidence`, `candidates` (downbeat-anchored), and `is_variable_bpm`.

---

## 4. Commands

```powershell
# 0. Install Wave-1 deps via uv (.venv has no pip.exe; cache & temp strictly on E:, never C:)
$env:UV_CACHE_DIR = "E:\liquid_mania_v4\tmp\uv-cache"
$env:TEMP = $env:TMP = "E:\liquid_mania_v4\tmp\pip-tmp"
New-Item -ItemType Directory -Force -Path $env:UV_CACHE_DIR, $env:TEMP | Out-Null
uv pip install --python C:\Users\DDyc\.gemini\antigravity\scratch\liquid-mania\.venv\Scripts\python.exe -e ".[dev]"

# 1. Run hermetic unit & regression tests (basetemp strictly on E:, never C:)
C:\Users\DDyc\.gemini\antigravity\scratch\liquid-mania\.venv\Scripts\python.exe -m pytest tests/v4/test_timing_engine.py -q --basetemp=E:\liquid_mania_v4\tmp\pytest

# 2. Optional post-canonical-dataset 50-song val benchmark (benchmark_holdout rejected with ValueError!)
C:\Users\DDyc\.gemini\antigravity\scratch\liquid-mania\.venv\Scripts\python.exe scripts/benchmark_timing_v4.py `
  --canonical-dir E:\liquid_mania_v4\canonical `
  --lazer-dir F:\osufile `
  --split val --limit 50 --seed 42 `
  --out-report E:\liquid_mania_v4\reports\timing_val_benchmark.json
```

---

## 5. Project Structure, File Allowlist & Incremental Build Phases

```text
Modify:
  pyproject.toml                              # Add scipy>=1.11; remove C:-drive addopts="--basetemp=.pytest_tmp"
Create:
  src/liquid_mania/v4/__init__.py             # (Create-if-absent, coordinated with Wave-1 canonical-dataset)
  src/liquid_mania/v4/timing/__init__.py      # Exports RedLine, TimingCandidate, TimingResult, BeatGrid, FLUX_BANDS_HZ, compute_4band_log_features_from_power, ArrowVortexTimingEngine
  src/liquid_mania/v4/timing/interface.py     # Data contracts & exact float64 scalar/vectorized BeatGrid
  src/liquid_mania/v4/timing/flux.py          # Shared pure-NumPy band constants, Parseval power-to-flux helper & internal 5 ms STFT
  src/liquid_mania/v4/timing/arrowvortex.py   # Fast 1-way F1_grid(c=0.60) comb + 3-iter WLS + downbeat lock + O(1) drift warning
  scripts/benchmark_timing_v4.py              # Offline val constant-BPM benchmark harness (outside runtime src/)
  tests/v4/test_timing_engine.py
```

**Incremental Build Phases**: Phase 1 (`pyproject.toml` + `interface.py` + `BeatGrid` tests) → Phase 2 (`flux.py` + click-train calibration & pure-sine floor tests) → Phase 3 (`arrowvortex.py` + synthetic/Speedcore/downbeat/override/drift/edge-case tests) → Phase 4 (`scripts/benchmark_timing_v4.py` 50-song `val` benchmark post-`canonical-dataset`).

---

## 6. Testing Strategy (`tests/v4/test_timing_engine.py`)

1. **`BeatGrid` Math & Edge Cases**: Bijection `atol=1e-9 ms`, pre-redline strict `0.0 <= beat_in_bar(t) < meter` including `-1e-17` IEEE-754 edge, positive `t_0` intro bar extrapolation (`bar_bounds_ms(0)` spans `[t_bar0, t_bar0 + bar_len)` covering `t = 0.0` even when `t_0 > bar_len`!), single & multiple negative redlines (`bar_bounds_ms(0)` strictly overlaps `[0, +∞)`, zero inverted intervals!), `shift_offset(delta_ms)` purity (`ValueError` on `NaN`/`Inf`) and `scale_tempo` ULP invariance, integer-ms `.osu` redline (`1143 ms` @ 210 BPM) overhang clamps `beat_in_bar` to `nextafter(m, 0.0)` and `bar_bounds_ms(0)[1] == 1143.0`, `from_timing_points` honors `tp_order`, dataclass inputs, & filters extreme SV gimmicks / subnormal `bl < 30.0` (`> 2000 BPM`), exact `num_bars` (`ValueError` on non-finite `duration_ms`), `bar_bounds_ms(< 0)` `ValueError`, uniform `meter_at(t)`, odd meters (`3/4`, `5/4`, `6/8`), vectorized `L=42,000` parity (`< 1 ms`), `base_beat_grid_hash()` `-1e-7 == -0.0 == 0.0` invariance, `TimingResult.__post_init__` consistency validation, and invalid transform/empty redline `ValueError`.
2. **Impulse Calibration, Synthetic Precision, Offbeat Non-Doubling, Speedcore & Downbeat Lock**: Multi-sub-hop click-train WLS offset `< 0.5 ms` (`< 1.0 ms` mean peak alignment) and Parseval `win`/`sr` invariance (`48 kHz` vs `44.1 kHz` vs `22.05 kHz` AND `win=1024` vs `n_fft=2048`); uniform-amplitude 1-sample & Hann click tracks, noisy click tracks (`std=0.005`), `120–140 BPM` house/rock with `r = 0.50` 8th-note offbeat hi-hats (MUST stay `1×`, zero `2×` doubling!), & kick-snare/triplet tracks at `105.0`, `128.0`, `150.0`, `175.5`, `210.0`, `240.0`, `300.0` BPM (default `bpm_range=(70, 320)`, arbitrary offsets) → `|pred_bpm - true_bpm| < 0.05`, full-song median phase error `< 2.0 ms`, and exact downbeat `d*` recovery across all top-`K` `candidates` without snare-backbeat false lock (plus `d* = 0` guard when `N_beats < 6`).
3. **Drift Warning, Breakdown & Verse/Chorus Immunity**: Constant-BPM track with `20 s` silent breakdown OR quiet verse → loud 8th-note chorus contrast does NOT set `is_variable_bpm`; `>= 60 s` drifting (`150 → 165 BPM`), rational `5:6` (`150 → 180 BPM`), and 50/50 octave `1:2` (`100 → 200 BPM`) tracks (both clean synthetic clicks and noisy tracks) all set `is_variable_bpm=True`; `5–14 s` short clips cleanly return `is_variable_bpm=False`.
4. **Overrides, DoS Bounds, Determinism & Degenerate Audio**: All 4 override modes (including full & partial override preservation on silent/pure-sine audio, negative offset, `user_bpm`-only phase/downbeat lock, and `user_offset_ms`-only non-triggering of Step 6); `ValueError` on `bpm < 20`/`> 600`, `duration > max_duration_sec`, `NaN`/`Inf`, stereo, `sr < 8000`; narrow `bpm_range` (`bpm_max - bpm_min < 2.0`); `degenerate_fallback` on silence, `< 5 s`, `< 4` peaks, and pure-sine `440 Hz` drone; `< 1.0 s` CPU budget on 3-min `48 kHz` track even at `bpm_min=20.0`.
5. **Real-Song Regression (`Fastest Crash ~ Gamma ~`, Hermetic Env-Var Skip Guard)**: Uses `LIQUID_MANIA_FASTEST_CRASH_AUDIO` + `LIQUID_MANIA_FASTEST_CRASH_OFFSET_MS` (`@pytest.mark.skipif` when unset; self-contained `ffmpeg -nostdin -vn -ac 1 -ar 48000 -f f32le` helper so Wave-1 tests have zero `v4.dataset` or `pyarrow` coupling!) → `|pred_bpm - 210.0| <= 0.1` and full-song median circular phase error `<= 5.0 ms`.
6. **Static Import Isolation AST Check**: Asserts zero `beat_this` imports across ALL of `src/liquid_mania/v4/`, AND zero `torch`/`torchaudio`/`ncps`/`v4.dataset`/`liquid_mania.protocol`/`liquid_mania.inference` imports inside `src/liquid_mania/v4/timing/`.

**Offline Benchmark Contract (`scripts/benchmark_timing_v4.py`)**: Rejects `--split benchmark_holdout` with `ValueError`; filters constant-BPM songs (`max_bpm - min_bpm <= 0.01` AND max circular redline phase delta vs `red_lines[0]` modulo `bl_0` `<= 5.0 ms`, setting `gt_bpm = red_lines[0].bpm`, `gt_offset_ms = red_lines[0].time_ms`); deduplicates by `audio_sha256` (deterministic lexicographic `chart_id` tie-break), samples 50 songs under `--seed 42`, decodes via `with AudioLoader(mode="local_ref", canonical_dir=..., lazer_dir=...) as loader: loader.load_mono_48k(audio_sha256)`, evaluates active beats where `macro_rms_db > -30.0`, and emits JSON keys: `exact_bpm_acc` (`|pred - gt| <= 0.15`), `octave_bpm_acc` (`min_{m in {0.5, 1.0, 2.0}} |pred / m - gt| <= 0.15`), `exact_bpm_median_phase_err_ms`, `exact_bpm_p90_phase_err_ms` (both `null` when 0 exact-BPM matches), `all_median_phase_err_ms`, `all_p90_phase_err_ms` (per-song median circular beat-phase error of predicted active beats wrapped modulo `bl_gt`), `signed_median_offset_bias_ms` (median of per-song signed circular active-beat phase bias `pred - gt` wrapped to `[-bl_gt / 2, bl_gt / 2)` over exact-BPM matches, `null` when 0 exact-BPM matches), `false_variable_bpm_rate` (fraction of constant-BPM songs with `is_variable_bpm == True`), `p95_latency_sec`, and `per_song[]` (`{chart_id, audio_sha256, gt_bpm, pred_bpm, gt_offset_ms, pred_offset_ms, phase_err_ms, latency_sec, is_variable_bpm}`).

---

## 7. Boundaries & Success Criteria

- **Always**: Pure CPU (`0 MB` VRAM, `< 50 MB` RAM), deterministic, zero `beat_this`/`torch`/`v4.dataset` inside `v4/timing/`; keep `benchmark_holdout` sealed; write reports & pytest `--basetemp` strictly to `E:\liquid_mania_v4\`.
- **Ask First**: Adding compiled C++/Rust/Cython extensions (only if benchmark latency exceeds `1.0 s`).
- **Never**: Import `beat_this` in `src/liquid_mania/v4/`; mutate legacy v3 `src/liquid_mania/inference/`; quantize `time_ms` to 10 ms bins; write temp files to `C:`.
- **Success Criteria**:
  1. `Fastest Crash` exact pass: `|pred_bpm - 210.0| <= 0.1 BPM`, full-song median circular phase error `<= 5.0 ms`.
  2. 50-song `val` benchmark: **`>= 92%`** exact BPM (`±0.15 BPM`), **`>= 96%`** octave-aligned, **`exact_bpm_median_phase_err_ms <= 5.0 ms`**, **`exact_bpm_p90_phase_err_ms <= 12.0 ms`**.
  3. Latency SLA: **`< 1.0 s`** per 3–4 min `48 kHz` track on CPU (`0 MB` VRAM, `< 50 MB` RAM).
  4. `100%` of `tests/v4/test_timing_engine.py` pass including AST isolation checks.

---

## 8. Alternatives Considered

| Choice | Rejected Alternative(s) | Why Rejected |
| :--- | :--- | :--- |
| **Upgraded pure-NumPy beat-normalized `bincount` comb (`protocol/timing.py` port)** | `beat_this` / `madmom` / `librosa.beat_track` / raw unnormalized Gaussian sum | `beat_this` had chronic octave/offset failures & GPU bloat; `madmom` is an unmaintained Cython extension incompatible with Python `>=3.10`/NumPy `>=1.26` with slow RNN+DBN latency; `librosa` drifts on breaks; unnormalized comb sums bias `2×` double-time. |
| **Multi-redline `BeatGrid` + constant-BPM drift warning (defer `variable_bpm.py` to v4.1)** | Automatic multi-redline Viterbi synthesis in Wave 1 | Exporting multi-BPM redlines under v4's `include_green_sv=False` causes unplayable osu!mania scroll-speed jumps (verified in `tests/test_v3_data_and_timing.py:75` BUG-B), and training/eval uses ground-truth `.osu` redlines; deferring avoids premature complexity until constant-scroll export semantics exist in v4.1. |
| **Pure NumPy/SciPy implementation** | Immediate C++/pybind11 or Rust port | Proven pure-NumPy `bincount` comb runs in `< 150 ms`; native toolchain unnecessary unless real benchmark exceeds `1.0 s`. |
| **Inter-beat spectral change + low-band kick downbeat accumulator** | Bar-accent autocorrelation or `±25 ms` transient flux | Autocorrelation is shift-invariant (phase-blind); transient flux locks onto beats 1/3 snare backbeats on four-on-the-floor tracks. |

---

## 9. Risks & Mitigations

| Risk | Likelihood / Impact | Mitigation |
| :--- | :--- | :--- |
| **Concave `log1p` flux early bias or MP3 `ffmpeg`/BASS offset delta** | High / High | Impulse-calibrated timestamp offset (`< 0.5 ms` click-train WLS offset) + coherent-gain `sr`-invariant FFT + canonical `ffmpeg` across all v4 modules + signed bias audit in `benchmark_timing_v4.py`. |
| **Rational tempo change (`100→200` / `150→180`) fools phase-only drift** | Medium / Medium | `O(1)`-per-window triple drift gate (phase `> 15 ms` OR `P_subdiv_w < 0.65 * ref_subdiv` OR `R_occ_w < 0.65 * ref_occ`, using window-local `ref_w_w`, `macro_rms_db`, and non-diluted `P90_active` references) across `>= 2` temporally adjacent active windows. |
| **Speedcore (`260–320 BPM`) halved by narrow prior** | Medium / High | Wide `(70.0, 320.0)` default `bpm_range` + `bpm_range`-aware flat-top plateau prior + downbeat-anchored Top-5 `candidates` for 1-click UI override. |
| **Extreme `bpm_range` or multi-hour upload DoS** | Medium / High | Hard library bounds (`20 <= bpm <= 600`, `8k <= sr <= 192k`, `max_duration_sec=360.0`) + chunked `10 s` `float32` STFT (`< 50 MB` RAM). |

---

## 10. Out of Scope (Deferred)

- Automatic multi-redline variable-BPM synthesis (`variable_bpm.py`) & live rubato tracking (v4.1, alongside constant-scroll-speed export policy).
- Automatic non-4/4 time-signature inference (inference emits `meter=4`; `.osu` odd meters are supported natively inside `BeatGrid`).
