# Spec: Continuous-Time LNN Model (`liquid-v4-model`) — V4-RC

> **Capability Map ID**: `liquid-v4-model`  
> **Depends On**: `canonical-dataset`, `timing-engine`, `eval-and-grpo`  
> **Consumers**: `studio-inference`

---

## 1. Objective

Build **`Liquid-Mania v4-RC`** — a genuine **non-uniform, asynchronous continuous-time Liquid Neural Network (LNN)** specialized for **4K Rice-dominant (`PURE_RC` + clean `DECO_LN` ≥ 1-beat sustained holds, with zero random stub LNs)** beatmap generation.

- **What v4 replaces from legacy v3**: eliminates v3's 100Hz/42.7ms fixed-STFT `.pt` shards, `downsample_factor=8` (80ms) coarse pooling, 74-dim dense vector zero-pollution, 18-loss gradient soup, open-loop 48-tick relative-`Δt` drift, and `beat_this` timing dependency.
- **What v4 avoids from external Transformer baselines (Whisper/Mapperatorinator)**: avoids 16-second hard window truncation without full-song state carry and fixed 10ms output token quantization grids.
- **Efficiency Envelope**: Compact **`~19.0M` parameters** (reconciled budget `18M–24M`), running fast cloud ablations/training on Colab Ultra while keeping full-song local inference within **`< 4.0 GB` peak VRAM** and **`< 15 s` latency** (`bf16`/`fp16`, `batch=1`, `cfg_scale=1.5`, 3–4 minute song) so `<= 8 GB` consumer GPUs run comfortably.

---

## 2. Tech Stack & Dependencies

- **PyTorch `>=2.2.0`** (`bf16` AMP on RTX PRO 6000 / A100 / L4; `fp16`/`bf16` inference on local consumer GPU, **with recurrence state & decay arithmetic strictly in `fp32`**). Zero dependency on PyTorch `>=2.5`-only APIs (`flex_attention`, `Muon`).
- **Portable `fp32` Parallel-Associative Liquid Scan (`ContinuousLiquidScan`)**: single portable pure-PyTorch `fp32` parallel associative scan with a custom `torch.autograd.Function` reverse-scan backward plus a single-step `step(..., state_prev, is_first_step)` method for autoregressive `generate()` (identical across Windows & Linux; `torch.compile` enabled on Linux/Colab with `use_reentrant=False` whenever `grad_checkpoint_encoder=True`; custom Triton kernel added ONLY if profiling proves the scan exceeds `30%` of step time). Zero reliance on `ncps.CfC`.
- **Optimizer & EMA**: **Fused `AdamW`** (with PyTorch `2.2.x` compatibility guard `torch.amp.GradScaler` / `torch.cuda.amp.GradScaler`) + a **self-contained `ModelEMA` in `v4/training/`** (persisting `num_updates` inside `state_dict()` and stripping `_orig_mod.` prefixes under `torch.compile`, avoiding transitive `torchaudio`/`protocol` imports from legacy `liquid_mania.training`).
- **DSP / Data Dependencies**: `pyproject.toml` already declares `pyarrow>=15.0` and `scipy>=1.11` from Wave 1 (zero `pyproject.toml` edit needed; zero `soundfile` or `numba`/C++ dependency upfront; WAV I/O uses stdlib `wave`, trigger uses C-compiled `scipy.signal.lfilter` + `scipy.signal.find_peaks`).
- **Input Contract**: Canonical **`48,000 Hz`** mono `float32` waveform `(S,)` (or 5-channel `(5, S)` in locked order `("mix", "drums", "bass", "vocals", "other")` if `D1` wins Phase-1) from `v4/dataset/audio_loader.py:AudioLoader` + exact `BeatGrid` from `timing-engine`. Always validate `ndim` and slice `mix = waveform[0]` strictly before calling `compute_audio_ssm` (`audio_ssm.py:212` flattens with `.reshape(-1)`) or Stage-1 trigger!

---

## 3. Core Architecture: True Non-Uniform Continuous-Time LNN (`v4-RC`)

### 3.1 Stage 1 — Chunked Memory-Bounded Cochlear Asynchronous Event Frontend

*Settled Round-1 Strategic Decision*: Retain the non-uniform **Asynchronous Event-Triggered Cochlear Stream** as the primary candidate (`A1`/`A2`) and test it fairly against a matched-budget uniform control (`A3`) in Phase-1 equal-step + equal-wall-clock ablations.

Stage 1 is **frozen, deterministic, chunked, `BeatGrid`-independent offline DSP** (`< 100 MB` per overlap-save chunk, `< 1 GB` peak host CPU RAM, `0 MB` VRAM, zero full-song complex array materialization, zero trainable parameters):

1. **Overlap-Save Strictly Causal Complex ERB Filterbank + `n_fft=8192` Semitone Chroma**:
   - **Loudness normalization**: Scale mix waveform to **`-14 dBFS` RMS** with a `+24 dB` silence gain cap ($\epsilon = 10^{-6}$ floor so legacy 16 kHz-cut MP3s never produce NaN). Under `D1`, apply the **mix's** gain scalar identically to all 4 separated stems (never re-normalizing silent stems individually!).
   - **64-Band Group-Delay-Aligned Complex ERB Envelopes**: Process in **overlap-save** blocks (`2.0 s` valid hop, `250 ms` left/right discarded margins after linear FFT filtering, zero-padded `250 ms` at track start/end — zero nonlinear block seams!) at canonical **`48,000 Hz`** through $B = 64$ **strictly causal** 4th-order Glasberg-Moore ERB-rate-spaced (`21.4 * log10(4.37 * f / 1000 + 1)`) complex Gammatone frequency responses (`30 Hz – 18 kHz`) evaluated over the full two-sided FFT frequency axis `f = fftfreq(N, 1/48000)`:
     $$H_b(f) = \left(1 + j\frac{f - f_c}{b(f_c)}\right)^{-4}, \quad b(f_c) = 1.019 \cdot 24.7\left(4.37 \frac{f_c}{1000} + 1\right), \quad |H_b(f_c)| = 1.0$$
     whose exact impulse response $g_b^+(t) \propto t^3 e^{-2\pi b t} e^{j 2\pi f_c t} u(t)$ is **100% strictly causal** (zero Paley-Wiener pre-ringing!). Compute complex envelope magnitude $|z_b(t)| = |\text{ifft}(H_b(f) \cdot \text{fft}(x))|$ (`< 2%` (`1.45%`) `80 Hz` ripple at `40 Hz`, `< 0.04%` at `150 Hz` — vs `70.5%` real rectification!), then **stride-24 mean pool to `2 kHz` (`0.5 ms`) FIRST** to obtain the unshifted causal envelope grid $E_b^{\text{unshifted}}(t)$ (`< 100 MB` per chunk, `< 0.5 s` CPU):
     - **Group-delay-aligned fast transient envelope** $E_{\text{fast}, b}(t) = E_b^{\text{unshifted}}(t + t_{\text{peak}}(f_c))$ via exact closed-form peak group delay $t_{\text{peak}}(f_c) = \frac{3}{2\pi b(f_c)}$ (linear fractional interpolation on the `2 kHz` grid; zero acausal pre-ringing, zero `2 ms` causal EMA skew, exact `0.0 ms` cross-frequency impulse peak alignment across `30 Hz – 18 kHz` without manual delay tables!);
     - **Harmonic envelope** $E_{\text{harm}, b}(t)$: zero-phase symmetric Gaussian smoothing ($\sigma_{\text{harm}} = 32.0\text{ ms}$) of `2 kHz` $E_{\text{fast}, b}(t)$.
   - **Genuine 24-Band Low/High-Register Semitone Chroma** $C(t) \in \mathbb{R}^{24}$: Computed via the public `build_semitone_filterbank(48000, 8192, 24)` helper exported by Wave-2 `v4/audio_ssm.py` (`win_length = 4096` Hann zero-padded to **`n_fft = 8192`**, `hop = 480 = 10 ms`, `Δf = 5.86 Hz` so every semitone from `C2` (`65.41 Hz`, `7.56 Hz` wide) upward has non-zero bin support — eliminating the dead `low C`/`low F` bands of `n_fft = 2048 @ 48 kHz` and avoiding private legacy imports!), 12 low-register `C2–B3` + 12 high-register `C4–B6`, applying `log1p(power / 1e-5)` compression + per-frame L2 normalization (`norm.clamp_min(1e-6)` silence guard), linearly interpolated to exact emitted timestamps $t_k$.
2. **Single-Pass Vectorized SciPy Adaptive Asynchronous Event Trigger (`< 0.5 s` per 3-min song)**:
   - Causal reference envelopes $\bar{E}_b^{\text{past}}(t)$ ($\tau_{\text{ref\_ema}} = 30\text{ ms}$) computed via C-compiled `scipy.signal.lfilter` strictly on the **unshifted** strictly causal `2 kHz` envelope $E_b^{\text{unshifted}}(t)$ (guaranteeing for any impulse at $t_0$ in any band that $\bar{E}_b^{\text{past}}(t) \equiv 0$ for all $t \le t_0$ while $E_{\text{fast}, b}(t)$ peaks at exact $t = t_0$!), and $\bar{C}(t)$ ($\tau_{\text{chroma\_ema}} = 50\text{ ms}$) on the `100 Hz` chroma grid.
   - Salience curves (uniform weights $w_b = 1/64$, physically grounded compression $\gamma = 100.0$ on `-14 dBFS` audio — zero `-120 dB` pre-ringing amplification!):
     - **Transient salience (`A1` & `A2`)**: $S_{\text{trig}}(t) = \frac{1}{64}\sum_{b=0}^{63} [\log(1 + \gamma E_{\text{fast}, b}(t)) - \log(1 + \gamma \bar{E}_b^{\text{past}}(t))]_+$;
     - **Harmonic/pitch salience (`A2` only)**: $S_{\text{pitch}}(t) = \|C(t) - \bar{C}(t)\|_2$ computed at `100 Hz` and upsampled to `2 kHz` via `scipy.interpolate.CubicSpline(..., extrapolate=False)` (clamping evaluation timestamps to `[0.0, t_chroma[-1]]` / filling `0.0` outside bounds before clamping `>= 0.0`, avoiding linear-knot `10 ms` snapping and tail overshoot!).
   - **Unified Single-Pass Peak Picking & Pre-Heartbeat Cap (`L <= m_max = 24,000` & `max_gap <= 60.0 ms`)**:
     - Compute normalized salience $S_{\text{norm}}(t) = S_{\text{trig}}(t) / \theta_{\text{trig}}$ (`A1`) or $\max(S_{\text{trig}}(t) / \theta_{\text{trig}},\; S_{\text{pitch}}(t) / \theta_{\text{pitch}})$ (`A2`), and run a **single** C-compiled `scipy.signal.find_peaks(S_norm, height=1.0, distance=3)` (strict unified `1.5 ms` refractory across both streams!) with 3-point quadratic sub-sample refinement (`t_ms = (sample_idx + clamp(delta_sub, -0.49, 0.49)) * 0.5`, strictly `float64`). Defaults `theta_trig = 0.25`, `theta_pitch = 0.35` (calibrated on `val`: tune `theta_trig` on `A1` first for `~12,000` events/3-min, then `theta_pitch` on `A2` — retaining defaults if already in `[8k, 18k]` — and persist in `V4ModelConfig`).
     - **Audio-Only Endpoints & Pre-Heartbeat Budget Cap**: Anchor strictly audio-only `t_0 = 0.0 ms` and `t_{L-1} = T_song + 1.0 ms` (in `dataset.py` post-cache load, if a chart has a trailing note with `max_gt_ms >= times_ms[-1]`, extend `times_ms[-1] = max_gt_ms + 1.0` on the per-chart copy!). Reserve the exact worst-case heartbeat upper bound $n_{\text{hb,max}} = \max(0, \lceil (T_{\text{song,ms}} + 1.0) / 60.0 \rceil - 1)$, prune triggered peaks **BEFORE** heartbeat insertion to `max_triggers = max(0, m_max - 2 - n_hb_max)` ranked by $S_{\text{norm}}(t)$ (`>= 17,178` peaks even at `409.1 s`!), THEN insert vectorized **`τ_max = 60.0 ms` heartbeats** across every remaining gap $> 60.0\text{ ms}$ — mathematically guaranteeing **BOTH** `L <= 24,000` **AND** `t_{k+1} - t_k <= 60.0 ms` everywhere in **one deterministic pass**, yielding `L` strictly increasing `float64` timestamps (`0..L-1`) and `L - 1` contiguous intervals (`k ∈ [0, L-2]`).
   - **Matched-Budget Uniform Control (`A3`)**: Uniform **`100 Hz` (`10.0 ms` spacing, appending `T_song + 1.0 ms` within `m_max_a3 = 42,000` covering full `360 s` tracks even under `0.88×` varispeed stretching to `409.1 s` = `40,912` points, `18,000` events @ 3 min matching `A1/A2`'s `8k–18k` budget — zero truncation!)**, still using Stage 4's bijective interval interpolation $\alpha_i$ for sub-ms continuous timing so Ablation 1 cleanly isolates uniform vs asynchronous sampling.
3. **Exact `BeatGrid`-Independent Acoustic Payload `acoustic_u_k` (`216` dims for `D0`; `344` dims for `D1`) + Dynamic Beat Phase (`+8` dims in `encode()` → `D_u = 224` / `352`)**:
   - `fast_env(64)`: $\log(1 + \gamma E_{\text{fast}}(t_k))$ ($\gamma = 100.0$), Z-normalized per band across the `2 kHz` track grid (`std.clamp_min(1e-4)`);
   - `harm_env(64)`: $\log(1 + \gamma E_{\text{harm}}(t_k))$, Z-normalized per band (`std.clamp_min(1e-4)`);
   - `dE_dt_slope(64)`: dimensionless positive finite-difference onset slope `max(0.0, Z_fast(t_k) - Z_fast(max(0.0, t_k - 2.0 ms)))` (`O(1)` scale);
   - `chroma_f0(24)`: L2-normalized 24-band low/high-register `n_fft=8192` STFT chroma $C(t_k)$;
   - **If `D1` wins Phase-1**: Trigger runs strictly on **mix** (`waveform[0]`); each of the 4 stem waveforms in locked order `("drums", "bass", "vocals", "other")` (mix-gain scaled) runs through the same 64-band causal complex ERB bank → 4-band mean of `E_fast`/`E_harm` → `log1p(γ * E_group)` → standardized strictly using the **mix's** corresponding 16-group `(mean, std)` (computed identically via 4-band mean before `log1p`, `std.clamp_min(1e-4)`, NEVER per-stem Z-norm, preserving true silence on instrumental tracks!) = `[16 fast_env + 16 harm_env]` × 4 = `+128` dims (`acoustic_u = 344`).
   - **Dynamic `beat_phase_sin_cos(8)` (computed post-`BeatGrid`-jitter inside `encode()`, NEVER cached in Stage 1!)**: $(\sin(2\pi b_k / P), \cos(2\pi b_k / P))$ for $P \in \{0.25, 0.5, 1.0, 4.0\}$ beats where $b_k = \text{beat\_grid.ms\_to\_beat}(t_k)$, concatenated with `acoustic_u` → `D_u = 224` (`D0`) or `352` (`D1`).

### 3.2 Stage 2 — Unconditional Multi-Timescale Continuous-Time Liquid Encoder (Full-Song $O(L)$ Work / $O(\log L)$ Parallel Scan)

**Critical Architectural Invariant**: Stage 2 Encoder is **strictly UNCONDITIONAL** (zero style/difficulty/RC-mode injection!) — guaranteeing `1×` Encoder pass under CFG, clean pretrained reuse for v4.1 `v4-HB`, and pure acoustic representations.

1. **Parallel-Associative Dual-Clock Continuous-Time Liquid Recurrence (`ContinuousLiquidScan`)**:
   - Input projection: `Linear(D_u, 384)` → `RMSNorm(384)`.
   - Every layer receives exact non-uniform physical delta $\Delta t_k^{\text{sec}} = \max(0, (t_k - t_{k-1}) / 1000.0)$ and musical beat delta $\Delta b_k = \max(0, b_k - b_{k-1})$ (reverse direction uses $\Delta t_{\text{rev}, k}^{\text{sec}} = \max(0, (t_{k+1} - t_k)/1000.0)$ and $\Delta b_{\text{rev}, k}$, **with padded positions replicating `(t_{L-1}, b_{L-1})` prior to differencing**):
     $$r_k = \frac{\Delta t_k^{\text{sec}}}{\tau_{\text{phys}}(x_k)} + \frac{\Delta b_k}{\tau_{\text{beat}}(x_k)}, \quad a_k = \exp(-r_k), \quad u_k^{\text{in}} = (-\text{expm1}(-r_k)) \odot \tilde{h}(x_k), \quad h_k = a_k \odot h_{k-1} + u_k^{\text{in}}$$
     where $\tilde{h}(x_k) = \text{SiLU}(W_{\tilde{h}} x_k)$, $\tau_{\text{phys}}(x_k) = \exp(\text{clamp}(\log\tau_{0,\text{phys}} + W_\tau x_k, \log(10^{-3}), \log(10^2)))\text{ s}$, and $\tau_{\text{beat}}(x_k) = \exp(\text{clamp}(\log\tau_{0,\text{beat}} + W_b x_k, \log(10^{-2}), \log(512.0)))\text{ beats}$ (clamping strictly **inside** `exp` to guarantee zero `0 * inf = NaN` backward gradients!).
   - **Unified Boundary & Padding Guarantees**:
     - First valid step in every scan (`k = 0` forward Encoder & causal Decoder; `k = L - 1` reverse Encoder via `length` index) uses **one unified rule**: **`a_first = 0.0, u_first = h_tilde(x_first)`** (preventing `a_0 = 1 ⇒ h_0 = 0` boundary drop with zero dual-mode backward branching!).
     - Padded positions (`k >= L`) set **`a_k = 1.0, u_k^{in} = 0.0`** in BOTH directions so padded tails leave states untouched (`atol = 1e-4` single-item vs padded-batch equivalence).
   - **Strictly `fp32` Arithmetic + Custom Reverse-Scan Backward**: $r_k$, `a_k`, `-torch.expm1(-r_k)`, and the Blelloch parallel associative scan run strictly in **`fp32`** under `bf16` AMP (zero Slow-tier underflow, zero catastrophic cancellation), backed by a single unified custom `torch.autograd.Function` reverse-scan backward (preventing 15-level autograd tree VRAM explosion!).
2. **3-Timescale Bidirectional Block Stack (`d_model = 384`, 6 layers, `~10.7M` Encoder params)**:
   - Self-contained lightweight `RMSNorm` in `v4/model/layers.py` (`hasattr(F, "rms_norm")` fast path on PyTorch `>=2.4`, else pure-PyTorch `fp32`-variance `rsqrt` fallback casting output and weight strictly to `x.dtype` for PyTorch `2.2.x`/`2.3.x` — zero `fp16` overflow and zero transitive `ncps` import!) and `SwiGLU(384, 1024)`.
   - Each block: Pre-`RMSNorm` → Bi-`ContinuousLiquidScan` (`Linear(384 → 192)` forward + `Linear(384 → 192)` reverse, concatenated + `Linear(384 → 384)`) + residual → Pre-`RMSNorm` → `SwiGLU(384, 1024)` + residual.
   - Log-uniform initialization of **BOTH** $\tau_{0,\text{phys}}$ and $\tau_{0,\text{beat}}$ across tiers:
     - **Fast Layers 1–2**: $\tau_{0,\text{phys}} \in [2\text{ ms}, 50\text{ ms}]$, $\tau_{0,\text{beat}} \in [0.01, 0.25]\text{ beats}$;
     - **Mid Layers 3–4**: $\tau_{0,\text{phys}} \in [0.1\text{ s}, 1.5\text{ s}]$, $\tau_{0,\text{beat}} \in [0.5, 4.0]\text{ beats}$;
     - **Slow Layers 5–6**: $\tau_{0,\text{phys}} \in [2.0\text{ s}, 30.0\text{ s}]$, $\tau_{0,\text{beat}} \in [8.0, 256.0]\text{ beats}$.
   - Zero heuristic pseudo-label encoder heads.
3. **Read-Only Consumption of Wave-2 `v4/audio_ssm.py` (Zero DAG Cycle!)**:
   - `liquid-v4-model` imports `compute_audio_ssm` (`AudioSSMResult`: `matched_prior_bar: int32[n_bars]` with `-1` sentinel, `matched_prior_sim: float32[n_bars]`, `adjacent_bar_sim: float32[n_bars]`, `novelty: float32[n_bars]` — `< 6 KB` per chart) and `build_semitone_filterbank` read-only from Wave-2 `src/liquid_mania/v4/audio_ssm.py` (algorithm and matching thresholds owned strictly by [SPEC-eval-and-grpo.md](file:///C:/Users/DDyc/.gemini/antigravity/scratch/liquid-mania/spec/SPEC-eval-and-grpo.md)), guaranteeing 100% acyclic DAG and trigger-invariant SSM across `A1/A2/A3`!

### 3.3 Stage 3 — Decoder-Only Prefix-Token Conditioning (`UNK`-Safe + `PR_POLARITY` + Exact CFG)

`PrefixVocab` lives cleanly in **`src/liquid_mania/v4/model/prefix_cond.py`**, importing canonical `DAN_TIERS` and lowercase `STYLE_TAGS` from `src/liquid_mania/v4/dataset/schema.py` (single source of truth across all specs; padded prefix batches carry an explicit `<PAD>` token mask):

1. `DIFF_TOKEN` (1 token): `dan:<tier>` (`1st..10th, alpha..eta, tachyon`) OR `sunny:<bin>` (`0.25`-SR bins over `[2.00, 12.00]`, rounded to nearest `0.25` and clamped to bounds; `diff:unk` when dropped). Sample `dan` vs `sunny` 50/50 when both exist. **ZERO NPS token!**
2. `RC_LN_MODE` (1 token, **never dropped**): `rc_mode:pure_rice` vs `rc_mode:deco_ln_only`.
3. `PR_POLARITY` (1 token, **never dropped**): `pr_pol:pos` (default at inference) vs `pr_pol:neg` (flipped on 4K horizontal mirror augmentation `p = 0.5`).
4. `STYLE_TAGS` (0 to $N$ optional tokens strictly from `style:<tag>` where `<tag> ∈ {tech, stream, jumpstream, handstream, chordjack, speed, stamina, broken, minijack, polystream, pitch_relevant}`): omitted tags are absent (replaced by single `style:unk` when 0 tags provided — NEVER `0.0`!).
5. **Training Dropout**: Drop `DIFF_TOKEN` independently (`p = 0.15`); for `STYLE_TAGS`, with `p = 0.20` replace all tags with `style:unk`, else drop each present tag independently (`p = 0.25`, mutually exclusive). `RC_LN_MODE` and `PR_POLARITY` are never dropped.
6. **Exact Decoder CFG Contract**:
   - Validate positive & negative `style_tags` are disjoint; hold `DIFF_TOKEN`, `RC_LN_MODE`, and `PR_POLARITY` identical across `pos`/`neg`, swapping ONLY `STYLE_TAGS` to `negative_style_tags` (or `[style:unk]` if empty).
   - Short-circuit to `1×` decoder pass if `pos_tokens == neg_tokens` or `cfg_scale == 1.0`.
   - **Strict Mask Ordering & Branch Sync**: Blend raw **unmasked** logits $\ell_{\text{cfg}} = \ell_{\text{neg}} + w_{\text{cfg}}(\ell_{\text{pos}} - \ell_{\text{neg}})$ strictly on discrete style-bearing logits (`chord`, `deco_sustain_gate`, `hitsound`, `volume`; pointer logits bypass CFG blending and are read directly from the positive branch, i.e., effective `w_cfg = 1.0`), apply dtype-safe legality masks (`-1e4` `fp16` / `-1e9` `fp32/bf16`) **AFTER** CFG, read continuous predictions ($\alpha_i$, `dur_beats`) from `pos`, and broadcast each sampled step's exact `(t_cur, k_i*, c_i, sustain_i, dur_i)` identically into BOTH `pos` and `neg` decoder states!

### 3.4 Stage 4 — Strictly Causal Audio-Grounded Continuous-Time Liquid Decoder (`v4-RC`)

#### Exact Two-Phase Causal Factorization per Step $i$ (Zero Future-Target Leakage & 100% Parallel Scan in SFT!)

Initialize `t_cur = -ε_min = -1.0 ms` (strictly `torch.float64` so `t_0^{gt} = 0.0 ms` is cleanly reachable and `300–409 s` timestamps never suffer `fp32` ULP collapse!), `lane_hold_end_b = [-inf]*4`, `emit_emb_{-1} = <BOS_EMIT>`, and initial Step-0 Phase A pointer query readout `h_{-1} = RMSNorm(init_h0(masked_mean_pool(prefix_emb, non_pad_mask)))` (all Phase-B conditioning flows cleanly through Prefix Cross-Attention in all 3 Decoder layers!).

1. **Phase A — Lightweight Per-Item Query-Chunked Span Pointer (1D Additive Relative Bias) & Bijective Sub-Interval Interpolation**:
   - Keep `times_ms`, `t_cur`, `t_lo`, `t_hat_i`, and $\mathcal{W}_i$ boundary predicates strictly in **`torch.float64`** (`< 1 MB` VRAM at `B=4, L=24k`), casting to `fp32` strictly **after** subtraction (`Δt_sec`, `Δw_ms`, `t_k - t_cur`).
   - Define the upcoming valid auditory interval window (explicitly intersecting `(k < lengths[b] - 1) & (t_{k+1} > t_k)` so replicated padded tails never leak into $\mathcal{W}_i$!):
     $$\mathcal{W}_i = \{k \in [0, L_b - 2] : t_{k+1} > t_k \;\land\; t_{k+1} > t_{\text{cur}} + \epsilon_{\min} \;\land\; t_k \le t_{\text{cur}} + W_{\text{look}}\}$$
     with $\epsilon_{\min} = 1.0\text{ ms}$ and $W_{\text{look}} = 3.0\text{ s}$. If $\mathcal{W}_i = \emptyset$, force `<EOS>`.
   - **Per-Item Span Pointer Scorer (`< 70 MB` Full-Song VRAM, Zero Pointer Checkpointing, Zero `nonzero` / `.item()` Syncs)**:
     - Partition consecutive decoder queries into chunks of `q_chunk_size = 128` (matching `cfc_decoder.py`'s proven pattern), precomputing per-chunk `(k_min[b], k_max[b])` and `S_max = max(1, max_b(k_max[b] - k_min[b] + 1))` on CPU in `collate_fn` (zero `.item()` GPU→CPU syncs, safe when a chunk contains only empty-window `<EOS>` queries!). Gather **per-batch-item** contiguous Encoder key spans `enc_k[b, k_min[b] : k_min[b] + S_max]` where `enc_k = W_k(E[:, :-1])` has shape `(B, L - 1, d_ptr)` (cached once per song at inference!).
     - Single-head pointer logits (`d_ptr = 128`) with a **learned scalar-output 1D piecewise-linear additive relative bias** (`bias_t`: 64-bin linearly interpolated table over `log1p(Δt_ms) ∈ [0, log1p(3000)]`; `bias_b`: 64-bin linearly interpolated table over `Δb ∈ [0, 16.0]`, outputting `(B, Q, S_max)` directly — only **`~2 MB bf16` per chunk**, `< 70 MB` across an entire song without checkpointing, `32×` lighter than a 32-wide MLP, `torch.compile`-native, and crisp on `0.25/0.5/1.0` beat deltas!):
       $$s_{i,k} = \frac{q_i^\top k_k}{\sqrt{128}} + \text{bias}_t\!\left(\log(1 + \max(0, t_k - t_{\text{cur}}))\right) + \text{bias}_b\!\left(\max(0, b_k - b_{\text{cur}})\right)$$
     - Mask invalid pairs outside $\mathcal{W}_i$ once to dtype-safe `-1e4`/`-1e9`, append special scores `(q_i^T k_skip / sqrt(128), q_i^T k_eos / sqrt(128))` (zero relative bias; when $\mathcal{W}_i = \emptyset$, mask `<SKIP_BREAK>` column `L - 1` as well so ONLY `<EOS>` column `L` remains legal!), and apply `log_softmax` to reduce chunk-local `pointer_nll (B, N)` inside `forward(batch)` (never materializing dense `(B, N, L+1)` logits!), while `score_pointer_step()` exposes exact raw `(B, L + 1)` step logits for `generate()` and Unit Test 3.
   - **`<SKIP_BREAK>` & `<EOS>` Deterministic State Machine**:
     - *Training target alignment*: From split-partitioned `events_{split}.parquet`, defensively drop any legacy note with `start_time_ms < 0.0`, then group sorted notes within `<= 1.0 ms` (earliest timestamp, deduplicate lanes) **after** varispeed augmentation. Whenever $t_{\text{next}}^{\text{gt}} > t_{\text{cur}} + W_{\text{look}}$, insert `<SKIP_BREAK>` advancing $t_{\text{cur}} \leftarrow t_{\text{cur}} + W_{\text{stride}}$ ($W_{\text{stride}} = 2.5\text{ s}$), masking `offset`, `L_note`, and `L_hitsound` via explicit boolean masks (`is_note_step == False`). Emit `<EOS>` immediately after final note $t_N$.
     - *Inference termination*: Deterministic guard forces `<EOS>` once $t_{\text{cur}} \ge T_{\text{song}}$ or step count reaches `max_steps = 8,000` (no ad-hoc `-22 LUFS` band-aid!).
   - **Bijective Sub-Interval Interpolation (0% Dead Zones, 0 Flam Pileup, Strict Monotonicity)**:
     - On note steps, compute in `float64`: `t_lo = max(t_{k_i^*}, t_cur + ε_min)` (strictly `< t_{k_i^*+1}` by definition of $\mathcal{W}_i$!) and `Δw = max((t_{k_i^*+1} - t_lo).float(), 1e-3)`.
     - Predict $\alpha_i = \sigma(\text{MLP}_\alpha([h_{i-1}, E_{k_i^*}, E_{k_i^*+1}, \log(1 + \Delta w)])) \in (0, 1)$ (`MLP_α: 1153 → 256 → SiLU → 1`):
       $$\hat{t}_i = t_{\text{lo}} + \alpha_i \cdot (t_{k_i^*+1} - t_{\text{lo}}) \quad (\text{in } \texttt{float64})$$
     - Update `t_prev ← t_cur`, `t_cur ← t_hat_i` (or `t_cur + W_stride` on `<SKIP_BREAK>`).

2. **Phase B — Parallel-Associative Dual-Clock Scan, Native `z_layer`, `K=1` Bar-Grouped SSM Recall, & Grounded RC Emission**:
   - Compute exact continuous deltas $\Delta t_i^{\text{sec}} = \max(0, ((t_{\text{cur}} - t_{\text{prev}}) / 1000.0).\text{float}())$ and $\Delta b_i = \max(0, b(t_{\text{cur}}) - b(t_{\text{prev}}))$.
   - **Minimal Inline Hold State (`remaining_ln_hold_b ∈ R^4`, Strictly Causal Right-Shifted!)**: Exponential hit-recency decays are learned natively by Decoder Layers 1–2's dual-clock `ContinuousLiquidScan`; LN release-tech is deferred to v4.1 `v4-HB`. Pass ONLY the 4-dim `remaining_ln_hold_b = clamp(max(0.0, lane_hold_end_b_prev - b_cur), 0.0, 8.0) / 8.0` computed from the legality mask's **1-step right-shifted** `lane_hold_end_b` (`step 0 = -inf`, `step i` observes `cummax(0..i-1)` with `<SKIP_BREAK>` contributing `-inf` — zero Python loop and zero step-`i` `dur_beats` target leakage!).
   - **Domain-Leak-Free Emission Embedding `emit_emb_i ∈ R^{144}` & Anchoring**:
     - `emit_emb_i = concat[chord_emb(17 classes: 0..14 + <BOS> + <SKIP>, dim=96), sustain_proj(Linear(8, 48) on [gate(4), log1p(dur_beats * gate)(4)])]` (multiplying `dur_beats * gate` guarantees Rice lanes feed exact `0.0`; hitsound/volume are strictly decoupled from `emit_emb` so flat-hitsound Dan/Tech vs Ranked charts have **zero** provenance leakage into Decoder recurrence or SSM `KV_{b'*}` by construction! At inference, `emit_emb_i` consumes post-`<= 3`-cap and post-`T_song`-clamp `(sustain_i, dur_i)`).
     - `E_anchor_i = E_{k_i^*}` on note steps, `E_{k_anchor(t_cur)}` (latest event `t_k <= t_cur`) on `<SKIP_BREAK>` steps, replicating the previous valid `(t_cur, k_anchor)` on `<EOS>`/padded SFT steps so `E[k_anchor]` never indexes `-1`;
     - `x_dec_i = in_proj([E_anchor_i(384), emit_emb_{i-1}(144), remaining_ln_hold_b_i(4)])` (`Linear(532, 384)`).
   - **3-Layer Causal `ContinuousLiquidScan` + Prefix Cross-Attn + `SwiGLU` (`d_model = 384`, `d_ff = 1024`, `n_heads = 6`, `~8.3M` Decoder params)**:
     - All 3 layers run the exact same unified `ContinuousLiquidScan` (`a_0 = 0.0, u_0 = h_tilde(x_0)`, `fp32` recurrence state) in **$O(\log N)$ parallel associative scan** during SFT, with full unpooled Prefix Cross-Attention at every step `0..N-1` (Prefix K/V cached once per song at inference!).
     - Explicit 1-indexed Decoder layer timescale initialization: **Layer 1 (Fast)**: $\tau_{0,\text{phys}} \in [10\text{ ms}, 200\text{ ms}]$, $\tau_{0,\text{beat}} \in [0.05, 1.0]\text{ beats}$; **Layer 2 (Mid)**: $[0.2\text{ s}, 3.0\text{ s}]$, $[0.5, 8.0]\text{ beats}$; **Layer 3 (Slow)**: $[1.0\text{ s}, 20.0\text{ s}]$, $[2.0, 32.0]\text{ beats}$.
     - **Native Novelty-Gated `z_layer` Subspace (Zero Bar Loop, Zero Intra-Bar Decay, Bounds-Guarded)**: In **Decoder Layer 3**, a dedicated slow-$\tau_{\text{beat}}$ channel subspace (`d_z = 64` of `384`, initialized $\tau_{0,\text{beat}} \in [8.0, 64.0]\text{ beats}$) adds a per-channel (`w_nov, b_nov` shape `(d_z,)`, init `1.0, -2.0`) novelty reset rate into $r_i[:, :d_z]$ **before computing BOTH** $a_i = \exp(-r_i)$ and $u_i^{\text{in}} = (-\text{expm1}(-r_i)) \odot \tilde{h}(x_i)$, strictly **gated outside `softplus`**:
       $$r_{\text{nov}, i} = \text{bar\_boundary}_i \cdot \text{softplus}\!\left(w_{\text{nov}} \cdot v_{\text{nov,crossed}, i} + b_{\text{nov}}\right)$$
       where $\text{bar\_boundary}_i = 1.0$ iff `i > 0 and bar_i > bar_{i-1}` (else `0.0`), and $v_{\text{nov,crossed}, i} = \max_{b \in (\text{bar}_{i-1}, \text{bar}_i] \cap [0, \text{len}(v_{\text{nov}}))} v_{\text{nov}}(b)$ (returning `0.0` if the valid slice is empty, and explicitly zeroed on `0.5× / 2×` octave-relabel jitter samples!).
   - **Sub-Chunked Bar-Grouped Audio-SSM Cross-Section Memory Recall (`K = 1`, 1 Causal Cross-Attn Layer, `n_heads = 6`)**:
     - `<SKIP_BREAK>` query steps skip SSM recall (`0` residual in BOTH SFT and inference). Note queries in bar `b` look up `b'* = matched_prior_bar[b]` (explicitly mapping `b >= len(matched_prior_bar)` to sentinel `-1`, `0` residual!) and share `b'*`'s first `<= 64` emitted **note** steps (strictly excluding `<SKIP_BREAK>`). Any matched query bar containing `> 64` note steps splits into sub-chunks of `<= 64` queries sharing the same `b'*` K/V (`[B, n_q_chunks, 64, d]`, `< 50 MB` temp VRAM, 100% SFT↔inference parity!).
     - Keys/Values project `emit_emb_j + phase_enc(beat_grid.beat_in_bar(t_j))` (`144 -> 384`, never hidden states $h_j$, keeping SFT 100% parallel!), where `phase_enc(φ) = Linear(8, 144)` over bar-relative $(\sin(2\pi\phi / P), \cos(2\pi\phi / P))$ for $P \in \{0.5, 1.0, 2.0, \text{meter}_j\}$ (`φ ∈ [0, meter_j)`, robust across odd-meter transitions!).
     - Explicitly fold the scaled residual into `h_i^{pre}` **before** Chord, Sustain, Hitsound, and Readout Fold heads: `h_i^{pre} ← h_i^{pre} + matched_prior_sim[b] * ssm_attn(RMSNorm(h_i^{pre}), KV_{b'*})` (exact `0` residual when `b'* == -1`, `b'*` has `0` notes, `<SKIP_BREAK>` query, or dropped by **per-query-bar** SFT recall dropout `p = 0.30`).
   - **4K RC Chord Head + Fixed Causal LN Legality Mask**:
     - Predicts 15-class non-empty chord logits `logits_chord` (`{0,1}^4 \setminus \{0000\}` with locked LSB-first bitmask `mask = sum(1 << lane) ∈ 1..15`, `class_id = mask - 1 ∈ 0..14`).
     - Legality predicate (using **unclamped** 1-step right-shifted `lane_hold_end_b` initialized to `-inf`, **applied AFTER CFG with dtype-safe `-1e4`/`-1e9`**): lane `l` is blocked iff `b(t_cur) < lane_hold_end_b[l] + release_buf_b`, where **`release_buf_b = 0.0` in SFT** (strict overlap only on sanitized non-overlapping GT) and **`release_buf_b = 0.25` at inference ONLY** (runtime safety fallback relaxes `release_buf_b -> 0.0` if all 4 lanes ever block).
   - **Stub-LN-Impossible Sustained-Hold Sub-Head**:
     - Conditioned on `[h_i^{pre}(384), E_{k_i^*}(384), chord_emb(c_i)(96)]`, predicts per-lane `(B, N, 4)` `deco_sustain_gate` + `dur_beats = clamp(1.0 + softplus(raw), 1.0, 16.0)`.
     - *SFT target sanitization (overlap-first, BOTH pre- & post-jitter!)*: Clamp overlapping GT LN `end_time_ms` to `t_next_same_lane_row - 1 ms` **first**, then convert any LN with `dur_beats < 1.0` to Rice (`gt_sustain_gate = 0`) **before** BeatGrid jitter (stripping genuine stubs before `2×` octave doubling!) and **again after** jitter (stripping `0.5×`-shrunk holds).
     - *Inference*: In `pure_rice`, hard-mask `deco_sustain_gate = 0` (**0 LN**). In `deco_ln_only`, subtract **`log(sustain_pos_weight)` (`log(4.0)`)** (unscaled by `temperature`) from gate logits to remove `4×` training bias, enforce **`currently_blocked_lanes + newly_emitted_sustains <= 3` strictly at EVERY step** (masking new sustain gates to `0` if 3 lanes are already held/buffered, and retaining highest-logit lanes if a chord would exceed 3 total blocked lanes), and clamp LN end to `end_ms = min(T_song, beat_grid.beat_to_ms(b_cur + dur_beats))` (converting to Rice if `beat_grid.ms_to_beat(end_ms) - b_cur < 1.0`).
   - **Masked Native `.osu` Hitsound & Volume Co-Prediction**:
     - Conditioned on `[h_i^{pre}(384), E_{k_i^*}(384), chord_emb(c_i)(96)]`, predicts chord-level `hitsound_class ∈ 0..7` (`(hs >> 1) & 0x7`, bitwise OR across chord; decodes via `hitsound = hitsound_class << 1`) and 5-bin `volume_bucket` (`0 if max_vol == 0 else min(4, (max_vol - 1) // 20)`, max across chord, decoding to `[15, 35, 55, 75, 95]`). Loss is restricted strictly to `has_nontrivial_hitsounds == True`.
   - **Readout Fold (Preserving Parallel Scan!)**: Phase A readout for step `i + 1` is `h_i = RMSNorm(h_i^{pre} + W_emit(emit_emb_i))` (`W_emit: Linear(144, 384)`) — internal `ContinuousLiquidScan` states $s_i^{(l)}$ are **never mutated post-scan**!

### 3.5 Public Python API, Checkpoint Contract & Reconciled Budget

```python
# Contract: src/liquid_mania/v4/model/liquid_v4_net.py
@dataclass(frozen=True)
class V4ModelConfig:
    sample_rate: int = 48000
    trigger_variant: Literal["A1", "A2", "A3"] = "A2"
    demucs_variant: Literal["D0", "D1"] = "D0"  # D2 added ONLY if D1 - D0 >= +0.03
    d_model: int = 384
    enc_layers: int = 6
    dec_layers: int = 3
    d_ff: int = 1024
    n_heads: int = 6
    d_ptr: int = 128
    q_chunk_size: int = 128
    w_look_sec: float = 3.0
    w_stride_sec: float = 2.5
    m_max: int = 24000          # A1/A2 cap
    m_max_a3: int = 42000       # A3 100Hz cap covering 360s @ 0.88x varispeed (409.1s)
    theta_trig: float = 0.25    # Tuned on val and persisted in checkpoint
    theta_pitch: float = 0.35   # Tuned on val and persisted in checkpoint
    d_z: int = 64               # Decoder Layer-3 novelty-gated slow subspace
    sustain_pos_weight: float = 4.0  # Used for BCE training & -log(pos_weight) inference debiasing

@dataclass(frozen=True)
class V4GenerationRequest:
    waveform: np.ndarray        # (S,) or (5, S) in ("mix","drums","bass","vocals","other") float32 @ 48 kHz
    beat_grid: BeatGrid
    diff_token: str             # e.g. "dan:gamma" or "sunny:7.50"
    rc_ln_mode: Literal["pure_rice", "deco_ln_only"]
    style_tags: tuple[str, ...] = ()           # bare lowercase STYLE_TAGS (e.g. "tech"), internally prefixed "style:"
    negative_style_tags: tuple[str, ...] = ()  # bare lowercase STYLE_TAGS, disjoint from style_tags
    cfg_scale: float = 1.5
    temperature: float = 0.85
    top_p: float = 0.92         # nucleus sampling for pointer/chord/hitsound/volume; unscaled debiased Bernoulli for sustain_gate
    seed: int | None = None     # pr_polarity defaults automatically to "pr_pol:pos" at inference
    audio_ssm: AudioSSMResult | None = None    # optional precomputed Wave-2 SSM reused by studio-inference!

@dataclass(frozen=True)
class V4GeneratedChart:
    note_start_ms: np.ndarray   # (N_notes,) float64 sorted non-decreasing by (note_start_ms, lanes)
    note_end_ms: np.ndarray     # (N_notes,) float64 (== start for Rice; >= start + 1 beat for DECO_LN)
    lanes: np.ndarray           # (N_notes,) uint8 in 0..3
    hitsound: np.ndarray        # (N_notes,) uint8 bitmask (0, 2, 4, 8 combinations)
    volume: np.ndarray          # (N_notes,) uint8 in [15, 35, 55, 75, 95]
    metadata: dict[str, Any]

class LiquidManiaV4Net(nn.Module):
    config: V4ModelConfig       # persisted & restored from checkpoint["model_config"]
    def encode(self, acoustic_u: Tensor, times_ms: Tensor, beats: Tensor, lengths: Tensor) -> Tensor: ...  # times_ms: float64
    def score_pointer_step(self, q_step: Tensor, enc_k: Tensor, times_ms: Tensor, beats: Tensor, t_cur: Tensor, b_cur: Tensor, lengths: Tensor | None = None) -> Tensor: ...  # q_step: (B, d_ptr) -> (B, L + 1)
    def forward(self, batch: dict[str, Tensor]) -> dict[str, Tensor]: ...  # returns chunked pointer_nll (B, N) + head outputs
    @torch.inference_mode()
    def generate(self, req: V4GenerationRequest, *, max_steps: int = 8000) -> V4GeneratedChart: ...
    def save_checkpoint(self, path: Path, ema_state: dict | None, ablation_meta: dict) -> None: ...
    @classmethod
    def from_checkpoint(cls, path: Path, device: str | torch.device = "cpu", use_ema: bool = True) -> LiquidManiaV4Net: ...  # falls back to weights if ema_weights is None
# Checkpoint keys (plain JSON-safe dicts/lists for torch.load(..., weights_only=True)):
# {"schema_version": "v4.0", "model_config": asdict(...), "prefix_vocab": list[str], "weights", "ema_weights", "ablation_meta"}
```

- **Reconciled Exact Parameter & Inference Budget (`bf16`/`fp16`, `batch=1`, `cfg_scale=1.5`, 3–4 min song)**:
  - Stage 1 Chunked DSP: `0` params, `< 100 MB` per chunk (`< 1 GB` host CPU RAM, `0 MB` VRAM, `< 0.5 s` CPU);
  - Stage 2 Unconditional Encoder (`6×` Bi-`ContinuousLiquidScan(192+192)` + `SwiGLU(1024)` + input proj): **`~10.7M` params**, `~0.5 GB` peak VRAM (`1×` pass, keys cached once!);
  - Stage 4 Causal Decoder (`3×` `ContinuousLiquidScan(384)` + Prefix Cross-Attn + `SwiGLU(1024)` + `K=1` Bar-Grouped SSM Recall + Pointer/Heads): **`~8.3M` params**, `~0.7 GB` peak VRAM (Prefix K/V cached once, zero CPU syncs → `< 4 s` decode for `2,500` notes!);
  - **Grand Total**: **`~19.0M` parameters**, **`~1.4 GB` peak inference VRAM**, **`< 6 s` model+DSP latency** (`< 4.0 GB` VRAM and `< 15 s` `D0` / `< 20 s` cold `D1` [`< 12 s` cached] end-to-end SLA with sequential `htdemucs` offloading if `D1` wins!).
- **Verified Repo Reuse**: Reuse `v4/dataset/audio_loader.py:AudioLoader` (PAX-safe indexed `.tar` random access + `separate_file_5ch_48k` for `D1`), `v4/dataset/build_sidecar.py:SUNNY_RATE_ANCHORS`, `v4/timing/interface.py:BeatGrid.{scale_tempo, shift_offset, scale_octave, base_beat_grid_hash}`, `v4/timing/flux.py:compute_global_rms`, `v4/dataset/osu_lossless.py:serialize_osu_lossless`, public `build_semitone_filterbank` + `compute_audio_ssm` from Wave-2 `v4/audio_ssm.py`, and read-only Wave-2 `v4/eval/` helpers (`_corpus_io.py`, `keysound_render.py`, `diagnostics.py`, `critic.py`, `grpo_reward.py:resolve_target_sunny_sr`) strictly inside `v4/training/` (keeping `v4/model/` strictly `v4/eval/`-free!). `RMSNorm`/`SwiGLU` (`bias=False`), `ModelEMA` (persisting `num_updates` inside `state_dict()` and stripping `_orig_mod.`), and `V4WindowedLengthBucketBatchSampler` stay self-contained in `v4/` (zero transitive `ncps`, `torchaudio`, or legacy `protocol`/`data` imports!).

---

## 4. Phase-1 Controlled Ablation Matrix (Mandatory Before Full Training)

- **Strict Test-Set Hygiene**: ALL ablation selection runs strictly on **`val`** (`benchmark_holdout` remains **100% sealed** until final `v4-RC` sign-off!).
- **Deterministic Subset**: `E:\liquid_mania_v4\canonical\ablation_subset_2k.parquet` (`2,000` unique `audio_sha256` RC songs stratified across tiers and styles). For Ablation 2 (`D1`), extract 4-stem `htdemucs` via existing `pack_webdataset.py --mode demucs --audio-mode webdataset --subset ablation_subset_2k.parquet --include-val-rc` so all `val` RC songs have stems for apples-to-apples teacher-forced `val_loss`.
- **Realistic Compute Budget & Unified Eval Protocol**: **`4,000` optimizer steps** (`~64` epochs @ `eff_batch_size = 32` on `2,000` songs; `ablation_phase1.yaml` uses `warmup_steps = 200`, `ModelEMA(decay=0.999, warmup_steps=500)`, fast teacher-forced `val_loss` + offset MAE + periodic checkpoint save every `500` steps [`< 30 s`, strictly excluded from `elapsed_train_sec` timer!], with hard early stopping **disabled** in Phase-1 ablations so all runs complete equal-step `4,000` cleanly alongside wall-clock-matched checkpoints). Autoregressive `--eval-val-metrics` runs identically across **BOTH Ablation 1 and Ablation 2** on a fixed deterministic 48-song `val` subset (`--eval-val-limit 48`, deduplicated by `audio_sha256` via `TIER_RANK`, sync-healthy, stratified by SR bin & style, `seed=42`, `use_ema=True, cfg_scale=1.0, temperature=0.85, top_p=0.92`, `0 ms`-aligned `val` `BeatGrid`s) passing `--critic-ckpt <path> --calibration-path <calibration_v4.json>` through the **Critic Zero-Point Offset Bridge** (`delta = -(train_ref_lag_ms - target_zero_lag_ms)`, `ssm_beat_grid=orig_grid, ssm_crop_offset_ms=-delta` strictly on Wave-3 rollouts; `resolve_target_sunny_sr` for `dan_tier`-only prompts). Ephemeral run-local NVMe uses a **lock-free, write-once (populate-until-cap, zero-eviction)** directory cache (atomic temp-file + `os.replace`, configurable `--cache-max-gb`: default `30 GB` for Phase-1 ablations / `80 GB` [`>= 100 GB` if `A3+D1` wins] on Colab NVMe for full SFT; stage mix WebDataset `.tar` shards to local NVMe to avoid Drive FUSE seek contention) storing: (a) audio-only Stage-1 `(times_ms: float64, acoustic_u: float16)` keyed by `(audio_sha256, rate_pct, frontend_cfg_hash)` across all 6 `SUNNY_RATE_ANCHORS`, and (b) Wave-2 `AudioSSMResult` 1D bar arrays reused keyed by `(audio_sha256, raw_grid_hash)`!
- **Sequential Order (`4` Mandatory Runs; `D2` Deferred Out of Scope in `§11`)**:
  1. **Ablation 1 (Frontend under `D0`, 3 runs)**: Compare `A1` (transient-only + heartbeat), `A2` (transient + pitch dual trigger), and `A3` (matched-budget uniform `100 Hz` control) at **BOTH equal optimizer steps (`4k`) AND matched wall-clock checkpoints** (via logged `elapsed_train_sec`). Primary selector on `val`: `LayerA_timing = 0.40*prec_no_air + 0.40*recall_skeleton + 0.20*((accent_corr + 1) / 2)` (all `∈ [0, 1]`) jointly inspected with bridged `S_val` / `R_craft` & `pr_corr` (so melodic `A2` gains are visible alongside transient timing), with teacher-forced `val` offset MAE and inference speed as tie-breakers (preferring `4k` winner if wall-clock difference is `< 0.01`).
  2. **Ablation 2 (Demucs Value on winning `A*`, 1 new run)**: Compare `D0` (mix only) vs `D1` (mix + 4-stem raw waveforms) using bounded **`S_val = 0.5 * LayerA_composite + 0.5 * R_craft ∈ [0, 1]`**, where `LayerA_composite = 0.25*prec_no_air + 0.25*recall_skeleton + 0.15*((accent_corr+1)/2) + 0.20*layer_consistency + 0.15*section_consistency` and `R_craft` is bridged `CraftCriticV4` probability.
     - If `D1 - D0 >= +0.03` on `S_val`: extract full-corpus `D1` stems and train full `v4-RC` on `D1` (conditional `D2` distillation stays deferred to `§11`);
     - Otherwise: drop Demucs and train full `v4-RC` on `D0`!

---

## 5. Training Pipeline, Hyperparameters & Augmentation Order

1. **Stage 1 — Pure 3-Loss Native SFT (`v4-RC`, Zero Heuristic Pseudo-Label Soup)**:
   - Full `RC` corpus via `load_corpus_metadata(..., rc_only=False)` filtered by: `chart_mode_v4 in {"PURE_RC", "DECO_LN"}` (`ln_ratio <= 0.10`), `is_vibro_spam == False`, `3.0 <= sunny_sr <= 9.5` (`3★ ~ Theta-`), `dan_tier != "tachyon"`, `note_count >= 100`, and `grouped_rows_1ms <= 8,000` (`N_hard_max`) — including `unsubmitted` at `1.0×` weight (`7,366` train / `383` val / `124` holdout pre-sync-filter), left-joining Wave-2 `audio_sidecar_v4.parquet` read-only (`is_pitch_relevant=False` default if absent; `pr_corr <= -0.35 -> pr_pol:neg`). Sampling reuses `_corpus_io.py:RC_INVERTED_U_SR_BINS` (`6–8★` peak) × **`2.0×` Core-tier boost** (7-tier `CORE_RC_TIERS`: `dan_single`, `tech_pack`, `tournament`, `ranked`, `loved`, `approved`, `qualified`; `1.0×` for `graveyard`/`unsubmitted`), capping total raw weight per `cluster_id` at **`<= 2.5 * max_chart_weight_in_cluster`** FIRST and then applying **`<= 3.5×` per-chart water-filling cap**, wired via self-contained `V4WindowedLengthBucketBatchSampler` (`v4/training/dataset.py`) wrapping `WeightedRandomSampler` over `AudioLoader(mode="webdataset"|"local_ref")`.
   - **Discrete Tri-Modal LAME Frame-Delay `0 ms` Alignment & Lazy `<cache_dir>/sync_index_v4.parquet`**:
     - Empirical audit revealed osu! 4K charts cluster into **three LAME `26.122 ms` (`1152/44100 s`) encoder-delay modes**: **`0×` (`0..+6 ms`, modern gapless/lazer/`.ogg`)**, **`1×` (`~+26.3 ms`, osu! stable BASS median)**, and **`2×` (`+47..+55 ms`, 2nd-pass rate-changed `1.05x–1.4x` MP3s)**.
     - Before constructing `WeightedRandomSampler`, `dataset.py` lazily computes & caches `<cache_dir>/sync_index_v4.parquet` (~400 KB; never mutating Wave-2's locked 3-column `audio_sidecar_v4.parquet`) strictly from Wave-2 warmed `AudioSalience` (`FeatureCache`, `salience/<sha>.npz`, `target_zero_lag_ms = 3.0 ms`):
       1. Filter strictly on structural completeness via `_corpus_io.py`: **`coverage >= 0.50`** and **`offgrid_ratio <= 0.50`**;
       2. Avoid `1/4`-beat aliasing at `200–240 BPM` via **discrete mode hypotheses** weighted by downbeat & chord-size salience: lock `.ogg`/`.wav` to mode `0×` (`[target - 12, target + 12] ms` = `[-9, +15] ms`); for `.mp3`, score 3 narrow windows around `0×` (`[-9, +15] ms`), `1×` (`[+17, +41] ms`), and `2×` (`[+42, +58] ms`, covering rate-changed 2nd-pass MP3s) with explicit contrast floor `(peak - median) / max(MAD, 1e-6) >= 3.0`, rejecting charts outside the windows or failing contrast;
       3. Apply `shift_ms = lag_ms - 3.0` jointly to note `start_time_ms`, LN `end_time_ms` (clamping early `[0, 15) ms` shifted notes safely to `>= 0.0 ms` rather than deleting them), and `BeatGrid` (`raw_grid.shift_offset(shift_ms)`) across BOTH `train` and `val` before Step-1 augmentation;
       4. **Locked `AudioSSMResult` & `z_layer` Bar Invariant**: Reuse Wave-2's pre-warmed `ssm/<sha>_<raw_grid_hash>.npz` keyed by unshifted `raw_grid`, and index BOTH `K=1` SSM recall, Layer-3 `z_layer` `bar_i`, and `phase_enc` strictly via unshifted `raw_grid` at `t_note_1x - shift_ms` — guaranteeing 100% cache hit on Wave-2 `ssm_cache.tar`, zero `BeatGrid.shift_offset()` `t_bar0` ±1 bar wrap, and zero `+52 ms` barline leakage!
   - **ONLY 3 Native `.osu` Ground-Truth Losses** (all masked denominators clamped `min=1`):
     1. **`L_time` (`w_time = 1.0`)**: `pointer_ce` (masked to `is_valid_step`, including note, `<SKIP_BREAK>`, and `<EOS>` steps) + `0.1 * huber(((t_lo + α_pred * (t_{k+1} - t_lo)) - t_gt).float(), 0.0, delta=2.0)` (masked strictly to `is_note_step`, zero `0/0` when `Δw < 1e-3`);
     2. **`L_note` (`w_note = 1.0`)**: `chord_15_ce` (`is_note_step`) + `0.5 * bce(gate, pos_weight=4.0)` (masked to `is_note_step & is_deco_ln & active_lane`) + `0.5 * huber(log(dur_pred), log(clamp(dur_gt, 1.0, 16.0)), delta=0.2)` (masked strictly to **`is_note_step & is_deco_ln & active_lane & (gt_sustain_gate == 1)`** — zero `log(0)` `NaN`!);
     3. **`L_hitsound` (`w_hs = 0.3`)**: `hitsound_8_ce + 0.5 * volume_5_ce` (masked strictly to `is_note_step & has_nontrivial_hitsounds`).
   - **Core SFT Hyperparameters (`configs/v4/train_v4_rc_ultra.yaml`)**:
     - Fused `AdamW` (`lr = 3e-4`, `min_lr = 1e-5`, `weight_decay = 0.02`, `betas = (0.9, 0.95)`, `warmup_steps = 1,000`, `total_steps = 40,000`, cosine decay, `val_every = 2,000`, `grad_clip = 1.0`, self-contained `ModelEMA(decay=0.999, warmup_steps=500)` persisting `num_updates`, optional `--resume <trainer_state.pt>` persisting optimizer/scaler/ema_num_updates/step/best_val_loss/patience/`elapsed_train_sec` for multi-session Colab runs);
     - `V4WindowedLengthBucketBatchSampler` bucketing by joint `L_est + 4 * N` into logical 4-chart buckets (`eff_batch_size = 32` charts/optimizer step), runtime-splitting any collated bucket violating dual token budgets (`len(sub_batch) * max_N <= 18,000` **AND** `len(sub_batch) * max_L <= 96,000`) into `2` or `1`-chart sub-batches (hard dataset filter `N_hard_max = 8,000`), stepping the optimizer strictly every `eff_batch_size = 32` accumulated charts and scaling every sub-batch backward loss strictly by `len(sub_batch) / eff_batch_size` (`grad_checkpoint_encoder = true` with `use_reentrant=False`, `bf16` AMP with `fp32` liquid scan).
   - **Exact Augmentation Pipeline Order** (leading zero-pad deleted as shift-invariant no-op!):
     1. **6-Anchor Cacheable Varispeed Polyphase Resampling** (`rate` sampled with `p = 0.30` uniformly from the 5 non-`1.0×` `SUNNY_RATE_ANCHORS`: `(0.88, 0.94, 1.06, 1.12, 1.18)`, applied synchronously across all 5 channels in `D1` and cached in the write-once NVMe Stage-1 cache by `(audio_sha256, rate_pct, frontend_cfg_hash)` — zero coprime `up=100` FIR stalls and zero `sunny_sr` interpolation error!): scales note timestamps & `BeatGrid` by `1/rate`, drops `dan:*` token falling back to the exact anchor `sunny:<bin>` from `sidecar_v4.parquet["sunny_sr_rates"]` (still subject to `p = 0.15` diff dropout, clamped `[2.0, 12.0]`);
     2. **Defensive Filter, Chord Row Grouping & Pre-Jitter `DECO_LN` Sanitization**: drop any residual `start_time_ms < 0.0` notes, group sorted notes within `<= 1.0 ms` (earliest timestamp, deduplicate lanes), clamp overlapping GT LN `end_time_ms` to `t_next_same_lane_row - 1 ms` **first**, then convert any pre-jitter `< 1.0 beat` stub LN to Rice (`gt_sustain_gate = 0`);
     3. **4K Horizontal Mirror** (`0123 ↔ 3210`, `p = 0.50`): flips `pr_pol:pos ↔ pr_pol:neg`;
     4. **`BeatGrid` Robustness Jitter** (`p = 0.30`): `±6 ms` phase jitter + `0.5× / 2×` octave relabeling applied with probability `p = 0.05`;
     5. **Post-Jitter `DECO_LN` Sanitization**: convert any LN whose post-jitter `dur_beats < 1.0` to Rice (`gt_sustain_gate = 0`);
     6. **Cached Wave-2 `AudioSSMResult` Lookup & Trailing-Note Extension**: reuse cached `1.0×` bar-level `AudioSSMResult` keyed by `(audio_sha256, raw_grid.base_beat_grid_hash())`, indexing BOTH `K=1` SSM recall, Layer-3 `z_layer` `bar_i`, and `phase_enc` via unshifted `raw_grid` at `t_note * rate - shift_ms` (on `0.5×/2×` octave-relabel samples, explicitly zero BOTH SSM recall AND Layer-3 `z_layer` `v_nov_crossed`!), extend per-chart `times_ms[-1] = max_gt_ms + 1.0` if a trailing note exceeds `T_song`, and compute `beat_phase_sin_cos(8)` dynamically from final jittered `BeatGrid` inside `encode()`.
2. **Stage 2 — On-Demand GRPO v4 Refinement (Deferred to Phase 5 — SFT-First Discipline)**:
   - Not built or run until converged 3-Loss SFT is audited on Layer-A diagnostics + blind Keysound audition AND `eval_real_chart_gate.json["gate_passed"] == True`.
   - When triggered: freezes Stage 2 Encoder and continuous heads (`α_i`, `dur_beats`); runs **on-policy rollouts at `cfg_scale = 1.0`** (`G = 6`, `temperature = 0.9`, applying the same `-log(sustain_pos_weight)` debiasing as inference!), computing GRPO clipped-ratio log-probs & exact categorical KL (`β_KL = 0.05`) strictly masked to actually-sampled discrete heads (`pointer` on `is_valid_step`; `chord, hitsound, volume` on `is_note_step`; `sustain_gate` on `is_note_step & is_deco_ln & active_lane`), mapping `dan:<tier>` prompts via `resolve_target_sunny_sr` for `R_diff` and `CraftCriticV4`. **MANDATORY Critic Zero-Point Offset Bridge** (shared identically with Phase-4 `--eval-val-metrics`!): shift each rollout's `(start_ms, end_ms, beat_grid)` by `delta = -(calibration.train_ref_lag_ms - target_zero_lag_ms)` and pass `ssm_beat_grid=orig_grid, ssm_crop_offset_ms=-delta` strictly when calling `CraftCriticV4` inside `GrpoRewardEngine` (never altering exported `.osu` timestamps!).

---

## 6. Incremental Build Phases, Project Structure & Commands

### Incremental Build Phases
- **Phase 1**: `v4/model/cochlear_async.py` (overlap-save `<100 MB/chunk` strictly causal complex ERB + `n_fft=8192` STFT chroma + single-pass SciPy `A1/A2/A3` triggers, pre-heartbeat `m_max` cap; consumes Wave-2 `v4/audio_ssm.py`).
- **Phase 2**: `v4/model/layers.py` + `v4/model/liquid_scan.py` + `v4/model/liquid_encoder.py` (PyTorch `>=2.2.0` guarded `fp32`-variance `RMSNorm`, unified portable `fp32` parallel scan + custom reverse-scan backward, padded-batch equivalence, `dt_sec` & `dt_beat` sensitivity).
- **Phase 3**: `v4/model/prefix_cond.py` + `v4/model/liquid_decoder.py` + `v4/model/liquid_v4_net.py` (2-phase causal decoder, 1D additive-bias per-item chunked span pointer, `K=1` sub-chunked bar-grouped SSM recall, inline `remaining_ln_hold_b`, `DECO_LN` legality, CFG, `<4.0 GB` VRAM / `<15 s` latency benchmark).
- **Phase 4**: `v4/training/dataset.py` + `losses.py` + `trainer_sft.py` + `configs/v4/*.yaml` → Phase-1 Ablations (`4` mandatory runs) → Full `v4-RC` SFT.
- **Phase 5 (Deferred, On-Demand)**: `v4/training/trainer_grpo.py`.

### File Allowlist (`Create`)
```text
Create: src/liquid_mania/v4/model/
        ├── __init__.py
        ├── layers.py                        # Self-contained PyTorch>=2.2 RMSNorm & SwiGLU (bias=False, zero ncps)
        ├── cochlear_async.py                # Overlap-save causal complex 48kHz ERB + 8192-FFT chroma + A1/A2/A3
        ├── liquid_scan.py                   # Unified portable fp32 parallel ContinuousLiquidScan + step() + custom bwd
        ├── liquid_encoder.py                # Unconditional 6-layer 3-timescale Bi-Liquid Encoder
        ├── prefix_cond.py                   # PrefixVocab (importing DAN_TIERS/STYLE_TAGS), dropout, CFG
        ├── liquid_decoder.py                # 2-phase causal decoder, 1D-bias span pointer, K=1 SSM, RC+DECO_LN
        └── liquid_v4_net.py                 # Typed V4ModelConfig/Request/Chart & weights_only=True ckpt
Create: src/liquid_mania/v4/training/
        ├── __init__.py
        ├── dataset.py                       # AudioLoader reuse, lazy sync_index_v4, 6-anchor cache, dual-budget sampler
        ├── losses.py                        # 3-loss native .osu SFT (L_time, L_note, L_hitsound)
        └── trainer_sft.py                   # Fused AdamW + standalone ModelEMA + bridged --eval-val-metrics + --resume
Deferred (Phase 5): src/liquid_mania/v4/training/trainer_grpo.py
Create: configs/v4/{ablation_phase1,train_v4_rc_ultra}.yaml
Create: tests/v4/test_liquid_v4_model.py
```

### Executable Commands
```powershell
# Local Windows unit & edge-case tests (strictly non-C: basetemp!)
C:\Users\DDyc\.gemini\antigravity\scratch\liquid-mania\.venv\Scripts\python.exe -m pytest `
  --basetemp=E:\liquid_mania_v4\tmp\pytest tests/v4/test_liquid_v4_model.py -q

# Local RTX 4080 CUDA SLA benchmark (Group 7 non-skipped: <4.0 GB VRAM, <15 s latency)
E:\liquid_mania_v4\_venv_cuda\Scripts\python.exe -m pytest `
  --basetemp=E:\liquid_mania_v4\tmp\pytest tests/v4/test_liquid_v4_model.py -k cuda -q
```

```bash
# Phase-1 Ablation run (Colab G4 Linux; unified bridged eval for BOTH Ablation 1 and Ablation 2)
python -m liquid_mania.v4.training.trainer_sft \
  --config configs/v4/ablation_phase1.yaml \
  --variant A2_D0 \
  --audio-mode webdataset \
  --subset /content/data/canonical/ablation_subset_2k.parquet \
  --canonical-dir /content/data/canonical \
  --webdataset-dir /content/data/webdataset \
  --salience-cache-dir /content/data/cache/critic_salience \
  --cache-dir /content/cache_v4_stage1 --cache-max-gb 30 \
  --eval-val-metrics --eval-val-limit 48 \
  --critic-ckpt /content/out/craft_critic_v4.pt \
  --calibration-path /content/out/calibration_v4.json \
  --out-dir /content/runs/ablation_A2_D0

# Full v4-RC SFT training (add --demucs-dir ONLY if D1 wins Ablation 2; supports --resume <trainer_state.pt> and --eval-only)
python -m liquid_mania.v4.training.trainer_sft \
  --config configs/v4/train_v4_rc_ultra.yaml \
  --audio-mode webdataset \
  --canonical-dir /content/data/canonical \
  --webdataset-dir /content/data/webdataset \
  --salience-cache-dir /content/data/cache/critic_salience \
  --cache-dir /content/cache_v4_stage1 --cache-max-gb 80 \
  --eval-val-metrics --eval-val-limit 48 \
  --critic-ckpt /content/out/craft_critic_v4.pt \
  --calibration-path /content/out/calibration_v4.json \
  --out-dir /content/runs/v4_rc_sft
```

### Mandatory Unit Tests (`tests/v4/test_liquid_v4_model.py`)
1. Stage-1 strictly causal complex Gammatone impulse alignment (`40 Hz` vs `4 kHz` peak timestamp difference `< 1.0 ms`, `< 2%` carrier ripple on a sustained `40 Hz` tone / `< 0.1%` at `150 Hz`), `n_fft = 8192` non-zero low-register `C2/F2` chroma bins, and pre-heartbeat `m_max = 24,000` cap on a `360 s` noisy signal asserting BOTH `L <= 24,000` AND `max(diff(times_ms)) <= 60.0 ms` (plus `A3` `m_max_a3 = 42,000` @ `0.88×` varispeed).
2. Unified `ContinuousLiquidScan` parallel-scan vs naive-sequential forward/backward equivalence (`atol=1e-5`), `exp(clamp(...))` overflow-free backward, `RMSNorm` `fp32`-variance `fp16` fallback parity, separate $\Delta t_k^{\text{sec}}$ & $\Delta b_k$ gradient flow (including Slow tier $\tau = 30\text{ s}$ under `bf16` AMP), and padded-batch vs single-item equivalence (`atol=1e-4`).
3. Strict Phase-A causality via `score_pointer_step(..., lengths=...)` (perturbing $t_i^{\text{gt}}$ yields `0.0` change in step-$i$ pointer logits; batched padded tails `k >= L - 1` strictly masked out of $\mathcal{W}_i$), 1D-additive-bias chunked `pointer_nll` parity vs unchunked reference (including empty-`W_i` `<EOS>` chunk), and `float64` zero-dead-zone bijective monotonicity ($\hat{t}_i > \hat{t}_{i-1}$, including `t_0^{gt} = 0.0 ms`, `t ≈ 400,000 ms`, and multi-note `60 ms` gaps).
4. `<SKIP_BREAK>` & `<EOS>` state machine on 10s silent intro + 8s mid-song break, verifying `L_time` `pointer_ce` stays active on `<SKIP_BREAK>`/`<EOS>` while Huber offset masks strictly to `is_note_step`, plus Layer-3 `z_layer` zero intra-bar novelty decay, crossed-bar Drop reset, and `2×` octave-relabel / `bar_i >= len(v_nov)` bounds guard.
5. `DECO_LN` overlap-first pre- & post-jitter `< 1.0 beat` sanitization, zero `log(0)` `NaN` on Rice notes, step-0 unblocked lanes (no tautological `-inf`), post-CFG legality mask with zero `(-inf)-(-inf)` `NaN`, sequential 3-held + 4th-lane `<= 3` cap, inline `remaining_ln_hold_b` `cummax` vs step parity, `PURE_RICE` 0-LN invariant, and flat-hitsound `L_hitsound` masking (with hitsound/volume strictly decoupled from `emit_emb`).
6. Unconditional Encoder `1×` pass under CFG, `pos`/`neg` state sync, `PR_POLARITY` flip on mirror, `K = 1` sub-chunked bar-grouped SSM recall causality (`0`-note prior bar, `<SKIP_BREAK>` query, & `b >= len(matched_prior_bar)` return zero residual; `> 64`-note bar parity), and `weights_only=True` `from_checkpoint(use_ema=True)` round-trip.
7. `@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")` benchmark asserting `< 4.0 GB` peak VRAM and `< 15 s` latency across a representative `2,500`-step decode (`bf16`/`fp16`, `batch=1`, `cfg_scale=1.5`, 3–4 minute song).

---

## 7. Boundaries

- **Always**: Keep recurrence state & decay in `fp32`; keep Stage 2 Encoder strictly unconditional; run Phase-1 ablations on `val` ONLY before full training; pass `--basetemp=E:\liquid_mania_v4\tmp\pytest` on local Windows runs and write all runs/caches outside `C:`.
- **Ask First**: Scaling model above `35M` parameters; introducing custom Triton/C++ kernels before profiling pure PyTorch/SciPy; enabling Phase-5 GRPO.
- **Never**: Import `ncps` inside `src/liquid_mania/v4/`; use `flex_attention` for raw pointer logits; leak `benchmark_holdout` into Phase-1 decisions; re-introduce `downsample_factor=8`, fixed `100Hz` `.pt` shards, SV, `beat_this`, or NPS conditioning; launch GRPO before `eval_real_chart_gate.json["gate_passed"] == True`.

---

## 8. Success Criteria

1. **Architecture & Edge-Case Tests**: `100%` pass across all 7 test groups in `tests/v4/test_liquid_v4_model.py`, `< 4.0 GB` peak VRAM, and `< 15 s` local inference latency on a 3–4 minute track.
2. **Phase-1 Ablation Evidence**: Documented empirical winner on `val` across `A1/A2/A3` (equal `4k` steps & matched wall-clock) and `D0/D1` (with `D2` run only if `D1 - D0 >= +0.03` on `S_val`).
3. **Final `v4-RC` Quality Bar (Sealed `benchmark_holdout` + `Fastest Crash ~ Gamma ~`)**:
   - **Keysound-Only Blind Test**: Generated `Fastest Crash ~ Gamma ~` Keysound-Only `.wav` clearly reproduces melody phrases, accents, and drum skeleton (verified via `eval-and-grpo` **Layer A** offline diagnostics + human audition);
   - **Zero Structural Failure**: `veto_active_hole == 0` (no active-section blank holes), `0` stub LNs (`<1.0 beat`), `0` overlapping LNs, `0` 50-second mechanical loops, clear Verse→Drop contrast & Chorus 1↔2 thematic echo;
   - **Validated Evaluator Margin**: Beats the archived `93` pure-Core `val` v3 baselines in `E:\liquid_mania_v4\v3_baselines\manifest.json` (and optional `benchmark_holdout` v3 rollouts from `best_v3_final.pt`) by **`>= +0.25`** mean `R_craft ∈ [0, 1]` on bridged **`CraftCriticV4`** with strictly higher Layer-B `R_env`, and lands inside the calibrated real-human 4K Tech Layer-A distribution band.

---

## 9. Alternatives Considered

| Decision Axis | Rejected Alternative | Why Rejected |
| :--- | :--- | :--- |
| **Long-Sequence Liquid Encoder** | Dense nonlinear `ncps.torch.CfC` / `fast_cfc.py` (6 Bi layers over `L=18k`) | Non-associative serial Python loop (`~432k` steps/batch), lacks dual-clock & explicit `τ` params, `~16–30 GB` activations; replaced by `fp32` parallel-associative `ContinuousLiquidScan`. |
| **Audio Frontend** | Uniform fixed-clock STFT as sole path | Discards non-uniform continuous-time LNN's adaptive resolution on sparse vs dense passages; retained as matched-budget `100 Hz` control `A3` so empirical `val` data decides cleanly. |
| **Phase A Sparse Pointer Scoring** | PyTorch `flex_attention` or 32-wide dense `MLP_rel` | `flex_attention` requires PyTorch `>=2.5` + Triton (breaks `>=2.2.0` & Windows) and omits raw per-key logits $s_{i,k}$; 32-wide `MLP_rel` bloats chunk activations `32×` (`~138–276 MB`) requiring checkpoint recompute. Monotonic per-item span `bmm` (`q_chunk_size=128`) + learned 1D piecewise-linear additive relative bias (`bias_t + bias_b`) is exact, portable, and `< 70 MB` across the entire song! |
| **Continuous Time Output** | Fixed `±4ms` residual, v3 open-loop 48-tick `Δt`, or Mapperatorinator 10ms grid | `±4ms` creates `52ms` dead zones in sparse `60ms` gaps; open-loop `Δt` drifts into 50s loops; 10ms grid adds `±5ms` quantization. Bijective sub-interval interpolation over `[t_lo, t_{k+1})` is 100% reachable, monotonic, and audio-anchored. |
| **RC Decorative LN Representation** | Explicit `LN_HEAD` + `LN_TAIL` event tokens | Allows arbitrary `<1.0 beat` stub LNs inside streams and complicates RC action space. Head-only `deco_sustain_gate` + `dur_beats >= 1.0` makes stub LNs structurally unrepresentable while keeping `v4-HB` separate in v4.1. |
| **Optimizer & Kernels** | `torch.optim.Muon`; upfront Triton + Numba/C++ kernels | `Muon` requires `torch>=2.9` and risks recurrent-transition instability; dual Triton/Numba kernels break Windows/Colab test parity before profiling justifies them. Fused `AdamW` + portable `fp32` PyTorch scan + C-compiled `scipy.signal` give 100% parity first. |
| **Conditioning Injection** | Conditioning both Encoder & Decoder | Breaks `v4-HB` Encoder reuse and doubles CFG VRAM/latency. Unconditional Encoder + Decoder-only Prefix Cross-Attn solves both. |

---

## 10. Risks & Mitigations

| Risk | Likelihood / Impact | Concrete Mitigation |
| :--- | :--- | :--- |
| **Async trigger underperforms uniform `A3` or floods on noisy tracks** | Medium / High | Unified `τ_ref = 1.5 ms`, single-pass normalized-salience cap `m_max = 24,000`, `-14 dBFS` RMS norm, and fair equal-step ablation against `A3`; switching to `A3` (`m_max_a3 = 42,000`) requires only a config toggle. |
| **Exposure bias / loop amplification in Audio-SSM Cross-Section Recall** | Medium / Medium | Trigger-independent Wave-2 SSM + `K = 1` best bar (`b' <= b - 8` or `b' <= b - 4` across a novelty peak) + `p = 0.30` per-query-bar recall dropout. |
| **`BeatGrid` phase/octave errors from ArrowVortex at inference** | Medium / High | Train-time `±6 ms` phase jitter & `5%` octave relabeling; dual physical $\Delta t^{\text{sec}}$ + musical $\Delta b$ clocks prevent single-clock fragility. |
| **`D1` Demucs winning ablation strains `<15s` / `<4 GB` local GPU SLA** | Low–Med / Medium | Sibling `studio-inference` (`service.py`) / `canonical-dataset` (`pack_webdataset.py`) run sequential `separate_file_5ch_48k` CPU offload + `empty_cache()` before Stages 1–4 (per `SPEC-studio-inference.md`) keeping `<4 GB` peak + optional conditional `D2` distillation only if `D1 - D0 >= +0.03`. |
| **Flat-hitsound Dan/Malody packs corrupt `L_hitsound`** | High / Medium | Loss-mask `L_hitsound` strictly to `has_nontrivial_hitsounds == True` charts. |

---

## 11. Out of Scope (Deferred)

- `v4-HB` (Hybrid/LN specialist decoder head & release-tech modeling) — deferred cleanly to v4.1 reusing `canonical-dataset` and the **unconditional** pretrained `liquid_encoder.py`.
- Phase-5 `trainer_grpo.py` implementation & optional `D2` Demucs distillation — deferred until converged SFT / `D1` ablation results empirically justify them.
