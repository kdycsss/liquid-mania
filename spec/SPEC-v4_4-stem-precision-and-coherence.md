# Spec Delta: Liquid-Mania v4.4 — Stem Transient Precision, Beat-Gated Coherence & Low-Variance Decoding (`v4.4-stem-precision-and-coherence`)

> **Status**: `gate-g0.5-locked + orthogonal-tech-precision (rev 5 — Q1=A1 htdemucs_ft shifts=1, Q2=B2 full v4.4, Q3=M2 ~23.2M locked; Gate G0.5 Round 7 PASSED 40/40 Synthetic Double-Green, All-4-Suite Isolation Green, JUNE 11/11, cfg_hash=4b63bc9be9a53d2b; Rev 5 Orthogonal Tech Precision 6-point upgrade locked)`  
> **Parent Specs**: [SPEC-canonical-dataset.md](file:///C:/Users/DDyc/.gemini/antigravity/scratch/liquid-mania/spec/SPEC-canonical-dataset.md), [SPEC-eval-and-grpo.md](file:///C:/Users/DDyc/.gemini/antigravity/scratch/liquid-mania/spec/SPEC-eval-and-grpo.md), [SPEC-liquid-v4-model.md](file:///C:/Users/DDyc/.gemini/antigravity/scratch/liquid-mania/spec/SPEC-liquid-v4-model.md), [SPEC-studio-inference.md](file:///C:/Users/DDyc/.gemini/antigravity/scratch/liquid-mania/spec/SPEC-studio-inference.md), [SPEC-v4_3-songformer-and-style.md](file:///C:/Users/DDyc/.gemini/antigravity/scratch/liquid-mania/spec/SPEC-v4_3-songformer-and-style.md)  
> **Capability Map IDs Touched**: `canonical-dataset`, `liquid-v4-model`, `eval-and-grpo`, `studio-inference`

---

## 0. Capability Map & Build Order

v4.4 bundles 4 independently testable capability upgrades across the existing modular boundary with strictly acyclic dependencies, **gated upfront by a DAW Ground-Truth Frontend Audit Loop (`Gate G0.5`)** so the final acoustic tensor fed to the model is empirically calibrated against true multitrack stems/MIDI before spending cloud GPU hours on 9,757 songs:

| Module ID | v4.4 Responsibility | Depends On | Can Ship / Verify Independently? |
| :--- | :--- | :--- | :--- |
| `canonical-dataset` | **Pillar A + A.5**: **`htdemucs_ft (shifts=1)`** 4-stem separation + **DAW Project Ground-Truth Frontend Audit Bench (`Gate G0.5`)** + resumable cloud stem sharding + musicality-aware SFT corpus weighting | — | Yes (DAW ground-truth SNR/lag/bleed loop iterates locally until green before full 9.7k run) |
| `liquid-v4-model` | **Pillar B + C**: Stage-1 v4.4 self-normed per-stem transient slopes + 3-band drum split + 0.5 ms sub-frame peak offsets (`441D`), continuous sub-frame anchor lerp, Beat-Gated Acoustic/Mirror SSM Recall, 2-step horizon auxiliary head, `emit_emb` dropout, and **asymmetric Encoder capacity** | `canonical-dataset` | Yes (DAW glass-box probe + unit/gradient/AST tests + teacher-forced fill probe) |
| `eval-and-grpo` | **Pillar D**: Sub-beat accent fidelity, brake/rest stop precision & beat-gated motif consistency diagnostics, 15-family `CraftCriticV4` v4.4 (Gate G3), **transient/fill-focused SFT loss**, clean-slate SFT v4.4 + GRPO v4.4 | `liquid-v4-model` | Yes (Real-Chart Validation Gate v4.4 + `JUNE` 11-fill gate + 200-song OMSC V2) |
| `studio-inference` | **Pillar E**: Encoder-once `Best-of-N` (`CraftCritic` + sub-beat accent reranker), low-temp clamp fix, timing-alignment self-audit telemetry, optional beat-gated soft mirror & `htdemucs_ft` Studio pipeline | `liquid-v4-model`, `eval-and-grpo` | Yes (full v4.4 E2E Studio + backward compatibility for v4.3 checkpoints) |

**Build Order (B2 Confirmed)**: `Gate G0.5 (DAW Audit Bench + Pillar A/B DSP Calibration Loop)` → `canonical-dataset (9.7k htdemucs_ft)` → `liquid-v4-model` → `eval-and-grpo` → `studio-inference`

> **Living Spec Contract (Gate G0.5 LOCKED — Rev 4)**: Through 7 closed-loop raw-signal calibration rounds against exact DAW ground-truth stems/MIDI and synthetic torture fixtures (`daw_frontend_audit_round7.json`, `g05_llm_forensic_round7.md`), all Pillar A/B DSP parameters in §3.1–§3.2 (`htdemucs_ft shifts=1, overlap=0.25`, 6-band zero-phase LR8 drum bank, per-role SuperFlux/zero-lag slopes, mix/P95-relative + `> 6 kHz` 43.07 Hz STFT hop-artifact gating, cymbal-guarded `peak_offset_drums`) are now empirically calibrated and **LOCKED** (`D1/A3 cfg_hash=4b63bc9be9a53d2b`, `D0/A2 cfg_hash=a80e1b94eec112ff`).

---

## 1. Surfaced Assumptions (Confirm or Correct Before Planning)

1. **Full clean-slate SFT + GRPO retrain on Colab Blackwell G4 / H100**: Required because Stage-1 acoustic dimensions (`354D → 429D`, total D1 `366D → 441D`), stem normalization statistics, sub-frame peak offsets, continuous anchor interpolation, and Beat-Gated SSM Recall change the encoder/decoder representation fundamentally.
2. **Local disk `E:\` constraint (~2.0 GB free)**: All `9,757`-song re-separated stem shards and `u8z` Stage-1 caches live strictly on **Colab NVMe + Google Drive** (zero heavy writes to `C:` or `E:`; local `E:\` only stores final checkpoints ~75 MB, `calibration_v4_4.json`, `craft_critic_v4_4.pt`, and temporary test files).
3. **Preserve all shipped v4.3 / v4.3.1 wins unchanged**: Keep MMA hierarchical style taxonomy (`3 Major + 8 Subtype + independent Tech + per-section Rest`), 12D SongFormer macro-structure, 25 ms same-lane refractory legality mask, gentle OHT/OHJ/anchor ergonomics, 1:1:1 balanced style-major GRPO prompts, unified Studio difficulty slider (`2.0★–12.0★` + `Dan±`), and zero NPS conditioning/rewards.
4. **Strict AST isolation preserved**: `v4.model`, `v4.timing`, `v4.audio_ssm`, and `v4.eval` continue to forbid `demucs`, `transformers`, `songformer`, `audio_separator`, `torchaudio`, and `liquid_mania.inference` imports.
5. **Backbone capacity — Asymmetric Encoder-Only Scaling LOCKED (`Q3 = M2`, `~23.2M`, NOT `35M`)**:
   - Empirical v4.3 SFT curves (`v4_3_sft_grpo_status.json`) on `~7,874` eligible charts (`~20M` note steps, ~80 epochs over 20k steps) showed mild late-SFT Decoder overfitting after step 18k (`r_craft: 0.727 → 0.706`, `r_env: 0.524 → 0.481`). Symmetrically scaling to `35M (d=512, enc=8, dec=4)` would overfit the Decoder harder and slow Best-of-3 decoding by `~1.8×`.
   - Conversely, the **Encoder** ingests `~150M+` 10 ms audio frames across the corpus (`~8×` more frames than chart steps) and now processes a richer `449D` (`441D + 8D` beat phase) multi-stem transient stream. Keeping the Decoder compact at **`d_model=384, dec_layers=3`** (zero Best-of-3 slowdown, low overfitting risk) while adding **`+2` Fast/Mid Bi-Liquid Encoder layers (`enc_layers: 6 → 8`, schedule `3 Fast [2–50ms] + 3 Mid [0.1–1.5s] + 2 Slow [2–30s]`, total `~23.2M` params)** specifically boosts millisecond onset & fill perception with only `+0.03 s` single-pass encode overhead. *(LOCKED: Q3 = M2 confirmed by user.)*

---

## 2. Objective & Empirical Motivation

Forensic analysis of v4.3.1 (`v4_3_1_grpo_best.pt`) on `inoqx - JUNE` (`205 BPM`, `sunny:9.50`, `jacks/chordjacks`) and the `516`-chart high-SR human chordjack corpus revealed **4 root causes** behind player-reported rhythmic glitches, inconsistent repeated phrases, and high seed-to-seed gacha variance:

1. **Missing Per-Stem Transients & Mix-Stat Z-Norm Suppression (`cochlear_async.py`)**:
   - Currently, Mix has `fast(64) + harm(64) + slope(64)`, whereas the 4 Demucs stems (`drums, bass, vocals, other`) ONLY have `fast(16) + harm(16)` (zero per-stem onset slope!) and are Z-normalized by **Mix** mean/std. On loud EDM (`rms=0.77`), quieter snare/tom fills sink to `drmFast = -0.44..-0.63`, and point-sampling at `10 ms` A3 timestamps can step right over sharp `2–4 ms` attacks.
   - Ablation proof: zeroing `drums` (`216:248`) made all 11 sub-beat `.75` fills invisible (`P(2)=0.88–0.97`), yet on `m=39.2/39.3` the depressed `drums` Z-score suppressed `.50` (`P(4)` dropped `0.65/0.74 → 0.01/0.08`), inverting `42334` into `42244` (`2442`).
2. **Pre-Attack Frame Snapping (`-3.8 ms` Note Bias + Left-Edge `k_anchor`)**:
   - Generated notes sit `~3.8–4.4 ms` ahead of causal drum attacks (influenced by `target_zero_lag_ms=3.0` and left-edge `k_anchor = floor(t_cur / 10ms)` discarding sub-frame `alpha`). Moving the anchor `+8 ms` onto the attack peak flipped `m=39.3` from `42244` straight to `42444` (`P(4): 0.08 → 0.49`).
3. **1-Step Autoregressive Lock-In & Coarse Bar-Level SSM Recall (`audio_ssm.py` + `liquid_decoder.py`)**:
   - **Coarse bar-level SSM**: Bar-level 8-bin Mel+Chroma cosine matched Bar 39 (double-1/4th fills on Beats 2–3) to empty Bar 23 with `sim_bar = 0.991`, even though per-beat drum cosine dropped to `0.919 / 0.911` on Beats 2–3 (vs `0.997 / 0.974` on Beats 0–1). Hard bar-copying would ruin fills; weak bar-level SSM (`NO-SSM` moved probs by only `0.01–0.02`) failed to unify identical phrases (`m=27.3, 31.2, 33.3, 39.2` received 4 different treatments).
   - **Autoregressive cascade**: Forcing `sub 2 = 3` in counterfactual ablation flipped **9 / 11** true fills immediately to `P(sub 3 = 3) = 0.95–0.99` (`42334`), proving the encoder hears `.75` but 1-step decoding fails to plan the 2-step `3-3-4` contour at `.50`.
4. **High Decoding Variance & Blind Reroll Selection (`service.py`)**:
   - Across 3 seeds at default `T=0.85`, `JUNE` varied by **828 notes** (`5,640` vs `6,468`) and fluctuated between `42334+42334` (`s=1,3`) and `42244+42244` (`s=2`). Meanwhile, `_maybe_reroll_for_quality` hard-clamped user temperatures back up to `>= 0.70` and accepted the first candidate passing `±0.50★` SR without checking `CraftCritic` or sub-beat accent fidelity.

---

## 3. Architecture & New Behavior

### 3.1 Pillar A — Higher-Fidelity 4-Stem Separation (`htdemucs_ft`) & DAW Project Ground-Truth Frontend Audit Bench (`canonical-dataset`)

1. **Production Separator (`audio_loader.py` — Decision A1 Empirically Locked in G0.5 Round 4)**:
   - Parameterize `separate_stereo_44k1_to_4stems_48k(..., model_name=..., shifts=None, overlap=0.25)` retaining `DEFAULT_DEMUCS_MODEL = "htdemucs"` (`shifts=0`) for v4.0–v4.3 backward compatibility and exposing **`V44_DEMUCS_MODEL = "htdemucs_ft"`** (which defaults to **`shifts = 1, overlap = 0.25`** when `shifts is None`, and is the default across `build_demucs_ft_shards.py`, `daw_frontend_audit.py`, and Studio v4.4). Uses the exact existing `demucs==4.1.0` package and `STEM_ORDER = ("mix", "drums", "bass", "vocals", "other")`, achieving ~10.5–11.2 dB Drums SDR and ~11.5–12.0 dB Bass SDR.
   - **Empirical `shifts=1` vs `shifts=2` Lock**: Round 4 Real DAW ablation (`daw_frontend_audit_round4_shifts2.json`) confirmed `shifts=2` yields `<= 0.0015` stem-correlation delta while slightly regressing `melody`, `phase_drift`, and silent-section leakage at `~2×` GPU compute; `shifts=1, overlap=0.25` is therefore locked for production sharding.
   - Resumable multi-worker GPU cloud sharding CLI (`src/liquid_mania/v4/dataset/build_demucs_ft_shards.py`) extracts all `9,757` canonical songs on Colab Blackwell G4/H100 (`--codec opus` -> `opus_64k_mono_48k`, verified `+0.0000 ms` impulse lag), storing atomic PAX shards (`demucs_shard_XXXX.tar` + `demucs_index.parquet`) on Google Drive under `demucs_ft_v4_4/`, zero local `E:\` or `C:` bloat.

2. **Pillar A.5 — DAW Project Ground-Truth Frontend Audit Bench (`Gate G0.5`, Ultra-Strict Closed-Loop Calibration)**:
   - **Core Idea**: Instead of guessing whether Demucs + Cochlear DSP preserves subtle snare fills, fast double-hit rolls, melodic arps, vocal attacks, accent velocity tiers, and abrupt stops, we introduce a **Glass-Box Ground-Truth Bench** (`src/liquid_mania/v4/dataset/daw_frontend_audit.py`) that feeds ONLY the **rendered stereo mix** (`mix_dynamic.wav` and `mix_brickwall_mp3.mp3` — zero GT stem leakage into the model frontend!) through `Pillar A (htdemucs_ft)` → `Pillar B (cochlear_v4_4)` and quantitatively evaluates the **exact final `429D / 441D acoustic_u` tensor** against **100% ground-truth isolated dry stems & MIDI note timestamps**!
   - **Supported Ground-Truth Sources** (stored under `E:\liquid_mania_v4\daw_bench\`, budget `<= 350 MB` on `E:\`):
     - **Track Group 1 — Real Multitrack / DAW Project Corpus (`manifest.json`)**: 4–6 curated open-licensed studio/DAW multitracks (e.g., Cambridge-MT Electronic/EDM/Rock/Pop, Babyslakh/Slakh MIDI+stems, open DAW demos) plus any user-supplied FL Studio / Ableton / Logic project folder containing sample-aligned 48 kHz isolated stems (`kick/snare/hat/drums`, `bass`, `vocals`, `lead/other`), optional `.mid`, clean `-14 LUFS` `mix_dynamic.wav`, and `-5 LUFS + 192 kbps MP3` `mix_brickwall_mp3.mp3`.
     - **Track Group 2 — Deterministic 48 kHz Synthetic Rhythm-Game Stress Suite (6 brutal fixtures, zero copyright)**:
       1. `syn_hardstyle_masked_fills`: 205 BPM brickwalled `0 dB` Hardstyle Kick + `-6 dB` & `-9 dB` double-1/4th Snare/Tom fills (`42334`) + heavy offbeat saw bass.
       2. `syn_speedcore_triplet_rolls`: 220–260 BPM rapid `1/6` (`~38–45 ms` IOI) & `1/8` / `1/4` (`~31–63 ms` IOI) double-snare & kick rolls testing distinct valley separation (`<= 0.55`).
       3. `syn_dense_arp_under_bass`: 180 BPM dense 16th-note bright lead synth arps + piano chords over sidechained sub-bass (`other_slope` melody attack recall).
       4. `syn_abrupt_brakes`: Loud dense full-band beats cutting sharply to 1-beat & half-beat complete silence brakes/stops (`< 15%` energy within `<= 25 ms`, zero ghost ringing).
       5. `syn_vocal_chops_and_silent_guard`: Syncopated formant/vocal chops (`vocals_slope`) + pure instrumental (zero vocals) and drumless break (zero drums) testing `silent_stem_noise_ceiling <= 0.35`.
       6. `syn_accent_velocity_ladder`: Ground-truth 4-tier velocity/accent hierarchy (`ghost -12 dB < normal -6 dB < accent -2 dB < crash+kick 0 dB`) testing pairwise ordering (`>= 98.0%`) and Spearman (`>= 0.90`).
     - **Track Group 3 — Real-Song Regression Probe (`inoqx - JUNE` 11-Fill Head-to-Head)**: Compares v4.3.1 (`htdemucs, shifts=0` + `v4.2`) vs v4.4 (`htdemucs_ft, shifts=1` + `v4.4`) on `m=19.3, 27.3, 31.2, 33.3, 37.3, 39.2, 39.3, 43.3, 55.3, 57.3, 79.3` (`BPM=205.0007, offset=76 ms`).
   - **Expanded 4-Category Ultra-Strict Gate G0.5 Metric Suite (16 Quantitative Metrics + Dual-Master + LLM Raw-Signal Gate)**:
     All continuous peak times are reconstructed directly from `acoustic_u` as $t_{\text{pred}} = t_{k_{\text{peak}}} + 5.0 \cdot \delta_{\text{peak}}[k_{\text{peak}}]$ (sign convention: $\text{lag} = t_{\text{pred}} - t_{\text{gt}}$, positive = late, negative = early; codec encoder delay compensated at decode):

     | # | Category | Metric Key | Exact Definition (Evaluated on `acoustic_u`) | Ultra-Strict Gate |
     | :-: | :--- | :--- | :--- | :--- |
     | 1 | Timing & Phase | `onset_lag_median_ms` | $\operatorname{median}(\lvert t_{\text{pred}} - t_{\text{gt}} \rvert)$ across all matched primary onsets (also report signed median bias, target $\lvert \text{bias} \rvert \le 1.0\text{ ms}$) | **`<= 1.5 ms`** |
     | 2 | Timing & Phase | `onset_lag_p90_ms` | 90th percentile of $\lvert t_{\text{pred}} - t_{\text{gt}} \rvert$ across matched primary onsets | **`<= 3.5 ms`** |
     | 3 | Timing & Phase | `onset_lag_p99_ms` | 99th percentile of $\lvert t_{\text{pred}} - t_{\text{gt}} \rvert$ across matched primary onsets | **`<= 6.0 ms`** |
     | 4 | Timing & Phase | `subframe_peak_offset_mae_ms` | $\operatorname{mean}(\lvert (t_k + 5.0\cdot \delta_{\text{peak}}[k]) - t_{\text{gt}} \rvert)$ on matched in-bin primary onsets ($t_{\text{gt}} \in [t_k - 5, t_k + 5]\text{ ms}$) | **`<= 0.8 ms`** |
     | 5 | Timing & Phase | `phase_drift_across_song_ms` | $\lvert \operatorname{median}(\text{lag}_{\text{last 25\%}}) - \operatorname{median}(\text{lag}_{\text{first 25\%}}) \rvert$ across track duration (catches resample/chunk drift) | **`<= 0.5 ms`** |
     | 6 | Critical Onset ("踩音") | `primary_kick_recall_10ms` | Recall of GT primary kick onsets matched within $\pm 10.0\text{ ms}$ in `drums_kick_slope` / `drums_slope` | **`>= 99.5%`** |
     | 7 | Critical Onset ("踩音") | `primary_snare_clap_recall_10ms` | Recall of GT primary snare/clap/tom onsets matched within $\pm 10.0\text{ ms}$ in `drums_snare_slope` | **`>= 99.0%`** |
     | 8 | Critical Onset ("踩音") | `masked_fill_recall_15ms` & `masked_fill_snr` | Recall within $\pm 15.0\text{ ms}$ AND linear peak-to-decay SNR (`peak / local_decay_baseline`) of `-6 dB` snare/tom fills under `0 dB` kick & offbeat bass (`-9 dB` fills reported as diagnostic) | **`>= 98.0%`** AND **`>= 3.5x`** |
     | 9 | Critical Onset ("踩音") | `fast_roll_separation_rate` | Fraction of `220–260 BPM` rapid double-hits (`1/6` `~38–45 ms` & `1/8` `~31–34 ms`, plus `1/4` `~57–68 ms`) showing 2 distinct peaks within $\pm 10\text{ ms}$ of GT AND intermediate valley $\le 0.55 \cdot \min(p_1, p_2)$ | **`>= 98.0%`** |
     | 10 | Critical Onset ("踩音") | `accent_tier_pairwise_acc` & `accent_tier_spearman` | Pairwise ranking accuracy across distinct velocity/accent tiers (`ghost < normal < accent < crash+kick`) AND Spearman $\rho$ between GT accent tier and `acoustic_u` peak salience | **`>= 98.0%`** AND **`>= 0.90`** |
     | 11 | Critical Onset ("踩音") | `brake_stop_clean_rate` | Fraction of abrupt silence brakes where `acoustic_u` fast/transient energy drops `< 15%` of pre-stop peak within `<= 25 ms` AND has zero ghost ringing peaks (`<= 0.35` & `< 15%` peak) across `[t_stop + 25 ms, t_end - 10 ms]` | **`>= 99.0%`** |
     | 12 | Critical Onset ("踩音") | `melody_lead_attack_recall_15ms` | Recall of GT lead-synth/piano note attacks within $\pm 15.0\text{ ms}$ in `other_slope` (with separate `foreground` slice) | **`>= 95.0%`** (`>= 98.0%` foreground) |
     | 13 | Critical Onset ("踩音") | `vocal_attack_recall_15ms` | Recall of GT vocal chop / phrase attacks within $\pm 15.0\text{ ms}$ in `vocals_slope` | **`>= 95.0%`** |
     | 14 | Isolation & Contrast | `stem_bleed_false_alarm` | Fraction of pure non-drum onsets (bass/synth/vocal with no drum within $\pm 25\text{ ms}$) falsely triggering `drums_slope` / `drums_snare_slope` above onset threshold | **`<= 2.0%`** |
     | 15 | Isolation & Contrast | `kick_to_snare_leakage` | Ratio $\operatorname{mean}(\text{snare\_slope @ pure kick}) / \operatorname{median}(\text{snare\_slope @ active snare})$ on isolated kick-only beats (no snare/hat within $\pm 25\text{ ms}$) | **`<= 5.0%`** |
     | 16 | Isolation & Contrast | `active_snare_z_min` | Minimum (synthetic `-6 dB`+ fills) / P05 (real DAW prominent snares; strict min also logged) of `drums_snare_env` (self-normed Z-score) at GT snare onsets | **`>= +1.2`** |
     | 17 | Isolation & Contrast | `silent_stem_noise_ceiling` | Max absolute `stem_fast` AND max `stem_slope` across truly absent/silent stems (stem global RMS `< -45 dBFS`, e.g., vocals in instrumental / drums in drumless break) | **`<= 0.35`** |
     | 18 | Robustness & Forensic | `dual_master_pass` & `llm_forensic_signoff` | Metrics #1–#17 pass independently under BOTH **`dynamic` (`-14 LUFS`)** AND **`brickwall_mp3` (`-5 LUFS` + `192k MP3`)**; PLUS direct LLM forensic sign-off on raw millisecond slices (`daw_g05_raw_slices_round<N>.md` → `g05_llm_forensic_round<N>.md`) & `@g05-verifier` independent approval | **100% BOTH Masters + LLM & Verifier Sign-Off** |

   - **Closed-Loop Iterative Calibration Workflow**: Run `daw_frontend_audit.py` locally on RTX 4080 (`< 60 s`), outputting `daw_frontend_audit_round<N>.json` AND `daw_g05_raw_slices_round<N>.md` (compact 10 ms numeric tables + ASCII sparklines + 2 ms raw waveform & dry GT-stem attack markers + top-5 worst misses/lag/bleed outliers + `JUNE m=39.2–39.3`). Inspect raw millisecond time-series directly (no blind trust in averages!), diagnose exact physical/DSP causes (`t_peak` group-delay offset, causal vs zero-phase crossover, `slope_lag_ms`, `gamma`, crossover Hz, `std_floor`, `shifts=1 vs 2`, peak-offset gating), write `g05_llm_forensic_round<N>.md`, iterate Pillar A/B DSP + update §3.1–§3.2 with winning empirical parameters, and ONLY launch full 9,757-song cloud extraction once **ALL Gate G0.5 metrics + LLM raw-signal audit + independent verifier pass cleanly**!

3. **SFT Corpus Musicality Hygiene (`dataset.py` + `build_sidecar.py`)**:
   - Re-run causal onset sync check with **`target_zero_lag_ms = 0.0`** (aligned strictly to true onset attack, eliminating the v4.3 `-3.8 ms` systematic early drift).
   - Compute `subbeat_accent_fidelity` offline across training charts and softly downweight the bottom-10% off-accent mushy human charts (`0.4×` sampling weight) so the model learns sharper musicality from clean human mappers.

---

### 3.2 Pillar B — Stage-1 Frontend v4.4 (`frontend_version = "v4.4"`, `cochlear_async.py`)

Eliminates stem transient blindness, Mix-stat suppression, and inter-frame peak aliasing while keeping Stage-1 frozen, deterministic, and BeatGrid-independent:

1. **Bin-Max-Pooled Multi-Scale & SuperFlux Zero-Lag Transient Slopes (Zero Aliasing at 10 ms A3 Grid)**:
   - On the 2 kHz (`0.5 ms/sample`) aligned Gammatone envelopes (Mix 64-ERB and each stem's 16-ERB groups) and 6-band drum envelopes, compute per-role zero-lag-aligned multi-scale onset slopes with an 8 ms preceding-peak SuperFlux baseline (suppressing vibrato/sustain re-triggers while keeping crisp double-hit valleys):
     - **Mix (`64-ERB`)**: causal `2.0 ms / 6.0 ms (0.85w)` multiplied by a **zero-phase `10 ms` (`±5 ms`) raw-waveform brake gate** (`mix_rms_db - 42 dB`) eliminating `-19 ms` low-ERB Gammatone pre-ringing on abrupt stops (`brake_stop_clean_rate = 1.000`).
     - **`drums` (`16-ERB`)**: `+1/-3` (`+0.5/-1.5 ms`) fast + `+3/-9` (`0.70w`) body, `sf = 0.45`, `smooth = 0.0 ms`.
     - **`other` (`16-ERB`)**: `+2/-2` (`+1.0/-1.0 ms`) fast + `+2/-8` (`0.65w`) body, `sf = 0.20`, `smooth = 0.5 ms`.
     - **`vocals` (`16-ERB`)**: `0/-4` (`0/-2.0 ms`) fast + `+1/-11` (`0.75w`) body, `sf = 0.65`, `smooth = 0.9 ms`.
     - **`bass` (`16-ERB`)**: `+1/-3` (`+0.5/-1.5 ms`) fast + `+2/-10` (`0.70w`) body, `sf = 0.20`, `smooth = 0.5 ms`.
   - Instead of single-point sampling at 10 ms grid points (which can step over sharp 2–4 ms attacks), apply **centered 10 ms bin max-pooling** over `[t_k - 5 ms, t_k + 5 ms]` (20 samples at 2 kHz) for all slope channels.
2. **Mix-Relative & P95-Relative Active-Gated Per-Stem Self-Standardization + `> 6 kHz` STFT Hop-Artifact Guard**:
   - For each stem `s ∈ {drums, bass, vocals, other}`, compute `mean_s[g], std_s[g]` strictly over active frames above the perceptual-norm-aware broadband floor `max(-45 dBFS, mix_scaled_rms_db - 30 dB, active_p95_db - margin)` (`vocal_p95_margin_db = 22.0 dB` for `vocals`, `26.0 dB` for other stems), guarded by a `40 ms` sustained activity gate on `other` (slope & env) and `vocals` env (`20 ms` on `vocals` slope to avoid consonant-to-vowel onset ramp lag) plus globally absent-stem damping (`active_frac < 0.015` -> `absent_scale <= 0.08`).
   - **Per-ERB-Group Gating (`43.07 Hz` `htdemucs_ft` Hop-Discontinuity Suppression)**:
     - `fc <= 6 kHz`: `std_floor = max(0.15 * mix_std[g], 0.06)` with `vocal_erb_narrowband_offset_db = 10.0 dB` on `vocals` (`grp_thresh_lo = max(-52, mix_db - 42, active_p95_db - 32)` vs `-40 / -26` for other active stems), preventing narrowband formant clipping on quiet vocal attacks.
     - `fc > 6 kHz` (ERB groups `12–15`, where `htdemucs_ft`'s `1024/44100 = 23.22 ms` STFT hop injects a `43.07 Hz` artifact): strict floor `max(-44 dBFS, mix_scaled_rms_db - 32 dB)` and `std_floor >= max(0.25 * mix_std[g], 0.15)`, cutting silent-stem noise ceiling **520×** (`9.374 -> 0.018 / 0.000`).
   - Each stem emits **`48` dims** (`fast_self(16) + harm_self(16) + slope_peak_self(16)`) instead of `32` dims (`4 × 48 = 192` dims).
3. **Drums 6-Band Zero-Phase Analytic LR8 Analysis -> 3-Subband Dedicated Macro Transients (`+6` dims in macro block)**:
   - Filter the `drums` stem at 48 kHz using **FFT overlap-save zero-phase analytic Linkwitz-Riley 8th-order (`drum_crossover_order = 4`, `p = 2 * order = 8`, `-11.5`-sample boxcar-center alignment)** filters calibrated in Gate G0.5 Rounds 1–7:
     - **Kick (`20–160 Hz`) + `0.28×` Kick-Punch (`90–180 Hz`)** (`drum_kick_gamma = 7.5`; delayed `-3/-7` fast + `-3/-13 (0.85w)` body, `sf = 0.0`): excludes the `180–220 Hz` snare shell fundamental while preserving sub/punch attacks.
     - **Bridge (`160–340 Hz`)** + **Snare / Clap / Tom (`340–2800 Hz`, `gamma = 8.0`)** + **Snare-Wire (`750–2800 Hz`)**: applies forward-looking `[-8, +14 ms]` kick/bridge dominance cancellation (`ratio_lo = 2.35, ratio_span = 0.45, alpha = 0.42, bridge_mult = 2.1`) gated by `750–2800 Hz` snare-wire immunity (`wire_hi = 1.6, wire_span = 0.6`), with `+1/-3` fast + `+1/-7 (4.0 ms, 0.45w)` body & `drum_superflux_snare_weight = 0.70`.
     - **Hi-Hat / Cymbal / Ride (`2800–16000 Hz`, `gamma = 8.0`)**: `+1/-3` fast + `+1/-7 (0.45w)` body, `sf = 0.70`, `min_std_override = max(0.25 * mix_std_hat, 0.12)`.
   - Output `[self_norm_log_env, bin_max_pooled_slope]` @ 100 Hz (`6` dims total). Guarantees `0.0%` synthetic `kick_to_snare_leakage` while detecting `-6 dB` (`57–96×` SNR) and `-9 dB` (`33–73×` SNR) masked snare/tom fills!
4. **Sub-Frame `0.5 ms` Peak Offset Channels (`+5` dims for `D1`, `+1` dim for `D0`)**:
   - While computing centered 10 ms bin max-pooling over `[t_k - 5 ms, t_k + 5 ms]` (20 samples @ 2 kHz) for `mix` and each of the 4 stems, record the exact **fractional peak location** $\delta_{\text{peak}} = (t_{\text{argmax}} - t_k) / 5.0 \in [-1, +1]$ (smoothly gated with `peak_offset_gate_lo = 0.15, peak_offset_gate_hi = 0.35`).
   - **Cymbal Guard on `peak_offset_drums`**: Computed from `max(1.15 * sf_kick, sf_snare, 0.35 * sf_hat)` so continuous cymbal wash never hijacks kick/snare sub-frame timing (`subframe_peak_offset_mae_ms = 0.494 ms` Dyn / `0.597 ms` BW+MP3).
   - Gives the Encoder, pointer, and `mlp_alpha` **`0.5 ms` exact onset timing inside every 10 ms frame** (crucial for 220–260 BPM `1/6`・`1/8` bursts and tight triplet fills) without doubling sequence length or VRAM!
5. **Exact Locked v4.4 Acoustic Tensor Layout (`V44_CHANNEL_SLICES`)**:
   - Stage-1 offline cochlear constants: `STAGE1_ACOUSTIC_DIM_D0_V44 = 221`, `STAGE1_ACOUSTIC_DIM_D1_V44 = 429`.
   - Full Stage-2 constants (appending 12D dynamic SongFormer macro-structure): `ACOUSTIC_DIM_D0_V44 = 233`, `ACOUSTIC_DIM_D1_V44 = 441` (`D_u = 449` with 8D beat phase).
   - **Locked `D1` Channel Map (`cochlear_async.V44_CHANNEL_SLICES` / `get_v44_channel_map("D1")`)**:
     - `[0:64]` `mix_fast` (64), `[64:128]` `mix_harm` (64), `[128:192]` `mix_slope` (64, bin-max-pooled), `[192:216]` `mix_chroma` (24)
     - `[216:264]` `drums`: `[216:232]` `drums_fast` (16), `[232:248]` `drums_harm` (16), `[248:264]` `drums_slope` (16)
     - `[264:312]` `bass`: `[264:280]` `bass_fast` (16), `[280:296]` `bass_harm` (16), `[296:312]` `bass_slope` (16)
     - `[312:360]` `vocals`: `[312:328]` `vocals_fast` (16), `[328:344]` `vocals_harm` (16), `[344:360]` `vocals_slope` (16)
     - `[360:408]` `other`: `[360:376]` `other_fast` (16), `[376:392]` `other_harm` (16), `[392:408]` `other_slope` (16)
     - `[408:418]` `macro_v42` (10: 4 mix + 6 stem loudness/dominance, identical semantics to v4.2)
     - `[418:424]` `drums_3band` (6): `418=drums_kick_env`, `419=drums_kick_slope`, `420=drums_snare_env`, `421=drums_snare_slope`, `422=drums_hat_env`, `423=drums_hat_slope`
     - `[424:429]` `subframe_peak_offset` (5, in `[-1, +1]`, $\delta_{\text{peak}} \times 5.0\text{ ms}$): `424=peak_offset_mix`, `425=peak_offset_drums`, `426=peak_offset_bass`, `427=peak_offset_vocals`, `428=peak_offset_other`
     - `[429:441]` `songformer_macro` (12, appended dynamically in Stage-2)
   - **Locked `D0` Channel Map (`get_v44_channel_map("D0")`)**: `[0:216]` mix core, `[216:220]` `macro_mix` (4), `[220:221]` `peak_offset_mix` (1), `[221:233]` `songformer_macro` (12, Stage-2).
   - Cache key automatically bumps via `frontend_cfg_hash(frontend_version="v4.4")` — **Locked Round 7 hashes**: `D1/A3 = 4b63bc9be9a53d2b`, `D0/A2 = a80e1b94eec112ff` (`v4.0/v4.2/v4.3` hashes verified invariant).

---

### 3.3 Pillar C — Model v4.4: Sub-Frame Anchor Lerp, Beat-Gated Acoustic/Mirror SSM Recall & Anti-Cascade Planning (`liquid-v4-model`)

1. **Continuous Sub-Frame Anchor Interpolation (`liquid_decoder.py` & `liquid_v4_net.py`)**:
   - Compute exact fractional position inside `[t_k, t_{k+1}]`:
     $$\alpha_{\text{anc}} = \operatorname{clip}\!\left(\frac{t_{\text{cur}} - t_{k^*}}{\max(t_{k^*+1} - t_{k^*},\; 10^{-3})},\; 0,\; 1\right)$$
     $$e_{\text{anc}} = (1 - \alpha_{\text{anc}})\cdot E[k^*] + \alpha_{\text{anc}}\cdot E[k^* + 1]$$
   - Enforced identically across SFT `forward()`, GRPO `rollout_from_encoded()`, and `generate()` (including `_CudaDecodeStepGraphs`!).
   - Pair with `target_zero_lag_ms = 0.0` (aligned directly to causal transient onset instead of `+3.0 ms` lag) to eliminate the systematic `-3.8 ms` early-note drift.

2. **Stem-Aware Dual-Granularity `Audio-SSM` & Beat-Gated Mirror-Aware Recall (`audio_ssm.py` + `liquid_decoder.py`)**:
   - **`AudioSSMResult` v4.4 (`audio_ssm.py`)**:
     - Bar matching vector adds a **16-bin drums-stem transient descriptor** (weight `0.35`, alongside Mel `0.40` + Chroma `0.25`) so bars with drum fills match prior bars *with matching fills* rather than empty bars!
     - Adds **`matched_prior_beat_sim: np.ndarray` of shape `(n_bars, max_meter)`** (e.g. `(n_bars, 4)` in 4/4): per-beat 16-sub-bin cosine similarity of `[drums_rms, drums_hp_transient, mix_hp_transient]` between `(b, beat_i)` and `(matched_prior_bar[b], beat_i)`.
     - Sharp beat-level recall gate:
       $$g_{\text{beat}}(b, i) = \operatorname{clip}\!\left(\frac{\text{sim}_{\text{beat}}(b, i) - 0.92}{0.06},\; 0.0,\; 1.0\right)$$
       *(Verified on `JUNE` Bar 39 vs Bar 23: identical Beats 0–1 score `0.997 / 0.974 → g = 1.0 / 0.90`, whereas fill Beats 2–3 score `0.919 / 0.911 → g = 0.0`, completely preventing blind copying over subtle fills!)*
   - **`BarGroupedSSMRecall` v4.4 (`liquid_decoder.py`)**:
     - Enrich per-note prior `K/V` source (`144 → 208D`) with a compact **64D projection of the prior note's interpolated encoder vector `e_anc_prior`**, plus a **learned mirror-channel toggle** (storing both `emit_emb` and `emit_emb(mirror(chord))` projected into K/V so the attention heads can recall either direct repetition OR clean left-right mirroring `0123 ↔ 3210`!).
     - Multiply step-level recall residual by **`g_beat(cur_bar, cur_beat_in_bar)`** instead of a single flat `sim_bar`, and inject `[g_beat, sim_bar]` into the query projection so the decoder knows *how strongly* this exact beat matches the recalled beat.
     - Reduce SFT SSM bar-dropout from `0.30 → 0.15` so the recall heads develop strong, reliable gradients.

3. **2-Step Lookahead Auxiliary Head, Transient-Focused SFT Loss & Exposure-Bias History Dropout (`liquid_decoder.py`, `losses.py`, `trainer_sft.py`)**:
   - **Auxiliary Horizon Head (`aux_future_size_head: Linear(d_model, 8)` → two 4-class heads predicting `chord_size(t+1)` and `chord_size(t+2)` in `{1,2,3,4}`)**, trained during SFT with `w_lookahead = 0.15` on valid consecutive note steps (`dt <= 350 ms`).
     - Forces the decoder hidden state at `sub 2` (`X.50`) to read the bidirectional encoder's future context (`X.75` and `(X+1).00`) and plan paired 2-step fills (`3-3-4`) before committing `sub 2`!
     - **Zero latency overhead** in standard inference (and can optionally be queried in lightweight 1-step lookahead).
   - **Transient & Fill-Focused SFT Chord Weighting (`losses.py`)**:
     - Plain uniform `l_chord` spends ~90% of gradient on repetitive baseline rows (`4222`/`4232`) and only ~10% on phrase fills, syncopated accents, and sudden musical stops.
     - Apply a bounded per-step importance weight $w_i \in [1.0, 2.0]$ to `chord_ce_per` on steps where (a) chord size changes sharply on off-beat subdivisions (`.25 / .50 / .75`, i.e., fills & syncopation), (b) strong multi-band drum/melody onset coincides with a section/phrase transition, or (c) the step immediately precedes/follows a musical brake/stop (`dt > 1.5 × local_q` while audio drops abruptly) — sharpening the exact 10% of musical moments players judge most harshly without destabilizing global calibration!
   - **Decoder `emit_emb_prev` Dropout (`p_emit_drop = 0.12` during SFT)**:
     - Randomly masks `emit_emb_prev` to `<CHORD_DROP>` on `12%` of steps during SFT so the decoder cannot rely solely on its previous-bar habit (`4222` lock-in) and must continuously re-anchor to live audio + `PrefixCondition`, slashing early-bar butterfly variance and stop-overrun inertia!
   - **Asymmetric Encoder Depth (`liquid_encoder.py`, LOCKED — Q3 = M2)**:
     - Upgrade `_resolve_layer_timescales(n_layers=8)` to **`3 Fast (2–50 ms) + 3 Mid (0.1–1.5 s) + 2 Slow (2–30 s)`** (`~23.2M` total params) while keeping `dec_layers = 3, d_model = 384` unchanged (zero Best-of-N decode slowdown, extra acoustic parsing capacity for the 441D multi-stem transient input!).

---

### 3.4 Pillar D — Sub-Beat Musicality Diagnostics, 15-Family Critic v4.4 & GRPO v4.4 (`eval-and-grpo`)

1. **2 New Layer-A Diagnostics (`eval/schema.py` + `eval/diagnostics.py`)**:
   - **`subbeat_accent_fidelity ∈ [0, 1]`**: On active 1/4th-beat runs (`dt ∈ [0.8q, 1.25q]`), computes mean per-4-beat Spearman/Pearson alignment between row chord sizes (`1..4`) and 3-band drum onset impulse (`0.55 * kick_imp + 0.45 * snare_imp` within `±15 ms`, fallback to mix high-band flux when stems unavailable). Directly catches inverted fills like `42244` (`2` on loud snare, `4` on weak slot).
   - **`beat_gated_motif_consistency ∈ [0, 1]`**: Strictly across matched beat pairs where `matched_prior_beat_sim >= 0.96` (automatically excluding subtle variations where `< 0.96`!), computes cosine similarity of the 4-subdivision chord-size contour `[n_0, n_1, n_2, n_3]` (strictly mirror-invariant because it checks chord-size contour, not raw lanes!).
2. **`CraftCriticV4` v4.4 (`eval/critic.py`, `in_channels=37`, `global_align_dim=37`, 15 Families)**:
   - Adds 3-band drum transient curves (`Kick / Snare / Hat`, `34 → 37` channels) and the 2 new global scalars (`35 → 37`).
   - **+2 New Corruption Families (`13 → 15`)**:
     - `14. fill_accent_inversion`: Locates human phrase-ending beats with double-1/4th fills (`42334 / 42444 / 4334`) or abrupt musical brakes/stops, and either shifts/inverts the accent onto the wrong subdivision (`42244`, `42234`, flattening `sub 3` on double-snare fills) OR injects 1–2 overrun ghost notes into an abrupt musical stop — while keeping global SR almost unchanged!
     - `15. inconsistent_repeat_motif`: On high-similarity repeated beat pairs (`sim_beat >= 0.97`), perturbs one occurrence's chord-size contour (`4232 → 4222` or `4233 → 4224`) while leaving the audio identical.
   - **Mandatory Real-Chart Validation Gate v4.4 (`G3`)**: Must achieve `>= 95%` pairwise win-rate across ALL **15** corruption families on real `val` and `< 5%` FP hard vetoes before GRPO unlocks.
3. **GRPO v4.4 (`reward_profile = "v4.4"`, `grpo_reward.py` + `configs/v4/train_v4_4_grpo.yaml`)**:
   - Preserves all v4.3.1 hard vetoes, 25 ms refractory legality mask, gentle ergonomics (`r_ergo_soft`), 1:1:1 style-major balance, and asymmetric `r_diff`.
   - Expands high-SR training coverage (`max_sunny_sr: 10.5 → 11.5`, with stronger varispeed oversampling on `8.0–9.5★` base charts so `Zeta+ / Eta` no longer under-shoots).
   - Upgrades musicality & structure rewards:
     $$r_{\text{energy,v44}} = 0.55 \cdot r_{\text{drum\_2s}} + 0.45 \cdot \text{subbeat\_accent\_fidelity}$$
     $$r_{\text{struct,v44}} = 0.45 \cdot r_{\text{boundary}} + 0.25 \cdot r_{\text{sec\_cons}} + 0.30 \cdot \text{beat\_gated\_motif\_consistency}$$
     $$r_{\text{quality,v44}} = 0.56 \cdot r_{\text{craft}} + 0.12 \cdot r_{\text{energy,v44}} + 0.16 \cdot r_{\text{style}} + 0.10 \cdot r_{\text{struct,v44}} + 0.06 \cdot r_{\text{ergo\_soft}}$$

---

### 3.5 Pillar E — Low-Variance Encoder-Once `Best-of-N` Studio Inference & Optional Beat-Gated Mirror (`studio-inference`)

*(100% backward-compatible with v4.3.1 checkpoints too — can be verified early!)*

1. **Split `encode_song()` / `decode_from_encoded()` (`liquid_v4_net.py`)**:
   - Stage 1 (Cochlear DSP) + Stage 2 (Bi-Liquid Encoder) + Prefix K/V run **exactly 1×** per job, returning a cached `EncodedSongContext`.
   - Each subsequent rollout calls `decode_from_encoded(ctx, ...)` (`~1.0–1.5 s` on RTX 4080 / L4 via CUDA Graphs — **10× faster** than re-running `generate()`!).
2. **Encoder-Once `Best-of-N` Auto-Selection (`service.py`)**:
   - Fix the `max(0.70, ...)` reroll temperature clamp bug (`service.py:2966`) so low temperatures (`0.20–0.65`) are strictly honored.
   - Lower default Studio `temperature` from `0.85 → 0.70` (still configurable `0.20–1.50`).
   - When `seed is None`, generate **`N = 3` candidates** (default; configurable `best_of_n ∈ {1, 2, 3, 4}` in Advanced Sampling):
     - Candidate 0: **Low-Temp Stability Anchor** (`T = min(req.temperature, 0.45)`, deterministic song-hash base seed)
     - Candidates 1..N-1: **Standard Sampling** (`T = req.temperature`)
   - Rank candidates by composite **Offline + Optional `CraftCritic` Score**:
     - Hard filter: zero active gaps (`> 6s`), zero stub LNs, `mechanical_loop <= 3`.
     - Soft score: `-|SR - target_SR|` (with closed-loop SR compensation if all fail `±0.45★`) + `0.40 * r_craft` (when `--critic` loaded) + `0.35 * subbeat_accent_fidelity` + `0.25 * beat_gated_motif_consistency`.
3. **Optional Studio Controls (`schemas.py`, `index_v4.html`, `studio.js`)**:
   - **Stem Quality**: `High (htdemucs_ft)` *(default for v4.4)* | `Fast (htdemucs)` *(for quick previews on slow GPUs)*.
   - **Repeat Coherence**:
     - `Natural (SSM)` *(default — relies purely on v4.4 Beat-Gated Acoustic SSM Recall)*
     - `Consistent Mirror (Beat-Gated)` *(optional post-pass: strictly on beat pairs with `sim_beat_drums >= 0.985` AND onset alignment `<= 12 ms`, mirrors `0123 ↔ 3210` or copies the reference beat's chord contour while leaving every variation beat `< 0.985` completely untouched!)*.

### 3.6 Rev 5 — Orthogonal Tech Precision (`style_tech=True` Upgrade, Zero Non-Tech Drift)

Upgrades 4K Tech fidelity across all 6 stages while guaranteeing **100% zero regression or behavioral drift when `style_tech=False`**:

1. **Purified `style_tech` Labeling (`build_sidecar.py`, `section_labeling.py`, `sidecar_v4_4.parquet`)**:
   - Leaves `style_major` and `style_subtype` 100% identical to v4.3.
   - Purifies MMA `rc_mixed` / `cat_has_tech` → `tech` by requiring high-confidence confirmation: (a) `source_tier in ("tech_pack", "tournament")`, OR (b) explicit post-FP tech keyword, OR (c) Etterna `z_tech >= 0.35` AND (`sunny_sr is None or sunny_sr >= 4.5 or source_tier != "ranked"`), rejecting loose `3.0–5.0★` Ranked non-tech maps while retaining Supplements 1 & 2 (`tech_pack + z_tech >= 0.45`, explicit tech keyword `+ z_tech >= 0.45`).
   - Fast `< 5 s` standalone sidecar rebuilder (`python -m liquid_mania.v4.dataset.build_sidecar --canonical-dir <dir> --rebuild-v44-tech`) generates `sidecar_v4_4.parquet` from existing canonical tables without re-running Node/MMA; `train_v4_4_sft.yaml` and `train_v4_4_grpo.yaml` target `sidecar_v4_4.parquet` with automatic fallback to `sidecar_v4_3.parquet`.
   - `section_labeling.py` applies consistent v4.4 purified tech derivation plus a section-level density gate (`>= 24` notes & `>= 5.0` NPS) so flat low-density sections are never falsely stamped `sec_tech=True`.
2. **Sharper SFT Tech Contrast Boundary (`prefix_cond.py`, `dataset.py`)**:
   - Preserves `DEFAULT_V43_P_TECH_DROP = 0.30` for v4.3 compatibility and introduces `DEFAULT_V44_P_TECH_DROP = 0.08` for `frontend_version == "v4.4"` (applied to both global prefix dropout and section-level `sec_tech` dropout), preventing non-tech prompts from being diluted by dropped tech charts.
3. **Factorized Dual-Axis Tech CFG (`prefix_cond.py`, `liquid_v4_net.py`)**:
   - Adds `DualAxisCFGPrefixes` + `build_dual_axis_tech_cfg_prefixes(...)` (`pos = [..., major:M, (sub:S), style:tech]`, `mid = [..., major:M, (sub:S)]`, `uncond = [..., style:unk]`) and `tech_cfg_scale: float = 1.6` on `V4GenerationRequest` / `decode_from_encoded()`.
   - When `style_tech=True and style_major is not None and tech_cfg_scale > 0.0 and cfg_scale > 1.0`, runs 3-branch batched decoding (`B=3`: `[pos, mid, uncond]`) with dedicated `B=3` CUDA Graph keys (bit-exact `use_cuda_graphs=True` vs `False` parity) combining chord, pointer, sustain-gate, and hitsound/volume logits via:
     $$\ell = \ell_{\text{uncond}} + w_{\text{cfg}}(\ell_{\text{mid}} - \ell_{\text{uncond}}) + w_{\text{tech}}(\ell_{\text{pos}} - \ell_{\text{mid}})$$
   - When `style_tech=False` (or `style_major is None` or `tech_cfg_scale <= 0` or `cfg_scale <= 1.0`), degenerates to the exact existing `B=2 / B=1` code path with zero overhead.
4. **High-Confidence `tech_mismatch` Negatives in `CraftCriticV4` v4.4 (`eval/critic.py`, `validate_real_charts.py`)**:
   - For `style_vocab_version == "v4.4"` (keeping `"v4.3"` 100% untouched), allocates `~25%` of eligible `condition_mismatch` negatives to unambiguous `style_tech` flips ONLY on extreme `z_tech` charts: `style_tech=True` with `z_tech >= 0.75` (or `tech_pack` with `z_tech >= 0.50`) → `False`; `style_tech=False` with `z_tech <= -0.50` → `True` (keeping `major`/`subtype` identical; never flipping borderline `-0.50 < z_tech < 0.75`).
5. **Upgraded 4K Tech Score, `r_ergo_soft` Tech Exemption & GRPO 35% Tech Quota (`diagnostics.py`, `grpo_reward.py`, `trainer_grpo.py`, `train_v4_4_grpo.yaml`)**:
   - Upgrades `tech_complexity_score ∈ [0, 1]` to fuse **(a) `0.38` audio-corroborated rhythm complexity** (non-1/4th subdivisions count only when landing within `±20 ms` of an active acoustic onset peak in `salience` / `drums_3band_100hz`, defeating offbeat spam), **(b) `0.38` asymmetric hand-flow & pattern-shift complexity** (transition entropy + short-window L/R hand-load alternation + controlled grace/shield/minijack-shift transitions), and **(c) `0.24` dynamic chord-size modulation**.
   - Under `reward_profile == "v4.4"` ONLY: when `style_tech=True`, relaxes `r_ergo_soft` (`oht_excess_ratio: 0.04 → 0.12`, `ohjump_ratio: 0.58 → 0.72`), raises `r_tech` weight in `r_style_base` (`0.30 → 0.45`, i.e., `0.55 * r_pattern + 0.45 * r_tech`), and calibrates `r_tech = clip((tech_score - 0.48) / 0.32, 0, 1)`. Zero change when `style_tech=False` or under `v4.3 / v4.3.1`.
   - Adds `target_tech_prompt_frac: 0.35` in GRPO v4.4 prompt sampling balanced across `stream+tech`, `chordstream+tech`, `jacks+tech`, and standalone `tech`.
6. **Studio Best-of-3 Tech Reranker & `tech_cfg_scale` Control (`schemas.py`, `service.py`, `index_v4.html`, `studio.js`)**:
   - Exposes `tech_cfg_scale` (`default=1.6`, range `0.0–3.0`) in `CreateGenerationJobInput` and Advanced Sampling UI, forwarding to `decode_from_encoded`.
   - In Best-of-N reranker when `req.style_tech == True`, adds `+ 0.25 * r_tech` (using `diag.tech_complexity_score`) to candidate `soft_score` and uses `T = min(req.temperature, 0.55)` for Candidate 0 stability anchor (`0.45` unchanged when `style_tech=False`).

---

## 4. Commands

```powershell
# 1. Local unit & AST isolation tests (zero C: writes)
$env:PYTHONPATH="C:\Users\DDyc\.gemini\antigravity\scratch\liquid-mania\src"
$env:TEMP="E:\liquid_mania_v4\tmp\pytest-tmp"; $env:TMP="E:\liquid_mania_v4\tmp\pytest-tmp"
E:\liquid_mania_v4\_venv_cuda\Scripts\python.exe -m pytest `
  tests/v4/test_canonical_dataset.py `
  tests/v4/test_timing_engine.py `
  tests/v4/test_liquid_v4_model.py `
  tests/v4/test_eval_and_grpo.py `
  tests/v4/test_studio_inference.py `
  --basetemp=E:\liquid_mania_v4\tmp\pytest_v44 -q

# 2a. Local RTX 4080 — Gate G0.5: DAW Project Ground-Truth Frontend Audit Loop (iterate until green!)
E:\liquid_mania_v4\_venv_cuda\Scripts\python.exe -m liquid_mania.v4.dataset.daw_frontend_audit `
  --bench-dir E:\liquid_mania_v4\daw_bench `
  --model htdemucs_ft --shifts 1 `
  --out-report E:\liquid_mania_v4\reports\daw_frontend_audit_v4_4.json

# 2b. Colab G4/H100 — Pillar A: full 9,757-song resumable sharding (ONLY after Gate G0.5 passes)
python -m liquid_mania.v4.dataset.build_demucs_ft_shards `
  --canonical-dir /content/data/canonical `
  --webdataset-dir /content/data/webdataset `
  --model htdemucs_ft --shifts 1 `
  --out-dir /content/drive/MyDrive/liquid_mania_v4/demucs_ft_v4_4

# 3. Colab G4/H100 — Pillar D: Critic v4.4 (15 families) -> Gate v4.4 -> Clean-Slate SFT v4.4 -> GRPO v4.4
python -m liquid_mania.v4.eval.train_critic --config configs/v4/critic_v4_4.yaml
python -m liquid_mania.v4.eval.validate_real_charts --reward-version v4.4 `
  --structure-dir /content/data/structure_v4_3 `
  --out-calibration /content/out_v44/calibration_v4_4.json `
  --out-gate-report /content/out_v44/eval_real_chart_gate_v4_4.json
python -m liquid_mania.v4.training.trainer_sft --config configs/v4/train_v4_4_sft.yaml
python -m liquid_mania.v4.training.trainer_grpo --config configs/v4/train_v4_4_grpo.yaml

# 4. Local RTX 4080 Studio launch (v4.4 + Critic Best-of-N + htdemucs_ft)
E:\liquid_mania_v4\_venv_cuda\Scripts\python.exe -m liquid_mania.v4.inference.web_app `
  --checkpoint E:\liquid_mania_v4\checkpoints\v4_4_grpo_best.pt `
  --critic E:\liquid_mania_v4\checkpoints\craft_critic_v4_4.pt `
  --checkpoint-dir E:\liquid_mania_v4\checkpoints `
  --calibration E:\liquid_mania_v4\reports\calibration_v4_4.json `
  --songformer-dir E:\liquid_mania_v4\cache\songformer `
  --work-dir E:\liquid_mania_v4\tmp\studio `
  --torch-home E:\liquid_mania_v4\cache\torch `
  --device cuda --host 127.0.0.1 --port 7860
```

---

## 5. Project Structure & Touched Files

```text
spec/
  SPEC-v4_4-stem-precision-and-coherence.md  # This specification (living source of truth)
src/liquid_mania/v4/
  audio_ssm.py                               # Stem-aware bar descriptor + per-beat matched_prior_beat_sim (n_bars, max_meter)
  dataset/
    audio_loader.py                          # Configurable htdemucs / htdemucs_ft + shifts param + demucs_ft shard reader
    daw_frontend_audit.py                    # NEW: Gate G0.5 DAW multitrack/MIDI + synthetic stress glass-box audit bench
    build_demucs_ft_shards.py                # NEW: Resumable cloud GPU stem extractor for 9,757 songs
  model/
    cochlear_async.py                        # frontend_version="v4.4" (429 Stage-1 / 441 D1), bin-pooled slope, self-norm stems, 3-band drum split, +5D 0.5ms peak offsets
    liquid_encoder.py                        # Asymmetric enc_layers=8 (3 Fast + 3 Mid + 2 Slow) timescale schedule (M2)
    liquid_decoder.py                        # Sub-frame anchor lerp, Beat-Gated Acoustic+Mirror SSM Recall (208D KV), aux 2-step horizon head, emit_drop
    liquid_v4_net.py                         # EncodedSongContext (encode_song / decode_from_encoded), v4.4 config & CUDA-graph parity
  training/
    dataset.py                               # target_zero_lag_ms=0.0, musicality corpus weighting, pass matched_prior_beat_sim + v4.4 high-SR varispeed sampling
    losses.py                                # Transient/fill-focused chord_ce weighting (1.0-2.0x) + w_lookahead * (ce_size_t1 + ce_size_t2) auxiliary horizon loss
    trainer_sft.py                           # v4.4 SFT loop with p_emit_drop=0.12 & w_lookahead=0.15
    trainer_grpo.py                          # v4.4 GRPO using reward_profile="v4.4" + high-SR prompts
  eval/
    schema.py & diagnostics.py               # subbeat_accent_fidelity & beat_gated_motif_consistency
    critic.py & validate_real_charts.py      # CraftCriticV4 v4.4 (37ch/37d, 15 families incl. fill_accent_inversion & inconsistent_repeat_motif)
    grpo_reward.py                           # reward_profile="v4.4" integrating subbeat_accent_fidelity & beat_gated_motif_consistency
  inference/
    schemas.py & service.py                  # Best-of-N (1x encode + N fast decodes + Critic/accent rerank), temp-clamp fix, repeat_coherence, stem_quality
    static/index_v4.html & studio.js         # Compact Advanced controls for Best-of-N, Stem Quality, and Repeat Coherence
configs/v4/
  critic_v4_4.yaml                           # NEW
  train_v4_4_sft.yaml                        # NEW
  train_v4_4_grpo.yaml                       # NEW
tests/v4/
  test_canonical_dataset.py                  # htdemucs_ft config validation & shard round-trip
  test_liquid_v4_model.py                    # 441D v4.4 frontend, bin-pooled slope, 0.5ms peak offset, sub-frame lerp, beat-gated SSM, lookahead head, encode/decode split parity
  test_eval_and_grpo.py                      # subbeat_accent_fidelity, beat_gated_motif_consistency, 15-family Critic & v4.4 GRPO reward
  test_studio_inference.py                   # Best-of-N 1x-encode count assertion, temp<0.70 clamp fix, beat-gated mirror safety on fill beats
```

---

## 6. Code Style & Contract Snippets

Follow existing `src/liquid_mania/v4/` standards (`from __future__ import annotations`, frozen dataclasses, `float64` timestamps, `float32` features, strict AST isolation).

### 6.1 Continuous Sub-Frame Anchor Interpolation (`liquid_decoder.py`)

```python
def interpolate_encoder_anchor(
    enc_seq: Tensor,       # (..., L, d_model)
    times_ms: Tensor,      # (..., L) float64
    k_star: Tensor,        # (..., N) long in [0, L-2]
    t_cur_ms: Tensor,      # (..., N) float64
) -> Tensor:
    """Linearly interpolate bidirectional encoder features at exact sub-frame note timestamp."""
    k_next = (k_star + 1).clamp_max(times_ms.shape[-1] - 1)
    t0 = times_ms.gather(-1, k_star)
    t1 = times_ms.gather(-1, k_next)
    alpha = ((t_cur_ms - t0) / (t1 - t0).clamp_min(1e-3)).clamp(0.0, 1.0)
    idx0 = k_star.unsqueeze(-1).expand(*k_star.shape, enc_seq.shape[-1])
    idx1 = k_next.unsqueeze(-1).expand(*k_next.shape, enc_seq.shape[-1])
    e0 = enc_seq.gather(-2, idx0)
    e1 = enc_seq.gather(-2, idx1)
    a = alpha.unsqueeze(-1).to(dtype=e0.dtype)
    return e0 + a * (e1 - e0)
```

### 6.2 Beat-Gated SSM Recall Weight (`audio_ssm.py`)

```python
def beat_recall_gate(beat_sim: np.ndarray, *, low: float = 0.92, high: float = 0.98) -> np.ndarray:
    """Smooth piecewise gate in [0, 1]: strong recall on identical beats, zero on subtle fills."""
    return np.clip((beat_sim.astype(np.float32) - low) / max(high - low, 1e-4), 0.0, 1.0)
```

---

## 7. Testing Strategy

- **Unit & Parity Tests (`pytest tests/v4/ -q`, CPU `< 30 s`)**:
  1. **Frontend v4.4**: Verify `441D` D1 shape, bin-max-pooled slope catches a 2 ms synthetic click placed at `t = 5.0 ms` (midpoint between 10 ms frames) with `>= 90%` peak height and `subframe_peak_offset` error `<= 1.0 ms`, silent stems stay near `0.0` (no noise explosion), and 3-band Kick/Snare/Hat isolates a 1 kHz snare spike even under a `10×` 60 Hz kick!
  2. **Sub-Frame Lerp & Beat-Gated SSM**: Verify exact parity between batched `forward()` and incremental `generate()` (including `_CudaDecodeStepGraphs` when CUDA available), verify `g_beat == 0.0` produces zero SSM perturbation on variation beats, and verify `encode_song()` + `decode_from_encoded()` matches `generate()` bit-for-bit on the same seed.
  3. **Diagnostics & 15-Family Critic**: Verify `subbeat_accent_fidelity` strictly ranks `42334 > 42244` on synthetic/real double-snare beats, `beat_gated_motif_consistency` is invariant to horizontal mirroring (`0123 ↔ 3210`) and ignores beats with `sim_beat < 0.96`, and all 15 corruption families run cleanly.
  4. **Studio Best-of-N & Clamp Fix**: Verify `encode_song()` is called **once** for `best_of_n=3`, `temperature=0.45` is never clamped to `0.70`, and beat-gated mirror leaves variation beats (`sim_beat < 0.985`) 100% unmodified.
- **Hardware & Real-Song Acceptance Benchmarks**:
  - Dedicated **`inoqx - JUNE` 11-Fill Audit** (`m=19.3, 27.3, 31.2, 33.3, 37.3, 39.2, 39.3, 43.3, 55.3, 57.3, 79.3`) across 5 random seeds.
  - **200-Song OMSC V2 Head-to-Head** against `v4_3_1_grpo_best.pt` (`0.6994`) and Human GT (`0.7186`).

---

## 8. Boundaries

- **Always do**:
  - Run `pytest tests/v4/ -q` (with `TEMP`/`TMP`/`--basetemp` on `E:\liquid_mania_v4\tmp`) and AST isolation checks before every commit.
  - Pass Gate G0.5 (DAW Ground-Truth Frontend Glass-Box Gate) before running multi-hour 9,757-song cloud stem separation, and pass Gate G3 (15-family Real-Chart Gate) before starting GRPO.
  - Maintain backward loading compatibility for `v4.3` checkpoints in `LiquidManiaV4Net.from_checkpoint()` and Web Studio.
- **Ask first**:
  - Provisioning or deleting cloud GPU runtimes (Colab G4 / H100) or allocating `> 30 GB` on Google Drive.
  - Adding heavy external separation dependencies (e.g., `audio-separator` / RoFormer weights) outside `demucs==4.1.0`.
  - Scaling backbone capacity beyond `d_model=384 / ~23.2M` params (M2).
- **Never do**:
  - Write caches, temp files, or shards to `C:`, or write `> 1 GB` to `E:\` without checking free space.
  - Touch `benchmark_holdout` during training, calibration, or Critic tuning.
  - Hard-copy/mirror full bars or sections blindly without beat-level acoustic gating.

---

## 9. Success Criteria (Testable Acceptance Gates)

| Gate | Concrete Target | Verification Method |
| :--- | :--- | :--- |
| **G0.5. DAW Ground-Truth Frontend Ultra-Strict Glass-Box & LLM Forensic Gate (`LOCKED — Round 7 PASS`)** | Across BOTH **`dynamic` (`-14 LUFS`)** AND **`brickwall_mp3` (`-5 LUFS` + `192k MP3`)** masters on curated real DAW multitracks + 6 deterministic synthetic stress fixtures (`mix` → `htdemucs_ft` → `cochlear_v4_4 429D/441D` vs GT stems/MIDI, zero GT leakage): **(1) Timing/Phase**: `onset_lag_median_ms <= 1.5 ms`, `p90 <= 3.5 ms`, `p99 <= 6.0 ms`, `subframe_peak_offset_mae_ms <= 0.8 ms`, `phase_drift_across_song_ms <= 0.5 ms`; **(2) Critical Onset/Accent**: `primary_kick_recall@10ms >= 99.5%`, `primary_snare_clap_recall@10ms >= 99.0%`, `masked_fill_recall@15ms >= 98.0%` & `masked_fill_snr >= 3.5x`, `fast_roll_separation_rate >= 98.0%` (valley `<= 0.55`), `accent_tier_pairwise_acc >= 98.0%` & Spearman `>= 0.90`, `brake_stop_clean_rate >= 99.0%` (`< 15%` within `<= 25 ms`, zero ghost peaks), `melody_lead_attack_recall@15ms >= 95.0%` (`>= 98%` foreground), `vocal_attack_recall@15ms >= 95.0%`; **(3) Isolation/Contrast**: `stem_bleed_false_alarm <= 2.0%`, `kick_to_snare_leakage <= 5.0%`, `active_snare_z_min >= +1.2`, `silent_stem_noise_ceiling <= 0.35`; **(4) Raw-Signal Forensic**: `JUNE` 11-fill head-to-head uplift (`11/11`, `min_snare_z=+1.767`) + direct LLM raw-slice sign-off (`g05_llm_forensic_round7.md`: `PASS`, `40/40` Synthetic Double-Green, All-4-Suite Isolation Green + GT-Oracle Real DAW ceiling proof) + `@g05-verifier` independent pass; winning DSP params locked in §3.1–§3.2 (`cfg_hash=4b63bc9be9a53d2b`) | `daw_frontend_audit_round7.json` + `daw_g05_raw_slices_round7.md` + `g05_llm_forensic_round7.md` + `@g05-verifier` sign-off |
| **G1. Unit, Parity & AST Isolation** | 100% of `tests/v4/` pass; zero forbidden imports; `encode_song + decode_from_encoded` matches `generate` bit-for-bit | `pytest tests/v4/ -q` |
| **G2. v4.4 Frontend & Cache Integrity** | `>= 99.5%` of `9,757` songs separated with `htdemucs_ft (shifts=1)` & cached in v4.4 `u8z` format on Colab/Drive; synthetic mid-frame 2 ms click recall `>= 95%` with `<= 1.0 ms` peak-offset error; zero NaN/Inf | Cloud sharding + Stage-1 cache report |
| **G3. Real-Chart Validation Gate v4.4** | `>= 95%` pairwise win-rate across ALL **15** corruption families (incl. `fill_accent_inversion` & `inconsistent_repeat_motif`) on real `val`; `< 5%` FP vetoes | `eval_real_chart_gate_v4_4.json["gate_passed"] == True` |
| **G4. Clean-Slate SFT & GRPO v4.4** | `val_mae <= 0.45 ms`; note-vs-drum-attack median lag within `±1.5 ms` (eliminating `-3.8 ms` bias); GRPO `best_step > 0` beats SFT on `r_env`, `subbeat_accent_fidelity`, and `beat_gated_motif_consistency` (`kl <= 0.025`) | Colab SFT & GRPO summary reports |
| **G5. `inoqx - JUNE` 11-Fill & Variance Gate** | Across 5 random seeds (`sunny:9.50`, `jacks/chordjacks`, `best_of_n=3`): (a) `42244` (`2442`) occurrences = **`0`**; (b) `>= 75%` of the 11 true double-1/4th fills hit clean `42334` or `42444`; (c) note-count std across 5 runs `<= 180` notes (down from `~450` at v4.3.1 `T=0.85`); (d) SR within `9.50 ± 0.35★` on all 5 runs | Automated 5-seed `JUNE` benchmark |
| **G6. 200-Song OMSC V2 Uplift** | Strictly beats `v4_3_1_grpo_best.pt` (`0.6994`) overall and on `Mus` (`> 0.747`) & `Coh` (`> 0.568`) with `100%` strict export and no `Ergo` (`>= 0.88`) or `Read` (`>= 0.97`) regression | 200-song OMSC V2 benchmark |
| **G7. Local RTX 4080 Studio Latency & VRAM** | Peak VRAM `< 3.5 GiB` (including optional Critic + `htdemucs_ft` offload); total wall time for 3-min song with `Best-of-3` `<= 25 s` (`htdemucs_ft`) / `<= 12 s` (`htdemucs`); live timing self-audit logs `|note_vs_attack| <= 2 ms` | Live Studio E2E benchmark |

---

## 10. Out of Scope (Deferred to v4.5 / v5)

- **`v4-HB` Full LN / Hybrid Release-Tech Specialist** — separate track after RC v4.4 ships.
- **End-to-end fine-tuning of Demucs / RoFormer / SongFormer weights** — kept frozen for compute tractability and clean modularity.
- **Multi-beam full-song Beam Search (`beam >= 4`)** — deferred; Encoder-once `Best-of-N` + 2-step horizon auxiliary head achieves most of the quality gain at a fraction of the complexity.
- **7K / non-4K keymodes** — out of scope for v4.x.

---

## 11. Resolved & Remaining Decisions

### Resolved by User
- **Q1 = A1**: Upgrade full `9,757`-song separation to **`htdemucs_ft (shifts=1)`** on Colab/Drive (gated by G0.5 DAW Audit Bench).
- **Q2 = B2**: Full v4.4 overhaul directly (`Gate G0.5 → Pillar A → B → C → D → E`).
- **Q3 = M2 (Asymmetric Encoder Bump, `~23.2M`)**: Lock **`d_model=384, enc_layers=8 (3 Fast [2–50 ms] + 3 Mid [0.1–1.5 s] + 2 Slow [2–30 s]), dec_layers=3`** — boosts millisecond acoustic/stem parsing capacity for the wider `441D` frontend with zero Decoder overfitting increase and zero Best-of-3 decoding slowdown. *(Symmetric `35M / d=512, enc=8, dec=4` rejected due to late-SFT Decoder overfitting observed at step 18k–20k in v4.3.)*
- **Q4 = Ultra-Strict Gate G0.5 + Curated Real DAW Multitracks + LLM Raw-Signal Forensic Calibration**:
  - Expand Gate G0.5 into a 4-category, 16-metric ultra-strict musicality suite (`>= 98–99.5%` on critical kick/snare/fill/roll/accent/brake metrics, `<= 1.5 ms` median lag, `<= 0.8 ms` sub-frame MAE, Dual-Master `-14 LUFS` AND `-5 LUFS + 192k MP3`).
  - Curate 4–6 real open-licensed DAW/studio multitracks (`E:\liquid_mania_v4\daw_bench\manifest.json`, `<= 350 MB` on `E:\`) alongside the 6-fixture deterministic synthetic torture suite and `inoqx - JUNE` 11-fill probe. *(Any additional user DAW exports dropped into `E:\liquid_mania_v4\daw_bench\` are auto-discovered.)*
  - Require direct LLM raw millisecond waveform/envelope/`acoustic_u` inspection (`daw_g05_raw_slices_round<N>.md` → `g05_llm_forensic_round<N>.md`) iterating DSP + Spec §3.1–§3.2 until every metric and raw-signal check passes cleanly with independent verifier sign-off.

### Remaining Open Questions
- **Gate G0.5 Complete (Rev 4)**: Locked `cfg_hash = 4b63bc9be9a53d2b` (D1/A3) / `a80e1b94eec112ff` (D0/A2) and `htdemucs_ft (shifts=1, overlap=0.25)` empirically verified across 7 rounds (`daw_frontend_audit_round7.json`, `g05_llm_forensic_round7.md`). Pillar A 9,757-song Blackwell G4 sharding CLI (`build_demucs_ft_shards.py`) is built & verified (`7/7 PASS`) and unlocked for cloud extraction pending `@g05-verifier` final Round 7 sign-off.
