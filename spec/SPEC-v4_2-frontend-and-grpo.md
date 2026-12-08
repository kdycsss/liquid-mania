# Spec Delta: Liquid-Mania v4.2 — Perceptual Frontend & Anti-Collapse GRPO (`v4.2-frontend-and-grpo`)

> **Status**: `implemented` *(2026-12-08: Critic v4.2 + Gate v4.2 PASSED `AUC=0.9799 / min_fam=97.5% / v3=90.32%`, SFT v4.2 step-3500 `val_mae=0.44ms / S_val=0.7318 / R_craft=0.8294`, GRPO v4.2 60 steps completed with `kl<=0.0038` & `best_step=0` safeguard selecting SFT-3500 champion as `v4_2_grpo_best.pt`; 25-min FASTFUSION 8-spot benchmark verified both `rr=0` raw single-pass and `rr=2` production, Wave-4 Studio switched to v4.2)*  
> **Parent Specs**: [SPEC-liquid-v4-model.md](file:///C:/Users/DDyc/.gemini/antigravity/scratch/liquid-mania/spec/SPEC-liquid-v4-model.md) (`liquid-v4-model`) & [SPEC-eval-and-grpo.md](file:///C:/Users/DDyc/.gemini/antigravity/scratch/liquid-mania/spec/SPEC-eval-and-grpo.md) (`eval-and-grpo`)  
> **Capability Map IDs Touched**: `liquid-v4-model`, `eval-and-grpo` *(zero breaking contract changes to `canonical-dataset`, `timing-engine`, or `studio-inference`)*  
> **Training Compute**: Google Colab GPU (`colab-train`: A100 / H100 / G4) + Local RTX 4080 Laptop GPU (`12 GiB`) for inference validation

---

## 0. Surfaced Assumptions

1. **No raw dataset rebuild**: v4.2 reuses the existing lossless `canonical-dataset` (`48 kHz` audio + `D1` 4-stem Demucs cache + `charts.parquet` + `sidecar_v4.parquet`). Only the Stage-1 cochlear feature cache (`cache_dir`) is rebuilt under a distinct `frontend_version="v4.2"` hash.
2. **100% backward compatibility for shipped checkpoints**: Existing `v4_rc_*` and `v4_1_*` checkpoints (`frontend_version="v4.0"`, `ACOUSTIC_DIM_D1=344`) MUST continue loading and running bit-identically in `studio-inference` and all existing unit tests.
3. **Warm-start from `v4_1_sft_best.pt` (NOT from scratch)**: v4.2 initializes the ~19M-param backbone from `v4_1_sft_best.pt` via zero-initialized `encoder.in_proj` channel expansion (`344 -> 354`), keeping the converged continuous-time Liquid Encoder (`val_mae ≈ 0.43 ms`) and prefix vocabulary intact while unfreezing Stage-2 Encoder under differential learning rates.
4. **Ironclad Real-Chart Gate remains mandatory**: No new v4.2 GRPO reward term or veto threshold may unlock Phase-5 v4.2 GRPO training until an updated `eval_real_chart_gate_v4_2.json["gate_passed"] == True` is verified out-of-sample on real `F:\osufile` `val` charts (thresholds calibrated strictly on `train`, `benchmark_holdout` sealed).
5. **Local disk hygiene**: Zero writes to `C:`; all local caches, checkpoints, reports, and pytest temp dirs stay under `E:\liquid_mania_v4\`.

---

## 1. Objective & Empirical Motivation

Track 1 (`a3fd43b..787f405`) proved that inference-time guardrails (anti-vibro decode mask, segment quality gate + reroll, and tempo/phase-jump splitting) cure or substantially mitigate all 8 user-reported failure modes on the 1-hour `FASTFUSION_NONSTOPMIX.mp3` Zeta+ Chordjack test. However, Track 1's RTX 4080 benchmark also exposed **three structural model limitations** that inference-side patching cannot fundamentally solve (and that forced 43 rerolls across 27 chunks at 3.23× realtime):

1. **Broadband-RMS Energy Inversion in Stage-1 Frontend (`cochlear_async.py`)**:
   - Currently `compute_loudness_norm_gain()` scales the mix by **unweighted broadband RMS** (`-14 dBFS`) and z-normalizes all 64 ERB bands independently per track (`57/64` bands are `>= 180 Hz`, only `7/64` are `< 180 Hz`).
   - **Failure A (Sub-Bass Bomb Suppression — `15:13`)**: A `-1.0 dBFS` sub-bass drop (`73.3%` energy `< 180 Hz`) drives `gain = -13.0 dB`, crushing `57/64` Mid/High ERB bands to negative z-scores (`Mid = -0.25, Hi = -0.22`), making the loudest climax look quieter than the rest of the chunk -> model emits thin `1k=78%` light stream.
   - **Failure B (Drumless Interlude Inversion — `22:05`)**: A pure vocal/synth interlude (`drums = -24.6 dB, bass = -42.4 dB, vocals = -7.9 dB, other = -7.5 dB`) puts ~100% of its broadband RMS into `57/64` Mid/High ERB bands, pumping z-scores to `Mid = +0.34, Hi = +0.19` -> model blasts `4k=53.2%` quad-anchor vibro on a drumless interlude.
2. **Whole-Song GRPO Reward Blind Spots (`grpo_reward.py`)**:
   - Currently `r_env = min_soft(r_craft, r_diff) - p_floor` evaluates `r_diff` strictly on **whole-song** Sunny SR and enforces only 3 vetoes (`active_hole`, `stub_ln`, `mechanical_loop`).
   - A rollout can achieve `r_diff ≈ 1.0` via a brief `141-hit` single-lane vibro spike (`07:52`) or drumless 4K spam (`22:05`) while dropping loud drum climaxes to `6.3★` light stream (`14:31`, `19:05`, `23:34`) or `9.1 NPS` 1/1-beat tutorial jumps (`21:08`).
   - GRPO currently has **zero** fast-vibro veto, **zero** windowed difficulty consistency signal, **zero** drum-vs-density alignment signal, **zero** drumless-4K penalty, and **zero** conditional style-adherence reward.
3. **High-BPM (`>= 200 BPM`) Chordjack Prior Deficit (`dataset.py` & `train_v4_1_*.yaml`)**:
   - `max_sunny_sr: 9.5` truncates clean `zeta+ / eta` (`9.5–10.5★`) high-BPM chordjacks; combined with the natural prevalence of 240 BPM stream/jumpstream charts in osu!mania, the v4.1 decoder defaults to light stream at `240 BPM` (`19:05`, `C21`) even when conditioned on `dan:zeta + style:chordjack`.

**Goal of v4.2**: Eliminate all three root causes at the model & reward level so single-pass (`rerolls == 0`, `cfg_scale = 1.15–1.35`) `v4.2` generation natively respects sub-bass drops, backs off cleanly on drumless vocal/synth interludes, holds consistent target difficulty & chordjack style up to `240 BPM`, and produces zero unguarded single-lane vibro collapse.

---

## 2. Current Behavior vs New Behavior

### 2.1 Pillar A — Stage-1 Perceptual Cochlear Frontend v4.2 (`liquid-v4-model`)

#### Current Behavior (`SPEC-liquid-v4-model.md §3.1`, `frontend_version = "v4.0"`)
- `compute_loudness_norm_gain()` uses unweighted global RMS (`-14 dBFS`, `+24 dB` cap).
- Output payload `acoustic_u` has `ACOUSTIC_DIM_D0 = 216` (`64 fast + 64 harm + 64 slope + 24 chroma`) or `ACOUSTIC_DIM_D1 = 344` (`+128` 4-stem 16-group ERB standardized with mix stats).
- `LiquidEncoder` concatenates `8`-dim `beat_phase_sin_cos` at the tail (`D_u = 224` or `352`).

#### New Behavior (`frontend_version = "v4.2"`)
1. **IEC 61672-1 A-Weighted Perceptual Loudness Normalization** (pure SciPy 3-section bilinear SOS @ `48,000 Hz`, normalized to `0.0 dB` @ `1 kHz`, `-30.2 dB` @ `50 Hz`, capped at `+12 dB` over broadband RMS so pure-sub-bass signals never clip — zero external dependencies):
   - `compute_perceptual_loudness_gain(mix_waveform, target_dbfs=-14.0, max_gain_db=24.0)`: measures RMS of A-weighted `mix_waveform` and applies that **single scalar gain** identically to `mix` and all 4 `D1` stems.
   - Result: A `-1 dBFS` `55 Hz` sub-bass drop shifts Mid/High norm gain by `< 0.1 dB` (vs `> 9 dB` under broadband RMS), while keeping sub-bass intact in ERB bands `0..6` and `mix_sub_share` / `bass_rms_rel`.
2. **Explicit Macro-Energy & Stem-Dominance Channels** (computed on the `100 Hz` grid using `100 ms` causal/symmetric local energy windows and linearly interpolated to exact emitted event timestamps $t_k$, **never** per-track z-normalized away so absolute musical intensity survives across dynamic tracks and long mixes):
   - **Mix Macro Channels (`+4` dims, always appended for both `D0` and `D1` -> `ACOUSTIC_DIM_D0_V42 = 220`)**:
     1. `mix_k_lufs_rel`: `clip((L_k_100ms_dbfs + 14.0) / 18.0, -2.5, 1.5)` — local K-weighted perceived loudness relative to `-14 LUFS`.
     2. `mix_sub_share`: `E_sub / (E_total + 1e-10)` in `[0, 1]` where `E_sub` is energy `< 180 Hz` (4th-order Butterworth LP on `mix`). Explicitly identifies sub-bass drops (`~0.73` at `15:13` vs `~0.01` at `22:05`).
     3. `mix_midhi_rms_rel`: `clip((L_midhi_100ms_dbfs + 14.0) / 18.0, -2.5, 1.5)` — local `>= 180 Hz` loudness.
     4. `mix_punch_cv`: `clip(std_1s(env_50ms) / (mean_1s(env_50ms) + 1e-6), 0.0, 2.0)` — `1.0 s` local rhythmic punchiness coefficient of variation.
   - **D1 Stem Macro & Dominance Channels (`+6` dims, appended when `demucs_variant == "D1"` -> `ACOUSTIC_DIM_D1_V42 = 354`, `D_u = 362`)**:
     5. `drums_k_rms_rel`: `clip((L_drums_k_100ms + 14.0) / 18.0, -2.5, 1.5)` (K-weighted, mix-gain scaled).
     6. `bass_rms_rel`: `clip((L_bass_100ms + 14.0) / 18.0, -2.5, 1.5)` (unweighted so sub-bass energy is preserved at full fidelity, mix-gain scaled).
     7. `vocals_k_rms_rel`: `clip((L_vocals_k_100ms + 14.0) / 18.0, -2.5, 1.5)`.
     8. `other_k_rms_rel`: `clip((L_other_k_100ms + 14.0) / 18.0, -2.5, 1.5)`.
     9. `drums_energy_share`: `E_drums / (E_drums + E_bass + E_vocals + E_other + 1e-10)` in `[0, 1]` (`~0.01` on `22:05` drumless vocal interlude vs `~0.45+` on drum drops).
     10. `percussive_gate`: `sigmoid((L_drums_raw_100ms - (-18.0)) / 3.0)` in `(0, 1)` — smooth indicator of active percussion presence.
3. **Config, Cache Hash & Checkpoint Compatibility**:
   - `CochlearFrontendConfig` and `V4ModelConfig` add `frontend_version: Literal["v4.0", "v4.2"] = "v4.0"`.
   - `frontend_cfg_hash()` includes `frontend_version` ONLY when `!= "v4.0"` (so existing `v4.0` cache hashes remain **bit-for-bit identical**, while `v4.2` gets a collision-free cache namespace!).
   - `CHECKPOINT_SCHEMA_VERSION` stays `"v4.0"` (or accepts `{"v4.0", "v4.2"}`); old checkpoints lacking `frontend_version` in `model_config` automatically default to `"v4.0"` on `V4ModelConfig(**ckpt["model_config"])`.
   - **Zero-Init Warm-Start Helper** `expand_v40_state_dict_to_v42(state_dict, target_config)`:
     - Expands `encoder.in_proj.weight` from `(d_model, D_u_old)` to `(d_model, D_u_new)` by copying acoustic columns `[:ac_old]` -> `[:ac_old]`, copying tail beat-phase columns `[-8:]` -> `[-8:]`, and **zero-initializing** the new macro-energy columns `[ac_old : ac_new]`.
     - Guarantees exact step-0 logit equivalence (modulo K-weighting) at warm-start so SFT converges smoothly without destroying pretrained temporal precision.

### 2.2 Pillar B — v4.2 Diagnostics, Real-Chart Gate & GRPO Reward (`eval-and-grpo`)

#### Current Behavior (`SPEC-eval-and-grpo.md §4.1–4.3`)
- `OfflineDiagnostics` has 14 Core + 5 Advisory metrics; `compute_hard_vetoes` has 3 vetoes (`active_hole`, `stub_ln`, `mechanical_loop`); `compute_grpo_reward` uses global `r_diff = exp(-|sunny_sr - target_sr| / 0.65)` and `r_env = min_soft(r_craft, r_diff) - p_floor`.
- `AudioSalience` carries mix-only 100 Hz features (`frame_rms_db`, `band_flux`, `salience`, `active_mask`, `melody_pitch_hz`).

#### New Behavior (`v4.2`)
1. **Backward-Compatible Optional Stem Envelopes on `AudioSalience`**:
   - Add two optional fields with `None` defaults:
     - `drums_rms_db_10hz: np.ndarray | None = None` (`(T_10hz,) float32`, `-120 dBFS` floor, mix-gain-consistent raw dBFS)
     - `bass_rms_db_10hz: np.ndarray | None = None` (`(T_10hz,) float32`, `-120 dBFS` floor)
   - Populated automatically whenever `compute_audio_salience()` receives 5-channel `D1` audio `(5, S)` or cached sidecar stems (`~1.5 KB` per 3-min song); stays `None` for `D0` / legacy fixtures so existing tests never break.
2. **4 New Layer-A Diagnostics on `OfflineDiagnostics`** (all deterministic, pure NumPy, `< 5 ms`/song, zero NPS targets):
   - `fast_vibro_max_streak: int`: max consecutive single-lane hit streak with inter-hit `dt <= 75.0 ms` (`max_streak_75`), plus `fast_jack_95_max_streak: int` (`dt <= 95.0 ms`).
   - `windowed_sr_p10: float`: 10th-percentile Sunny SR across overlapping `20 s` (stride `10 s`) **drum-active loud windows** (`median mix_rms > -14 dBFS` and, when `drums_rms_db_10hz` is present, `median drums_rms > -16 dBFS`). Directly catches localized drops collapsing to `6★` light stream or `9 NPS` whole-beat jumps (`#3`, `#4`, `#5`, `#6`, `#8`) without using NPS!
   - `drum_density_corr: float`: Spearman rank correlation in `[-1, 1]` between `2 s` window `drums_rms_db` (falling back to low+mid `band_flux` when `drums_rms_db_10hz is None`) and `2 s` window chord-weighted chart activity (`sum(chord_size)` per 2 s window) over active audio. Catches energy inversion (`#4` & `#7`).
   - `drumless_4k_ratio: float`: fraction of rows that are `4K` (`0b1111`) inside verified **drumless/bassless interludes** (`10 s` windows with `mix_p50 > -16 dBFS`, `drums_p50 < -18 dBFS`, `bass_p50 < -22 dBFS`, `drums_p50 - mix_p50 < -12 dB`, `>= 15` rows; `0.0` if no such window exists or stems unavailable). Directly catches `#7 22:05` (`0.532` before vs `0.007` after).
3. **Updated Hard Vetoes (`compute_hard_vetoes`, v4.2)**:
   - Retain all 3 existing vetoes (`active_hole`, `stub_ln`, `mechanical_loop`) unchanged.
   - Add **`fast_vibro` veto** (train-calibrated `fast_vibro_p99_streak`, floored at `>= 3` for `<= 75 ms` and `>= 5` for `<= 95 ms`):
     $$\text{veto}_{\text{vibro}} = \text{clip}\!\left(\max\!\left(\frac{s_{75} - \max(3, p99_{75})}{3.0},\;\frac{s_{95} - \max(5, p99_{95})}{4.0}\right),\; 0,\; 1\right)$$
     Zero on all genuine human Dan/Tech charts (`p99`), saturates to `1.0` on `#1 07:52` (`141`-hit vibro) and `#7 22:05` (`7`-hit `62.5 ms` quad vibro).
   - Add **`drumless_4k` veto** (when `drumless_4k_ratio > max(0.22, drumless_4k_p99)`):
     $$\text{veto}_{\text{drumless\_4k}} = \text{clip}\!\left(\frac{\text{drumless\_4k\_ratio} - \tau_{4k}}{0.25},\; 0,\; 1\right)$$
4. **Updated GRPO v4.2 Composite Reward (`compute_grpo_reward`, versioned via `reward_version: Literal["v4.0", "v4.2"] = "v4.0"` on `CalibrationConfig` / GRPO config)**:
   - Existing `v4.0` path remains bit-exact when `reward_version == "v4.0"`.
   - Under `reward_version == "v4.2"`:
     - **Windowed-Consistent Difficulty Reward** (`r_diff_v42`, zero NPS!):
       $$r_{\text{diff,global}} = \exp\!\left(-\frac{|\text{SR}_{\text{global}} - \text{SR}^*|}{0.65}\right), \quad r_{\text{diff,win}} = \exp\!\left(-\frac{\max(0,\; (\text{SR}^* - 1.35) - \text{SR}_{p10})}{0.85}\right)$$
       $$r_{\text{diff,v42}} = 0.65 \cdot r_{\text{diff,global}} + 0.35 \cdot r_{\text{diff,win}}$$
       *(If no drum-active `>= 20 s` loud window exists on a short/quiet song, `r_diff_win = 1.0`.)*
     - **Drum-Energy Alignment Bonus/Guard** (`r_energy ∈ [0, 1]`):
       $$r_{\text{energy}} = \text{clip}\!\left(0.5 + 0.5 \cdot \text{drum\_density\_corr},\; 0,\; 1\right)$$
     - **Conditional Style Adherence** (`r_style ∈ [0, 1]`, active ONLY when a canonical style tag is explicitly requested in `chart.style_tags` and `target_sr >= 6.0`; `1.0` otherwise):
       - When `"chordjack"` in `style_tags` and `"stream"` not in `style_tags`: smoothly rewards `consec_jack_pct >= 0.42` and penalizes `chord_1k_pct > 0.45` (calibrated against train `chordjack` P25/P75 quantiles so genuine chordjack human charts score `>= 0.90` while light-stream collapses score `<= 0.25`!).
       - When `"stream"` in `style_tags` and `"chordjack"` not in `style_tags`: symmetrically rewards `consec_jack_pct <= 0.20` and `chord_1k_pct + chord_2k_pct >= 0.70`.
     - **Bounded Composite Assembly** (preserving `min_soft` anti-hacking geometry so no single term can compensate for broken craft or broken difficulty):
       $$r_{\text{quality}} = 0.75 \cdot r_{\text{craft}} + 0.15 \cdot r_{\text{energy}} + 0.10 \cdot r_{\text{style}}$$
       $$r_{\text{env,v42}} = \text{min\_soft}(r_{\text{quality}},\; r_{\text{diff,v42}}) - \sum_{v} \text{veto}_v$$
5. **Retrained Stem-Aware `CraftCriticV4` v4.2 (`craft_critic_v4_2.pt`, `in_channels=25`, `global_align_dim=32`) & Mandatory Real-Chart Validation Gate v4.2 (`critic.py`, `validate_real_charts.py`)**:
   - Extends `CraftCriticV4` backward-compatibly (`in_channels=23, global_align_dim=30` defaults preserved for `craft_critic_v4.pt` / `craft_critic_v4_1.pt`):
     - `+2` input channels (`23 -> 25`): `[23] drums_rms_rel` (100 Hz upsampled from `salience.drums_rms_db_10hz`, `0.0` if absent), `[24] percussive_gate` (`sigmoid((drums_db + 18) / 3)`, `1.0` if absent).
     - `+2` global alignment scalars (`30 -> 32`): `[30] fast_vibro_score` (normalized `<= 75 ms` single-lane streak peak), `[31] drumless_4k_excess` (4K onset fraction where `percussive_gate < 0.25`).
   - Adds **3 new v4.2 corruption families (`8 -> 11` families)** mirroring real `FASTFUSION` bugs:
     1. `single_lane_vibro`: injects `8–24`-hit `65–80 ms` single-lane vibro runs.
     2. `drumless_interlude_4k`: locates lowest-percussion/drumless active `6–15 s` window and upgrades rows to `>= 45%` 4K quad anchors.
     3. `climax_light_stream_collapse`: locates loudest/highest-drum `8–16 s` climax window and strips chords to sparse 1K stream or 1/1-beat tutorial jumps.
   - Warm-starts `craft_critic_v4_2.pt` from `craft_critic_v4_1.pt` via zero-initialized channel/align expansion (`expand_critic_v40_to_v42()`), trains `6,000` steps over all 11 families on Colab GPU (~10–12 min), then runs **Real-Chart Validation Gate v4.2**: passes ONLY if overall & per-family pairwise win-rate of real `F:\osufile` `val` human charts over all 11 corruptions `>= 95%` AND false-positive hard-veto rate (`p_floor > 0`) on genuine human `val` charts `< 5%`.

### 2.3 Pillar C — High-BPM Chordjack Coverage & v4.2 Training Recipe (`liquid-v4-model`)

1. **Corpus Hygiene & Sampling (`dataset.py`, `configs/v4/train_v4_2_*.yaml`)**:
   - Raise `max_sunny_sr` from `9.5` -> **`10.5`** (keeping `is_vibro_spam == False`, `dan_tier != "tachyon"`, and existing pack hygiene `drop_packs_all` / `drop_packs_lt_epsilon` untouched) to expose genuine human `zeta+ / eta` (`9.5–10.5★`) chordjack & tech charts.
   - Add optional `high_bpm_chordjack_mult: float = 1.5` (default `1.0` for backward compatibility) in `compute_v4_sampling_weights()` boosting charts with `primary_bpm >= 195.0` and `"chordjack"` in `style_tags` (strictly capped by `max_oversample_cap = 3.5`).
   - Retain `p_varispeed: 0.50` (`0.88x..1.12x`) so `185–215 BPM` human chordjacks naturally populate `205–240 BPM` chordjack supervision.
2. **Single Continuous Colab GPU Pipeline (`colab-train`)**:
   - **Step A — Critic v4.2 Warm-Start Retrain (`configs/v4/critic_v4_2.yaml`)**: Warm-start from `craft_critic_v4_1.pt` via `expand_critic_v40_to_v42()` (`in_channels=25, global_align_dim=32`), train `6,000` steps over all 11 corruption families (`~10–12 min`).
   - **Step B — Mandatory Real-Chart Validation Gate v4.2**: Calibrate `calibration_v4_2.json` on `train`, validate `craft_critic_v4_2.pt` + v4.2 reward on `val` -> assert `eval_real_chart_gate_v4_2.json["gate_passed"] == True` (`~4–6 min`).
   - **Step C — Stage-1 v4.2 Warm-Start SFT (`configs/v4/train_v4_2_sft.yaml`)**: Warm-start from `v4_1_sft_best.pt` via `expand_v40_state_dict_to_v42()` (`frontend_version: "v4.2"`, `A3_D1`, `ACOUSTIC_DIM_D1_V42 = 354`), **`freeze_encoder: false`** with **differential LR** (`encoder.in_proj` + `decoder`: `1.0e-4`; `encoder.layers`: `3.0e-5`), `3,500` steps (`eff_batch_size=32, bf16, torch.compile, EMA 0.997`, `~35–45 min`).
   - **Step D — Stage-2 Gate-Verified v4.2 GRPO (`configs/v4/train_v4_2_grpo.yaml`)**: Automatically starts immediately after Step C finishes if Step B passed. Freezes Stage-2 Encoder & continuous heads (`mlp_alpha`, `dur_beats`), runs `60` steps × `4` prompts × `4` rollouts = `960` full-song on-policy rollouts (`beta_kl=0.06`, `temperature=0.82`, `reward_version="v4.2"`, `~40–45 min`) using `craft_critic_v4_2.pt` + `calibration_v4_2.json`.

---

## 3. Commands

All local tests MUST redirect temp dirs off `C:` (`$env:TEMP = $env:TMP = "E:\liquid_mania_v4\tmp\pytest-tmp"`):

```powershell
# 1. Unit & backward-compatibility tests (CPU venv)
$env:TEMP="E:\liquid_mania_v4\tmp\pytest-tmp"; $env:TMP="E:\liquid_mania_v4\tmp\pytest-tmp"
.venv\Scripts\python.exe -m pytest tests/v4/test_liquid_v4_model.py tests/v4/test_eval_and_grpo.py tests/v4/test_studio_inference.py -v --basetemp=E:\liquid_mania_v4\tmp\pytest_v42

# 2. Calibrate v4.2 thresholds on train & run mandatory Real-Chart Validation Gate v4.2 on val
E:\liquid_mania_v4\_venv_cuda\Scripts\python.exe -m liquid_mania.v4.eval.validate_real_charts `
  --canonical-dir E:\liquid_mania_v4\canonical `
  --audio-mode local_ref --lazer-dir F:\osufile `
  --demucs-dir E:\liquid_mania_v4\demucs_cache `
  --critic-ckpt E:\liquid_mania_v4\checkpoints\craft_critic_v4_1.pt `
  --reward-version v4.2 `
  --out-calibration E:\liquid_mania_v4\reports\calibration_v4_2.json `
  --out-gate-report E:\liquid_mania_v4\reports\eval_real_chart_gate_v4_2.json

# 3. Colab GPU Stage-1 v4.2 Warm-Start SFT (via colab-train skill)
python -m liquid_mania.v4.training.trainer_sft `
  --config configs/v4/train_v4_2_sft.yaml `
  --init-from /content/drive/MyDrive/liquid_mania_v4/checkpoints/v4_1_sft_best.pt `
  --out-dir /content/drive/MyDrive/liquid_mania_v4/runs/v4_2_sft

# 4. Colab GPU Stage-2 v4.2 GRPO (unlocked ONLY after Gate v4.2 passes)
python -m liquid_mania.v4.training.trainer_grpo `
  --config configs/v4/train_v4_2_grpo.yaml `
  --sft-ckpt /content/drive/MyDrive/liquid_mania_v4/checkpoints/v4_2_sft_best.pt `
  --gate-report /content/drive/MyDrive/liquid_mania_v4/reports/eval_real_chart_gate_v4_2.json `
  --critic-ckpt /content/drive/MyDrive/liquid_mania_v4/checkpoints/craft_critic_v4_1.pt `
  --calibration-path /content/drive/MyDrive/liquid_mania_v4/reports/calibration_v4_2.json `
  --out-dir /content/drive/MyDrive/liquid_mania_v4/runs/v4_2_grpo

# 5. Local RTX 4080 zero-reroll 8-spot FASTFUSION benchmark
$env:PYTHONPATH="C:\Users\DDyc\.gemini\antigravity\scratch\liquid-mania\src"
E:\liquid_mania_v4\_venv_cuda\Scripts\python.exe scratch\bench_track1_8spots.py --checkpoint E:\liquid_mania_v4\checkpoints\v4_2_grpo_best.pt --max-rerolls 0
```

---

## 4. Project Structure & Touched Files

```text
spec/
  SPEC-v4_2-frontend-and-grpo.md            # This delta spec (living source of truth)
src/liquid_mania/v4/
  model/
    cochlear_async.py                       # K-weighting, 10 macro-energy/stem-dominance channels, frontend_version="v4.2"
    liquid_v4_net.py                        # V4ModelConfig.frontend_version, expand_v40_state_dict_to_v42()
  eval/
    schema.py                               # Optional stem 10Hz envelopes on AudioSalience; 4 new fields on OfflineDiagnostics; v4.2 fields on CalibrationConfig
    audio_salience.py                       # Populate drums_rms_db_10hz & bass_rms_db_10hz when D1 5-ch waveform provided
    diagnostics.py                          # Compute fast_vibro_max_streak, windowed_sr_p10, drum_density_corr, drumless_4k_ratio
    grpo_reward.py                          # fast_vibro & drumless_4k vetoes; reward_version="v4.2" assembly
    validate_real_charts.py                 # Calibrate v4.2 p99 thresholds on train + 3 new v4.2 corruptions in Gate
  training/
    dataset.py                              # high_bpm_chordjack_mult in compute_v4_sampling_weights(); max_sunny_sr=10.5
    trainer_sft.py                          # Differential encoder/decoder LR + automatic expand_v40_state_dict_to_v42() warm-start
    trainer_grpo.py                         # Pass D1 10Hz stem envelopes into AudioSalience for v4.2 GRPO reward
configs/v4/
  train_v4_2_sft.yaml                       # v4.2 warm-start SFT config
  train_v4_2_grpo.yaml                      # v4.2 GRPO config
tests/v4/
  test_liquid_v4_model.py                   # K-weighting invariance, 354-dim v4.2 layout, warm-start zero-init parity, v4.0 backward compat
  test_eval_and_grpo.py                     # 4 new diagnostics, fast_vibro/drumless_4k vetoes, v4.2 reward & corruption gate unit tests
  test_studio_inference.py                  # Studio loads both v4.0 and v4.2 checkpoints seamlessly
```

---

## 5. Code Style & Contract Snippets

Follow existing `src/liquid_mania/v4/` conventions: `from __future__ import annotations`, frozen `@dataclass(frozen=True)` contracts, explicit `float64` timestamps / `float32` features, strict module isolation (zero `liquid_mania.inference`, `ncps`, `beat_this`, or `torchaudio` imports), and deterministic NumPy/SciPy DSP.

### 5.1 K-Weighting Filter (`cochlear_async.py`, Exact ITU-R BS.1770-4 @ 48 kHz)

```python
# Exact published ITU-R BS.1770-4 48 kHz coefficients (Stage 1 pre-filter + Stage 2 RLB HPF)
_K_STAGE1_B = np.array([1.53512485958697, -2.69169618940638, 1.19839281085285], dtype=np.float64)
_K_STAGE1_A = np.array([1.0, -1.69065929318241, 0.73248077421585], dtype=np.float64)
_K_STAGE2_B = np.array([1.0, -2.0, 1.0], dtype=np.float64)
_K_STAGE2_A = np.array([1.0, -1.99004745483398, 0.99007225036621], dtype=np.float64)

def apply_k_weighting_48k(waveform: np.ndarray) -> np.ndarray:
    """Apply strictly causal ITU-R BS.1770-4 K-weighting at canonical 48 kHz (float32 out)."""
    x = np.asarray(waveform, dtype=np.float64)
    y = lfilter(_K_STAGE1_B, _K_STAGE1_A, x)
    y = lfilter(_K_STAGE2_B, _K_STAGE2_A, y)
    return y.astype(np.float32, copy=False)
```

### 5.2 Zero-Init Channel Expansion Warm-Start (`liquid_v4_net.py`)

```python
def expand_v40_state_dict_to_v42(
    src_state: Mapping[str, Tensor],
    target_cfg: V4ModelConfig,
) -> dict[str, Tensor]:
    """Expand encoder.in_proj.weight from v4.0 (224/352) to v4.2 (228/362) preserving acoustic & tail beat-phase slots."""
    out = dict(src_state)
    w_key = "encoder.in_proj.weight"
    w_old = out[w_key]
    old_du = int(w_old.shape[1])
    new_du = target_cfg.acoustic_dim + 8
    if old_du == new_du:
        return out
    old_ac = old_du - 8
    new_ac = target_cfg.acoustic_dim
    w_new = w_old.new_zeros((w_old.shape[0], new_du))
    w_new[:, :old_ac] = w_old[:, :old_ac]
    w_new[:, new_ac:] = w_old[:, old_ac:]  # exact tail beat_phase_sin_cos(8) alignment
    out[w_key] = w_new
    return out
```

---

## 6. Testing Strategy

- **Unit Level (`pytest`, CPU `< 20 s` per test file)**:
  1. **K-Weighting Sub-Bass Immunity Test**: Synthetic mix with `-1 dBFS` `50 Hz` sine sub-bass + `-10 dBFS` `1 kHz` transient clicks vs same clicks without sub-bass -> verify v4.2 Mid/High ERB z-scores drift `< 0.05` (whereas v4.0 drifts `> 0.20`), and `mix_sub_share` cleanly separates `[> 0.65]` vs `[< 0.05]`.
  2. **Drumless Interlude Stem-Dominance Test**: Synthetic D1 5-ch audio with `drums = -25 dB, bass = -40 dB, vocals/other = -7 dB` -> verify `drums_energy_share < 0.05` and `percussive_gate < 0.15`, vs drum drop `drums_energy_share > 0.35` and `percussive_gate > 0.85`.
  3. **Warm-Start Zero-Init Equivalence Test**: Expand tiny `v4.0` model to `v4.2` via `expand_v40_state_dict_to_v42()`; feeding zeroed extra channels produces bit-identical (`atol=1e-6`) encoder outputs and logits.
  4. **v4.2 Diagnostics & Reward Unit Tests**: Synthetic fixtures reproducing `07:52` vibro (`fast_vibro == 1.0`), `22:05` drumless 4K (`drumless_4k == 1.0`), `21:08` 1/1-beat climax collapse (`r_diff_win < 0.35`), and `15:13`/`22:05` energy inversion (`drum_density_corr < 0.0`), plus verifying clean human-like chordjack scores `p_floor == 0.0, r_style >= 0.90`.
  5. **Backward Compatibility & AST Isolation Tests**: Existing `v4.0` checkpoint round-trip, `frontend_cfg_hash` invariance for `v4.0`, and zero forbidden imports across `src/liquid_mania/v4/`.
- **Empirical Out-of-Sample Gate (Real `F:\osufile` `val` split)**:
  - Run `validate_real_charts.py --reward-version v4.2`; inspect `eval_real_chart_gate_v4_2.json` before launching Colab GRPO.
- **End-to-End Hardware Verification (Local RTX 4080)**:
  - Run `bench_track1_8spots.py` with **`--max-rerolls 0` AND `--max-fast-jack-streak 0`** (raw unguarded v4.2 model!) AND with Track 1 guardrails enabled, comparing directly against v4.1 baseline and Track 1 metrics.

---

## 7. Boundaries

- **Always do**:
  - Keep `frontend_version = "v4.0"` and `reward_version = "v4.0"` as backward-compatible defaults on dataclasses/loaders so all existing checkpoints and tests stay green.
  - Run unit tests and AST isolation checks before every commit (`TEMP`/`TMP`/`--basetemp` strictly on `E:\liquid_mania_v4\tmp`).
  - Pass Real-Chart Validation Gate v4.2 (`train`-calibrated, `val`-verified) before starting Colab GRPO.
  - Keep `v4.2` checkpoints `weights_only=True` safe and hot-switchable in Wave-4 Studio alongside `v4_1_grpo_best.pt`.
- **Ask first**:
  - Changing `d_model` / layer counts or adding new Python dependencies to `pyproject.toml`.
  - Launching paid/long Colab GPU training runs beyond the approved v4.2 pipeline.
- **Never do**:
  - Re-introduce NPS as a conditioning token or GRPO reward target (permanently cut per `capability-map.md`).
  - Mutate or write to `F:\osufile` or leak temp/cache files onto `C:`.
  - Touch `benchmark_holdout` during threshold calibration, SFT, or GRPO tuning.
  - Delete or weaken existing `v4.0` / `v4.1` unit tests or bypass `GrpoRewardEngine.from_verified_gate`.

---

## 8. Success Criteria (Testable Acceptance Gates)

| Gate | Target | How Verified |
| :--- | :--- | :--- |
| **G1. Backward Compatibility** | 100% of existing `tests/v4/` suite passes unchanged; `v4_1_grpo_best.pt` loads & decodes identically in Studio | `pytest tests/v4/ -v` |
| **G2. Frontend Sub-Bass & Interlude Separation** | Sub-bass drop vs non-sub-bass Mid/High ERB z-drift `< 0.05`; `percussive_gate < 0.15` on `22:05` interlude & `> 0.85` on `23:34` drum climax | Unit tests + `probe_deep_causes` on `FASTFUSION` |
| **G3. Real-Chart Validation Gate v4.2** | `>= 95%` pairwise win-rate on `F:\osufile` `val` across ALL corruptions (including `single_lane_vibro`, `drumless_interlude_4k`, `climax_light_stream_collapse`) and `< 5%` false-positive hard vetoes on genuine human `val` charts | `eval_real_chart_gate_v4_2.json["gate_passed"] == True` |
| **G4. v4.2 SFT Convergence** | `val_mae <= 0.50 ms` (no timing regression vs v4.1 `0.43 ms`) + improved `val_eval_48` `drum_density_corr` and `windowed_sr_p10` | Colab SFT eval log on `val_eval_48.yaml` |
| **G5. `FASTFUSION` Raw Single-Pass (`rerolls=0`) Quality** | On the 25-min `FASTFUSION` test with **`max_rerolls=0`**: (a) **0** unguarded `> 6`-hit `<= 75 ms` vibro runs (`07:52`); (b) `#4 15:13`, `#5 19:05`, `#8 23:34` all achieve `consec_jack_pct >= 45%` and `Sunny >= 7.5★` on first pass; (c) `#6 21:08` achieves `>= 22 NPS` on first pass; (d) `#7 22:05` drumless interlude stays `chord_4k_pct <= 12%` on first pass; (e) with `max_rerolls=2` enabled, total rerolls across 27 chunks drop from **`43 -> <= 8`** (`>= 2x` faster end-to-end throughput) | Local RTX 4080 `bench_track1_8spots.py` |
| **G6. Local Consumer-GPU Budget** | Peak VRAM `< 1.5 GiB` on RTX 4080 (`D1` offload) and single 3-min song latency `< 15 s` (`D0`) / `< 25 s` (`D1`) | Local RTX 4080 Studio benchmark |

---

## 9. Out of Scope (Deferred to v4.3 / v5)

- **`v4-HB` (Hybrid / Full LN / Release-Tech specialist)** — deferred to keep RC vs HB cleanly separated.
- **Phase-A Pointer CFG (`w_cfg > 1.0` on timing pointer)** — requires retraining pointer negative branch & risking onset timing drift; deferred unless v4.2 single-pass still shows density collapse at `240 BPM`.
- **7K / non-4K keymodes & Beat-Tracking Neural Replacement** — permanently deferred beyond v4.2.

---

## 10. Resolved Decisions (Approved by User)

1. **Critic Strategy**: Retrain `CraftCriticV4` v4.2 (`craft_critic_v4_2.pt`, warm-started from `craft_critic_v4_1.pt`, `in_channels=25, global_align_dim=32`, 11 corruption families) and verify via Real-Chart Validation Gate v4.2 before GRPO.
2. **Data Coverage**: Approved `max_sunny_sr: 9.5 -> 10.5` + `high_bpm_chordjack_mult: 1.5` (`>= 195 BPM`, strictly `is_vibro_spam == False` & `dan_tier != "tachyon"`).
3. **Colab Execution Mode**: Run the entire cloud pipeline (`Critic v4.2 -> Gate v4.2 -> SFT v4.2 -> GRPO v4.2`) continuously in one pass once local code & tests are green, then download `craft_critic_v4_2.pt`, `calibration_v4_2.json`, `v4_2_sft_best.pt`, `v4_2_grpo_best.pt` and verify on local RTX 4080.
