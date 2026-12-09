# Spec Delta: Liquid-Mania v4.3 — SongFormer Full-Pipeline Structure, MMA Hierarchical Style & Section Control (`v4.3-songformer-and-style`)

> **Status**: `approved` *(2026-12-08: Approved by user with 3 EDM SongFormer-robustness guards; Gate G0 100-chart human tag audit active before training)*  
> **Parent Specs**: [SPEC-canonical-dataset.md](file:///C:/Users/DDyc/.gemini/antigravity/scratch/liquid-mania/spec/SPEC-canonical-dataset.md), [SPEC-eval-and-grpo.md](file:///C:/Users/DDyc/.gemini/antigravity/scratch/liquid-mania/spec/SPEC-eval-and-grpo.md), [SPEC-liquid-v4-model.md](file:///C:/Users/DDyc/.gemini/antigravity/scratch/liquid-mania/spec/SPEC-liquid-v4-model.md), [SPEC-studio-inference.md](file:///C:/Users/DDyc/.gemini/antigravity/scratch/liquid-mania/spec/SPEC-studio-inference.md), and [SPEC-v4_2-frontend-and-grpo.md](file:///C:/Users/DDyc/.gemini/antigravity/scratch/liquid-mania/spec/SPEC-v4_2-frontend-and-grpo.md)  
> **Capability Map IDs Touched**: `canonical-dataset`, `liquid-v4-model`, `eval-and-grpo`, `studio-inference`  
> **Training Compute**: Google Colab Blackwell G4 (`runtimes/r-5eed3cf3-1356-4c7b-82be-e47e60cdac16`, 96 GiB VRAM — **KEEP ALIVE, DO NOT RELEASE**) + Local RTX 4080 Laptop GPU (`12 GiB`) for Studio E2E & audition verification

---

## 0. Surfaced Assumptions

1. **Full clean-slate SFT + GRPO retrain (NOT warm-start from v4.0/v4.1/v4.2)**: Approved by user to completely eliminate legacy v4.0 tag contamination and jointly train the v4.3 hierarchical style taxonomy + SongFormer macro-structure from step 0.
2. **Clean break from legacy v4.0/v4.1/v4.2 inference style tags (NO backward compatibility for old flat 11-tag inference!)**: Approved by user (*"把现在的推理tag都改掉，前面的也不用兼容了"*). `STYLE_TAGS`, `PrefixVocab`, Studio REST schemas, and Studio UI switch cleanly to the new MMA-native hierarchical taxonomy (`Major + Subtype + Independent Tech`, plus Decoder-side per-section `<SEC_AUTO>` / `<SEC_REST>`).
3. **Mandatory Human Tag Audit Gate (`G0`) before any corpus training**: After extracting MMA native `rc_category` / `rc_important_clusters` and computing v4.3 global (+ sample per-section) labels, we MUST output a **100-chart human audit report (70 uniform-random + 30 stratified edge-case RC charts)** and obtain explicit user approval BEFORE writing production v4.3 sidecars or starting SFT/GRPO.
4. **Strict AST isolation & zero hard SongFormer dependency in model core**: `src/liquid_mania/v4/model/`, `src/liquid_mania/v4/timing/`, `src/liquid_mania/v4/audio_ssm.py`, and `src/liquid_mania/v4/eval/` MUST NEVER import `SongFormer`, `transformers`, `muq`, `musicfm`, `ncps`, `beat_this`, `torchaudio`, or `liquid_mania.inference`. All SongFormer neural inference lives in an isolated optional adapter `src/liquid_mania/v4/structure_songformer.py` emitting pure-NumPy `StructureFeatures`.
5. **Local disk hygiene**: Zero writes to `C:`; SongFormer local weights live under `E:\liquid_mania_v4\cache\songformer`, corpus structure caches under `E:\liquid_mania_v4\canonical\structure_v4_3\` (and mirrored on Google Drive / Colab `/content/data/structure_v4_3/`), and all temp/pytest artifacts stay under `E:\liquid_mania_v4\tmp\`.
6. **Zero NPS conditioning or reward**: Difficulty remains governed strictly by Sunny SR / Dan tokens.
7. **ArrowVortex remains the sole timing engine**: SongFormer provides `8.333 Hz` macro musical structure, never sub-millisecond BPM/offset/downbeat tracking.

---

## 1. Objective & Empirical Motivation

1. **Eliminating Legacy Flat-Tag Contamination & `neg`-Tag Dependency**:
   - In v4.0–v4.2, flat overlapping tags (`speed`, `stamina`, `polystream`, `pitch_relevant`, plus Etterna's broken `ett_rel["Technical"] >= -0.50`) flooded `tech` onto `39.7%` of all RC charts and `78.9%` of `ranked` charts (`62.8%` co-occurring with `stream`), causing pure-SFT `v4_2_grpo_best.pt` to collapse `tech + minijack` into `5.2–6.2★` stream unless propped up by `negative_style_tags=["stream", "speed"]`.
   - Meanwhile, MMA (`ManiaMapAnalyser by Leo_Black`) ALREADY computes a crisp, player-trusted hierarchical pattern classification (`report.Category` + `report.ImportantClusters`). Empirical probing on `499` real RC training charts (`DECO_LN` tails stripped to rice-equivalent) confirmed near-ideal natural balance across the 3 strictly mutually exclusive MMA Major classes:
     - **`jacks`: `39.7%`** (`chordjacks 31.1%`, `longjacks 4.6%`, `minijacks 3.6%`)
     - **`chordstream`: `37.1%`** (`jumpstream 30.4%`, `handstream 5.0%`, `jumptrill+split_trill 1.6%`)
     - **`stream`: `23.0%`** (`minitrills 14.6%`, pure `stream 4.6%`, `rolls 3.8%`)
     - **MMA native `Mixed` (`" Tech"`)**: **`23.0%`** overall (`tech_pack 47.6%`, `tournament 38.9%`, `dan_single 25.0%`, `graveyard 10.8%`, `ranked 59.2%`).
   - Because the 3 Major classes are **100% mutually exclusive**, `jacks` and `stream` have zero overlap in training — enabling clean native style steering **even with `neg = []`**.

2. **Full-Pipeline Macro-Structure & Section-Level Directability (SongFormer × Per-Section MMA)**:
   - Blackwell G4 empirical benchmark ([songformer_full1h.json](file:///E:/liquid_mania_v4/reports/songformer_full1h.json)) confirmed `ASLP-lab/SongFormer` (`SongForm-HX-8Class`, `24 kHz`, `8.333 Hz` frame rate) runs at **`168×` realtime** (`21.44 s` for a 1-hour mix; `~1.0 s` per 3-minute song; `~1.5–2.5 hours` one-time across all `9,757` canonical songs).
   - Real human charts change pattern vocabulary by musical section (*e.g.*, `Intro = Rest/Stream`, `Verse = Jumpstream`, `Chorus = Chordjacks/Minijacks`, `Bridge = Rest / Rolls+Tech`). Labeling only the whole song with one global tag forced previous versions to train quiet `Stream` intros as `Chordjacks`!
   - Pairing SongFormer's **12-dim macro-structure in the unconditional Encoder** with a **Decoder-side per-section target style channel** (including explicit **`rest`** for breather/break sections + `50%` `<SEC_AUTO>` dropout) simultaneously:
     1. Purifies per-section pattern supervision during SFT;
     2. Preserves effortless 1-click Auto mode (all sections `<SEC_AUTO>`);
     3. Unlocks a Studio **"Section Director" mode** where users can click any SongFormer section on the waveform ribbon to assign a specific style or explicit **`Rest` (休息段)**.

---

## 2. Architecture & New Behavior

### 2.1 Pillar A — MMA-Native Hierarchical Style Taxonomy & Gate `G0` (`canonical-dataset`)

#### Canonical v4.3 Hierarchical Style Vocabulary (`src/liquid_mania/v4/dataset/schema.py`)
Replaces legacy flat 11-tag `STYLE_TAGS` cleanly (removing `speed`, `stamina`, `polystream`, `pitch_relevant`; internal `pr_pol:{pos,neg}` stays in `PrefixVocab` under the hood):

```python
STYLE_MAJORS: tuple[str, ...] = ("stream", "chordstream", "jacks")

STYLE_SUBTYPES_BY_MAJOR: dict[str, tuple[str, ...]] = {
    "stream": ("rolls", "minitrills"),
    "chordstream": ("jumpstream", "handstream", "jumptrill"),
    "jacks": ("chordjacks", "minijacks", "longjacks"),
}

STYLE_SUBTYPES: tuple[str, ...] = (
    "rolls", "minitrills",
    "jumpstream", "handstream", "jumptrill",
    "chordjacks", "minijacks", "longjacks",
)

# Per-section Decoder control also supports explicit "rest" (section-only, never a global whole-song major)
SECTION_SPECIAL_MODES: tuple[str, ...] = ("auto", "rest")
```

**Selection Rules (enforced identically in API schemas, `PrefixVocab`, and Studio UI)**:
- `style_major`: `None | "stream" | "chordstream" | "jacks"` (**at most 1 major** — strictly mutually exclusive!).
- `style_subtype`: `None | str` — valid ONLY when `style_major is not None` AND `style_subtype in STYLE_SUBTYPES_BY_MAJOR[style_major]` (optional: user may pick major-only without subtype!).
- `style_tech`: `bool` — **strictly independent**! Valid alone (`major=None, subtype=None, tech=True`), with major-only (`major="jacks", subtype=None, tech=True`), or with major+subtype (`major="jacks", subtype="minijacks", tech=True`).
- Global `Auto / UNK`: `major=None, subtype=None, tech=False`.
- Per-section override (`section_styles`): each SongFormer section may be `"auto"` (default), `"rest"` (explicit 休息段), or a `{major, subtype, tech}` tuple obeying the exact same rules.

#### Global & Per-Section MMA Extraction + Labeling Rules
1. **Fast MMA Pattern Extractor (`tools/mma_bridge/analyze_batch.mjs --patterns-only`)**:
   - Runs ONLY `analyzePatternFromText(osuText, 1.0)` on rice-equivalent HitObjects (stripping `DECO_LN` hold tails to normal notes so `lnRatio > 0.15` decorative LNs never trigger LN-only `Jacky WC` / `JS Density` hijack!). Multi-core Node.js scans all `12,763` charts in `~15–25 s`.
   - Outputs `{chart_id, rc_category, rc_major, rc_subtype, rc_mixed, rc_important_clusters}` and merges into `mma_raw_v4.parquet`.
   - Subtype mapping from MMA native names:
     - `Stream` major: `Rolls → rolls`, `Minitrills → minitrills`, `Trills / Stream → None` (major-only `stream`)
     - `Chordstream` major: `Jumpstream → jumpstream`, `Handstream → handstream`, `Jumptrill / Split Trill → jumptrill`, `Chordstream → None`
     - `Jacks` major: `Chordjacks / Gluts / Quadstream → chordjacks`, `Minijacks → minijacks`, `Longjacks → longjacks`, `Jacks → None`
   - `style_tech` & `minijacks` rescues (Gate G0 finalized):
     - **Minijack rescue**: MMA `CORE_JACKS` requires `>=2`-lane simultaneous jacks, so 1K minijack-tech charts are frequently drowned by background Jumpstream/Minitrills. Rescue to `("jacks", "minijacks")` when pack/diff matches `minijack|light jack` (and `major != "jacks"` or `subtype_20d["Minijacks"] >= 0.12`), OR when `major != "jacks"` and `subtype_20d["Minijacks"] >= 0.22` (~P90+).
     - **Primary `tech` anchor**: MMA native **`rc_mixed == True`** (`cluster1.Mixed`, window interval spread `>= 5 ms`).
     - **`tech` supplements**: ALSO set `style_tech = True` iff (`major == "jacks"` AND `source_tier == "tech_pack"` AND `z_tech >= 0.45`), OR (explicit mapper/contest Tech keyword in title/version excluding `techno/technorch/hitech` AND `z_tech >= 0.45`). `jack_secondary_mixed` is intentionally excluded to avoid mislabeling pure stamina Chordjack packs.
     - **Anti-dilution SFT/GRPO safeguards**: cell-balanced rare-combo oversampling (`2.0–3.0×`, capped at `3.5×`) for `jacks+tech`, `handstream+tech`, `jumptrill+tech`, `rolls+tech`; asymmetric `p_tech_only` (`0.08` for `stream/minitrills+tech`, `0.25` for `jacks+tech` / `handstream+tech`, `0.15` others); and orthogonal joint `(major/subtype + tech)` GRPO prompts & rewards.
2. **Per-Section MMA + Explicit `rest` Labeling (EDM-Robust, Acoustic + Chart-Density Sub-Split)**:
   - Start from barline-snapped SongFormer sections (`±1 bar / ±1.5 s` snapped to strongest local 4/4 barline or Audio-SSM novelty peak).
   - **EDM Mixed-Segment Sub-Split Safeguard**: If any single SongFormer section internally contains BOTH a sustained sparse/quiet run (`>= 4.0 s` where real human chart 2 s local density `< 25%` of song median OR `>= 3.0 s` empty gap) AND a dense active drop (`>= 4.0 s`), split that section automatically at the nearest barline/energy step so a merged `Breakdown + EDM Drop` NEVER leaks `Chordjacks` onto the quiet Breakdown or hides `<SEC_REST>`!
   - For each resulting section `[start_sec, end_sec]` (`>= 4.0 s`):
     - **Explicit `rest` label**: assigned iff the ground-truth human chart's own note density inside that section is `< 25%` of the chart's active median section density (or `< 8` notes, or `note_span_coverage < 0.35` of section duration) — **never** assigned solely from SongFormer's `"inst"`/`"bridge"` text label!
     - **Non-rest section**: run rice-equivalent MMA `analyzePatternFromText` on the section's HitObjects (`~25 s` total across all 9,375 charts!) to obtain exact `(sec_major, sec_subtype, sec_tech)` (falling back to `"auto"` if MMA returns `Uncategorised`).
3. **Mandatory Human Audit Gate (`G0`) — 100-Chart Audit (`70 random + 30 targeted`)**:
   - CLI `python -m liquid_mania.v4.dataset.audit_v43_tags` runs dry-run on `mma_raw_v4.parquet` + `charts.parquet` + `sidecar_v4.parquet` and generates `E:\liquid_mania_v4\reports\v4_3_tag_audit_100.md`:
     - Global prevalence table for `major`, `subtype`, `tech`, `(major × subtype × tech)` cross-tab, and per-tier (`ranked`, `tech_pack`, `dan_single`, `graveyard`, `tournament`) breakdown.
     - **100-chart table (`seed=43`)**: **70 uniform-random RC charts** + **30 stratified edge-case RC charts** (covering `ranked`, `tech_pack`, `minijacks`, `longjacks`, `jumptrill`, `jacks+tech`, and `DECO_LN` with `lnRatio > 0.15`), displaying `#`, `Artist - Title [Version]`, `tier`, `dan / sunny_sr`, `BPM`, `MMA rc_category`, `old_v41_tags`, and `new_v43 (major / subtype / tech)`.
   - **HARD STOP**: Do NOT overwrite `sidecar_v4.parquet` or launch SFT/GRPO until the user inspects and approves the 100-chart audit!

---

### 2.2 Pillar B — Pure-NumPy `StructureFeatures` Contract & Offline SongFormer Cache

#### Pure-NumPy Contract (`src/liquid_mania/v4/structure.py` — ZERO ML/HF imports!)
- Canonical 8 classes matching `ASLP-lab/SongFormer` `SongForm-HX-8Class` (`DATASET_ID = 5`, label IDs `[0, 1, 26, 2, 3, 4, 5, 6]`):
  - `STRUCTURE_LABELS = ("intro", "verse", "pre-chorus", "chorus", "bridge", "inst", "outro", "silence")`
  - `STRUCTURE_FEATURE_DIM = 12`:
    - `[0:8]`: `section_probs` at `event_times_ms` (linearly interpolated from `8.333 Hz` SongFormer softmax over the 8 allowed IDs)
    - `[8]`: `boundary_prob` (`sigmoid(boundary_logits)`)
    - `[9]`: `sec_progress ∈ [0, 1]` = `(t - seg.start) / max(seg.end - seg.start, 1e-3)`
    - `[10]`: `boundary_in_prox = exp(-max(0.0, beat(t) - beat(seg.start)) / 4.0) ∈ (0, 1]` *(1.0 right on section entry, decays over ~1 bar)*
    - `[11]`: `boundary_out_prox = exp(-max(0.0, beat(seg.end) - beat(t)) / 4.0) ∈ (0, 1]` *(buildup countdown approaching next drop/transition!)*
  - **Exact zero neutrality**: `evaluate_structure_at_events(None, ...)` returns exact zeros `(L, 12)` — matching `p_struct_drop = 0.15` and fallback without SongFormer!
  - `StructureFeatures.remap_time(rate=..., shift_ms=...)` aligns timestamps exactly under varispeed (`0.88x..1.12x`) and random start-offset shifts during training.
  - Compact `float16` `.npz` serialization (~15 KB / 3-min song → `< 150 MB` across all `9,757` canonical songs).

#### Isolated SongFormer Adapter (`src/liquid_mania/v4/structure_songformer.py`)
- Lazily loads `ASLP-lab/SongFormer` from `songformer_dir` (`E:\liquid_mania_v4\cache\songformer` locally; `/content/songformer_hf` on Colab), runs single-pass `420 s / 420 s` inference at `24 kHz` capturing `function_logits` + `boundary_logits` + postprocessed `segments`, and provides explicit `offload_to_cpu()` + `is_songformer_available()`.
- Resumable batch CLI `python -m liquid_mania.v4.dataset.build_structure_cache` extracts all `9,757` unique songs on Blackwell G4 (`~1.5–2.5 hours`), saved to `/content/data/structure_v4_3` and backed up to Google Drive.

---

### 2.3 Pillar C — Model v4.3: Encoder Macro-Structure, Hierarchical Prefix, Decoder Section Channel & Audio-SSM Fusion (`liquid-v4-model`)

1. **Stage-2 Unconditional Bi-Liquid Encoder (`frontend_version = "v4.3"`)**:
   - `ACOUSTIC_DIM_D0_V43 = 232` (`220` v4.2 perceptual + `12` macro-structure) → `D_u = 240`.
   - `ACOUSTIC_DIM_D1_V43 = 366` (`354` v4.2 perceptual + `12` macro-structure) → `D_u = 374`.
   - The 12-dim macro-structure channels are computed **dynamically** per batch from `StructureFeatures` (reusing existing v4.2 Stage-1 cochlear caches without rebuild!) with training dropout **`p_struct_drop = 0.15`**.
   - Encoder remains **100% UNCONDITIONAL** (zero style, difficulty, or section-style inputs → CFG still runs Encoder 1×!).

2. **Stage-3 Hierarchical Prefix Conditioning (`prefix_cond.py`)**:
   - Replaces flat `style:<11 tags>` tokens with clean structured tokens:
     - `major:stream`, `major:chordstream`, `major:jacks`
     - `sub:rolls`, `sub:minitrills`, `sub:jumpstream`, `sub:handstream`, `sub:jumptrill`, `sub:chordjacks`, `sub:minijacks`, `sub:longjacks`
     - `style:tech`, `style:unk`
   - **Hierarchical Training Dropout** (strictly aligned with user selection rules — NEVER emits an orphan `sub:` without its `major:`!):
     - `p_style_drop_all = 0.15` → `[style:unk]` (supports `Auto`)
     - Else if `tech` is present, with `p_tech_only = 0.20` → `[style:tech]` (supports standalone `Tech`!)
     - Else keep `major:<m>`, independently drop `sub:<s>` with `p_sub_drop = 0.35` (supports `Major-only`!), and independently drop `style:tech` with `p_tech_drop = 0.30`.
   - **CFG Support**: Retains clean optional `cfg_scale >= 1.0` against `[style:unk]` (default `1.0–1.5`, with **zero mandatory negative tags** — optional `negative_style_major` / `negative_style_tech` still supported at the low-level math API if desired, but never required for mature v4.3!).

3. **Stage-4 Decoder Per-Section Target Style Channel (`liquid_decoder.py` & `liquid_v4_net.py`)**:
   - At each autoregressive step $i$ (timestamp $t_i$), resolve the active SongFormer section's target style `(sec_mode, sec_major, sec_subtype, sec_tech)`:
     - `sec_mode == "auto"` → `<SEC_AUTO>` embedding (neutral default!)
     - `sec_mode == "rest"` → `<SEC_REST>` embedding (explicit 休息段!)
     - `sec_mode == "style"` → sum of learned embeddings for `sec_major` + optional `sec_subtype` + optional `sec_tech` (reusing a compact 14-entry `nn.Embedding(14, d_model)` projected into the Decoder input before Layer-1, `< 6K` params, **zero measurable inference latency overhead**!).
   - **Per-Section Training Dropout**:
     - `35%` of entire songs: ALL sections set to `<SEC_AUTO>` (forces global-only 1-click Auto mode to perform optimally!).
     - On remaining `65%` of songs: independently drop `50%` of individual sections (including `50%` of `rest` sections!) to `<SEC_AUTO>`, and on kept non-rest sections apply the same hierarchical `p_sub_drop=0.30 / p_tech_drop=0.30`.
   - **Inference Behavior**:
     - Default 1-click generation: all sections = `<SEC_AUTO>` (automatic SongFormer-guided section arrangement!).
     - Pro-mapper Section Director: user overrides any section on the Studio timeline to `rest` or any `{major, subtype, tech}` → Decoder obeys section-by-section in real time!

4. **Structure-Enhanced `Audio-SSM` (`audio_ssm.py`, EDM Drop-Safe OR-Fusion)**:
   - Optional `structure: StructureFeatures | None = None`:
     - Snap SongFormer boundary peaks within `±1 bar` (`±1.5 s`) onto the strongest local 4/4 barline / Audio-SSM checkerboard novelty peak.
     - Fuse via strict **`max()` OR-fusion** (`novelty[bar] = max(novelty_ssm[b], 2.2 * sf_boundary_peak[b])`) so even if SongFormer misses an EDM drop, Audio-SSM's spectral novelty still fires identically to v4.2!
     - Weight candidate `matched_prior_bar` similarity by 8-class section cosine similarity `0.75 + 0.25 * cos(p_b, p_b')` so Chorus-2 preferentially recalls Chorus-1 and Verse-2 recalls Verse-1.

---

### 2.4 Pillar D — Structure-Aware `CraftCriticV4` v4.3, Section-Aware `r_style` + `r_struct` GRPO & Clean-Slate Retrain (`eval-and-grpo`)

1. **New Layer-A Diagnostics (`diagnostics.py`)**:
   - `fast_minijack_ratio`: fraction of consecutive row transitions sharing a lane with `dt <= min(115.0, max(75.0, 0.38 * primary_bl_ms))`.
   - `longjack_run_ratio`: fraction of notes participating in musical 3–6 hit single-lane runs with `95 ms < dt <= 185 ms` (legitimate non-vibro longjacks!).
   - `structure_boundary_alignment`: normalized step contrast across SongFormer section boundaries vs non-boundary barlines (`0.5` when `structure is None`).
   - `rest_section_compliance`: checks that explicit `sec_mode == "rest"` sections stay sparse (`<= 35%` of active climax density; `1.0` when no explicit rest sections).
2. **`CraftCriticV4` v4.3 (`in_channels=34`, `global_align_dim=35`, 13 Corruption Families)**:
   - `+9` 100 Hz input channels (`25 -> 34`): 8-class `section_probs` + `boundary_prob` (`0.0` if absent).
   - `+3` global alignment scalars (`32 -> 35`): `fast_minijack_ratio`, `structure_boundary_alignment`, `section_density_contrast_sf`.
   - **+2 New Corruption Families (`11 -> 13`)**:
     - `12. boundary_lag_smear`: shifts section climax density transition 2–4 bars off true SongFormer section boundaries.
     - `13. style_minijack_collapse`: strips rapid `<= 115 ms` minijacks on `minijacks`-labeled charts into lane-alternating 1K stream.
   - **Mandatory Real-Chart Validation Gate v4.3** (`>= 95%` pairwise win-rate across ALL 13 families on real `val`, `< 5%` FP vetoes) BEFORE unlocking GRPO!
3. **GRPO v4.3 Composite Reward (`reward_version = "v4.3"`, evaluated at `cfg=1.0, neg=()`)**:
   - Keeps all 5 v4.2 hard vetoes (`active_hole`, `stub_ln`, `mechanical_loop`, `fast_vibro`, `drumless_4k`; note `fast_vibro` strictly polices `<= 75 ms` vibro spam and `> p99_95` ultra-fast walls, while allowing musical `> 95 ms` `longjacks`!).
   - **Section-Aware Native `r_style ∈ [0, 1]`** (scored over acoustically verified active/climax windows gated by **Demucs `drums_rms > -16 dBFS` & `mix_rms > -14 dBFS`** — NEVER blindly trusting SongFormer `"chorus"` vs `"inst"` text labels on EDM drops!):
     - `major == "stream"` (`rolls / minitrills`): rewards low `consec_jack_ratio <= 0.15`, high `chord_1k_ratio >= 0.72`.
     - `major == "chordstream"` (`jumpstream / handstream / jumptrill`): rewards balanced `chord_2k+3k` density with low-moderate jack ratio `<= 0.28` (`jumpstream` favors 2K, `handstream` favors 2K/3K).
     - `major == "jacks"`:
       - `chordjacks` (or major-only `jacks`): rewards `consec_jack_ratio >= 0.38` & `chord_1k_ratio <= 0.45`.
       - `minijacks`: rewards `fast_minijack_ratio >= train_mj_p25` & `minijack_spacing_ok >= 0.45`.
       - `longjacks`: rewards `longjack_run_ratio >= train_lj_p25` with zero `fast_vibro` veto.
     - `rest_section_compliance`: smoothly penalizes blasting dense chords inside explicit `<SEC_REST>` sections.
   - **Macro-Structure Alignment `r_struct ∈ [0, 1]`**: combines `structure_boundary_alignment` (strictly weighted/filtered to **acoustic-corroborated barline-snapped boundaries** so SongFormer boundary jitter on EDM never penalizes dropping on the real acoustic beat!) + `section_consistency`.
   - **Composite Assembly**:
     $$r_{\text{quality,v43}} = 0.65 \cdot r_{\text{craft}} + 0.10 \cdot r_{\text{energy}} + 0.17 \cdot r_{\text{style}} + 0.08 \cdot r_{\text{struct}}$$
     $$r_{\text{env,v43}} = \text{min\_soft}(r_{\text{quality,v43}},\; r_{\text{diff,v42}}) - \sum_{v} \text{veto}_v$$
4. **Clean-Slate Blackwell G4 Retrain Pipeline**:
   - **Step 0 (`G0`)**: MMA `--patterns-only` extraction + **100-chart human audit (70 random + 30 targeted)** → user approval.
   - **Step 1**: Offline SongFormer extraction across all `9,757` songs on G4 (`~1.5–2.5h`) + per-section MMA labeling (`~25 s`).
   - **Step 2**: Train `CraftCriticV4` v4.3 (13 families, `~12 min`) + **Real-Chart Validation Gate v4.3** (`~5 min`).
   - **Step 3**: **Clean-slate v4.3 SFT** (`configs/v4/train_v4_3_sft.yaml`, random init, `frontend_version="v4.3"`, `A3_D1`, `ACOUSTIC_DIM_D1_V43=366`, `p_struct_drop=0.15`, hierarchical style dropout + 50% `<SEC_AUTO>` dropout, `max_sunny_sr=10.5`, `20,000` steps, `warmup_steps=600`, `val_every=2000`, `eff_batch_size=32`, cosine LR `3e-4 -> 1e-5`, `bf16`, `torch.compile`, EMA `0.999` / `ema_warmup_steps=500`, aligned with v4.0 clean-slate convergence budget).
   - **Step 4**: **Gate-verified v4.3 GRPO** (`configs/v4/train_v4_3_grpo.yaml`, `80` steps × `4` prompts × `4` rollouts = `1,280` full-song rollouts stratified across `stream / chordstream / jacks` + subtypes + `tech` + `<SEC_REST>`, `cfg=1.0, neg=()`, `beta_kl=0.05`, `reward_version="v4.3"`, `~55–65 min`).

---

### 2.5 Pillar E — Local RTX 4080 Studio (Hierarchical UI + Section Director) & Label-Aware Long-Mix (`studio-inference`)

1. **Clean v4.3 Studio API & UI (`schemas.py`, `service.py`, `index_v4.html`, `studio.js`)**:
   - Replace legacy flat `style_tags` / `negative_style_tags` payload with clean structured fields:
     - `style_major: Literal["stream", "chordstream", "jacks"] | None = None`
     - `style_subtype: Literal["rolls", "minitrills", "jumpstream", "handstream", "jumptrill", "chordjacks", "minijacks", "longjacks"] | None = None` *(validated strictly against `STYLE_SUBTYPES_BY_MAJOR[style_major]`)*
     - `style_tech: bool = False`
     - `section_overrides: list[SectionStyleOverride] = []` *(optional per-section `auto` / `rest` / `{major, subtype, tech}` anchored to SongFormer section index!)*
   - **Studio UI (zero negative-tag clutter!)**:
     - **Row 1 — 大类单选**：`Auto` | `Stream` | `Chordstream` | `Jacks`
     - **Row 2 — 子类可选**（仅选中大类时展开对应子类，可不选 = 仅大类）：
       - `Stream` → `None` | `Rolls` | `Minitrills`
       - `Chordstream` → `None` | `Jumpstream` | `Handstream` | `Jumptrill`
       - `Jacks` → `None` | `Chordjacks` | `Minijacks` | `Longjacks`
     - **Row 3 — 独立开关**：`Tech`（可单选，也可与上面任意组合）
     - **Waveform Section Timeline Ribbon & Section Director**：上传音频分析完成后，波形条上方直接渲染 SongFormer 乐段彩条（`Intro | Verse | Pre | Chorus | Bridge | Inst | Outro`）；点击任意乐段可弹出轻量面板，将其设为 `Auto`、`Rest（休息段）` 或单独指定该段键型！
   - **RTX 4080 Runtime Hygiene**:
     - SongFormer cached at `E:\liquid_mania_v4\cache\songformer`; runs once per uploaded audio (`~1.0 s`), offloaded to CPU before Demucs/Liquid (peak VRAM `< 3.0 GiB`), cached on `_CachedAudioEntry`; graceful fallback to `structure=None` if weights unavailable.
     - Gap healer (`_continue_premature_eos_if_needed`) & active-music `<SKIP_BREAK>` guard respect explicit `section_overrides == "rest"` and SongFormer `silence` spans (never overwriting user-designated rest sections!).
2. **Label-Aware Long-Mix (`long_mix.py`)**:
   - Prefer cutting at `outro→intro` / `chorus→verse` / `inst→verse` transitions (penalizing mid-buildup `pre-chorus→chorus` cuts); slice global `StructureFeatures` per chunk; auto-respect genuine `intro`/`outro`/`silence` breaks in `evaluate_segment_quality()`.

---

## 3. Commands

All local commands keep temp/cache strictly off `C:`:

```powershell
# 1. Pillar A — Extract MMA native rc_category + run 100-chart human audit (Gate G0: 70 random + 30 targeted!)
$env:PYTHONPATH="C:\Users\DDyc\.gemini\antigravity\scratch\liquid-mania\src"
$env:TEMP="E:\liquid_mania_v4\tmp"; $env:TMP="E:\liquid_mania_v4\tmp"
E:\liquid_mania_v4\_venv_cuda\Scripts\python.exe -m liquid_mania.v4.dataset.audit_v43_tags `
  --canonical-dir E:\liquid_mania_v4\canonical `
  --mma-dir E:\liquid_mania_v4\_deps\osumania_map_analyser `
  --random-n 70 --targeted-n 30 --seed 43 `
  --out-md E:\liquid_mania_v4\reports\v4_3_tag_audit_100.md `
  --out-json E:\liquid_mania_v4\reports\v4_3_tag_summary.json

# 2. Full v4 unit & AST isolation tests (CPU, zero C: writes)
$env:TEMP="E:\liquid_mania_v4\tmp\pytest-tmp"; $env:TMP="E:\liquid_mania_v4\tmp\pytest-tmp"
E:\liquid_mania_v4\_venv_cuda\Scripts\python.exe -m pytest `
  tests/v4/test_canonical_dataset.py `
  tests/v4/test_timing_engine.py `
  tests/v4/test_liquid_v4_model.py `
  tests/v4/test_eval_and_grpo.py `
  tests/v4/test_studio_inference.py `
  --basetemp=E:\liquid_mania_v4\tmp\pytest_v43 -q

# 3. Colab Blackwell G4 — Offline SongFormer structure extraction (9,757 songs) + per-section MMA labeling
python -m liquid_mania.v4.dataset.build_structure_cache `
  --canonical-dir /content/data/canonical `
  --webdataset-dir /content/data/webdataset `
  --songformer-dir /content/songformer_hf `
  --out-dir /content/data/structure_v4_3

# 4. Colab Blackwell G4 — Critic v4.3 -> Gate v4.3 -> Clean-Slate SFT v4.3 -> GRPO v4.3
python -m liquid_mania.v4.eval.train_critic --config configs/v4/critic_v4_3.yaml
python -m liquid_mania.v4.eval.validate_real_charts --reward-version v4.3 `
  --structure-dir /content/data/structure_v4_3 `
  --out-calibration /content/out_v43/calibration_v4_3.json `
  --out-gate-report /content/out_v43/eval_real_chart_gate_v4_3.json
python -m liquid_mania.v4.training.trainer_sft --config configs/v4/train_v4_3_sft.yaml
python -m liquid_mania.v4.training.trainer_grpo --config configs/v4/train_v4_3_grpo.yaml

# 5. Local RTX 4080 Studio launch (v4.3 + SongFormer)
E:\liquid_mania_v4\_venv_cuda\Scripts\python.exe -m liquid_mania.v4.inference.web_app `
  --checkpoint E:\liquid_mania_v4\checkpoints\v4_3_grpo_best.pt `
  --checkpoint-dir E:\liquid_mania_v4\checkpoints `
  --calibration E:\liquid_mania_v4\reports\calibration_v4_3.json `
  --songformer-dir E:\liquid_mania_v4\cache\songformer `
  --work-dir E:\liquid_mania_v4\tmp\studio `
  --torch-home E:\liquid_mania_v4\cache\torch `
  --device cuda --host 127.0.0.1 --port 7860
```

---

## 4. Project Structure & Touched Files

```text
spec/
  SPEC-v4_3-songformer-and-style.md         # This specification (living source of truth)
tools/mma_bridge/
  analyze_batch.mjs                         # Fast --patterns-only mode outputting rice-equiv rc_category + rc_important_clusters
src/liquid_mania/v4/
  structure.py                              # NEW: Pure-NumPy StructureSegment, StructureFeatures, 12d interpolation & npz I/O (zero ML imports)
  structure_songformer.py                   # NEW: Isolated optional ASLP-lab/SongFormer wrapper (8.333 Hz 8-class probs + boundary + CPU offload)
  audio_ssm.py                              # Optional structure=... boundary novelty fusion & functional-class-consistent matched_prior_bar
  dataset/
    schema.py                               # New hierarchical STYLE_MAJORS (3), STYLE_SUBTYPES_BY_MAJOR (8), SECTION_SPECIAL_MODES
    build_sidecar.py                        # MMA-anchored v4.3 global & per-section (including rest) tag derivation
    audit_v43_tags.py                       # NEW: 100-chart human audit report (70 random + 30 targeted, Gate G0)
    build_structure_cache.py                # NEW: Resumable G4 batch SongFormer extractor (9,757 songs) + per-section MMA tag builder
  model/
    cochlear_async.py                       # frontend_version="v4.3", ACOUSTIC_DIM_D0_V43=232, ACOUSTIC_DIM_D1_V43=366
    prefix_cond.py                          # Clean hierarchical PrefixVocab (major:*, sub:*, style:tech, style:unk) & hierarchical dropout
    liquid_decoder.py                       # Compact Decoder per-section style/rest embedding (14 entries: auto/rest/3 majors/8 subs/tech)
    liquid_v4_net.py                        # Dynamic 12d structure concat in Encoder + per-section style/rest channel in Decoder
  eval/
    schema.py                               # OfflineDiagnostics (+fast_minijack_ratio, +longjack_run_ratio, +structure_boundary_alignment, +rest_section_compliance)
    diagnostics.py                          # Compute new v4.3 style/structure/rest diagnostics
    critic.py                               # CraftCriticV4 v4.3 (in_channels=34, global_align_dim=35, 13 corruption families)
    grpo_reward.py                          # reward_version="v4.3": section-aware r_style (all 3 majors + 8 subs + rest) + r_struct
    validate_real_charts.py                 # Real-Chart Validation Gate v4.3 (13 corruption families)
  training/
    dataset.py                              # Load StructureFeatures + per-section tags, remap under varispeed/shift, p_struct_drop=0.15, 50% <SEC_AUTO>
    trainer_sft.py                          # Clean-slate v4.3 SFT with structure + hierarchical style + per-section channel
    trainer_grpo.py                         # Stratified hierarchical style + rest prompts at cfg=1.0, neg=()
  inference/
    schemas.py                              # Hierarchical style_major / style_subtype / style_tech / section_overrides; PreviewDataResponse.sections
    service.py                              # SongFormer 1x-per-song + CPU offload + fallback + rest-aware gap guard
    long_mix.py                             # Label-aware cuts, sliced StructureFeatures, section-aware quality gate
    static/index_v4.html & studio.js        # Clean cascading Major -> Subtype + Tech UI + SongFormer Section Timeline Ribbon & Section Director
configs/v4/
  critic_v4_3.yaml                          # NEW
  train_v4_3_sft.yaml                       # NEW
  train_v4_3_grpo.yaml                      # NEW
tests/v4/
  test_canonical_dataset.py                 # Hierarchical taxonomy validation, MMA mapping, 100-chart audit determinism
  test_liquid_v4_model.py                   # 12d StructureFeatures, hierarchical PrefixVocab dropout (zero orphan sub), Decoder section/rest channel, AST isolation
  test_eval_and_grpo.py                     # v4.3 diagnostics, r_style across 3 majors + 8 subs + rest, r_struct, 13-family Critic & Gate
  test_studio_inference.py                  # Hierarchical API validation, SongFormer offload & fallback, rest-section preservation, label-aware long_mix
```

---

## 5. Code Style & Contract Snippets

Follow existing `src/liquid_mania/v4/` conventions: `from __future__ import annotations`, frozen `@dataclass(frozen=True)` contracts, `float64` timestamps / `float32` features, strict AST isolation, and zero silent mutation.

### 5.1 Hierarchical Style Validation & Prefix Encoding (`prefix_cond.py`)

```python
@dataclass(frozen=True)
class StyleCondition:
    """Hierarchical MMA-native style selection (at most 1 major, optional matching subtype, independent tech)."""
    major: Literal["stream", "chordstream", "jacks"] | None = None
    subtype: str | None = None
    tech: bool = False

    def __post_init__(self) -> None:
        if self.major is not None and self.major not in STYLE_MAJORS:
            raise ValueError(f"Unknown style major {self.major!r}")
        if self.subtype is not None:
            if self.major is None:
                raise ValueError("style_subtype requires style_major to be set")
            if self.subtype not in STYLE_SUBTYPES_BY_MAJOR[self.major]:
                raise ValueError(
                    f"Subtype {self.subtype!r} is invalid for major {self.major!r}; "
                    f"expected one of {STYLE_SUBTYPES_BY_MAJOR[self.major]}"
                )

    def to_tokens(self) -> list[str]:
        toks: list[str] = []
        if self.major is not None:
            toks.append(f"major:{self.major}")
            if self.subtype is not None:
                toks.append(f"sub:{self.subtype}")
        if self.tech:
            toks.append("style:tech")
        return toks or [STYLE_UNK_TOKEN]
```

### 5.2 Per-Section Decoder Target Spec (`structure.py`)

```python
@dataclass(frozen=True)
class SectionStyleSpec:
    """Per-SongFormer-section Decoder target style ('auto', explicit 'rest', or hierarchical style)."""
    mode: Literal["auto", "rest", "style"] = "auto"
    style: StyleCondition = StyleCondition()
```

---

## 6. Testing Strategy

- **Unit Level (`pytest`, CPU `< 25 s` per module)**:
  1. **Hierarchical Taxonomy & Audit**: Verify illegal combinations (e.g. `major=None, subtype="minijacks"` or `major="stream", subtype="chordjacks"`) raise `ValidationError` / `ValueError`; standalone `tech=True` passes; `major`-only passes; `audit_v43_tags.py` deterministically produces `70 random + 30 targeted = 100` charts.
  2. **`StructureFeatures` & Zero-Neutrality**: Verify `evaluate_structure_at_events(None, ...)` returns exact zeros; `boundary_in_prox` / `boundary_out_prox` decay smoothly `exp(-db/4)`; `remap_time(rate, shift_ms)` stays beat-exact under varispeed; `npz` round-trips cleanly.
  3. **Model v4.3 & AST Isolation**: Verify `frontend_version="v4.3"` (`232/366` dims), hierarchical prefix dropout never emits orphan `sub:*` without `major:*`, Decoder per-section `<SEC_AUTO>` / `<SEC_REST>` / style conditioning passes gradient & generation checks, and zero forbidden/SongFormer imports exist in core modules.
  4. **v4.3 Critic, `r_style`, `r_struct`, Studio & Long-Mix**: Unit tests for all 13 Critic families, `r_style` across all 3 majors + 8 subtypes + `rest_section_compliance`, Studio SongFormer offload & missing-weight fallback, UI section timeline payload, and explicit `rest` section protection in gap healing.
- **Human Audit Gate (`G0`)**: User inspects 100 charts (`70 random + 30 targeted`) in `v4_3_tag_audit_100.md` before overwriting sidecars or starting training.
- **Out-of-Sample Gate (`G3`)**: Real-Chart Validation Gate v4.3 on real `val` (`>= 95%` win-rate across 13 families, `< 5%` FP vetoes).
- **Hardware E2E Verification (`G6`, `G7`)**: Local RTX 4080 live Studio test on `Camellia - Fastest Crash.mp3` with **zero negative tags** across all 3 majors + `jacks+minijacks+tech` + explicit `rest` section override, plus 1-hour `FASTFUSION` Long-Mix benchmark.

---

## 7. Boundaries

- **Always do**:
  - **Keep Colab Blackwell G4 (`runtimes/r-5eed3cf3-1356-4c7b-82be-e47e60cdac16`) alive** until explicitly released by user.
  - Stop after Pillar A (`Gate G0`) and present the **100-chart audit (70 random + 30 targeted)** to the user before proceeding to corpus training.
  - Run unit + AST isolation tests before every commit (`TEMP`/`TMP`/`--basetemp` strictly on `E:\liquid_mania_v4\tmp`).
- **Ask first**:
  - Changing the `3 major + 8 subtype + tech + section rest` taxonomy after `G0` approval.
  - Changing backbone size (`d_model=384, enc_layers=6, dec_layers=3`).
  - Releasing or changing the Colab Blackwell G4 runtime.
- **Never do**:
  - Start SFT/GRPO training before user approves `G0` (100-chart audit) AND `G3` (Real-Chart Gate v4.3) passes.
  - Import SongFormer / `transformers` / `muq` / `musicfm` inside `v4.model`, `v4.eval`, `v4.timing`, or `v4.audio_ssm`.
  - Re-introduce NPS conditioning/reward, touch `benchmark_holdout` during training/calibration, or write caches/temp files to `C:`.

---

## 8. Success Criteria (Testable Acceptance Gates)

| Gate | Target | How Verified |
| :--- | :--- | :--- |
| **G0. 100-Chart Human Tag Audit (HARD STOP)** | `70 random + 30 targeted` audit report shows crisp MMA-aligned `major / subtype / tech` across all tiers, AND **user explicitly approves before moving to Pillar B/training** | `v4_3_tag_audit_100.md` reviewed & approved by user |
| **G1. Clean Taxonomy & AST Isolation** | 100% of updated `tests/v4/` pass; zero orphan subtype tokens; zero forbidden/SongFormer imports in core modules | `pytest tests/v4/ -q` |
| **G2. Corpus Structure & Per-Section Cache Integrity** | `>= 99.5%` of `9,757` canonical songs extracted cleanly on G4 (`8.333 Hz` `section_probs` + `boundary_prob`, `< 200 MB`), and per-section MMA + `rest` labels built for all valid RC charts | `build_structure_cache` summary report on G4 |
| **G3. Real-Chart Validation Gate v4.3** | `>= 95%` pairwise win-rate across ALL **13** corruption families on real `val`; `< 5%` FP hard vetoes on human `val` charts | `eval_real_chart_gate_v4_3.json["gate_passed"] == True` |
| **G4. Clean-Slate v4.3 SFT Convergence** | `val_mae <= 0.48 ms`, improved `section_consistency`, `section_contrast`, and `structure_boundary_alignment` on `val_eval_48.yaml` | Colab SFT eval log |
| **G5. v4.3 GRPO Uplift & Stability** | `best_step > 0` strictly beating SFT-0 on `S_val` & `r_env` (`kl <= 0.02`, zero vibro/loop regressions, higher `r_style` + `r_struct`) | `v4_3_grpo_summary.json` |
| **G6. Zero-`neg` Native Hierarchical Style & Section Control** | On `Camellia - Fastest Crash.mp3` (`dan:gamma`, **zero negative tags**, single pass `rerolls=0`): (a) `jacks + minijacks + tech` hits **`7.0–8.0★` & `j80 >= 250`**; (b) `jacks + chordjacks` hits **`consec_jack >= 40%`**; (c) `stream` hits **`chord_1k >= 80%` & `j80 <= 20`**; (d) `chordstream + jumpstream` hits balanced 2K JS; (e) marking a section `rest` visibly drops density to `<= 35%` of climax without triggering false gap-healing! | Local RTX 4080 style & section control matrix test |
| **G7. Local RTX 4080 Studio & 1h Mix Budget** | Local Studio SongFormer adds `<= 2.0 s`/song, peak VRAM `< 3.0 GiB` with offload, graceful fallback works without weights, UI renders Section Timeline Ribbon + Section Director; 1h `FASTFUSION` mix shows clean boundary transitions & `<= 8` rerolls | Live Studio E2E + Long-Mix benchmark |

---

## 9. Out of Scope (Deferred to v4.4 / v5)

- **`v4-HB` (Full LN / Hybrid Release-Tech specialist)** — deferred until RC `v4.3` ships cleanly.
- **End-to-end fine-tuning of SongFormer weights** — frozen pretrained `ASLP-lab/SongFormer` is already `168×` realtime.
- **SongFormer-assisted 4/4 downbeat lock inside ArrowVortex** — optional future offline ablation only.
- **7K / non-4K keymodes** — out of scope for v4.x.

---

## 10. Resolved Decisions (All Approved by User)

1. **Clean-slate v4.3 retrain**: Merge MMA hierarchical style recalibration + SongFormer full-pipeline structure + Decoder section control + GRPO `r_style`/`r_struct` into one clean-slate retrain on Blackwell G4.
2. **Clean break on inference tags**: Replace legacy flat 11-tag system completely with **`Major (stream / chordstream / jacks)` + optional `Subtype (rolls, minitrills | jumpstream, handstream, jumptrill | chordjacks, minijacks, longjacks)` + independent `Tech`**; no backward compatibility for legacy v4.0/v4.1/v4.2 inference tags.
3. **Explicit `Rest` (休息段) in Decoder section channel**: Supported as a dedicated per-section control state (`auto` / `rest` / `{major, subtype, tech}`) alongside SongFormer's 12-dim Encoder macro-structure, with `50%` `<SEC_AUTO>` dropout so default 1-click Auto works seamlessly while Studio Section Director allows explicit `Rest` or per-section pattern overrides.
4. **Human Tag Audit Gate (`G0`)**: Hard stop after Pillar A with **100 charts (`70 uniform random + 30 targeted`)** reviewed and approved by user before proceeding to training.
5. **EDM SongFormer-Robustness Safeguards**: Approved — (a) secondary acoustic + human-density sub-split before `<SEC_REST>`/per-section MMA labeling, (b) `±1 bar` barline snapping + `max()` Audio-SSM OR-fusion, and (c) Demucs/RMS acoustic corroboration for climax `r_style` & boundary `r_struct` (never relying solely on SongFormer `"chorus"` vs `"inst"` text labels).
