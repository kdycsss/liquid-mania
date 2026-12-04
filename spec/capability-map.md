# Capability Map: Liquid-Mania v4

> **Status**: Proposed (Phase 0 / Phase 1 Spec Suite — awaiting user approval & optional `/egm-review`)  
> **Project Root**: `C:\Users\DDyc\.gemini\antigravity\scratch\liquid-mania`  
> **Raw Corpus Root (Read-Only)**: `F:\osufile` (`osu!lazer` store: `18,904` raw 4K charts, `70,752` blobs, `80.09 GB`, plus standalone packs in `F:\osufile\exports\`)

---

## 1. Confirmed Architectural Vision & Non-Goals

Liquid-Mania v4 rebuilds the 4K osu!mania generation stack from first principles around **genuine non-uniform continuous-time Liquid Neural Networks (`ContinuousLiquidScan`)**:

1. **Adaptive continuous-time stream (validated against a matched-budget uniform control)**: Raw 48 kHz waveforms are converted into an **Asynchronous Event-Triggered Cochlear Stream** $\{(t_k, u_k)\}_{k=0}^{L-1}$ with exact floating-point timestamps $t_k \in \mathbb{R}$ and genuinely non-uniform $\Delta t_k = t_k - t_{k-1} \in \mathbb{R}^+$, natively driving `fp32` parallel-associative `ContinuousLiquidScan` dynamics across the full song without 16-second hard window cuts or 10ms output quantization grids (tested fairly against a matched-budget `100 Hz` uniform control `A3` in Phase-1 ablations).
2. **Model-agnostic lossless data foundation**: Build the raw waveform + exact float-ms/Hitsound event dataset **once**; any future frontend, trigger threshold, or LNN architecture change reuses it with **zero** dataset rebuilds.
3. **RC / HB specialist separation (Zero Stub-LN Guarantee)**: v4 ships **`v4-RC` (Rice-dominant specialist)** first—covering both `PURE_RC` (`0 LN`) and clean decorative musical sustains (`DECO_LN`: strictly `>= 1.0 beat` sustained-instrument holds with clean rice separation, never random `< 1 beat` stub LNs stuffed into streams)—with high-difficulty **Tech** musicality as the north-star benchmark. `v4-HB` (dense Hybrid / Full LN / release-tech) reuses the exact same dataset and unconditional pretrained continuous auditory backbone in v4.1.
4. **Sectional form & layer consistency by construction**: Wave-2 trigger-independent Audio Self-Similarity (SSM) cross-section recall + native novelty-gated slow-beat `z_layer` subspace + chord-level `.osu` Hitsound/Volume co-prediction (masked to `has_nontrivial_hitsounds`) support coherent phrasing and "Keysound-only song recognizability".
5. **Ablation-first & empirically validated evaluation**: Demucs 4-stem waveforms and asynchronous trigger strategies are decided by controlled Phase-1 ablations; `eval-and-grpo` MUST pass a **Real Human Chart Validation Gate** on `F:\osufile` charts before ever guiding GRPO training.

### Permanent Cuts & Deferred Scope

| Item | Disposition | Rationale |
| :--- | :--- | :--- |
| **SV (Scroll Velocity / visual gimmicks)** | **Permanently cut** | Dilutes model capacity and confounds 4K musicality. |
| **`beat_this` timing detector** | **Permanently cut** | Chronic BPM/offset failures on high-BPM electronic/BMS tracks. |
| **NPS as input condition or primary reward** | **Permanently cut** | Heavily confounded by pattern type (Tech/Jack/Stream); only Dan tier or Sunny SR serves as difficulty input. |
| **`v4-HB` (Hybrid / Full LN specialist)** | **Deferred to v4.1** | Data schema retains full LN (`t_end_ms`) fields; trained separately in v4.1 so RC and LN never cross-contaminate. |
| **Non-4K keymodes (e.g., 7K)** | **Deferred to v4.2+** | v4 focuses 100% on 4K craft. |

---

## 2. Module Capability Map (Strictly Acyclic DAG)

| Module ID | Responsibility | Depends On | Spec File | Independent Verification Gate |
| :--- | :--- | :--- | :--- | :--- |
| `canonical-dataset` | Model-agnostic lossless raw audio store (deduplicated by `audio_sha256` with Step-1 rate-clone collapse), exact float-ms + Hitsound/Volume Parquet event store, recoverable Dan/Tech single-song curation, independent Sidecar 4K style tags, and optional raw-waveform Demucs cache. | — | [SPEC-canonical-dataset.md](file:///C:/Users/DDyc/.gemini/antigravity/scratch/liquid-mania/spec/SPEC-canonical-dataset.md) | 100% round-trip `.osu` fidelity, zero train/benchmark `audio_sha256` leakage, zero writes to `C:` drive, zero mutations to `F:\osufile`. |
| `timing-engine` | Non-causal ArrowVortex constant-BPM + downbeat/offset detector + rational-aware variable-BPM drift warning + exact `float64` multi-redline `BeatGrid`; zero `beat_this` inside `v4/`. | — | [SPEC-timing-engine.md](file:///C:/Users/DDyc/.gemini/antigravity/scratch/liquid-mania/spec/SPEC-timing-engine.md) | `>= 92%` exact BPM (`±0.15 BPM`) / `>= 96%` octave-aligned and `<= 5 ms` median full-song phase error on 50-song `val` benchmark (plus `Fastest Crash`). |
| `eval-and-grpo` | Wave-2 trigger-independent `v4/audio_ssm.py` + strictly decoupled Offline Diagnostic Suite (Keysound-only `.wav`, musicality & 度受行人 craft health report — never enters training gradients) + On-Demand Streamlined GRPO v4 Reward (`CraftCriticV4` + Sunny SR + 3 hard vetoes + KL). | `canonical-dataset`, `timing-engine` | [SPEC-eval-and-grpo.md](file:///C:/Users/DDyc/.gemini/antigravity/scratch/liquid-mania/spec/SPEC-eval-and-grpo.md) | **Mandatory Real-Chart Validation Gate**: ≥95% pairwise win-rate of real `F:\osufile` human Dan/Tech charts over v3 failures & every synthetic corruption, with <5% false-positive hard vetoes on genuine human Tech charts. |
| `liquid-v4-model` | Asynchronous Event-Triggered Cochlear Frontend, Unconditional Multi-Timescale `ContinuousLiquidScan` Encoder, Audio-SSM Recall & Native `z_layer` Decoder (`v4-RC`), Prefix-Token + UNK-Dropout CFG conditioning, Phase-1 Controlled Ablations (`A1/A2/A3` + `D0/D1` gate), pure 3-Loss native SFT (+ optional Phase-5 on-demand GRPO v4). | `canonical-dataset`, `timing-engine`, `eval-and-grpo` | [SPEC-liquid-v4-model.md](file:///C:/Users/DDyc/.gemini/antigravity/scratch/liquid-mania/spec/SPEC-liquid-v4-model.md) | Phase-1 ablation winner selected strictly on `val` (`benchmark_holdout` sealed); full `v4-RC` passes blind Keysound-only test + all offline diagnostic gates on `Fastest Crash ~ Gamma ~` & held-out Tech/Dan set. |
| `studio-inference` | Local consumer-GPU inference service + redesigned WebUI: single difficulty target (Dan or Sunny SR, no NPS input), UNK-safe primary flavor + negative tags + CFG, `PURE_RICE` vs `DECO_LN_ONLY` toggle, post-generation measured Sunny SR / optional osu!mania SR / diagnostics display. | `canonical-dataset`, `timing-engine`, `eval-and-grpo`, `liquid-v4-model` | [SPEC-studio-inference.md](file:///C:/Users/DDyc/.gemini/antigravity/scratch/liquid-mania/spec/SPEC-studio-inference.md) | End-to-end generation on local 8GB consumer GPU (<4GB VRAM, <15s `D0`), 0 stub LNs (`<1 beat`) in `v4-RC` & 0 LNs in `PURE_RICE` mode, API schema & UI contract tests green. |

---

## 3. Build & Verification Order

```mermaid
flowchart LR
    A["canonical-dataset"] --> C["eval-and-grpo"]
    B["timing-engine"] --> C
    A --> D["liquid-v4-model"]
    B --> D
    C --> D
    A --> E["studio-inference"]
    B --> E
    C --> E
    D --> E
```

1. **Wave 1 (Parallel)**: `canonical-dataset` + `timing-engine`
2. **Wave 2**: `eval-and-grpo` → **HARD GATE: Real Human Chart Validation on `F:\osufile`**
3. **Wave 3**: `liquid-v4-model` Phase-1 Controlled Ablations (`A1/A2/A3` + `D0/D1` 2-way gate on `val`) → Full `v4-RC` 3-Loss SFT *(→ optional Phase-5 on-demand GRPO v4 only if SFT diagnostics prove stubborn defects)*
4. **Wave 4**: `studio-inference` (Local GPU + WebUI v4)
5. **Wave 5 (v4.1, Deferred)**: `v4-HB` specialist reusing `canonical-dataset` + pretrained continuous auditory encoder

---

## 4. Cross-Module Namespace & Legacy Isolation

- All v4 code lives under **`src/liquid_mania/v4/`** (`dataset/`, `timing/`, `eval/`, `model/`, `training/`, `inference/`) with configs under **`configs/v4/`** and tests under **`tests/v4/`**.
- Existing v3 code (`src/liquid_mania/{data,model,protocol,training,inference}/`) remains untouched and runnable during v4 bring-up; shared pure utilities (e.g., `sunny_rebirth.py` Sunny SR calculator) may be imported read-only without breaking v3 tests.
- **Disk Hygiene Constraint (Critical)**: `C:` has `<1 GB` free. All local dataset outputs, caches, and temp artifacts MUST target **`E:\liquid_mania_v4\`** (`39.3 GB` free) or configurable `--out-dir` on non-`C:` volumes, and cloud training artifacts live on Google Drive (`lebornj96@gmail.com`).
