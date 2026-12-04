# Product Definition: Liquid-Mania v4

## Project Vision

**Liquid-Mania v4** rebuilds the end-to-end 4K osu!mania beatmap generation stack from first principles around **genuine non-uniform continuous-time Liquid Neural Networks (`ContinuousLiquidScan`)**. Rather than baking lossy `100 Hz` STFT tensors or 10 ms output quantization grids, v4 establishes a lossless raw-audio and exact `float64` `.osu` v14 dataset layer (`canonical-dataset`), a pure-CPU ArrowVortex-grade constant-BPM/downbeat/offset tracker and multi-redline `BeatGrid` (`timing-engine`), an empirically validated anti-reward-hacking evaluation and GRPO suite (`eval-and-grpo`), a Rice-dominant specialist generator (`liquid-v4-model`, `v4-RC`), and a local single-operator Studio WebUI (`studio-inference`).

The project's north-star benchmark is **high-difficulty 4K Tech musicality** and **Keysound-Only Song Recognizability** ("if you mute the song and listen only to keysounds, you can still recognize the track").

## Target Users

1. **4K osu!mania Players & Human Mappers**: Generate playable, stylistically faithful 4K drafts (`PURE_RC` or clean `DECO_LN`), audition keysounds blindly in-browser via HTTP Range-seekable WAV previews, and export `.osz` packages playable in both `osu!stable` and `osu!lazer`.
2. **Solo ML / Audio Systems Developer**: Train and run controlled Phase-1 ablations (`A1/A2/A3` + `D0/D1`) on Google Colab Ultra while keeping local Windows `8 GB` consumer GPU inference (`< 4.0 GB` VRAM, `< 15 s` `D0`) and local `E:\liquid_mania_v4\` storage clean and reproducible.

## Core Modules & Build Order (Acyclic DAG)

| Wave | Module ID | Authoritative Spec | Responsibility |
| :--- | :--- | :--- | :--- |
| **Wave 1** | `canonical-dataset` | `spec/SPEC-canonical-dataset.md` | Model-agnostic lossless raw audio + `float64` `.osu` v14 Parquet store, Step-1 rate-clone collapse, audio-free Sidecar v4, and portable stereo Opus / conditional Demucs WebDataset shards. |
| **Wave 1** | `timing-engine` | `spec/SPEC-timing-engine.md` | Pure-CPU ArrowVortex constant-BPM/downbeat/offset tracker, non-circular variable-BPM drift warning, and exact `float64` multi-redline `BeatGrid` (zero `beat_this` / `torch`). |
| **Wave 2** | `eval-and-grpo` | `spec/SPEC-eval-and-grpo.md` | Shared `v4/audio_ssm.py`, decoupled Layer-A offline diagnostics & Keysound WAV renderer, Wave-2 `audio_sidecar_v4.parquet`, self-contained `CraftCriticV4`, and mandatory Real-Chart Validation Gate on `F:\osufile`. |
| **Wave 3** | `liquid-v4-model` | `spec/SPEC-liquid-v4-model.md` | Asynchronous event-triggered cochlear frontend, unconditional `ContinuousLiquidScan` encoder, Audio-SSM recall & `z_layer` `v4-RC` decoder, Phase-1 ablations, pure 3-Loss SFT, and optional Phase-5 GRPO. |
| **Wave 4** | `studio-inference` | `spec/SPEC-studio-inference.md` | Local single-GPU FastAPI inference service & zero-CDN single-page Studio WebUI with truthful post-generation metrics and blind Keysound audition. |

## Permanent Cuts & Deferred Scope

- **Permanently Cut**: Scroll Velocity (SV) visual gimmicks; `beat_this` timing detector; `ncps` inside `src/liquid_mania/v4/`; NPS as an input difficulty target or primary optimization reward (difficulty uses **Dan Tier** or **Sunny SR** only).
- **Legacy Isolation**: All v4 code lives under `src/liquid_mania/v4/`, configs under `configs/v4/`, and tests under `tests/v4/`. Legacy v3 code remains untouched and runnable; shared pure helpers (e.g., `sunny_rebirth.py`, `pattern_taxonomy_v3.py`) are imported read-only where explicitly allowed by spec.
- **Deferred**: `v4-HB` (Hybrid / Full LN specialist) and automatic multi-redline `variable_bpm.py` (v4.1); non-4K keymodes such as 7K (v4.2+).
