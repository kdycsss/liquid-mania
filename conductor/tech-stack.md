# Technology Stack: Liquid-Mania v4

## Runtime & Environment Management

- **Language**: Python `>= 3.10` (local `.venv` runs Python `3.12.11`)
- **Package Manager**: `uv` (local `.venv` has no `pip.exe`; always install via `uv pip install --python .venv\Scripts\python.exe` with `UV_CACHE_DIR=E:\liquid_mania_v4\tmp\uv-cache` and `TEMP=TMP=E:\liquid_mania_v4\tmp\pip-tmp`)
- **Target Compute**:
  - Local Windows workstation: CPU + single consumer `<= 8 GB` GPU (`< 4.0 GB` VRAM inference SLA); persistent workspace storage on `E:\liquid_mania_v4\` (`~39.3 GB` free)
  - Cloud training / optional stereo Demucs: Google Colab Ultra (Linux, GPU) + Google Drive storage

## Core Dependencies by Wave

### Wave 1 — Data & Timing Foundation (`canonical-dataset`, `timing-engine`)
- **Core Python Libraries**: `numpy>=1.26.0,<3.0`, `scipy>=1.11`, `pyarrow>=15.0`, `pyyaml>=6.0`, `tqdm>=4.66.0`
- **Audio & Media CLI**: `ffmpeg` on `PATH` (canonical `48 kHz` mono `float32`, genuine `44.1 kHz` stereo `float32`, `112 kbps` stereo Opus, `64 kbps` mono Opus, Ogg Vorbis transcode); Python stdlib `wave` & `zipfile` (zero `soundfile` dependency)
- **External Read-Only Corpus & Analysis Tools (Staged on `E:\liquid_mania_v4\`)**:
  - `.NET 8` `LazerIndex.exe` (`tools/lazer_index/`, staged to `E:\liquid_mania_v4\_bin\LazerIndex.exe`, always invoked with `--temp-dir <scratch_dir>`)
  - `Node.js` MMA bridge (`tools/mma_bridge/analyze_batch.mjs` + `E:\liquid_mania_v4\_deps\osumania_map_analyser`)
- **Read-Only Legacy Reuse (Step-2 Sidecar & Wave-2 Eval Only)**: `src/liquid_mania/protocol/sunny_rebirth.py` (`analyze_sunny_rebirth(..., od=8.0)`) and `src/liquid_mania/protocol/pattern_taxonomy_v3.py` (`detect_vibro_4layer`)

### Wave 2 & Wave 3 — Evaluation, Audio-SSM & Liquid v4 Model (`eval-and-grpo`, `liquid-v4-model`)
- **Deep Learning**: `torch>=2.2.0` (`bf16` AMP on Ampere+, `fp32` parallel-associative `ContinuousLiquidScan`)
- **Optional Audio Separation (`D1` Gate Only)**: `demucs` (`4.1.0`, `htdemucs`, lazily imported strictly inside `separate_stereo_44k1_to_4stems_48k` / `separate_file_5ch_48k` with `TORCH_HOME`, `HF_HOME`, `HF_HUB_CACHE`, and `huggingface_hub.constants` redirected off `C:`)
- **Optional Official SR (`[eval]` extra)**: `rosu-pp-py>=3.0.0` (strictly optional, runtime-probed via `is_rosu_pp_available()`)

### Wave 4 — Local Studio Inference & WebUI (`studio-inference`)
- **Web Backend (`[web]` extra)**: `fastapi>=0.120.2`, `starlette>=0.49.1`, `pydantic>=2.6`, `uvicorn>=0.29`, `python-multipart>=0.0.9`; `ffprobe` on `PATH` (used on `.ogg` uploads to detect non-Vorbis codecs and lightweight priming-delay probing on `.mp3` uploads); CLI script entry `liquid-mania-v4-studio = "liquid_mania.v4.inference.web_app:main"`
- **Frontend**: Modular zero-CDN offline OLED Liquid Synthesizer Studio assets (`src/liquid_mania/v4/inference/static/{index_v4.html,studio.css,shader.js,playfield.js,studio.js}`)

### Testing & QA (`[dev]` extra)
- **Test Runner & HTTP Client**: `pytest>=8.0.0`, `httpx2>=2.0` (compatible with Starlette `1.10.0`; `httpx>=0.27` fallback on Starlette `0.49.x`)
- **Packaging**: `setuptools>=68.0` (`pyproject.toml` with `[tool.setuptools.package-data]` for `v4/inference/static/*`; `addopts = "--basetemp=.pytest_tmp"` removed in Wave 1 so tests never spill onto `C:`)

## Strict Import Isolation Boundaries

1. **All of `src/liquid_mania/v4/`**: ZERO `ncps` and ZERO `beat_this` imports (direct or transitive).
2. **`src/liquid_mania/v4/timing/`**: ZERO `torch`, `torchaudio`, `v4.dataset`, `liquid_mania.protocol`, or `liquid_mania.inference` imports (`0 MB` VRAM, pure CPU).
3. **Step-1 `src/liquid_mania/v4/dataset/{schema,osu_lossless,dedup,build_canonical}.py`**: ZERO `torch` or `liquid_mania.{data,protocol}` imports anywhere; `audio_loader.py` has zero module-level `torch`/`demucs` imports.
4. **`src/liquid_mania/v4/eval/` & `v4/audio_ssm.py`**: ZERO `v4.model` imports (strictly acyclic DAG).
5. **`src/liquid_mania/v4/inference/`**: ZERO `liquid_mania.inference` imports.
