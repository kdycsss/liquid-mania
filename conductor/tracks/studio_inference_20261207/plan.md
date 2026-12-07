# Implementation Plan: Wave 4 — Studio Inference & WebUI (`studio_inference_20261207`)

> **Methodology**: Strict TDD (Red → Green → Refactor) per [`conductor/workflow.md`](../../workflow.md).  
> **Authoritative Spec**: [`./spec.md`](./spec.md) & [`spec/SPEC-studio-inference.md`](../../../spec/SPEC-studio-inference.md)  
> **CPU Unit & API Test Command**: `$env:TEMP = $env:TMP = "E:\liquid_mania_v4\tmp\pytest-tmp"; New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null; .\.venv\Scripts\python.exe -m pytest --basetemp=E:\liquid_mania_v4\tmp\pytest tests/v4/test_studio_inference.py -q`  
> **RTX 4080 CUDA SLA Command**: `$env:TEMP = $env:TMP = "E:\liquid_mania_v4\tmp\pytest-tmp"; E:\liquid_mania_v4\_venv_cuda\Scripts\python.exe -m pytest --basetemp=E:\liquid_mania_v4\tmp\pytest tests/v4/test_studio_inference.py -k cuda -q`  
> **Functional Commit SHA**: `a21a725` (`feat(studio): implement Wave-4 v4.1 inference backend, 60fps 4K WebUI & TDD suite`)

---

## Phase 1: Tech Stack Sync, Packaging Metadata & Typed Pydantic v2 API Contracts (`schemas.py`)

- [x] Task: Synchronize `conductor/tech-stack.md` and `pyproject.toml` before implementation (`a21a725`)
  - [x] Update `conductor/tech-stack.md` Wave-4 section to document modular offline `/static/*` assets (`index_v4.html`, `studio.css`, `shader.js`, `playfield.js`, `studio.js`) and `liquid-mania-v4-studio` CLI script entry
  - [x] Update `pyproject.toml`: add `[project.optional-dependencies] web = ["fastapi>=0.120.2", "starlette>=0.49.1", "uvicorn>=0.29", "python-multipart>=0.0.9", "pydantic>=2.6"]`, add `"httpx2>=2.0"` to `dev`, add `liquid-mania-v4-studio = "liquid_mania.v4.inference.web_app:main"` under `[project.scripts]`, and configure `[tool.setuptools.package-data]` `liquid_mania = ["v4/inference/static/*"]`
- [x] Task: Implement `src/liquid_mania/v4/inference/__init__.py` and `src/liquid_mania/v4/inference/schemas.py` via TDD (`a21a725`)
  - [x] Red: Write failing Test Group 1 in `tests/v4/test_studio_inference.py` covering `extra="forbid"` rejecting `"nps"`, mutually exclusive `DanTarget | SunnySrTarget` discriminator, dynamic `Literal.__getitem__(DAN_TIERS/STYLE_TAGS)` parity, duplicate/overlapping style tag rejection, `UUID4` validation (`"-" * 36` rejected), `Idempotency-Key` validation, internal `\r\n` sanitization in `title`/`artist` (`"A\r\nB" -> "A B"`, `"  \r\n  " -> None`), `ModelSwitchRequest`, `OsuTimingImportResponse`, `PreviewDataResponse`, closed `ErrorCode` enum, `EvalSummary`, `PostGenerationMetrics`, `JobRecord`, and `JobListResponse`
  - [x] Green: Implement `src/liquid_mania/v4/inference/schemas.py` and initial `src/liquid_mania/v4/inference/__init__.py`
  - [x] Refactor & verify Group 1 tests pass under `.venv` (`100.0%` coverage on `schemas.py` & `__init__.py`) with zero forbidden imports (`a21a725`, Git Note attached)
- [x] Task: Phase Verification & Checkpoint (`a21a725`)

---

## Phase 2: Single-GPU Inference Engine, `D1` VRAM Offload, Checkpoint Hot-Switch, `.osu` Import & Eager Packaging (`service.py`)

- [x] Task: Implement `src/liquid_mania/v4/inference/service.py` via TDD (`a21a725`)
  - [x] Red: Write failing engine unit tests in `tests/v4/test_studio_inference.py` covering:
    - `configure_runtime_dirs(work_dir, torch_home)` creating `<work_dir>/tmp` & `torch_home` and redirecting `TMP`/`TEMP`/`tempfile.tempdir`/`TORCH_HOME`/`HF_HOME`/`HF_HUB_CACHE`/`huggingface_hub.constants` (zero env mutation in `V4InferenceEngine.__init__`)
    - `build_generation_request()` mapping `style_tags=[] -> ()` (`[style:unk]`) and `SunnySrTarget(value=7.63) -> "sunny:7.75"`
    - `analyze_timing()` audio validation (`10–360 s`, case-insensitive `.MP3/.OGG/.WAV/.FLAC`, `.ogg` `ffprobe` codec check, `.mp3` priming delay probe, cached timing reuse vs override re-run forwarding `(bpm_min, bpm_max)` + read-through decode on RAM miss)
    - `import_osu_timing()` parsing `.osu` redlines via `osu_lossless` + comparing phase against `.mp3` ArrowVortex PCM alignment to surface transparent `mp3_delay_warning` & `suggested_aligned_offset_ms` (zero silent mutation)
    - `D1` 4-stem `htdemucs` lifecycle: `is_demucs_available()` fail-fast `RuntimeError`, `try/finally` CPU offload + 2-song `float16` 4-stem LRU hit/miss, fail-fast restore-OOM recovery (`model.to("cpu")` + Job #2 post-separation reconcile), and 1D `mix_waveform = waveform[0]` slicing before ALL mono consumers (`extract_shared_100hz_features`, `compute_audio_ssm`, `compute_offline_diagnostics`, `render_keysound_wav`, preview waveform peaks)
    - Safe local checkpoint hot-switch (`--checkpoint-dir` flat basename whitelist, path-traversal rejection, `503 SERVICE_BUSY` while any job is `QUEUED`/`RUNNING`, clean unload + `gc.collect()` + `empty_cache()` + reload + `D1` verification)
    - `V4GeneratedChart -> LosslessOsuChart` & `EvalChart` adapters (integer-ms `[HitObjects]`, exact `float64` `[TimingPoints]`, `OD=8.0`, zero green SV, Windows-safe filename sanitization & `"chart.osz"` ASCII fallback, `.flac` & non-Vorbis `.ogg` `libvorbis` transcode cached at `uploads/<audio_token>/audio_vorbis.ogg`, strict export invariant rejections deleting partial artifacts)
    - Eager atomic packaging of `.osz`, `keysound_only.wav`, `stereo_ab.wav`, and `preview_data.json` (640-bin waveform peaks, 160-bin NPS heatmap, redlines, note tuples), `CalibrationConfig` validation (`layer_a_quantiles` check & `eval_badges` deterministic mapping), Two-Tier eviction (Tier-1 per-job LRU preserving parent upload, Tier-2 idle-session LRU, `_deferred_deletes` `WinError 32` immunity), and idempotent `_ArtifactLease` pinning
  - [x] Green: Implement `src/liquid_mania/v4/inference/service.py` and wire exports in `src/liquid_mania/v4/inference/__init__.py`
  - [x] Refactor & verify all Phase 1–2 tests pass under `.venv` (`86.8%` coverage on `service.py`, `100.0%` on `schemas.py`; `a21a725`)
- [x] Task: Phase Verification & Checkpoint (`a21a725`)

---

## Phase 3: Pure-ASGI FastAPI App, Localhost Security Guards, Range Streaming & CLI (`web_app.py`)

- [x] Task: Implement `src/liquid_mania/v4/inference/web_app.py` via TDD (`a21a725`)
  - [x] Red: Write failing API, ASGI security, streaming & AST isolation tests in `tests/v4/test_studio_inference.py` covering:
    - Pure-ASGI `HostOriginMiddleware` outside `BodyLimitMiddleware` (`403 FORBIDDEN` on missing/duplicate/non-localhost `Host` across `GET`/`POST`, IPv6 `::1`/`[::1]` canonicalization, `Origin: null`, malformed `Origin`, cross-port `Origin`; `400 BAD_REQUEST` on malformed `Content-Length`; `413 PAYLOAD_TOO_LARGE` via `_BodyTooLarge(StarletteHTTPException)` on `> 51 MB` body & `> 50 MB` file cap & `> 2 MB` `.osu` cap with zero `C:` spill)
    - Sanitized global handlers (`422 VALIDATION_ERROR` serializing Pydantic `@model_validator` `ValueError` cleanly without HTTP `500`, pinned `StarletteHTTPException` code mapping, redacted `500 INTERNAL_ERROR` with zero tracebacks)
    - Strict `POST /api/v4/jobs` check order (`422` → `503 MODEL_NOT_LOADED` → `Idempotency-Key` `409`/`200`/`422` → `404` → `503 SERVICE_BUSY` → `202`), queue cap `active_count >= max_queued + 1`, `shutdown()` lock release (zero ABBA deadlock), `GET /api/v4/jobs` `created_at DESC` pagination
    - All endpoints: `GET /api/v4/info`, `POST /api/v4/model/switch`, `POST /api/v4/timing/analyze`, `POST /api/v4/timing/import-osu`, `GET /api/v4/jobs/{job_id}`, `GET /api/v4/jobs/{job_id}/osz` (RFC 5987 `Content-Disposition`), `GET /api/v4/jobs/{job_id}/keysound-preview` (`206 Partial Content` / `416`), `GET /api/v4/jobs/{job_id}/preview-data` (`409` before ready, JSON payload + `_PinnedFileResponse` lease release), and allowlisted `GET /static/{asset}` (path traversal -> `404`, `nosniff`)
    - Static AST test asserting zero `liquid_mania.inference`, `ncps`, `beat_this`, or `torchaudio` imports across `src/liquid_mania/v4/inference/`
  - [x] Green: Implement `src/liquid_mania/v4/inference/web_app.py` (`create_app`, pure-ASGI middlewares, `_PinnedFileResponse`, `lifespan`, CLI `main()`) and finalize `v4/inference/__init__.py` exports
  - [x] Refactor & verify all Phase 1–3 tests pass under `.venv` (`16 passed, 1 skipped`; **88.6%** total line coverage across `v4/inference/`: `__init__.py` 100%, `schemas.py` 100%, `service.py` 86.8%, `web_app.py` 89.2%; `a21a725`)
- [x] Task: Phase Verification & Checkpoint (`a21a725`)

---

## Phase 4: Zero-CDN OLED Liquid Synthesizer & 60fps 4K Falling-Note Studio WebUI (`v4/inference/static/*`)

- [x] Task: Persist OLED Liquid Synthesizer design tokens (`ui-ux-pro-max`) and implement modular offline WebUI via TDD (`a21a725`)
  - [x] Red: Write UI hygiene & endpoint smoke tests in `tests/v4/test_studio_inference.py` verifying `GET /` and all 4 `/static/{studio.css,shader.js,playfield.js,studio.js}` assets return `200`, zero external `http(s)://` CDN URLs across all static files, zero `innerHTML` usage on dynamic user/API strings, zero NPS input fields, zero emoji structural icons, and required interactive controls
  - [x] Green: Implement `src/liquid_mania/v4/inference/static/index_v4.html`, `studio.css`, `shader.js`, `playfield.js`, and `studio.js` adhering to OLED palette/typography/accessibility checklist and modern web standards (`@layer`, `color-mix(in oklab, ...)`, native sliders with `progress()`/`calc()` fallback, `popover="hint"` + `@supports (position-area)` + Safari `beforetoggle`, `<dialog>` scroll-snap drawer + `animation-timeline: scroll()` + JS fallback, `document.startViewTransition()` + focus routing, `prefers-reduced-motion`, `forced-colors: active`)
  - [x] Visual & Browser QA: Launched local Studio server (`127.0.0.1:7869`, RTX 4080 `v4_1_grpo_best.pt` `D1` + `calibration_v4_1.json`) and verified independently in real Chrome across `1440px`, `1024px`, `768px`, `375px` viewports: 0 horizontal overflow, 0 CDN/innerHTML/oklch/emoji/NPS issues, fixed `[hidden]` cascade, Radar SVG `viewBox`, `#waveform-canvas` keydown dedup, offline base64 favicon, mobile polish, and SVG `.toggleAttribute('hidden', !showB)` for Dual Cyan/Magenta Slot A/B Radar overlay
  - [x] Refactor & verify all Phase 1–4 tests pass (`a21a725`)
- [x] Task: Phase Verification & Checkpoint (`a21a725`)

---

## Phase 5: Local RTX 4080 GPU SLA Benchmark, Live v4.1 Audition Verification & Track Closure

- [x] Task: Add & execute Group 6 CUDA SLA benchmark and end-to-end v4.1 real-model verification (`a21a725`)
  - [x] Red/Green: Added Group 6 `@pytest.mark.skipif(not torch.cuda.is_available(), ...)` benchmark to `tests/v4/test_studio_inference.py` and executed **non-skipped** under `E:\liquid_mania_v4\_venv_cuda\Scripts\python.exe` (RTX 4080): **1 passed** (`status == "COMPLETED"`, `< 4.0 GB` peak VRAM, within latency SLA)
  - [x] End-to-End Real-Checkpoint Audition Smoke: Booted `liquid-mania-v4-studio` with `--checkpoint E:\liquid_mania_v4\checkpoints\v4_1_grpo_best.pt --checkpoint-dir E:\liquid_mania_v4\checkpoints --calibration E:\liquid_mania_v4\reports\calibration_v4_1.json`; verified real *Fastest Crash* Cold `D1` (`Tech+Minijack`, `CFG 1.6`, Gamma) = **17.38 s** (`< 20 s`), peak VRAM **0.520 GB** (`<< 4.0 GB`), `1976` notes (Sunny `7.24` / osu!mania `6.59`); Stem-Cached `D1` (`Speed+Stream`, `CFG 1.6`, Gamma) = **4.30 s** (`<< 12 s`), peak VRAM **0.288 GB**; verified `.osu` import + MP3 delay advisory (`+49.04 ms`), checkpoint hot-switch (`v4_1_grpo_best.pt` <-> `v4_1_sft_best.pt`), 60fps 4K live playback, HTTP `206 Range` audition, Slot A/B Dual Radar HUD, `.osz` download (`HTTP 200`, `PK` ZIP, RFC 5987), and zero `C:` drive writes
  - [x] Ran full `tests/v4/` regression suite under `.venv`: **137 passed** (`test_timing_engine.py`, `test_canonical_dataset.py`, `test_eval_and_grpo.py`, `test_studio_inference.py`, and 59/60 `test_liquid_v4_model.py`, with only pre-existing Wave-3 `train_v4_rc_ultra.yaml` drift untouched by Wave 4) + independent security/code audit sign-off
- [x] Task: Phase Verification & Track Closure (`conductor/tracks.md` marked `[x]`, `metadata.json` status `"completed"`, final conductor closure commit)
