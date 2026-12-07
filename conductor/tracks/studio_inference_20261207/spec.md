# Track Specification: Wave 4 — Studio Inference & WebUI (`studio_inference_20261207`)

> **Track Type**: Feature  
> **Decision Record**: Approved 2026-12-07  
> **Authoritative Module Baseline**: [`spec/SPEC-studio-inference.md`](../../../spec/SPEC-studio-inference.md)  
> **Upstream Tracks**: Wave 1A ([`timing_engine_20261204`](../timing_engine_20261204/index.md)), Wave 1B ([`canonical_dataset_20261204`](../canonical_dataset_20261204/index.md)), Wave 2 ([`eval_and_grpo_20261204`](../eval_and_grpo_20261204/index.md)), Wave 3 ([`liquid_v4_model_20261205`](../liquid_v4_model_20261205/index.md)) + v4.1 Style-Recalibration (`596b3da`)

---

## 1. Objective & Overview

Deliver a production-grade, single-operator local FastAPI inference backend and **Zero-CDN OLED Liquid Synthesizer Studio WebUI** for **Liquid-Mania v4 / v4.1** that unifies strict engineering safety with a jaw-dropping interactive rhythm-game creation experience:

1. **Wave-3 `A3_D1` Winner & v4.1 Champion Native Support**: Supports both **`D1` (`A3_D1` 4-stem Demucs)** — the verified Wave-3 & v4.1 champion (`E:\liquid_mania_v4\checkpoints\v4_1_grpo_best.pt` + `E:\liquid_mania_v4\reports\calibration_v4_1.json`) — and **`D0`** checkpoints seamlessly, with safe single-GPU `htdemucs` VRAM offload (`try/finally`), 2-song `float16` stem LRU caching, automatic CUDA `bf16`/`fp16` + CPU fallback, and **whitelisted local checkpoint hot-switching** (`--checkpoint-dir`).
2. **Truthful Measurement Only (Zero Placebo Controls)**: Mutually exclusive difficulty target (**Dan Tier** OR **Sunny SR** — zero NPS input, zero guessed pre-generation SR). Real Sunny SR, optional official osu!mania SR (`rosu-pp-py`, else explicit `null` / `"N/A"`), and calibrated 8-dim Layer-A diagnostics are computed strictly **after** generation. `CFG Scale` is visibly disabled with an explanatory native popover when both positive and negative style tag lists are empty.
3. **v4.1 Style-Steering First-Class UX**: Elevates v4.1's empirically proven 1–2 positive tags + negative exclusions + `CFG 1.6` steering into a direct interactive **Positive / Negative Style Tag Matrix** with one-click presets (`Tech + Minijack`, `Tech + Polystream`, `Chordjack + Minijack`, `Speed Stream`, `Auto / UNK`).
4. **Transparent Timing + `.osu` Redline Helper + MP3 Delay Advisory**: Runs pure-CPU ArrowVortex timing (`zero beat_this`), displays BPM / Offset / Confidence / Variable-BPM warning / Top-5 candidates, and adds optional **existing `.osu` redline import** with transparent **MP3 LAME encoder-delay drift detection & one-click alignment suggestion** (directly addressing the v4.0 *Fastest Crash* `+26.122 ms` grid-mismatch lesson without any silent mutation).
5. **Showpiece Zero-CDN Interactive Frontend**: Modular offline static assets (`/static/`: `index_v4.html`, `studio.css`, `shader.js`, `playfield.js`, `studio.js`) featuring a WebGL2 audio-reactive liquid shader backdrop, interactive Web Audio FFT + waveform + ArrowVortex beatline + density heatmap scrubber, a **60fps 4K falling-note osu!mania live previewer** (Downscroll/Upscroll, 200–1000 ms speed, Bar/Circle/Arrow skins, visual offset & optional client metronome click, synchronized to HTTP `Range` `Keysound Only` / `Stereo A/B` WAVs), an **8-dim Layer-A Diagnostic Radar HUD**, and **Slot A / Slot B instant compare mode** with `document.startViewTransition()`.

---

## 2. Backend Architecture & API Contracts (`src/liquid_mania/v4/inference/`)

### 2.1 Module Reuse & Strict Legacy Isolation
- **ZERO** imports from `liquid_mania.inference`, `ncps`, `beat_this`, or `torchaudio` (verified by static AST test).
- Direct single-source reuse:
  - `src/liquid_mania/v4/dataset/audio_loader.py` (`decode_file_mono_48k`, `separate_file_5ch_48k`)
  - `src/liquid_mania/v4/dataset/schema.py` (`DAN_TIERS`, `STYLE_TAGS` via `Literal.__getitem__`)
  - `src/liquid_mania/v4/dataset/osu_lossless.py` (`LosslessOsuChart`, `LosslessNote`, `LosslessTimingPoint`, `serialize_osu_lossless(..., include_green_sv=False)`, `compute_has_nontrivial_hitsounds`, `parse_osu_bytes`)
  - `src/liquid_mania/v4/timing/arrowvortex.py` (`ArrowVortexTimingEngine`)
  - `src/liquid_mania/v4/model/` (`LiquidManiaV4Net.from_checkpoint(..., use_ema=True)`, `V4ModelConfig`, `V4GenerationRequest`, `V4GeneratedChart`)
  - `src/liquid_mania/v4/audio_ssm.py` (`extract_shared_100hz_features`, `compute_audio_ssm`)
  - `src/liquid_mania/v4/eval/{schema,audio_salience,diagnostics,keysound_render}.py` (`CalibrationConfig`, `EvalChart`, `compute_audio_salience`, `compute_offline_diagnostics`, `is_rosu_pp_available`, `render_keysound_wav`)

### 2.2 Security, Concurrency, `D1` VRAM & Disk Hygiene (Ironclad)
- **`C:` Drive Zero-Write Protection**: `configure_runtime_dirs(work_dir: Path, torch_home: Path) -> None` (called strictly in CLI `main()`, never inside `V4InferenceEngine.__init__`) creates `<work_dir>/tmp` and `torch_home`, redirects `TMPDIR`/`TMP`/`TEMP`/`tempfile.tempdir`, `TORCH_HOME`, `HF_HOME`, `HF_HUB_CACHE`, `torch.hub.set_dir`, and patches `huggingface_hub.constants` if already imported.
- **Pure-ASGI Middlewares (Zero `BaseHTTPMiddleware`)**:
  - `HostOriginMiddleware` layered **OUTSIDE** `BodyLimitMiddleware`: validates canonicalized IPv6/IPv4 localhost `Host` on **all** HTTP methods, rejects missing/duplicate `Host`, rejects `Origin: null`, malformed `Origin`, and cross-port/cross-origin mutating requests (`POST`/`PUT`/`PATCH`/`DELETE`) with `403 FORBIDDEN` `ErrorEnvelope`.
  - `BodyLimitMiddleware`: rejects malformed `Content-Length` (`400 BAD_REQUEST`) and bodies `> 51 * 1024 * 1024` bytes pre-spool via `_BodyTooLarge(StarletteHTTPException)` (`413 PAYLOAD_TOO_LARGE`); `/timing/analyze` enforces exact `<= 50 * 1024 * 1024` byte file cap on stream; `/timing/import-osu` enforces exact `<= 2 * 1024 * 1024` byte file cap on stream.
- **Bounded Concurrency & Clean Teardown**:
  - `/timing/analyze` guarded by fail-fast `asyncio.Semaphore(2)` (`503 SERVICE_BUSY` when locked) + `anyio.to_thread.run_sync`.
  - Single-GPU `ThreadPoolExecutor(max_workers=1)` inside `V4InferenceEngine` with `active_count >= max_queued + 1` (`503 SERVICE_BUSY`) and lock-released `shutdown()` (zero ABBA deadlock).
- **`D1` 4-Stem Demucs Lifecycle (Enabled for Wave-3 `A3_D1` Winner)**:
  - Patchable `is_demucs_available() -> bool` (`importlib.util.find_spec("demucs") is not None`); fails fast with `RuntimeError` if loading a `D1` checkpoint or DI `model=` without `demucs`.
  - On `D1` cache miss, executes inside strict `try ... finally`: `self.model.to("cpu")` + conditional `empty_cache()`, runs `separate_file_5ch_48k(..., device=str(self.device), torch_home=self.torch_home, timeout_sec=60.0, max_duration_sec=361.0)`, caches `stems[1:].astype(np.float16)` in `_ActiveAudioCache` (`maxsize=2`, `<= 280 MB`), then in `finally` runs `gc.collect()` + conditional `empty_cache()` before restoring `self.model.to(self.device)` under the fail-fast restore-OOM guard (no split-device state; Job #2 reconciles device strictly after separation before `generate()`).
  - Always slices 1D `mix_waveform = waveform[0] if waveform.ndim == 2 else waveform` before `extract_shared_100hz_features`, `compute_audio_ssm`, `compute_offline_diagnostics`, `render_keysound_wav`, and preview peak extraction.
- **Two-Tier Eviction, Eager Packaging & `_PinnedFileResponse`**:
  - Under `<work_dir>`: `tmp/` (pinned), `uploads/<audio_token>/audio.<ext>` (+ optional atomic `audio_vorbis.ogg`), `jobs/<job_id>/` (eager atomic `.osz`, `keysound_only.wav`, `stereo_ab.wav`, and `preview_data.json`).
  - Tier-1 per-job LRU preserves parent uploads and exempts triggering `job_id`; Tier-2 idle-session LRU cleans expired (`24 h`) or over-cap (`4.0 GB`) sessions outside `self._lock` with `_deferred_deletes` immunity to `WinError 32`.
  - All job artifact endpoints (`/osz`, `/keysound-preview`, `/preview-data`) acquire an idempotent `_ArtifactLease` and stream via `_PinnedFileResponse(FileResponse)` (releasing only on init failure or stream completion).

### 2.3 Endpoints (Strict Uniform `snake_case`, Closed `ErrorCode` Enum)

| Method & Path | Purpose | Contract Highlights |
| :--- | :--- | :--- |
| `GET /` | Serve Studio WebUI | Returns `static/index_v4.html`. |
| `GET /static/{asset}` | Serve offline static assets | Strict allowlist `{studio.css, studio.js, shader.js, playfield.js}` (`404` otherwise, zero path traversal, `X-Content-Type-Options: nosniff`). |
| `GET /api/v4/info` | Runtime capabilities & checkpoint inventory | `SystemInfoResponse` (`model_loaded`, `model_variant`, `demucs_variant`, `demucs_available`, `calibration_loaded`, `device`, `rosu_pp_available`, `max_upload_mb`, `max_duration_sec`, `dan_tiers`, `style_tags`, `checkpoint_name`, `available_checkpoints`, `checkpoint_switching_enabled`). |
| `POST /api/v4/model/switch` | Safe local checkpoint hot-switch | JSON `{"checkpoint_name": "<basename>.pt"}` (`extra="forbid"`). Whitelisted strictly against `--checkpoint-dir` flat `*.pt` files (`404 NOT_FOUND` if missing/traversal; `400 BAD_REQUEST` if switching disabled; `503 SERVICE_BUSY` if any job is `QUEUED`/`RUNNING` or switch in progress). Atomically unloads old model, frees CUDA cache, loads new checkpoint (`use_ema=True`), verifies `D1`/`demucs`, and returns updated `SystemInfoResponse`. |
| `POST /api/v4/timing/analyze` | Upload audio & run ArrowVortex | Multipart `file` (`<= 50 MB`, `.mp3/.ogg/.wav/.flac`, `10–360 s`) + `bpm_min`/`bpm_max`. Runs `ffprobe` on `.ogg` (codec check) AND lightweight `ffprobe` priming-delay probe on `.mp3` (`mp3_start_time_ms` / `mp3_encoder_hint`). Returns `TimingResponse` (including optional `audio_format` and `mp3_priming_ms`). |
| `POST /api/v4/timing/import-osu` | Parse existing `.osu` redline & compare MP3 alignment | Multipart `file` (`.osu`, `<= 2 MB`) + optional `audio_token: UUID4`. Reuses `osu_lossless` parser to return first uninherited redline (`primary_bpm`, `primary_offset_ms`, `red_line_count`, `title`, `artist`). When `audio_token` references an `.mp3` session, compares `.osu` offset modulo beat length against ArrowVortex PCM-aligned phase and surfaces transparent `mp3_delay_warning`, `phase_delta_ms`, and `suggested_aligned_offset_ms` (`null` when aligned within `8 ms`) — zero silent mutation! |
| `POST /api/v4/jobs` | Enqueue generation job | Preserves exact `SPEC-studio-inference.md §3.2–3.3` check order (`422` -> `503 model_loaded` -> `Idempotency-Key` `409`/`200`/`422` -> `404 audio_token` -> `503 SERVICE_BUSY` -> `202 JobRecord`). Default `cfg_scale=1.6` (accepted range `1.0..4.0`). |
| `GET /api/v4/jobs` | Paginated session job history | `?page=1&page_size=20`, `created_at DESC`, monotonic seq tie-break -> `JobListResponse`. |
| `GET /api/v4/jobs/{job_id}` | Poll job state & measured metrics | UUID4 validation (`404`); `measured_metrics` `null` until `COMPLETED`; includes `preview_data_url` alongside `osz_url` and `keysound_preview_url` upon `COMPLETED`. |
| `GET /api/v4/jobs/{job_id}/osz` | Download `.osz` package | `409 JOB_NOT_READY` before `COMPLETED`; `_PinnedFileResponse`, `OD=8.0`, integer-ms `[HitObjects]`, `float64` `[TimingPoints]`, zero green SV, `libvorbis` transcode for `.flac`/non-Vorbis `.ogg` cached at `uploads/<audio_token>/audio_vorbis.ogg`. |
| `GET /api/v4/jobs/{job_id}/keysound-preview` | Stream WAV (`?mix=keysound_only\|stereo_ab`) | `409 JOB_NOT_READY` before `COMPLETED`; `422` invalid `mix`; native Starlette RFC 9110 `206 Range` / `416` via `_PinnedFileResponse`. |
| `GET /api/v4/jobs/{job_id}/preview-data` | Fetch compact chart & waveform JSON for 4K previewer | `409 JOB_NOT_READY` before `COMPLETED`; serves eager atomic `jobs/<job_id>/preview_data.json` via `_PinnedFileResponse` (`media_type="application/json"`): `duration_sec`, `waveform_peaks` (640 normalized bins), `density_heatmap` (160 NPS bins), `red_lines`, `notes` (`[[start_ms, end_ms, lane, hitsound], ...]`). |

### 2.4 Export Invariant Enforcement (Zero Silent Mutation)
- Verifies raw `V4GeneratedChart` timestamps are finite and zero raw LNs `< 1.0 - 1e-4` beats.
- Rounds `[HitObjects]` to integer milliseconds (`osu!stable` + `osu!lazer` compatible), verifies `note_count >= 1`, `end > start` for all LNs, strict same-lane non-overlap `prev_end_ms < next_start_ms`, `stub_ln_count == 0`, and `ln_count == 0` in `pure_rice`.
- Any violation cleans partial artifacts and transitions the job to `FAILED (INTERNAL_ERROR)`.

### 2.5 CLI Options (`python -m liquid_mania.v4.inference.web_app`)
- `--checkpoint` (default `None`), `--checkpoint-dir` (default: `checkpoint.parent` when `--checkpoint` is provided, else `None`), `--calibration` (default `None`), `--work-dir` (`E:\liquid_mania_v4\tmp\studio`), `--torch-home` (`E:\liquid_mania_v4\cache\torch`), `--device` (`"auto"`), `--host` (`"127.0.0.1"`), `--port` (`7860`).
- Convenience script entry in `pyproject.toml`: `liquid-mania-v4-studio = "liquid_mania.v4.inference.web_app:main"` (leaving legacy `liquid-mania-web` untouched).

---

## 3. Showpiece Frontend Architecture & Modern Web Craft (`src/liquid_mania/v4/inference/static/`)

### 3.1 Modular Offline Zero-CDN File Layout
- `index_v4.html`: Semantic HTML5 landmarks (`<header>`, `<main>`, `<section>`, `<dialog>`), single `<h1>`, zero inline `onclick`, zero external `http(s)://` URLs, crisp inline SVG icon sprites (zero emoji structural icons).
- `studio.css`: `@layer reset, base, theme, components, utilities;`, zero global `*` reset, OLED dark obsidian & neon audio synthesizer design tokens (`--surface-void: #06070d`, `--surface-panel: #0e1120`, `--accent-cyan: #22d3ee`, `--accent-violet: #8b5cf6`, `--accent-magenta: #f43f5e`, `--accent-green: #22c55e`, `--accent-amber: #f59e0b`), `color-mix(in oklab, ...)` strictly (never `in oklch` with neutrals), `@property` animated stage plasma borders, `:has()` state-driven styling, separate WebKit/Firefox range slider pseudo-elements (`progress()` + `calc()` fallback), `@media (prefers-reduced-motion: reduce)` and `@media (forced-colors: active)` full fallbacks.
- `shader.js`: WebGL2 custom GLSL liquid-neural interference plasma shader driven by Web Audio `AnalyserNode` bass/onset energy + generation stage progress; automatic Canvas2D wave fallback; paused/static under `prefers-reduced-motion` or `document.hidden`.
- `playfield.js`: 60fps `requestAnimationFrame` **4K osu!mania Real-Time Falling-Note Canvas Engine** synchronized to `<audio>` playback time (`audio.currentTime * 1000 + visualOffsetMs`), supporting:
  - **Downscroll / Upscroll** toggle;
  - **Scroll Speed / Approach Window** (`200 ms – 1000 ms`, default `500 ms`);
  - **3 Classic 4K Skins**: `Bar` (sleek glowing rectangular bars), `Circle` (osu!mania classic orbs with inner core), `Arrow` (DDR/StepMania directional chevrons rotated per lane `← ↓ ↑ →`);
  - **LN Sustain Bodies** with glowing head/tail caps and hold beam feedback, **hitsound-accented glow** (`Whistle`/`Finish`/`Clap`), **receptor hit-burst particles**, live **beatlines** from `red_lines`, **visual offset nudge (`-100..+100 ms`)**, and **optional Web Audio client-side metronome click synthesizer** (zero server latency, cleanly scheduled on beat ticks while playing!).
- `studio.js`: State machine, API client (UUID4 `Idempotency-Key` with `crypto.getRandomValues` fallback), `.textContent`-only DOM rendering (zero `innerHTML` on user/API strings), interactive **Waveform + FFT Spectrum + Density Heatmap Scrubber Canvas** (pointer drag + click-to-jump climax bars + keyboard seek), **8-dim Layer-A SVG Radar HUD** (with accessible tabular legend & `[popover="hint"]` metric toggletips), **Slot A / Slot B Dual Compare controller** (preserving `currentTime` on A ↔ B toggle + dual Cyan/Magenta Radar overlay), top-layer `<dialog>` **Session History Drawer** (`scroll-snap` + `animation-timeline: scroll()` backdrop fade + `IntersectionObserver` + JS fallbacks), and `document.startViewTransition()` with mandatory post-transition focus routing (`tabindex="-1"`).

### 3.2 User Journey (3-Step Studio Console)
1. **Top Telemetry Bar**: Live `GET /api/v4/info` pills (`Model Status`, `Device`, `D0/D1` badge, `Calibration` badge, `rosu-pp` badge), **Checkpoint Hot-Switch `<select>`** (when `checkpoint_switching_enabled`), **Slot A/B Quick Switch Pill** (when compare active), and **Session History Drawer** trigger button.
2. **Step 1 — Audio, Timing & `.osu` Redline Alignment**:
   - Drag-and-drop / file picker for `.mp3/.ogg/.wav/.flac` (`<= 50 MB`, `10–360 s`) + collapsible BPM search bounds (`bpm_min`/`bpm_max`).
   - ArrowVortex readout: Primary BPM, Offset (ms), Confidence badge (High `>= 0.80` green / Medium `0.55–0.79` amber / Low `< 0.55` red — always icon + text + color), Variable-BPM warning banner, Top-5 downbeat-anchored candidate quick-fill chips, and manual override inputs.
   - Optional **Import `.osu` Redline** drop/button: auto-fills BPM/Offset from an existing `.osu` file and displays transparent **MP3 Encoder Delay Drift Advisory** + one-click alignment suggestion if a systematic shift is detected.
3. **Step 2 — v4.1 Intent & Style Matrix**:
   - **Difficulty**: Radio `Dan Tier` (`1st..tachyon` from `/api/v4/info`) **OR** `Sunny SR` slider (`2.0–12.0`, step `0.25`) — zero NPS, zero pre-gen SR preview!
   - **v4.1 Style Steering Matrix**: One-click preset strip (`Auto / UNK`, `Tech + Minijack`, `Tech + Polystream`, `Chordjack + Minijack`, `Speed Stream`) + interactive **Positive Tags** chips (max 4, highlighting 1–2 recommended) + **Negative Exclusion Tags** chips (automatically mutually exclusive with active positive tags).
   - **CFG Scale** (`1.0–4.0`, default `1.6`): strictly `disabled` with accessible `[popover="hint"]` explanation toggletip when both positive & negative tags are empty.
   - **RC Mode**: 2-way segmented toggle (`DECO_LN ≥ 1 拍无短面` vs `PURE_RC 纯点键 0 LN`) + `<details>` Advanced Drawer (`temperature`, `seed`, custom `title`/`artist`).
   - Primary CTA **Synthesize 4K Chart** (disabled when `model_loaded == false`, shows animated 6-stage telemetry rail while polling every `800 ms`).
4. **Step 3 — 60fps 4K Live Stage, Blind Audition & A/B Telemetry**:
   - Split showcase: **Left — 60fps 4K Falling-Note Playfield** (Downscroll/Upscroll, Speed slider, Bar/Circle/Arrow skin selector, Offset nudge, Metronome toggle) | **Right — Interactive Waveform + FFT + Density Heatmap Scrubber**, `Keysound Only` ↔ `Stereo A/B` instant switch (preserving `currentTime`), Play/Pause + Volume, **Slot A / Slot B Compare Toggle**, and one-click **Download `.osz`**.
   - **Post-Generation Measured Card + 8-Dim Layer-A Radar HUD**: Actual Sunny SR, Official osu!mania SR (`N/A` if unavailable), Total Notes + dynamic LN readout, 8-dim Radar SVG (single Cyan polygon, or Cyan vs Magenta overlay in A/B Compare mode) + accessible metrics grid with calibrated `ok`/`warn` badges (or unbadged raw values when calibration is unloaded).

---

## 4. Tech Stack & File Allowlist Updates

```text
Modify:
  pyproject.toml                                          # Add web=[fastapi>=0.120.2,starlette>=0.49.1,uvicorn>=0.29,python-multipart>=0.0.9,pydantic>=2.6], dev+=[httpx2>=2.0], [project.scripts] liquid-mania-v4-studio, [tool.setuptools.package-data] liquid_mania=["v4/inference/static/*"]
  conductor/tech-stack.md                                 # Document modular zero-CDN static assets & liquid-mania-v4-studio CLI entry
Create:
  src/liquid_mania/v4/inference/__init__.py               # Exports create_app, V4InferenceEngine, APIError, is_demucs_available, configure_runtime_dirs
  src/liquid_mania/v4/inference/schemas.py                # Uniform snake_case Pydantic v2 contracts (extra="forbid", UUID4, dynamic DAN_TIERS/STYLE_TAGS, PreviewDataResponse, ModelSwitchRequest, OsuTimingImportResponse)
  src/liquid_mania/v4/inference/service.py                # V4InferenceEngine, configure_runtime_dirs, safe checkpoint hot-switch, .osu timing import + MP3 delay probe, D1 4-stem offload & fp16 LRU, two-tier eviction, eager WAV + preview_data.json + stdlib .osz packager
  src/liquid_mania/v4/inference/web_app.py                # FastAPI create_app(engine, allowed_hosts=...), pure-ASGI HostOriginMiddleware outside BodyLimitMiddleware, _PinnedFileResponse, allowlisted /static/{asset}, sanitized error handlers, lifespan, CLI
  src/liquid_mania/v4/inference/static/index_v4.html      # Zero-CDN semantic Studio WebUI shell
  src/liquid_mania/v4/inference/static/studio.css         # @layer OLED Liquid Synthesizer design system & modern CSS controls
  src/liquid_mania/v4/inference/static/shader.js          # WebGL2 audio-reactive liquid plasma shader + Canvas2D/reduced-motion fallback
  src/liquid_mania/v4/inference/static/playfield.js       # 60fps 4K falling-note preview engine (Downscroll/Upscroll, Bar/Circle/Arrow, speed, offset, client metronome)
  src/liquid_mania/v4/inference/static/studio.js          # API orchestration, waveform/FFT/density scrubber, 8-dim Radar HUD, Slot A/B compare, top-layer history drawer, View Transitions
  tests/v4/test_studio_inference.py                       # Comprehensive CPU unit/API/security/eviction/hot-switch/.osu-import/UI-hygiene suite + CUDA SLA benchmark
```

---

## 5. Non-Functional Requirements & Acceptance Criteria

1. **Zero `C:` Writes & Zero Legacy Contamination**: All temp/cache/work/pytest paths stay strictly off `C:`; AST test proves zero `liquid_mania.inference`/`ncps`/`beat_this`/`torchaudio` imports across `v4/inference/`.
2. **Backend Contract & Security Pass (`100%`)**: All 6 test groups from `SPEC-studio-inference.md §6` PLUS dedicated tests for `POST /api/v4/model/switch`, `POST /api/v4/timing/import-osu`, `GET /api/v4/jobs/{job_id}/preview-data`, and allowlisted `/static/{asset}` pass under `.venv` (`pytest`) with `> 80%` coverage on `v4/inference/`.
3. **Real Local GPU Verification**: Under `E:\liquid_mania_v4\_venv_cuda\Scripts\python.exe` (RTX 4080), Group 6 CUDA SLA (`< 4.0 GB` peak VRAM, `< 15 s` `D0` / `< 20 s` `D1` cold, `< 12 s` `D1` cached) passes non-skipped, and launching the server with `--checkpoint E:\liquid_mania_v4\checkpoints\v4_1_grpo_best.pt --calibration E:\liquid_mania_v4\reports\calibration_v4_1.json` runs cleanly end-to-end.
4. **Frontend Quality, Accessibility & Visual Verification**:
   - Zero external `http(s)://` links across `index_v4.html` and all `/static/*` assets; zero `innerHTML` usage on dynamic user/API strings; zero NPS inputs; zero placebo sliders; zero emoji icons.
   - Real browser visual + interaction verification (desktop `1440px`, laptop `1024px`, tablet `768px`, mobile `375px`, zero console errors, smooth 4K playfield & A/B compare flow, `prefers-reduced-motion` check).

---

## 6. Out of Scope (Deferred)

- `v4-HB` (Hybrid / Full LN specialist model slot).
- Multi-redline automatic variable-BPM synthesis (`allow_variable_bpm`).
- Multi-user authentication, public internet deployment, or persistent SQL database.
- Interactive in-browser note editing / timeline drag-to-edit.
