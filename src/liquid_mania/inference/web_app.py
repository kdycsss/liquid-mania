"""FastAPI Web GUI server for Liquid-Mania interactive 4K beatmap generation."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import shutil
import threading
import time
from typing import Any
import uuid

from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
import uvicorn

from .service import DEFAULT_MMA_DIR, InferenceEngine, parse_dan_value

STATIC_DIR = Path(__file__).resolve().parent / "static"


@dataclass
class _JobState:
    job_id: str
    status: str = "queued"
    stage: str = "queued"
    message: str = "等待处理..."
    created_at: float = field(default_factory=time.time)
    result: dict[str, Any] | None = None
    error: str | None = None


def create_app(engine: InferenceEngine) -> FastAPI:
    """Create the FastAPI Web GUI application wrapping an InferenceEngine."""
    app = FastAPI(title="Liquid-Mania 4K Studio", version="0.3.0")
    jobs: dict[str, _JobState] = {}
    analyses: dict[str, dict[str, Any]] = {}
    jobs_lock = threading.Lock()
    executor = ThreadPoolExecutor(max_workers=1)

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_path = STATIC_DIR / "index.html"
        if not html_path.exists():
            raise HTTPException(status_code=500, detail="index.html not found")
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/info")
    def api_info() -> dict[str, Any]:
        return engine.get_system_info()

    @app.post("/api/validate_params")
    def api_validate_params(payload: dict[str, Any] = Body(default={})) -> dict[str, Any]:
        try:
            return engine.validate_params(payload)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/analyze_audio")
    async def api_analyze_audio(
        audio: UploadFile | None = File(default=None),
        audio_path: str = Form(default=""),
        timing_mode: str = Form(default="smart_multi"),
        lock_constant_bpm: bool = Form(default=False),
    ) -> dict[str, Any]:
        aid = uuid.uuid4().hex[:12]
        a_dir = engine.output_dir / f"analysis_{aid}"
        a_dir.mkdir(parents=True, exist_ok=True)
        if audio is not None and audio.filename:
            raw_name = Path(audio.filename).name
            src_path = a_dir / f"upload_{raw_name}"
            with src_path.open("wb") as f:
                shutil.copyfileobj(audio.file, f)
        elif audio_path.strip():
            src_path = Path(audio_path.strip().strip('"'))
            if not src_path.exists():
                raise HTTPException(status_code=400, detail=f"Local audio file not found: {src_path}")
        else:
            raise HTTPException(status_code=400, detail="Please upload an audio file or provide audio_path.")
        try:
            res = engine.analyze_audio(
                src_path,
                timing_mode=timing_mode,
                lock_constant_bpm=bool(lock_constant_bpm),
                analysis_id=aid,
            )
            if src_path.name.startswith("upload_") and src_path.resolve() != Path(res["audio_path"]).resolve():
                src_path.unlink(missing_ok=True)
            with jobs_lock:
                analyses[aid] = res
            return {**res, "audio_url": f"/api/analysis/{aid}/audio"}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Audio analysis failed: {exc}") from exc

    @app.get("/api/analysis/{analysis_id}/audio")
    def api_stream_analysis_audio(analysis_id: str) -> FileResponse:
        with jobs_lock:
            a = analyses.get(analysis_id)
        if a is None or not Path(a["audio_path"]).exists():
            raise HTTPException(status_code=404, detail="Analysis audio not found")
        return FileResponse(a["audio_path"], filename=a["audio_filename"])

    @app.post("/api/generate")
    async def api_generate(
        audio: UploadFile | None = File(default=None),
        audio_path: str = Form(default=""),
        analysis_id: str = Form(default=""),
        params_json: str = Form(default="{}"),
    ) -> dict[str, Any]:
        try:
            params = json.loads(params_json) if params_json else {}
            if not isinstance(params, dict):
                raise ValueError("params_json must be a JSON object")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid params_json: {exc}") from exc

        try:
            params["dan"] = parse_dan_value(params.get("dan"))
            if params.get("rc_dan") not in (None, ""):
                params["rc_dan"] = parse_dan_value(params.get("rc_dan"))
            if params.get("ln_dan") not in (None, ""):
                params["ln_dan"] = parse_dan_value(params.get("ln_dan"))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        job_id = uuid.uuid4().hex[:12]
        job_dir = engine.output_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)

        if audio is not None and audio.filename:
            raw_name = Path(audio.filename).name
            src_path = job_dir / f"upload_{raw_name}"
            with src_path.open("wb") as f:
                shutil.copyfileobj(audio.file, f)
            if not params.get("title"):
                params["title"] = Path(raw_name).stem
        elif analysis_id.strip():
            with jobs_lock:
                a_rec = analyses.get(analysis_id.strip())
            if a_rec is None or not Path(a_rec["audio_path"]).exists():
                raise HTTPException(status_code=400, detail=f"Analysis session not found: {analysis_id}")
            src_path = Path(a_rec["audio_path"])
            if not params.get("title"):
                params["title"] = Path(a_rec["audio_filename"]).stem
        elif audio_path.strip():
            src_path = Path(audio_path.strip().strip('"'))
            if not src_path.exists():
                raise HTTPException(status_code=400, detail=f"Local audio file not found: {src_path}")
        else:
            raise HTTPException(status_code=400, detail="Please upload an audio file or provide audio_path.")

        params["job_id"] = job_id
        job = _JobState(job_id=job_id, status="queued", stage="queued", message="已进入推理队列...")
        with jobs_lock:
            jobs[job_id] = job

        def _update(stage: str, msg: str) -> None:
            with jobs_lock:
                j = jobs[job_id]
                j.status = "running"
                j.stage = stage
                j.message = msg

        def _worker() -> None:
            try:
                _update("starting", "正在初始化推理任务...")
                res = engine.generate(src_path, params=params, progress_cb=_update)
                # Remove temporary uploaded duplicate if copied cleanly to sanitized filename
                if src_path.name.startswith("upload_") and src_path.resolve() != Path(res["audio_path"]).resolve():
                    src_path.unlink(missing_ok=True)
                with jobs_lock:
                    j = jobs[job_id]
                    j.status = "done"
                    j.stage = "done"
                    j.message = f"生成完成（耗时 {res['total_sec']}s）"
                    j.result = res
            except Exception as exc:
                with jobs_lock:
                    j = jobs[job_id]
                    j.status = "error"
                    j.stage = "error"
                    j.message = str(exc)
                    j.error = str(exc)

        executor.submit(_worker)
        return {"job_id": job_id, "status": "queued"}

    @app.post("/api/inpaint")
    async def api_inpaint(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        source_job_id = str(payload.get("source_job_id") or "").strip()
        if not source_job_id:
            raise HTTPException(status_code=400, detail="source_job_id is required")
        try:
            start_sec = float(payload["start_sec"])
            end_sec = float(payload["end_sec"])
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid start_sec/end_sec: {exc}") from exc
        if end_sec <= start_sec + 0.25:
            raise HTTPException(status_code=400, detail="end_sec must be at least 0.25s after start_sec")
        override_params = payload.get("override_params") if isinstance(payload.get("override_params"), dict) else {}
        try:
            if override_params.get("rc_dan") not in (None, ""):
                override_params["rc_dan"] = parse_dan_value(override_params["rc_dan"])
            if override_params.get("ln_dan") not in (None, ""):
                override_params["ln_dan"] = parse_dan_value(override_params["ln_dan"])
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        job_id = uuid.uuid4().hex[:12]
        job = _JobState(job_id=job_id, status="queued", stage="queued", message="已进入局部重绘队列...")
        with jobs_lock:
            jobs[job_id] = job

        def _update(stage: str, msg: str) -> None:
            with jobs_lock:
                j = jobs[job_id]
                j.status = "running"
                j.stage = stage
                j.message = msg

        def _worker() -> None:
            try:
                _update("starting", f"准备局部重绘 {start_sec:.1f}s ~ {end_sec:.1f}s...")
                res = engine.inpaint(
                    source_job_id=source_job_id,
                    start_sec=start_sec,
                    end_sec=end_sec,
                    override_params=override_params,
                    progress_cb=_update,
                    new_job_id=job_id,
                )
                with jobs_lock:
                    j = jobs[job_id]
                    j.status = "done"
                    j.stage = "done"
                    j.message = f"局部重绘完成（耗时 {res['total_sec']}s）"
                    j.result = res
            except Exception as exc:
                with jobs_lock:
                    j = jobs[job_id]
                    j.status = "error"
                    j.stage = "error"
                    j.message = str(exc)
                    j.error = str(exc)

        executor.submit(_worker)
        return {"job_id": job_id, "status": "queued"}

    @app.get("/api/jobs/{job_id}")
    def api_job_status(job_id: str) -> dict[str, Any]:
        with jobs_lock:
            job = jobs.get(job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="Job not found")
            return {
                "job_id": job.job_id,
                "status": job.status,
                "stage": job.stage,
                "message": job.message,
                "error": job.error,
                "result": job.result,
            }

    def _get_done_job(job_id: str) -> dict[str, Any]:
        with jobs_lock:
            job = jobs.get(job_id)
        if job is None or job.status != "done" or job.result is None:
            raise HTTPException(status_code=404, detail="Completed job not found")
        return job.result

    @app.get("/api/outputs/{job_id}/osz")
    def api_download_osz(job_id: str) -> FileResponse:
        res = _get_done_job(job_id)
        return FileResponse(res["osz_path"], filename=res["osz_filename"], media_type="application/octet-stream")

    @app.get("/api/outputs/{job_id}/osu")
    def api_download_osu(job_id: str) -> FileResponse:
        res = _get_done_job(job_id)
        return FileResponse(res["osu_path"], filename=res["osu_filename"], media_type="text/plain; charset=utf-8")

    @app.get("/api/outputs/{job_id}/audio")
    def api_stream_audio(job_id: str) -> FileResponse:
        res = _get_done_job(job_id)
        return FileResponse(res["audio_path"], filename=res["audio_filename"])

    return app


def build_argparser() -> argparse.ArgumentParser:
    v3_def = Path("configs/model_4k_stems_v3.yaml")
    default_cfg = v3_def if v3_def.exists() else Path("configs/model_4k_stems.yaml")
    p = argparse.ArgumentParser(description="Run the Liquid-Mania 4K Web GUI inference studio.")
    p.add_argument("--config", type=Path, default=default_cfg)
    p.add_argument(
        "--checkpoint-dir",
        type=Path,
        action="append",
        default=None,
        metavar="DIR",
        help="Checkpoint directory; repeat the flag to expose several directories in the GUI "
        "(default: E:\\liquid_mania_eval\\checkpoints).",
    )
    p.add_argument("--output-dir", type=Path, default=Path(r"E:\liquid_mania_eval\outputs"))
    p.add_argument("--torch-home", type=Path, default=Path(r"E:\liquid_mania_eval\torch_cache"))
    p.add_argument("--mma-dir", type=Path, default=DEFAULT_MMA_DIR)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_argparser().parse_args(argv)
    if args.torch_home is not None:
        args.torch_home.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("TORCH_HOME", str(args.torch_home))
    engine = InferenceEngine(
        config_path=args.config,
        checkpoint_dir=args.checkpoint_dir or [Path(r"E:\liquid_mania_eval\checkpoints")],
        output_dir=args.output_dir,
        device=args.device,
        mma_dir=args.mma_dir,
    )
    app = create_app(engine)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
