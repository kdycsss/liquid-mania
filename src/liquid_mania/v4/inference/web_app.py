"""Pure-ASGI FastAPI application, localhost security guards, Range streaming & CLI for Liquid-Mania v4 Studio.

Strict isolation: zero liquid_mania.inference, ncps, beat_this, or torchaudio imports.
Zero BaseHTTPMiddleware: HostOriginMiddleware is layered OUTSIDE BodyLimitMiddleware as pure ASGI.
"""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import AsyncIterator, Sequence
import contextlib
import ipaddress
import json
import logging
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
import uuid

import anyio
from fastapi import FastAPI, File, Form, Header, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from liquid_mania.v4.inference.schemas import (
    CreateGenerationJobInput,
    ErrorBody,
    ErrorCode,
    ErrorEnvelope,
    JobListResponse,
    JobRecord,
    KeysoundMix,
    ModelSwitchRequest,
    OsuTimingImportResponse,
    SystemInfoResponse,
    TimingResponse,
    validate_idempotency_key,
)
from liquid_mania.v4.inference.service import (
    APIError,
    MAX_OSU_IMPORT_BYTES,
    MAX_UPLOAD_BYTES,
    V4InferenceEngine,
    _ArtifactLease,
    configure_runtime_dirs,
)

logger = logging.getLogger(__name__)

MAX_BODY_BYTES: int = 51 * 1024 * 1024
UPLOAD_CHUNK_BYTES: int = 1024 * 1024
DEFAULT_ALLOWED_HOSTS: tuple[str, ...] = ("127.0.0.1", "localhost", "[::1]")
LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1", "[::1]"})
MUTATING_METHODS: frozenset[str] = frozenset({"POST", "PUT", "PATCH", "DELETE"})

STATIC_DIR: Path = Path(__file__).resolve().parent / "static"
STATIC_ASSET_MEDIA_TYPES: dict[str, str] = {
    "studio.css": "text/css; charset=utf-8",
    "studio.js": "text/javascript; charset=utf-8",
    "shader.js": "text/javascript; charset=utf-8",
    "playfield.js": "text/javascript; charset=utf-8",
}

_STATUS_TO_ERROR_CODE: dict[int, ErrorCode] = {
    400: "BAD_REQUEST",
    403: "FORBIDDEN",
    404: "NOT_FOUND",
    405: "METHOD_NOT_ALLOWED",
    413: "PAYLOAD_TOO_LARGE",
    415: "UNSUPPORTED_MEDIA_TYPE",
}


# ---------------------------------------------------------------------------
# Sanitized Error Envelope Builders & Pure-ASGI Helpers
# ---------------------------------------------------------------------------


def _build_error_payload(
    code: ErrorCode,
    message: str,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return ErrorEnvelope(
        error=ErrorBody(code=code, message=message, details=details or {})
    ).model_dump(mode="json")


def _error_json_response(
    status_code: int,
    code: ErrorCode,
    message: str,
    details: dict[str, Any] | None = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=int(status_code),
        content=_build_error_payload(code, message, details),
    )


async def _send_asgi_error(
    send: Send,
    status_code: int,
    code: ErrorCode,
    message: str,
    details: dict[str, Any] | None = None,
) -> None:
    body = json.dumps(_build_error_payload(code, message, details)).encode("utf-8")
    await send(
        {
            "type": "http.response.start",
            "status": int(status_code),
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
                (b"x-content-type-options", b"nosniff"),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body, "more_body": False})


class _BodyTooLarge(StarletteHTTPException):
    """Subclass of StarletteHTTPException so FastAPI routes re-raise it directly into 413 handler."""

    def __init__(self, detail: str = "Request body exceeds maximum allowed size.") -> None:
        super().__init__(status_code=413, detail=detail)


# ---------------------------------------------------------------------------
# Pure-ASGI Middlewares (HostOriginMiddleware OUTSIDE BodyLimitMiddleware)
# ---------------------------------------------------------------------------


def _canonicalize_hostname(raw: str) -> str:
    s = raw.strip().lower()
    if s.startswith("[") and s.endswith("]"):
        s = s[1:-1]
    try:
        return str(ipaddress.ip_address(s))
    except ValueError:
        return s


def _parse_host_header(raw_host: str) -> tuple[str, int | None] | None:
    s = raw_host.strip()
    if not s or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in s):
        return None
    if any(bad in s for bad in ("@", "/", "\\", "?", "#")):
        return None

    if s.startswith("["):
        end_idx = s.find("]")
        if end_idx <= 1:
            return None
        ip_part = s[1:end_idx]
        rest = s[end_idx + 1 :]
        try:
            canon = str(ipaddress.IPv6Address(ip_part))
        except ValueError:
            return None
        if not rest:
            return canon, None
        if not rest.startswith(":"):
            return None
        port_str = rest[1:]
        if not port_str.isdigit():
            return None
        port = int(port_str)
        if not (1 <= port <= 65535):
            return None
        return canon, port

    if s.count(":") >= 2:
        try:
            canon = str(ipaddress.IPv6Address(s))
        except ValueError:
            return None
        return canon, None

    if ":" in s:
        host_part, port_str = s.split(":", 1)
        if not host_part or not port_str.isdigit():
            return None
        port = int(port_str)
        if not (1 <= port <= 65535):
            return None
        return _canonicalize_hostname(host_part), port

    return _canonicalize_hostname(s), None


class HostOriginMiddleware:
    """Pure-ASGI localhost Host + mutating-request Origin CSRF guard (zero BaseHTTPMiddleware)."""

    def __init__(self, app: ASGIApp, *, allowed_hosts: Sequence[str]) -> None:
        self.app = app
        self._allowed_hosts: frozenset[str] = frozenset(
            _canonicalize_hostname(h) for h in allowed_hosts if str(h).strip()
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        headers: list[tuple[bytes, bytes]] = list(scope.get("headers") or ())
        host_vals = [v for k, v in headers if k.lower() == b"host"]
        if len(host_vals) != 1:
            await _send_asgi_error(send, 403, "FORBIDDEN", "Missing or duplicate Host header.")
            return

        parsed_host = _parse_host_header(host_vals[0].decode("latin-1"))
        if parsed_host is None:
            await _send_asgi_error(send, 403, "FORBIDDEN", "Malformed Host header.")
            return
        hostname, host_port = parsed_host
        if hostname not in self._allowed_hosts:
            await _send_asgi_error(send, 403, "FORBIDDEN", "Host not permitted by localhost guard.")
            return

        scheme = str(scope.get("scheme") or "http").lower()
        default_port = 443 if scheme == "https" else 80
        effective_host_port = host_port if host_port is not None else default_port

        method = str(scope.get("method") or "GET").upper()
        if method in MUTATING_METHODS:
            origin_vals = [v for k, v in headers if k.lower() == b"origin"]
            if len(origin_vals) > 1:
                await _send_asgi_error(send, 403, "FORBIDDEN", "Duplicate Origin header rejected.")
                return
            if len(origin_vals) == 1:
                origin_raw = origin_vals[0].decode("latin-1").strip()
                if not origin_raw or origin_raw.lower() == "null":
                    await _send_asgi_error(send, 403, "FORBIDDEN", "Origin header rejected.")
                    return
                if not self._origin_matches_host(origin_raw, hostname, effective_host_port):
                    await _send_asgi_error(
                        send,
                        403,
                        "FORBIDDEN",
                        "Cross-origin or malformed Origin rejected for mutating request.",
                    )
                    return

        await self.app(scope, receive, send)

    @staticmethod
    def _origin_matches_host(
        origin_raw: str,
        expected_host: str,
        expected_port: int,
    ) -> bool:
        try:
            parsed = urlsplit(origin_raw)
        except ValueError:
            return False
        orig_scheme = parsed.scheme.lower()
        if orig_scheme not in ("http", "https"):
            return False
        if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
            return False
        if parsed.path != "" or parsed.query != "" or parsed.fragment != "":
            return False
        if not parsed.hostname:
            return False
        try:
            orig_port = parsed.port
        except ValueError:
            return False
        canon_orig_host = _canonicalize_hostname(parsed.hostname)
        eff_orig_port = orig_port if orig_port is not None else (443 if orig_scheme == "https" else 80)
        return (canon_orig_host, eff_orig_port) == (expected_host, expected_port)


class BodyLimitMiddleware:
    """Pure-ASGI pre-spool & streaming request body size cap (zero BaseHTTPMiddleware)."""

    def __init__(self, app: ASGIApp, *, max_body_bytes: int = MAX_BODY_BYTES) -> None:
        self.app = app
        self.max_body_bytes = int(max_body_bytes)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        headers: list[tuple[bytes, bytes]] = list(scope.get("headers") or ())
        cl_vals = [v.decode("latin-1").strip() for k, v in headers if k.lower() == b"content-length"]
        if cl_vals:
            parsed_lengths: set[int] = set()
            for raw_cl in cl_vals:
                if not raw_cl or not raw_cl.isdigit():
                    await _send_asgi_error(
                        send, 400, "BAD_REQUEST", "Malformed Content-Length header."
                    )
                    return
                parsed_lengths.add(int(raw_cl))
            if len(parsed_lengths) != 1:
                await _send_asgi_error(
                    send, 400, "BAD_REQUEST", "Conflicting Content-Length headers."
                )
                return
            declared_len = next(iter(parsed_lengths))
            if declared_len > self.max_body_bytes:
                await _send_asgi_error(
                    send,
                    413,
                    "PAYLOAD_TOO_LARGE",
                    f"Request body exceeds {self.max_body_bytes} byte limit.",
                )
                return

        received_bytes = 0
        response_started = False

        async def limited_receive() -> Message:
            nonlocal received_bytes
            message = await receive()
            if message.get("type") == "http.request":
                chunk = message.get("body", b"")
                received_bytes += len(chunk)
                if received_bytes > self.max_body_bytes:
                    raise _BodyTooLarge(
                        f"Request body exceeds {self.max_body_bytes} byte limit."
                    )
            return message

        async def tracked_send(message: Message) -> None:
            nonlocal response_started
            if message.get("type") == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, tracked_send)
        except _BodyTooLarge as exc:
            if not response_started:
                await _send_asgi_error(send, 413, "PAYLOAD_TOO_LARGE", str(exc.detail))


# ---------------------------------------------------------------------------
# Lease-Pinned FileResponse (Native Starlette Range Support, Zero WinError 32)
# ---------------------------------------------------------------------------


class _PinnedFileResponse(FileResponse):
    """FileResponse holding an _ArtifactLease until streaming finishes (or __init__ fails)."""

    def __init__(self, lease: _ArtifactLease, **kwargs: Any) -> None:
        self._lease = lease
        try:
            super().__init__(
                path=lease.path,
                media_type=lease.media_type,
                headers=lease.headers,
                **kwargs,
            )
        except BaseException:
            self._lease.release()
            raise

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._lease.release()


# ---------------------------------------------------------------------------
# FastAPI Application Factory
# ---------------------------------------------------------------------------


def create_app(
    engine: V4InferenceEngine,
    *,
    allowed_hosts: Sequence[str] | None = DEFAULT_ALLOWED_HOSTS,
    max_body_bytes: int = MAX_BODY_BYTES,
) -> FastAPI:
    """Create the Liquid-Mania v4 Studio FastAPI app with pure-ASGI security & error handlers."""

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            engine.shutdown()

    app = FastAPI(
        title="Liquid-Mania v4.3 Studio",
        version="4.3.0",
        lifespan=lifespan,
    )

    # Pure-ASGI layering: register BodyLimitMiddleware first, then HostOriginMiddleware OUTSIDE it!
    app.add_middleware(BodyLimitMiddleware, max_body_bytes=max_body_bytes)
    if allowed_hosts is not None:
        app.add_middleware(HostOriginMiddleware, allowed_hosts=allowed_hosts)

    analyze_sem = asyncio.Semaphore(2)

    # --- Global Sanitized Exception Handlers ---

    @app.exception_handler(APIError)
    async def _api_error_handler(_request: Request, exc: APIError) -> JSONResponse:
        return _error_json_response(exc.status_code, exc.code, exc.message, exc.details)

    @app.exception_handler(RequestValidationError)
    async def _validation_error_handler(
        _request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        sanitized = [
            {
                "loc": list(err.get("loc", ())),
                "msg": str(err.get("msg", "")),
                "type": str(err.get("type", "")),
            }
            for err in exc.errors()
        ]
        return _error_json_response(
            422,
            "VALIDATION_ERROR",
            "Request validation failed.",
            {"errors": sanitized},
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http_exception_handler(
        _request: Request,
        exc: StarletteHTTPException,
    ) -> JSONResponse:
        status = int(exc.status_code)
        if status in _STATUS_TO_ERROR_CODE:
            code: ErrorCode = _STATUS_TO_ERROR_CODE[status]
        elif 400 <= status < 500:
            code = "BAD_REQUEST"
        else:
            code = "INTERNAL_ERROR"
        detail = str(exc.detail) if exc.detail else code
        return _error_json_response(status, code, detail)

    @app.exception_handler(Exception)
    async def _unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled exception in Studio API", exc_info=exc)
        return _error_json_response(500, "INTERNAL_ERROR", "Internal server error.")

    # --- Static Frontend Routes ---

    @app.get("/", include_in_schema=False)
    async def _serve_index() -> FileResponse:
        index_path = STATIC_DIR / "index_v4.html"
        if not index_path.is_file():
            raise APIError(404, "NOT_FOUND", "Studio WebUI index_v4.html not found.")
        return FileResponse(
            path=index_path,
            media_type="text/html; charset=utf-8",
            headers={
                "X-Content-Type-Options": "nosniff",
                "Cache-Control": "no-cache",
            },
        )

    @app.get("/static/{asset:path}", include_in_schema=False)
    async def _serve_static_asset(asset: str) -> FileResponse:
        media_type = STATIC_ASSET_MEDIA_TYPES.get(asset)
        if media_type is None:
            raise APIError(404, "NOT_FOUND", "Static asset not found.")
        asset_path = STATIC_DIR / asset
        if not asset_path.is_file():
            raise APIError(404, "NOT_FOUND", "Static asset not found.")
        return FileResponse(
            path=asset_path,
            media_type=media_type,
            headers={
                "X-Content-Type-Options": "nosniff",
                "Cache-Control": "no-cache",
            },
        )

    # --- REST API v4 Routes ---

    @app.get("/api/v4/info", response_model=SystemInfoResponse)
    async def _get_info() -> SystemInfoResponse:
        return engine.get_info()

    @app.post("/api/v4/model/switch", response_model=SystemInfoResponse)
    async def _switch_model(body: ModelSwitchRequest) -> SystemInfoResponse:
        return await anyio.to_thread.run_sync(engine.switch_checkpoint, body.checkpoint_name)

    @app.post("/api/v4/timing/analyze", response_model=TimingResponse)
    async def _analyze_timing(
        file: UploadFile = File(...),
        bpm_min: float = Form(70.0),
        bpm_max: float = Form(320.0),
    ) -> TimingResponse:
        if analyze_sem.locked():
            await file.close()
            raise APIError(503, "SERVICE_BUSY", "Timing analysis busy; please retry shortly.")

        async with analyze_sem:
            engine.tmp_dir.mkdir(parents=True, exist_ok=True)
            staged_path = engine.tmp_dir / f"upload_{uuid.uuid4().hex}.part"
            try:
                total_bytes = 0
                with open(staged_path, "wb") as out_fh:
                    while True:
                        chunk = await file.read(UPLOAD_CHUNK_BYTES)
                        if not chunk:
                            break
                        total_bytes += len(chunk)
                        if total_bytes > MAX_UPLOAD_BYTES:
                            raise APIError(
                                413,
                                "PAYLOAD_TOO_LARGE",
                                f"Uploaded audio file exceeds {MAX_UPLOAD_BYTES} byte limit.",
                            )
                        out_fh.write(chunk)
                filename = file.filename or "audio"
                return await anyio.to_thread.run_sync(
                    lambda: engine.analyze_timing(
                        staged_path,
                        filename,
                        bpm_min=bpm_min,
                        bpm_max=bpm_max,
                    )
                )
            finally:
                await file.close()
                with contextlib.suppress(OSError):
                    staged_path.unlink(missing_ok=True)

    @app.post("/api/v4/timing/import-osu", response_model=OsuTimingImportResponse)
    async def _import_osu_timing(
        file: UploadFile = File(...),
        audio_token: str | None = Form(default=None),
    ) -> OsuTimingImportResponse:
        try:
            buf = bytearray()
            while True:
                chunk = await file.read(64 * 1024)
                if not chunk:
                    break
                if len(buf) + len(chunk) > MAX_OSU_IMPORT_BYTES:
                    raise APIError(
                        413,
                        "PAYLOAD_TOO_LARGE",
                        "Uploaded .osu file exceeds 2 MB limit.",
                    )
                buf.extend(chunk)
            filename = file.filename or "chart.osu"
            return await anyio.to_thread.run_sync(
                lambda: engine.import_osu_timing(
                    bytes(buf),
                    filename,
                    audio_token=audio_token,
                )
            )
        finally:
            await file.close()

    @app.post("/api/v4/jobs", response_model=JobRecord)
    async def _create_job(
        body: CreateGenerationJobInput,
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ) -> JSONResponse:
        try:
            validated_key = validate_idempotency_key(idempotency_key)
        except ValueError as exc:
            raise APIError(422, "VALIDATION_ERROR", str(exc)) from exc
        status_code, record = engine.submit_job(body, idempotency_key=validated_key)
        return JSONResponse(status_code=status_code, content=record.model_dump(mode="json"))

    @app.get("/api/v4/jobs", response_model=JobListResponse)
    async def _list_jobs(
        page: int = Query(default=1, ge=1),
        page_size: int = Query(default=20, ge=1, le=100),
    ) -> JobListResponse:
        return engine.list_jobs(page=page, page_size=page_size)

    @app.get("/api/v4/jobs/{job_id}", response_model=JobRecord)
    async def _get_job(job_id: str) -> JobRecord:
        return engine.get_job(job_id)

    @app.get("/api/v4/jobs/{job_id}/osz")
    async def _download_osz(job_id: str) -> _PinnedFileResponse:
        lease = engine.acquire_osz_lease(job_id)
        return _PinnedFileResponse(lease)

    @app.get("/api/v4/jobs/{job_id}/keysound-preview")
    async def _stream_keysound_preview(
        job_id: str,
        mix: KeysoundMix = Query(default="keysound_only"),
    ) -> _PinnedFileResponse:
        lease = engine.acquire_keysound_lease(job_id, mix=mix)
        return _PinnedFileResponse(lease)

    @app.get("/api/v4/jobs/{job_id}/preview-data")
    async def _get_preview_data(job_id: str) -> _PinnedFileResponse:
        lease = engine.acquire_preview_data_lease(job_id)
        return _PinnedFileResponse(lease)

    return app


# ---------------------------------------------------------------------------
# CLI Entrypoint (`liquid-mania-v4-studio` / `python -m liquid_mania.v4.inference.web_app`)
# ---------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="liquid-mania-v4-studio",
        description="Launch the local Liquid-Mania v4 Studio inference server & WebUI.",
    )
    parser.add_argument("--checkpoint", type=Path, default=None, help="Path to v4 .pt checkpoint.")
    parser.add_argument(
        "--critic",
        type=Path,
        default=None,
        help="Optional path to CraftCriticV4 .pt checkpoint (v4.4 37ch/37d or v4.3 34ch/35d) for Best-of-N reranking.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Whitelisted directory of flat *.pt checkpoints for safe hot-switching (defaults to --checkpoint parent).",
    )
    parser.add_argument(
        "--calibration",
        type=Path,
        default=None,
        help="Optional path to train-calibrated calibration_v4*.json.",
    )
    parser.add_argument(
        "--songformer-dir",
        type=Path,
        default=Path(r"E:\liquid_mania_v4\cache\songformer"),
        help="Optional local SongFormer weights directory (gracefully falls back to structure=None if absent).",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path(r"E:\liquid_mania_v4\tmp\studio"),
        help="Working directory for uploads, jobs, and tmp (kept off C:).",
    )
    parser.add_argument(
        "--torch-home",
        type=Path,
        default=Path(r"E:\liquid_mania_v4\cache\torch"),
        help="Cache directory for Torch Hub / HuggingFace / Demucs weights (kept off C:).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Inference device ('auto', 'cuda', 'cuda:0', or 'cpu').",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Bind host (loopback enables Host/Origin security guard).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=7860,
        help="TCP port to serve the Studio WebUI on.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for Liquid-Mania v4 Studio WebUI."""
    import uvicorn

    args = _build_arg_parser().parse_args(argv)
    configure_runtime_dirs(args.work_dir, args.torch_home)

    engine = V4InferenceEngine(
        checkpoint_path=args.checkpoint,
        critic_path=args.critic,
        checkpoint_dir=args.checkpoint_dir,
        calibration_path=args.calibration,
        songformer_dir=args.songformer_dir,
        work_dir=args.work_dir,
        torch_home=args.torch_home,
        device=args.device,
    )
    is_loopback = str(args.host).strip().lower() in LOOPBACK_HOSTS
    allowed_hosts = DEFAULT_ALLOWED_HOSTS if is_loopback else None
    app = create_app(engine, allowed_hosts=allowed_hosts)
    uvicorn.run(app, host=args.host, port=int(args.port))


if __name__ == "__main__":
    main()


__all__ = [
    "BodyLimitMiddleware",
    "DEFAULT_ALLOWED_HOSTS",
    "HostOriginMiddleware",
    "LOOPBACK_HOSTS",
    "MAX_BODY_BYTES",
    "STATIC_ASSET_MEDIA_TYPES",
    "STATIC_DIR",
    "_BodyTooLarge",
    "_PinnedFileResponse",
    "create_app",
    "main",
]
