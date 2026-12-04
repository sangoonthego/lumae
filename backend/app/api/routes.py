"""FastAPI HTTP route definitions for LUMAE API v1."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import tempfile
import time
from typing import Any

from fastapi import APIRouter, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse

from backend.app.api.security import verify_request_auth
from backend.app.api.validation import validate_queries, validate_upload_metadata
from backend.app.config import max_upload_bytes, require_auth_all
from backend.app.errors import ApiFailure
from backend.app.inference.runtime import ModelRuntime
from backend.app.infrastructure.video import safe_unlink
from backend.app.services.analysis import AnalysisService

LOG = logging.getLogger("lumae.api")


def _write_chunk(handle, chunk: bytes) -> None:
    handle.write(chunk)


def build_router(
    runtime: ModelRuntime,
    analysis_service: AnalysisService,
    manifest: dict[str, Any],
) -> APIRouter:
    """Create the canonical API v1 FastAPI router wired to a single runtime and analysis service."""
    router = APIRouter()

    @router.get("/health")
    def health():
        status_code, payload = runtime.health_status()
        return JSONResponse(status_code=status_code, content=payload)

    @router.get("/api/v1/model")
    def model_info(request: Request):
        if require_auth_all():
            verify_request_auth(request)
        return manifest

    @router.get("/api/v1/diagnostics")
    def diagnostics(request: Request):
        """Protected aggregate runtime & feature-cache telemetry (never exposes private request details)."""
        verify_request_auth(request)
        return runtime.diagnostics_snapshot()

    @router.post("/api/v1/analyze")
    async def analyze(request: Request, video: UploadFile = File(...), queries: str = Form(...)):
        started = time.perf_counter()
        LOG.info("Analysis request received")
        auth_scope_id = verify_request_auth(request)
        query_items = validate_queries(queries)
        filename = validate_upload_metadata(video.filename, video.content_type)

        # Fail fast before writing upload or probing if model is unavailable or queue is saturated.
        runtime.reserve_slot()
        slot_reserved = True
        path: str | None = None
        handed_to_service = False
        try:
            byte_limit = max_upload_bytes()
            written = 0
            video_hasher = hashlib.sha256()
            with tempfile.NamedTemporaryFile(prefix="lumae_", suffix=".mp4", delete=False) as temp:
                path = temp.name
                while chunk := await video.read(1024 * 1024):
                    written += len(chunk)
                    if written > byte_limit:
                        raise ApiFailure(
                            "UNSUPPORTED_VIDEO",
                            f"Upload exceeds the {byte_limit // (1024 * 1024)} MiB size limit.",
                            retryable=False,
                            status_code=413,
                            detail_code="VIDEO_TOO_LARGE",
                        )
                    video_hasher.update(chunk)
                    await asyncio.to_thread(_write_chunk, temp, chunk)
            if written == 0:
                raise ApiFailure("UNSUPPORTED_VIDEO", "Uploaded MP4 file is empty.")
            video_sha256 = video_hasher.hexdigest()

            handed_to_service = True
            return await analysis_service.analyze_video_file(
                video_path=path,
                filename=filename,
                written_bytes=written,
                video_sha256=video_sha256,
                query_items=query_items,
                auth_scope_id=auth_scope_id,
                started_at=started,
            )
        finally:
            if slot_reserved:
                runtime.release_slot()
            await video.close()
            if path and not handed_to_service:
                safe_unlink(path)

    return router
