"""Canonical FastAPI composition root for the LUMAE Python inference backend.

Launch command (single serving worker):
    python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --workers 1
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.errors import register_exception_handlers
from backend.app.api.middleware import MaxRequestBodyMiddleware
from backend.app.api.routes import build_router
from backend.app.config import allowed_origins, api_host, api_port, load_backend_env
from backend.app.inference.runtime import ModelRuntime
from backend.app.infrastructure.video import cleanup_stale_temp_files
from backend.app.manifest import MANIFEST
from backend.app.services.analysis import AnalysisService


def create_app(
    runtime_instance: ModelRuntime | None = None,
    *,
    manifest: dict[str, Any] | None = None,
) -> FastAPI:
    """Assemble the FastAPI application around a single `ModelRuntime` and `AnalysisService`."""
    active_manifest = manifest or MANIFEST
    active_runtime = runtime_instance if runtime_instance is not None else ModelRuntime(model_info=active_manifest["model"])
    analysis_service = AnalysisService(active_runtime, manifest=active_manifest)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        active_runtime.ensure_executor()
        await asyncio.to_thread(cleanup_stale_temp_files)
        await asyncio.to_thread(active_runtime.load)
        try:
            yield
        finally:
            active_runtime.shutdown()

    application = FastAPI(lifespan=lifespan)
    application.state.runtime = active_runtime
    application.state.analysis_service = analysis_service
    application.state.manifest = active_manifest

    application.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins(),
        allow_methods=["GET", "POST"],
        allow_headers=["Authorization", "Content-Type", "X-LUMAE-API-Key"],
    )
    application.add_middleware(MaxRequestBodyMiddleware)
    register_exception_handlers(application)
    application.include_router(build_router(active_runtime, analysis_service, active_manifest))
    return application


# Canonical single process-wide runtime and FastAPI application instances.
runtime = ModelRuntime()
app = create_app(runtime, manifest=MANIFEST)


def run() -> None:
    """Run the canonical single-worker Uvicorn server."""
    import uvicorn

    load_backend_env()
    uvicorn.run(
        app,
        host=api_host(),
        port=api_port(),
        workers=1,
    )


if __name__ == "__main__":
    run()
