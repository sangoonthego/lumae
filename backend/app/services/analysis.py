"""Application orchestration for end-to-end video temporal grounding analysis."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Callable
from uuid import uuid4

from backend.app.errors import ApiFailure
from backend.app.inference.feature_cache import UNAUTHENTICATED_SCOPE_ID
from backend.app.inference.runtime import ModelRuntime
from backend.app.infrastructure import video as video_infra
from backend.app.manifest import MANIFEST
from backend.app.services.predictions import adapt_predictions, interpretation

LOG = logging.getLogger("lumae.analysis")


class AnalysisService:
    """Coordinates metadata validation, single-worker inference execution, and schema 1.0 adaptation.

    Framework-independent: accepts validated temp-file paths and structured query definitions
    rather than FastAPI `Request` or `UploadFile` objects.
    """

    def __init__(
        self,
        runtime: ModelRuntime,
        *,
        manifest: dict[str, Any] | None = None,
        probe_fn: Callable[[str, str], dict[str, Any]] | None = None,
    ) -> None:
        self._runtime = runtime
        self._manifest = manifest or MANIFEST
        self._probe_fn = probe_fn

    def _probe(self, path: str, filename: str) -> dict[str, Any]:
        fn = self._probe_fn if self._probe_fn is not None else video_infra.probe_video
        return fn(path, filename)

    async def analyze_video_file(
        self,
        *,
        video_path: str,
        filename: str,
        written_bytes: int,
        video_sha256: str,
        query_items: list[dict[str, Any]],
        auth_scope_id: str = UNAUTHENTICATED_SCOPE_ID,
        started_at: float | None = None,
    ) -> dict[str, Any]:
        """Validate MP4 duration, transfer temp-file ownership to the worker, and return schema 1.0 payload.

        Note: On any error prior to `runtime.run_prediction(...)`, this method cleans up `video_path`.
        Once `runtime.run_prediction(...)` is invoked, the worker thread owns `video_path` cleanup.
        """
        started = time.perf_counter() if started_at is None else started_at
        model_meta = self._manifest["model"]
        worker_owns_path = False
        try:
            metadata = await asyncio.to_thread(self._probe, video_path, filename)
            max_duration = model_meta["max_video_duration_seconds"]
            if metadata["duration_seconds"] > max_duration:
                raise ApiFailure(
                    "VIDEO_TOO_LONG",
                    f"Video duration exceeds the {max_duration} second model limit.",
                )
            LOG.info("Video validation time %.3fs (bytes=%d)", time.perf_counter() - started, written_bytes)

            inference_start = time.perf_counter()
            worker_owns_path = True
            raw = await self._runtime.run_prediction(
                video_path,
                query_items,
                video_sha256=video_sha256,
                auth_scope_id=auth_scope_id,
                duration_seconds=metadata["duration_seconds"],
            )
            LOG.info("Feature extraction and inference time %.3fs", time.perf_counter() - inference_start)

            interpretation_start = time.perf_counter()
            predictions = adapt_predictions(
                raw,
                query_items,
                metadata["duration_seconds"],
                temporal_resolution_seconds=model_meta["temporal_resolution_seconds"],
            )
            interpreted = interpretation(predictions, metadata["duration_seconds"])
            LOG.info(
                "Interpretation time %.3fs; total request time %.3fs",
                time.perf_counter() - interpretation_start,
                time.perf_counter() - started,
            )
            return {
                "schema_version": "1.0",
                "analysis_id": "analysis_" + uuid4().hex,
                "model": {"id": model_meta["id"], "stage": model_meta["stage"]},
                "video": metadata,
                "predictions": predictions,
                "interpretation": interpreted,
            }
        finally:
            if not worker_owns_path:
                video_infra.safe_unlink(video_path)
