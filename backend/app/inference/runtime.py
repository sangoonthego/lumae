"""Single-worker CPU/GPU inference runtime with explicit worker, timeout, and cache ownership."""

from __future__ import annotations

import asyncio
from concurrent.futures import Future, ThreadPoolExecutor
import logging
from threading import Lock
import time
from typing import Any

from backend.app.config import (
    ModelPathsConfig,
    enable_warmup,
    inference_timeout_seconds,
    max_waiting_requests,
)
from backend.app.errors import ApiFailure
from backend.app.inference.adapter import CachedMomentDETRAdapter
from backend.app.inference.feature_cache import (
    UNAUTHENTICATED_SCOPE_ID,
    FeatureCacheConfig,
    VisualFeatureCache,
)
from backend.app.inference.moment_detr import load_pinned_predictor, load_predictor
from backend.app.infrastructure.device import release_cuda_cache
from backend.app.infrastructure.video import safe_unlink
from backend.app.manifest import MODEL

LOG = logging.getLogger("lumae.runtime")


class ModelRuntime:
    """Single-worker GPU/CPU inference runtime with explicit worker ownership and timeout recovery.

    Worker ownership design:
    - All inference runs on a dedicated 1-thread ThreadPoolExecutor so timed-out requests never spawn
      unbounded threads or allow concurrent GPU access.
    - When a request submits a temporary MP4 path to the worker, the worker owns temp-file cleanup
      inside its own `finally:` block. A client disconnect or HTTP timeout NEVER deletes a file while
      the underlying decoder/GPU thread is still reading it.
    - If a request times out while the worker is still running, `timed_out_inflight` becomes True:
      `/health` immediately reports HTTP 503 (unhealthy) and incoming `/api/v1/analyze` requests fail
      fast with HTTP 503 instead of piling up. Once the stuck worker exits, ownership is released and
      readiness recovers automatically; if it stays permanently wedged, `/health` signals restart.
    """

    def __init__(self, *, model_info: dict[str, Any] | None = None, predictor_loader=load_predictor) -> None:
        self._model_info = model_info or MODEL
        self._predictor_loader = predictor_loader
        self.predictor: Any = None
        self.device: str | None = None
        self.load_error: str | None = None
        self.load_seconds: float | None = None
        self.warmup_seconds: float | None = None
        self.feature_cache = VisualFeatureCache(FeatureCacheConfig.from_env())
        self._state_lock = Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lumae-worker")
        self._active_future: Future | None = None
        self._timed_out_inflight: bool = False
        self._waiting_count: int = 0

    def is_ready(self) -> bool:
        with self._state_lock:
            return self.predictor is not None and not self._timed_out_inflight

    def health_status(self) -> tuple[int, dict[str, Any]]:
        with self._state_lock:
            loaded = self.predictor is not None
            timed_out = self._timed_out_inflight
            busy = self._active_future is not None and not self._active_future.done()
            waiting = self._waiting_count
            device = self.device
            load_error = self.load_error
        if not loaded:
            return 503, {
                "status": "degraded",
                "ready": False,
                "model_loaded": False,
                "reason": "model_not_loaded",
                **({"detail": load_error} if load_error else {}),
            }
        if timed_out:
            return 503, {
                "status": "unhealthy",
                "ready": False,
                "model_loaded": True,
                "model_id": self._model_info["id"],
                "device": device,
                "reason": "worker_timeout_in_flight",
                "worker_busy": busy,
            }
        return 200, {
            "status": "ok",
            "ready": True,
            "model_loaded": True,
            "model_id": self._model_info["id"],
            "device": device,
            "worker_busy": busy,
            "waiting_requests": waiting,
            "load_seconds": self.load_seconds,
            "warmup_seconds": self.warmup_seconds,
        }

    def load(self) -> None:
        started = time.perf_counter()
        paths = ModelPathsConfig.from_env()
        try:
            mode = paths.resolve_mode()
            if paths.moment_detr_root is None or paths.checkpoint_path is None:
                raise FileNotFoundError(
                    "MOMENT_DETR_ROOT and MOMENT_DETR_CHECKPOINT must be configured for model serving"
                )
            if mode == "pinned" and self._predictor_loader is load_predictor:
                if paths.clip_source_root is None or paths.clip_weights_path is None:
                    raise FileNotFoundError(
                        "Pinned runtime mode requires LUMAE_CLIP_SOURCE_ROOT and LUMAE_CLIP_WEIGHTS_PATH in backend/.env"
                    )
                raw_predictor = load_pinned_predictor(
                    upstream_root=paths.moment_detr_root,
                    clip_source_root=paths.clip_source_root,
                    clip_weights=paths.clip_weights_path,
                    checkpoint=paths.checkpoint_path,
                    expected_ckpt_sha256=paths.expected_checkpoint_sha256,
                    expected_clip_sha256=paths.expected_clip_weights_sha256,
                    device=paths.device,
                )
            else:
                raw_predictor = self._predictor_loader(
                    paths.moment_detr_root,
                    paths.checkpoint_path,
                    expected_sha256=paths.expected_checkpoint_sha256,
                    device=paths.device,
                )
            self.feature_cache = VisualFeatureCache(FeatureCacheConfig.from_env())
            predictor = CachedMomentDETRAdapter(raw_predictor, cache=self.feature_cache)
            with self._state_lock:
                self.predictor = predictor
                self.device = str(getattr(predictor, "device", "unknown"))
                self.load_error = None
                self.load_seconds = round(time.perf_counter() - started, 3)
            LOG.info(
                "Moment-DETR predictor loaded once; mode=%s device=%s load=%.3fs cache_enabled=%s",
                mode,
                self.device,
                self.load_seconds,
                self.feature_cache.enabled,
            )
            if enable_warmup():
                self._run_warmup(predictor)
        except Exception as exc:
            with self._state_lock:
                self.predictor = None
                self.device = None
                self.load_error = f"{type(exc).__name__}"
                self.load_seconds = round(time.perf_counter() - started, 3)
            LOG.exception("Moment-DETR predictor load failed")

    def _run_warmup(self, predictor: Any) -> None:
        warmup_fn = getattr(predictor, "warmup", None)
        if not callable(warmup_fn):
            LOG.info("Predictor does not expose an isolated warmup() hook; skipping startup warm-up.")
            return
        t0 = time.perf_counter()
        try:
            warmup_fn()
            self.warmup_seconds = round(time.perf_counter() - t0, 3)
            LOG.info("Predictor warm-up completed in %.3fs", self.warmup_seconds)
        except Exception:
            LOG.exception("Predictor warm-up failed; continuing without warm-up")

    def reserve_slot(self) -> None:
        """Reserve an active or bounded waiting slot before upload/inference."""
        max_wait = max_waiting_requests()
        with self._state_lock:
            if self.predictor is None:
                raise ApiFailure(
                    "MODEL_UNAVAILABLE",
                    "Moment-DETR is not ready.",
                    retryable=True,
                    status_code=503,
                    detail_code="MODEL_NOT_READY",
                )
            if self._timed_out_inflight:
                raise ApiFailure(
                    "MODEL_UNAVAILABLE",
                    "Inference worker is recovering from a prior timeout. Retry shortly.",
                    retryable=True,
                    status_code=503,
                    detail_code="WORKER_UNHEALTHY",
                )
            active = 1 if (self._active_future is not None and not self._active_future.done()) else 0
            # Total allowed in-flight (active + queued) is 1 + max_wait.
            if active + self._waiting_count >= 1 + max_wait:
                raise ApiFailure(
                    "MODEL_UNAVAILABLE",
                    "Inference capacity reached. Please retry shortly.",
                    retryable=True,
                    status_code=429,
                    detail_code="CONCURRENCY_LIMIT",
                )
            self._waiting_count += 1

    def release_slot(self) -> None:
        with self._state_lock:
            self._waiting_count = max(0, self._waiting_count - 1)

    def _run_worker_job(
        self,
        predictor: Any,
        video_path: str,
        query_texts: list[str],
        *,
        video_sha256: str | None = None,
        auth_scope_id: str = UNAUTHENTICATED_SCOPE_ID,
        duration_seconds: float | None = None,
    ):
        try:
            if isinstance(predictor, CachedMomentDETRAdapter):
                raw, telemetry = predictor.localize_moment_with_telemetry(
                    video_path=video_path,
                    query_list=query_texts,
                    video_sha256=video_sha256,
                    auth_scope_id=auth_scope_id,
                    duration_seconds=duration_seconds,
                    sync_cuda=False,
                )
                stages = telemetry.get("stages_ms", {})
                LOG.info(
                    "Inference telemetry cache=%s visual_ms=%.2f text_ms=%.2f fwd_ms=%.2f total_ms=%.2f",
                    telemetry.get("cache_status", "unknown"),
                    float(stages.get("visual_extract_ms", 0.0)),
                    float(stages.get("clip_text_encode_ms", 0.0)),
                    float(stages.get("tef_and_forward_ms", 0.0)),
                    float(stages.get("total_ms", 0.0)),
                )
                return raw
            return predictor.localize_moment(video_path=video_path, query_list=query_texts)
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                release_cuda_cache()
                raise ApiFailure(
                    "MODEL_UNAVAILABLE",
                    "Inference GPU memory was exhausted. Retry with a shorter video or fewer queries.",
                    retryable=True,
                    status_code=503,
                    detail_code="GPU_OOM",
                ) from exc
            raise
        finally:
            safe_unlink(video_path)
            with self._state_lock:
                self._timed_out_inflight = False

    async def run_prediction(
        self,
        video_path: str,
        queries: list[dict[str, Any]],
        timeout: float | None = None,
        *,
        video_sha256: str | None = None,
        auth_scope_id: str = UNAUTHENTICATED_SCOPE_ID,
        duration_seconds: float | None = None,
    ):
        """Hand temp-file ownership to the single worker thread and enforce bounded wait timeout."""
        query_texts = [q["query"] for q in queries]
        with self._state_lock:
            if self.predictor is None:
                safe_unlink(video_path)
                raise ApiFailure(
                    "MODEL_UNAVAILABLE",
                    "Moment-DETR is not ready.",
                    retryable=True,
                    status_code=503,
                    detail_code="MODEL_NOT_READY",
                )
            if self._timed_out_inflight:
                safe_unlink(video_path)
                raise ApiFailure(
                    "MODEL_UNAVAILABLE",
                    "Inference worker is recovering from a prior timeout. Retry shortly.",
                    retryable=True,
                    status_code=503,
                    detail_code="WORKER_UNHEALTHY",
                )
            predictor = self.predictor
            worker_future = self._executor.submit(
                self._run_worker_job,
                predictor,
                video_path,
                query_texts,
                video_sha256=video_sha256,
                auth_scope_id=auth_scope_id,
                duration_seconds=duration_seconds,
            )
            self._active_future = worker_future

        # video_path is now owned exclusively by _run_worker_job's finally block.
        wrapped = asyncio.wrap_future(worker_future)
        effective_timeout = inference_timeout_seconds() if timeout is None else timeout
        try:
            return await asyncio.wait_for(asyncio.shield(wrapped), timeout=effective_timeout)
        except asyncio.TimeoutError as exc:
            with self._state_lock:
                if not worker_future.done():
                    self._timed_out_inflight = True
            LOG.error(
                "Inference exceeded %.2fs timeout; worker still active=%s",
                effective_timeout,
                not worker_future.done(),
            )
            raise ApiFailure(
                "ANALYSIS_TIMEOUT",
                f"Analysis exceeded the {int(round(effective_timeout))} second server limit.",
                retryable=True,
                status_code=504,
                detail_code="INFERENCE_TIMEOUT",
            ) from exc

    def ensure_executor(self) -> None:
        with self._state_lock:
            if getattr(self._executor, "_shutdown", False):
                self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lumae-worker")

    def diagnostics_snapshot(self) -> dict[str, Any]:
        """Return privacy-safe aggregate runtime and feature-cache diagnostics."""
        with self._state_lock:
            predictor = self.predictor
            device = self.device
            waiting = self._waiting_count
            timed_out = self._timed_out_inflight
        if isinstance(predictor, CachedMomentDETRAdapter):
            adapter_metrics = predictor.metrics_snapshot()
        else:
            adapter_metrics = {
                "backend_kind": "unwrapped",
                "requests_total": 0,
                "decode_visual_invocations": 0,
                "text_encode_invocations": 0,
                "grounding_invocations": 0,
                "passthrough_invocations": 0,
                "cache": self.feature_cache.stats(),
            }
        return {
            "schema_version": "1.0",
            "device": device,
            "waiting_requests": waiting,
            "timed_out_inflight": timed_out,
            "runtime": adapter_metrics,
        }

    def shutdown(self) -> None:
        self.feature_cache.clear()
        with self._state_lock:
            if isinstance(self.predictor, CachedMomentDETRAdapter):
                self.predictor.clear_cache()
            self._executor.shutdown(wait=False, cancel_futures=True)
