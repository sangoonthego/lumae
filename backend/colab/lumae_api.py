"""API v1 boundary for the official Moment-DETR custom-video predictor."""

from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import asynccontextmanager
import hashlib
import hmac
import json
import logging
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from threading import Lock
from unittest.mock import patch
from uuid import uuid4

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

LOG = logging.getLogger("lumae.api")
MANIFEST = json.loads(Path(__file__).with_name("model_manifest.json").read_text(encoding="utf-8"))
MODEL = MANIFEST["model"]

# Verified SHA-256 of the baseline M0 Moment-DETR checkpoint (assets/M0_pretrained.ckpt).
DEFAULT_M0_CHECKPOINT_SHA256 = "ad5facec03008800536466c7d33f9232c3db2b71a1bd445073957bd6f4d0edbf"

# Explicit binary-MiB upload and validation defaults (configurable via environment).
DEFAULT_MAX_UPLOAD_BYTES = 150 * 1024 * 1024  # 150 MiB (157,286,400 bytes)
MULTIPART_OVERHEAD_BYTES = 512 * 1024  # 512 KiB allowance for multipart headers & JSON queries
DEFAULT_MAX_QUERIES = 16
DEFAULT_MAX_QUERY_CHARS = 512
DEFAULT_MAX_QUERY_ID_CHARS = 128
DEFAULT_MAX_QUERIES_JSON_BYTES = 32 * 1024
DEFAULT_MAX_WAITING_REQUESTS = 2
DEFAULT_INFERENCE_TIMEOUT_SECONDS = 180.0
DEFAULT_FFPROBE_TIMEOUT_SECONDS = 30.0
LOCAL_BIND_HOSTS = {"127.0.0.1", "localhost", "::1"}

HOOK_EARLY_RATIO = 0.35
HOOK_MIN_CONFIDENCE = 0.50
HOOK_MIN_EARLY_OVERLAP = 0.50
SAMPLE_TOLERANCE_SECONDS = 2.0
ZERO_WIDTH_EPSILON = 1e-6
INTENTS = {"hook_candidate", "demo_moment", "benefit_moment", "custom"}

# Frozen API v1 wire error codes; HTTP status codes + optional detail_code refine operational semantics
# while preserving strict schema 1.0 compatibility.
ERROR_STATUSES = {
    "INVALID_QUERY": 400,
    "UNSUPPORTED_VIDEO": 400,
    "VIDEO_TOO_LONG": 422,
    "MODEL_UNAVAILABLE": 503,
    "ANALYSIS_TIMEOUT": 504,
    "MALFORMED_RESPONSE": 502,
    "UNKNOWN_ERROR": 500,
}


def _env_int(name: str, default: int, minimum: int = 1) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        parsed = int(raw)
        return max(minimum, parsed)
    except ValueError:
        LOG.warning("Invalid integer env %s=%r; using default %d", name, raw, default)
        return default


def _env_float(name: str, default: float, minimum: float = 0.05) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        parsed = float(raw)
        return max(minimum, parsed) if math.isfinite(parsed) else default
    except ValueError:
        LOG.warning("Invalid float env %s=%r; using default %.2f", name, raw, default)
        return default


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def max_upload_bytes() -> int:
    return _env_int("LUMAE_MAX_UPLOAD_BYTES", DEFAULT_MAX_UPLOAD_BYTES, minimum=1024)


def max_queries_limit() -> int:
    return _env_int("LUMAE_MAX_QUERIES", DEFAULT_MAX_QUERIES, minimum=1)


def max_query_chars() -> int:
    return _env_int("LUMAE_MAX_QUERY_CHARS", DEFAULT_MAX_QUERY_CHARS, minimum=1)


def max_waiting_requests() -> int:
    return _env_int("LUMAE_MAX_WAITING_REQUESTS", DEFAULT_MAX_WAITING_REQUESTS, minimum=0)


def inference_timeout_seconds() -> float:
    return _env_float("LUMAE_INFERENCE_TIMEOUT_SECONDS", DEFAULT_INFERENCE_TIMEOUT_SECONDS, minimum=0.05)


class ApiFailure(Exception):
    def __init__(
        self,
        code: str,
        message: str,
        retryable: bool = False,
        status_code: int | None = None,
        detail_code: str | None = None,
    ):
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable
        self.status_code = status_code
        self.detail_code = detail_code


def error_payload(failure: ApiFailure) -> dict:
    err: dict = {"code": failure.code, "message": failure.message, "retryable": failure.retryable}
    if failure.detail_code:
        err["detail_code"] = failure.detail_code
    return {"schema_version": "1.0", "error": err}


def error_response(failure: ApiFailure, status: int | None = None) -> JSONResponse:
    http_status = status or failure.status_code or ERROR_STATUSES[failure.code]
    return JSONResponse(status_code=http_status, content=error_payload(failure))


def _auth_required() -> bool:
    if os.getenv("LUMAE_API_TOKEN", "").strip():
        return True
    if _env_bool("LUMAE_REQUIRE_AUTH", False):
        return True
    bind_host = os.getenv("LUMAE_API_HOST", "127.0.0.1").strip().lower()
    return bind_host not in LOCAL_BIND_HOSTS


def verify_request_auth(request: Request) -> None:
    """Enforce bearer / API-key authentication whenever auth is configured or host is non-local."""
    if not _auth_required():
        return
    expected = os.getenv("LUMAE_API_TOKEN", "").strip()
    if not expected:
        raise ApiFailure(
            "MODEL_UNAVAILABLE",
            "Server authentication is required for non-local deployment, but LUMAE_API_TOKEN is not configured.",
            retryable=False,
            status_code=503,
            detail_code="AUTH_MISCONFIGURED",
        )
    auth_header = request.headers.get("authorization", "")
    presented = ""
    if auth_header.lower().startswith("bearer "):
        presented = auth_header[7:].strip()
    elif request.headers.get("x-lumae-api-key"):
        presented = request.headers.get("x-lumae-api-key", "").strip()
    if not presented or not hmac.compare_digest(presented, expected):
        raise ApiFailure(
            "MODEL_UNAVAILABLE",
            "Valid API authentication credentials are required.",
            retryable=False,
            status_code=401,
            detail_code="AUTH_REQUIRED",
        )


def validate_queries(value: str) -> list[dict]:
    if not isinstance(value, str) or len(value.encode("utf-8")) > DEFAULT_MAX_QUERIES_JSON_BYTES:
        raise ApiFailure("INVALID_QUERY", "Queries payload exceeds maximum size.")
    try:
        queries = json.loads(value)
    except (TypeError, ValueError) as exc:
        raise ApiFailure("INVALID_QUERY", "Queries must be a JSON array.") from exc
    if not isinstance(queries, list) or not queries:
        raise ApiFailure("INVALID_QUERY", "At least one query is required.")
    limit = max_queries_limit()
    if len(queries) > limit:
        raise ApiFailure("INVALID_QUERY", f"At most {limit} queries are allowed per request.")
    char_limit = max_query_chars()
    ids: set[str] = set()
    for item in queries:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str) or not item["id"].strip():
            raise ApiFailure("INVALID_QUERY", "Each query needs a non-empty id.")
        if len(item["id"]) > DEFAULT_MAX_QUERY_ID_CHARS:
            raise ApiFailure("INVALID_QUERY", f"Query id exceeds {DEFAULT_MAX_QUERY_ID_CHARS} characters.")
        if item["id"] in ids:
            raise ApiFailure("INVALID_QUERY", "Query ids must be unique.")
        ids.add(item["id"])
        if not isinstance(item.get("query"), str) or not item["query"].strip():
            raise ApiFailure("INVALID_QUERY", "Each query needs non-empty text.")
        if len(item["query"].strip()) > char_limit:
            raise ApiFailure("INVALID_QUERY", f"Query text exceeds {char_limit} characters.")
        if item.get("intent") not in INTENTS:
            raise ApiFailure("INVALID_QUERY", "Query intent is unsupported.")
    return queries


def probe_video(path: str, filename: str) -> dict:
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration:stream=codec_name,width,height,codec_type",
                "-of",
                "json",
                path,
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=DEFAULT_FFPROBE_TIMEOUT_SECONDS,
        )
        data = json.loads(result.stdout)
        video = next(s for s in data["streams"] if s.get("codec_type") == "video")
        duration = float(data["format"]["duration"])
        width, height = int(video["width"]), int(video["height"])
        codec = str(video["codec_name"])
        if not math.isfinite(duration) or duration <= 0 or width <= 0 or height <= 0 or not codec:
            raise ValueError("Invalid video metadata")
        return {
            "filename": filename,
            "duration_seconds": duration,
            "width": width,
            "height": height,
            "codec": codec,
        }
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, StopIteration, TypeError) as exc:
        raise ApiFailure("UNSUPPORTED_VIDEO", "Could not read MP4 video metadata.") from exc


def finite_number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ApiFailure("MALFORMED_RESPONSE", "Model returned non-finite or invalid values.")
    return float(value)


def adapt_predictions(raw: object, queries: list[dict], duration: float) -> list[dict]:
    """Convert raw predictor output to schema 1.0, filtering zero-width proposals and sorting by confidence.

    - Non-finite values, wrong shapes, out-of-range coordinates, or inverted intervals (start > end + eps)
      raise MALFORMED_RESPONSE (HTTP 502).
    - Degenerate zero-width proposals (|end - start| <= eps, which DETR boundary clamping can emit) are
      dropped instead of failing the entire request.
    - Valid windows are deterministically sorted by (-confidence, start, end).
    - Raw saliency scores (including negative values) are preserved verbatim.
    """
    if not isinstance(raw, list) or len(raw) != len(queries):
        raise ApiFailure("MALFORMED_RESPONSE", "Model returned an unexpected query count.")
    max_end = duration + SAMPLE_TOLERANCE_SECONDS
    result = []
    for item, query in zip(raw, queries):
        if not isinstance(item, dict) or item.get("query") != query["query"]:
            raise ApiFailure("MALFORMED_RESPONSE", "Model query output did not match the request.")
        windows_raw = item.get("pred_relevant_windows")
        saliency_raw = item.get("pred_saliency_scores")
        if not isinstance(windows_raw, list) or not isinstance(saliency_raw, list):
            raise ApiFailure("MALFORMED_RESPONSE", "Model omitted temporal output or saliency.")
        windows = []
        for row in windows_raw:
            if not isinstance(row, (list, tuple)) or len(row) != 3:
                raise ApiFailure("MALFORMED_RESPONSE", "Model returned an invalid temporal window.")
            start, end, confidence = (finite_number(x) for x in row)
            if not (0.0 <= confidence <= 1.0):
                raise ApiFailure("MALFORMED_RESPONSE", "Model returned an out-of-range confidence score.")
            if start < -ZERO_WIDTH_EPSILON or end > max_end or start > end + ZERO_WIDTH_EPSILON:
                raise ApiFailure("MALFORMED_RESPONSE", "Model returned an out-of-range temporal window.")
            start = max(0.0, start)
            if end - start <= ZERO_WIDTH_EPSILON:
                LOG.debug("Dropping degenerate zero-width proposal [%.4f, %.4f] for query %s", start, end, query["id"])
                continue
            windows.append({"start": start, "end": end, "confidence": confidence})
        windows.sort(key=lambda w: (-w["confidence"], w["start"], w["end"]))
        saliency = [finite_number(x) for x in saliency_raw]
        result.append(
            {
                "query_id": query["id"],
                "intent": query["intent"],
                "query": query["query"],
                "windows": windows,
                "raw_saliency_scores": saliency,
                "saliency_clip_duration_seconds": MODEL["temporal_resolution_seconds"],
            }
        )
    return result


def interpretation(predictions: list[dict], duration: float) -> dict:
    hook = None
    demo = None
    benefit = None
    for prediction in predictions:
        windows = prediction["windows"]
        intent = prediction["intent"]
        if intent == "hook_candidate" and hook is None:
            for window in windows:
                overlap = max(0.0, min(window["end"], duration * HOOK_EARLY_RATIO) - window["start"])
                span = window["end"] - window["start"]
                if window["confidence"] >= HOOK_MIN_CONFIDENCE and span > 0 and (overlap / span) >= HOOK_MIN_EARLY_OVERLAP:
                    hook = window.copy()
                    break
        if intent == "demo_moment" and demo is None and windows:
            demo = {"provenance": "MODEL_OUTPUT", **windows[0]}
        if intent == "benefit_moment" and benefit is None and windows:
            benefit = {"provenance": "MODEL_OUTPUT", **windows[0]}
    core = None
    if demo and benefit:
        start, end = max(demo["start"], benefit["start"]), min(demo["end"], benefit["end"])
        if start < end:
            core = {"provenance": "DERIVED", "start": start, "end": end}
    return {
        "hook": {
            "provenance": "HEURISTIC",
            "status": "detected" if hook else "not_confidently_detected",
            "candidate": hook,
        },
        "demo_moment": demo,
        "result_moment": benefit,
        "core_action_region": core,
    }


def compute_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_checkpoint_integrity(checkpoint: Path, expected_sha256: str) -> str:
    expected = expected_sha256.strip().lower()
    if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
        raise ValueError("Expected checkpoint SHA-256 digest is missing or malformed.")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint}")
    actual = compute_sha256(checkpoint)
    if not hmac.compare_digest(actual, expected):
        raise ValueError(f"Checkpoint SHA-256 mismatch: expected {expected[:12]}..., got {actual[:12]}...")
    return actual


def load_predictor(root: Path, checkpoint: Path, expected_sha256: str | None = None):
    """Load official predictor using SHA-256 verification and safe weights_only=True deserialization.

    Never silently downgrades to weights_only=False. Only argparse.Namespace is allowlisted
    via torch.serialization.safe_globals for the verified checkpoint path.
    """
    if not root.is_dir() or not checkpoint.is_file():
        raise FileNotFoundError("Moment-DETR root or trusted checkpoint is unavailable")
    digest = expected_sha256 or os.getenv("LUMAE_CHECKPOINT_SHA256", DEFAULT_M0_CHECKPOINT_SHA256)
    verify_checkpoint_integrity(checkpoint, digest)

    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    from run_on_video import model_utils, run  # type: ignore[import-not-found]
    import torch  # type: ignore[import-not-found]

    original_builder = run.build_inference_model
    original_load = torch.load
    trusted_path = checkpoint.resolve()

    def safe_builder(path, **kwargs):
        def safe_scoped_load(candidate, *args, **load_kwargs):
            if Path(candidate).resolve() != trusted_path:
                raise ValueError("Unexpected checkpoint path during predictor initialization")
            load_kwargs["weights_only"] = True
            with torch.serialization.safe_globals([argparse.Namespace]):
                return original_load(candidate, *args, **load_kwargs)

        with patch.object(model_utils.torch, "load", side_effect=safe_scoped_load):
            return original_builder(path, **kwargs)

    with patch.object(run, "build_inference_model", side_effect=safe_builder):
        predictor = run.MomentDETRPredictor(
            ckpt_path=str(trusted_path),
            device="cuda" if torch.cuda.is_available() else "cpu",
        )
    # Enforce eval() explicitly: upstream run_on_video/clip/clip.py returns non-JIT CLIP in train mode.
    if hasattr(predictor, "model") and callable(getattr(predictor.model, "eval", None)):
        predictor.model.eval()
    clip_wrap = getattr(predictor, "clip_extractor", None)
    clip_mod = getattr(clip_wrap, "clip_extractor", None)
    if clip_mod is not None and callable(getattr(clip_mod, "eval", None)):
        clip_mod.eval()
    return predictor


def _safe_unlink(path: str | None) -> None:
    if not path:
        return
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
    except OSError as exc:
        LOG.warning("Failed to remove temporary upload %s: %s", path, exc)


def cleanup_stale_temp_files(temp_dir: str | None = None) -> int:
    """Remove leftover lumae_*.mp4 files from prior crashed runs on startup."""
    target = Path(temp_dir or tempfile.gettempdir())
    removed = 0
    if not target.is_dir():
        return 0
    for candidate in target.glob("lumae_*.mp4"):
        if candidate.is_file():
            try:
                candidate.unlink()
                removed += 1
            except OSError:
                pass
    if removed:
        LOG.info("Removed %d stale temporary upload file(s) from %s", removed, target)
    return removed


def _release_cuda_cache() -> None:
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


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

    def __init__(self):
        self.predictor = None
        self.device: str | None = None
        self.load_error: str | None = None
        self.load_seconds: float | None = None
        self.warmup_seconds: float | None = None
        self._state_lock = Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lumae-worker")
        self._active_future: Future | None = None
        self._timed_out_inflight: bool = False
        self._waiting_count: int = 0

    def is_ready(self) -> bool:
        with self._state_lock:
            return self.predictor is not None and not self._timed_out_inflight

    def health_status(self) -> tuple[int, dict]:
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
                "model_id": MODEL["id"],
                "device": device,
                "reason": "worker_timeout_in_flight",
                "worker_busy": busy,
            }
        return 200, {
            "status": "ok",
            "ready": True,
            "model_loaded": True,
            "model_id": MODEL["id"],
            "device": device,
            "worker_busy": busy,
            "waiting_requests": waiting,
            "load_seconds": self.load_seconds,
            "warmup_seconds": self.warmup_seconds,
        }

    def load(self) -> None:
        started = time.perf_counter()
        root = Path(os.getenv("MOMENT_DETR_ROOT", "/content/moment_detr"))
        checkpoint = Path(
            os.getenv("MOMENT_DETR_CHECKPOINT", str(root / "run_on_video/moment_detr_ckpt/model_best.ckpt"))
        )
        expected_sha = os.getenv("LUMAE_CHECKPOINT_SHA256", DEFAULT_M0_CHECKPOINT_SHA256)
        try:
            predictor = load_predictor(root, checkpoint, expected_sha256=expected_sha)
            with self._state_lock:
                self.predictor = predictor
                self.device = getattr(predictor, "device", "unknown")
                self.load_error = None
                self.load_seconds = round(time.perf_counter() - started, 3)
            LOG.info("Moment-DETR predictor loaded once; device=%s load=%.3fs", self.device, self.load_seconds)
            if _env_bool("LUMAE_ENABLE_WARMUP", False):
                self._run_warmup(predictor)
        except Exception as exc:
            with self._state_lock:
                self.predictor = None
                self.device = None
                self.load_error = f"{type(exc).__name__}"
                self.load_seconds = round(time.perf_counter() - started, 3)
            LOG.exception("Moment-DETR predictor load failed")

    def _run_warmup(self, predictor) -> None:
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

    def _run_worker_job(self, predictor, video_path: str, query_texts: list[str]):
        try:
            return predictor.localize_moment(video_path=video_path, query_list=query_texts)
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                _release_cuda_cache()
                raise ApiFailure(
                    "MODEL_UNAVAILABLE",
                    "Inference GPU memory was exhausted. Retry with a shorter video or fewer queries.",
                    retryable=True,
                    status_code=503,
                    detail_code="GPU_OOM",
                ) from exc
            raise
        finally:
            _safe_unlink(video_path)
            with self._state_lock:
                self._timed_out_inflight = False

    async def run_prediction(self, video_path: str, queries: list[dict], timeout: float | None = None):
        """Hand temp-file ownership to the single worker thread and enforce bounded wait timeout."""
        query_texts = [q["query"] for q in queries]
        with self._state_lock:
            if self.predictor is None:
                _safe_unlink(video_path)
                raise ApiFailure(
                    "MODEL_UNAVAILABLE",
                    "Moment-DETR is not ready.",
                    retryable=True,
                    status_code=503,
                    detail_code="MODEL_NOT_READY",
                )
            if self._timed_out_inflight:
                _safe_unlink(video_path)
                raise ApiFailure(
                    "MODEL_UNAVAILABLE",
                    "Inference worker is recovering from a prior timeout. Retry shortly.",
                    retryable=True,
                    status_code=503,
                    detail_code="WORKER_UNHEALTHY",
                )
            predictor = self.predictor
            worker_future = self._executor.submit(self._run_worker_job, predictor, video_path, query_texts)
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
            LOG.error("Inference exceeded %.2fs timeout; worker still active=%s", effective_timeout, not worker_future.done())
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

    def shutdown(self) -> None:
        with self._state_lock:
            self._executor.shutdown(wait=False, cancel_futures=True)


runtime = ModelRuntime()


class MaxRequestBodyMiddleware:
    """ASGI middleware rejecting oversized POST /api/v1/analyze payloads before multipart buffering."""

    def __init__(self, app_asgi):
        self.app = app_asgi

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http" or scope.get("method") != "POST" or scope.get("path") != "/api/v1/analyze":
            await self.app(scope, receive, send)
            return

        limit = max_upload_bytes() + MULTIPART_OVERHEAD_BYTES
        headers = {k.lower(): v for k, v in scope.get("headers", [])}
        content_length_raw = headers.get(b"content-length")
        if content_length_raw is not None:
            try:
                content_length = int(content_length_raw.decode("ascii"))
            except (UnicodeDecodeError, ValueError):
                content_length = -1
            if content_length > limit:
                resp = error_response(
                    ApiFailure(
                        "UNSUPPORTED_VIDEO",
                        f"Upload exceeds the {max_upload_bytes() // (1024 * 1024)} MiB size limit.",
                        retryable=False,
                        status_code=413,
                        detail_code="VIDEO_TOO_LARGE",
                    )
                )
                await resp(scope, receive, send)
                return

        received = 0
        exceeded_failure: ApiFailure | None = None

        async def limited_receive():
            nonlocal received, exceeded_failure
            message = await receive()
            if message.get("type") == "http.request":
                body = message.get("body", b"")
                received += len(body)
                if received > limit:
                    exceeded_failure = ApiFailure(
                        "UNSUPPORTED_VIDEO",
                        f"Upload exceeds the {max_upload_bytes() // (1024 * 1024)} MiB size limit.",
                        retryable=False,
                        status_code=413,
                        detail_code="VIDEO_TOO_LARGE",
                    )
                    raise exceeded_failure
            return message

        async def guarded_send(message):
            # Suppress Starlette/FastAPI's generic 400 multipart-parse error when we aborted the stream for 413.
            if exceeded_failure is not None:
                return
            await send(message)

        try:
            await self.app(scope, limited_receive, guarded_send)
        except ApiFailure:
            if exceeded_failure is None:
                raise
        if exceeded_failure is not None:
            resp = error_response(exceeded_failure)
            await resp(scope, receive, send)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    runtime.ensure_executor()
    await asyncio.to_thread(cleanup_stale_temp_files)
    await asyncio.to_thread(runtime.load)
    try:
        yield
    finally:
        runtime.shutdown()


app = FastAPI(lifespan=lifespan)
origins = [
    x.strip()
    for x in os.getenv("LUMAE_ALLOWED_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(",")
    if x.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type", "X-LUMAE-API-Key"],
)
app.add_middleware(MaxRequestBodyMiddleware)


@app.exception_handler(ApiFailure)
async def api_failure_handler(_request: Request, failure: ApiFailure):
    return error_response(failure)


@app.exception_handler(RequestValidationError)
async def request_validation_handler(_request: Request, _failure: RequestValidationError):
    return error_response(ApiFailure("INVALID_QUERY", "Required multipart fields are missing or invalid."), 422)


@app.exception_handler(Exception)
async def unexpected_handler(_request: Request, failure: Exception):
    LOG.exception("Unexpected API failure", exc_info=failure)
    return error_response(ApiFailure("UNKNOWN_ERROR", "Analysis failed unexpectedly.", True))


@app.get("/health")
def health():
    status_code, payload = runtime.health_status()
    return JSONResponse(status_code=status_code, content=payload)


@app.get("/api/v1/model")
def model_info(request: Request):
    if _env_bool("LUMAE_REQUIRE_AUTH_ALL", False):
        verify_request_auth(request)
    return MANIFEST


def _write_chunk(handle, chunk: bytes) -> None:
    handle.write(chunk)


@app.post("/api/v1/analyze")
async def analyze(request: Request, video: UploadFile = File(...), queries: str = Form(...)):
    started = time.perf_counter()
    LOG.info("Analysis request received")
    verify_request_auth(request)
    query_items = validate_queries(queries)
    filename = Path(video.filename or "").name
    if not filename.lower().endswith(".mp4") or video.content_type not in ("video/mp4", "application/octet-stream"):
        raise ApiFailure("UNSUPPORTED_VIDEO", "Upload an MP4 video.")

    # Fail fast before writing upload or probing if model is unavailable or queue is saturated.
    runtime.reserve_slot()
    slot_reserved = True
    path: str | None = None
    worker_owns_path = False
    try:
        byte_limit = max_upload_bytes()
        written = 0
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
                await asyncio.to_thread(_write_chunk, temp, chunk)
        if written == 0:
            raise ApiFailure("UNSUPPORTED_VIDEO", "Uploaded MP4 file is empty.")

        metadata = await asyncio.to_thread(probe_video, path, filename)
        if metadata["duration_seconds"] > MODEL["max_video_duration_seconds"]:
            raise ApiFailure("VIDEO_TOO_LONG", "Video duration exceeds the 150 second model limit.")
        LOG.info("Video validation time %.3fs (bytes=%d)", time.perf_counter() - started, written)

        inference_start = time.perf_counter()
        worker_owns_path = True
        raw = await runtime.run_prediction(path, query_items)
        LOG.info("Feature extraction and inference time %.3fs", time.perf_counter() - inference_start)

        interpretation_start = time.perf_counter()
        predictions = adapt_predictions(raw, query_items, metadata["duration_seconds"])
        interpreted = interpretation(predictions, metadata["duration_seconds"])
        LOG.info(
            "Interpretation time %.3fs; total request time %.3fs",
            time.perf_counter() - interpretation_start,
            time.perf_counter() - started,
        )
        return {
            "schema_version": "1.0",
            "analysis_id": "analysis_" + uuid4().hex,
            "model": {"id": MODEL["id"], "stage": MODEL["stage"]},
            "video": metadata,
            "predictions": predictions,
            "interpretation": interpreted,
        }
    finally:
        if slot_reserved:
            runtime.release_slot()
        await video.close()
        if path and not worker_owns_path:
            _safe_unlink(path)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.getenv("LUMAE_API_HOST", "127.0.0.1"),
        port=int(os.getenv("LUMAE_API_PORT", "8000")),
        workers=1,
    )
