"""Temporary backward-compatibility shim for legacy `backend.colab.lumae_api` callers.

Deprecation criteria:
    Remove after V5.1 GPU verification completes on `backend.app.main:app` and all
    downstream workflows migrate off `backend.colab.lumae_api`.

Guarantees:
    - Does NOT create a second FastAPI application.
    - Does NOT create a second ModelRuntime, VisualFeatureCache, or ThreadPoolExecutor.
    - Re-exports the single canonical instances and functions from `backend.app.*`.
"""

from __future__ import annotations

from backend.app.api.errors import ERROR_STATUSES, error_payload, error_response
from backend.app.api.middleware import MaxRequestBodyMiddleware
from backend.app.api.security import verify_request_auth
from backend.app.api.validation import INTENTS, validate_queries
from backend.app.config import (
    DEFAULT_M0_CHECKPOINT_SHA256,
    DEFAULT_MAX_QUERIES,
    DEFAULT_MAX_QUERY_CHARS,
    DEFAULT_MAX_UPLOAD_BYTES,
    MULTIPART_OVERHEAD_BYTES,
    inference_timeout_seconds,
    max_queries_limit,
    max_query_chars,
    max_upload_bytes,
    max_waiting_requests,
)
from backend.app.errors import ApiFailure
from backend.app.inference.adapter import CachedMomentDETRAdapter
from backend.app.inference.feature_cache import (
    UNAUTHENTICATED_SCOPE_ID,
    FeatureCacheConfig,
    VisualFeatureCache,
    derive_auth_scope_id,
)
from backend.app.inference.moment_detr import load_predictor
from backend.app.inference.runtime import ModelRuntime
from backend.app.infrastructure.checkpoint import compute_sha256, verify_checkpoint_integrity
from backend.app.infrastructure.video import cleanup_stale_temp_files, probe_video
from backend.app.main import app, create_app, run, runtime
from backend.app.manifest import MANIFEST, MODEL
from backend.app.services.predictions import adapt_predictions, finite_number, interpretation

__all__ = [
    "ApiFailure",
    "CachedMomentDETRAdapter",
    "DEFAULT_M0_CHECKPOINT_SHA256",
    "DEFAULT_MAX_QUERIES",
    "DEFAULT_MAX_QUERY_CHARS",
    "DEFAULT_MAX_UPLOAD_BYTES",
    "ERROR_STATUSES",
    "FeatureCacheConfig",
    "INTENTS",
    "MANIFEST",
    "MODEL",
    "MULTIPART_OVERHEAD_BYTES",
    "MaxRequestBodyMiddleware",
    "ModelRuntime",
    "UNAUTHENTICATED_SCOPE_ID",
    "VisualFeatureCache",
    "adapt_predictions",
    "app",
    "cleanup_stale_temp_files",
    "compute_sha256",
    "create_app",
    "derive_auth_scope_id",
    "error_payload",
    "error_response",
    "finite_number",
    "inference_timeout_seconds",
    "interpretation",
    "load_predictor",
    "max_queries_limit",
    "max_query_chars",
    "max_upload_bytes",
    "max_waiting_requests",
    "probe_video",
    "run",
    "runtime",
    "validate_queries",
    "verify_checkpoint_integrity",
    "verify_request_auth",
]

if __name__ == "__main__":
    run()
