"""HTTP request authentication and non-reversible cache-scope derivation."""

from __future__ import annotations

import hmac

from fastapi import Request

from backend.app.config import auth_required, configured_api_token
from backend.app.errors import ApiFailure
from backend.app.inference.feature_cache import UNAUTHENTICATED_SCOPE_ID, derive_auth_scope_id


def verify_request_auth(request: Request) -> str:
    """Enforce bearer / API-key authentication and return a non-reversible cache scope ID."""
    if not auth_required():
        return UNAUTHENTICATED_SCOPE_ID
    expected = configured_api_token()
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
    return derive_auth_scope_id(presented)
