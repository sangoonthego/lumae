"""API v1 request payload and upload metadata validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from backend.app.config import (
    DEFAULT_MAX_QUERIES_JSON_BYTES,
    DEFAULT_MAX_QUERY_ID_CHARS,
    max_queries_limit,
    max_query_chars,
)
from backend.app.errors import ApiFailure

INTENTS = frozenset({"hook_candidate", "demo_moment", "benefit_moment", "custom"})
ALLOWED_VIDEO_CONTENT_TYPES = frozenset({"video/mp4", "application/octet-stream"})


def validate_queries(value: str) -> list[dict[str, Any]]:
    """Validate the JSON-encoded query list sent to `POST /api/v1/analyze`."""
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


def validate_upload_metadata(filename: str | None, content_type: str | None) -> str:
    """Sanitize upload basename and enforce MP4 extension and content type."""
    safe_name = Path(filename or "").name
    if not safe_name.lower().endswith(".mp4") or content_type not in ALLOWED_VIDEO_CONTENT_TYPES:
        raise ApiFailure("UNSUPPORTED_VIDEO", "Upload an MP4 video.")
    return safe_name
