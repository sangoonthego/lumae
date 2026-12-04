"""HTTP error serialization and FastAPI exception handler registration for API v1."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from backend.app.errors import ApiFailure

LOG = logging.getLogger("lumae.api.errors")

# Frozen API v1 wire error codes; HTTP status codes + optional detail_code refine operational semantics
# while preserving strict schema 1.0 compatibility.
ERROR_STATUSES: dict[str, int] = {
    "INVALID_QUERY": 400,
    "UNSUPPORTED_VIDEO": 400,
    "VIDEO_TOO_LONG": 422,
    "MODEL_UNAVAILABLE": 503,
    "ANALYSIS_TIMEOUT": 504,
    "MALFORMED_RESPONSE": 502,
    "UNKNOWN_ERROR": 500,
}


def error_payload(failure: ApiFailure) -> dict[str, Any]:
    err: dict[str, Any] = {
        "code": failure.code,
        "message": failure.message,
        "retryable": failure.retryable,
    }
    if failure.detail_code:
        err["detail_code"] = failure.detail_code
    return {"schema_version": "1.0", "error": err}


def error_response(failure: ApiFailure, status: int | None = None) -> JSONResponse:
    http_status = status or failure.status_code or ERROR_STATUSES[failure.code]
    return JSONResponse(status_code=http_status, content=error_payload(failure))


def register_exception_handlers(app: FastAPI) -> None:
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
