"""ASGI request-size middleware protecting `POST /api/v1/analyze` at ingress and during streaming."""

from __future__ import annotations

from backend.app import config
from backend.app.api.errors import error_response
from backend.app.errors import ApiFailure


class MaxRequestBodyMiddleware:
    """ASGI middleware rejecting oversized POST /api/v1/analyze payloads before multipart buffering."""

    def __init__(self, app_asgi) -> None:
        self.app = app_asgi

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http" or scope.get("method") != "POST" or scope.get("path") != "/api/v1/analyze":
            await self.app(scope, receive, send)
            return

        upload_limit = config.max_upload_bytes()
        limit = upload_limit + config.MULTIPART_OVERHEAD_BYTES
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
                        f"Upload exceeds the {upload_limit // (1024 * 1024)} MiB size limit.",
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
                        f"Upload exceeds the {upload_limit // (1024 * 1024)} MiB size limit.",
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
