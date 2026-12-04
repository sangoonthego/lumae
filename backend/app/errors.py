"""Framework-independent application error representation for LUMAE API v1."""

from __future__ import annotations


class ApiFailure(Exception):
    """Structured error carrying frozen API v1 error semantics without HTTP framework coupling."""

    def __init__(
        self,
        code: str,
        message: str,
        retryable: bool = False,
        status_code: int | None = None,
        detail_code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable
        self.status_code = status_code
        self.detail_code = detail_code
