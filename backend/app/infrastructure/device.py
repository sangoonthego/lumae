"""Device selection and CUDA memory release utilities.

Enforces explicit device semantics: requesting `cuda` (or `cuda:N`) when CUDA is
unavailable raises RuntimeError instead of silently falling back to CPU.
"""

from __future__ import annotations


def resolve_runtime_device(requested: str = "auto") -> str:
    """Resolve `auto`, `cpu`, or `cuda[:index]` without silent GPU-to-CPU fallback."""
    import torch  # type: ignore[import-not-found]

    normalized = (requested or "auto").strip().lower()
    if normalized == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if normalized == "cpu":
        return "cpu"
    if normalized == "cuda" or normalized.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"CUDA device {requested!r} was explicitly requested, but torch.cuda.is_available() is False."
            )
        if ":" in normalized:
            idx_str = normalized.split(":", 1)[1]
            try:
                idx = int(idx_str)
            except ValueError as exc:
                raise ValueError(f"Invalid CUDA device specifier: {requested!r}") from exc
            if idx < 0 or idx >= torch.cuda.device_count():
                raise RuntimeError(
                    f"CUDA device {requested!r} is out of range (available devices: {torch.cuda.device_count()})."
                )
        return normalized
    raise ValueError(f"Unsupported LUMAE_DEVICE={requested!r}; expected 'auto', 'cpu', or 'cuda[:index]'.")


def release_cuda_cache() -> None:
    """Best-effort CUDA cache cleanup after out-of-memory conditions."""
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
