"""Canonical environment configuration, dotenv loading, and startup validation for the LUMAE backend.

Environment-independent by design: no hardcoded Google Colab `/content/` paths or
Windows drive letters are required for normal local CPU/GPU or remote GPU execution.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import math
import os
from pathlib import Path
import shutil
from typing import Any

from backend.app.infrastructure.checkpoint import verify_checkpoint_integrity
from backend.app.infrastructure.device import resolve_runtime_device

LOG = logging.getLogger("lumae.config")

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BACKEND_ENV_FILE = REPO_ROOT / "backend" / ".env"

# Verified SHA-256 digests of the approved M0 Moment-DETR checkpoint and CLIP ViT-B/32 weights.
DEFAULT_M0_CHECKPOINT_SHA256 = "ad5facec03008800536466c7d33f9232c3db2b71a1bd445073957bd6f4d0edbf"
DEFAULT_CLIP_WEIGHTS_SHA256 = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"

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
DEFAULT_FFMPEG_TIMEOUT_SECONDS = 60.0
DEFAULT_API_HOST = "127.0.0.1"
DEFAULT_API_PORT = 8000
DEFAULT_ALLOWED_ORIGINS = "http://localhost:3000,http://127.0.0.1:3000"
DEFAULT_DEVICE = "auto"
DEFAULT_RUNTIME_MODE = "auto"

LOCAL_BIND_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
VALID_RUNTIME_MODES = frozenset({"auto", "official", "pinned"})


def parse_dotenv_lines(text: str) -> dict[str, str]:
    """Parse standard .env KEY=VALUE lines (zero external dependencies)."""
    parsed: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key or any(ch.isspace() for ch in key):
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        parsed[key] = value
    return parsed


def load_backend_env(env_file: str | os.PathLike[str] | None = None, *, override: bool = False) -> Path | None:
    """Explicitly load backend environment variables from a .env file.

    Precedence:
    1. Existing process environment variables ALWAYS win unless override=True.
    2. Explicit `env_file` argument, else `LUMAE_BACKEND_ENV_FILE`, else `backend/.env`.
    Returns the loaded Path if found, or None if no file exists or loading is disabled.
    """
    if env_file is None and env_bool("LUMAE_DISABLE_DOTENV", False):
        return None
    candidate_raw = str(env_file) if env_file is not None else os.getenv("LUMAE_BACKEND_ENV_FILE", "").strip()
    target = Path(candidate_raw) if candidate_raw else DEFAULT_BACKEND_ENV_FILE
    if not target.is_absolute():
        target = (REPO_ROOT / target).resolve()
    if not target.is_file():
        return None

    values = parse_dotenv_lines(target.read_text(encoding="utf-8"))
    for key, value in values.items():
        if override or key not in os.environ:
            os.environ[key] = value
    return target


def _resolve_repo_path(raw: str) -> Path | None:
    cleaned = raw.strip()
    if not cleaned:
        return None
    p = Path(cleaned)
    return p if p.is_absolute() else (REPO_ROOT / p).resolve()


def env_int(name: str, default: int, minimum: int = 1) -> int:
    """Parse an integer environment variable with lower-bound clamping."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        parsed = int(raw)
        return max(minimum, parsed)
    except ValueError:
        LOG.warning("Invalid integer env %s=%r; using default %d", name, raw, default)
        return default


def env_float(name: str, default: float, minimum: float = 0.05) -> float:
    """Parse a finite float environment variable with lower-bound clamping."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        parsed = float(raw)
        return max(minimum, parsed) if math.isfinite(parsed) else default
    except ValueError:
        LOG.warning("Invalid float env %s=%r; using default %.2f", name, raw, default)
        return default


def env_bool(name: str, default: bool = False) -> bool:
    """Parse a boolean environment variable."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def max_upload_bytes() -> int:
    return env_int("LUMAE_MAX_UPLOAD_BYTES", DEFAULT_MAX_UPLOAD_BYTES, minimum=1024)


def max_queries_limit() -> int:
    return env_int("LUMAE_MAX_QUERIES", DEFAULT_MAX_QUERIES, minimum=1)


def max_query_chars() -> int:
    return env_int("LUMAE_MAX_QUERY_CHARS", DEFAULT_MAX_QUERY_CHARS, minimum=1)


def max_waiting_requests() -> int:
    return env_int("LUMAE_MAX_WAITING_REQUESTS", DEFAULT_MAX_WAITING_REQUESTS, minimum=0)


def inference_timeout_seconds() -> float:
    return env_float("LUMAE_INFERENCE_TIMEOUT_SECONDS", DEFAULT_INFERENCE_TIMEOUT_SECONDS, minimum=0.05)


def api_host() -> str:
    return os.getenv("LUMAE_API_HOST", DEFAULT_API_HOST).strip() or DEFAULT_API_HOST


def api_port() -> int:
    return env_int("LUMAE_API_PORT", DEFAULT_API_PORT, minimum=1)


def allowed_origins() -> list[str]:
    raw = os.getenv("LUMAE_ALLOWED_ORIGINS", DEFAULT_ALLOWED_ORIGINS)
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


def auth_required() -> bool:
    """Determine whether API authentication must be enforced for the current deployment."""
    if os.getenv("LUMAE_API_TOKEN", "").strip():
        return True
    if env_bool("LUMAE_REQUIRE_AUTH", False):
        return True
    return api_host().lower() not in LOCAL_BIND_HOSTS


def require_auth_all() -> bool:
    return env_bool("LUMAE_REQUIRE_AUTH_ALL", False)


def configured_api_token() -> str:
    return os.getenv("LUMAE_API_TOKEN", "").strip()


def requested_device() -> str:
    return os.getenv("LUMAE_DEVICE", DEFAULT_DEVICE).strip() or DEFAULT_DEVICE


def requested_runtime_mode() -> str:
    return (os.getenv("LUMAE_RUNTIME_MODE", DEFAULT_RUNTIME_MODE).strip() or DEFAULT_RUNTIME_MODE).lower()


def enable_warmup() -> bool:
    return env_bool("LUMAE_ENABLE_WARMUP", False)


def expected_checkpoint_sha256() -> str:
    return os.getenv("LUMAE_CHECKPOINT_SHA256", DEFAULT_M0_CHECKPOINT_SHA256).strip()


def expected_clip_weights_sha256() -> str:
    return os.getenv("LUMAE_CLIP_WEIGHTS_SHA256", DEFAULT_CLIP_WEIGHTS_SHA256).strip()


def clip_source_root() -> Path | None:
    return _resolve_repo_path(os.getenv("LUMAE_CLIP_SOURCE_ROOT", ""))


def clip_weights_path() -> Path | None:
    return _resolve_repo_path(os.getenv("LUMAE_CLIP_WEIGHTS_PATH", ""))


@dataclass(frozen=True)
class ModelPathsConfig:
    """Resolved model asset configuration loaded from environment variables."""

    moment_detr_root: Path | None
    checkpoint_path: Path | None
    expected_checkpoint_sha256: str
    device: str
    runtime_mode: str = DEFAULT_RUNTIME_MODE
    clip_source_root: Path | None = None
    clip_weights_path: Path | None = None
    expected_clip_weights_sha256: str = DEFAULT_CLIP_WEIGHTS_SHA256

    @classmethod
    def from_env(cls) -> ModelPathsConfig:
        root = _resolve_repo_path(os.getenv("MOMENT_DETR_ROOT", ""))
        ckpt_raw = os.getenv("MOMENT_DETR_CHECKPOINT", "").strip()
        if ckpt_raw:
            checkpoint = _resolve_repo_path(ckpt_raw)
        elif root is not None:
            checkpoint = root / "run_on_video" / "moment_detr_ckpt" / "model_best.ckpt"
        else:
            checkpoint = None

        return cls(
            moment_detr_root=root,
            checkpoint_path=checkpoint,
            expected_checkpoint_sha256=expected_checkpoint_sha256(),
            device=requested_device(),
            runtime_mode=requested_runtime_mode(),
            clip_source_root=clip_source_root(),
            clip_weights_path=clip_weights_path(),
            expected_clip_weights_sha256=expected_clip_weights_sha256(),
        )

    def resolve_mode(self) -> str:
        """Resolve 'official' vs 'pinned' predictor mode from config and verified paths."""
        if self.runtime_mode not in VALID_RUNTIME_MODES:
            raise ValueError(
                f"Unsupported LUMAE_RUNTIME_MODE={self.runtime_mode!r}; expected 'auto', 'official', or 'pinned'."
            )
        if self.runtime_mode != "auto":
            return self.runtime_mode
        if self.moment_detr_root is not None and (self.moment_detr_root / "run_on_video" / "run.py").is_file():
            return "official"
        if (
            self.moment_detr_root is not None
            and (self.moment_detr_root / "moment_detr" / "model.py").is_file()
            and self.clip_source_root is not None
            and (self.clip_source_root / "run_on_video" / "clip" / "clip.py").is_file()
            and self.clip_weights_path is not None
            and self.clip_weights_path.is_file()
        ):
            return "pinned"
        return "official"


@dataclass
class StartupValidationResult:
    ok: bool
    resolved_mode: str | None = None
    resolved_device: str | None = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)


def validate_startup_config(*, verify_hashes: bool = False) -> StartupValidationResult:
    """Validate backend configuration with actionable diagnostics and zero secret exposure."""
    result = StartupValidationResult(ok=True)
    host = api_host()
    port = api_port()
    token_set = bool(configured_api_token())
    req_auth = auth_required()

    if port < 1 or port > 65535:
        result.errors.append(f"LUMAE_API_PORT={port} is out of valid TCP port range (1-65535).")

    if req_auth and not token_set:
        result.errors.append(
            f"Authentication is required (LUMAE_API_HOST={host!r} or LUMAE_REQUIRE_AUTH=true), "
            "but LUMAE_API_TOKEN is empty. Set LUMAE_API_TOKEN or bind LUMAE_API_HOST=127.0.0.1 for local development."
        )

    # Validate explicit device resolution (never silently fall back from cuda -> cpu)
    try:
        result.resolved_device = resolve_runtime_device(requested_device())
    except Exception as exc:
        result.errors.append(str(exc))

    # Validate ffmpeg/ffprobe
    ffmpeg_bin = shutil.which("ffmpeg")
    ffprobe_bin = shutil.which("ffprobe")
    if not ffmpeg_bin:
        result.errors.append("ffmpeg executable not found on PATH. Install ffmpeg before starting the backend.")
    if not ffprobe_bin:
        result.errors.append("ffprobe executable not found on PATH. Install ffmpeg/ffprobe before starting the backend.")

    # Validate model paths & runtime mode
    paths = ModelPathsConfig.from_env()
    try:
        mode = paths.resolve_mode()
        result.resolved_mode = mode
    except ValueError as exc:
        result.errors.append(str(exc))
        mode = None

    if paths.moment_detr_root is None or not paths.moment_detr_root.is_dir():
        result.errors.append(
            f"MOMENT_DETR_ROOT is missing or not a directory ({paths.moment_detr_root}). "
            "Set MOMENT_DETR_ROOT in backend/.env."
        )
    elif mode == "official" and not (paths.moment_detr_root / "run_on_video" / "run.py").is_file():
        result.errors.append(
            f"Official mode requires {paths.moment_detr_root / 'run_on_video' / 'run.py'}, which was not found. "
            "For local development without a full jayleicn/moment_detr clone, set LUMAE_RUNTIME_MODE=pinned with "
            "LUMAE_CLIP_SOURCE_ROOT and LUMAE_CLIP_WEIGHTS_PATH in backend/.env."
        )
    elif mode == "pinned":
        if not (paths.moment_detr_root / "moment_detr" / "model.py").is_file():
            result.errors.append(
                f"Pinned mode requires {paths.moment_detr_root / 'moment_detr' / 'model.py'}, which was not found."
            )
        if paths.clip_source_root is None or not (paths.clip_source_root / "run_on_video" / "clip" / "clip.py").is_file():
            result.errors.append(
                f"Pinned mode requires LUMAE_CLIP_SOURCE_ROOT containing run_on_video/clip/clip.py "
                f"(got {paths.clip_source_root})."
            )
        if paths.clip_weights_path is None or not paths.clip_weights_path.is_file():
            result.errors.append(
                f"Pinned mode requires LUMAE_CLIP_WEIGHTS_PATH pointing to ViT-B-32.pt "
                f"(got {paths.clip_weights_path})."
            )
        elif verify_hashes:
            try:
                verify_checkpoint_integrity(paths.clip_weights_path, paths.expected_clip_weights_sha256)
            except Exception as exc:
                result.errors.append(f"CLIP weights integrity check failed: {exc}")

    if paths.checkpoint_path is None or not paths.checkpoint_path.is_file():
        result.errors.append(
            f"MOMENT_DETR_CHECKPOINT is missing or not a file ({paths.checkpoint_path}). "
            "Set MOMENT_DETR_CHECKPOINT in backend/.env."
        )
    else:
        sha = paths.expected_checkpoint_sha256.lower()
        if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
            result.errors.append("LUMAE_CHECKPOINT_SHA256 must be a valid 64-character lowercase hex digest.")
        elif verify_hashes:
            try:
                verify_checkpoint_integrity(paths.checkpoint_path, sha)
            except Exception as exc:
                result.errors.append(f"Checkpoint integrity check failed: {exc}")

    result.ok = len(result.errors) == 0
    result.details = {
        "host": host,
        "port": port,
        "auth_required": req_auth,
        "api_token_configured": token_set,
        "runtime_mode": result.resolved_mode,
        "device": result.resolved_device,
        "moment_detr_root": str(paths.moment_detr_root) if paths.moment_detr_root else None,
        "checkpoint_path": str(paths.checkpoint_path) if paths.checkpoint_path else None,
        "clip_source_root": str(paths.clip_source_root) if paths.clip_source_root else None,
        "clip_weights_path": str(paths.clip_weights_path) if paths.clip_weights_path else None,
        "ffmpeg_found": bool(ffmpeg_bin),
        "ffprobe_found": bool(ffprobe_bin),
    }
    return result
