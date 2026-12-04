"""Canonical LUMAE Python backend launcher (`npm run dev:backend`).

Explicitly loads `backend/.env` via `backend.app.config.load_backend_env()`, validates
startup configuration, checks TCP port availability, and launches uvicorn cleanly.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import socket
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.config import (  # noqa: E402
    api_host,
    api_port,
    load_backend_env,
    validate_startup_config,
)


def resolve_asgi_target() -> str:
    """Select canonical backend.app.main:app once Stage D4 lands, else backend.colab.lumae_api:app."""
    if (REPO_ROOT / "backend" / "app" / "main.py").is_file():
        return "backend.app.main:app"
    return "backend.colab.lumae_api:app"


def check_port_available(host: str, port: int) -> None:
    """Fail fast with an actionable message if the configured bind port is already occupied."""
    bind_host = "127.0.0.1" if host in {"localhost", ""} else host
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((bind_host, port))
        except OSError as exc:
            raise RuntimeError(
                f"Port {port} on {bind_host} is already in use ({exc}). "
                f"Stop the existing process or set LUMAE_API_PORT in backend/.env."
            ) from exc


def main() -> int:
    parser = argparse.ArgumentParser(description="Start the LUMAE FastAPI inference backend.")
    parser.add_argument("--env-file", default=None, help="Optional path to backend .env file")
    parser.add_argument("--host", default=None, help="Override LUMAE_API_HOST")
    parser.add_argument("--port", type=int, default=None, help="Override LUMAE_API_PORT")
    parser.add_argument("--check-only", action="store_true", help="Validate config and port, then exit")
    args = parser.parse_args()

    loaded = load_backend_env(args.env_file, override=False)
    validation = validate_startup_config(verify_hashes=False)
    if not validation.ok:
        print("[backend] Startup configuration validation FAILED:", file=sys.stderr)
        for err in validation.errors:
            print(f"  - {err}", file=sys.stderr)
        print("Run `npm run doctor` for full diagnostics.", file=sys.stderr)
        return 1

    host = args.host or api_host()
    port = args.port or api_port()
    try:
        check_port_available(host, port)
    except RuntimeError as exc:
        print(f"[backend] {exc}", file=sys.stderr)
        return 2

    target = resolve_asgi_target()
    print(
        f"[backend] Config OK (env={loaded.name if loaded else 'process-only'} | "
        f"mode={validation.resolved_mode} | device={validation.resolved_device} | "
        f"target={target} | bind=http://{host}:{port})",
        flush=True,
    )
    if args.check_only:
        return 0

    import uvicorn

    uvicorn.run(target, host=host, port=port, workers=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
