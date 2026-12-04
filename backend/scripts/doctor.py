"""Lightweight environment preflight & diagnostics CLI for LUMAE (`npm run doctor`).

Validates frontend `.env.local`, Next.js server proxy settings, secret hygiene,
gitignore protection, Python `backend/.env`, device/CUDA availability, checkpoint
and CLIP weights integrity, ffmpeg/ffprobe, and local TCP port availability.
Never prints secret token values.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
from typing import Any
from urllib.parse import urlparse

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.config import (  # noqa: E402
    DEFAULT_BACKEND_ENV_FILE,
    LOCAL_BIND_HOSTS,
    api_host,
    api_port,
    load_backend_env,
    parse_dotenv_lines,
    validate_startup_config,
)


def _is_local_url(url: str) -> bool:
    try:
        parsed = urlparse(url)
        return parsed.scheme in {"http", "https"} and (parsed.hostname or "").lower() in LOCAL_BIND_HOSTS
    except Exception:
        return False


def _is_valid_http_url(url: str) -> bool:
    try:
        parsed = urlparse(url)
        return parsed.scheme in {"http", "https"} and bool(parsed.netloc)
    except Exception:
        return False


def _port_in_use(host: str, port: int) -> bool:
    bind_host = "127.0.0.1" if host in {"0.0.0.0", "::", "localhost"} else host
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((bind_host, port)) == 0


def _git_is_ignored(rel_path: str) -> bool | None:
    try:
        proc = subprocess.run(
            ["git", "check-ignore", "-q", rel_path],
            cwd=str(REPO_ROOT),
            capture_output=True,
            timeout=5,
        )
        return proc.returncode == 0
    except Exception:
        return None


def _inspect_frontend_env(frontend_env_path: Path) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    file_vars: dict[str, str] = {}
    if frontend_env_path.is_file():
        file_vars = parse_dotenv_lines(frontend_env_path.read_text(encoding="utf-8"))
    else:
        warnings.append(
            f"Frontend env file {frontend_env_path.name} not found. Copy .env.example to .env.local to enable real inference."
        )

    def get_var(name: str) -> str:
        return (os.environ.get(name) if name in os.environ else file_vars.get(name, "")).strip()

    # Check for secret leakage into NEXT_PUBLIC_* variables
    for key, val in {**file_vars, **{k: v for k, v in os.environ.items() if k.startswith("NEXT_PUBLIC_")}}.items():
        upper = key.upper()
        if upper.startswith("NEXT_PUBLIC_") and any(tok in upper for tok in ("TOKEN", "SECRET", "API_KEY", "PASSWORD")) and val.strip():
            errors.append(f"SECURITY VIOLATION: {key} exposes a credential to browser bundles. Remove NEXT_PUBLIC_ prefix.")

    use_mock = get_var("NEXT_PUBLIC_LUMAE_USE_MOCK").lower() == "true"
    use_proxy = get_var("NEXT_PUBLIC_LUMAE_USE_PROXY").lower() == "true"
    direct_url = get_var("NEXT_PUBLIC_LUMAE_API_BASE_URL")
    proxy_url = get_var("LUMAE_API_BASE_URL")
    proxy_token_set = bool(get_var("LUMAE_API_TOKEN"))
    client_token_set = bool(get_var("LUMAE_PROXY_CLIENT_TOKEN"))

    transport = "unconfigured"
    target_url: str | None = None
    is_remote = False

    if use_mock:
        transport = "mock"
    elif direct_url:
        transport = "direct"
        target_url = direct_url
        if not _is_valid_http_url(direct_url):
            errors.append(f"NEXT_PUBLIC_LUMAE_API_BASE_URL={direct_url!r} is not a valid http:// or https:// URL.")
        else:
            is_remote = not _is_local_url(direct_url)
            if is_remote:
                warnings.append(
                    "Direct remote browser URL configured; prefer NEXT_PUBLIC_LUMAE_USE_PROXY=true so LUMAE_API_TOKEN stays server-side."
                )
    elif use_proxy:
        transport = "proxy"
        target_url = proxy_url or None
        if not proxy_url:
            errors.append(
                "NEXT_PUBLIC_LUMAE_USE_PROXY=true, but LUMAE_API_BASE_URL is empty. "
                "Set LUMAE_API_BASE_URL=http://127.0.0.1:8000 (local) or your remote HTTPS backend URL in .env.local."
            )
        elif not _is_valid_http_url(proxy_url):
            errors.append(f"LUMAE_API_BASE_URL={proxy_url!r} is not a valid http:// or https:// URL.")
        else:
            is_remote = not _is_local_url(proxy_url)
            if is_remote and not proxy_token_set:
                warnings.append(
                    "Remote LUMAE_API_BASE_URL is configured without LUMAE_API_TOKEN in .env.local. "
                    "Authenticated remote backends will reject requests with HTTP 401."
                )
    else:
        errors.append(
            "Analysis backend is not configured (causes MODEL_UNAVAILABLE in real mode). "
            "Set NEXT_PUBLIC_LUMAE_USE_PROXY=true and LUMAE_API_BASE_URL=http://127.0.0.1:8000 in .env.local."
        )

    return {
        "env_file_exists": frontend_env_path.is_file(),
        "transport": transport,
        "target_url": target_url,
        "is_remote_target": is_remote,
        "use_mock": use_mock,
        "use_proxy": use_proxy,
        "server_api_token_configured": proxy_token_set,
        "proxy_client_token_configured": client_token_set,
        "errors": errors,
        "warnings": warnings,
    }


def run_doctor(
    *,
    frontend_env: Path | None = None,
    backend_env: Path | None = None,
    verify_hashes: bool = True,
) -> dict[str, Any]:
    fe_path = frontend_env or (REPO_ROOT / ".env.local")
    be_path = backend_env or DEFAULT_BACKEND_ENV_FILE

    fe = _inspect_frontend_env(fe_path)

    # Check gitignore hygiene for actual local env files
    gitignore_errors: list[str] = []
    for rel in (".env.local", "backend/.env"):
        ignored = _git_is_ignored(rel)
        if ignored is False:
            gitignore_errors.append(f"SECURITY VIOLATION: {rel} is NOT ignored by .gitignore.")

    # Load backend env in an isolated snapshot if custom path supplied, or canonical loader
    loaded_be = load_backend_env(be_path, override=False)
    be_validation = validate_startup_config(verify_hashes=verify_hashes and not fe["is_remote_target"])

    # If frontend targets a remote backend, local backend checkpoint errors become informational warnings
    be_errors = list(be_validation.errors)
    be_warnings = list(be_validation.warnings)
    if loaded_be is None and not fe["is_remote_target"] and not fe["use_mock"]:
        be_warnings.append("backend/.env not found; copy backend/.env.example to backend/.env for local backend startup.")
    if fe["is_remote_target"] and be_errors:
        be_warnings.extend(f"[local backend optional in remote mode] {e}" for e in be_errors)
        be_errors = []

    # Port checks (informational warning when already occupied)
    fe_port_busy = _port_in_use("127.0.0.1", 3000)
    be_host = api_host()
    be_port = api_port()
    be_port_busy = _port_in_use(be_host, be_port) if not fe["is_remote_target"] else False

    try:
        import torch  # type: ignore[import-not-found]

        torch_ver = torch.__version__
        cuda_avail = bool(torch.cuda.is_available())
        gpu_name = torch.cuda.get_device_name(0) if cuda_avail else None
    except Exception:
        torch_ver = None
        cuda_avail = False
        gpu_name = None
        if not fe["is_remote_target"] and not fe["use_mock"]:
            be_errors.append("PyTorch is not importable in the active Python environment.")

    all_errors = [*fe["errors"], *gitignore_errors, *be_errors]
    all_warnings = [*fe["warnings"], *be_warnings]
    if fe_port_busy:
        all_warnings.append("Port 3000 is currently in use (frontend may already be running).")
    if be_port_busy:
        all_warnings.append(f"Port {be_port} on {be_host} is currently in use (backend may already be running).")

    return {
        "ok": len(all_errors) == 0,
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.system(),
            "torch": torch_ver,
            "cuda_available": cuda_avail,
            "gpu_name": gpu_name,
        },
        "frontend": fe,
        "backend": {
            "env_file_loaded": str(loaded_be) if loaded_be else None,
            "ok": len(be_errors) == 0,
            "details": be_validation.details,
            "errors": be_errors,
            "warnings": be_warnings,
        },
        "ports": {
            "frontend_3000_in_use": fe_port_busy,
            "backend_port": be_port,
            "backend_port_in_use": be_port_busy,
        },
        "gitignore": {
            "env_local_ignored": _git_is_ignored(".env.local"),
            "backend_env_ignored": _git_is_ignored("backend/.env"),
        },
        "errors": all_errors,
        "warnings": all_warnings,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="LUMAE environment preflight & diagnostics (doctor)")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    parser.add_argument("--no-hash-check", action="store_true", help="Skip SHA-256 verification of large weights")
    parser.add_argument("--frontend-env", default=None, help="Override path to frontend .env.local")
    parser.add_argument("--backend-env", default=None, help="Override path to backend .env")
    args = parser.parse_args()

    report = run_doctor(
        frontend_env=Path(args.frontend_env) if args.frontend_env else None,
        backend_env=Path(args.backend_env) if args.backend_env else None,
        verify_hashes=not args.no_hash_check,
    )

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        status_label = "PASS" if report["ok"] else "FAIL"
        rt = report["runtime"]
        fe = report["frontend"]
        be = report["backend"]["details"]
        print(f"=== LUMAE Doctor Preflight: {status_label} ===")
        print(f"Python {rt['python']} | PyTorch {rt['torch']} | CUDA={rt['cuda_available']} ({rt['gpu_name'] or 'CPU-only'})")
        print(f"Frontend: transport={fe['transport']} target={fe['target_url'] or 'n/a'} mock={fe['use_mock']}")
        print(
            f"Backend : mode={be.get('runtime_mode')} device={be.get('device')} "
            f"bind={be.get('host')}:{be.get('port')} auth_required={be.get('auth_required')}"
        )
        print(
            f"Gitignore: .env.local={report['gitignore']['env_local_ignored']} | "
            f"backend/.env={report['gitignore']['backend_env_ignored']}"
        )
        if report["warnings"]:
            print("\nWarnings:")
            for w in report["warnings"]:
                print(f"  [WARN] {w}")
        if report["errors"]:
            print("\nErrors:")
            for e in report["errors"]:
                print(f"  [FAIL] {e}")
        else:
            print("\nReady: run `npm run dev:full` (local stack), `npm run dev:backend`, or `npm run dev`.")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
