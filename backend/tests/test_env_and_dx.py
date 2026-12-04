"""Tests for V5.2 environment configuration, doctor preflight, launcher guards, and real CPU startup."""

from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import pytest
import requests

from backend.app.config import load_backend_env, parse_dotenv_lines, validate_startup_config
from backend.scripts.doctor import run_doctor
from backend.scripts.run_backend import check_port_available

REPO_ROOT = Path(__file__).resolve().parents[2]
VIDEO_A = REPO_ROOT / "public" / "mock" / "perfume_ad.mp4"
BACKEND_ENV_LOCAL = REPO_ROOT / "backend" / ".env"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_dotenv_parsing_and_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    env_file = tmp_path / "test.env"
    env_file.write_text(
        "# comment line\n"
        "LUMAE_API_PORT=9123\n"
        'export LUMAE_DEVICE="cpu"\n'
        "LUMAE_TEST_QUOTED='hello world'\n"
        "LUMAE_TEST_INLINE=abc # trailing comment\n",
        encoding="utf-8",
    )
    parsed = parse_dotenv_lines(env_file.read_text(encoding="utf-8"))
    assert parsed["LUMAE_API_PORT"] == "9123"
    assert parsed["LUMAE_DEVICE"] == "cpu"
    assert parsed["LUMAE_TEST_QUOTED"] == "hello world"
    assert parsed["LUMAE_TEST_INLINE"] == "abc"

    # Process env variable MUST win over dotenv file when override=False
    monkeypatch.setenv("LUMAE_API_PORT", "9999")
    monkeypatch.delenv("LUMAE_TEST_QUOTED", raising=False)
    loaded = load_backend_env(env_file, override=False)
    assert loaded == env_file.resolve()
    assert os.environ["LUMAE_API_PORT"] == "9999"
    assert os.environ["LUMAE_TEST_QUOTED"] == "hello world"

    # Clean up test-only env keys
    monkeypatch.delenv("LUMAE_TEST_QUOTED", raising=False)
    monkeypatch.delenv("LUMAE_TEST_INLINE", raising=False)


def test_doctor_detects_missing_config_invalid_url_secret_leak_and_remote_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # Isolate process env from real machine vars
    for key in (
        "NEXT_PUBLIC_LUMAE_USE_PROXY",
        "NEXT_PUBLIC_LUMAE_USE_MOCK",
        "NEXT_PUBLIC_LUMAE_API_BASE_URL",
        "LUMAE_API_BASE_URL",
        "LUMAE_API_TOKEN",
        "LUMAE_PROXY_CLIENT_TOKEN",
        "MOMENT_DETR_ROOT",
        "MOMENT_DETR_CHECKPOINT",
        "LUMAE_CLIP_SOURCE_ROOT",
        "LUMAE_CLIP_WEIGHTS_PATH",
        "LUMAE_DEVICE",
        "LUMAE_RUNTIME_MODE",
        "LUMAE_API_HOST",
    ):
        monkeypatch.delenv(key, raising=False)

    empty_be = tmp_path / "be.env"
    empty_be.write_text("LUMAE_DEVICE=cpu\n", encoding="utf-8")

    # 1. Missing frontend env -> MODEL_UNAVAILABLE diagnostic
    rep_missing = run_doctor(frontend_env=tmp_path / "missing.env.local", backend_env=empty_be, verify_hashes=False)
    assert rep_missing["ok"] is False
    assert any("MODEL_UNAVAILABLE" in e for e in rep_missing["errors"])

    # 2. Invalid proxy URL
    fe_bad_url = tmp_path / "bad_url.env.local"
    fe_bad_url.write_text(
        "NEXT_PUBLIC_LUMAE_USE_PROXY=true\nLUMAE_API_BASE_URL=ftp://not-http\n",
        encoding="utf-8",
    )
    rep_bad = run_doctor(frontend_env=fe_bad_url, backend_env=empty_be, verify_hashes=False)
    assert rep_bad["ok"] is False
    assert any("not a valid http://" in e for e in rep_bad["errors"])

    # 3. Secret exposed via NEXT_PUBLIC_ prefix -> flagged without echoing secret
    fe_leak = tmp_path / "leak.env.local"
    fe_leak.write_text(
        "NEXT_PUBLIC_LUMAE_USE_PROXY=true\n"
        "LUMAE_API_BASE_URL=http://127.0.0.1:8000\n"
        "NEXT_PUBLIC_LUMAE_API_TOKEN=super-secret-value-123\n",
        encoding="utf-8",
    )
    rep_leak = run_doctor(frontend_env=fe_leak, backend_env=empty_be, verify_hashes=False)
    assert rep_leak["ok"] is False
    assert any("SECURITY VIOLATION" in e for e in rep_leak["errors"])
    assert "super-secret-value-123" not in json.dumps(rep_leak)

    # 4. Remote HTTPS backend -> valid without requiring local checkpoints!
    fe_remote = tmp_path / "remote.env.local"
    fe_remote.write_text(
        "NEXT_PUBLIC_LUMAE_USE_PROXY=true\n"
        "LUMAE_API_BASE_URL=https://example-colab-gpu.trycloudflare.com\n"
        "LUMAE_API_TOKEN=remote-secret-token\n",
        encoding="utf-8",
    )
    rep_remote = run_doctor(frontend_env=fe_remote, backend_env=empty_be, verify_hashes=False)
    assert rep_remote["ok"] is True
    assert rep_remote["frontend"]["is_remote_target"] is True
    assert rep_remote["frontend"]["server_api_token_configured"] is True
    assert "remote-secret-token" not in json.dumps(rep_remote)


def test_startup_validation_explicit_cuda_failure_auth_fail_closed_and_sha_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import torch

    # 1. Explicit CUDA request on CPU-only host MUST fail explicitly (no silent CPU fallback)
    monkeypatch.setenv("LUMAE_DEVICE", "cuda")
    monkeypatch.setenv("LUMAE_API_HOST", "0.0.0.0")
    monkeypatch.delenv("LUMAE_API_TOKEN", raising=False)
    monkeypatch.setenv("MOMENT_DETR_ROOT", str(tmp_path))
    fake_ckpt = tmp_path / "bad.ckpt"
    fake_ckpt.write_bytes(b"corrupted-checkpoint-bytes")
    monkeypatch.setenv("MOMENT_DETR_CHECKPOINT", str(fake_ckpt))
    monkeypatch.setenv("LUMAE_RUNTIME_MODE", "official")

    res = validate_startup_config(verify_hashes=True)
    assert res.ok is False
    if not torch.cuda.is_available():
        assert any("torch.cuda.is_available() is False" in e for e in res.errors)
    assert any("Authentication is required" in e for e in res.errors)
    assert any("Checkpoint integrity check failed" in e for e in res.errors)


def test_port_conflict_detection():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as blocker:
        blocker.bind(("127.0.0.1", 0))
        blocker.listen(1)
        busy_port = int(blocker.getsockname()[1])
        with pytest.raises(RuntimeError, match="already in use"):
            check_port_available("127.0.0.1", busy_port)


@pytest.mark.skipif(
    not (BACKEND_ENV_LOCAL.is_file() and VIDEO_A.is_file()),
    reason="Local backend/.env or approved dev video not present",
)
def test_live_backend_startup_real_cpu_inference_and_clean_shutdown():
    """Start the real backend via run_backend.py using local backend/.env, run real CPU inference, and shut down."""
    port = _free_port()
    base = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [sys.executable, str(REPO_ROOT / "backend" / "scripts" / "run_backend.py"), "--port", str(port)],
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        # Wait up to 45s for real Moment-DETR + CLIP ViT-B/32 CPU startup + warmup
        ready_body = None
        deadline = time.monotonic() + 45.0
        while time.monotonic() < deadline:
            assert proc.poll() is None, f"Backend exited early: {proc.stderr.read() if proc.stderr else ''}"
            try:
                resp = requests.get(f"{base}/health", timeout=2)
                if resp.status_code == 200 and resp.json().get("ready"):
                    ready_body = resp.json()
                    break
            except Exception:
                pass
            time.sleep(0.5)

        assert ready_body is not None, "Timed out waiting for real CPU backend /health readiness"
        assert ready_body["device"] == "cpu"
        assert ready_body["model_id"] == "moment-detr-clip-baseline"

        # Verify model metadata
        r_model = requests.get(f"{base}/api/v1/model", timeout=5)
        assert r_model.status_code == 200
        assert r_model.json()["schema_version"] == "1.0"

        # Real CPU inference #1 (cold cache miss) & #2 (warm cache hit, different query)
        video_bytes = VIDEO_A.read_bytes()
        q1 = json.dumps([{"id": "q_demo", "query": "Close-up product demonstration of spraying the perfume bottle", "intent": "demo_moment"}])
        q2 = json.dumps([{"id": "q_benefit", "query": "Final brand reveal and emotional payoff", "intent": "benefit_moment"}])

        r1 = requests.post(
            f"{base}/api/v1/analyze",
            files={"video": ("perfume_ad.mp4", video_bytes, "video/mp4")},
            data={"queries": q1},
            timeout=60,
        )
        assert r1.status_code == 200
        b1 = r1.json()
        assert b1["schema_version"] == "1.0"
        assert len(b1["predictions"][0]["windows"]) >= 1
        assert len(b1["predictions"][0]["raw_saliency_scores"]) == 13

        r2 = requests.post(
            f"{base}/api/v1/analyze",
            files={"video": ("renamed_copy.mp4", video_bytes, "video/mp4")},
            data={"queries": q2},
            timeout=60,
        )
        assert r2.status_code == 200
        b2 = r2.json()
        assert len(b2["predictions"][0]["raw_saliency_scores"]) == 13

        diag = requests.get(f"{base}/api/v1/diagnostics", timeout=5).json()
        assert diag["runtime"]["decode_visual_invocations"] == 1
        assert diag["runtime"]["cache"]["hits"] == 1
        assert diag["runtime"]["cache"]["misses"] == 1
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        # Confirm port is released cleanly after shutdown
        check_port_available("127.0.0.1", port)
