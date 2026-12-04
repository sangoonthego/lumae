"""Contract, security, lifecycle, and reliability tests for the canonical LUMAE backend.

Note: These tests use FakePredictor and isolated fixtures; they verify API
contracts, resource bounds, worker timeout ownership, and safe checkpoint
loading mechanics, NOT live GPU Moment-DETR inference.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import types

from fastapi.testclient import TestClient
import pytest
import torch

from backend.app import config, main
from backend.app.api.errors import error_response
from backend.app.api.validation import validate_queries
from backend.app.errors import ApiFailure
from backend.app.inference.moment_detr import load_predictor
from backend.app.infrastructure import video as video_infra
from backend.app.infrastructure.checkpoint import verify_checkpoint_integrity
from backend.app.manifest import MANIFEST
from backend.app.services.predictions import adapt_predictions, interpretation

QUERIES = [
    {"id": "hook", "query": "An opening", "intent": "hook_candidate"},
    {"id": "demo", "query": "Product demonstration", "intent": "demo_moment"},
    {"id": "result", "query": "Product result", "intent": "benefit_moment"},
    {"id": "other", "query": "A custom question", "intent": "custom"},
]


def _make_runtime_ready(monkeypatch, predictor, device: str = "cpu") -> None:
    monkeypatch.setattr(main.runtime, "predictor", predictor)
    monkeypatch.setattr(main.runtime, "device", device)
    monkeypatch.setattr(main.runtime, "_timed_out_inflight", False)
    monkeypatch.setattr(main.runtime, "_waiting_count", 0)
    monkeypatch.setattr(main.runtime, "_active_future", None)
    monkeypatch.setattr(main.runtime, "load", lambda: None)


class _SimpleFakePredictor:
    device = "cpu"

    def __init__(self, delay: float = 0.0, response_fn=None):
        self.delay = delay
        self.response_fn = response_fn
        self.calls = 0
        self.paths: list[str] = []
        self.entered = threading.Event()
        self.release = threading.Event()

    def localize_moment(self, video_path: str, query_list: list[str]):
        self.calls += 1
        assert Path(video_path).exists()
        self.paths.append(video_path)
        self.entered.set()
        if self.delay > 0:
            self.release.wait(timeout=self.delay)
        if self.response_fn is not None:
            return self.response_fn(video_path, query_list)
        return [
            {"query": text, "pred_relevant_windows": [[1.0, 3.0, 0.8]], "pred_saliency_scores": [-0.8, 0.4]}
            for text in query_list
        ]


def test_manifest_and_query_validation(monkeypatch):
    assert MANIFEST["schema_version"] == "1.0"
    assert MANIFEST["benchmark"]["MR_R1_0_5"] == 53.23
    assert validate_queries(json.dumps(QUERIES)) == QUERIES
    for bad in (
        "[]",
        "no JSON",
        json.dumps([{"id": "x", "query": " ", "intent": "custom"}]),
        json.dumps([QUERIES[0], QUERIES[0]]),
    ):
        with pytest.raises(ApiFailure) as error:
            validate_queries(bad)
        assert error.value.code == "INVALID_QUERY"

    monkeypatch.setenv("LUMAE_MAX_QUERIES", "2")
    with pytest.raises(ApiFailure) as too_many:
        validate_queries(json.dumps(QUERIES[:3]))
    assert too_many.value.code == "INVALID_QUERY"

    monkeypatch.setenv("LUMAE_MAX_QUERY_CHARS", "10")
    with pytest.raises(ApiFailure) as too_long:
        validate_queries(json.dumps([{"id": "q1", "query": "x" * 11, "intent": "custom"}]))
    assert too_long.value.code == "INVALID_QUERY"


def test_raw_conversion_sorting_zero_width_filtering_and_empty():
    raw = [
        {
            "query": "An opening",
            "pred_relevant_windows": [[1.0, 3.0, 0.8], [7.0, 15.0, 0.9], [2.0, 2.0, 0.5]],
            "pred_saliency_scores": [-0.8, 0.3],
        },
        {
            "query": "Product demonstration",
            "pred_relevant_windows": [[7.7, 15.46, 0.9275], [0.0, 0.0, 0.1]],
            "pred_saliency_scores": [-0.5, 0.4],
        },
        {
            "query": "Product result",
            "pred_relevant_windows": [[8.0, 17.06, 0.999]],
            "pred_saliency_scores": [-0.9, 0.2],
        },
        {
            "query": "A custom question",
            "pred_relevant_windows": [],
            "pred_saliency_scores": [],
        },
    ]
    predictions = adapt_predictions(raw, QUERIES, 19.133)
    assert [w["confidence"] for w in predictions[0]["windows"]] == [0.9, 0.8]
    assert predictions[0]["raw_saliency_scores"] == [-0.8, 0.3]
    assert predictions[1]["windows"] == [{"start": 7.7, "end": 15.46, "confidence": 0.9275}]
    assert predictions[3]["windows"] == []

    result = interpretation(predictions, 19.133)
    assert result["hook"]["candidate"] == {"start": 1.0, "end": 3.0, "confidence": 0.8}
    assert result["core_action_region"] == {"provenance": "DERIVED", "start": 8.0, "end": 15.46}

    predictions[0]["windows"] = [{"start": 7.0, "end": 15.0, "confidence": 0.9}]
    assert interpretation(predictions, 19.133)["hook"]["candidate"] is None


def test_bad_raw_output_and_error_serialization():
    with pytest.raises(ApiFailure) as error:
        adapt_predictions(
            [{"query": "An opening", "pred_relevant_windows": [[0, 200, 0.9]], "pred_saliency_scores": [-1]}],
            QUERIES[:1],
            20,
        )
    assert error.value.code == "MALFORMED_RESPONSE"

    with pytest.raises(ApiFailure) as nan_err:
        adapt_predictions(
            [{"query": "An opening", "pred_relevant_windows": [[1, 3, float("nan")]], "pred_saliency_scores": [-1]}],
            QUERIES[:1],
            20,
        )
    assert nan_err.value.code == "MALFORMED_RESPONSE"

    with pytest.raises(ApiFailure) as inv_err:
        adapt_predictions(
            [{"query": "An opening", "pred_relevant_windows": [[5.0, 2.0, 0.8]], "pred_saliency_scores": [0.1]}],
            QUERIES[:1],
            20,
        )
    assert inv_err.value.code == "MALFORMED_RESPONSE"

    response = error_response(ApiFailure("INVALID_QUERY", "Bad query"))
    assert response.status_code == 400
    assert json.loads(response.body)["error"]["retryable"] is False


def test_api_smoke_health_readiness_and_cleanup(monkeypatch, tmp_path: Path):
    fake = _SimpleFakePredictor()
    _make_runtime_ready(monkeypatch, fake)
    monkeypatch.setattr(
        video_infra,
        "probe_video",
        lambda path, name: {"filename": name, "duration_seconds": 10, "width": 576, "height": 1024, "codec": "h264"},
    )
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    stale = tmp_path / "lumae_stale_old.mp4"
    stale.write_bytes(b"stale")

    with TestClient(main.app) as client:
        assert not stale.exists()
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["model_loaded"] is True
        assert health.json()["ready"] is True
        assert client.get("/api/v1/model").json() == MANIFEST
        for _ in range(2):
            response = client.post(
                "/api/v1/analyze",
                data={"queries": json.dumps(QUERIES[:1])},
                files={"video": ("test.mp4", b"fake-mp4-bytes", "video/mp4")},
            )
            assert response.status_code == 200
            assert response.json()["predictions"][0]["raw_saliency_scores"] == [-0.8, 0.4]
        assert fake.calls == 2
        assert all(not Path(path).exists() for path in fake.paths)
        invalid = client.post(
            "/api/v1/analyze",
            data={"queries": "[]"},
            files={"video": ("test.mp4", b"fake-mp4-bytes", "video/mp4")},
        )
        assert invalid.status_code == 400
        assert invalid.json()["error"]["code"] == "INVALID_QUERY"


def test_model_not_ready_returns_503_before_probe(monkeypatch, tmp_path: Path):
    _make_runtime_ready(monkeypatch, None)
    probe_called = False

    def fail_if_called(path, name):
        nonlocal probe_called
        probe_called = True
        return {}

    monkeypatch.setattr(video_infra, "probe_video", fail_if_called)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    with TestClient(main.app) as client:
        h = client.get("/health")
        assert h.status_code == 503
        assert h.json()["ready"] is False
        assert h.json()["model_loaded"] is False
        resp = client.post(
            "/api/v1/analyze",
            data={"queries": json.dumps(QUERIES[:1])},
            files={"video": ("test.mp4", b"fake-mp4-bytes", "video/mp4")},
        )
        assert resp.status_code == 503
        assert resp.json()["error"]["code"] == "MODEL_UNAVAILABLE"
        assert probe_called is False


def test_duration_and_corrupt_video_guards_before_inference(monkeypatch, tmp_path: Path):
    fake = _SimpleFakePredictor()
    _make_runtime_ready(monkeypatch, fake)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(
        video_infra,
        "probe_video",
        lambda path, name: {"filename": name, "duration_seconds": 151, "width": 1, "height": 1, "codec": "h264"},
    )
    with TestClient(main.app) as client:
        resp = client.post(
            "/api/v1/analyze",
            data={"queries": json.dumps(QUERIES[:1])},
            files={"video": ("test.mp4", b"fake-mp4-bytes", "video/mp4")},
        )
        assert resp.status_code == 422
        assert resp.json()["error"]["code"] == "VIDEO_TOO_LONG"
        assert fake.calls == 0

        bad_ext = client.post(
            "/api/v1/analyze",
            data={"queries": json.dumps(QUERIES[:1])},
            files={"video": ("clip.avi", b"fake", "video/x-msvideo")},
        )
        assert bad_ext.status_code == 400
        assert bad_ext.json()["error"]["code"] == "UNSUPPORTED_VIDEO"

        empty = client.post(
            "/api/v1/analyze",
            data={"queries": json.dumps(QUERIES[:1])},
            files={"video": ("empty.mp4", b"", "video/mp4")},
        )
        assert empty.status_code == 400
        assert empty.json()["error"]["code"] == "UNSUPPORTED_VIDEO"


def test_oversized_upload_rejected_at_streaming_and_ingress_limits(monkeypatch, tmp_path: Path):
    fake = _SimpleFakePredictor()
    _make_runtime_ready(monkeypatch, fake)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setenv("LUMAE_MAX_UPLOAD_BYTES", "2048")
    monkeypatch.setattr(config, "MULTIPART_OVERHEAD_BYTES", 512)
    with TestClient(main.app) as client:
        big = client.post(
            "/api/v1/analyze",
            data={"queries": json.dumps(QUERIES[:1])},
            files={"video": ("huge.mp4", b"x" * 4096, "video/mp4")},
        )
        assert big.status_code == 413
        assert big.json()["error"]["code"] == "UNSUPPORTED_VIDEO"
        assert big.json()["error"]["detail_code"] == "VIDEO_TOO_LARGE"
        assert fake.calls == 0
        assert list(tmp_path.glob("lumae_*.mp4")) == []

        def streamed_chunks():
            yield (
                b"--abc\r\n"
                b'Content-Disposition: form-data; name="video"; filename="huge.mp4"\r\n'
                b"Content-Type: video/mp4\r\n\r\n"
            )
            for _ in range(16):
                yield b"y" * 512
            yield b"\r\n--abc--\r\n"

        streamed = client.post(
            "/api/v1/analyze",
            content=streamed_chunks(),
            headers={"Content-Type": "multipart/form-data; boundary=abc"},
        )
        assert streamed.status_code == 413
        assert streamed.json()["error"]["detail_code"] == "VIDEO_TOO_LARGE"


def test_token_authentication_and_non_local_fail_closed(monkeypatch, tmp_path: Path):
    fake = _SimpleFakePredictor()
    _make_runtime_ready(monkeypatch, fake)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(
        video_infra,
        "probe_video",
        lambda path, name: {"filename": name, "duration_seconds": 10, "width": 576, "height": 1024, "codec": "h264"},
    )
    monkeypatch.setenv("LUMAE_API_TOKEN", "secret-token-123")
    with TestClient(main.app) as client:
        unauth = client.post(
            "/api/v1/analyze",
            data={"queries": json.dumps(QUERIES[:1])},
            files={"video": ("test.mp4", b"bytes", "video/mp4")},
        )
        assert unauth.status_code == 401
        assert unauth.json()["error"]["detail_code"] == "AUTH_REQUIRED"

        ok = client.post(
            "/api/v1/analyze",
            headers={"Authorization": "Bearer secret-token-123"},
            data={"queries": json.dumps(QUERIES[:1])},
            files={"video": ("test.mp4", b"bytes", "video/mp4")},
        )
        assert ok.status_code == 200

    monkeypatch.delenv("LUMAE_API_TOKEN", raising=False)
    monkeypatch.setenv("LUMAE_API_HOST", "0.0.0.0")
    with TestClient(main.app) as client:
        misconf = client.post(
            "/api/v1/analyze",
            data={"queries": json.dumps(QUERIES[:1])},
            files={"video": ("test.mp4", b"bytes", "video/mp4")},
        )
        assert misconf.status_code == 503
        assert misconf.json()["error"]["detail_code"] == "AUTH_MISCONFIGURED"


def test_timeout_worker_ownership_health_degradation_and_recovery(monkeypatch, tmp_path: Path):
    slow = _SimpleFakePredictor(delay=5.0)
    _make_runtime_ready(monkeypatch, slow)
    monkeypatch.setattr(main.runtime, "_executor", ThreadPoolExecutor(max_workers=1))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(
        video_infra,
        "probe_video",
        lambda path, name: {"filename": name, "duration_seconds": 10, "width": 576, "height": 1024, "codec": "h264"},
    )
    monkeypatch.setenv("LUMAE_INFERENCE_TIMEOUT_SECONDS", "0.1")

    with TestClient(main.app) as client:
        resp = client.post(
            "/api/v1/analyze",
            data={"queries": json.dumps(QUERIES[:1])},
            files={"video": ("slow.mp4", b"bytes", "video/mp4")},
        )
        assert resp.status_code == 504
        assert resp.json()["error"]["code"] == "ANALYSIS_TIMEOUT"
        assert resp.json()["error"]["retryable"] is True

        assert slow.entered.wait(timeout=1.0)
        temp_path = Path(slow.paths[0])
        assert temp_path.exists(), "Temp file must remain alive while worker still reads it"

        degraded = client.get("/health")
        assert degraded.status_code == 503
        assert degraded.json()["reason"] == "worker_timeout_in_flight"

        rejected = client.post(
            "/api/v1/analyze",
            data={"queries": json.dumps(QUERIES[:1])},
            files={"video": ("second.mp4", b"bytes", "video/mp4")},
        )
        assert rejected.status_code == 503
        assert rejected.json()["error"]["detail_code"] == "WORKER_UNHEALTHY"

        slow.release.set()
        deadline = time.time() + 2.0
        while time.time() < deadline and (temp_path.exists() or not main.runtime.is_ready()):
            time.sleep(0.02)
        assert not temp_path.exists()
        assert client.get("/health").status_code == 200


def test_concurrency_saturation_returns_429(monkeypatch, tmp_path: Path):
    fake = _SimpleFakePredictor()
    _make_runtime_ready(monkeypatch, fake)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setenv("LUMAE_MAX_WAITING_REQUESTS", "0")

    main.runtime.ensure_executor()
    busy_future = main.runtime._executor.submit(time.sleep, 0.2)
    monkeypatch.setattr(main.runtime, "_active_future", busy_future)
    try:
        with TestClient(main.app) as client:
            resp = client.post(
                "/api/v1/analyze",
                data={"queries": json.dumps(QUERIES[:1])},
                files={"video": ("busy.mp4", b"bytes", "video/mp4")},
            )
            assert resp.status_code == 429
            assert resp.json()["error"]["code"] == "MODEL_UNAVAILABLE"
            assert resp.json()["error"]["detail_code"] == "CONCURRENCY_LIMIT"
    finally:
        busy_future.result(timeout=2.0)


def test_safe_checkpoint_verification_and_weights_only_true(monkeypatch, tmp_path: Path):
    ckpt_path = tmp_path / "safe.ckpt"
    torch.save({"opt": argparse.Namespace(v_feat_dim=514), "model": {"w": torch.ones(2)}}, ckpt_path)
    actual_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_checkpoint_integrity(ckpt_path, "0" * 64)
    assert verify_checkpoint_integrity(ckpt_path, actual_sha) == actual_sha

    observed_weights_only = []
    fake_root = tmp_path / "moment_detr"
    fake_root.mkdir()

    fake_model_utils = types.ModuleType("run_on_video.model_utils")
    fake_model_utils.torch = torch

    def fake_build_inference_model(path, **kwargs):
        loaded = fake_model_utils.torch.load(path, map_location="cpu", weights_only=False)
        return loaded

    class FakeMomentDETRPredictor:
        def __init__(self, ckpt_path, device):
            self.device = device
            self.loaded = fake_run.build_inference_model(ckpt_path)

    fake_run = types.ModuleType("run_on_video.run")
    fake_run.build_inference_model = fake_build_inference_model
    fake_run.MomentDETRPredictor = FakeMomentDETRPredictor

    fake_pkg = types.ModuleType("run_on_video")
    fake_pkg.run = fake_run
    fake_pkg.model_utils = fake_model_utils

    real_load = torch.load

    def spy_load(candidate, *args, **kwargs):
        observed_weights_only.append(kwargs.get("weights_only"))
        return real_load(candidate, *args, **kwargs)

    monkeypatch.setattr(torch, "load", spy_load)
    monkeypatch.setitem(sys.modules, "run_on_video", fake_pkg)
    monkeypatch.setitem(sys.modules, "run_on_video.run", fake_run)
    monkeypatch.setitem(sys.modules, "run_on_video.model_utils", fake_model_utils)

    predictor = load_predictor(fake_root, ckpt_path, expected_sha256=actual_sha, device="cpu")
    assert observed_weights_only == [True]
    assert predictor.device == "cpu"
    assert predictor.loaded["opt"].v_feat_dim == 514
