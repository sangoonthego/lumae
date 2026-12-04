"""Unit, concurrency, security, fault-injection, and real-CPU numerical parity tests for V5/V5.2 feature caching."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import tempfile
import time
from unittest.mock import patch

from fastapi.testclient import TestClient
import pytest
import torch

from backend.app import main
from backend.app.config import DEFAULT_M0_CHECKPOINT_SHA256
from backend.app.inference.adapter import CachedMomentDETRAdapter
from backend.app.inference.feature_cache import (
    CachedVisualFeatures,
    FeatureCacheConfig,
    FeatureCacheFingerprint,
    VisualFeatureCache,
    derive_auth_scope_id,
    validate_and_freeze_visual_features,
)
from backend.app.infrastructure import video as video_infra
from backend.app.services.predictions import adapt_predictions

REPO_ROOT = Path(__file__).resolve().parents[2]
VIDEO_A = REPO_ROOT / "public/mock/perfume_ad.mp4"
M0_CKPT = REPO_ROOT / "research_outputs/p0_20261103_01/assets/M0_pretrained.ckpt"
UPSTREAM_ROOT = REPO_ROOT / "research_outputs/p0_20261103_01/upstream"
CLIP_SOURCE_ROOT = Path(r"E:\LUMAE\work\d1500\d1500_agent_20261106_01\feature_extractor_source")
CLIP_WEIGHTS = REPO_ROOT / "local_data/cache/clip_weights/ViT-B-32.pt"

HASH_A = hashlib.sha256(b"video-bytes-alpha").hexdigest()
HASH_B = hashlib.sha256(b"video-bytes-beta").hexdigest()
HASH_C = hashlib.sha256(b"video-bytes-gamma").hexdigest()


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class ControlledTwoStagePredictor:
    """Deterministic two-stage predictor for unit, concurrency, and fault tests."""

    def __init__(self, *, delay_s: float = 0.0, fail_extract: bool = False, mutate_input: bool = False) -> None:
        self.device = "cpu"
        self.clip_len = 2
        self.delay_s = delay_s
        self.fail_extract = fail_extract
        self.mutate_input = mutate_input
        self.extract_calls = 0
        self.ground_calls = 0

    def extract_visual_features(self, video_path: str) -> torch.Tensor:
        self.extract_calls += 1
        if self.delay_s > 0:
            time.sleep(self.delay_s)
        if self.fail_extract:
            raise RuntimeError("Simulated visual extraction failure")
        data = Path(video_path).read_bytes()
        seed = int(hashlib.sha256(data).hexdigest()[:8], 16) % 100
        base = torch.arange(13 * 16, dtype=torch.float32).reshape(13, 16) + float(seed)
        return base / 1000.0

    def ground_from_visual_features(self, video_features: torch.Tensor, query_list: list[str]) -> list[dict]:
        self.ground_calls += 1
        feat_sum = float(video_features.sum().item())
        if self.mutate_input:
            video_features.fill_(-999.0)
        return [
            {
                "query": q,
                "pred_relevant_windows": [[2.0, 8.0, round(min(0.99, 0.5 + (feat_sum % 0.4)), 4)]],
                "pred_saliency_scores": [-0.25, 0.1, 0.45, 0.2] + [0.05] * max(0, int(video_features.shape[0]) - 4),
            }
            for q in query_list
        ]


def test_fingerprint_invariants_and_auth_scope_isolation():
    base = FeatureCacheFingerprint(video_sha256=HASH_A, auth_scope_id=derive_auth_scope_id("token-alpha"))
    same = FeatureCacheFingerprint(video_sha256=HASH_A.upper(), auth_scope_id=derive_auth_scope_id("token-alpha"))
    assert base.canonical_key() == same.canonical_key()

    variants = [
        FeatureCacheFingerprint(video_sha256=HASH_B, auth_scope_id=base.auth_scope_id),
        FeatureCacheFingerprint(video_sha256=HASH_A, auth_scope_id=derive_auth_scope_id("token-beta")),
        FeatureCacheFingerprint(video_sha256=HASH_A, auth_scope_id=base.auth_scope_id, visual_encoder_id="CLIP-ViT-L/14"),
        FeatureCacheFingerprint(video_sha256=HASH_A, auth_scope_id=base.auth_scope_id, encoder_weights_id="other-weights"),
        FeatureCacheFingerprint(video_sha256=HASH_A, auth_scope_id=base.auth_scope_id, preprocess_version="clip_rgb24_norm_v2"),
        FeatureCacheFingerprint(video_sha256=HASH_A, auth_scope_id=base.auth_scope_id, framerate=1.0),
        FeatureCacheFingerprint(video_sha256=HASH_A, auth_scope_id=base.auth_scope_id, image_size=336),
        FeatureCacheFingerprint(video_sha256=HASH_A, auth_scope_id=base.auth_scope_id, feature_schema_version="v2"),
    ]
    for variant in variants:
        assert variant.canonical_key() != base.canonical_key()

    scope = derive_auth_scope_id("super-secret-bearer-token")
    assert "super-secret" not in scope
    assert scope.startswith("scope_")


def test_cache_disabled_ttl_lru_byte_cap_oversized_and_invalid():
    disabled = VisualFeatureCache(FeatureCacheConfig(enabled=False, max_entries=4, max_bytes=1024 * 1024, ttl_seconds=60.0))
    entry_ok = validate_and_freeze_visual_features(torch.ones((10, 16), dtype=torch.float32), framerate=0.5)
    assert disabled.put("k1", entry_ok) is False
    assert disabled.get("k1") is None
    assert disabled.stats()["entries"] == 0

    clock = FakeClock(100.0)
    cache = VisualFeatureCache(FeatureCacheConfig(enabled=True, max_entries=2, max_bytes=2048, ttl_seconds=10.0), clock=clock)
    t_small = validate_and_freeze_visual_features(torch.ones((10, 16), dtype=torch.float32), framerate=0.5)
    assert t_small.nbytes == 640
    assert cache.put("a", t_small) is True
    assert cache.get("a") is not None
    clock.advance(10.1)
    assert cache.get("a") is None
    assert cache.stats()["expirations"] == 1
    assert cache.stats()["accounted_bytes"] == 0

    assert cache.put("a", t_small) is True
    assert cache.put("b", t_small) is True
    assert cache.get("a") is not None
    assert cache.put("c", t_small) is True
    assert cache.get("b") is None
    assert cache.get("a") is not None
    assert cache.get("c") is not None
    assert cache.stats()["evictions"] == 1
    assert cache.stats()["accounted_bytes"] == 1280

    t_huge = validate_and_freeze_visual_features(torch.ones((100, 16), dtype=torch.float32), framerate=0.5)
    assert cache.put("huge", t_huge) is False
    assert cache.stats()["oversized_rejected"] == 1
    assert cache.stats()["entries"] == 2
    assert cache.get("a") is not None

    t_med = validate_and_freeze_visual_features(torch.ones((25, 16), dtype=torch.float32), framerate=0.5)
    assert cache.put("med", t_med) is True
    assert cache.stats()["accounted_bytes"] == 1600
    assert cache.stats()["entries"] == 1

    bad_nan = CachedVisualFeatures(video_features=torch.tensor([[1.0, float("nan")]]), sampled_frames=1, feature_dim=2, framerate=0.5)
    bad_inf = CachedVisualFeatures(video_features=torch.tensor([[1.0, float("inf")]]), sampled_frames=1, feature_dim=2, framerate=0.5)
    assert cache.put("nan", bad_nan) is False
    assert cache.put("inf", bad_inf) is False
    assert cache.stats()["invalid_rejected"] == 2
    assert cache.get("nan") is None

    serialized_stats = json.dumps(cache.stats())
    assert HASH_A not in serialized_stats
    assert "med" not in serialized_stats


def test_adapter_content_addressing_immutability_and_failure_isolation(tmp_path: Path):
    file1 = tmp_path / "ad_first_name.mp4"
    file2 = tmp_path / "ad_renamed_copy.mp4"
    file3 = tmp_path / "ad_first_name_modified.mp4"
    file1.write_bytes(b"identical-mp4-payload-12345")
    file2.write_bytes(b"identical-mp4-payload-12345")
    file3.write_bytes(b"different-mp4-payload-67890")

    predictor = ControlledTwoStagePredictor(mutate_input=True)
    cache = VisualFeatureCache(FeatureCacheConfig(enabled=True, max_entries=8, max_bytes=1024 * 1024, ttl_seconds=300.0))
    adapter = CachedMomentDETRAdapter(predictor, cache=cache)

    out1, tel1 = adapter.localize_moment_with_telemetry(str(file1), ["first query"])
    out2, tel2 = adapter.localize_moment_with_telemetry(str(file2), ["second query"])
    out3, tel3 = adapter.localize_moment_with_telemetry(str(file3), ["second query"])

    assert tel1["cache_status"] == "miss"
    assert tel2["cache_status"] == "hit"
    assert tel3["cache_status"] == "miss"
    assert predictor.extract_calls == 2
    assert predictor.ground_calls == 3
    assert out1[0]["pred_relevant_windows"] == out2[0]["pred_relevant_windows"]

    _, tel_other_scope = adapter.localize_moment_with_telemetry(
        str(file1),
        ["second query"],
        auth_scope_id=derive_auth_scope_id("another-tenant"),
    )
    assert tel_other_scope["cache_status"] == "miss"
    assert predictor.extract_calls == 3

    failing_pred = ControlledTwoStagePredictor(fail_extract=True)
    failing_cache = VisualFeatureCache(FeatureCacheConfig(enabled=True, max_entries=4, max_bytes=1024 * 1024, ttl_seconds=60.0))
    failing_adapter = CachedMomentDETRAdapter(failing_pred, cache=failing_cache)
    with pytest.raises(RuntimeError, match="Simulated visual extraction failure"):
        failing_adapter.localize_moment(str(file1), ["q"])
    assert failing_cache.stats()["entries"] == 0


def test_fastapi_cache_auth_concurrency_timeout_and_diagnostics(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LUMAE_API_TOKEN", "v5-test-secret-token")
    monkeypatch.delenv("LUMAE_REQUIRE_AUTH_ALL", raising=False)

    predictor = ControlledTwoStagePredictor(delay_s=0.08)
    cache = VisualFeatureCache(FeatureCacheConfig(enabled=True, max_entries=8, max_bytes=4 * 1024 * 1024, ttl_seconds=120.0))
    adapter = CachedMomentDETRAdapter(predictor, cache=cache)

    orig_predictor = main.runtime.predictor
    orig_cache = main.runtime.feature_cache
    orig_load = main.runtime.load
    main.runtime.feature_cache = cache
    main.runtime.predictor = adapter
    main.runtime.device = "cpu"
    main.runtime.ensure_executor()
    monkeypatch.setattr(main.runtime, "load", lambda: None)

    fake_meta = {"filename": "ad.mp4", "duration_seconds": 25.0, "width": 960, "height": 540, "codec": "h264"}
    headers = {"Authorization": "Bearer v5-test-secret-token"}
    queries_json = json.dumps([{"id": "q1", "query": "product close up", "intent": "demo_moment"}])
    mp4_bytes = b"\x00\x00\x00\x18ftypmp42" + b"0" * 4096

    try:
        with patch.object(video_infra, "probe_video", return_value=fake_meta):
            with TestClient(main.app) as client:
                r_diag_unauth = client.get("/api/v1/diagnostics")
                assert r_diag_unauth.status_code == 401
                assert r_diag_unauth.json()["error"]["detail_code"] == "AUTH_REQUIRED"

                def send_req(fname: str):
                    return client.post(
                        "/api/v1/analyze",
                        headers=headers,
                        files={"video": (fname, mp4_bytes, "video/mp4")},
                        data={"queries": queries_json},
                    )

                with ThreadPoolExecutor(max_workers=2) as pool:
                    f1 = pool.submit(send_req, "video_one.mp4")
                    f2 = pool.submit(send_req, "video_two_renamed.mp4")
                    r1, r2 = f1.result(), f2.result()

                assert r1.status_code == 200
                assert r2.status_code == 200
                assert predictor.extract_calls == 1
                assert predictor.ground_calls == 2

                r_unauth = client.post(
                    "/api/v1/analyze",
                    files={"video": ("video_one.mp4", mp4_bytes, "video/mp4")},
                    data={"queries": queries_json},
                )
                assert r_unauth.status_code == 401
                assert r_unauth.json()["error"]["detail_code"] == "AUTH_REQUIRED"

                r_diag = client.get("/api/v1/diagnostics", headers=headers)
                assert r_diag.status_code == 200
                diag = r_diag.json()
                assert diag["runtime"]["decode_visual_invocations"] == 1
                assert diag["runtime"]["cache"]["hits"] == 1
                assert diag["runtime"]["cache"]["misses"] == 1
                assert "video_one.mp4" not in json.dumps(diag)
                assert "product close up" not in json.dumps(diag)

                r_health = client.get("/health")
                assert r_health.status_code == 200
                assert "video_one.mp4" not in json.dumps(r_health.json())

                leftovers = list(Path(tempfile.gettempdir()).glob("lumae_*.mp4"))
                assert leftovers == []
    finally:
        main.runtime.predictor = orig_predictor
        main.runtime.feature_cache = orig_cache
        main.runtime.load = orig_load


@pytest.mark.skipif(
    not (VIDEO_A.is_file() and M0_CKPT.is_file() and UPSTREAM_ROOT.is_dir() and CLIP_SOURCE_ROOT.is_dir() and CLIP_WEIGHTS.is_file()),
    reason="Local M0 checkpoint, pinned CLIP, or approved dev video fixture not present",
)
def test_real_cpu_numerical_parity_exact():
    """Mandatory Phase I gate: exact parity across reference, cache-disabled, cold-cache, and warm-cache."""
    from backend.scripts.profile_runtime import PinnedMomentDETRRunner

    runner = PinnedMomentDETRRunner(
        upstream_root=UPSTREAM_ROOT,
        clip_source_root=CLIP_SOURCE_ROOT,
        clip_weights=CLIP_WEIGHTS,
        checkpoint=M0_CKPT,
        expected_ckpt_sha256=DEFAULT_M0_CHECKPOINT_SHA256,
        device="cpu",
    )
    queries = [
        {"id": "q_hook", "query": "Opening attention-grabbing visual hook of the advertisement", "intent": "hook_candidate"},
        {"id": "q_demo", "query": "Close-up product demonstration of spraying the perfume bottle", "intent": "demo_moment"},
        {"id": "q_benefit", "query": "Final brand reveal and emotional payoff after using the product", "intent": "benefit_moment"},
    ]
    query_texts = [q["query"] for q in queries]

    ref_out = runner.run_profiled(VIDEO_A, queries)["payload"]["predictions"]

    disabled_adapter = CachedMomentDETRAdapter(
        runner,
        cache=VisualFeatureCache(FeatureCacheConfig(enabled=False)),
    )
    raw_disabled, tel_disabled = disabled_adapter.localize_moment_with_telemetry(str(VIDEO_A), query_texts)
    adapted_disabled = adapt_predictions(raw_disabled, queries, 25.0)
    assert tel_disabled["cache_status"] == "disabled"

    enabled_adapter = CachedMomentDETRAdapter(
        runner,
        cache=VisualFeatureCache(FeatureCacheConfig(enabled=True, max_entries=8, max_bytes=16 * 1024 * 1024, ttl_seconds=300.0)),
    )
    raw_cold, tel_cold = enabled_adapter.localize_moment_with_telemetry(str(VIDEO_A), query_texts)
    raw_warm, tel_warm = enabled_adapter.localize_moment_with_telemetry(str(VIDEO_A), query_texts)
    adapted_cold = adapt_predictions(raw_cold, queries, 25.0)
    adapted_warm = adapt_predictions(raw_warm, queries, 25.0)

    assert tel_cold["cache_status"] == "miss"
    assert tel_warm["cache_status"] == "hit"
    assert enabled_adapter.metrics_snapshot()["decode_visual_invocations"] == 1
    assert enabled_adapter.metrics_snapshot()["grounding_invocations"] == 2

    for label, candidate in [("disabled", adapted_disabled), ("cold", adapted_cold), ("warm", adapted_warm)]:
        assert len(candidate) == len(ref_out), f"{label} prediction count mismatch"
        for ref_item, cand_item in zip(ref_out, candidate):
            assert cand_item["query_id"] == ref_item["query_id"]
            assert cand_item["intent"] == ref_item["intent"]
            assert len(cand_item["windows"]) == len(ref_item["windows"])
            for rw, cw in zip(ref_item["windows"], cand_item["windows"]):
                assert abs(cw["start"] - rw["start"]) == 0.0, f"{label} start mismatch"
                assert abs(cw["end"] - rw["end"]) == 0.0, f"{label} end mismatch"
                assert abs(cw["confidence"] - rw["confidence"]) == 0.0, f"{label} confidence mismatch"
            assert len(cand_item["raw_saliency_scores"]) == len(ref_item["raw_saliency_scores"])
            for rs, cs in zip(ref_item["raw_saliency_scores"], cand_item["raw_saliency_scores"]):
                assert abs(cs - rs) == 0.0, f"{label} saliency mismatch"
            if min(ref_item["raw_saliency_scores"]) < 0.0:
                assert min(cand_item["raw_saliency_scores"]) < 0.0
