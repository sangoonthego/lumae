"""LUMAE V5/V5.2 — Interleaved CPU/GPU benchmark and numerical parity harness.

Runs against the canonical modular backend (`backend.app.*`) and preserves all
historical V4.1 and V5 artifacts untouched unless explicitly overridden via `--out-dir`.
Never fabricates GPU measurements when run on CPU.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import platform
import shutil
import socket
import statistics
import sys
import tempfile
import threading
import time
from typing import Any

import requests
import torch
import uvicorn

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.config import DEFAULT_M0_CHECKPOINT_SHA256  # noqa: E402
from backend.app.inference.adapter import CachedMomentDETRAdapter  # noqa: E402
from backend.app.inference.feature_cache import FeatureCacheConfig, VisualFeatureCache  # noqa: E402
from backend.app.inference.moment_detr import load_predictor  # noqa: E402
from backend.app.infrastructure.checkpoint import compute_file_sha256  # noqa: E402
from backend.app.infrastructure.video import probe_video  # noqa: E402
from backend.app.main import app as canonical_app, runtime as canonical_runtime  # noqa: E402
from backend.app.services.predictions import adapt_predictions  # noqa: E402
from backend.scripts.profile_runtime import PinnedMomentDETRRunner  # noqa: E402

DEFAULT_UPSTREAM = REPO_ROOT / "research_outputs/p0_20261103_01/upstream"
DEFAULT_CLIP_SOURCE = Path(
    os.getenv(
        "LUMAE_CLIP_SOURCE_ROOT",
        r"E:\LUMAE\work\d1500\d1500_agent_20261106_01\feature_extractor_source",
    )
)
DEFAULT_CLIP_WEIGHTS = REPO_ROOT / "local_data/cache/clip_weights/ViT-B-32.pt"
DEFAULT_M0_CKPT = REPO_ROOT / "research_outputs/p0_20261103_01/assets/M0_pretrained.ckpt"
DEFAULT_VIDEO_A = REPO_ROOT / "public/mock/perfume_ad.mp4"
DEFAULT_VIDEO_B = REPO_ROOT / "public/lumae-demo.mp4"

QUERIES_Q1 = [
    {"id": "q_demo", "query": "Close-up product demonstration of spraying the perfume bottle", "intent": "demo_moment"}
]
QUERIES_Q2 = [
    {"id": "q_benefit", "query": "Final brand reveal and emotional payoff after using the product", "intent": "benefit_moment"}
]
QUERIES_MULTI_3 = [
    {"id": "q_hook", "query": "Opening attention-grabbing visual hook of the advertisement", "intent": "hook_candidate"},
    {"id": "q_demo", "query": "Close-up product demonstration of spraying the perfume bottle", "intent": "demo_moment"},
    {"id": "q_benefit", "query": "Final brand reveal and emotional payoff after using the product", "intent": "benefit_moment"},
]


def _summarize(samples: list[float]) -> dict[str, Any]:
    if not samples:
        return {"n": 0, "raw_ms": []}
    return {
        "n": len(samples),
        "median_ms": round(statistics.median(samples), 2),
        "mean_ms": round(statistics.mean(samples), 2),
        "min_ms": round(min(samples), 2),
        "max_ms": round(max(samples), 2),
        "stdev_ms": round(statistics.stdev(samples), 2) if len(samples) >= 2 else 0.0,
        "raw_ms": [round(x, 2) for x in samples],
    }


def _cuda_memory_snapshot(device: str) -> dict[str, float | None]:
    if device == "cuda" and torch.cuda.is_available():
        return {
            "allocated_mb": round(torch.cuda.memory_allocated() / (1024 * 1024), 2),
            "reserved_mb": round(torch.cuda.memory_reserved() / (1024 * 1024), 2),
            "peak_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2),
            "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / (1024 * 1024), 2),
        }
    return {"allocated_mb": None, "reserved_mb": None, "peak_allocated_mb": None, "peak_reserved_mb": None}


def _reset_cuda_peak(device: str) -> None:
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def _compare_predictions(ref: list[dict[str, Any]], cand: list[dict[str, Any]], atol: float, rtol: float) -> dict[str, Any]:
    max_span_diff = 0.0
    max_conf_diff = 0.0
    max_sal_diff = 0.0
    top1_match = True
    neg_sal_preserved = True
    order_match = len(ref) == len(cand)
    for r_item, c_item in zip(ref, cand):
        if r_item["query_id"] != c_item["query_id"] or len(r_item["windows"]) != len(c_item["windows"]):
            order_match = False
            top1_match = False
            continue
        if r_item["windows"] and c_item["windows"]:
            rw0, cw0 = r_item["windows"][0], c_item["windows"][0]
            if (
                abs(rw0["start"] - cw0["start"]) > atol + rtol * abs(rw0["start"])
                or abs(rw0["end"] - cw0["end"]) > atol + rtol * abs(rw0["end"])
                or abs(rw0["confidence"] - cw0["confidence"]) > atol + rtol * abs(rw0["confidence"])
            ):
                top1_match = False
        for rw, cw in zip(r_item["windows"], c_item["windows"]):
            max_span_diff = max(max_span_diff, abs(rw["start"] - cw["start"]), abs(rw["end"] - cw["end"]))
            max_conf_diff = max(max_conf_diff, abs(rw["confidence"] - cw["confidence"]))
        if len(r_item["raw_saliency_scores"]) != len(c_item["raw_saliency_scores"]):
            order_match = False
        for rs, cs in zip(r_item["raw_saliency_scores"], c_item["raw_saliency_scores"]):
            max_sal_diff = max(max_sal_diff, abs(rs - cs))
        if r_item["raw_saliency_scores"] and min(r_item["raw_saliency_scores"]) < 0.0:
            if not c_item["raw_saliency_scores"] or min(c_item["raw_saliency_scores"]) >= 0.0:
                neg_sal_preserved = False

    passed = (
        order_match
        and top1_match
        and neg_sal_preserved
        and max_span_diff <= atol
        and max_conf_diff <= atol
        and max_sal_diff <= atol
    )
    return {
        "passed": passed,
        "max_span_abs_diff": max_span_diff,
        "max_confidence_abs_diff": max_conf_diff,
        "max_saliency_abs_diff": max_sal_diff,
        "top1_match": top1_match,
        "query_order_preserved": order_match,
        "negative_saliency_preserved": neg_sal_preserved,
    }


def _load_backend(args: argparse.Namespace):
    if args.mode == "pinned":
        runner = PinnedMomentDETRRunner(
            upstream_root=Path(args.upstream_root),
            clip_source_root=Path(args.clip_source_root),
            clip_weights=Path(args.clip_weights),
            checkpoint=Path(args.checkpoint),
            expected_ckpt_sha256=DEFAULT_M0_CHECKPOINT_SHA256,
            device=args.device,
        )
        runner.warmup()
        return runner, runner.timings
    t0 = time.perf_counter()
    predictor = load_predictor(
        Path(args.upstream_root),
        Path(args.checkpoint),
        expected_sha256=DEFAULT_M0_CHECKPOINT_SHA256,
        device=args.device,
    )
    return predictor, {"official_load_ms": round((time.perf_counter() - t0) * 1000.0, 2)}


def _run_reference(
    predictor: Any, mode: str, video_path: Path, queries: list[dict[str, Any]], duration: float
) -> list[dict[str, Any]]:
    if mode == "pinned":
        return predictor.run_profiled(video_path, queries)["payload"]["predictions"]
    raw = predictor.localize_moment(video_path=str(video_path), query_list=[q["query"] for q in queries])
    return adapt_predictions(raw, queries, duration)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def run_http_b8_scenario(
    predictor: Any,
    video_a: Path,
    *,
    repeats_warm: int = 3,
) -> dict[str, Any]:
    """Measure live authenticated loopback HTTP cold miss, concurrent duplicate B8, and warm hits."""
    token = "v5-benchmark-ephemeral-token"
    prev_token = os.environ.get("LUMAE_API_TOKEN")
    os.environ["LUMAE_API_TOKEN"] = token

    cache = VisualFeatureCache(
        FeatureCacheConfig(enabled=True, max_entries=16, max_bytes=32 * 1024 * 1024, ttl_seconds=600.0)
    )
    adapter = CachedMomentDETRAdapter(predictor, cache=cache)

    orig_predictor = canonical_runtime.predictor
    orig_cache = canonical_runtime.feature_cache
    orig_load = canonical_runtime.load
    canonical_runtime.feature_cache = cache
    canonical_runtime.predictor = adapter
    canonical_runtime.device = str(adapter.device)
    canonical_runtime.ensure_executor()
    canonical_runtime.load = lambda: None  # type: ignore[method-assign]

    port = _free_port()
    base = f"http://127.0.0.1:{port}"
    config = uvicorn.Config(canonical_app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    for _ in range(50):
        try:
            if requests.get(f"{base}/health", timeout=2).status_code == 200:
                break
        except Exception:
            time.sleep(0.1)

    headers = {"Authorization": f"Bearer {token}"}
    q1_json = json.dumps(QUERIES_Q1)
    q2_json = json.dumps(QUERIES_Q2)
    video_bytes = video_a.read_bytes()

    def post_once(filename: str, q_json: str) -> tuple[int, float, dict[str, Any]]:
        t0 = time.perf_counter()
        resp = requests.post(
            f"{base}/api/v1/analyze",
            headers=headers,
            files={"video": (filename, video_bytes, "video/mp4")},
            data={"queries": q_json},
            timeout=120,
        )
        return resp.status_code, round((time.perf_counter() - t0) * 1000.0, 2), resp.json()

    try:
        t_conc = time.perf_counter()
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(post_once, "perfume_concurrent_1.mp4", q1_json)
            f2 = pool.submit(post_once, "perfume_concurrent_2.mp4", q2_json)
            s1, ms1, _ = f1.result()
            s2, ms2, _ = f2.result()
        concurrent_wall_ms = round((time.perf_counter() - t_conc) * 1000.0, 2)
        diag_after_b8 = requests.get(f"{base}/api/v1/diagnostics", headers=headers, timeout=5).json()

        warm_http_ms: list[float] = []
        for idx in range(repeats_warm):
            st, ms, _ = post_once(f"perfume_warm_{idx}.mp4", q2_json if idx % 2 else q1_json)
            assert st == 200
            warm_http_ms.append(ms)

        adapter.cache = VisualFeatureCache(FeatureCacheConfig(enabled=False))
        uncached_http_ms: list[float] = []
        for idx in range(repeats_warm):
            st, ms, _ = post_once(f"perfume_uncached_{idx}.mp4", q1_json)
            assert st == 200
            uncached_http_ms.append(ms)

        return {
            "video_bytes": len(video_bytes),
            "b8_concurrent_pair": {
                "statuses": [s1, s2],
                "request_ms": [ms1, ms2],
                "combined_wall_ms": concurrent_wall_ms,
                "decode_visual_invocations_total": diag_after_b8["runtime"]["decode_visual_invocations"],
                "grounding_invocations_total": diag_after_b8["runtime"]["grounding_invocations"],
                "cache_hits": diag_after_b8["runtime"]["cache"]["hits"],
                "cache_misses": diag_after_b8["runtime"]["cache"]["misses"],
            },
            "http_warm_cache": _summarize(warm_http_ms),
            "http_uncached_baseline": _summarize(uncached_http_ms),
            "http_speedup_ratio": round(
                statistics.median(uncached_http_ms) / max(0.01, statistics.median(warm_http_ms)), 2
            ),
        }
    finally:
        server.should_exit = True
        thread.join(timeout=5)
        canonical_runtime.predictor = orig_predictor
        canonical_runtime.feature_cache = orig_cache
        canonical_runtime.load = orig_load
        if prev_token is None:
            os.environ.pop("LUMAE_API_TOKEN", None)
        else:
            os.environ["LUMAE_API_TOKEN"] = prev_token


def main() -> int:
    parser = argparse.ArgumentParser(description="LUMAE interleaved CPU/GPU benchmark & numerical parity CLI")
    parser.add_argument("--mode", choices=["pinned", "official"], default="pinned")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--upstream-root", default=str(DEFAULT_UPSTREAM))
    parser.add_argument("--clip-source-root", default=str(DEFAULT_CLIP_SOURCE))
    parser.add_argument("--clip-weights", default=str(DEFAULT_CLIP_WEIGHTS))
    parser.add_argument("--checkpoint", default=str(DEFAULT_M0_CKPT))
    parser.add_argument("--video-a", default=str(DEFAULT_VIDEO_A))
    parser.add_argument("--video-b", default=str(DEFAULT_VIDEO_B))
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "docs/engineering/v5_2_benchmarks"))
    parser.add_argument("--tag", default=None, help="Output file suffix tag (defaults to device: cpu or gpu)")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("ERROR: --device cuda requested, but torch.cuda.is_available() is False.")

    tag = args.tag or ("gpu" if args.device == "cuda" else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sync_cuda = args.device == "cuda"

    video_a = Path(args.video_a).resolve()
    video_b = Path(args.video_b).resolve()
    meta_a = probe_video(str(video_a), video_a.name)
    meta_b = probe_video(str(video_b), video_b.name)
    sha_a = compute_file_sha256(video_a)
    sha_b = compute_file_sha256(video_b)

    predictor, startup_timings = _load_backend(args)

    env_meta = {
        "mode": args.mode,
        "device": args.device,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": torch.cuda.get_device_name(0) if (args.device == "cuda" and torch.cuda.is_available()) else None,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cpu_count": os.cpu_count(),
        "platform": platform.platform(),
        "checkpoint_sha256": DEFAULT_M0_CHECKPOINT_SHA256,
        "warmup_runs": args.warmup,
        "measured_runs": args.repeats,
        "videos": {
            "video_a": {"filename": video_a.name, "sha256": sha_a, "bytes": video_a.stat().st_size, **meta_a},
            "video_b": {"filename": video_b.name, "sha256": sha_b, "bytes": video_b.stat().st_size, **meta_b},
        },
    }

    predeclared_atol = 0.0 if args.device == "cpu" else 1e-5
    predeclared_rtol = 0.0 if args.device == "cpu" else 1e-4

    adapter_disabled = CachedMomentDETRAdapter(predictor, cache=VisualFeatureCache(FeatureCacheConfig(enabled=False)))
    adapter_enabled = CachedMomentDETRAdapter(
        predictor,
        cache=VisualFeatureCache(
            FeatureCacheConfig(enabled=True, max_entries=16, max_bytes=32 * 1024 * 1024, ttl_seconds=1800.0)
        ),
    )

    parity_cases: dict[str, Any] = {}
    for case_id, vpath, vmeta, queries in [
        ("P1_videoA_single_query", video_a, meta_a, QUERIES_Q1),
        ("P2_videoA_multi_3_queries", video_a, meta_a, QUERIES_MULTI_3),
        ("P3_videoB_single_query", video_b, meta_b, QUERIES_Q1),
    ]:
        qtexts = [q["query"] for q in queries]
        ref_preds = _run_reference(predictor, args.mode, vpath, queries, vmeta["duration_seconds"])
        adapter_enabled.clear_cache()

        raw_dis, _ = adapter_disabled.localize_moment_with_telemetry(str(vpath), qtexts, sync_cuda=sync_cuda)
        raw_cold, tel_cold = adapter_enabled.localize_moment_with_telemetry(str(vpath), qtexts, sync_cuda=sync_cuda)
        raw_warm, tel_warm = adapter_enabled.localize_moment_with_telemetry(str(vpath), qtexts, sync_cuda=sync_cuda)

        preds_dis = adapt_predictions(raw_dis, queries, vmeta["duration_seconds"])
        preds_cold = adapt_predictions(raw_cold, queries, vmeta["duration_seconds"])
        preds_warm = adapt_predictions(raw_warm, queries, vmeta["duration_seconds"])

        parity_cases[case_id] = {
            "cold_cache_status": tel_cold["cache_status"],
            "warm_cache_status": tel_warm["cache_status"],
            "visual_tensor_shape": tel_cold["visual_tensor_shape"],
            "visual_tensor_nbytes": tel_cold["visual_tensor_nbytes"],
            "reference_vs_adapter_disabled": _compare_predictions(ref_preds, preds_dis, predeclared_atol, predeclared_rtol),
            "reference_vs_cache_cold": _compare_predictions(ref_preds, preds_cold, predeclared_atol, predeclared_rtol),
            "reference_vs_cache_warm": _compare_predictions(ref_preds, preds_warm, predeclared_atol, predeclared_rtol),
            "sample_top1_reference": [p["windows"][0] for p in ref_preds],
            "sample_top1_warm": [p["windows"][0] for p in preds_warm],
        }

    all_parity_passed = all(
        c["reference_vs_adapter_disabled"]["passed"]
        and c["reference_vs_cache_cold"]["passed"]
        and c["reference_vs_cache_warm"]["passed"]
        for c in parity_cases.values()
    )

    parity_report = {
        "schema_version": "1.0",
        "environment": env_meta,
        "predeclared_tolerance": {"atol": predeclared_atol, "rtol": predeclared_rtol},
        "all_passed": all_parity_passed,
        "cases": parity_cases,
    }
    (out_dir / f"runtime_parity_{tag}_v5.json").write_text(json.dumps(parity_report, indent=2) + "\n", encoding="utf-8")

    for _ in range(args.warmup):
        adapter_disabled.localize_moment_with_telemetry(
            str(video_a), [QUERIES_Q1[0]["query"]], video_sha256=sha_a, sync_cuda=sync_cuda
        )
    adapter_disabled.reset_metrics()
    adapter_enabled.clear_cache()
    adapter_enabled.reset_metrics()

    tmp_dir = Path(tempfile.mkdtemp(prefix="lumae_v5_bench_"))
    renamed_video_a = tmp_dir / "renamed_perfume_copy.mp4"
    shutil.copy2(video_a, renamed_video_a)

    baseline_scenarios: dict[str, Any] = {}
    optimized_scenarios: dict[str, Any] = {}

    def run_interleaved(
        scenario_id: str,
        description: str,
        vpath: Path,
        vsha: str,
        queries: list[dict[str, Any]],
        *,
        prepopulate_vpath: Path | None = None,
        prepopulate_vsha: str | None = None,
        clear_each_iter: bool = False,
        n_reps: int | None = None,
    ) -> None:
        reps = n_reps if n_reps is not None else args.repeats
        qtexts = [q["query"] for q in queries]
        base_totals: list[float] = []
        opt_totals: list[float] = []
        base_visual: list[float] = []
        opt_visual: list[float] = []
        opt_lookup: list[float] = []
        opt_text: list[float] = []
        opt_fwd: list[float] = []
        base_text: list[float] = []
        base_fwd: list[float] = []
        cache_statuses: list[str] = []

        adapter_disabled.reset_metrics()
        adapter_enabled.clear_cache()
        adapter_enabled.reset_metrics()

        if prepopulate_vpath is not None:
            adapter_enabled.localize_moment_with_telemetry(
                str(prepopulate_vpath),
                [QUERIES_Q1[0]["query"]],
                video_sha256=prepopulate_vsha,
                sync_cuda=sync_cuda,
            )
            adapter_enabled.reset_metrics()

        _reset_cuda_peak(args.device)
        for _ in range(reps):
            if clear_each_iter:
                adapter_enabled.clear_cache()

            _, tel_b = adapter_disabled.localize_moment_with_telemetry(
                str(vpath), qtexts, video_sha256=vsha, sync_cuda=sync_cuda
            )
            _, tel_o = adapter_enabled.localize_moment_with_telemetry(
                str(vpath), qtexts, video_sha256=vsha, sync_cuda=sync_cuda
            )

            sb = tel_b["stages_ms"]
            so = tel_o["stages_ms"]
            base_totals.append(sb["total_ms"])
            opt_totals.append(so["total_ms"])
            base_visual.append(sb.get("visual_extract_ms", 0.0))
            opt_visual.append(so.get("visual_extract_ms", 0.0))
            opt_lookup.append(so.get("cache_lookup_ms", 0.0))
            base_text.append(sb.get("clip_text_encode_ms", 0.0))
            opt_text.append(so.get("clip_text_encode_ms", 0.0))
            base_fwd.append(sb.get("tef_and_forward_ms", 0.0))
            opt_fwd.append(so.get("tef_and_forward_ms", 0.0))
            cache_statuses.append(tel_o["cache_status"])

        mem = _cuda_memory_snapshot(args.device)
        b_metrics = adapter_disabled.metrics_snapshot()
        o_metrics = adapter_enabled.metrics_snapshot()
        med_b = statistics.median(base_totals)
        med_o = statistics.median(opt_totals)

        baseline_scenarios[scenario_id] = {
            "description": description,
            "video": vpath.name,
            "query_count": len(queries),
            "total_ms": _summarize(base_totals),
            "visual_extract_ms": _summarize(base_visual),
            "clip_text_encode_ms": _summarize(base_text),
            "tef_and_forward_ms": _summarize(base_fwd),
            "invocations": {
                "decode_visual": b_metrics["decode_visual_invocations"],
                "text_encode": b_metrics["text_encode_invocations"],
                "grounding": b_metrics["grounding_invocations"],
            },
            "memory": mem,
        }
        optimized_scenarios[scenario_id] = {
            "description": description,
            "video": vpath.name,
            "query_count": len(queries),
            "cache_statuses": cache_statuses,
            "total_ms": _summarize(opt_totals),
            "visual_extract_ms": _summarize(opt_visual),
            "cache_lookup_ms": _summarize(opt_lookup),
            "clip_text_encode_ms": _summarize(opt_text),
            "tef_and_forward_ms": _summarize(opt_fwd),
            "invocations": {
                "decode_visual": o_metrics["decode_visual_invocations"],
                "text_encode": o_metrics["text_encode_invocations"],
                "grounding": o_metrics["grounding_invocations"],
            },
            "cache_stats": o_metrics["cache"],
            "memory": mem,
            "speedup_vs_baseline": round(med_b / max(0.01, med_o), 2),
            "latency_reduction_pct": round((1.0 - (med_o / max(0.01, med_b))) * 100.0, 2),
        }

    try:
        run_interleaved(
            "B1_new_video_1q_cold_cache",
            "New video, 1 query (cold feature cache vs uncached baseline)",
            video_a,
            sha_a,
            QUERIES_Q1,
            clear_each_iter=True,
            n_reps=min(args.repeats, 5),
        )
        run_interleaved(
            "B2_same_video_diff_query_warm",
            "Same video, different query across requests (warm hit vs baseline)",
            video_a,
            sha_a,
            QUERIES_Q2,
            prepopulate_vpath=video_a,
            prepopulate_vsha=sha_a,
        )
        run_interleaved(
            "B3_same_video_same_query_warm",
            "Same video, identical repeated query (warm hit vs baseline)",
            video_a,
            sha_a,
            QUERIES_Q1,
            prepopulate_vpath=video_a,
            prepopulate_vsha=sha_a,
        )
        run_interleaved(
            "B4_same_video_multi_3q_warm",
            "Same video, 3 queries within one request (warm hit vs baseline)",
            video_a,
            sha_a,
            QUERIES_MULTI_3,
            prepopulate_vpath=video_a,
            prepopulate_vsha=sha_a,
        )
        run_interleaved(
            "B5_diff_video_same_query_miss",
            "Different video, same query (cache miss after Video A cached)",
            video_b,
            sha_b,
            QUERIES_Q1,
            prepopulate_vpath=video_a,
            prepopulate_vsha=sha_a,
            clear_each_iter=True,
            n_reps=min(args.repeats, 5),
        )
        run_interleaved(
            "B6_longer_video_30s_warm",
            "Longer approved development video (30s, 15 frames, warm hit vs baseline)",
            video_b,
            sha_b,
            QUERIES_Q1,
            prepopulate_vpath=video_b,
            prepopulate_vsha=sha_b,
        )
        run_interleaved(
            "B7_same_bytes_diff_filename_warm",
            "Identical video bytes under different filename (content-addressed warm hit)",
            renamed_video_a,
            sha_a,
            QUERIES_Q2,
            prepopulate_vpath=video_a,
            prepopulate_vsha=sha_a,
            n_reps=min(args.repeats, 5),
        )

        tiny_cache = VisualFeatureCache(
            FeatureCacheConfig(enabled=True, max_entries=1, max_bytes=32 * 1024 * 1024, ttl_seconds=600.0)
        )
        thrash_adapter = CachedMomentDETRAdapter(predictor, cache=tiny_cache)
        b9_base_ms: list[float] = []
        b9_opt_ms: list[float] = []
        for idx in range(4):
            vp, vs = (video_a, sha_a) if idx % 2 == 0 else (video_b, sha_b)
            _, tb = adapter_disabled.localize_moment_with_telemetry(
                str(vp), [QUERIES_Q1[0]["query"]], video_sha256=vs, sync_cuda=sync_cuda
            )
            _, to = thrash_adapter.localize_moment_with_telemetry(
                str(vp), [QUERIES_Q1[0]["query"]], video_sha256=vs, sync_cuda=sync_cuda
            )
            b9_base_ms.append(tb["stages_ms"]["total_ms"])
            b9_opt_ms.append(to["stages_ms"]["total_ms"])
        b9_metrics = thrash_adapter.metrics_snapshot()
        baseline_scenarios["B9_alternating_under_pressure"] = {
            "description": "Alternating Video A / Video B under max_entries=1 cache pressure",
            "total_ms": _summarize(b9_base_ms),
        }
        optimized_scenarios["B9_alternating_under_pressure"] = {
            "description": "Alternating Video A / Video B under max_entries=1 cache pressure",
            "total_ms": _summarize(b9_opt_ms),
            "invocations": {
                "decode_visual": b9_metrics["decode_visual_invocations"],
                "grounding": b9_metrics["grounding_invocations"],
            },
            "cache_stats": b9_metrics["cache"],
            "speedup_vs_baseline": round(statistics.median(b9_base_ms) / max(0.01, statistics.median(b9_opt_ms)), 2),
        }

        b8_http = run_http_b8_scenario(predictor, video_a, repeats_warm=min(args.repeats, 5))

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    baseline_report = {
        "schema_version": "1.0",
        "variant": "baseline_cache_disabled",
        "environment": env_meta,
        "startup_timings_ms": startup_timings,
        "scenarios": baseline_scenarios,
        "http_loopback_b8": {"http_uncached_baseline": b8_http["http_uncached_baseline"], "video_bytes": b8_http["video_bytes"]},
    }
    optimized_report = {
        "schema_version": "1.0",
        "variant": "optimized_visual_feature_cache",
        "environment": env_meta,
        "startup_timings_ms": startup_timings,
        "scenarios": optimized_scenarios,
        "http_loopback_b8": b8_http,
    }

    (out_dir / f"runtime_baseline_{tag}_v5.json").write_text(json.dumps(baseline_report, indent=2) + "\n", encoding="utf-8")
    (out_dir / f"runtime_optimized_{tag}_v5.json").write_text(json.dumps(optimized_report, indent=2) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "parity_all_passed": all_parity_passed,
                "out_dir": str(out_dir),
                "tag": tag,
                "summary_speedups": {
                    k: {
                        "baseline_med_ms": baseline_scenarios[k]["total_ms"]["median_ms"],
                        "optimized_med_ms": v["total_ms"]["median_ms"],
                        "speedup": v["speedup_vs_baseline"],
                    }
                    for k, v in optimized_scenarios.items()
                },
                "b8_http": b8_http,
            },
            indent=2,
        )
    )
    return 0 if all_parity_passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
