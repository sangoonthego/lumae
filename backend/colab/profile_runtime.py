"""Stage-instrumented real inference verifier & profiler for LUMAE Moment-DETR serving.

Supports two execution modes:
  - `pinned`: uses pinned Moment-DETR upstream + pinned run_on_video/clip + verified
    ViT-B-32.pt + M0_pretrained.ckpt + system ffmpeg subprocess (runs on CPU or CUDA).
  - `official`: uses external run_on_video.run.MomentDETRPredictor via lumae_api.load_predictor()
    on Colab GPU (with CUDA sync and peak VRAM instrumentation).

Strictly uses development/synthetic MP4 fixtures — never touches locked Test-378 data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from backend.colab import lumae_api as api

PINNED_CLIP_WEIGHTS_SHA256 = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _reset_cuda_peak(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def _cuda_mem_mb(device: torch.device) -> dict[str, float | None]:
    if device.type != "cuda":
        return {"peak_allocated_mb": None, "peak_reserved_mb": None}
    return {
        "peak_allocated_mb": round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2),
        "peak_reserved_mb": round(torch.cuda.max_memory_reserved(device) / (1024 * 1024), 2),
    }


def _summarize(values: list[float]) -> dict[str, float]:
    if not values:
        return {"n": 0, "median_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0, "mean_ms": 0.0, "stdev_ms": 0.0}
    return {
        "n": len(values),
        "median_ms": round(statistics.median(values), 2),
        "min_ms": round(min(values), 2),
        "max_ms": round(max(values), 2),
        "mean_ms": round(statistics.mean(values), 2),
        "stdev_ms": round(statistics.stdev(values), 2) if len(values) > 1 else 0.0,
    }


def _decode_video_ffmpeg_rgb24(video_path: Path, width: int, height: int, duration: float, framerate: float = 0.5, size: int = 224) -> np.ndarray:
    """Match run_on_video/data_utils.py VideoLoader exactly using system ffmpeg subprocess."""
    if height >= width:
        out_h, out_w = int(height * size / width), size
    else:
        out_h, out_w = size, int(width * size / height)
    fps = framerate
    if duration > 0 and duration < (1.0 / fps) + 0.1:
        fps = 2.0 / max(int(duration), 1)
    crop_x = int((out_w - size) / 2.0)
    crop_y = int((out_h - size) / 2.0)
    vf = f"fps={fps},scale={out_w}:{out_h},crop={size}:{size}:{crop_x}:{crop_y}"
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(video_path), "-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
        capture_output=True,
        check=True,
        timeout=60,
    )
    arr = np.frombuffer(proc.stdout, dtype=np.uint8)
    frames = arr.reshape(-1, size, size, 3)
    return frames


class PinnedMomentDETRRunner:
    """Exact mathematical equivalent of run_on_video.run.MomentDETRPredictor using pinned local modules."""

    def __init__(
        self,
        upstream_root: Path,
        clip_source_root: Path,
        clip_weights: Path,
        checkpoint: Path,
        expected_ckpt_sha256: str,
        device: str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.timings: dict[str, float] = {}

        # 1. Checkpoint SHA-256 verification
        t0 = time.perf_counter()
        self.checkpoint_sha256 = api.verify_checkpoint_integrity(checkpoint, expected_ckpt_sha256)
        self.timings["checkpoint_verify_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        # Verify pinned CLIP weights SHA-256
        clip_sha = api.verify_checkpoint_integrity(clip_weights, PINNED_CLIP_WEIGHTS_SHA256)
        self.clip_weights_sha256 = clip_sha

        # 2. Load Moment-DETR safely with weights_only=True + safe_globals([argparse.Namespace])
        upstream_str = str(upstream_root.resolve())
        if upstream_str not in sys.path:
            sys.path.insert(0, upstream_str)
        from moment_detr.model import build_model
        from moment_detr.span_utils import span_cxw_to_xx

        self._span_cxw_to_xx = span_cxw_to_xx

        _reset_cuda_peak(self.device)
        t0 = time.perf_counter()
        with torch.serialization.safe_globals([argparse.Namespace]):
            ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
        opt = ckpt["opt"]
        opt.device = self.device
        self.opt = opt
        self.clip_len = int(getattr(opt, "clip_length", 2))
        model, _ = build_model(opt)
        model.load_state_dict(ckpt["model"], strict=True)
        model.to(self.device)
        model.eval()
        _sync(self.device)
        self.model = model
        self.timings["model_load_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        # 3. Load pinned Moment-DETR CLIP ViT-B/32
        clip_str = str(clip_source_root.resolve())
        if clip_str not in sys.path:
            sys.path.insert(0, clip_str)
        from run_on_video.clip.clip import load as clip_load, tokenize as clip_tokenize

        t0 = time.perf_counter()
        clip_model, _ = clip_load(str(clip_weights.resolve()), device=self.device, jit=False)
        clip_model.eval()
        _sync(self.device)
        self.clip_model = clip_model
        self.clip_tokenize = clip_tokenize
        self.timings["clip_init_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        self.init_memory = _cuda_mem_mb(self.device)

        self._mean = torch.tensor(CLIP_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        self._std = torch.tensor(CLIP_STD, dtype=torch.float32).view(1, 3, 1, 1)

    def warmup(self) -> float:
        t0 = time.perf_counter()
        vid = torch.zeros((1, 8, 514), dtype=torch.float32, device=self.device)
        vmask = torch.ones((1, 8), dtype=torch.bool, device=self.device)
        txt = torch.zeros((1, 6, 512), dtype=torch.float32, device=self.device)
        tmask = torch.ones((1, 6), dtype=torch.bool, device=self.device)
        with torch.inference_mode():
            _ = self.model(txt, tmask, vid, vmask)
        _sync(self.device)
        ms = round((time.perf_counter() - t0) * 1000, 2)
        self.timings["warmup_ms"] = ms
        return ms

    def run_profiled(self, video_path: Path, queries: list[dict]) -> dict[str, Any]:
        stages: dict[str, float] = {}
        _reset_cuda_peak(self.device)
        e2e_t0 = time.perf_counter()

        # Probe
        t0 = time.perf_counter()
        meta = api.probe_video(str(video_path), video_path.name)
        stages["probe_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        # Decode
        t0 = time.perf_counter()
        frames_np = _decode_video_ffmpeg_rgb24(
            video_path,
            width=meta["width"],
            height=meta["height"],
            duration=meta["duration_seconds"],
            framerate=1.0 / self.clip_len,
            size=224,
        )
        stages["video_decode_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        # Preprocess
        t0 = time.perf_counter()
        frames = torch.from_numpy(frames_np.astype(np.float32)).permute(0, 3, 1, 2) / 255.0
        frames = (frames - self._mean) / (self._std + 1e-8)
        n_frames = int(frames.shape[0])
        stages["frame_preprocess_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        # CLIP visual encode
        t0 = time.perf_counter()
        vid_chunks = []
        bsz = 60
        with torch.inference_mode():
            for i in range(0, n_frames, bsz):
                batch = frames[i : i + bsz].to(self.device)
                feats = self.clip_model.encode_image(batch).float()
                vid_chunks.append(feats)
            vid_feats = torch.cat(vid_chunks, dim=0)
            vid_feats = vid_feats / (vid_feats.norm(dim=-1, keepdim=True) + 1e-5)
            # Match max_v_l=75 cap
            vid_feats = vid_feats[: int(getattr(self.opt, "max_v_l", 75))]
            ctx_l = int(vid_feats.shape[0])
            tef_st = torch.arange(0, ctx_l, dtype=torch.float32, device=self.device) / ctx_l
            tef_ed = tef_st + (1.0 / ctx_l)
            tef = torch.stack([tef_st, tef_ed], dim=1)
            vid_with_tef = torch.cat([vid_feats, tef], dim=1)  # (Lv, 514)
        _sync(self.device)
        stages["clip_visual_encode_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        # CLIP text encode
        query_texts = [q["query"] for q in queries]
        t0 = time.perf_counter()
        with torch.inference_mode():
            tokens = self.clip_tokenize(query_texts, context_length=77).to(self.device)
            txt_out = self.clip_model.encode_text(tokens)["last_hidden_state"].float()
            valid_lens = (tokens != 0).sum(dim=1).tolist()
            max_q_l = int(getattr(self.opt, "max_q_l", 32))
            seq_list = []
            for j, vlen in enumerate(valid_lens):
                trimmed = txt_out[j, : min(int(vlen), max_q_l)]
                trimmed = trimmed / (trimmed.norm(dim=-1, keepdim=True) + 1e-5)
                seq_list.append(trimmed)
        _sync(self.device)
        stages["clip_text_encode_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        # Moment-DETR forward
        t0 = time.perf_counter()
        n_q = len(seq_list)
        max_len = max(int(s.shape[0]) for s in seq_list)
        src_txt = torch.zeros((n_q, max_len, 512), dtype=torch.float32, device=self.device)
        src_txt_mask = torch.zeros((n_q, max_len), dtype=torch.bool, device=self.device)
        for j, seq in enumerate(seq_list):
            src_txt[j, : seq.shape[0]] = seq
            src_txt_mask[j, : seq.shape[0]] = True
        src_vid = vid_with_tef.unsqueeze(0).expand(n_q, -1, -1).contiguous()
        src_vid_mask = torch.ones((n_q, ctx_l), dtype=torch.bool, device=self.device)

        with torch.inference_mode():
            outputs = self.model(src_txt, src_txt_mask, src_vid, src_vid_mask)
        _sync(self.device)
        stages["tef_and_forward_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        # Post-processing (official Moment-DETR span decode + softmax score)
        t0 = time.perf_counter()
        prob = F.softmax(outputs["pred_logits"], dim=-1)
        scores = prob[..., 0].detach().cpu().numpy()  # foreground class index 0
        pred_spans = outputs["pred_spans"].detach().cpu()
        saliency = outputs["saliency_scores"].detach().cpu().numpy()
        max_v_sec = ctx_l * self.clip_len
        raw_output = []
        for idx, q_text in enumerate(query_texts):
            spans_xx = self._span_cxw_to_xx(pred_spans[idx]).numpy() * max_v_sec
            order = np.argsort(scores[idx])[::-1]
            windows = [
                [
                    float(max(0.0, min(max_v_sec, spans_xx[k, 0]))),
                    float(max(0.0, min(max_v_sec, spans_xx[k, 1]))),
                    float(scores[idx, k]),
                ]
                for k in order
            ]
            raw_output.append(
                {
                    "query": q_text,
                    "pred_relevant_windows": windows,
                    "pred_saliency_scores": [float(x) for x in saliency[idx, :ctx_l]],
                }
            )
        stages["postprocess_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        # API adaptation & interpretation
        t0 = time.perf_counter()
        predictions = api.adapt_predictions(raw_output, queries, meta["duration_seconds"])
        interpreted = api.interpretation(predictions, meta["duration_seconds"])
        payload = {
            "schema_version": "1.0",
            "analysis_id": "profile_check",
            "model": {"id": api.MODEL["id"], "stage": api.MODEL["stage"]},
            "video": meta,
            "predictions": predictions,
            "interpretation": interpreted,
        }
        stages["api_adapt_and_interp_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        # Serialization
        t0 = time.perf_counter()
        serialized = json.dumps(payload)
        stages["response_serialize_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        stages["end_to_end_ms"] = round((time.perf_counter() - e2e_t0) * 1000, 2)

        return {
            "stages_ms": stages,
            "sampled_frames": n_frames,
            "ctx_l": ctx_l,
            "response_bytes": len(serialized.encode("utf-8")),
            "memory": _cuda_mem_mb(self.device),
            "payload": payload,
        }


def run_benchmark_suite(args: argparse.Namespace) -> dict[str, Any]:
    video_a = Path(args.video_a).resolve()
    video_b = Path(args.video_b).resolve()
    device_str = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    env_info: dict[str, Any] = {
        "python": platform.python_version(),
        "os": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device_used": device_str,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() and device_str.startswith("cuda") else None,
        "cuda_version": torch.version.cuda,
        "cpu_count": os.cpu_count(),
        "mode": args.mode,
    }

    q_demo = {"id": "demo", "intent": "demo_moment", "query": "The creator demonstrates how the product works."}
    q_benefit = {"id": "result", "intent": "benefit_moment", "query": "The person shows the final fragrance bottle close up."}
    q_hook = {"id": "hook", "intent": "hook_candidate", "query": "The product is first introduced at the beginning of the video."}
    q_unrelated = {"id": "unrelated", "intent": "custom", "query": "A yellow submarine dives beneath Arctic ice sheets."}

    scenarios = [
        ("S1", video_a, [q_demo], "New video, 1 query"),
        ("S2", video_a, [q_benefit], "Same video, different query"),
        ("S3", video_a, [q_hook, q_demo, q_benefit], "Same video, 3 queries"),
        ("S4", video_b, [q_demo], "Second distinct video (longer), 1 query"),
        ("S5", video_a, [q_demo], "Repeated identical S1 request"),
    ]

    if args.mode == "pinned":
        runner = PinnedMomentDETRRunner(
            upstream_root=Path(args.upstream_root),
            clip_source_root=Path(args.clip_source_root),
            clip_weights=Path(args.clip_weights),
            checkpoint=Path(args.checkpoint),
            expected_ckpt_sha256=args.checkpoint_sha256,
            device=device_str,
        )
        runner.warmup()

        cold_result = runner.run_profiled(video_a, [q_demo])
        unrelated_result = runner.run_profiled(video_a, [q_unrelated])

        scenario_reports: dict[str, Any] = {}
        for name, vpath, qs, desc in scenarios:
            for _ in range(args.warmup):
                runner.run_profiled(vpath, qs)
            runs = [runner.run_profiled(vpath, qs) for _ in range(args.repeats)]
            stage_keys = list(runs[0]["stages_ms"].keys())
            stage_summary = {k: _summarize([r["stages_ms"][k] for r in runs]) for k in stage_keys}
            sample_payload = runs[0]["payload"]
            # Determinism check across repeated runs of same input
            w0 = runs[0]["payload"]["predictions"][0]["windows"][:1]
            w_last = runs[-1]["payload"]["predictions"][0]["windows"][:1]
            deterministic = w0 == w_last
            scenario_reports[name] = {
                "description": desc,
                "video": sample_payload["video"],
                "video_file_bytes": vpath.stat().st_size,
                "query_count": len(qs),
                "sampled_frames": runs[0]["sampled_frames"],
                "warmup_runs": args.warmup,
                "measured_runs": args.repeats,
                "deterministic_top1": deterministic,
                "stages": stage_summary,
                "memory": runs[-1]["memory"],
                "sample_predictions": [
                    {
                        "query_id": p["query_id"],
                        "intent": p["intent"],
                        "query": p["query"],
                        "window_count": len(p["windows"]),
                        "top3_windows": p["windows"][:3],
                        "raw_saliency_len": len(p["raw_saliency_scores"]),
                        "raw_saliency_min": round(min(p["raw_saliency_scores"]), 4) if p["raw_saliency_scores"] else None,
                        "raw_saliency_max": round(max(p["raw_saliency_scores"]), 4) if p["raw_saliency_scores"] else None,
                        "raw_saliency_sample": [round(x, 4) for x in p["raw_saliency_scores"][:5]],
                    }
                    for p in sample_payload["predictions"]
                ],
                "interpretation": sample_payload["interpretation"],
            }

        return {
            "schema_version": "1.0",
            "environment": env_info,
            "checkpoint": {
                "path": str(Path(args.checkpoint)),
                "sha256": runner.checkpoint_sha256,
                "clip_weights_sha256": runner.clip_weights_sha256,
                "model_id": api.MODEL["id"],
            },
            "startup_timings_ms": runner.timings,
            "startup_memory": runner.init_memory,
            "cold_first_request_ms": cold_result["stages_ms"],
            "unrelated_query_check": {
                "query": q_unrelated["query"],
                "top1": unrelated_result["payload"]["predictions"][0]["windows"][:1],
                "raw_saliency_min": round(min(unrelated_result["payload"]["predictions"][0]["raw_saliency_scores"]), 4),
                "raw_saliency_max": round(max(unrelated_result["payload"]["predictions"][0]["raw_saliency_scores"]), 4),
            },
            "scenarios": scenario_reports,
        }

    # Official external run_on_video.run.MomentDETRPredictor mode (for Colab GPU)
    t_load0 = time.perf_counter()
    dev = torch.device(device_str)
    _reset_cuda_peak(dev)
    predictor = api.load_predictor(Path(args.moment_detr_root), Path(args.checkpoint), expected_sha256=args.checkpoint_sha256)
    _sync(dev)
    load_total_ms = round((time.perf_counter() - t_load0) * 1000, 2)
    init_mem = _cuda_mem_mb(dev)

    def run_official_once(vpath: Path, qs: list[dict]) -> dict[str, Any]:
        _reset_cuda_peak(dev)
        e2e0 = time.perf_counter()
        t0 = time.perf_counter()
        meta = api.probe_video(str(vpath), vpath.name)
        probe_ms = round((time.perf_counter() - t0) * 1000, 2)
        t0 = time.perf_counter()
        raw = predictor.localize_moment(video_path=str(vpath), query_list=[q["query"] for q in qs])
        _sync(dev)
        localize_ms = round((time.perf_counter() - t0) * 1000, 2)
        t0 = time.perf_counter()
        preds = api.adapt_predictions(raw, qs, meta["duration_seconds"])
        interp = api.interpretation(preds, meta["duration_seconds"])
        payload = {
            "schema_version": "1.0",
            "analysis_id": "colab_profile",
            "model": {"id": api.MODEL["id"], "stage": api.MODEL["stage"]},
            "video": meta,
            "predictions": preds,
            "interpretation": interp,
        }
        adapt_ms = round((time.perf_counter() - t0) * 1000, 2)
        t0 = time.perf_counter()
        _ = json.dumps(payload)
        ser_ms = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "stages_ms": {
                "probe_ms": probe_ms,
                "localize_moment_total_ms": localize_ms,
                "api_adapt_and_interp_ms": adapt_ms,
                "response_serialize_ms": ser_ms,
                "end_to_end_ms": round((time.perf_counter() - e2e0) * 1000, 2),
            },
            "memory": _cuda_mem_mb(dev),
            "payload": payload,
        }

    cold = run_official_once(video_a, [q_demo])
    scenario_reports = {}
    for name, vpath, qs, desc in scenarios:
        for _ in range(args.warmup):
            run_official_once(vpath, qs)
        runs = [run_official_once(vpath, qs) for _ in range(args.repeats)]
        keys = list(runs[0]["stages_ms"].keys())
        scenario_reports[name] = {
            "description": desc,
            "video": runs[0]["payload"]["video"],
            "query_count": len(qs),
            "warmup_runs": args.warmup,
            "measured_runs": args.repeats,
            "stages": {k: _summarize([r["stages_ms"][k] for r in runs]) for k in keys},
            "memory": runs[-1]["memory"],
            "sample_top1": runs[0]["payload"]["predictions"][0]["windows"][:1],
            "interpretation": runs[0]["payload"]["interpretation"],
        }

    return {
        "schema_version": "1.0",
        "environment": env_info,
        "checkpoint": {
            "path": str(Path(args.checkpoint)),
            "sha256": hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
            "model_id": api.MODEL["id"],
        },
        "startup_timings_ms": {"load_predictor_total_ms": load_total_ms},
        "startup_memory": init_mem,
        "cold_first_request_ms": cold["stages_ms"],
        "scenarios": scenario_reports,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="LUMAE V4.1 Real Inference Verification & Runtime Profiler")
    parser.add_argument("--mode", choices=("pinned", "official"), default="pinned")
    parser.add_argument("--device", default=None, help="cuda or cpu (auto-detected if omitted)")
    parser.add_argument("--video-a", default="public/mock/perfume_ad.mp4")
    parser.add_argument("--video-b", default="public/lumae-demo.mp4")
    parser.add_argument("--checkpoint", default="research_outputs/p0_20261103_01/assets/M0_pretrained.ckpt")
    parser.add_argument("--checkpoint-sha256", default=api.DEFAULT_M0_CHECKPOINT_SHA256)
    parser.add_argument("--upstream-root", default="research_outputs/p0_20261103_01/upstream")
    parser.add_argument("--clip-source-root", default="E:/LUMAE/work/d1500/d1500_agent_20261106_01/feature_extractor_source")
    parser.add_argument("--clip-weights", default="local_data/cache/clip_weights/ViT-B-32.pt")
    parser.add_argument("--moment-detr-root", default="/content/moment_detr")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", default=None, help="Optional JSON output path")
    args = parser.parse_args()

    report = run_benchmark_suite(args)
    rendered = json.dumps(report, indent=2)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + "\n", encoding="utf-8")
        print(f"Wrote benchmark report to {out_path}")
    else:
        print(rendered)


if __name__ == "__main__":
    main()
