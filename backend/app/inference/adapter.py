"""Thin serving adapter separating query-independent visual encoding from query-dependent grounding.

Supports:
1. Official upstream `run_on_video.run.MomentDETRPredictor` (`.clip_extractor` + `.model`)
2. Local/Colab `PinnedMomentDETRRunner` (`.clip_model` + `.clip_tokenize` + `.model`)
3. Explicit two-stage predictors (`.extract_visual_features` + `.ground_from_visual_features`)
4. Legacy/test predictors implementing only `.localize_moment` (transparent pass-through)

Zero global monkey-patching. Never mutates cached visual feature tensors.
"""

from __future__ import annotations

from threading import Lock
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from backend.app.inference.feature_cache import (
    DEFAULT_CLIP_MEAN,
    DEFAULT_CLIP_STD,
    DEFAULT_CLIP_WEIGHTS_SHA256,
    UNAUTHENTICATED_SCOPE_ID,
    CachedVisualFeatures,
    FeatureCacheFingerprint,
    VisualFeatureCache,
    validate_and_freeze_visual_features,
)
from backend.app.infrastructure.checkpoint import compute_file_sha256
from backend.app.infrastructure.video import decode_video_ffmpeg_rgb24, probe_video_geometry


def _cuda_sync_if_requested(device: torch.device, sync_cuda: bool) -> None:
    if sync_cuda and device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _span_cxw_to_xx_fallback(cxw: torch.Tensor) -> torch.Tensor:
    """Convert normalized `(center_x, width)` spans to `(start_x, end_x)`."""
    x_c, w = cxw.unbind(-1)
    half_w = 0.5 * w
    return torch.stack([x_c - half_w, x_c + half_w], dim=-1)


def _resolve_device(predictor: Any) -> torch.device:
    raw = getattr(predictor, "device", None)
    if isinstance(raw, torch.device):
        return raw
    if isinstance(raw, str) and raw:
        return torch.device(raw)
    model = getattr(predictor, "model", None)
    if model is not None:
        try:
            return next(model.parameters()).device
        except StopIteration:
            pass
    return torch.device("cpu")


class CachedMomentDETRAdapter:
    """Transparent serving adapter adding bounded visual feature reuse around Moment-DETR."""

    def __init__(
        self,
        predictor: Any,
        cache: VisualFeatureCache | None = None,
        *,
        visual_encoder_id: str = "CLIP-ViT-B/32",
        encoder_weights_id: str | None = None,
        preprocess_version: str = "clip_rgb24_norm_v1",
        sampling_policy: str = "fps_short_video_guard_v1",
        decoder_backend: str = "ffmpeg_rgb24_v1",
        image_size: int = 224,
        centercrop: bool = True,
        norm_mean: tuple[float, float, float] = DEFAULT_CLIP_MEAN,
        norm_std: tuple[float, float, float] = DEFAULT_CLIP_STD,
    ) -> None:
        self.predictor = predictor
        self.cache = cache if cache is not None else VisualFeatureCache()
        self.device = _resolve_device(predictor)
        self.clip_len = int(getattr(predictor, "clip_len", 2))
        self.framerate = 1.0 / float(self.clip_len)
        self.max_v_l = int(getattr(getattr(predictor, "opt", None), "max_v_l", 75))
        self.max_q_l = int(getattr(getattr(predictor, "opt", None), "max_q_l", 32))

        self.visual_encoder_id = visual_encoder_id
        self.encoder_weights_id = (
            encoder_weights_id
            or getattr(predictor, "clip_weights_sha256", None)
            or DEFAULT_CLIP_WEIGHTS_SHA256
        )
        self.preprocess_version = preprocess_version
        self.sampling_policy = sampling_policy
        self.decoder_backend = decoder_backend
        self.image_size = int(image_size)
        self.centercrop = bool(centercrop)
        self.norm_mean = tuple(float(x) for x in norm_mean)
        self.norm_std = tuple(float(x) for x in norm_std)

        self._backend_kind = self._detect_backend_kind(predictor)
        self._span_cxw_to_xx = getattr(predictor, "_span_cxw_to_xx", None) or self._load_span_fn()
        self._mean = torch.tensor(self.norm_mean, dtype=torch.float32).view(1, 3, 1, 1)
        self._std = torch.tensor(self.norm_std, dtype=torch.float32).view(1, 3, 1, 1)

        self._metrics_lock = Lock()
        self._requests_total = 0
        self._decode_visual_invocations = 0
        self._text_encode_invocations = 0
        self._grounding_invocations = 0
        self._passthrough_invocations = 0

    @staticmethod
    def _detect_backend_kind(predictor: Any) -> str:
        if callable(getattr(predictor, "extract_visual_features", None)) and callable(
            getattr(predictor, "ground_from_visual_features", None)
        ):
            return "two_stage"
        if hasattr(predictor, "clip_extractor") and hasattr(predictor, "model"):
            return "official"
        if hasattr(predictor, "clip_model") and hasattr(predictor, "clip_tokenize") and hasattr(predictor, "model"):
            return "pinned"
        return "passthrough"

    @staticmethod
    def _load_span_fn():
        try:
            from moment_detr.span_utils import span_cxw_to_xx  # type: ignore[import-not-found]

            return span_cxw_to_xx
        except Exception:
            return _span_cxw_to_xx_fallback

    @property
    def backend_kind(self) -> str:
        return self._backend_kind

    @property
    def supports_feature_reuse(self) -> bool:
        return self._backend_kind != "passthrough"

    def build_fingerprint(
        self, video_sha256: str, *, auth_scope_id: str = UNAUTHENTICATED_SCOPE_ID
    ) -> FeatureCacheFingerprint:
        return FeatureCacheFingerprint(
            video_sha256=video_sha256,
            auth_scope_id=auth_scope_id,
            visual_encoder_id=self.visual_encoder_id,
            encoder_weights_id=self.encoder_weights_id,
            preprocess_version=self.preprocess_version,
            sampling_policy=self.sampling_policy,
            framerate=self.framerate,
            image_size=self.image_size,
            centercrop=self.centercrop,
            norm_mean=(self.norm_mean[0], self.norm_mean[1], self.norm_mean[2]),
            norm_std=(self.norm_std[0], self.norm_std[1], self.norm_std[2]),
            decoder_backend=self.decoder_backend,
            feature_dtype="float32",
            feature_schema_version="v1",
        )

    def _extract_visual_features_uncached(
        self,
        video_path: str,
        *,
        sync_cuda: bool = False,
        stage_ms: dict[str, float] | None = None,
    ) -> torch.Tensor:
        with self._metrics_lock:
            self._decode_visual_invocations += 1

        if self._backend_kind == "two_stage":
            t0 = time.perf_counter()
            feats = self.predictor.extract_visual_features(video_path)
            _cuda_sync_if_requested(self.device, sync_cuda)
            if stage_ms is not None:
                stage_ms["visual_extract_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            return feats

        if self._backend_kind == "official":
            t0 = time.perf_counter()
            with torch.inference_mode():
                feats = self.predictor.clip_extractor.encode_video(video_path)
            _cuda_sync_if_requested(self.device, sync_cuda)
            if stage_ms is not None:
                stage_ms["visual_extract_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            return feats

        # PinnedMomentDETRRunner path: exact stage breakdown matching V4.1/V5 profiler
        t_probe = time.perf_counter()
        width, height, duration = probe_video_geometry(video_path)
        if stage_ms is not None:
            stage_ms["probe_ms"] = round((time.perf_counter() - t_probe) * 1000.0, 2)

        t_dec = time.perf_counter()
        frames_np = decode_video_ffmpeg_rgb24(
            video_path,
            width=width,
            height=height,
            duration=duration,
            framerate=self.framerate,
            size=self.image_size,
        )
        if stage_ms is not None:
            stage_ms["video_decode_ms"] = round((time.perf_counter() - t_dec) * 1000.0, 2)

        t_prep = time.perf_counter()
        frames = torch.from_numpy(frames_np.astype(np.float32)).permute(0, 3, 1, 2) / 255.0
        frames = (frames - self._mean) / (self._std + 1e-8)
        n_frames = int(frames.shape[0])
        if stage_ms is not None:
            stage_ms["frame_preprocess_ms"] = round((time.perf_counter() - t_prep) * 1000.0, 2)

        t_enc = time.perf_counter()
        vid_chunks: list[torch.Tensor] = []
        bsz = 60
        with torch.inference_mode():
            for i in range(0, n_frames, bsz):
                batch = frames[i : i + bsz].to(self.device)
                feats = self.predictor.clip_model.encode_image(batch).float()
                vid_chunks.append(feats)
            vid_feats = torch.cat(vid_chunks, dim=0)
        _cuda_sync_if_requested(self.device, sync_cuda)
        if stage_ms is not None:
            enc_ms = round((time.perf_counter() - t_enc) * 1000.0, 2)
            stage_ms["clip_visual_encode_ms"] = enc_ms
            stage_ms["visual_extract_ms"] = round(
                stage_ms.get("probe_ms", 0.0)
                + stage_ms.get("video_decode_ms", 0.0)
                + stage_ms.get("frame_preprocess_ms", 0.0)
                + enc_ms,
                2,
            )
        return vid_feats

    def _encode_queries(self, query_list: list[str], *, sync_cuda: bool = False) -> list[torch.Tensor]:
        with self._metrics_lock:
            self._text_encode_invocations += 1

        if self._backend_kind == "official":
            with torch.inference_mode():
                raw_list = self.predictor.clip_extractor.encode_text(query_list)
                seq_list = []
                for seq in raw_list:
                    trimmed = seq[: self.max_q_l].float().to(self.device)
                    trimmed = trimmed / (trimmed.norm(dim=-1, keepdim=True) + 1e-5)
                    seq_list.append(trimmed)
            _cuda_sync_if_requested(self.device, sync_cuda)
            return seq_list

        with torch.inference_mode():
            tokens = self.predictor.clip_tokenize(query_list, context_length=77).to(self.device)
            txt_out = self.predictor.clip_model.encode_text(tokens)["last_hidden_state"].float()
            valid_lens = (tokens != 0).sum(dim=1).tolist()
            seq_list = []
            for j, vlen in enumerate(valid_lens):
                trimmed = txt_out[j, : min(int(vlen), self.max_q_l)]
                trimmed = trimmed / (trimmed.norm(dim=-1, keepdim=True) + 1e-5)
                seq_list.append(trimmed)
        _cuda_sync_if_requested(self.device, sync_cuda)
        return seq_list

    def _ground_from_visual_features(
        self,
        visual_cpu: torch.Tensor,
        query_list: list[str],
        *,
        sync_cuda: bool = False,
        stage_ms: dict[str, float] | None = None,
    ) -> list[dict[str, Any]]:
        if self._backend_kind == "two_stage":
            with self._metrics_lock:
                self._text_encode_invocations += 1
                self._grounding_invocations += 1
            t0 = time.perf_counter()
            out = self.predictor.ground_from_visual_features(visual_cpu.clone(), query_list)
            _cuda_sync_if_requested(self.device, sync_cuda)
            if stage_ms is not None:
                stage_ms["grounding_total_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            return out

        t_xfer = time.perf_counter()
        with torch.inference_mode():
            vid_feats = visual_cpu.to(device=self.device, dtype=torch.float32, copy=True)
            vid_feats = vid_feats / (vid_feats.norm(dim=-1, keepdim=True) + 1e-5)
            vid_feats = vid_feats[: self.max_v_l]
            ctx_l = int(vid_feats.shape[0])
            tef_st = torch.arange(0, ctx_l, dtype=torch.float32, device=self.device) / ctx_l
            tef_ed = tef_st + (1.0 / ctx_l)
            tef = torch.stack([tef_st, tef_ed], dim=1)
            vid_with_tef = torch.cat([vid_feats, tef], dim=1)  # (ctx_l, 514)
        _cuda_sync_if_requested(self.device, sync_cuda)
        if stage_ms is not None:
            stage_ms["device_transfer_and_tef_ms"] = round((time.perf_counter() - t_xfer) * 1000.0, 2)

        t_txt = time.perf_counter()
        seq_list = self._encode_queries(query_list, sync_cuda=sync_cuda)
        if stage_ms is not None:
            stage_ms["clip_text_encode_ms"] = round((time.perf_counter() - t_txt) * 1000.0, 2)

        with self._metrics_lock:
            self._grounding_invocations += 1

        t_fwd = time.perf_counter()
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
            outputs = self.predictor.model(src_txt, src_txt_mask, src_vid, src_vid_mask)
        _cuda_sync_if_requested(self.device, sync_cuda)
        if stage_ms is not None:
            stage_ms["tef_and_forward_ms"] = round((time.perf_counter() - t_fwd) * 1000.0, 2)

        t_post = time.perf_counter()
        prob = F.softmax(outputs["pred_logits"], dim=-1)
        scores = prob[..., 0].detach().cpu().numpy()
        pred_spans = outputs["pred_spans"].detach().cpu()
        saliency = outputs["saliency_scores"].detach().cpu().numpy()
        max_v_sec = ctx_l * self.clip_len
        raw_output: list[dict[str, Any]] = []
        for idx, q_text in enumerate(query_list):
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
        if stage_ms is not None:
            stage_ms["postprocess_ms"] = round((time.perf_counter() - t_post) * 1000.0, 2)
        return raw_output

    def localize_moment_with_telemetry(
        self,
        video_path: str,
        query_list: list[str],
        *,
        video_sha256: str | None = None,
        auth_scope_id: str = UNAUTHENTICATED_SCOPE_ID,
        duration_seconds: float | None = None,
        sync_cuda: bool = False,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Run grounding with optional visual feature reuse and return `(raw_predictions, telemetry)`."""
        total_t0 = time.perf_counter()
        with self._metrics_lock:
            self._requests_total += 1

        stage_ms: dict[str, float] = {}
        if self._backend_kind == "passthrough":
            with self._metrics_lock:
                self._passthrough_invocations += 1
            raw = self.predictor.localize_moment(video_path=video_path, query_list=query_list)
            stage_ms["total_ms"] = round((time.perf_counter() - total_t0) * 1000.0, 2)
            return raw, {
                "backend_kind": "passthrough",
                "cache_status": "bypass",
                "stages_ms": stage_ms,
            }

        cache_status = "disabled"
        cached_entry: CachedVisualFeatures | None = None
        cache_key: str | None = None

        if self.cache.enabled:
            t_hash = time.perf_counter()
            digest = video_sha256 or compute_file_sha256(video_path)
            stage_ms["content_hash_ms"] = round((time.perf_counter() - t_hash) * 1000.0, 2)

            t_lookup = time.perf_counter()
            fingerprint = self.build_fingerprint(digest, auth_scope_id=auth_scope_id)
            cache_key = fingerprint.canonical_key()
            cached_entry = self.cache.get(cache_key)
            stage_ms["cache_lookup_ms"] = round((time.perf_counter() - t_lookup) * 1000.0, 2)
            cache_status = "hit" if cached_entry is not None else "miss"
        else:
            stage_ms["content_hash_ms"] = 0.0
            stage_ms["cache_lookup_ms"] = 0.0

        if cached_entry is not None:
            visual_cpu = cached_entry.clone_features()
            visual_nbytes = cached_entry.nbytes
            visual_shape = list(visual_cpu.shape)
            stage_ms["probe_ms"] = 0.0
            stage_ms["video_decode_ms"] = 0.0
            stage_ms["frame_preprocess_ms"] = 0.0
            stage_ms["clip_visual_encode_ms"] = 0.0
            stage_ms["visual_extract_ms"] = 0.0
        else:
            raw_visual = self._extract_visual_features_uncached(
                video_path,
                sync_cuda=sync_cuda,
                stage_ms=stage_ms,
            )
            validated = validate_and_freeze_visual_features(
                raw_visual,
                framerate=self.framerate,
                video_duration_seconds=duration_seconds,
            )
            if self.cache.enabled and cache_key is not None:
                self.cache.put(cache_key, validated)
            visual_cpu = validated.clone_features()
            visual_nbytes = validated.nbytes
            visual_shape = list(visual_cpu.shape)

        raw = self._ground_from_visual_features(
            visual_cpu,
            query_list,
            sync_cuda=sync_cuda,
            stage_ms=stage_ms,
        )
        stage_ms["total_ms"] = round((time.perf_counter() - total_t0) * 1000.0, 2)
        return raw, {
            "backend_kind": self._backend_kind,
            "cache_status": cache_status,
            "visual_tensor_shape": visual_shape,
            "visual_tensor_nbytes": visual_nbytes,
            "stages_ms": stage_ms,
        }

    def localize_moment(
        self,
        video_path: str,
        query_list: list[str],
        *,
        video_sha256: str | None = None,
        auth_scope_id: str = UNAUTHENTICATED_SCOPE_ID,
        duration_seconds: float | None = None,
    ) -> list[dict[str, Any]]:
        """Drop-in compatible `localize_moment` interface."""
        raw, _ = self.localize_moment_with_telemetry(
            video_path=video_path,
            query_list=query_list,
            video_sha256=video_sha256,
            auth_scope_id=auth_scope_id,
            duration_seconds=duration_seconds,
            sync_cuda=False,
        )
        return raw

    def warmup(self) -> None:
        warmup_fn = getattr(self.predictor, "warmup", None)
        if callable(warmup_fn):
            warmup_fn()

    def clear_cache(self) -> None:
        self.cache.clear()

    def reset_metrics(self) -> None:
        with self._metrics_lock:
            self._requests_total = 0
            self._decode_visual_invocations = 0
            self._text_encode_invocations = 0
            self._grounding_invocations = 0
            self._passthrough_invocations = 0
        self.cache.reset_stats()

    def metrics_snapshot(self) -> dict[str, Any]:
        """Return privacy-safe aggregate runtime & cache counters."""
        with self._metrics_lock:
            return {
                "backend_kind": self._backend_kind,
                "requests_total": self._requests_total,
                "decode_visual_invocations": self._decode_visual_invocations,
                "text_encode_invocations": self._text_encode_invocations,
                "grounding_invocations": self._grounding_invocations,
                "passthrough_invocations": self._passthrough_invocations,
                "cache": self.cache.stats(),
            }
