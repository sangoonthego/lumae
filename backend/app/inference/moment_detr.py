"""Safe Moment-DETR predictor loader with SHA-256 verification and eval-mode enforcement."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from unittest.mock import patch

from backend.app.config import (
    expected_checkpoint_sha256,
    expected_clip_weights_sha256,
    requested_device,
)
from backend.app.infrastructure.checkpoint import verify_checkpoint_integrity
from backend.app.infrastructure.device import resolve_runtime_device


def load_predictor(
    root: Path,
    checkpoint: Path,
    expected_sha256: str | None = None,
    *,
    device: str | None = None,
):
    """Load official predictor using SHA-256 verification and safe `weights_only=True` deserialization.

    Never silently downgrades to `weights_only=False`. Only `argparse.Namespace` is allowlisted
    via `torch.serialization.safe_globals` for the verified checkpoint path.
    Explicitly enforces `.eval()` on both Moment-DETR and upstream non-JIT CLIP.
    """
    if not root.is_dir() or not checkpoint.is_file():
        raise FileNotFoundError("Moment-DETR root or trusted checkpoint is unavailable")
    digest = expected_sha256 or expected_checkpoint_sha256()
    verify_checkpoint_integrity(checkpoint, digest)

    resolved_device = resolve_runtime_device(device if device is not None else requested_device())

    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    from run_on_video import model_utils, run  # type: ignore[import-not-found]
    import torch  # type: ignore[import-not-found]

    original_builder = run.build_inference_model
    original_load = torch.load
    trusted_path = checkpoint.resolve()

    def safe_builder(path, **kwargs):
        def safe_scoped_load(candidate, *args, **load_kwargs):
            if Path(candidate).resolve() != trusted_path:
                raise ValueError("Unexpected checkpoint path during predictor initialization")
            load_kwargs["weights_only"] = True
            with torch.serialization.safe_globals([argparse.Namespace]):
                return original_load(candidate, *args, **load_kwargs)

        with patch.object(model_utils.torch, "load", side_effect=safe_scoped_load):
            return original_builder(path, **kwargs)

    with patch.object(run, "build_inference_model", side_effect=safe_builder):
        predictor = run.MomentDETRPredictor(
            ckpt_path=str(trusted_path),
            device=resolved_device,
        )

    # Enforce eval() explicitly: upstream run_on_video/clip/clip.py returns non-JIT CLIP in train mode.
    if hasattr(predictor, "model") and callable(getattr(predictor.model, "eval", None)):
        predictor.model.eval()
    clip_wrap = getattr(predictor, "clip_extractor", None)
    clip_mod = getattr(clip_wrap, "clip_extractor", None)
    if clip_mod is not None and callable(getattr(clip_mod, "eval", None)):
        clip_mod.eval()
    return predictor


class PinnedMomentDETRPredictor:
    """Self-contained local predictor backed by pinned Moment-DETR + pinned custom CLIP ViT-B/32."""

    def __init__(
        self,
        *,
        upstream_root: Path,
        clip_source_root: Path,
        clip_weights: Path,
        checkpoint: Path,
        expected_ckpt_sha256: str,
        expected_clip_sha256: str,
        device: str,
    ) -> None:
        import torch  # type: ignore[import-not-found]

        verify_checkpoint_integrity(checkpoint, expected_ckpt_sha256)
        clip_sha = verify_checkpoint_integrity(clip_weights, expected_clip_sha256)
        self.clip_weights_sha256 = clip_sha
        self.device = torch.device(device)

        upstream_str = str(upstream_root.resolve())
        if upstream_str not in sys.path:
            sys.path.insert(0, upstream_str)
        from moment_detr.model import build_model  # type: ignore[import-not-found]
        from moment_detr.span_utils import span_cxw_to_xx  # type: ignore[import-not-found]

        self._span_cxw_to_xx = span_cxw_to_xx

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
        self.model = model

        clip_str = str(clip_source_root.resolve())
        if clip_str not in sys.path:
            sys.path.insert(0, clip_str)
        from run_on_video.clip.clip import load as clip_load, tokenize as clip_tokenize  # type: ignore[import-not-found]

        clip_model, _ = clip_load(str(clip_weights.resolve()), device=self.device, jit=False)
        clip_model.eval()
        self.clip_model = clip_model
        self.clip_tokenize = clip_tokenize

    def warmup(self) -> None:
        import torch  # type: ignore[import-not-found]

        vid = torch.zeros((1, 8, 514), dtype=torch.float32, device=self.device)
        vmask = torch.ones((1, 8), dtype=torch.bool, device=self.device)
        txt = torch.zeros((1, 6, 512), dtype=torch.float32, device=self.device)
        tmask = torch.ones((1, 6), dtype=torch.bool, device=self.device)
        with torch.inference_mode():
            _ = self.model(txt, tmask, vid, vmask)


def load_pinned_predictor(
    upstream_root: Path,
    clip_source_root: Path,
    clip_weights: Path,
    checkpoint: Path,
    *,
    expected_ckpt_sha256: str | None = None,
    expected_clip_sha256: str | None = None,
    device: str | None = None,
) -> PinnedMomentDETRPredictor:
    """Load pinned local Moment-DETR + custom CLIP ViT-B/32 safely with SHA-256 verification."""
    resolved_device = resolve_runtime_device(device if device is not None else requested_device())
    return PinnedMomentDETRPredictor(
        upstream_root=upstream_root,
        clip_source_root=clip_source_root,
        clip_weights=clip_weights,
        checkpoint=checkpoint,
        expected_ckpt_sha256=expected_ckpt_sha256 or expected_checkpoint_sha256(),
        expected_clip_sha256=expected_clip_sha256 or expected_clip_weights_sha256(),
        device=resolved_device,
    )
