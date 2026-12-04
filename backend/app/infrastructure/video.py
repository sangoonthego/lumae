"""Video metadata probing (`ffprobe`), frame decoding (`ffmpeg`), and temporary file hygiene."""

from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any

from backend.app.config import DEFAULT_FFMPEG_TIMEOUT_SECONDS, DEFAULT_FFPROBE_TIMEOUT_SECONDS
from backend.app.errors import ApiFailure

LOG = logging.getLogger("lumae.video")


def probe_video(path: str, filename: str) -> dict[str, Any]:
    """Read validated MP4 metadata via `ffprobe` prior to inference."""
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration:stream=codec_name,width,height,codec_type",
                "-of",
                "json",
                path,
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=DEFAULT_FFPROBE_TIMEOUT_SECONDS,
        )
        data = json.loads(result.stdout)
        video = next(s for s in data["streams"] if s.get("codec_type") == "video")
        duration = float(data["format"]["duration"])
        width, height = int(video["width"]), int(video["height"])
        codec = str(video["codec_name"])
        if not math.isfinite(duration) or duration <= 0 or width <= 0 or height <= 0 or not codec:
            raise ValueError("Invalid video metadata")
        return {
            "filename": filename,
            "duration_seconds": duration,
            "width": width,
            "height": height,
            "codec": codec,
        }
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, StopIteration, TypeError) as exc:
        raise ApiFailure("UNSUPPORTED_VIDEO", "Could not read MP4 video metadata.") from exc


def probe_video_geometry(video_path: str) -> tuple[int, int, float]:
    """Read `(width, height, duration)` via `ffprobe` for `ffmpeg` frame decoding."""
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration:stream=width,height,codec_type",
            "-of",
            "json",
            video_path,
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=DEFAULT_FFPROBE_TIMEOUT_SECONDS,
    )
    data = json.loads(proc.stdout)
    video = next(s for s in data["streams"] if s.get("codec_type") == "video")
    return int(video["width"]), int(video["height"]), float(data["format"]["duration"])


def decode_video_ffmpeg_rgb24(
    video_path: str | os.PathLike[str],
    *,
    width: int,
    height: int,
    duration: float,
    framerate: float = 0.5,
    size: int = 224,
):
    """Exact `ffmpeg` decoding equivalent to upstream `run_on_video.data_utils.VideoLoader`."""
    import numpy as np

    if height >= width:
        out_h, out_w = int(height * size / width), size
    else:
        out_h, out_w = size, int(width * size / height)
    fps = framerate
    if duration > 0 and duration < (1.0 / fps + 0.1):
        fps = 2.0 / max(int(duration), 1)
    crop_x = int((out_w - size) / 2.0)
    crop_y = int((out_h - size) / 2.0)
    vf = f"fps={fps},scale={out_w}:{out_h},crop={size}:{size}:{crop_x}:{crop_y}"
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(video_path), "-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
        capture_output=True,
        check=True,
        timeout=DEFAULT_FFMPEG_TIMEOUT_SECONDS,
    )
    arr = np.frombuffer(proc.stdout, dtype=np.uint8)
    return arr.reshape(-1, size, size, 3)


def safe_unlink(path: str | None) -> None:
    """Remove a temporary file safely without raising on missing files."""
    if not path:
        return
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
    except OSError as exc:
        LOG.warning("Failed to remove temporary upload %s: %s", path, exc)


def cleanup_stale_temp_files(temp_dir: str | None = None) -> int:
    """Remove leftover `lumae_*.mp4` files from prior crashed runs on startup."""
    target = Path(temp_dir or tempfile.gettempdir())
    removed = 0
    if not target.is_dir():
        return 0
    for candidate in target.glob("lumae_*.mp4"):
        if candidate.is_file():
            try:
                candidate.unlink()
                removed += 1
            except OSError:
                pass
    if removed:
        LOG.info("Removed %d stale temporary upload file(s) from %s", removed, target)
    return removed
