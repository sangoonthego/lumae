"""Bounded, versioned, privacy-scoped in-process visual feature cache for LUMAE serving.

Design invariants:
- Content-addressed key includes video SHA-256, authorization scope digest, visual encoder identity,
  encoder weights digest/revision, preprocessing version, sampling policy, framerate, resolution,
  center-crop flag, normalization constants, decoder backend, feature dtype, and schema version.
- Never keys by filename, temporary path, URL, duration alone, or query text.
- Stores detached, immutable, CPU-resident float32 visual feature tensors only (never raw videos,
  never decoded frames, never full query predictions).
- Returns tensor clones on hit so downstream grounding can never mutate cached data.
- Rejects non-finite (NaN/Inf), empty, non-2D, or oversized tensors without evicting existing entries.
- Uses monotonic clock for TTL expiration; enforces strict max entry count and max accounted bytes.
- Accounted bytes track cached tensor payloads (`numel * element_size`), which is distinct from
  total process RSS (Python objects, allocator arenas, PyTorch runtime memory).
- Public stats expose only aggregate counters and sizes — never hashes, filenames, or queries.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass
import hashlib
import json
from threading import Lock
import time
from typing import Any

import torch

from backend.app.config import env_bool, env_float, env_int
from backend.app.infrastructure.checkpoint import compute_file_sha256

DEFAULT_CLIP_MEAN: tuple[float, float, float] = (0.48145466, 0.4578275, 0.40821073)
DEFAULT_CLIP_STD: tuple[float, float, float] = (0.26862954, 0.26130258, 0.27577711)
DEFAULT_CLIP_WEIGHTS_SHA256 = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"

DEFAULT_CACHE_ENABLED = True
DEFAULT_CACHE_MAX_ENTRIES = 64
DEFAULT_CACHE_MAX_BYTES = 64 * 1024 * 1024  # 64 MiB accounted tensor payload
DEFAULT_CACHE_TTL_SECONDS = 1800.0  # 30 minutes

UNAUTHENTICATED_SCOPE_ID = "unauthenticated-local"


def derive_auth_scope_id(presented_token: str | None) -> str:
    """Derive a non-reversible authorization scope identifier for cache isolation.

    Prevents cross-credential cache sharing and timing side-channels across distinct callers
    without storing or logging raw bearer tokens.
    """
    token = (presented_token or "").strip()
    if not token:
        return UNAUTHENTICATED_SCOPE_ID
    digest = hashlib.sha256(f"lumae-feature-cache-scope-v1:{token}".encode("utf-8")).hexdigest()[:24]
    return f"scope_{digest}"


@dataclass(frozen=True)
class FeatureCacheConfig:
    enabled: bool = DEFAULT_CACHE_ENABLED
    max_entries: int = DEFAULT_CACHE_MAX_ENTRIES
    max_bytes: int = DEFAULT_CACHE_MAX_BYTES
    ttl_seconds: float = DEFAULT_CACHE_TTL_SECONDS

    def __post_init__(self) -> None:
        if self.max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        if self.max_bytes < 1:
            raise ValueError("max_bytes must be >= 1")
        if self.ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be > 0")

    @classmethod
    def from_env(cls) -> FeatureCacheConfig:
        return cls(
            enabled=env_bool("LUMAE_FEATURE_CACHE_ENABLED", DEFAULT_CACHE_ENABLED),
            max_entries=env_int("LUMAE_FEATURE_CACHE_MAX_ENTRIES", DEFAULT_CACHE_MAX_ENTRIES, minimum=1),
            max_bytes=env_int("LUMAE_FEATURE_CACHE_MAX_BYTES", DEFAULT_CACHE_MAX_BYTES, minimum=1024),
            ttl_seconds=env_float("LUMAE_FEATURE_CACHE_TTL_S", DEFAULT_CACHE_TTL_SECONDS, minimum=0.05),
        )


@dataclass(frozen=True)
class FeatureCacheFingerprint:
    """Versioned content-addressed cache key covering all visual-feature-affecting invariants.

    Intentionally excludes query text, query intent, filename, temp path, URL, and the
    downstream Moment-DETR grounding checkpoint (raw CLIP visual features are checkpoint-independent).
    """

    video_sha256: str
    auth_scope_id: str = UNAUTHENTICATED_SCOPE_ID
    visual_encoder_id: str = "CLIP-ViT-B/32"
    encoder_weights_id: str = DEFAULT_CLIP_WEIGHTS_SHA256
    preprocess_version: str = "clip_rgb24_norm_v1"
    sampling_policy: str = "fps_short_video_guard_v1"
    framerate: float = 0.5
    image_size: int = 224
    centercrop: bool = True
    norm_mean: tuple[float, float, float] = DEFAULT_CLIP_MEAN
    norm_std: tuple[float, float, float] = DEFAULT_CLIP_STD
    decoder_backend: str = "ffmpeg_rgb24_v1"
    feature_dtype: str = "float32"
    feature_schema_version: str = "v1"

    def __post_init__(self) -> None:
        digest = self.video_sha256.strip().lower()
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("video_sha256 must be a valid 64-character lowercase hex digest")
        if not self.auth_scope_id.strip():
            raise ValueError("auth_scope_id must be non-empty")

    def canonical_payload(self) -> dict[str, Any]:
        data = asdict(self)
        data["video_sha256"] = self.video_sha256.strip().lower()
        data["framerate"] = round(float(self.framerate), 8)
        data["norm_mean"] = [round(float(x), 8) for x in self.norm_mean]
        data["norm_std"] = [round(float(x), 8) for x in self.norm_std]
        return data

    def canonical_key(self) -> str:
        encoded = json.dumps(self.canonical_payload(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class CachedVisualFeatures:
    """Immutable CPU-resident visual feature entry."""

    video_features: torch.Tensor
    sampled_frames: int
    feature_dim: int
    framerate: float
    video_duration_seconds: float | None = None

    @property
    def nbytes(self) -> int:
        return int(self.video_features.numel() * self.video_features.element_size())

    def clone_features(self) -> torch.Tensor:
        """Return a fresh detached clone so callers cannot mutate cached storage."""
        return self.video_features.clone()


@dataclass
class _CacheRecord:
    entry: CachedVisualFeatures
    expires_at: float


def validate_and_freeze_visual_features(
    tensor: torch.Tensor,
    *,
    framerate: float,
    video_duration_seconds: float | None = None,
) -> CachedVisualFeatures:
    """Validate visual feature tensor and return a detached, contiguous, CPU float32 entry."""
    if not isinstance(tensor, torch.Tensor):
        raise ValueError("Visual features must be a torch.Tensor")
    if tensor.ndim != 2:
        raise ValueError(f"Visual features must be 2D (T, D), got shape {tuple(tensor.shape)}")
    if tensor.shape[0] <= 0 or tensor.shape[1] <= 0:
        raise ValueError(f"Visual features must be non-empty, got shape {tuple(tensor.shape)}")

    frozen = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous().clone()
    frozen.requires_grad_(False)
    if not bool(torch.isfinite(frozen).all().item()):
        raise ValueError("Visual features contain non-finite (NaN or Inf) values")

    return CachedVisualFeatures(
        video_features=frozen,
        sampled_frames=int(frozen.shape[0]),
        feature_dim=int(frozen.shape[1]),
        framerate=float(framerate),
        video_duration_seconds=video_duration_seconds,
    )


class VisualFeatureCache:
    """Thread-safe, bounded in-process LRU + TTL cache for immutable visual features."""

    def __init__(self, config: FeatureCacheConfig | None = None, *, clock=time.monotonic) -> None:
        self._config = config or FeatureCacheConfig.from_env()
        self._clock = clock
        self._lock = Lock()
        self._store: OrderedDict[str, _CacheRecord] = OrderedDict()
        self._accounted_bytes: int = 0
        self._hits: int = 0
        self._misses: int = 0
        self._evictions: int = 0
        self._expirations: int = 0
        self._oversized_rejected: int = 0
        self._invalid_rejected: int = 0

    @property
    def config(self) -> FeatureCacheConfig:
        return self._config

    @property
    def enabled(self) -> bool:
        return self._config.enabled

    def _remove_key_locked(self, key: str) -> None:
        rec = self._store.pop(key, None)
        if rec is not None:
            self._accounted_bytes = max(0, self._accounted_bytes - rec.entry.nbytes)

    def _purge_expired_locked(self, now: float) -> None:
        expired_keys = [k for k, rec in self._store.items() if now >= rec.expires_at]
        for k in expired_keys:
            self._remove_key_locked(k)
            self._expirations += 1

    def get(self, key: str) -> CachedVisualFeatures | None:
        """Fetch a non-expired cached visual feature entry, refreshing LRU recency."""
        if not self._config.enabled:
            return None
        now = float(self._clock())
        with self._lock:
            rec = self._store.get(key)
            if rec is None:
                self._misses += 1
                return None
            if now >= rec.expires_at:
                self._remove_key_locked(key)
                self._expirations += 1
                self._misses += 1
                return None
            self._store.move_to_end(key)
            self._hits += 1
            return rec.entry

    def put(self, key: str, entry: CachedVisualFeatures) -> bool:
        """Store a validated visual feature entry, enforcing TTL, entry cap, and byte cap.

        Returns True if cached, False if cache is disabled or entry was rejected.
        """
        if not self._config.enabled:
            return False

        try:
            validated = validate_and_freeze_visual_features(
                entry.video_features,
                framerate=entry.framerate,
                video_duration_seconds=entry.video_duration_seconds,
            )
        except ValueError:
            with self._lock:
                self._invalid_rejected += 1
            return False

        entry_bytes = validated.nbytes
        now = float(self._clock())
        with self._lock:
            if entry_bytes > self._config.max_bytes:
                self._oversized_rejected += 1
                return False

            self._purge_expired_locked(now)

            if key in self._store:
                self._remove_key_locked(key)

            while self._store and (
                len(self._store) >= self._config.max_entries
                or (self._accounted_bytes + entry_bytes) > self._config.max_bytes
            ):
                oldest_key, oldest_rec = self._store.popitem(last=False)
                _ = oldest_key
                self._accounted_bytes = max(0, self._accounted_bytes - oldest_rec.entry.nbytes)
                self._evictions += 1

            self._store[key] = _CacheRecord(
                entry=validated,
                expires_at=now + self._config.ttl_seconds,
            )
            self._accounted_bytes += entry_bytes
            return True

    def clear(self) -> None:
        with self._lock:
            self._store.clear()
            self._accounted_bytes = 0

    def reset_stats(self) -> None:
        with self._lock:
            self._hits = 0
            self._misses = 0
            self._evictions = 0
            self._expirations = 0
            self._oversized_rejected = 0
            self._invalid_rejected = 0

    def stats(self) -> dict[str, Any]:
        """Return privacy-safe aggregate cache telemetry (no keys, hashes, or filenames)."""
        now = float(self._clock())
        with self._lock:
            self._purge_expired_locked(now)
            total_lookups = self._hits + self._misses
            return {
                "enabled": self._config.enabled,
                "entries": len(self._store),
                "max_entries": self._config.max_entries,
                "accounted_bytes": self._accounted_bytes,
                "max_bytes": self._config.max_bytes,
                "ttl_seconds": self._config.ttl_seconds,
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": round(self._hits / total_lookups, 4) if total_lookups else 0.0,
                "evictions": self._evictions,
                "expirations": self._expirations,
                "oversized_rejected": self._oversized_rejected,
                "invalid_rejected": self._invalid_rejected,
            }


__all__ = [
    "CachedVisualFeatures",
    "DEFAULT_CACHE_ENABLED",
    "DEFAULT_CACHE_MAX_BYTES",
    "DEFAULT_CACHE_MAX_ENTRIES",
    "DEFAULT_CACHE_TTL_SECONDS",
    "DEFAULT_CLIP_MEAN",
    "DEFAULT_CLIP_STD",
    "DEFAULT_CLIP_WEIGHTS_SHA256",
    "FeatureCacheConfig",
    "FeatureCacheFingerprint",
    "UNAUTHENTICATED_SCOPE_ID",
    "VisualFeatureCache",
    "compute_file_sha256",
    "derive_auth_scope_id",
    "validate_and_freeze_visual_features",
]
