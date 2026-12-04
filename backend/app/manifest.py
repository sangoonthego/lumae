"""Canonical model manifest loader supporting both source-tree and installed-package execution."""

from __future__ import annotations

from importlib import resources
import json
from pathlib import Path
from typing import Any

MANIFEST_FILENAME = "model_manifest.json"


def manifest_path() -> Path:
    """Return the canonical source-tree path to `backend/manifests/model_manifest.json`."""
    return Path(__file__).resolve().parents[1] / "manifests" / MANIFEST_FILENAME


def load_model_manifest(path: Path | None = None) -> dict[str, Any]:
    """Load the frozen schema 1.0 serving manifest from explicit path, package resources, or source tree."""
    if path is not None:
        return json.loads(path.read_text(encoding="utf-8"))

    candidate = manifest_path()
    if candidate.is_file():
        return json.loads(candidate.read_text(encoding="utf-8"))

    # Fallback for installed wheel/package environments using package data.
    resource = resources.files("backend").joinpath("manifests", MANIFEST_FILENAME)
    return json.loads(resource.read_text(encoding="utf-8"))


MANIFEST: dict[str, Any] = load_model_manifest()
MODEL: dict[str, Any] = MANIFEST["model"]
