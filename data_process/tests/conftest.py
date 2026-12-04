"""Shared fixtures for data_process tests.

The autouse write-guard fixture is registered once at repository root (conftest.py)
so all test suites (data_process/tests and backend/tests) share one non-conflicting
guard. This module re-exports REPO_ROOT, PROTECTED, and protected_path for backward
compatibility with existing tests.
"""

from __future__ import annotations

import inspect
import pytest

from data_process.tests.write_guard import PROTECTED, REPO_ROOT, is_protected_path as protected_path


@pytest.fixture
def isolated_benchmark_output(tmp_path, monkeypatch):
    """Reuse frozen benchmark source unmodified, against a small metadata copy.

    No videos/features/checkpoints are copied. This also preserves algorithm
    source hashes, unlike changing a frozen evaluator to add an output flag.
    """
    root = tmp_path / "research_fixture"
    for rel in ("local_data/annotations/lumae_ads", "local_data/manifests", "local_data/reports/lumae_ads", "data_process/adsqa"):
        for source in (REPO_ROOT / rel).rglob("*"):
            if source.is_file() and source.suffix in (".json", ".csv", ".md", ".py") and "__pycache__" not in source.parts:
                dest = root / source.relative_to(REPO_ROOT)
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(source.read_bytes())

    def execute(function):
        if "repo_root" in inspect.signature(function).parameters:
            return function(repo_root=root)
        monkeypatch.setitem(function.__globals__, "REPO_ROOT", root)
        return function()

    return execute


__all__ = ["PROTECTED", "REPO_ROOT", "isolated_benchmark_output", "protected_path"]
