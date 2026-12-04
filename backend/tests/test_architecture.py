"""Architectural boundary, portability, lifecycle, and compatibility-shim tests for LUMAE V5.2."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch

from backend.app import config, main
from backend.app.inference.runtime import ModelRuntime
from backend.app.infrastructure.device import resolve_runtime_device
from backend.app.manifest import MANIFEST, load_model_manifest, manifest_path

BACKEND_ROOT = Path(__file__).resolve().parents[1]
APP_ROOT = BACKEND_ROOT / "app"


def _imported_roots(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module)
    return imports


def test_no_fastapi_imports_outside_api_and_main():
    """Inference, services, infrastructure, config, errors, and manifest must remain FastAPI-free."""
    forbidden_dirs = [
        APP_ROOT / "inference",
        APP_ROOT / "services",
        APP_ROOT / "infrastructure",
    ]
    standalone = [APP_ROOT / "config.py", APP_ROOT / "errors.py", APP_ROOT / "manifest.py"]
    targets = list(standalone)
    for folder in forbidden_dirs:
        targets.extend(folder.glob("*.py"))

    for path in targets:
        mods = _imported_roots(path)
        assert not any(m == "fastapi" or m.startswith("fastapi.") for m in mods), (
            f"Forbidden FastAPI import inside {path}: {mods}"
        )


def _code_string_literals(py_file: Path) -> list[str]:
    """Return all non-docstring string literals in a Python source file."""
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    docstring_nodes: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                docstring_nodes.add(id(first.value))
    literals: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstring_nodes:
            literals.append(node.value)
    return literals


def test_no_colab_or_hardcoded_deployment_paths_in_canonical_app():
    """Canonical `backend/app/` must not import `backend.colab` or embed Colab/Windows paths in code."""
    for py_file in APP_ROOT.rglob("*.py"):
        mods = _imported_roots(py_file)
        assert not any(m.startswith("backend.colab") for m in mods), f"Colab import in {py_file}"
        for literal in _code_string_literals(py_file):
            assert "/content/" not in literal, f"Hardcoded Colab path '/content/' found in {py_file}: {literal!r}"
            assert "E:\\LUMAE" not in literal and "E:/LUMAE" not in literal, (
                f"Hardcoded drive path found in {py_file}: {literal!r}"
            )


def test_no_circular_imports_in_backend_app():
    """Verify the internal `backend.app.*` module dependency graph is strictly acyclic (DAG)."""
    graph: dict[str, set[str]] = {}
    for py_file in APP_ROOT.rglob("*.py"):
        rel = py_file.relative_to(BACKEND_ROOT.parent).with_suffix("")
        mod_name = ".".join(rel.parts)
        if mod_name.endswith(".__init__"):
            mod_name = mod_name[:-9]
        deps = {m for m in _imported_roots(py_file) if m.startswith("backend.app")}
        graph[mod_name] = deps

    visited: set[str] = set()
    active: set[str] = set()

    def dfs(node: str) -> None:
        visited.add(node)
        active.add(node)
        for dep in graph.get(node, set()):
            if dep in active:
                raise AssertionError(f"Circular dependency detected: {node} -> {dep}")
            if dep not in visited and dep in graph:
                dfs(dep)
        active.remove(node)

    for module in sorted(graph):
        if module not in visited:
            dfs(module)


def test_explicit_device_resolution_has_no_silent_cuda_fallback(monkeypatch):
    assert resolve_runtime_device("cpu") == "cpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_runtime_device("auto") == "cpu"
    with pytest.raises(RuntimeError, match="explicitly requested"):
        resolve_runtime_device("cuda")
    with pytest.raises(RuntimeError, match="explicitly requested"):
        resolve_runtime_device("cuda:0")
    with pytest.raises(ValueError, match="Unsupported LUMAE_DEVICE"):
        resolve_runtime_device("tpu")


def test_model_paths_config_unconfigured_fails_degraded_without_colab_default(monkeypatch):
    monkeypatch.delenv("MOMENT_DETR_ROOT", raising=False)
    monkeypatch.delenv("MOMENT_DETR_CHECKPOINT", raising=False)
    paths = config.ModelPathsConfig.from_env()
    assert paths.moment_detr_root is None
    assert paths.checkpoint_path is None

    rt = ModelRuntime()
    try:
        rt.load()
        status_code, payload = rt.health_status()
        assert status_code == 503
        assert payload["status"] == "degraded"
        assert payload["model_loaded"] is False
    finally:
        rt.shutdown()


def test_manifest_loader_resolves_canonical_manifest():
    assert manifest_path().is_file()
    loaded = load_model_manifest()
    assert loaded == MANIFEST
    assert loaded["model"]["id"] == "moment-detr-clip-baseline"
    assert loaded["benchmark"]["dataset"] == "QVHighlights"


def test_legacy_colab_shim_shares_single_canonical_app_and_runtime():
    """Compatibility shim must NOT instantiate a second FastAPI app, runtime, cache, or executor."""
    from backend.colab import lumae_api as legacy_shim

    assert legacy_shim.app is main.app
    assert legacy_shim.runtime is main.runtime
    assert legacy_shim.runtime.feature_cache is main.runtime.feature_cache
    assert legacy_shim.runtime._executor is main.runtime._executor
    assert legacy_shim.MANIFEST is MANIFEST


def test_profile_runtime_uses_dynamic_external_imports_and_fails_closed_on_missing_cuda(monkeypatch):
    """`profile_runtime.py` must avoid unresolved static upstream imports and reject unavailable CUDA."""
    profile_path = BACKEND_ROOT / "scripts" / "profile_runtime.py"
    mods = _imported_roots(profile_path)
    assert not any(m.startswith(("moment_detr", "run_on_video")) for m in mods), (
        f"Static unresolved external import found in profile_runtime.py: {mods}"
    )

    from backend.scripts import profile_runtime

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    fake_args = type(
        "Args",
        (),
        {"video_a": "public/mock/perfume_ad.mp4", "video_b": "public/lumae-demo.mp4", "device": "cuda", "mode": "pinned"},
    )()
    with pytest.raises(RuntimeError, match="explicitly requested"):
        profile_runtime.run_benchmark_suite(fake_args)

