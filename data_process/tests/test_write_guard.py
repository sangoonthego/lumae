"""Disposable-fixture regression tests for the research artifact write guard."""

from __future__ import annotations

import io
import os
from pathlib import Path
import shutil
import pytest

from data_process.tests import write_guard


def test_default_protected_roots_cover_sealed_d1500_and_submission_assets() -> None:
    expected = [
        write_guard.REPO_ROOT / "research_outputs" / "d1500_split_freeze_20261110_01" / "test.jsonl",
        write_guard.REPO_ROOT / "research_outputs" / "d1500_test300_ai_v1" / "SHA256SUMS.txt",
        write_guard.REPO_ROOT / "research_outputs" / "d1500_test378_ai_v1" / "release" / "test378.jsonl",
        write_guard.REPO_ROOT / "research_outputs" / "d1500_test450_ai_v1" / "ledger.jsonl",
        write_guard.REPO_ROOT / "research_outputs" / "d1000_agent_20261104_01" / "lumae_d1000_colab.zip",
        write_guard.REPO_ROOT / "research_outputs" / "p0_20261103_01" / "assets" / "M0_pretrained.ckpt",
        write_guard.REPO_ROOT / "research_outputs" / "p16_p2_20261103_01" / "manifest.json",
        write_guard.REPO_ROOT / "research_outputs" / "p21_20261103_01" / "manifest.json",
        write_guard.REPO_ROOT / "Source Code" / "SOURCE_CODE_AUDIT_REPORT.md",
        write_guard.REPO_ROOT / "Dataset_Lumae_D1500_Final.zip",
        Path("E:/LUMAE/work/d1500/file.npz"),
    ]
    for path in expected:
        assert write_guard.is_protected_path(path), f"Expected protected: {path}"
        if os.name == "nt":
            assert write_guard.is_protected_path(str(path).lower())
            assert write_guard.is_protected_path(str(path).upper())


def test_write_guard_blocks_all_mutation_vectors_on_disposable_fixture(tmp_path: Path, monkeypatch) -> None:
    sealed = tmp_path / "sealed_release"
    sealed.mkdir()
    existing = sealed / "manifest.json"
    existing.write_text('{"ok": true}', encoding="utf-8")
    outside = tmp_path / "scratch"
    outside.mkdir()
    outside_file = outside / "temp.txt"
    outside_file.write_text("temp", encoding="utf-8")

    write_guard.install_write_guard(monkeypatch, roots=[sealed])

    # Reads and copies FROM protected dir into scratch remain allowed.
    assert existing.read_text(encoding="utf-8") == '{"ok": true}'
    shutil.copy2(existing, outside / "copied_manifest.json")
    assert (outside / "copied_manifest.json").is_file()

    # Direct writes, appends, and pathlib helpers into sealed dir are blocked.
    with pytest.raises(AssertionError, match="protected research mutation"):
        open(sealed / "new.txt", "w", encoding="utf-8")
    with pytest.raises(AssertionError, match="protected research mutation"):
        io.open(existing, "a", encoding="utf-8")
    with pytest.raises(AssertionError, match="protected research mutation"):
        existing.write_text("corrupt", encoding="utf-8")
    with pytest.raises(AssertionError, match="protected research mutation"):
        os.open(str(sealed / "raw.bin"), os.O_CREAT | os.O_WRONLY)

    # Relative path traversal into sealed dir is blocked.
    traversal = outside / ".." / "sealed_release" / "escape.txt"
    with pytest.raises(AssertionError, match="protected research mutation"):
        traversal.write_bytes(b"bad")

    # Directory creation, replace, rename, unlink, rmtree, move, copy into sealed are blocked.
    with pytest.raises(AssertionError, match="protected research mutation"):
        os.mkdir(sealed / "subdir")
    with pytest.raises(AssertionError, match="protected research mutation"):
        (sealed / "nested" / "dir").mkdir(parents=True)
    with pytest.raises(AssertionError, match="protected research mutation"):
        os.replace(outside_file, existing)
    with pytest.raises(AssertionError, match="protected research mutation"):
        os.rename(existing, outside / "stolen.json")
    with pytest.raises(AssertionError, match="protected research mutation"):
        os.unlink(existing)
    with pytest.raises(AssertionError, match="protected research mutation"):
        shutil.rmtree(sealed)
    with pytest.raises(AssertionError, match="protected research mutation"):
        shutil.move(str(existing), str(outside / "moved.json"))
    with pytest.raises(AssertionError, match="protected research mutation"):
        shutil.copy2(outside_file, sealed / "injected.txt")

    # Disposable outside directory remains writable.
    (outside / "ok.txt").write_text("fine", encoding="utf-8")
    assert existing.read_text(encoding="utf-8") == '{"ok": true}'
