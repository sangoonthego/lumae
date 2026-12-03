"""Scoped pytest write-guard protecting sealed LUMAE research assets.

Limitations:
    This guard monkeypatches Python standard-library filesystem entry points
    within the pytest process. It does NOT provide OS-level immutability and
    cannot intercept writes made by external child subprocesses (e.g., ffmpeg,
    git, or sqlite3 C calls executed outside Python open/os APIs).
"""

from __future__ import annotations

import builtins
import io
import os
from pathlib import Path
import shutil
from typing import Iterable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]


def default_protected_roots(repo_root: Path = REPO_ROOT) -> tuple[Path, ...]:
    """Return all sealed local and external research paths protected during tests."""
    roots: list[Path] = [
        repo_root / "local_data",
        repo_root / "audit_outputs",
        repo_root / "Source Code",
        repo_root / "Dataset_Lumae_D1500_Final.zip",
        repo_root / "research_outputs" / "p0_20261103_01",
        repo_root / "research_outputs" / "p1_20261103_01",
        repo_root / "research_outputs" / "p14_p15_20261103_01",
        repo_root / "research_outputs" / "p14_p15_20261103_02",
        repo_root / "research_outputs" / "p16_p2_20261103_01",
        repo_root / "research_outputs" / "p21_20261103_01",
        repo_root / "research_outputs" / "d1000_agent_20261104_01",
        repo_root / "research_outputs" / "d1000_autofix_20261104_01",
        repo_root / "research_outputs" / "d1000_fasttrack_20261104_01",
        repo_root / "research_outputs" / "d1500_agent_20261106_01",
        repo_root / "research_outputs" / "d1500_colab_audit_20261110_01",
        repo_root / "research_outputs" / "d1500_split_freeze_20261110_01",
        repo_root / "research_outputs" / "d1500_test300_ai_v1",
        repo_root / "research_outputs" / "d1500_test378_ai_v1",
        repo_root / "research_outputs" / "d1500_test450_ai_v1",
        Path("E:/LUMAE"),
    ]
    return tuple(roots)


PROTECTED: list[Path] = list(default_protected_roots())


def _normalize_path(value: object) -> str | None:
    if isinstance(value, int):
        return None
    try:
        raw = os.fsdecode(os.fspath(value))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if not raw:
        return None
    try:
        resolved = Path(raw).resolve(strict=False)
    except (OSError, RuntimeError, ValueError):
        resolved = Path(os.path.abspath(raw))
    return os.path.normcase(os.path.normpath(str(resolved)))


def _normalize_roots(roots: Iterable[Path]) -> tuple[str, ...]:
    out: list[str] = []
    for root in roots:
        norm = _normalize_path(root)
        if norm is not None:
            out.append(norm.rstrip("\\/"))
    return tuple(out)


def is_protected_path(value: object, roots: Sequence[Path] | None = None) -> bool:
    """Return True if value resolves to or beneath any protected root."""
    target = _normalize_path(value)
    if target is None:
        return False
    norm_roots = _normalize_roots(PROTECTED if roots is None else roots)
    for root in norm_roots:
        if target == root or target.startswith(root + os.sep):
            return True
    return False


def _assert_not_protected(op: str, value: object, norm_roots: tuple[str, ...]) -> None:
    target = _normalize_path(value)
    if target is None:
        return
    for root in norm_roots:
        if target == root or target.startswith(root + os.sep):
            raise AssertionError(
                f"Test attempted a protected research mutation ({op}): {value}; use tmp_path/output_dir"
            )


def install_write_guard(monkeypatch, roots: Sequence[Path] | None = None) -> None:
    """Install scoped filesystem write guards via pytest monkeypatch."""
    norm_roots = _normalize_roots(PROTECTED if roots is None else roots)

    orig_builtin_open = builtins.open
    orig_io_open = io.open
    orig_os_open = os.open
    orig_os_mkdir = os.mkdir
    orig_os_makedirs = os.makedirs
    orig_os_replace = os.replace
    orig_os_rename = os.rename
    orig_os_renames = os.renames
    orig_os_unlink = os.unlink
    orig_os_remove = os.remove
    orig_os_rmdir = os.rmdir
    orig_os_removedirs = os.removedirs
    orig_rmtree = shutil.rmtree
    orig_move = shutil.move
    orig_copy = shutil.copy
    orig_copy2 = shutil.copy2
    orig_copyfile = shutil.copyfile
    orig_copytree = shutil.copytree

    def check_mode(op: str, file: object, mode: str) -> None:
        if any(flag in mode for flag in "wax+"):
            _assert_not_protected(op, file, norm_roots)

    def guarded_builtin_open(file, mode="r", *args, **kwargs):
        check_mode("builtins.open", file, mode)
        return orig_builtin_open(file, mode, *args, **kwargs)

    def guarded_io_open(file, mode="r", *args, **kwargs):
        check_mode("io.open", file, mode)
        return orig_io_open(file, mode, *args, **kwargs)

    write_flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND

    def guarded_os_open(file, flags, *args, **kwargs):
        if flags & write_flags:
            _assert_not_protected("os.open", file, norm_roots)
        return orig_os_open(file, flags, *args, **kwargs)

    def guarded_mkdir(path, *args, **kwargs):
        _assert_not_protected("os.mkdir", path, norm_roots)
        return orig_os_mkdir(path, *args, **kwargs)

    def guarded_makedirs(name, *args, **kwargs):
        _assert_not_protected("os.makedirs", name, norm_roots)
        return orig_os_makedirs(name, *args, **kwargs)

    def guarded_replace(src, dst, *args, **kwargs):
        _assert_not_protected("os.replace(src)", src, norm_roots)
        _assert_not_protected("os.replace(dst)", dst, norm_roots)
        return orig_os_replace(src, dst, *args, **kwargs)

    def guarded_rename(src, dst, *args, **kwargs):
        _assert_not_protected("os.rename(src)", src, norm_roots)
        _assert_not_protected("os.rename(dst)", dst, norm_roots)
        return orig_os_rename(src, dst, *args, **kwargs)

    def guarded_renames(old, new):
        _assert_not_protected("os.renames(src)", old, norm_roots)
        _assert_not_protected("os.renames(dst)", new, norm_roots)
        return orig_os_renames(old, new)

    def guarded_unlink(path, *args, **kwargs):
        _assert_not_protected("os.unlink", path, norm_roots)
        return orig_os_unlink(path, *args, **kwargs)

    def guarded_remove(path, *args, **kwargs):
        _assert_not_protected("os.remove", path, norm_roots)
        return orig_os_remove(path, *args, **kwargs)

    def guarded_rmdir(path, *args, **kwargs):
        _assert_not_protected("os.rmdir", path, norm_roots)
        return orig_os_rmdir(path, *args, **kwargs)

    def guarded_removedirs(name):
        _assert_not_protected("os.removedirs", name, norm_roots)
        return orig_os_removedirs(name)

    def guarded_rmtree(path, *args, **kwargs):
        _assert_not_protected("shutil.rmtree", path, norm_roots)
        return orig_rmtree(path, *args, **kwargs)

    def guarded_move(src, dst, *args, **kwargs):
        _assert_not_protected("shutil.move(src)", src, norm_roots)
        _assert_not_protected("shutil.move(dst)", dst, norm_roots)
        return orig_move(src, dst, *args, **kwargs)

    def guarded_copy(src, dst, *args, **kwargs):
        _assert_not_protected("shutil.copy(dst)", dst, norm_roots)
        return orig_copy(src, dst, *args, **kwargs)

    def guarded_copy2(src, dst, *args, **kwargs):
        _assert_not_protected("shutil.copy2(dst)", dst, norm_roots)
        return orig_copy2(src, dst, *args, **kwargs)

    def guarded_copyfile(src, dst, *args, **kwargs):
        _assert_not_protected("shutil.copyfile(dst)", dst, norm_roots)
        return orig_copyfile(src, dst, *args, **kwargs)

    def guarded_copytree(src, dst, *args, **kwargs):
        _assert_not_protected("shutil.copytree(dst)", dst, norm_roots)
        return orig_copytree(src, dst, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", guarded_builtin_open)
    monkeypatch.setattr(io, "open", guarded_io_open)
    monkeypatch.setattr(os, "open", guarded_os_open)
    monkeypatch.setattr(os, "mkdir", guarded_mkdir)
    monkeypatch.setattr(os, "makedirs", guarded_makedirs)
    monkeypatch.setattr(os, "replace", guarded_replace)
    monkeypatch.setattr(os, "rename", guarded_rename)
    monkeypatch.setattr(os, "renames", guarded_renames)
    monkeypatch.setattr(os, "unlink", guarded_unlink)
    monkeypatch.setattr(os, "remove", guarded_remove)
    monkeypatch.setattr(os, "rmdir", guarded_rmdir)
    monkeypatch.setattr(os, "removedirs", guarded_removedirs)
    monkeypatch.setattr(shutil, "rmtree", guarded_rmtree)
    monkeypatch.setattr(shutil, "move", guarded_move)
    monkeypatch.setattr(shutil, "copy", guarded_copy)
    monkeypatch.setattr(shutil, "copy2", guarded_copy2)
    monkeypatch.setattr(shutil, "copyfile", guarded_copyfile)
    monkeypatch.setattr(shutil, "copytree", guarded_copytree)
