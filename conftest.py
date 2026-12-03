"""Repository-root pytest configuration applying the research write guard."""

from __future__ import annotations

import pytest

from data_process.tests.write_guard import install_write_guard


@pytest.fixture(autouse=True)
def forbid_historical_research_writes(monkeypatch):
    """Block in-process Python writes/deletes against protected research roots."""
    install_write_guard(monkeypatch)
