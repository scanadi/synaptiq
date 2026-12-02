"""Shared fixtures for CLI tests."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _hermetic_update_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the CLI startup update check off the network and out of ``~/.synaptiq``."""
    monkeypatch.setattr("synaptiq.cli.update_check.CACHE_DIR", tmp_path / "update-cache")
    monkeypatch.setattr(
        "synaptiq.cli.update_check.CACHE_FILE", tmp_path / "update-cache" / "update_check.json"
    )
    monkeypatch.setattr("synaptiq.cli.update_check._fetch_latest_version", lambda: None)
