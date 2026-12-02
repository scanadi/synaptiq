"""An index's freshness stamps are taken before its walk.

The stamped git head and ``last_indexed_at`` describe the state the walk saw.
Taken after the walk, a commit or edit landing mid-walk is stamped as indexed
while the index holds the old content, and drift then reports "0 changed".
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

from synaptiq.cli.main import app
from synaptiq.core import drift as drift_module

runner = CliRunner()


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()


def _repo(tmp_path: Path, *, git: bool) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".gitignore").write_text(".synaptiq/\n", encoding="utf-8")
    for i in range(20):
        (repo / f"m{i}.py").write_text(f"def fn{i}():\n    return {i}\n", encoding="utf-8")
    if git:
        _git(repo, "init", "-q")
        _git(repo, "config", "user.email", "t@example.com")
        _git(repo, "config", "user.name", "t")
        _git(repo, "config", "commit.gpgsign", "false")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-q", "-m", "base")
    return repo


def _edit_after_walk(
    monkeypatch: pytest.MonkeyPatch, repo: Path, *, commit: bool, walk: int = 1
) -> None:
    """Make the *walk*-th walk return the old m0.py, then change (and commit) it.

    ``analyze --full`` walks twice: the incremental attempt, then the full build.
    """
    from synaptiq.core.ingestion import pipeline

    real_walk = pipeline.walk_repo
    calls = []

    def walk_then_edit(*args, **kwargs):
        entries = real_walk(*args, **kwargs)
        calls.append(True)
        if len(calls) == walk:
            (repo / "m0.py").write_text("def fn0():\n    return 'mid-walk'\n", encoding="utf-8")
            if commit:
                _git(repo, "commit", "-qam", "mid-walk")
        return entries

    monkeypatch.setattr(pipeline, "walk_repo", walk_then_edit)


def _analyze(*extra: str) -> None:
    result = runner.invoke(app, ["analyze", "--embeddings", "off", *extra])
    assert result.exit_code == 0, result.output


def _drift_line() -> str:
    drift_module._cache.clear()
    result = runner.invoke(app, ["status"])
    assert result.exit_code == 0, result.output
    return next(line for line in result.output.splitlines() if "Drift:" in line)


def _stamped_head(repo: Path) -> str | None:
    return json.loads((repo / ".synaptiq" / "file_shas.json").read_text())["git_head"]


def test_full_analyze_stamps_head_from_before_the_walk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path, git=True)
    base = _git(repo, "rev-parse", "HEAD")
    monkeypatch.chdir(repo)
    _edit_after_walk(monkeypatch, repo, commit=True, walk=2)

    _analyze("--full")

    assert _git(repo, "rev-parse", "HEAD") != base  # the commit landed mid-walk
    assert _stamped_head(repo) == base
    assert "1 changed" in _drift_line()


def test_daemon_first_index_stamps_head_from_before_the_walk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from synaptiq.cli.main import _init_storage_with_index

    repo = _repo(tmp_path, git=True)
    base = _git(repo, "rev-parse", "HEAD")
    _edit_after_walk(monkeypatch, repo, commit=True)
    data_dir = repo / ".synaptiq"
    data_dir.mkdir()
    _init_storage_with_index(repo, data_dir).close()

    assert _stamped_head(repo) == base


@pytest.mark.parametrize("full", [True, False], ids=["full", "incremental"])
def test_indexed_at_is_taken_before_the_walk(
    full: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No git: drift falls back to mtimes, so only ``last_indexed_at`` can
    catch an edit made after the walk read the file."""
    repo = _repo(tmp_path, git=False)
    monkeypatch.chdir(repo)
    _analyze()
    (repo / "m1.py").write_text("def fn1():\n    return 'changed'\n", encoding="utf-8")
    _edit_after_walk(monkeypatch, repo, commit=False, walk=2 if full else 1)

    _analyze("--full") if full else _analyze()

    assert "1 changed" in _drift_line()


def test_incremental_apply_advances_the_shas_head(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``file_shas.json`` names the head its hashes were verified at, so the
    drift diff stays one commit long; the manifest's ``git_head`` keeps the
    coupling baseline."""
    from synaptiq.core.storage.ladybug_backend import LadybugBackend

    repo = _repo(tmp_path, git=True)
    base = _git(repo, "rev-parse", "HEAD")
    monkeypatch.chdir(repo)
    _analyze()
    for n in range(2):
        (repo / f"m{n}.py").write_text(f"def fn{n}():\n    return 'c{n}'\n", encoding="utf-8")
        _git(repo, "commit", "-qam", f"c{n}")
        _analyze()
    head = _git(repo, "rev-parse", "HEAD")

    assert _stamped_head(repo) == head
    storage = LadybugBackend()
    storage.initialize(repo / ".synaptiq" / "kuzu", read_only=True)
    try:
        index = storage.read_manifest().index
    finally:
        storage.close()
    assert index.git_head == base
    assert index.shas_head == head
    assert f"since index @{head[:7]}" in _drift_line()


def test_auto_refresh_skips_without_walking_when_the_lock_is_held(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A held lock is seen before the drift scan, walk and plan run."""
    from synaptiq.core.daemon.lock import LockManager
    from synaptiq.core.ingestion import pipeline

    repo = _repo(tmp_path, git=False)
    monkeypatch.chdir(repo)
    _analyze()
    (repo / "m3.py").write_text("def fn3():\n    return 'x'\n", encoding="utf-8")

    def no_walk(*_a, **_k):
        raise AssertionError("refresh walked while the lock was held")

    def no_drift(*_a, **_k):
        raise AssertionError("refresh scanned drift while the lock was held")

    monkeypatch.setattr(pipeline, "walk_repo", no_walk)
    monkeypatch.setattr(drift_module, "safe_compute_drift", no_drift)
    holder = LockManager(repo / ".synaptiq")
    assert holder.try_acquire() is not None
    try:
        from synaptiq.cli.main import _refresh_before_read

        _refresh_before_read(repo)
    finally:
        holder.release()
