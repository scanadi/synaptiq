"""Tests for source drift since the index."""

from __future__ import annotations

import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

from synaptiq.core import drift as drift_module
from synaptiq.core.drift import (
    CONFIRM_CAP,
    SHAS_FILENAME,
    compute_drift,
    format_drift,
    remove_file_shas,
    safe_compute_drift,
    write_file_shas,
)
from synaptiq.core.ingestion.manifest import FileManifest, IndexManifest, Manifest, content_sha


@pytest.fixture(autouse=True)
def _clear_cache():
    drift_module._cache.clear()
    yield
    drift_module._cache.clear()


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()


def _init_git(repo: Path) -> None:
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    _git(repo, "config", "commit.gpgsign", "false")


def _commit(repo: Path, message: str = "c") -> str:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


def _index(repo: Path, head: str | None, *, shas: bool = True) -> Path:
    """Stamp an index of every .py file now on disk, as analyze would."""
    data_dir = repo / ".synaptiq"
    data_dir.mkdir(exist_ok=True)
    files = {
        p.relative_to(repo).as_posix(): FileManifest(
            path=p.relative_to(repo).as_posix(),
            content_sha=content_sha(p.read_text(encoding="utf-8")),
        )
        for p in repo.rglob("*.py")
        if ".synaptiq" not in p.parts
    }
    if shas:
        write_file_shas(data_dir, Manifest(index=IndexManifest(git_head=head), files=files))
    time.sleep(0.02)
    meta = {"last_indexed_at": datetime.now(timezone.utc).isoformat()}
    (data_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    time.sleep(0.02)
    return data_dir


def _repo(tmp_path: Path, *, git: bool = True) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".gitignore").write_text(".synaptiq/\n", encoding="utf-8")
    (repo / "a.py").write_text("def alpha():\n    return 1\n", encoding="utf-8")
    (repo / "c.py").write_text("def gamma():\n    return 3\n", encoding="utf-8")
    if git:
        _init_git(repo)
    return repo


class TestComputeDrift:
    def test_reports_changed_and_new_files_against_indexed_head(self, tmp_path: Path) -> None:
        repo = _repo(tmp_path)
        head = _commit(repo)
        data_dir = _index(repo, head)
        (repo / "a.py").write_text("def alpha():\n    return 2\n", encoding="utf-8")
        (repo / "b.py").write_text("def beta():\n    return 2\n", encoding="utf-8")

        drift = compute_drift(repo, data_dir)

        assert drift is not None
        assert (drift.changed, drift.new, drift.deleted) == (["a.py"], ["b.py"], [])
        assert format_drift(drift) == (
            f"1 changed, 1 new source files since index @{head[:7]} (HEAD {head[:7]})"
        )

    def test_reports_zero_right_after_index(self, tmp_path: Path) -> None:
        repo = _repo(tmp_path)
        head = _commit(repo)
        data_dir = _index(repo, head)

        drift = compute_drift(repo, data_dir)

        assert drift is not None
        assert format_drift(drift).startswith("0 changed, 0 new source files")

    def test_counts_deleted_files(self, tmp_path: Path) -> None:
        repo = _repo(tmp_path)
        head = _commit(repo)
        data_dir = _index(repo, head)
        (repo / "c.py").unlink()

        drift = compute_drift(repo, data_dir)

        assert drift is not None
        assert drift.deleted == ["c.py"]
        assert format_drift(drift).startswith("0 changed, 0 new, 1 deleted source files")

    def test_ignores_unsupported_empty_and_ignored_files(self, tmp_path: Path) -> None:
        repo = _repo(tmp_path)
        head = _commit(repo)
        data_dir = _index(repo, head)
        (repo / "notes.txt").write_text("beta\n", encoding="utf-8")
        (repo / "empty.py").write_text("", encoding="utf-8")
        (repo / "node_modules").mkdir()
        (repo / "node_modules" / "x.js").write_text("var beta = 1;\n", encoding="utf-8")

        drift = compute_drift(repo, data_dir)

        assert drift is not None
        assert (drift.changed, drift.new) == ([], [])

    def test_drift_ignores_files_matching_manifest_sha(self, tmp_path: Path) -> None:
        """An incremental apply re-indexes a committed edit but keeps the old head."""
        repo = _repo(tmp_path)
        old_head = _commit(repo, "a")
        (repo / "a.py").write_text("def alpha():\n    return 2\n", encoding="utf-8")
        new_head = _commit(repo, "b")
        for stamped in (old_head, new_head):
            drift_module._cache.clear()
            data_dir = _index(repo, stamped)

            drift = compute_drift(repo, data_dir)

            assert drift is not None
            assert (drift.changed, drift.new) == ([], []), stamped

    def test_catches_revert_to_indexed_head_content(self, tmp_path: Path) -> None:
        """Index built on a dirty tree, then the file reverted: git diff is empty."""
        repo = _repo(tmp_path)
        head = _commit(repo)
        (repo / "a.py").write_text("def alpha():\n    return 9\n", encoding="utf-8")
        data_dir = _index(repo, head)
        _git(repo, "checkout", "--", "a.py")
        assert _git(repo, "diff", "--name-only", head) == ""

        drift = compute_drift(repo, data_dir)

        assert drift is not None
        assert drift.changed == ["a.py"]

    def test_drift_falls_back_to_mtime_without_git(self, tmp_path: Path) -> None:
        repo = _repo(tmp_path, git=False)
        data_dir = _index(repo, None)
        (repo / "a.py").write_text("def alpha():\n    return 2\n", encoding="utf-8")
        (repo / "b.py").write_text("def beta():\n    return 2\n", encoding="utf-8")

        drift = compute_drift(repo, data_dir)

        assert drift is not None
        assert (drift.changed, drift.new) == (["a.py"], ["b.py"])
        assert format_drift(drift) == "1 changed, 1 new source files since index"

    def test_falls_back_to_mtime_when_indexed_head_is_missing(self, tmp_path: Path) -> None:
        repo = _repo(tmp_path)
        head = _commit(repo)
        data_dir = _index(repo, "0" * 40)
        (repo / "b.py").write_text("def beta():\n    return 2\n", encoding="utf-8")

        drift = compute_drift(repo, data_dir)

        assert drift is not None
        assert (drift.changed, drift.new) == ([], ["b.py"])
        assert drift.head == head

    def test_unconfirmed_mtime_count_without_sha_file(self, tmp_path: Path) -> None:
        repo = _repo(tmp_path)
        _commit(repo)
        data_dir = _index(repo, None, shas=False)
        (repo / "b.py").write_text("def beta():\n    return 2\n", encoding="utf-8")

        drift = compute_drift(repo, data_dir)

        assert drift is not None
        assert not drift.confirmed
        assert drift.candidates == ["b.py"]
        assert format_drift(drift) == (
            f"1 source files modified since index (HEAD {drift.head[:7]}) (by mtime, unconfirmed)"
        )
        (repo / "b.py").unlink()
        drift_module._cache.clear()
        drift = compute_drift(repo, data_dir)
        assert drift is not None
        assert format_drift(drift) == ""

    def test_drift_caps_large_candidate_sets(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(drift_module, "CONFIRM_CAP", 2)
        repo = _repo(tmp_path)
        head = _commit(repo)
        data_dir = _index(repo, head)
        for name in ("x.py", "y.py", "z.py"):
            (repo / name).write_text("def f():\n    pass\n", encoding="utf-8")

        drift = compute_drift(repo, data_dir)

        assert drift is not None
        assert drift.capped == 3
        assert not drift.confirmed
        assert (drift.changed, drift.new) == ([], [])
        assert format_drift(drift).startswith("up to 3 source files changed since index")
        assert CONFIRM_CAP == 2000

    def test_cap_trusts_unwritten_git_only_candidates(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A long carried-forward head diff alone never trips the cap."""
        monkeypatch.setattr(drift_module, "CONFIRM_CAP", 2)
        repo = _repo(tmp_path)
        old_head = _commit(repo, "a")
        for name in ("x.py", "y.py", "z.py"):
            (repo / name).write_text("def f():\n    pass\n", encoding="utf-8")
        _commit(repo, "b")
        data_dir = _index(repo, old_head)
        (repo / "a.py").write_text("def alpha():\n    return 2\n", encoding="utf-8")

        drift = compute_drift(repo, data_dir)

        assert drift is not None
        assert drift.capped is None and drift.confirmed
        assert (drift.changed, drift.new) == (["a.py"], [])

    def test_option_shaped_head_is_never_passed_to_git(self, tmp_path: Path) -> None:
        repo = _repo(tmp_path)
        _commit(repo)
        target = tmp_path / "pwned.txt"
        data_dir = _index(repo, f"--output={target}")
        (repo / "b.py").write_text("def beta():\n    return 2\n", encoding="utf-8")

        drift = compute_drift(repo, data_dir)

        assert not target.exists()
        assert drift is not None and drift.unknown
        assert format_drift(drift).startswith("drift unknown")

    def test_falls_back_to_mtime_when_stamped_head_is_null(self, tmp_path: Path) -> None:
        repo = _repo(tmp_path)
        _commit(repo)
        data_dir = _index(repo, None)
        (repo / "a.py").write_text("def alpha():\n    return 2\n", encoding="utf-8")
        (repo / "b.py").write_text("def beta():\n    return 2\n", encoding="utf-8")

        drift = compute_drift(repo, data_dir)

        assert drift is not None
        assert (drift.changed, drift.new) == (["a.py"], ["b.py"])

    def test_no_index_returns_none(self, tmp_path: Path) -> None:
        repo = _repo(tmp_path)
        assert compute_drift(repo, repo / ".synaptiq") is None

    def test_does_not_write_files(self, tmp_path: Path) -> None:
        repo = _repo(tmp_path)
        head = _commit(repo)
        data_dir = _index(repo, head)
        (repo / "b.py").write_text("def beta():\n    return 2\n", encoding="utf-8")
        before = sorted(p.name for p in data_dir.iterdir())
        index_mtime = (repo / ".git" / "index").stat().st_mtime_ns

        compute_drift(repo, data_dir)

        assert sorted(p.name for p in data_dir.iterdir()) == before
        assert (repo / ".git" / "index").stat().st_mtime_ns == index_mtime

    def test_safe_compute_drift_swallows_errors(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def boom(*_a, **_k):
            raise RuntimeError("boom")

        monkeypatch.setattr(drift_module, "compute_drift", boom)
        assert safe_compute_drift(tmp_path, tmp_path / ".synaptiq") is None


class TestShaFile:
    def test_write_is_atomic_and_leaves_no_temp_files(self, tmp_path: Path) -> None:
        manifest = Manifest(
            index=IndexManifest(git_head="abc"),
            files={"a.py": FileManifest(path="a.py", content_sha="s1")},
        )
        write_file_shas(tmp_path, manifest)

        assert [p.name for p in tmp_path.iterdir()] == [SHAS_FILENAME]
        doc = json.loads((tmp_path / SHAS_FILENAME).read_text(encoding="utf-8"))
        assert doc == {"version": 1, "git_head": "abc", "files": {"a.py": "s1"}}

    def test_write_failure_is_swallowed(self, tmp_path: Path) -> None:
        blocker = tmp_path / "file"
        blocker.write_text("x", encoding="utf-8")
        write_file_shas(blocker, Manifest(index=IndexManifest()))  # data_dir is a file

    def test_remove(self, tmp_path: Path) -> None:
        write_file_shas(tmp_path, Manifest(index=IndexManifest()))
        remove_file_shas(tmp_path)
        remove_file_shas(tmp_path)
        assert not (tmp_path / SHAS_FILENAME).exists()


class TestBackendMirrorsManifest:
    """The sha file equals the DB manifest after full and incremental analyze.

    The watcher's ``_apply_incremental`` and daemon rebuilds write through the
    same ``write_manifest`` / ``bulk_load`` calls.
    """

    def test_full_then_incremental_analyze(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from typer.testing import CliRunner

        from synaptiq.cli.main import app
        from synaptiq.core.storage.ladybug_backend import LadybugBackend

        repo = _repo(tmp_path)
        _commit(repo)
        monkeypatch.chdir(repo)
        runner = CliRunner()
        data_dir = repo / ".synaptiq"

        def assert_mirrors() -> None:
            doc = json.loads((data_dir / SHAS_FILENAME).read_text(encoding="utf-8"))
            storage = LadybugBackend()
            storage.initialize(data_dir / "kuzu", read_only=True)
            try:
                manifest = storage.read_manifest()
            finally:
                storage.close()
            assert manifest is not None
            assert doc["files"] == {p: f.content_sha for p, f in manifest.files.items()}
            assert doc["git_head"] == manifest.index.shas_head

        result = runner.invoke(app, ["analyze", "--embeddings", "off"])
        assert result.exit_code == 0, result.output
        assert_mirrors()

        (repo / "a.py").write_text("def alpha():\n    return 5\n", encoding="utf-8")
        result = runner.invoke(app, ["analyze", "--embeddings", "off"])
        assert result.exit_code == 0, result.output
        assert "incremental" in result.output.lower()
        assert_mirrors()

        drift_module._cache.clear()
        drift = compute_drift(repo, data_dir)
        assert drift is not None
        assert (drift.changed, drift.new) == ([], [])

        # An index without the file (built before it existed) regains it on
        # the next analyze, even one with nothing to change.
        (data_dir / SHAS_FILENAME).unlink()
        result = runner.invoke(app, ["analyze", "--embeddings", "off"])
        assert result.exit_code == 0, result.output
        assert_mirrors()


class TestGitHardening:
    def test_repo_fsmonitor_hook_never_runs(self, tmp_path: Path) -> None:
        """A repo's ``core.fsmonitor`` command is not executed by the drift check."""
        repo = _repo(tmp_path)
        head = _commit(repo)
        data_dir = _index(repo, head)
        marker = tmp_path / "fsmonitor-ran"
        hook = tmp_path / "hook.sh"
        hook.write_text(f"#!/bin/sh\ntouch {marker}\nexit 1\n", encoding="utf-8")
        hook.chmod(0o755)
        _git(repo, "config", "core.fsmonitor", str(hook))
        (repo / "a.py").write_text("def alpha():\n    return 2\n", encoding="utf-8")

        drift = compute_drift(repo, data_dir)

        assert drift is not None and drift.changed == ["a.py"]
        assert not marker.exists()

    def test_git_call_is_pinned(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        calls: list[tuple[list[str], dict]] = []

        def _run(argv, **kwargs):
            calls.append((argv, kwargs))
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

        monkeypatch.setattr("synaptiq.core.drift.subprocess.run", _run)
        monkeypatch.setenv("GIT_DIR", str(tmp_path / "elsewhere"))
        monkeypatch.setenv("GIT_EXTERNAL_DIFF", "touch pwned")
        drift_module._git(tmp_path, "diff", "--name-only", "--end-of-options", "abc", "--")
        drift_module._git(tmp_path, "ls-files", "-z")

        diff_argv, kwargs = calls[0]
        sub = diff_argv.index("diff")
        assert diff_argv[:sub] == [
            "git",
            "-c",
            "core.fsmonitor=false",
            "-c",
            "core.untrackedCache=false",
        ]
        assert {"--no-ext-diff", "--no-textconv"} <= set(diff_argv[sub : diff_argv.index("abc")])
        assert "--no-ext-diff" not in calls[1][0]
        assert kwargs["cwd"] == tmp_path
        env = kwargs["env"]
        assert env["GIT_OPTIONAL_LOCKS"] == "0"
        assert "GIT_DIR" not in env and "GIT_EXTERNAL_DIFF" not in env
