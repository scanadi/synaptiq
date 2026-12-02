"""Tests for the Synaptiq CLI."""

from __future__ import annotations

import json
import os
import re
import signal
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from synaptiq import __version__
from synaptiq.cli.main import _healthy_server_socket as _real_healthy_server_socket
from synaptiq.cli.main import app

runner = CliRunner()

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _plain(output: str) -> str:
    """Normalize Rich CLI output for substring assertions.

    CI terminals differ from dev machines in two ways that break naive
    ``in`` checks: Rich emits ANSI style spans (which can split a token
    like ``--jobs`` into separately-styled ``--`` and ``jobs`` runs), and
    narrow widths wrap text across panel-border ``│`` characters. Strip
    both and collapse whitespace so assertions are terminal-independent.
    """
    return " ".join(_ANSI_RE.sub("", output).replace("│", " ").split())


@pytest.fixture(autouse=True)
def _no_running_server(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep CLI tests hermetic: a real `synaptiq serve` running in the
    developer's cwd must not capture the commands under test."""
    monkeypatch.setattr("synaptiq.cli.main._healthy_server_socket", lambda _d: None)


@pytest.fixture(autouse=True)
def _terminal_independent_output(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make CLI output assertions terminal-independent.

    CI terminals enable color (Rich then splits tokens like ``--jobs`` or
    ``v2.0.0`` across ANSI style spans, breaking substring asserts) and use
    narrow widths (wrapping text mid-sentence). ``NO_COLOR`` wins over
    ``FORCE_COLOR`` in Rich, and a wide ``COLUMNS`` prevents wrapping; the
    ``_plain()`` helper stays as defense in depth for panel borders.
    """
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    monkeypatch.setenv("COLUMNS", "200")


class TestVersion:
    """Tests for the --version flag."""

    def test_version_long_flag(self) -> None:
        result = runner.invoke(app, ["--version"])
        assert result.exit_code == 0
        assert f"Synaptiq v{__version__}" in _plain(result.output)

    def test_version_short_flag(self) -> None:
        result = runner.invoke(app, ["-v"])
        assert result.exit_code == 0
        assert f"Synaptiq v{__version__}" in _plain(result.output)

    def test_version_string_format(self) -> None:
        result = runner.invoke(app, ["--version"])
        assert f"Synaptiq v{__version__}" in _plain(result.output)


class TestHelp:
    """Tests for the --help flag."""

    def test_help_exit_code(self) -> None:
        result = runner.invoke(app, ["--help"])
        assert result.exit_code == 0

    def test_help_shows_app_name(self) -> None:
        result = runner.invoke(app, ["--help"])
        assert "Synaptiq" in _plain(result.output)

    def test_help_lists_commands(self) -> None:
        result = runner.invoke(app, ["--help"])
        expected_commands = [
            "analyze",
            "status",
            "list",
            "clean",
            "query",
            "context",
            "impact",
            "dead-code",
            "cypher",
            "setup",
            "watch",
            "diff",
            "mcp",
        ]
        for cmd in expected_commands:
            assert cmd in _plain(result.output), f"Command '{cmd}' not found in --help output"


class TestAnalyzeProfile:
    """Tests for `analyze --profile`."""

    @staticmethod
    def _write_tiny_repo(repo: Path) -> None:
        src = repo / "src"
        src.mkdir(parents=True)
        (src / "main.py").write_text(
            "def main():\n    return helper()\n\n\ndef helper():\n    return 42\n",
            encoding="utf-8",
        )

    def test_analyze_profile_prints_timing_table(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo = tmp_path / "repo"
        self._write_tiny_repo(repo)
        monkeypatch.chdir(repo)

        result = runner.invoke(app, ["analyze", "--profile", "--no-embeddings"])

        assert result.exit_code == 0, result.output
        assert "Phase timings" in _plain(result.output)
        assert "Walking files" in _plain(result.output)
        assert "% of total" in _plain(result.output)

    def test_analyze_without_profile_omits_timing_table(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo = tmp_path / "repo"
        self._write_tiny_repo(repo)
        monkeypatch.chdir(repo)

        result = runner.invoke(app, ["analyze", "--no-embeddings"])

        assert result.exit_code == 0, result.output
        assert "Phase timings" not in _plain(result.output)

    def test_analyze_always_records_phase_timings_in_meta(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """phase_timings lands in meta.json regardless of --profile — it's a
        display-only flag; the timing data itself is always captured."""
        repo = tmp_path / "repo"
        self._write_tiny_repo(repo)
        monkeypatch.chdir(repo)

        result = runner.invoke(app, ["analyze", "--no-embeddings"])
        assert result.exit_code == 0, result.output

        meta = json.loads((repo / ".synaptiq" / "meta.json").read_text())
        assert "phase_timings" in meta["stats"]
        assert "Walking files" in meta["stats"]["phase_timings"]


class TestAnalyzeResourceCleanup:
    def test_incremental_early_return_closes_storage(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The incremental fast path checkpoints before releasing its lock."""
        repo = tmp_path / "repo"
        repo.mkdir()
        storage = MagicMock()
        outcome = MagicMock(full_rebuild_required=False)

        monkeypatch.setattr(
            "synaptiq.core.storage.ladybug_backend.open_with_recovery",
            lambda *args, **kwargs: storage,
        )
        monkeypatch.setattr("synaptiq.cli.main._run_analyze_incremental", lambda *a, **k: outcome)

        result = runner.invoke(app, ["analyze", str(repo), "--embeddings", "off"])

        assert result.exit_code == 0, result.output
        storage.close.assert_called_once_with()


class TestAnalyzeJobsFlag:
    """Tests for `analyze --jobs` (W1.4)."""

    def test_analyze_help_mentions_jobs_flag(self) -> None:
        result = runner.invoke(app, ["analyze", "--help"])
        assert result.exit_code == 0
        assert "--jobs" in _plain(result.output)

    def test_analyze_help_documents_precedence(self) -> None:
        """--help must document flag > env vars > profile defaults precedence.

        Rich wraps the help text inside a panel whose `│` border characters
        land mid-sentence at line breaks — strip them before collapsing
        whitespace or the assertion depends on terminal width.
        """
        result = runner.invoke(app, ["analyze", "--help"])
        output = _plain(result.output)
        assert "Precedence: --jobs > env vars > profile defaults." in output

    def test_analyze_rejects_negative_jobs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        result = runner.invoke(app, ["analyze", "--jobs", "-1"])
        assert result.exit_code == 1
        assert "--jobs must be >= 0" in _plain(result.output)

    def test_analyze_jobs_sets_process_wide_override(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """analyze --jobs N calls set_jobs(N) before storage/pipeline creation.

        `analyze` imports `run_pipeline` locally (inside the function body),
        so the spy must patch the source module — a patch on
        `synaptiq.cli.main` would never be seen.
        """
        repo = tmp_path / "repo"
        src = repo / "src"
        src.mkdir(parents=True)
        (src / "main.py").write_text("def main():\n    pass\n", encoding="utf-8")
        monkeypatch.chdir(repo)

        from synaptiq.core.ingestion import pipeline as pipeline_module
        from synaptiq.core.resources import current_limits

        captured: dict = {}
        real_run_pipeline = pipeline_module.run_pipeline

        def _spy_run_pipeline(*args, **kwargs):
            captured["limits"] = current_limits()
            return real_run_pipeline(*args, **kwargs)

        monkeypatch.setattr(pipeline_module, "run_pipeline", _spy_run_pipeline)

        result = runner.invoke(app, ["analyze", "--jobs", "2", "--no-embeddings"])

        assert result.exit_code == 0, result.output
        assert captured["limits"].db_threads == 2
        assert captured["limits"].embed_threads == 2
        assert captured["limits"].pool_workers == 2


class _FakeEmbedModel:
    """Deterministic fastembed stand-in so CLI tests never download ONNX."""

    def embed(self, texts, batch_size: int = 64):
        import hashlib

        import numpy as np

        for text in texts:
            seed = int.from_bytes(hashlib.md5(text.encode()).digest()[:4], "big")
            yield np.random.default_rng(seed).random(384).astype(np.float32)


class TestAnalyzeEmbeddingsFlag:
    """Tests for `analyze --embeddings lazy|sync|off` (W4.1)."""

    @staticmethod
    def _tiny_repo(repo: Path) -> None:
        src = repo / "src"
        src.mkdir(parents=True)
        (src / "main.py").write_text(
            "def main():\n    return helper()\n\n\ndef helper():\n    return 42\n",
            encoding="utf-8",
        )

    def test_help_lists_embeddings_modes(self) -> None:
        result = runner.invoke(app, ["analyze", "--help"])
        output = _plain(result.output)
        assert "--embeddings" in output
        assert "lazy" in output and "sync" in output and "off" in output

    def test_lazy_is_default_and_spawns_worker(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo = tmp_path / "repo"
        self._tiny_repo(repo)
        monkeypatch.chdir(repo)

        spawned: dict = {}
        monkeypatch.setattr(
            "synaptiq.core.embeddings.lazy_worker.spawn_lazy_worker",
            lambda rp: spawned.setdefault("repo", rp) or 9999,
        )

        result = runner.invoke(app, ["analyze"])  # no --embeddings → lazy
        assert result.exit_code == 0, result.output
        assert "Index ready" in _plain(result.output)
        assert "in the background" in _plain(result.output)
        assert spawned["repo"] == repo.resolve()

    def test_off_skips_embeddings_and_worker(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo = tmp_path / "repo"
        self._tiny_repo(repo)
        monkeypatch.chdir(repo)

        calls = {"n": 0}
        monkeypatch.setattr(
            "synaptiq.core.embeddings.lazy_worker.spawn_lazy_worker",
            lambda rp: calls.__setitem__("n", calls["n"] + 1),
        )

        result = runner.invoke(app, ["analyze", ".", "--embeddings", "off"])
        assert result.exit_code == 0, result.output
        assert "Indexing complete" in _plain(result.output)
        assert "in the background" not in _plain(result.output)
        assert calls["n"] == 0
        meta = json.loads((repo / ".synaptiq" / "meta.json").read_text())
        assert meta["stats"]["embeddings"] == 0

    def test_sync_embeds_inline_without_worker(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo = tmp_path / "repo"
        self._tiny_repo(repo)
        monkeypatch.chdir(repo)

        monkeypatch.setattr(
            "synaptiq.core.embeddings.embedder._get_model",
            lambda *a, **k: _FakeEmbedModel(),
        )
        calls = {"n": 0}
        monkeypatch.setattr(
            "synaptiq.core.embeddings.lazy_worker.spawn_lazy_worker",
            lambda rp: calls.__setitem__("n", calls["n"] + 1),
        )

        result = runner.invoke(app, ["analyze", ".", "--embeddings", "sync"])
        assert result.exit_code == 0, result.output
        assert "Indexing complete" in _plain(result.output)
        assert calls["n"] == 0  # sync never spawns a background worker
        meta = json.loads((repo / ".synaptiq" / "meta.json").read_text())
        assert meta["stats"]["embeddings"] > 0  # vectors stored inline

    def test_no_embeddings_alias_warns_and_skips(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo = tmp_path / "repo"
        self._tiny_repo(repo)
        monkeypatch.chdir(repo)

        calls = {"n": 0}
        monkeypatch.setattr(
            "synaptiq.core.embeddings.lazy_worker.spawn_lazy_worker",
            lambda rp: calls.__setitem__("n", calls["n"] + 1),
        )

        result = runner.invoke(app, ["analyze", ".", "--no-embeddings"])
        assert result.exit_code == 0, result.output
        assert "deprecated" in _plain(result.output)
        assert calls["n"] == 0  # behaves like off
        meta = json.loads((repo / ".synaptiq" / "meta.json").read_text())
        assert meta["stats"]["embeddings"] == 0


class _FakeStaticModel:
    """Deterministic model2vec.StaticModel stand-in for CLI tests.

    Unlike fastembed's streaming-generator `.embed()`, model2vec's
    `.encode()` returns the whole batch as one array — see
    embedder._encode_batches, which dispatches on this shape difference.
    """

    def encode(self, texts, batch_size: int = 64, use_multiprocessing: bool = True):
        import hashlib

        import numpy as np

        return np.array(
            [
                np.random.default_rng(int.from_bytes(hashlib.md5(t.encode()).digest()[:4], "big"))
                .random(256)
                .astype(np.float32)
                for t in texts
            ]
        )


class TestAnalyzeEmbeddingModelFlag:
    """Tests for `analyze --embedding-model quality|fast` (W4.4)."""

    @staticmethod
    def _tiny_repo(repo: Path) -> None:
        src = repo / "src"
        src.mkdir(parents=True)
        (src / "main.py").write_text(
            "def main():\n    return helper()\n\n\ndef helper():\n    return 42\n",
            encoding="utf-8",
        )

    def test_help_lists_embedding_model_choices(self) -> None:
        result = runner.invoke(app, ["analyze", "--help"])
        output = _plain(result.output)
        assert "--embedding-model" in output
        assert "quality" in output and "fast" in output

    def test_default_tier_is_quality(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        repo = tmp_path / "repo"
        self._tiny_repo(repo)
        monkeypatch.chdir(repo)
        monkeypatch.setattr(
            "synaptiq.core.embeddings.embedder._get_model", lambda *a, **k: _FakeEmbedModel()
        )

        result = runner.invoke(app, ["analyze", ".", "--embeddings", "sync"])

        assert result.exit_code == 0, result.output
        meta = json.loads((repo / ".synaptiq" / "meta.json").read_text())
        assert meta["stats"]["embedding_model"] == "quality"

    def test_fast_tier_persisted_and_stores_256dim_vectors(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The encode itself uses _FakeStaticModel, but analyze's eager
        # ensure_tier_available() does a real find_spec("model2vec") that a
        # monkeypatch can't satisfy — skip in environments without the extra.
        pytest.importorskip("model2vec")
        repo = tmp_path / "repo"
        self._tiny_repo(repo)
        monkeypatch.chdir(repo)
        monkeypatch.setattr(
            "synaptiq.core.embeddings.embedder._get_model", lambda *a, **k: _FakeStaticModel()
        )

        result = runner.invoke(
            app, ["analyze", ".", "--embeddings", "sync", "--embedding-model", "fast"]
        )

        assert result.exit_code == 0, result.output
        meta = json.loads((repo / ".synaptiq" / "meta.json").read_text())
        assert meta["stats"]["embedding_model"] == "fast"
        assert meta["stats"]["embeddings"] > 0

        from synaptiq.core.storage.ladybug_backend import LadybugBackend

        storage = LadybugBackend()
        storage.initialize(repo / ".synaptiq" / "kuzu", read_only=True)
        try:
            stored = storage.load_embeddings()
            assert stored
            assert len(next(iter(stored.values()))[1]) == 256
        finally:
            storage.close()

    def test_missing_dependency_fails_fast_before_indexing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """model2vec "not installed" (simulated) — analyze must fail with a
        clear, actionable error BEFORE running the pipeline at all, not
        after minutes of indexing."""
        import sys

        repo = tmp_path / "repo"
        self._tiny_repo(repo)
        monkeypatch.chdir(repo)
        monkeypatch.setitem(sys.modules, "model2vec", None)

        result = runner.invoke(
            app, ["analyze", ".", "--embeddings", "sync", "--embedding-model", "fast"]
        )

        assert result.exit_code == 1
        # The exact bracketed install hint, not just a loose substring: Rich
        # console markup parses an unescaped "[fast-embeddings]" as a style
        # tag and silently drops it, so this specific assertion catches that
        # regression class (it did, once, during development of this flag).
        assert "synaptiq[fast-embeddings]" in _plain(result.output)
        # Failed before any indexing started — no .synaptiq directory at all.
        assert not (repo / ".synaptiq").exists()

    def test_off_mode_skips_missing_dependency_check(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """--embeddings off never encodes anything, so a missing fast-tier
        dependency must not block indexing even with --embedding-model fast."""
        import sys

        repo = tmp_path / "repo"
        self._tiny_repo(repo)
        monkeypatch.chdir(repo)
        monkeypatch.setitem(sys.modules, "model2vec", None)

        result = runner.invoke(
            app, ["analyze", ".", "--embeddings", "off", "--embedding-model", "fast"]
        )

        assert result.exit_code == 0, result.output
        meta = json.loads((repo / ".synaptiq" / "meta.json").read_text())
        assert meta["stats"]["embeddings"] == 0

    def test_tier_switch_forces_full_reencode_sync_mode(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A repo indexed with "quality" then re-analyzed with "fast" must
        re-encode every symbol fresh rather than reusing the
        differently-sized old vectors (embedder._partition_texts' tier-
        salted text_sha)."""
        repo = tmp_path / "repo"
        self._tiny_repo(repo)
        monkeypatch.chdir(repo)

        def _dispatch(tier_name):
            return _FakeEmbedModel() if tier_name == "quality" else _FakeStaticModel()

        monkeypatch.setattr("synaptiq.core.embeddings.embedder._get_model", _dispatch)

        first = runner.invoke(app, ["analyze", ".", "--embeddings", "sync"])
        assert first.exit_code == 0, first.output
        meta_after_first = json.loads((repo / ".synaptiq" / "meta.json").read_text())
        assert meta_after_first["stats"]["embedding_model"] == "quality"
        quality_count = meta_after_first["stats"]["embeddings"]
        assert quality_count > 0

        second = runner.invoke(
            app, ["analyze", ".", "--embeddings", "sync", "--embedding-model", "fast"]
        )
        assert second.exit_code == 0, second.output
        meta_after_second = json.loads((repo / ".synaptiq" / "meta.json").read_text())
        assert meta_after_second["stats"]["embedding_model"] == "fast"
        # Every symbol was re-encoded fresh (same total count as before) —
        # a partial/leftover reuse from the old tier would have either
        # errored (mixed FLOAT[dim] widths in one COPY) or under-counted.
        assert meta_after_second["stats"]["embeddings"] == quality_count

        from synaptiq.core.storage.ladybug_backend import LadybugBackend

        storage = LadybugBackend()
        storage.initialize(repo / ".synaptiq" / "kuzu", read_only=True)
        try:
            stored = storage.load_embeddings()
            assert len(next(iter(stored.values()))[1]) == 256
        finally:
            storage.close()

    def test_tier_switch_in_lazy_mode_shows_zero_reuse(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Lazy mode's console output explicitly distinguishes "N reused"
        from "encoding N" — a tier switch must show the latter (nothing
        reused), matching partition_embeddings returning zero reused."""
        repo = tmp_path / "repo"
        self._tiny_repo(repo)
        monkeypatch.chdir(repo)

        def _dispatch(tier_name):
            return _FakeEmbedModel() if tier_name == "quality" else _FakeStaticModel()

        monkeypatch.setattr("synaptiq.core.embeddings.embedder._get_model", _dispatch)

        first = runner.invoke(app, ["analyze", ".", "--embeddings", "sync"])
        assert first.exit_code == 0, first.output

        spawned: dict = {}
        monkeypatch.setattr(
            "synaptiq.core.embeddings.lazy_worker.spawn_lazy_worker",
            lambda rp: spawned.setdefault("called", True) or 9999,
        )

        second = runner.invoke(
            app, ["analyze", ".", "--embeddings", "lazy", "--embedding-model", "fast"]
        )

        assert second.exit_code == 0, second.output
        assert "reused" not in second.output.lower()
        assert "in the background" in second.output
        assert spawned.get("called") is True


class TestAnalyzeLazyReuse:
    """`analyze --embeddings lazy` reuses vectors across rebuilds (W4.1b).

    Uses the deterministic `_FakeEmbedModel` (no ONNX, no subprocess) so these
    stay fast and race-free — the real detached-worker path is covered
    end-to-end in tests/e2e/test_lazy_embeddings.py.
    """

    @staticmethod
    def _repo_with_two_files(repo: Path) -> None:
        src = repo / "src"
        src.mkdir(parents=True)
        (src / "main.py").write_text(
            "def main():\n    return helper()\n\n\ndef helper():\n    return 42\n",
            encoding="utf-8",
        )
        (src / "util.py").write_text(
            "def format_name(name):\n    return name.strip().title()\n",
            encoding="utf-8",
        )

    @staticmethod
    def _seed_with_sync_analyze(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Populate a full embedding table quickly via the fake model — no
        ONNX, no lazy worker involved."""
        monkeypatch.setattr(
            "synaptiq.core.embeddings.embedder._get_model",
            lambda *a, **k: _FakeEmbedModel(),
        )
        result = runner.invoke(app, ["analyze", str(repo), "--embeddings", "sync"])
        assert result.exit_code == 0, result.output

    def test_unchanged_repo_reuses_everything_and_skips_worker(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from synaptiq.core.storage.ladybug_backend import LadybugBackend

        repo = tmp_path / "repo"
        self._repo_with_two_files(repo)
        self._seed_with_sync_analyze(repo, monkeypatch)

        before = LadybugBackend()
        before.initialize(repo / ".synaptiq" / "kuzu", read_only=True)
        try:
            stored_before = before.load_embeddings()
        finally:
            before.close()
        assert stored_before  # sanity: the sync run actually stored vectors

        monkeypatch.chdir(repo)
        spawned = {"n": 0}
        monkeypatch.setattr(
            "synaptiq.core.embeddings.lazy_worker.spawn_lazy_worker",
            lambda rp: spawned.__setitem__("n", spawned["n"] + 1),
        )

        result = runner.invoke(app, ["analyze"])  # lazy is the default, repo unchanged
        assert result.exit_code == 0, result.output
        assert "Index ready" in _plain(result.output)
        assert "vectors reused" in _plain(result.output)
        assert "in the background" not in _plain(result.output)  # nothing pending
        assert spawned["n"] == 0  # zero-change analyze must not spawn a no-op worker

        after = LadybugBackend()
        after.initialize(repo / ".synaptiq" / "kuzu", read_only=True)
        try:
            stored_after = after.load_embeddings()
        finally:
            after.close()
        assert len(stored_after) == len(stored_before)

        meta = json.loads((repo / ".synaptiq" / "meta.json").read_text())
        assert meta["stats"]["embeddings"] == len(stored_before)

    def test_partial_change_stores_reused_synchronously_before_spawning_worker(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from synaptiq.core.storage.ladybug_backend import LadybugBackend

        repo = tmp_path / "repo"
        self._repo_with_two_files(repo)
        self._seed_with_sync_analyze(repo, monkeypatch)

        before = LadybugBackend()
        before.initialize(repo / ".synaptiq" / "kuzu", read_only=True)
        try:
            total_before = len(before.load_embeddings())
        finally:
            before.close()

        # Touch ONE file: append a brand-new, self-contained function. Its own
        # text is new (no previous entry -> pending) and it changes util.py's
        # FILE node `defines:` text -> that FILE node also goes pending.
        # Nothing calls or is called by it, so every other symbol's generated
        # text — and therefore its text_sha — is untouched: exactly 2 of the
        # (total_before + 1) embeddable nodes should end up pending.
        (repo / "src" / "util.py").write_text(
            "def format_name(name):\n    return name.strip().title()\n\n\n"
            "def extra():\n    return 1\n",
            encoding="utf-8",
        )
        monkeypatch.chdir(repo)

        call_order: list[str] = []
        original_store = LadybugBackend.store_embeddings

        def _spy_store(self, embeddings):
            call_order.append(f"store:{len(embeddings)}")
            return original_store(self, embeddings)

        monkeypatch.setattr(LadybugBackend, "store_embeddings", _spy_store)

        spawned: dict = {}

        def _spy_spawn(rp):
            call_order.append("spawn")
            spawned["repo"] = rp
            return 4242

        monkeypatch.setattr("synaptiq.core.embeddings.lazy_worker.spawn_lazy_worker", _spy_spawn)

        result = runner.invoke(app, ["analyze"])  # lazy is the default
        assert result.exit_code == 0, result.output
        assert "Index ready" in _plain(result.output)
        assert "vectors reused" in _plain(result.output)
        assert "in the background" in _plain(result.output)
        assert spawned.get("repo") == repo.resolve()

        # Reused vectors are stored synchronously, BEFORE the worker spawns.
        assert call_order == [f"store:{total_before - 1}", "spawn"]

        # The worker never actually ran (spawn is mocked to a no-op), so the
        # DB must hold EXACTLY the reused set right now — strictly less than
        # the full node count, proving the store above was partial, not full.
        after = LadybugBackend()
        after.initialize(repo / ".synaptiq" / "kuzu", read_only=True)
        try:
            stored_after = after.load_embeddings()
        finally:
            after.close()
        assert len(stored_after) == total_before - 1

    # -----------------------------------------------------------------
    # 2.0.4 (BUG 2): inline embed-store paths stamp embeddings_state.json
    # themselves — only the lazy worker used to, so a stale sentinel from an
    # earlier lazy run could survive a later successful inline embed.
    # -----------------------------------------------------------------

    def test_sync_analyze_clears_stale_deferred_sentinel(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Empirical repro (field-verified): a prior lazy worker run left
        `deferred` on disk with a dead pid; a later `analyze --embeddings
        sync` must overwrite it with an honest `complete`, not leave the
        stale sentinel byte-identical."""
        repo = tmp_path / "repo"
        self._repo_with_two_files(repo)
        self._seed_with_sync_analyze(repo, monkeypatch)

        state_path = repo / ".synaptiq" / "embeddings_state.json"
        state_path.write_text(
            json.dumps(
                {
                    "state": "deferred",
                    "detail": "index locked; re-run `synaptiq analyze` to encode",
                    "total": 999,
                    "pid": 99999999,
                    "updated_at": "2020-01-01T00:00:00+00:00",
                }
            ),
            encoding="utf-8",
        )

        monkeypatch.chdir(repo)
        result = runner.invoke(app, ["analyze", "--embeddings", "sync"])
        assert result.exit_code == 0, result.output

        state = json.loads(state_path.read_text())
        assert state["state"] == "complete"
        assert state["total"] == state["done"] > 0

    def test_unchanged_repo_lazy_reuse_stamps_state_complete(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """BUG 2: the lazy path's 'everything reused, no worker spawned'
        branch must stamp its own `complete` sentinel — nothing else will,
        since no worker ever runs on this path."""
        repo = tmp_path / "repo"
        self._repo_with_two_files(repo)
        self._seed_with_sync_analyze(repo, monkeypatch)

        # Simulate a stale sentinel left by an unrelated earlier lazy attempt.
        state_path = repo / ".synaptiq" / "embeddings_state.json"
        state_path.write_text(
            json.dumps({"state": "deferred", "detail": "x", "total": 999}), encoding="utf-8"
        )

        monkeypatch.chdir(repo)
        spawned = {"n": 0}
        monkeypatch.setattr(
            "synaptiq.core.embeddings.lazy_worker.spawn_lazy_worker",
            lambda rp: spawned.__setitem__("n", spawned["n"] + 1),
        )

        result = runner.invoke(app, ["analyze"])  # lazy default, repo unchanged -> all reused
        assert result.exit_code == 0, result.output
        assert spawned["n"] == 0  # nothing pending, so still no worker spawn

        state = json.loads(state_path.read_text())
        assert state["state"] == "complete"


class TestStatus:
    """Tests for the status command."""

    def test_status_no_index(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Status should error when no .synaptiq directory exists."""
        monkeypatch.chdir(tmp_path)
        result = runner.invoke(app, ["status"])
        assert result.exit_code == 1
        assert "No index found" in _plain(result.output)

    def test_status_with_index(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Status should display stats from meta.json."""
        monkeypatch.chdir(tmp_path)
        data_dir = tmp_path / ".synaptiq"
        data_dir.mkdir()
        meta = {
            "version": "0.1.0",
            "stats": {
                "files": 10,
                "symbols": 42,
                "relationships": 100,
                "clusters": 3,
                "flows": 0,
                "dead_code": 5,
                "coupled_pairs": 0,
            },
            "last_indexed_at": "2025-01-15T10:00:00+00:00",
        }
        (data_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

        result = runner.invoke(app, ["status"])
        assert result.exit_code == 0
        assert "Index status for" in _plain(result.output)
        assert "0.1.0" in _plain(result.output)
        assert "10" in _plain(result.output)  # files
        assert "42" in _plain(result.output)  # symbols
        assert "100" in _plain(result.output)  # relationships

    def test_status_values_share_one_column(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        data_dir = tmp_path / ".synaptiq"
        data_dir.mkdir()
        meta = {
            "version": "0.1.0",
            "stats": {"files": 10, "symbols": 42, "relationships": 100, "clusters": 3,
                      "flows": 2, "dead_code": 5, "coupled_pairs": 1},
            "last_indexed_at": "2025-01-15T10:00:00+00:00",
        }
        (data_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        result = runner.invoke(app, ["status"])
        assert result.exit_code == 0, result.output
        rows = [ln for ln in result.output.splitlines() if re.match(r"  [A-Z][\w ]*:", ln)]
        assert len(rows) >= 8, result.output
        columns = {ln: len(ln) - len(ln.split(":", 1)[1].lstrip()) for ln in rows}
        assert len(set(columns.values())) == 1, columns

    @staticmethod
    def _write_index(tmp_path: Path, state: dict | None, *, embeddings: int = 0) -> Path:
        data_dir = tmp_path / ".synaptiq"
        data_dir.mkdir(exist_ok=True)
        meta = {
            "version": "1.0.0",
            "stats": {"files": 1, "symbols": 2, "relationships": 3, "embeddings": embeddings},
            "last_indexed_at": "2026-07-12T10:00:00+00:00",
        }
        (data_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        if state is not None:
            (data_dir / "embeddings_state.json").write_text(json.dumps(state), encoding="utf-8")
        return data_dir

    def test_status_shows_encoding_progress(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        # A live pid (this test process itself) — a real state file always has
        # one (write_state defaults it to os.getpid()); see the reconciliation
        # tests below for the dead-pid "stalled" case this would otherwise hit.
        self._write_index(
            tmp_path, {"state": "encoding", "done": 12431, "total": 26203, "pid": os.getpid()}
        )
        result = runner.invoke(app, ["status"])
        assert result.exit_code == 0
        assert "encoding 12,431/26,203" in _plain(result.output)

    def test_status_shows_complete(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.chdir(tmp_path)
        self._write_index(tmp_path, {"state": "complete", "done": 42, "total": 42}, embeddings=42)
        result = runner.invoke(app, ["status"])
        assert "42 (complete)" in _plain(result.output)

    def test_status_shows_failed(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.chdir(tmp_path)
        self._write_index(tmp_path, {"state": "failed", "error": "model offline"})
        result = runner.invoke(app, ["status"])
        assert "failed" in _plain(result.output)
        assert "model offline" in _plain(result.output)

    def test_status_shows_failed_error_with_brackets_intact(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A worker failure whose message contains a literal bracketed
        substring (e.g. the fast tier's missing-dependency install hint,
        W4.4) must render in full — unescaped, Rich console markup parses
        "[fast-embeddings]" as a style tag and silently drops it."""
        monkeypatch.chdir(tmp_path)
        self._write_index(
            tmp_path,
            {
                "state": "failed",
                "error": "The 'fast' embedding tier requires the 'model2vec' package, "
                "which is not installed. Install it with: pip install "
                "'synaptiq[fast-embeddings]'.",
            },
        )
        result = runner.invoke(app, ["status"])
        assert "synaptiq[fast-embeddings]" in _plain(result.output)

    def test_status_shows_deferred(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.chdir(tmp_path)
        self._write_index(tmp_path, {"state": "deferred", "detail": "index locked"})
        result = runner.invoke(app, ["status"])
        assert "deferred" in _plain(result.output)

    def test_status_falls_back_to_meta_count(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """With no state file, the stored embedding count is shown."""
        monkeypatch.chdir(tmp_path)
        self._write_index(tmp_path, None, embeddings=17)
        result = runner.invoke(app, ["status"])
        assert "Embeddings:" in _plain(result.output)
        assert "17" in _plain(result.output)

    # -----------------------------------------------------------------
    # 2.0.4 (BUG 1): reconciliation against meta.json ground truth —
    # field-verified: a dead worker's stale sentinel must never outrank a
    # meta.json that has already caught up to what it was waiting for.
    # -----------------------------------------------------------------

    def test_status_reconciles_stale_deferred_when_meta_caught_up(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Empirical repro: state says `deferred` (dead pid, hours-old
        updated_at) while meta.stats.embeddings == state.total — every
        vector is actually present. Status must say complete, not lie."""
        monkeypatch.chdir(tmp_path)
        data_dir = self._write_index(
            tmp_path,
            {
                "state": "deferred",
                "detail": "index locked; re-run `synaptiq analyze` to encode",
                "total": 42,
                "pid": 99999999,
                "updated_at": "2020-01-01T00:00:00+00:00",
            },
            embeddings=42,
        )
        result = runner.invoke(app, ["status"])
        assert result.exit_code == 0
        output = _plain(result.output)
        assert "42 (complete)" in output
        assert "deferred" not in output.lower()

        # CLI-only self-heal: the stale sentinel is rewritten on disk too, so
        # a later call (or the read-only MCP freshness reader) sees complete
        # directly without needing to reconcile again.
        state = json.loads((data_dir / "embeddings_state.json").read_text())
        assert state["state"] == "complete"

    def test_status_reconciles_stale_failed_when_meta_caught_up(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        self._write_index(
            tmp_path,
            {"state": "failed", "error": "onnx exploded", "total": 10},
            embeddings=10,
        )
        result = runner.invoke(app, ["status"])
        output = _plain(result.output)
        assert "10 (complete)" in output
        assert "onnx exploded" not in output

    def test_status_reports_stalled_when_encoding_pid_dead_and_meta_short(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A dead worker frozen mid-encode must not show a progress line
        that can never move again."""
        monkeypatch.chdir(tmp_path)
        self._write_index(
            tmp_path,
            {"state": "encoding", "done": 10, "total": 100, "pid": 99999999},
            embeddings=10,
        )
        result = runner.invoke(app, ["status"])
        output = _plain(result.output)
        assert "stalled" in output
        assert "encoding 10/100" not in output

    def test_status_encoding_with_live_pid_and_short_meta_is_unchanged(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A worker genuinely still running must never be second-guessed —
        unchanged behaviour even though meta hasn't caught up yet."""
        monkeypatch.chdir(tmp_path)
        self._write_index(
            tmp_path,
            {"state": "encoding", "done": 10, "total": 100, "pid": os.getpid()},
            embeddings=10,
        )
        result = runner.invoke(app, ["status"])
        output = _plain(result.output)
        assert "encoding 10/100" in output
        assert "stalled" not in output.lower()


class TestListRepos:
    """Tests for the list command."""

    def test_list_calls_handle_list_repos(self) -> None:
        """List should call handle_list_repos and print the result."""
        with patch(
            "synaptiq.mcp.tools.handle_list_repos",
            return_value="Indexed repositories (1):\n\n  1. my-project",
        ):
            result = runner.invoke(app, ["list"])
        assert result.exit_code == 0
        assert "my-project" in _plain(result.output)

    def test_list_prints_brackets_verbatim(self) -> None:
        answer = "Indexed repositories (1):\n\n  1. [bold]proj[/bold] [/red] list[int]"
        with patch("synaptiq.mcp.tools.handle_list_repos", return_value=answer):
            result = runner.invoke(app, ["list"])
        assert result.exit_code == 0, result.output
        assert answer in result.output

    def test_list_no_repos(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """List should show 'no repos' message when none are indexed."""
        monkeypatch.chdir(tmp_path)
        # Patch the global registry to a non-existent dir so the fallback also fails
        result = runner.invoke(app, ["list"])
        assert result.exit_code == 0
        # handle_list_repos returns "No indexed repositories found." when nothing found
        assert (
            "No indexed repositories found" in _plain(result.output)
            or "repositories" in _plain(result.output).lower()
        )


class TestClean:
    """Tests for the clean command."""

    def test_clean_no_index(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Clean should error when no .synaptiq directory exists."""
        monkeypatch.chdir(tmp_path)
        result = runner.invoke(app, ["clean", "--force"])
        assert result.exit_code == 1
        assert "No index found" in _plain(result.output)

    def test_clean_with_force(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Clean with --force should delete .synaptiq without confirmation."""
        monkeypatch.chdir(tmp_path)
        data_dir = tmp_path / ".synaptiq"
        data_dir.mkdir()
        (data_dir / "meta.json").write_text("{}", encoding="utf-8")

        result = runner.invoke(app, ["clean", "--force"])
        assert result.exit_code == 0
        assert "Deleted" in _plain(result.output)
        assert not data_dir.exists()

    def test_clean_aborted(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Clean should abort when user says no."""
        monkeypatch.chdir(tmp_path)
        data_dir = tmp_path / ".synaptiq"
        data_dir.mkdir()
        (data_dir / "meta.json").write_text("{}", encoding="utf-8")

        runner.invoke(app, ["clean"], input="n\n")
        assert data_dir.exists()  # Not deleted


class TestQuery:
    """Tests for the query command."""

    def test_query_no_index(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Query should error when no .synaptiq/kuzu directory exists."""
        monkeypatch.chdir(tmp_path)
        result = runner.invoke(app, ["query", "find classes"])
        assert result.exit_code == 1
        assert "No index found" in _plain(result.output)

    def test_query_contains_native_wal_crash_and_requests_rebuild(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A corrupt WAL produces an actionable exit, not process code 139."""
        monkeypatch.chdir(tmp_path)
        data_dir = tmp_path / ".synaptiq"
        data_dir.mkdir()
        db = data_dir / "kuzu"
        db.write_bytes(b"checkpoint")
        (data_dir / "kuzu.wal").write_bytes(b"corrupt wal")
        (data_dir / "meta.json").write_text("{}", encoding="utf-8")

        probe_result = MagicMock(returncode=-signal.SIGSEGV, stdout="", stderr="")
        monkeypatch.setattr(
            "synaptiq.core.storage.ladybug_backend.subprocess.run",
            lambda *args, **kwargs: probe_result,
        )

        result = runner.invoke(app, ["query", "find classes"])

        assert result.exit_code == 1
        assert "Run 'synaptiq analyze' to rebuild it" in _plain(result.output)
        assert not db.exists()
        assert not (data_dir / "meta.json").exists()

    def test_query_with_storage(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Query should call handle_query with loaded storage."""
        monkeypatch.chdir(tmp_path)
        mock_storage = MagicMock()
        with patch("synaptiq.cli.main._load_storage", return_value=mock_storage):
            with patch(
                "synaptiq.mcp.server.handle_query",
                return_value="1. MyClass (Class) -- src/main.py",
            ):
                result = runner.invoke(app, ["query", "find classes"])
        assert result.exit_code == 0
        assert "MyClass" in _plain(result.output)


class TestContext:
    """Tests for the context command."""

    def test_context_no_index(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Context should error when no .synaptiq/kuzu directory exists."""
        monkeypatch.chdir(tmp_path)
        result = runner.invoke(app, ["context", "MyClass"])
        assert result.exit_code == 1
        assert "No index found" in _plain(result.output)

    def test_context_with_storage(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Context should call handle_context with loaded storage."""
        monkeypatch.chdir(tmp_path)
        mock_storage = MagicMock()
        with patch("synaptiq.cli.main._load_storage", return_value=mock_storage):
            with patch(
                "synaptiq.mcp.server.handle_context",
                return_value="Symbol: MyClass (Class)\nFile: src/main.py:1-50",
            ):
                result = runner.invoke(app, ["context", "MyClass"])
        assert result.exit_code == 0
        assert "MyClass" in _plain(result.output)


class TestImpact:
    """Tests for the impact command."""

    def test_impact_no_index(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Impact should error when no .synaptiq/kuzu directory exists."""
        monkeypatch.chdir(tmp_path)
        result = runner.invoke(app, ["impact", "MyClass.method"])
        assert result.exit_code == 1
        assert "No index found" in _plain(result.output)

    def test_impact_with_storage(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Impact should call handle_impact with loaded storage and depth."""
        monkeypatch.chdir(tmp_path)
        mock_storage = MagicMock()
        with patch("synaptiq.cli.main._load_storage", return_value=mock_storage):
            with patch(
                "synaptiq.mcp.server.handle_impact",
                return_value="Impact analysis for: MyClass.method",
            ):
                result = runner.invoke(app, ["impact", "MyClass.method", "--depth", "5"])
        assert result.exit_code == 0
        assert "Impact analysis" in _plain(result.output)

    def test_impact_default_depth(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Impact without --depth should use default depth of 3."""
        monkeypatch.chdir(tmp_path)
        mock_storage = MagicMock()
        with patch("synaptiq.cli.main._load_storage", return_value=mock_storage):
            with patch(
                "synaptiq.mcp.server.handle_impact",
                return_value="Impact analysis for: foo",
            ):
                result = runner.invoke(app, ["impact", "foo"])
        assert result.exit_code == 0

    def test_impact_min_confidence_and_heuristic_tag(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """--min-confidence reaches the handler and "[heuristic]" survives Rich."""
        monkeypatch.chdir(tmp_path)
        mock_storage = MagicMock()
        with patch("synaptiq.cli.main._load_storage", return_value=mock_storage):
            with patch(
                "synaptiq.mcp.server.handle_impact",
                return_value="  1. fuzzy (Function)  (confidence: 0.50, via call) [heuristic]",
            ) as handler:
                result = runner.invoke(app, ["impact", "foo", "--min-confidence", "0.6"])
        assert result.exit_code == 0
        assert handler.call_args.kwargs["min_confidence"] == pytest.approx(0.6)
        assert "[heuristic]" in _plain(result.output)


class TestDeadCode:
    """Tests for the dead-code command."""

    def test_dead_code_no_index(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Dead-code should error when no .synaptiq/kuzu directory exists."""
        monkeypatch.chdir(tmp_path)
        result = runner.invoke(app, ["dead-code"])
        assert result.exit_code == 1
        assert "No index found" in _plain(result.output)

    def test_dead_code_with_storage(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Dead-code should call handle_dead_code with loaded storage."""
        monkeypatch.chdir(tmp_path)
        mock_storage = MagicMock()
        with patch("synaptiq.cli.main._load_storage", return_value=mock_storage):
            with patch(
                "synaptiq.mcp.server.handle_dead_code",
                return_value="No dead code detected.",
            ):
                result = runner.invoke(app, ["dead-code"])
        assert result.exit_code == 0
        assert "No dead code detected" in _plain(result.output)


class TestCypher:
    """Tests for the cypher command."""

    def test_cypher_no_index(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Cypher should error when no .synaptiq/kuzu directory exists."""
        monkeypatch.chdir(tmp_path)
        result = runner.invoke(app, ["cypher", "MATCH (n) RETURN n"])
        assert result.exit_code == 1
        assert "No index found" in _plain(result.output)

    def test_cypher_with_storage(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Cypher should call handle_cypher with loaded storage."""
        monkeypatch.chdir(tmp_path)
        mock_storage = MagicMock()
        with patch("synaptiq.cli.main._load_storage", return_value=mock_storage):
            with patch(
                "synaptiq.mcp.server.handle_cypher",
                return_value="Results (3 rows):\n\n  1. foo",
            ):
                result = runner.invoke(app, ["cypher", "MATCH (n) RETURN n"])
        assert result.exit_code == 0
        assert "Results" in _plain(result.output)


# (argv, handler patched in synaptiq.mcp.server) for each read command.
_READ_COMMANDS = [
    (["query", "find classes"], "handle_query"),
    (["context", "MyClass"], "handle_context"),
    (["impact", "MyClass"], "handle_impact"),
    (["dead-code"], "handle_dead_code"),
    (["cypher", "MATCH (n) RETURN n"], "handle_cypher"),
]
_READ_IDS = [argv[0] for argv, _ in _READ_COMMANDS]
_TRAILER_RE = re.compile(r"^\[index: \d+s old\]$")


def _write_fresh_meta(repo: Path) -> None:
    from datetime import datetime, timezone

    data_dir = repo / ".synaptiq"
    data_dir.mkdir(exist_ok=True)
    meta = {"last_indexed_at": datetime.now(timezone.utc).isoformat()}
    (data_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")


def _last_line(output: str) -> str:
    return [line for line in output.splitlines() if line.strip()][-1].strip()


class TestReadCommandOutput:
    """Read commands print the tool answer verbatim, freshness line included."""

    @pytest.mark.parametrize(("argv", "handler"), _READ_COMMANDS, ids=_READ_IDS)
    def test_read_commands_print_freshness_trailer(
        self, argv: list[str], handler: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("SYNAPTIQ_MCP_FRESHNESS", raising=False)
        _write_fresh_meta(tmp_path)
        with patch("synaptiq.cli.main._load_storage", return_value=MagicMock()):
            with patch(f"synaptiq.mcp.server.{handler}", return_value="Answer body."):
                result = runner.invoke(app, argv)
        assert result.exit_code == 0, result.output
        assert "Answer body." in result.output
        assert _TRAILER_RE.match(_last_line(result.output)), result.output

    @pytest.mark.parametrize(
        ("argv", "handler"),
        [
            *_READ_COMMANDS,
            (["rules", "impact", "br:x"], "handle_record_impact"),
            (["rules", "unclassified"], "handle_records_unclassified"),
        ],
        ids=[*_READ_IDS, "rules-impact", "rules-unclassified"],
    )
    def test_read_command_never_wraps_long_lines(
        self, argv: list[str], handler: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("COLUMNS", "40")
        answer = "def resolve_call(" + ", ".join(f"arg{i}" for i in range(30)) + ")"
        with patch("synaptiq.cli.main._load_storage", return_value=MagicMock()):
            with patch(f"synaptiq.mcp.server.{handler}", return_value=answer):
                result = runner.invoke(app, argv)
        assert result.exit_code == 0, result.output
        assert answer in result.output.splitlines()

    def test_list_never_wraps_long_lines(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("COLUMNS", "40")
        answer = "repo " + "/very/long/path" * 10
        with patch("synaptiq.mcp.tools.handle_list_repos", return_value=answer):
            result = runner.invoke(app, ["list"])
        assert result.exit_code == 0, result.output
        assert answer in result.output.splitlines()

    @pytest.mark.parametrize(("argv", "handler"), _READ_COMMANDS, ids=_READ_IDS)
    def test_read_command_prints_brackets_verbatim(
        self, argv: list[str], handler: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        answer = "def f(x: list[int]) -> [bold]str[/bold] [/red]"
        with patch("synaptiq.cli.main._load_storage", return_value=MagicMock()):
            with patch(f"synaptiq.mcp.server.{handler}", return_value=answer):
                result = runner.invoke(app, argv)
        assert result.exit_code == 0, result.output
        assert answer in result.output

    @pytest.mark.parametrize(("argv", "handler"), _READ_COMMANDS, ids=_READ_IDS)
    def test_read_command_omits_trailer_when_freshness_disabled(
        self, argv: list[str], handler: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("SYNAPTIQ_MCP_FRESHNESS", "0")
        _write_fresh_meta(tmp_path)
        with patch("synaptiq.cli.main._load_storage", return_value=MagicMock()):
            with patch(f"synaptiq.mcp.server.{handler}", return_value="Answer body."):
                result = runner.invoke(app, argv)
        assert result.exit_code == 0, result.output
        assert "[index:" not in result.output
        assert _last_line(result.output) == "Answer body."

    @pytest.mark.parametrize(("argv", "handler"), _READ_COMMANDS, ids=_READ_IDS)
    def test_read_command_prints_trailer_from_server_socket(
        self, argv: list[str], handler: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        (tmp_path / "s.sock").touch()
        monkeypatch.setattr(
            "synaptiq.cli.main._healthy_server_socket", lambda _d: str(tmp_path / "s.sock")
        )
        monkeypatch.setattr(
            "synaptiq.cli.main._call_tool_via_server",
            lambda _s, _t, _a: "Answer body.\n\n[index: 8s old]",
        )
        result = runner.invoke(app, argv)
        assert result.exit_code == 0, result.output
        assert _last_line(result.output) == "[index: 8s old]"


_LOCK_MESSAGE = (
    "IO exception: Could not set lock on file : /repo/.synaptiq/kuzu "
    "(Lock is held by PID 4242)\nSee the docs: https://docs.ladybugdb.com/concurrency"
)
_CHECKPOINT_PENDING_MESSAGE = (
    "Runtime exception: Cannot open database in read-only mode while checkpoint recovery "
    "is pending. If another process is checkpointing, retry after it finishes; otherwise "
    "reopen in read-write mode to complete recovery before opening read-only."
)


class _FakeClock:
    """Stands in for ``time`` in ``read_wait``: sleeping advances the clock."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def _write_lock_file(data_dir: Path, socket_path: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "synaptiq.lock").write_text(
        json.dumps(
            {"pid": os.getpid(), "socket": str(socket_path), "started_at": "2026-11-14T00:00:00"}
        )
    )


class TestReadLockWait:
    """Direct reads wait briefly for a writer and name the real lock holder."""

    def _index(self, tmp_path: Path) -> None:
        (tmp_path / ".synaptiq").mkdir()
        (tmp_path / ".synaptiq" / "kuzu").write_bytes(b"")

    def test_read_waits_for_short_writer(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        self._index(tmp_path)
        clock = _FakeClock()
        monkeypatch.setattr("synaptiq.core.storage.read_wait.time", clock)
        opener = MagicMock(
            side_effect=[RuntimeError(_LOCK_MESSAGE), RuntimeError(_LOCK_MESSAGE), MagicMock()]
        )
        monkeypatch.setattr("synaptiq.core.storage.ladybug_backend.open_with_recovery", opener)
        with patch("synaptiq.mcp.server.handle_query", return_value="1. a (Function)"):
            result = runner.invoke(app, ["query", "a"])
        assert result.exit_code == 0, result.output
        assert "1. a (Function)" in result.output
        assert opener.call_count == 3
        assert len(clock.sleeps) == 2
        assert all(0 < s for s in clock.sleeps)

    def test_read_lock_error_names_holder_pid(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        self._index(tmp_path)
        clock = _FakeClock()
        monkeypatch.setattr("synaptiq.core.storage.read_wait.time", clock)
        opener = MagicMock(side_effect=RuntimeError(_LOCK_MESSAGE))
        monkeypatch.setattr("synaptiq.core.storage.ladybug_backend.open_with_recovery", opener)
        result = runner.invoke(app, ["query", "a"])
        out = _plain(result.output)
        assert result.exit_code == 1
        assert "PID 4242" in out
        assert "serve" not in out
        # Bounded: the wait stops at the deadline, with a handful of attempts.
        from synaptiq.core.storage.read_wait import READ_LOCK_WAIT_SECONDS

        assert clock.now <= READ_LOCK_WAIT_SECONDS
        assert 2 <= opener.call_count <= 8

    def test_read_waits_through_pending_checkpoint(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A writer's checkpoint is a busy index, not corruption: wait, then say so."""
        monkeypatch.chdir(tmp_path)
        self._index(tmp_path)
        monkeypatch.setattr("synaptiq.core.storage.read_wait.time", _FakeClock())
        pending = RuntimeError(_CHECKPOINT_PENDING_MESSAGE)
        opener = MagicMock(side_effect=[pending, MagicMock()])
        monkeypatch.setattr("synaptiq.core.storage.ladybug_backend.open_with_recovery", opener)
        with patch("synaptiq.mcp.server.handle_query", return_value="1. a (Function)"):
            result = runner.invoke(app, ["query", "a"])
        assert result.exit_code == 0, result.output
        assert opener.call_count == 2

        opener = MagicMock(side_effect=pending)
        monkeypatch.setattr("synaptiq.core.storage.ladybug_backend.open_with_recovery", opener)
        result = runner.invoke(app, ["query", "a"])
        out = _plain(result.output)
        assert result.exit_code == 1
        assert "checkpoint pending" in out
        assert "corrupt" not in out
        assert opener.call_count >= 2

    def test_read_lock_error_without_pid(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        self._index(tmp_path)
        monkeypatch.setattr("synaptiq.core.storage.read_wait.time", _FakeClock())
        opener = MagicMock(side_effect=RuntimeError("database lock busy [x]"))
        monkeypatch.setattr("synaptiq.core.storage.ladybug_backend.open_with_recovery", opener)
        result = runner.invoke(app, ["query", "a"])
        out = _plain(result.output)
        assert result.exit_code == 1
        assert "another process" in out
        assert "serve" not in out

    def test_read_skips_socket_for_analyze_lock(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr("synaptiq.cli.main._healthy_server_socket", _real_healthy_server_socket)
        _write_lock_file(tmp_path / ".synaptiq", tmp_path / ".synaptiq" / "synaptiq.sock")
        forward = MagicMock(side_effect=AssertionError("must not forward"))
        monkeypatch.setattr("synaptiq.cli.main._call_tool_via_server", forward)
        with patch("synaptiq.cli.main._load_storage", return_value=MagicMock()):
            with patch("synaptiq.mcp.server.handle_query", return_value="1. a (Function)"):
                result = runner.invoke(app, ["query", "a"])
        assert result.exit_code == 0, result.output
        assert "could not reach running server" not in _plain(result.output)
        assert "1. a (Function)" in result.output
        forward.assert_not_called()

    def test_read_forwards_to_healthy_server(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr("synaptiq.cli.main._healthy_server_socket", _real_healthy_server_socket)
        sock = tmp_path / ".synaptiq" / "synaptiq.sock"
        _write_lock_file(tmp_path / ".synaptiq", sock)
        sock.touch()
        monkeypatch.setattr(
            "synaptiq.cli.main._call_tool_via_server", lambda _s, _t, _a: "From the server."
        )
        load = MagicMock(side_effect=AssertionError("must not open the database"))
        monkeypatch.setattr("synaptiq.cli.main._load_storage", load)
        result = runner.invoke(app, ["query", "a"])
        assert result.exit_code == 0, result.output
        assert "From the server." in result.output
        load.assert_not_called()

    def test_analyze_refuses_lock_held_without_socket(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Another `analyze` or bare `watch` holds the lock: no fake server delegation."""
        from synaptiq.core.daemon.lock import LockManager

        monkeypatch.chdir(tmp_path)
        data_dir = tmp_path / ".synaptiq"
        holder = LockManager(data_dir)
        assert holder.try_acquire() is not None
        assert not holder.socket_path.exists()
        reindex = MagicMock()
        monkeypatch.setattr("synaptiq.cli.main._reindex_via_server", reindex)
        try:
            result = runner.invoke(app, ["analyze", ".", "--embeddings", "off"])
            lock_kept = (data_dir / "synaptiq.lock").exists()
        finally:
            holder.release()
        assert lock_kept
        out = _plain(result.output)
        assert result.exit_code == 1, result.output
        assert f"PID {os.getpid()}" in out
        assert "Server running" not in out
        reindex.assert_not_called()

    def test_analyze_delegates_to_server_with_socket(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from synaptiq.core.daemon.lock import LockManager

        monkeypatch.chdir(tmp_path)
        data_dir = tmp_path / ".synaptiq"
        holder = LockManager(data_dir)
        assert holder.try_acquire() is not None
        sock = holder.socket_path
        sock.touch()
        reindex = MagicMock()
        monkeypatch.setattr("synaptiq.cli.main._reindex_via_server", reindex)
        try:
            result = runner.invoke(app, ["analyze", ".", "--embeddings", "off"])
        finally:
            holder.release()
        assert result.exit_code == 0, result.output
        assert reindex.call_count == 1
        assert reindex.call_args.args[0] == str(sock)

    def test_clean_still_refuses_while_lock_holder_is_live(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`clean` keeps treating any live lock holder (e.g. `analyze`) as in use."""
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr("synaptiq.cli.main._healthy_server_socket", _real_healthy_server_socket)
        _write_lock_file(tmp_path / ".synaptiq", tmp_path / ".synaptiq" / "synaptiq.sock")
        result = runner.invoke(app, ["clean", "-f"])
        assert result.exit_code == 1
        assert (tmp_path / ".synaptiq").exists()


def _git(repo: Path, *args: str) -> str:
    import subprocess

    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()


class TestDriftSinceIndex:
    """Reads say which source files changed since the index."""

    @pytest.fixture(autouse=True)
    def _fresh_caches(self, monkeypatch: pytest.MonkeyPatch):
        from synaptiq.core import drift as drift_module
        from synaptiq.mcp import freshness as freshness_module

        monkeypatch.delenv("SYNAPTIQ_MCP_FRESHNESS", raising=False)
        self._caches = (drift_module._cache, freshness_module._cache)
        self._clear()
        yield
        self._clear()

    def _clear(self) -> None:
        for cache in self._caches:
            cache.clear()

    def _invoke(self, argv: list[str]):
        self._clear()
        result = runner.invoke(app, argv)
        assert result.exit_code == 0, result.output
        return result.output

    def _indexed_repo(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, str]:
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / ".gitignore").write_text(".synaptiq/\n", encoding="utf-8")
        (repo / "a.py").write_text("def alpha():\n    return 1\n", encoding="utf-8")
        (repo / "c.py").write_text(
            "from a import alpha\n\n\ndef gamma():\n    return alpha()\n", encoding="utf-8"
        )
        _git(repo, "init", "-q")
        _git(repo, "config", "user.email", "t@example.com")
        _git(repo, "config", "user.name", "t")
        _git(repo, "config", "commit.gpgsign", "false")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-q", "-m", "a")
        monkeypatch.chdir(repo)
        self._invoke(["analyze", "--embeddings", "off"])
        return repo, _git(repo, "rev-parse", "HEAD")

    @staticmethod
    def _edit_and_add(repo: Path) -> None:
        (repo / "a.py").write_text("def alpha():\n    return 2\n", encoding="utf-8")
        (repo / "b.py").write_text("def beta():\n    return 3\n", encoding="utf-8")

    @pytest.mark.parametrize(
        "argv", [["query", "alpha"], ["context", "alpha"], ["impact", "alpha"], ["dead-code"]]
    )
    def test_read_trailer_reports_changed_and_new_files(
        self, argv: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo, head = self._indexed_repo(tmp_path, monkeypatch)
        self._edit_and_add(repo)

        output = self._invoke(argv)

        expected = f"1 changed, 1 new source files since index @{head[:7]} (HEAD {head[:7]})"
        last = _last_line(output)
        assert last.startswith("[index: ") and last.endswith(f"{expected}]"), output

    def test_not_found_names_changed_file_with_symbol(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo, _ = self._indexed_repo(tmp_path, monkeypatch)
        self._edit_and_add(repo)

        for command in ("impact", "context"):
            output = self._invoke([command, "beta"])
            assert "Symbol 'beta' not found." in output
            assert "'beta' appears in 1 source file(s) changed since the index: b.py" in output
            assert "Run `synaptiq analyze .`" in output

        output = self._invoke(["impact", "nosuchname"])
        assert "nosuchname' not found." in output
        assert "appears in" not in output

    def test_status_shows_drift_line(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        repo, head = self._indexed_repo(tmp_path, monkeypatch)
        short = head[:7]

        output = self._invoke(["status"])
        assert f"Drift:          0 changed, 0 new source files since index @{short}" in output
        assert "0 changed, 0 new source files" in _last_line(self._invoke(["impact", "alpha"]))

        self._edit_and_add(repo)
        assert "Drift:          1 changed, 1 new source files" in self._invoke(["status"])

        self._invoke(["analyze", "--embeddings", "off"])
        assert "Drift:          0 changed, 0 new source files" in self._invoke(["status"])
        assert "0 changed, 0 new source files" in _last_line(self._invoke(["context", "alpha"]))

    def test_context_impact_mark_rows_from_changed_files(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo, _ = self._indexed_repo(tmp_path, monkeypatch)
        before = self._invoke(["impact", "alpha"])
        assert "gamma" in before
        assert "(file changed since index)" not in before

        with (repo / "c.py").open("a", encoding="utf-8") as fh:
            fh.write("# edited\n")

        impact = self._invoke(["impact", "alpha"]).splitlines()
        impact_rows = [line for line in impact if "gamma" in line]
        assert impact_rows and all("(file changed since index)" in r for r in impact_rows)

        context = self._invoke(["context", "alpha"]).splitlines()
        caller_rows = [line for line in context if "gamma" in line]
        assert caller_rows and all("(file changed since index)" in r for r in caller_rows)
        file_line = next(line for line in context if line.startswith("File: "))
        assert "(file changed since index)" not in file_line


class TestAnalyzeAfterCommit:
    """`analyze` stays incremental after a commit or checkout."""

    @pytest.fixture(autouse=True)
    def _fresh_caches(self):
        from synaptiq.core import drift as drift_module

        drift_module._cache.clear()
        yield
        drift_module._cache.clear()

    def _invoke(self, argv: list[str]) -> str:
        from synaptiq.core import drift as drift_module

        drift_module._cache.clear()
        result = runner.invoke(app, argv)
        assert result.exit_code == 0, result.output
        return result.output

    @staticmethod
    def _commit(repo: Path, msg: str) -> str:
        _git(repo, "add", "-A")
        _git(repo, "commit", "-q", "--allow-empty", "-m", msg)
        return _git(repo, "rev-parse", "HEAD")

    def _indexed_repo(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, str]:
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / ".gitignore").write_text(".synaptiq/\n", encoding="utf-8")
        for i in range(30):
            (repo / f"m{i}.py").write_text(f"def fn{i}():\n    return {i}\n", encoding="utf-8")
        _git(repo, "init", "-q")
        _git(repo, "config", "user.email", "t@example.com")
        _git(repo, "config", "user.name", "t")
        _git(repo, "config", "commit.gpgsign", "false")
        head = self._commit(repo, "base")
        monkeypatch.chdir(repo)
        self._invoke(["analyze", "--embeddings", "off"])
        return repo, head

    def _commit_three_files(self, repo: Path) -> str:
        (repo / "m0.py").write_text("def fn0():\n    return 100\n", encoding="utf-8")
        (repo / "m1.py").write_text("def fn1():\n    return 101\n", encoding="utf-8")
        (repo / "m2.py").write_text(
            "def fn2():\n    return 102\n\n\ndef freshly_added():\n    return fn2()\n",
            encoding="utf-8",
        )
        return self._commit(repo, "three files")

    def test_analyze_after_commit_stays_incremental(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo, _ = self._indexed_repo(tmp_path, monkeypatch)
        self._commit_three_files(repo)

        output = self._invoke(["analyze", "--embeddings", "off"])
        assert "Incremental: 3 file(s) re-analyzed (3 changed + 0 dependent)" in output

        # A commit with no index-visible change is incremental too.
        self._commit(repo, "empty")
        output = self._invoke(["analyze", "--embeddings", "off"])
        assert "Incremental: 0 file(s) re-analyzed" in output
        assert "git HEAD moved" not in self._invoke(["status"])

    def test_status_reports_coupling_stale_after_head_move(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo, base = self._indexed_repo(tmp_path, monkeypatch)
        assert "Deferred:" not in self._invoke(["status"])

        new_head = self._commit_three_files(repo)
        self._invoke(["analyze", "--embeddings", "off"])
        status = self._invoke(["status"])
        assert f"coupling: stale since {base[:7]}" in status
        # Coupling keeps its baseline; drift diffs from the head the apply verified.
        assert f"0 changed, 0 new source files since index @{new_head[:7]}" in status
        assert f"(HEAD {new_head[:7]})" in status

        self._invoke(["analyze", "--full", "--embeddings", "off"])
        status = self._invoke(["status"])
        assert "Deferred:" not in status
        assert "coupling: stale" not in status
        assert f"since index @{new_head[:7]}" in status

    def test_status_lists_deferred_indexes_after_incremental(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo, _ = self._indexed_repo(tmp_path, monkeypatch)
        (repo / "m5.py").write_text("def fn5():\n    return 105\n", encoding="utf-8")
        self._invoke(["analyze", "--embeddings", "off"])

        status = self._invoke(["status"])
        deferred = next(line for line in status.splitlines() if "Deferred:" in line)
        assert "vector index: dirty" in deferred
        # The engine keeps FTS current on the apply's writes.
        assert "search index" not in deferred
        assert "coupling: stale" not in deferred  # HEAD did not move

    def test_query_finds_symbol_added_incrementally(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """BM25 search sees a symbol from a commit right after an
        incremental analyze, with no full rebuild."""
        repo, _ = self._indexed_repo(tmp_path, monkeypatch)
        self._commit_three_files(repo)
        output = self._invoke(["analyze", "--embeddings", "off"])
        assert "Incremental:" in output

        assert "freshly_added" in self._invoke(["query", "freshly_added"])
        assert "search index" not in self._invoke(["status"])

    def test_exact_name_lookup_finds_symbol_added_incrementally(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo, _ = self._indexed_repo(tmp_path, monkeypatch)
        self._commit_three_files(repo)
        self._invoke(["analyze", "--embeddings", "off"])

        assert "not found" not in self._invoke(["context", "freshly_added"])
        assert "freshly_added" in self._invoke(["impact", "fn2"])
        cypher = self._invoke(
            ["cypher", "MATCH (n:Function) WHERE n.name = 'freshly_added' RETURN n.file_path"]
        )
        assert "m2.py" in cypher


class TestDaemonFirstIndexHead:
    """watch/serve startup's first index stamps the git head."""

    @staticmethod
    def _repo(tmp_path: Path, *, git: bool) -> Path:
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / ".gitignore").write_text(".synaptiq/\n", encoding="utf-8")
        (repo / "a.py").write_text("def alpha():\n    return 1\n", encoding="utf-8")
        if git:
            _git(repo, "init", "-q")
            _git(repo, "config", "user.email", "t@example.com")
            _git(repo, "config", "user.name", "t")
            _git(repo, "config", "commit.gpgsign", "false")
            _git(repo, "add", "-A")
            _git(repo, "commit", "-q", "-m", "a")
        return repo

    @staticmethod
    def _first_index(repo: Path) -> Path:
        from synaptiq.cli.main import _init_storage_with_index

        data_dir = repo / ".synaptiq"
        data_dir.mkdir()
        storage = _init_storage_with_index(repo, data_dir)
        try:
            assert storage.read_manifest() is not None
            return data_dir
        finally:
            storage.close()

    def test_daemon_first_index_stamps_git_head(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from synaptiq.core import drift as drift_module

        repo = self._repo(tmp_path, git=True)
        head = _git(repo, "rev-parse", "HEAD")
        data_dir = self._first_index(repo)

        shas = json.loads((data_dir / "file_shas.json").read_text(encoding="utf-8"))
        assert shas["git_head"] == head

        drift_module._cache.clear()
        monkeypatch.chdir(repo)
        result = runner.invoke(app, ["status"])
        assert result.exit_code == 0, result.output
        assert f"0 changed, 0 new source files since index @{head[:7]}" in result.output
        assert "by mtime" not in result.output

    def test_daemon_first_index_without_git_keeps_null_head(self, tmp_path: Path) -> None:
        repo = self._repo(tmp_path, git=False)
        data_dir = self._first_index(repo)

        shas = json.loads((data_dir / "file_shas.json").read_text(encoding="utf-8"))
        assert shas["git_head"] is None


class TestReadRefresh:
    """Opt-in incremental refresh before a read command."""

    @pytest.fixture(autouse=True)
    def _fresh_caches(self, monkeypatch: pytest.MonkeyPatch):
        from synaptiq.core import drift as drift_module
        from synaptiq.mcp import freshness as freshness_module

        monkeypatch.delenv("SYNAPTIQ_MCP_FRESHNESS", raising=False)
        monkeypatch.delenv("SYNAPTIQ_AUTO_REFRESH", raising=False)
        self._caches = (drift_module._cache, freshness_module._cache)
        self._clear()
        yield
        self._clear()

    def _clear(self) -> None:
        for cache in self._caches:
            cache.clear()

    def _invoke(self, argv: list[str]):
        self._clear()
        result = runner.invoke(app, argv)
        assert result.exit_code == 0, result.output
        return result.output

    def _indexed_repo(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
        """A committed repo large enough that a two-file edit stays incremental."""
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / ".gitignore").write_text(".synaptiq/\n", encoding="utf-8")
        (repo / "a.py").write_text("def alpha():\n    return 1\n", encoding="utf-8")
        (repo / "c.py").write_text(
            "from a import alpha\n\n\ndef gamma():\n    return alpha()\n", encoding="utf-8"
        )
        for i in range(20):
            (repo / f"filler_{i}.py").write_text(
                f"def filler_{i}():\n    return {i}\n", encoding="utf-8"
            )
        _git(repo, "init", "-q")
        _git(repo, "config", "user.email", "t@example.com")
        _git(repo, "config", "user.name", "t")
        _git(repo, "config", "commit.gpgsign", "false")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-q", "-m", "a")
        monkeypatch.chdir(repo)
        self._invoke(["analyze", "--embeddings", "off"])
        return repo

    @staticmethod
    def _add_delta(repo: Path) -> None:
        """Add ``delta`` (new file) and make ``gamma`` call it."""
        (repo / "d.py").write_text("def delta():\n    return 4\n", encoding="utf-8")
        (repo / "c.py").write_text(
            "from a import alpha\nfrom d import delta\n\n\ndef gamma():\n"
            "    return alpha() + delta()\n",
            encoding="utf-8",
        )

    @staticmethod
    def _last_index(repo: Path) -> dict:
        return json.loads((repo / ".synaptiq" / "meta.json").read_text())["last_index"]

    def test_auto_refresh_finds_new_function(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo = self._indexed_repo(tmp_path, monkeypatch)
        stats_before = json.loads((repo / ".synaptiq" / "meta.json").read_text())["stats"]
        self._add_delta(repo)
        assert "gamma" not in self._invoke(["impact", "delta"])

        monkeypatch.setenv("SYNAPTIQ_AUTO_REFRESH", "1")
        out = self._invoke(["impact", "delta"])
        assert "gamma" in out
        assert "refreshed:" in out
        assert "refresh skipped" not in out
        assert self._last_index(repo)["mode"] == "incremental"
        # The trailer describes the refreshed index, not the pre-refresh drift.
        assert "0 changed, 0 new source files" in _last_line(out)
        # An index built with embeddings off never starts the encoder.
        assert not (repo / ".synaptiq" / "embed_worker.log").exists()
        stats = json.loads((repo / ".synaptiq" / "meta.json").read_text())["stats"]
        assert stats["embeddings"] == stats_before["embeddings"] == 0
        assert stats["embedding_model"] == stats_before["embedding_model"]

    def test_refresh_flag_finds_new_function(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo = self._indexed_repo(tmp_path, monkeypatch)
        self._add_delta(repo)
        assert "gamma" in self._invoke(["impact", "delta", "--refresh"])

    def test_refresh_skipped_when_lock_held(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from synaptiq.core.daemon.lock import LockManager

        repo = self._indexed_repo(tmp_path, monkeypatch)
        self._add_delta(repo)
        monkeypatch.setenv("SYNAPTIQ_AUTO_REFRESH", "1")
        holder = LockManager(repo / ".synaptiq")
        assert holder.try_acquire() is not None
        try:
            out = self._invoke(["impact", "delta"])
        finally:
            holder.release()
        assert f"refresh skipped: index locked by PID {os.getpid()}" in out
        assert "gamma" not in out
        assert "1 changed, 1 new source files" in _last_line(out)

    def test_refresh_skipped_when_server_running(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from synaptiq.core.daemon.lock import LockManager

        repo = self._indexed_repo(tmp_path, monkeypatch)
        self._add_delta(repo)
        monkeypatch.setenv("SYNAPTIQ_AUTO_REFRESH", "1")
        monkeypatch.setattr("synaptiq.cli.main._healthy_server_socket", _real_healthy_server_socket)
        monkeypatch.setattr(
            "synaptiq.cli.main._call_tool_via_server", lambda _s, _t, _a: "From the server."
        )
        monkeypatch.setattr(
            "synaptiq.cli.main._reindex_via_server",
            MagicMock(side_effect=AssertionError("a refresh must never delegate")),
        )
        holder = LockManager(repo / ".synaptiq")
        assert holder.try_acquire() is not None
        holder.socket_path.touch()
        try:
            out = self._invoke(["impact", "delta"])
        finally:
            holder.release()
        assert f"refresh skipped: server running (PID {os.getpid()})" in out
        assert "From the server." in out

    def test_refresh_skips_full_rebuild_verdict(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo = self._indexed_repo(tmp_path, monkeypatch)
        for i in range(20):
            (repo / f"filler_{i}.py").write_text(
                f"def filler_{i}():\n    return {i + 100}\n", encoding="utf-8"
            )
        monkeypatch.setenv("SYNAPTIQ_AUTO_REFRESH", "1")
        before = (repo / ".synaptiq" / "meta.json").read_text()
        out = self._invoke(["query", "filler_1"])
        assert "refresh skipped: full rebuild needed (" in out
        assert "run synaptiq analyze" in out
        assert (repo / ".synaptiq" / "meta.json").read_text() == before

    def test_concurrent_analyze_not_refused_during_plan(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An `analyze` started while the refresh plans runs; the refresh then stands down."""
        from synaptiq.core.ingestion import pipeline

        repo = self._indexed_repo(tmp_path, monkeypatch)
        self._add_delta(repo)
        monkeypatch.setenv("SYNAPTIQ_AUTO_REFRESH", "1")
        real_run_incremental = pipeline.run_incremental
        concurrent: list = []

        def _plan_with_concurrent_analyze(*args, **kwargs):
            outcome = real_run_incremental(*args, **kwargs)
            if kwargs.get("apply") is False and not concurrent:
                monkeypatch.delenv("SYNAPTIQ_AUTO_REFRESH")
                concurrent.append(runner.invoke(app, ["analyze", "--embeddings", "off"]))
            return outcome

        monkeypatch.setattr(pipeline, "run_incremental", _plan_with_concurrent_analyze)
        out = self._invoke(["impact", "delta"])
        assert concurrent and concurrent[0].exit_code == 0, concurrent[0].output
        assert "holds its lock" not in concurrent[0].output
        assert "refresh skipped: index changed during refresh" in out
        assert "gamma" in out  # the concurrent analyze's index answers

    def test_refresh_skipped_when_index_changed_during_plan(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from synaptiq.core.ingestion import pipeline

        repo = self._indexed_repo(tmp_path, monkeypatch)
        self._add_delta(repo)
        monkeypatch.setenv("SYNAPTIQ_AUTO_REFRESH", "1")
        meta_path = repo / ".synaptiq" / "meta.json"
        real_run_incremental = pipeline.run_incremental

        def _plan_then_other_writer(*args, **kwargs):
            outcome = real_run_incremental(*args, **kwargs)
            meta = json.loads(meta_path.read_text())
            meta["last_indexed_at"] = "2099-01-01T00:00:00+00:00"
            meta_path.write_text(json.dumps(meta))
            return outcome

        monkeypatch.setattr(pipeline, "run_incremental", _plan_then_other_writer)
        apply = MagicMock(side_effect=AssertionError("a stale plan must not be applied"))
        monkeypatch.setattr(
            "synaptiq.core.storage.ladybug_backend.LadybugBackend.apply_graph_delta", apply
        )
        out = self._invoke(["impact", "delta"])
        assert "refresh skipped: index changed during refresh" in out
        assert "gamma" not in out
        apply.assert_not_called()

    def test_refresh_error_still_answers(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from synaptiq.core.ingestion import pipeline

        repo = self._indexed_repo(tmp_path, monkeypatch)
        self._add_delta(repo)
        monkeypatch.setenv("SYNAPTIQ_AUTO_REFRESH", "1")
        monkeypatch.setattr(
            pipeline, "run_incremental", MagicMock(side_effect=ValueError("boom"))
        )
        out = self._invoke(["impact", "alpha"])
        assert "refresh skipped: error (ValueError)" in out
        assert "Traceback" not in out
        assert "gamma" in out  # the read still answers from the current index
        # The lock is released (release truncates the file instead of unlinking it).
        from synaptiq.core.daemon.lock import LockManager

        assert LockManager(repo / ".synaptiq").is_held() is False

    def test_refresh_noop_without_drift(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._indexed_repo(tmp_path, monkeypatch)
        monkeypatch.setenv("SYNAPTIQ_AUTO_REFRESH", "1")
        acquire = MagicMock(side_effect=AssertionError("no drift must not take the lock"))
        monkeypatch.setattr("synaptiq.core.daemon.lock.LockManager.try_acquire", acquire)
        out = self._invoke(["query", "alpha"])
        assert "refresh" not in out
        acquire.assert_not_called()

    def test_refresh_is_off_by_default(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo = self._indexed_repo(tmp_path, monkeypatch)
        self._add_delta(repo)
        refresh = MagicMock()
        monkeypatch.setattr("synaptiq.cli.main._refresh_before_read", refresh)
        self._invoke(["impact", "delta"])
        refresh.assert_not_called()

    def test_refresh_never_runs_full_rebuild(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Neither a full-rebuild verdict nor a running server leads to a rebuild."""
        from synaptiq.core.daemon.lock import LockManager
        from synaptiq.core.storage.ladybug_backend import LadybugBackend

        repo = self._indexed_repo(tmp_path, monkeypatch)
        for i in range(20):
            (repo / f"filler_{i}.py").write_text(
                f"def filler_{i}():\n    return {i + 100}\n", encoding="utf-8"
            )
        monkeypatch.setenv("SYNAPTIQ_AUTO_REFRESH", "1")
        forbidden = MagicMock(side_effect=AssertionError("a read must never rebuild"))
        monkeypatch.setattr("synaptiq.core.ingestion.pipeline.run_pipeline", forbidden)
        monkeypatch.setattr(LadybugBackend, "bulk_load", forbidden)
        monkeypatch.setattr("synaptiq.cli.main._reindex_via_server", forbidden)
        out = self._invoke(["query", "filler_1"])
        assert "full rebuild needed" in out

        monkeypatch.setattr("synaptiq.cli.main._healthy_server_socket", _real_healthy_server_socket)
        monkeypatch.setattr(
            "synaptiq.cli.main._call_tool_via_server", lambda _s, _t, _a: "From the server."
        )
        holder = LockManager(repo / ".synaptiq")
        assert holder.try_acquire() is not None
        holder.socket_path.touch()
        try:
            out = self._invoke(["query", "filler_1"])
        finally:
            holder.release()
        assert "server running" in out
        forbidden.assert_not_called()


class TestSetup:
    """Tests for the setup command."""

    def test_setup_no_flags_shows_both(self) -> None:
        """Setup with no flags should show config for both Claude and Cursor."""
        result = runner.invoke(app, ["setup"])
        assert result.exit_code == 0
        assert "Claude Code" in _plain(result.output)
        assert "Cursor" in _plain(result.output)
        assert '"synaptiq"' in _plain(result.output)

    def test_setup_claude_only(self) -> None:
        """Setup with --claude should show only Claude config."""
        result = runner.invoke(app, ["setup", "--claude"])
        assert result.exit_code == 0
        assert "Claude Code" in _plain(result.output)
        assert "Cursor" not in _plain(result.output)

    def test_setup_cursor_only(self) -> None:
        """Setup with --cursor should show only Cursor config."""
        result = runner.invoke(app, ["setup", "--cursor"])
        assert result.exit_code == 0
        assert "Cursor" in _plain(result.output)
        assert "Claude Code" not in _plain(result.output)

    def test_setup_both_flags(self) -> None:
        """Setup with both flags should show both configs."""
        result = runner.invoke(app, ["setup", "--claude", "--cursor"])
        assert result.exit_code == 0
        assert "Claude Code" in _plain(result.output)
        assert "Cursor" in _plain(result.output)


class TestMcp:
    """Tests for the mcp command."""

    def test_mcp_command_exists(self) -> None:
        """The mcp command should be registered."""
        result = runner.invoke(app, ["mcp", "--help"])
        assert result.exit_code == 0
        assert "MCP server" in _plain(result.output) or "stdio" in _plain(result.output).lower()

    def test_mcp_calls_server_main(self) -> None:
        """MCP command should call asyncio.run(mcp_main())."""
        with patch("synaptiq.cli.main.asyncio", create=True):
            with patch("synaptiq.mcp.server.main", new=MagicMock()):
                # We need to mock at the import level inside the function
                import asyncio as real_asyncio

                with patch.object(real_asyncio, "run") as mock_run:
                    runner.invoke(app, ["mcp"])
                    mock_run.assert_called_once()


class TestServe:
    """Tests for the serve command."""

    def test_serve_command_exists(self) -> None:
        """The serve command should be registered."""
        result = runner.invoke(app, ["serve", "--help"])
        assert result.exit_code == 0
        assert "watch" in _plain(result.output).lower()

    def test_serve_without_watch_delegates_to_mcp(self) -> None:
        """serve without --watch should behave like synaptiq mcp."""
        import asyncio as real_asyncio

        with (
            patch("synaptiq.mcp.server.main", new=MagicMock()),
            patch.object(real_asyncio, "run") as mock_run,
        ):
            runner.invoke(app, ["serve"])
            mock_run.assert_called_once()


class TestWatch:
    """Tests for the watch command."""

    def test_watch_command_exists(self) -> None:
        """The watch command should be registered."""
        result = runner.invoke(app, ["watch", "--help"])
        assert result.exit_code == 0
        assert "Watch mode" in _plain(result.output) or "re-index" in _plain(result.output).lower()

    def test_watch_runs_embedding_self_heal_before_watching(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """2.0.4 (BUG 3b) wiring: the standalone `watch` command must
        self-heal a pending embed before entering its (here, faked-out
        immediate-return) watch loop — with no rwlock, since nothing else
        can be touching storage yet at this point in startup."""
        monkeypatch.chdir(tmp_path)
        data_dir = tmp_path / ".synaptiq"
        data_dir.mkdir()
        meta = {
            "version": "1.0.0",
            "stats": {"files": 1, "symbols": 2, "relationships": 3, "embeddings": 0},
            "last_indexed_at": "2026-07-12T10:00:00+00:00",
        }
        (data_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

        calls: list[tuple] = []

        async def _fake_self_heal(data_dir_arg, storage_arg, rwlock_arg=None):
            calls.append((data_dir_arg, rwlock_arg))

        async def _fake_watch_repo(*a, **k):
            return None  # returns immediately instead of watching forever

        monkeypatch.setattr(
            "synaptiq.cli.main._init_storage_with_index", lambda *a, **k: MagicMock()
        )
        monkeypatch.setattr("synaptiq.cli.main._self_heal_embeddings_on_startup", _fake_self_heal)
        monkeypatch.setattr("synaptiq.core.ingestion.watcher.watch_repo", _fake_watch_repo)

        result = runner.invoke(app, ["watch"])
        assert result.exit_code == 0, result.output
        assert len(calls) == 1
        assert calls[0] == (data_dir, None)

    def test_diff_command_exists(self) -> None:
        """The diff command should be registered."""
        result = runner.invoke(app, ["diff", "--help"])
        assert result.exit_code == 0
        assert "branch" in _plain(result.output).lower()
