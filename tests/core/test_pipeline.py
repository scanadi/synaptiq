"""Tests for the pipeline orchestrator (pipeline.py)."""

from __future__ import annotations

import json
import subprocess
import threading
import time
from pathlib import Path

import pytest

from synaptiq.config.ignore import load_gitignore
from synaptiq.core.graph.graph import KnowledgeGraph
from synaptiq.core.graph.model import NodeLabel, RelType, generate_id
from synaptiq.core.ingestion.coupling import process_coupling
from synaptiq.core.ingestion.pipeline import (
    PipelineResult,
    apply_reindex,
    build_full_index,
    commit_full_index,
    parse_files,
    run_pipeline,
    write_meta,
)
from synaptiq.core.ingestion.structure import process_structure
from synaptiq.core.ingestion.walker import FileEntry, walk_repo
from synaptiq.core.storage.ladybug_backend import LadybugBackend


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=test", "-c", "user.email=test@test", *args],
        cwd=repo,
        check=True,
        capture_output=True,
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def tmp_repo(tmp_path: Path) -> Path:
    """Create a small Python repository under a temporary directory.

    Layout::

        tmp_repo/
        +-- src/
            +-- main.py    (imports validate from auth, calls it)
            +-- auth.py    (imports helper from utils, calls it)
            +-- utils.py   (standalone helper function)
    """
    src = tmp_path / "src"
    src.mkdir()

    (src / "main.py").write_text(
        "from .auth import validate\n"
        "\n"
        "def main():\n"
        "    validate()\n",
        encoding="utf-8",
    )

    (src / "auth.py").write_text(
        "from .utils import helper\n"
        "\n"
        "def validate():\n"
        "    helper()\n",
        encoding="utf-8",
    )

    (src / "utils.py").write_text(
        "def helper():\n"
        "    pass\n",
        encoding="utf-8",
    )

    return tmp_path


@pytest.fixture()
def storage(tmp_path: Path) -> LadybugBackend:
    """Provide an initialised LadybugBackend for testing."""
    db_path = tmp_path / "test_db"
    backend = LadybugBackend()
    backend.initialize(db_path)
    yield backend
    backend.close()


# ---------------------------------------------------------------------------
# test_run_pipeline_basic
# ---------------------------------------------------------------------------


class TestRunPipelineBasic:
    """run_pipeline completes without error and returns a PipelineResult."""

    def test_run_pipeline_basic(
        self, tmp_repo: Path, storage: LadybugBackend
    ) -> None:
        _, result = run_pipeline(tmp_repo, storage)

        assert isinstance(result, PipelineResult)
        assert result.duration_seconds > 0.0


# ---------------------------------------------------------------------------
# test_run_pipeline_file_count
# ---------------------------------------------------------------------------


class TestRunPipelineFileCount:
    """The result reports exactly 3 files from the fixture repo."""

    def test_run_pipeline_file_count(
        self, tmp_repo: Path, storage: LadybugBackend
    ) -> None:
        _, result = run_pipeline(tmp_repo, storage)

        assert result.files == 3


# ---------------------------------------------------------------------------
# test_run_pipeline_finds_symbols
# ---------------------------------------------------------------------------


class TestRunPipelineFindsSymbols:
    """At least 3 symbols are discovered (main, validate, helper)."""

    def test_run_pipeline_finds_symbols(
        self, tmp_repo: Path, storage: LadybugBackend
    ) -> None:
        _, result = run_pipeline(tmp_repo, storage)

        assert result.symbols >= 3


# ---------------------------------------------------------------------------
# test_run_pipeline_finds_relationships
# ---------------------------------------------------------------------------


class TestRunPipelineFindsRelationships:
    """Relationships are created (CONTAINS, DEFINES, IMPORTS, CALLS)."""

    def test_run_pipeline_finds_relationships(
        self, tmp_repo: Path, storage: LadybugBackend
    ) -> None:
        _, result = run_pipeline(tmp_repo, storage)

        assert result.relationships > 0


# ---------------------------------------------------------------------------
# test_run_pipeline_progress_callback
# ---------------------------------------------------------------------------


class TestRunPipelineProgressCallback:
    """The progress callback is invoked with expected phase names."""

    def test_run_pipeline_progress_callback(
        self, tmp_repo: Path, storage: LadybugBackend
    ) -> None:
        calls: list[tuple[str, float]] = []

        def callback(phase: str, pct: float) -> None:
            calls.append((phase, pct))

        run_pipeline(tmp_repo, storage, progress_callback=callback)

        # At minimum, every phase should report start (0.0) and end (1.0).
        assert len(calls) >= 2

        phase_names = {name for name, _ in calls}
        assert "Walking files" in phase_names
        assert "Processing structure" in phase_names
        assert "Parsing code" in phase_names
        assert "Resolving imports" in phase_names
        assert "Tracing calls" in phase_names
        assert "Extracting heritage" in phase_names
        assert "Loading to storage" in phase_names


# ---------------------------------------------------------------------------
# test_run_pipeline_loads_to_storage
# ---------------------------------------------------------------------------


class TestRunPipelineLoadsToStorage:
    """After the pipeline runs, nodes are retrievable from storage."""

    def test_run_pipeline_loads_to_storage(
        self, tmp_repo: Path, storage: LadybugBackend
    ) -> None:
        run_pipeline(tmp_repo, storage)

        # File nodes should be stored. The walker produces paths relative to
        # repo root, so "src/main.py" should exist as a File node.
        node = storage.get_node("file:src/main.py:")
        assert node is not None
        assert node.name == "main.py"


# ---------------------------------------------------------------------------
# Richer fixture for full-phase tests
# ---------------------------------------------------------------------------


@pytest.fixture()
def rich_repo(tmp_path: Path) -> Path:
    """Create a repository with classes and type annotations for phases 7-11.

    Layout::

        rich_repo/
        +-- src/
            +-- models.py   (User class)
            +-- auth.py     (validate function using User type, calls check)
            +-- check.py    (check function, calls verify)
            +-- verify.py   (verify function -- standalone, no callers)
            +-- unused.py   (orphan function -- dead code candidate)
    """
    src = tmp_path / "src"
    src.mkdir()

    (src / "models.py").write_text(
        "class User:\n"
        "    def __init__(self, name: str):\n"
        "        self.name = name\n",
        encoding="utf-8",
    )

    (src / "auth.py").write_text(
        "from .models import User\n"
        "from .check import check\n"
        "\n"
        "def validate(user: User) -> bool:\n"
        "    return check(user)\n",
        encoding="utf-8",
    )

    (src / "check.py").write_text(
        "from .verify import verify\n"
        "\n"
        "def check(obj) -> bool:\n"
        "    return verify(obj)\n",
        encoding="utf-8",
    )

    (src / "verify.py").write_text(
        "def verify(obj) -> bool:\n"
        "    return obj is not None\n",
        encoding="utf-8",
    )

    (src / "unused.py").write_text(
        "def orphan_func():\n"
        "    pass\n",
        encoding="utf-8",
    )

    return tmp_path


@pytest.fixture()
def rich_storage(tmp_path: Path) -> LadybugBackend:
    """Provide an initialised LadybugBackend for the rich repo tests."""
    db_path = tmp_path / "rich_db"
    backend = LadybugBackend()
    backend.initialize(db_path)
    yield backend
    backend.close()


# ---------------------------------------------------------------------------
# test_run_pipeline_full_phases
# ---------------------------------------------------------------------------


class TestRunPipelineFullPhases:
    """Pipeline phases 7-11 populate the corresponding PipelineResult fields."""

    def test_run_pipeline_full_phases(
        self, rich_repo: Path, rich_storage: LadybugBackend
    ) -> None:
        _, result = run_pipeline(rich_repo, rich_storage)

        # Basic sanity checks.
        assert isinstance(result, PipelineResult)
        assert result.files == 5
        assert result.symbols >= 5  # User, __init__, validate, check, verify, orphan_func
        assert result.relationships > 0
        assert result.duration_seconds > 0.0

        # Phase 8 (communities) and Phase 9 (processes) return ints >= 0.
        # The exact count depends on the graph structure, but they must be
        # non-negative integers.
        assert isinstance(result.clusters, int)
        assert result.clusters >= 0

        assert isinstance(result.processes, int)
        assert result.processes >= 0

        # Phase 10 (dead code): orphan_func has no callers and is not a
        # constructor, test function, or dunder -- it should be flagged.
        assert isinstance(result.dead_code, int)
        assert result.dead_code >= 1

        # Phase 11 (coupling): no git repo, so coupling should be 0.
        assert isinstance(result.coupled_pairs, int)
        assert result.coupled_pairs == 0


# ---------------------------------------------------------------------------
# test_run_pipeline_phase_timings
# ---------------------------------------------------------------------------

# Phases that always run, regardless of storage/embeddings (see run_pipeline).
_CORE_PHASES = (
    "Walking files",
    "Processing structure",
    "Parsing code",
    "Resolving imports",
    "Tracing calls",
    "Linking REST endpoints",
    "Extracting heritage",
    "Analyzing types",
    "Detecting communities",
    "Detecting execution flows",
    "Finding dead code",
    "Analyzing git history",
)


def _assert_timings_sum_close(
    phase_timings: dict[str, float], duration_seconds: float, tolerance: float = 0.2
) -> None:
    """Assert phase_timings sums to approximately duration_seconds.

    Each phase is timed as a non-overlapping sub-interval of the pipeline's
    total wall-clock run, so the sum can never legitimately exceed the total
    (a tiny epsilon absorbs float rounding). The lower bound is generous
    because a little bit of work (e.g. the final symbol-counting pass, the
    pre-bulk_load embedding snapshot) is intentionally left untimed.
    """
    total_timed = sum(phase_timings.values())
    assert total_timed <= duration_seconds + 1e-3, (
        f"timed phases ({total_timed}) exceed duration_seconds ({duration_seconds})"
    )
    assert total_timed >= duration_seconds * (1 - tolerance), (
        f"timed phases ({total_timed}) too far below duration_seconds ({duration_seconds})"
    )


class TestRunPipelinePhaseTimingsWithStorage:
    """phase_timings is populated for every phase, including storage/embeddings."""

    def test_run_pipeline_phase_timings_with_storage(
        self, rich_repo: Path, rich_storage: LadybugBackend
    ) -> None:
        _, result = run_pipeline(rich_repo, rich_storage)

        assert isinstance(result.phase_timings, dict)

        expected_phases = {*_CORE_PHASES, "Loading to storage", "Generating embeddings"}
        assert expected_phases.issubset(result.phase_timings.keys())

        for phase, seconds in result.phase_timings.items():
            assert isinstance(seconds, float)
            assert seconds >= 0.0, f"{phase} has a negative duration"

        _assert_timings_sum_close(result.phase_timings, result.duration_seconds)


class TestRunPipelinePhaseTimingsNoStorage:
    """Without a storage backend, only the 12 core phases are timed."""

    def test_run_pipeline_phase_timings_no_storage(self, rich_repo: Path) -> None:
        _, result = run_pipeline(rich_repo)

        assert set(_CORE_PHASES).issubset(result.phase_timings.keys())
        assert "Loading to storage" not in result.phase_timings
        assert "Generating embeddings" not in result.phase_timings

        _assert_timings_sum_close(result.phase_timings, result.duration_seconds)


class TestRunPipelinePhaseTimingsSkipEmbeddings:
    """skip_embeddings=True omits the embeddings phase but keeps storage load."""

    def test_run_pipeline_phase_timings_skip_embeddings(
        self, rich_repo: Path, rich_storage: LadybugBackend
    ) -> None:
        _, result = run_pipeline(rich_repo, rich_storage, skip_embeddings=True)

        assert "Loading to storage" in result.phase_timings
        assert "Generating embeddings" not in result.phase_timings

        _assert_timings_sum_close(result.phase_timings, result.duration_seconds)


# ---------------------------------------------------------------------------
# Embedding tier (W4.4)
# ---------------------------------------------------------------------------


class TestRunPipelineEmbeddingTier:
    """PipelineResult.embedding_model records the resolved tier, and
    write_meta persists it into meta.json's stats.embedding_model — even on
    a run that skips embedding generation entirely, so the repo's tier
    preference survives an `--embeddings off` run (the Embedding table ends
    up empty either way, so there is nothing stored to mismatch it against).
    """

    def test_default_tier_recorded_without_storage(self, tmp_repo: Path) -> None:
        _, result = run_pipeline(tmp_repo)
        assert result.embedding_model == "quality"

    def test_default_tier_recorded_with_skip_embeddings(
        self, tmp_repo: Path, storage: LadybugBackend
    ) -> None:
        _, result = run_pipeline(tmp_repo, storage, skip_embeddings=True)
        assert result.embedding_model == "quality"

    def test_explicit_fast_tier_recorded_with_skip_embeddings(
        self, tmp_repo: Path, storage: LadybugBackend
    ) -> None:
        _, result = run_pipeline(
            tmp_repo, storage, skip_embeddings=True, embedding_tier="fast"
        )
        assert result.embedding_model == "fast"

    def test_write_meta_persists_embedding_model(
        self, tmp_repo: Path, storage: LadybugBackend, tmp_path: Path
    ) -> None:
        _, result = run_pipeline(tmp_repo, storage, skip_embeddings=True, embedding_tier="fast")

        data_dir = tmp_path / "meta_out"
        data_dir.mkdir()
        write_meta(data_dir, tmp_repo, result)

        meta = json.loads((data_dir / "meta.json").read_text())
        assert meta["stats"]["embedding_model"] == "fast"

    def test_unknown_tier_raised_by_embed_graph_not_swallowed_by_run_pipeline(
        self, tmp_repo: Path, storage: LadybugBackend
    ) -> None:
        """run_pipeline's sync embed step has no try/except of its own (see
        pipeline.py) — an invalid tier propagates rather than silently
        indexing without vectors, unlike build_full_index's deliberately
        forgiving daemon path (covered below)."""
        with pytest.raises(ValueError, match="Unknown embedding tier"):
            run_pipeline(tmp_repo, storage, embedding_tier="nonexistent-tier")


class TestBuildFullIndexEmbeddingTier:
    """build_full_index (the daemon rebuild path) re-derives the tier from
    meta.json when not given one explicitly — the watcher's routine global
    phase and the primary's socket `reindex` handler have no per-cycle CLI
    flag to take it from (see pipeline.build_full_index's docstring)."""

    def test_no_meta_json_defaults_to_quality(self, tmp_repo: Path) -> None:
        # No .synaptiq/meta.json exists yet under tmp_repo.
        _, _, result = build_full_index(tmp_repo, skip_embeddings=True)
        assert result.embedding_model == "quality"

    def test_rederives_fast_tier_from_existing_meta(self, tmp_repo: Path) -> None:
        data_dir = tmp_repo / ".synaptiq"
        data_dir.mkdir()
        (data_dir / "meta.json").write_text(
            json.dumps({"stats": {"embedding_model": "fast"}}), encoding="utf-8"
        )

        _, _, result = build_full_index(tmp_repo, skip_embeddings=True)

        assert result.embedding_model == "fast"

    def test_explicit_tier_overrides_meta(self, tmp_repo: Path) -> None:
        """The socket-delegated `analyze --embedding-model` path passes an
        explicit override rather than relying on self-derivation (W4.4)."""
        data_dir = tmp_repo / ".synaptiq"
        data_dir.mkdir()
        (data_dir / "meta.json").write_text(
            json.dumps({"stats": {"embedding_model": "quality"}}), encoding="utf-8"
        )

        _, _, result = build_full_index(tmp_repo, skip_embeddings=True, tier="fast")

        assert result.embedding_model == "fast"

    def test_invalid_explicit_tier_degrades_instead_of_crashing_daemon(
        self, tmp_repo: Path
    ) -> None:
        """Unlike run_pipeline's sync path, build_full_index wraps the
        actual encode in try/except (a daemon must never crash over an
        embedding problem) — an invalid tier is just a variant of "embedding
        generation failed"."""
        graph, embeddings, result = build_full_index(tmp_repo, tier="nonexistent-tier")
        assert embeddings == []
        assert graph is not None


# ---------------------------------------------------------------------------
# test_run_pipeline_progress_includes_new_phases
# ---------------------------------------------------------------------------


class TestRunPipelineProgressIncludesNewPhases:
    """Progress callback includes phase names for phases 7-11."""

    def test_run_pipeline_progress_includes_new_phases(
        self, rich_repo: Path, rich_storage: LadybugBackend
    ) -> None:
        calls: list[tuple[str, float]] = []

        def callback(phase: str, pct: float) -> None:
            calls.append((phase, pct))

        run_pipeline(rich_repo, rich_storage, progress_callback=callback)

        phase_names = {name for name, _ in calls}

        # Phases 1-6 (existing).
        assert "Walking files" in phase_names
        assert "Processing structure" in phase_names
        assert "Parsing code" in phase_names
        assert "Resolving imports" in phase_names
        assert "Tracing calls" in phase_names
        assert "Extracting heritage" in phase_names

        # Phases 7-11 (new).
        assert "Analyzing types" in phase_names
        assert "Detecting communities" in phase_names
        assert "Detecting execution flows" in phase_names
        assert "Finding dead code" in phase_names
        assert "Analyzing git history" in phase_names

        # Storage loading (always present).
        assert "Loading to storage" in phase_names

        # Every phase reports both start (0.0) and end (1.0).
        for phase_name in phase_names:
            phase_pcts = {pct for name, pct in calls if name == phase_name}
            assert 0.0 in phase_pcts, f"{phase_name} missing 0.0 progress"
            assert 1.0 in phase_pcts, f"{phase_name} missing 1.0 progress"


# ---------------------------------------------------------------------------
# apply_reindex: FTS staleness contract (W1.2 -- G3)
#
# apply_reindex is the watcher's per-file-save path.  It must NOT rebuild FTS
# (BM25) indexes: `rebuild_fts_indexes()` (DROP_FTS_INDEX + CREATE_FTS_INDEX
# per table) is an O(whole corpus) operation, so paying it on every single
# save is the bug this package fixes (G3).  A guaranteed full rebuild still
# happens at the next global-phase commit (`build_full_index` +
# `commit_full_index` -> `storage.bulk_load`, which unconditionally rebuilds
# every searchable index -- see `LadybugBackend.bulk_load`).
#
# NOTE on what "stale" means here: empirically, on the exact pinned
# ``kuzu==0.11.3`` (see W1.8 -- upstream is archived, so this is permanent for
# this codebase), `QUERY_FTS_INDEX` already reflects rows inserted or deleted
# on the same live connection *without* an explicit rebuild -- this is not
# documented as a guaranteed contract by Kuzu, just observed behavior of this
# pinned version. These tests therefore do NOT assert that new content is
# hidden from FTS pre-rebuild (that would be an assertion about internal
# Kuzu behavior, not about apply_reindex). They assert the properties that
# actually matter and that the code guarantees: no per-save rebuild call, no
# errors ever, unaffected content stays correct, and a real rebuild always
# happens at the next global phase.  See `apply_reindex`'s docstring for the
# full contract.
# ---------------------------------------------------------------------------


class TestApplyReindexFtsStaleness:
    """apply_reindex defers FTS rebuilds to the next global-phase commit."""

    def test_apply_reindex_does_not_rebuild_fts(
        self, tmp_repo: Path, storage: LadybugBackend, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The per-save path must never call rebuild_fts_indexes."""
        # Initial full index -- this DOES rebuild FTS once, via bulk_load.
        run_pipeline(tmp_repo, storage)

        calls: list[None] = []
        monkeypatch.setattr(storage, "rebuild_fts_indexes", lambda: calls.append(None))

        (tmp_repo / "src" / "main.py").write_text(
            "from .auth import validate\n"
            "\n"
            "def main():\n"
            "    validate()\n"
            "\n"
            "def extra():\n"
            "    pass\n",
            encoding="utf-8",
        )
        entry = FileEntry(
            path="src/main.py",
            content=(tmp_repo / "src" / "main.py").read_text(),
            language="python",
        )
        graph = parse_files([entry], tmp_repo)
        apply_reindex([entry], storage, graph)

        assert calls == []

    def test_fts_search_keeps_working_after_apply_reindex_without_rebuild(
        self, tmp_repo: Path, storage: LadybugBackend
    ) -> None:
        """FTS search must keep functioning -- never erroring -- once
        apply_reindex stops rebuilding it, and unaffected content must stay
        correctly searchable throughout.  The graph and exact-match paths
        reflect the change immediately either way (never FTS-gated)."""
        run_pipeline(tmp_repo, storage)

        # Rename auth.py's only symbol: its old node is deleted and a new
        # one inserted -- exercises both sides of the FTS index's contents.
        (tmp_repo / "src" / "auth.py").write_text(
            "from .utils import helper\n"
            "\n"
            "def brand_new_symbol():\n"
            "    helper()\n",
            encoding="utf-8",
        )
        entry = FileEntry(
            path="src/auth.py",
            content=(tmp_repo / "src" / "auth.py").read_text(),
            language="python",
        )
        graph = parse_files([entry], tmp_repo)
        apply_reindex([entry], storage, graph)

        # The graph reflects the change immediately (never FTS-gated).
        assert storage.get_node("function:src/auth.py:brand_new_symbol") is not None
        assert storage.get_node("function:src/auth.py:validate") is None

        # None of these may raise: fts_search catches per-table query
        # failures internally, so a stale or mid-mutation FTS index must
        # degrade gracefully rather than propagate an error. Covers a
        # deleted row's old name, a freshly inserted row, and untouched
        # content, in one sweep.
        for query in ("validate", "brand_new_symbol", "helper"):
            results = storage.fts_search(query, limit=10)
            assert isinstance(results, list)

        # An untouched file's content is unaffected by another file's
        # mutation and must still be found correctly.
        untouched_results = storage.fts_search("helper", limit=10)
        assert any(r.node_name == "helper" for r in untouched_results)

    def test_global_rebuild_refreshes_fts_after_apply_reindex(
        self, tmp_repo: Path, storage: LadybugBackend
    ) -> None:
        """The next global-phase rebuild guarantees FTS reflects the
        changes -- the same `build_full_index` + `commit_full_index`
        machinery used by both the watcher's `_on_build` and the socket
        `reindex` handler."""
        run_pipeline(tmp_repo, storage)

        (tmp_repo / "src" / "auth.py").write_text(
            "from .utils import helper\n"
            "\n"
            "def brand_new_symbol():\n"
            "    helper()\n",
            encoding="utf-8",
        )
        entry = FileEntry(
            path="src/auth.py",
            content=(tmp_repo / "src" / "auth.py").read_text(),
            language="python",
        )
        graph = parse_files([entry], tmp_repo)
        apply_reindex([entry], storage, graph)

        # Simulate the watcher's global phase: build_full_index (CPU work,
        # off the write lock) + commit_full_index (bulk_load, under the
        # write lock) -- exactly what watcher.py's `_on_build` and the
        # socket `reindex` handler both run. This is the guaranteed,
        # version-independent rebuild point (unlike apply_reindex alone,
        # it does not depend on Kuzu's internal FTS update behavior).
        full_graph, embeddings, _result = build_full_index(tmp_repo, skip_embeddings=True)
        commit_full_index(storage, full_graph, embeddings)

        results = storage.fts_search("brand_new_symbol", limit=10)
        assert any(r.node_name == "brand_new_symbol" for r in results)

        # The old, now-removed "validate" function node is gone from the
        # rebuilt database -- main.py's body still literally contains the
        # substring "validate()" as a call site, so it legitimately still
        # matches the query; what must NOT appear is the deleted node itself.
        assert storage.get_node("function:src/auth.py:validate") is None
        stale_node_id = "function:src/auth.py:validate"
        assert all(r.node_id != stale_node_id for r in storage.fts_search("validate", limit=10))


# ---------------------------------------------------------------------------
# W2.4: overlap coupling's git-log subprocess with the CPU phases
#
# run_pipeline now starts coupling's "collect" half (collect_coupling_commits
# -- a single GIL-releasing `git log` subprocess, G11) in a background thread
# right after "Walking files", and joins it inside "Analyzing git history"
# (its unchanged pipeline position) before calling process_coupling's
# unchanged "apply" half. These tests verify the overlap is transparent:
# identical coupling edges, identical failure behavior, and phase_timings
# that still sum to ~duration_seconds.
# ---------------------------------------------------------------------------


@pytest.fixture()
def coupled_git_repo(tmp_path: Path) -> Path:
    """A git repo whose history gives main.py/auth.py coupling strength 1.0.

    main.py and auth.py change together in every one of 4 commits (the
    initial commit plus 3 follow-ups); utils.py changes in the initial
    commit and once more alone. Expected math (mirrors
    TestProcessCoupling.test_process_coupling_creates_relationships):

        total_changes: auth.py=4, main.py=4, utils.py=2
        co-changes:    (auth.py, main.py)=4, (auth.py, utils.py)=1,
                        (main.py, utils.py)=1
        strengths:      auth/main=4/4=1.0 (>=0.3 -> coupled)
                         auth/utils=1/4=0.25, main/utils=1/4=0.25 (both <0.3)

    So exactly one COUPLED_WITH edge is expected: src/auth.py <-> src/main.py.
    """
    src = tmp_path / "src"
    src.mkdir()

    _git(tmp_path, "init", "-b", "main")

    def write(name: str, body: str) -> None:
        (src / name).write_text(body, encoding="utf-8")

    def commit(message: str) -> None:
        _git(tmp_path, "add", "-A")
        _git(tmp_path, "commit", "-m", message)

    write("main.py", "def main():\n    pass\n")
    write("auth.py", "def validate():\n    pass\n")
    write("utils.py", "def helper():\n    pass\n")
    commit("initial")

    for i in range(3):
        write("main.py", f"def main():\n    pass  # rev {i}\n")
        write("auth.py", f"def validate():\n    pass  # rev {i}\n")
        commit(f"touch main+auth {i}")

    write("utils.py", "def helper():\n    pass  # solo change\n")
    commit("touch utils alone")

    return tmp_path


class TestRunPipelineCouplingOverlap:
    """The overlapped git-log collection yields identical coupling results."""

    def test_coupled_pairs_match_expected_math(self, coupled_git_repo: Path) -> None:
        graph, result = run_pipeline(coupled_git_repo)

        assert result.coupled_pairs == 1

        coupled_rels = graph.get_relationships_by_type(RelType.COUPLED_WITH)
        assert len(coupled_rels) == 1

        rel = coupled_rels[0]
        assert rel.properties["strength"] == pytest.approx(1.0)
        assert rel.properties["co_changes"] == 4

        auth_id = generate_id(NodeLabel.FILE, "src/auth.py")
        main_id = generate_id(NodeLabel.FILE, "src/main.py")
        assert {rel.source, rel.target} == {auth_id, main_id}

    def test_matches_direct_synchronous_process_coupling_call(
        self, coupled_git_repo: Path
    ) -> None:
        """Cross-check against calling process_coupling directly the old
        (pre-W2.4) synchronous way -- process_coupling and parse_git_log are
        both unchanged, so this proves the overlap refactor changed only
        scheduling, never results."""
        graph, result = run_pipeline(coupled_git_repo)

        gitignore = load_gitignore(coupled_git_repo)
        files = walk_repo(coupled_git_repo, gitignore)
        baseline_graph = KnowledgeGraph()
        process_structure(files, baseline_graph)
        baseline_count = process_coupling(baseline_graph, coupled_git_repo)

        assert result.coupled_pairs == baseline_count

        def rel_set(g: KnowledgeGraph) -> set[tuple[str, str, float, int]]:
            return {
                (r.source, r.target, r.properties["strength"], r.properties["co_changes"])
                for r in g.get_relationships_by_type(RelType.COUPLED_WITH)
            }

        assert rel_set(graph) == rel_set(baseline_graph)

    def test_phase_timings_sum_with_real_git_history(self, coupled_git_repo: Path) -> None:
        """phase_timings (W0.1) stays honest even with real coupling work to
        overlap and then apply -- see _assert_timings_sum_close."""
        _, result = run_pipeline(coupled_git_repo)

        _assert_timings_sum_close(result.phase_timings, result.duration_seconds)


class TestRunPipelineCouplingFailureContainment:
    """Moving the git-log call to a background Future preserves today's
    failure semantics: a git subprocess failure still degrades coupling to
    zero and the pipeline still completes; anything parse_git_log doesn't
    already treat as an expected failure still crashes the pipeline."""

    def test_git_failure_is_contained(
        self, tmp_repo: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """CalledProcessError is the failure parse_git_log has always caught
        internally (the common "not a git repo" case). Confirm the pipeline
        still completes with coupled_pairs == 0 now that the git-log call
        happens on a background worker.

        Only the coupling phase's ``git log`` invocation is faked --
        ``walk_repo`` also shells out to git (``git ls-files``, for file
        discovery) and must keep working normally, or this would stop
        testing coupling's containment and start testing an unrelated
        walker failure instead.
        """
        real_run = subprocess.run

        def fake_run(cmd, *args, **kwargs):
            if "log" in cmd:
                raise subprocess.CalledProcessError(128, cmd)
            return real_run(cmd, *args, **kwargs)

        monkeypatch.setattr(subprocess, "run", fake_run)

        graph, result = run_pipeline(tmp_repo)

        assert result.coupled_pairs == 0
        assert graph.get_relationships_by_type(RelType.COUPLED_WITH) == []

    def test_unexpected_exception_still_propagates(
        self, tmp_repo: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An exception type parse_git_log does NOT already catch must still
        crash run_pipeline, exactly as it did when process_coupling called
        parse_git_log synchronously -- the Future captures it and
        ``future.result()`` re-raises it in "Analyzing git history" rather than
        silently swallowing an unexpected bug.

        Only the coupling phase's ``git log`` invocation is faked, for the
        same reason as ``test_git_failure_is_contained`` above: ``git
        ls-files`` (file discovery) must keep working so this test actually
        exercises coupling's re-raise path and not an unrelated walker
        failure that happens to raise the same exception type.
        """
        real_run = subprocess.run

        class _BoomError(RuntimeError):
            pass

        def fake_run(cmd, *args, **kwargs):
            if "log" in cmd:
                raise _BoomError("simulated unexpected subprocess failure")
            return real_run(cmd, *args, **kwargs)

        monkeypatch.setattr(subprocess, "run", fake_run)

        with pytest.raises(_BoomError):
            run_pipeline(tmp_repo)

    def test_intermediate_phase_failure_shuts_down_executor(
        self, tmp_repo: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A crash in a CPU phase (before the git-log join) must still propagate
        AND leave no orphaned git-log worker thread — the try/finally shuts the
        single-use executor down so a non-daemon worker can't linger and block
        interpreter exit (review F4/F12)."""
        import synaptiq.core.ingestion.pipeline as pipeline_module

        class _PhaseBoomError(RuntimeError):
            pass

        def boom(_graph):
            raise _PhaseBoomError("simulated community-detection failure")

        # Fail an intermediate phase that runs AFTER the git-log future is
        # submitted but is otherwise unrelated to coupling.
        monkeypatch.setattr(pipeline_module, "process_communities", boom)

        with pytest.raises(_PhaseBoomError):
            run_pipeline(tmp_repo)

        # The finite git-log subprocess finishes and, with the executor shut
        # down (wait=False), its worker exits shortly after. Poll until no
        # synaptiq-gitlog thread remains: a lingering one would mean the
        # executor was never reaped.
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if not any(t.name.startswith("synaptiq-gitlog") for t in threading.enumerate()):
                break
            time.sleep(0.02)
        lingering = [t.name for t in threading.enumerate() if t.name.startswith("synaptiq-gitlog")]
        assert lingering == [], f"orphaned git-log worker thread(s): {lingering}"


# ---------------------------------------------------------------------------
# Function-valued object properties
# ---------------------------------------------------------------------------

_TS_OBJECT_FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "ts_object_properties"


def _copy_ts_object_fixture(tmp_path: Path) -> Path:
    import shutil

    repo = tmp_path / "repo"
    shutil.copytree(_TS_OBJECT_FIXTURE, repo)
    return repo


def test_impact_passes_through_object_property_symbol(
    tmp_path: Path, storage: LadybugBackend
) -> None:
    repo = _copy_ts_object_fixture(tmp_path)
    run_pipeline(repo, storage, skip_embeddings=True)

    hits = storage.traverse_with_depth(
        "function:packages/auth/subscription-sync.ts:upsertSubscriptionFromStripe", 4
    )
    by_id = {h.node.id: h for h in hits}
    on_event = by_id["method:packages/auth/plugin.ts:plugin.onEvent"]
    assert on_event.depth == 1
    registrar = by_id["function:packages/auth/plugin.ts:createStripeAuthPlugin"]
    assert (registrar.depth, registrar.role) == (2, "register")
    # ...and on past the registrar to its own caller.
    assert by_id["function:packages/auth/index.ts:buildAuth"].depth == 3


def test_incremental_edit_keeps_object_property_graph_equivalent(tmp_path: Path) -> None:
    from synaptiq.core.ingestion.pipeline import run_incremental, stamp_full_manifest
    from tests.core import incremental_equivalence_utils as equiv

    repo = _copy_ts_object_fixture(tmp_path)
    inc = LadybugBackend()
    inc.initialize(tmp_path / "inc_db")
    oracle = LadybugBackend()
    oracle.initialize(tmp_path / "oracle_db")
    try:
        graph, _ = run_pipeline(repo, None, skip_embeddings=True)
        inc.bulk_load(graph)
        stamp_full_manifest(inc, graph, tool_version="test", git_head=None)

        plugin = repo / "packages/auth/plugin.ts"
        plugin.write_text(
            plugin.read_text().replace(
                "          break;\n        default:",
                "          break;\n        case \"x\":\n          await checkMembership(event);\n"
                "          break;\n        default:",
            )
        )
        outcome = run_incremental(
            repo, inc, tool_version="test", git_head=None, now=None, apply=True
        )
        assert outcome.full_rebuild_required is False
        inc_graph = inc.load_graph()

        full, _ = run_pipeline(repo, None, skip_embeddings=True)
        oracle.bulk_load(full)
        equiv.assert_strict_equivalence(inc_graph, oracle.load_graph(), context="object methods")

        on_event = inc_graph.get_node("method:packages/auth/plugin.ts:plugin.onEvent")
        assert on_event is not None and on_event.is_dead is False
        assert inc_graph.has_incoming(
            "function:packages/auth/plugin.ts:checkMembership", RelType.CALLS
        )
    finally:
        inc.close()
        oracle.close()


def test_incremental_bare_call_never_resolves_to_carried_object_property(
    tmp_path: Path,
) -> None:
    """Carried files enter the incremental graph as id-only stubs; the bare-name
    filter must still skip their object-literal members, like a full build."""
    from synaptiq.core.ingestion.pipeline import run_incremental, stamp_full_manifest
    from tests.core import incremental_equivalence_utils as equiv

    repo = _copy_ts_object_fixture(tmp_path)
    caller = repo / "apps/server/status.ts"
    caller.write_text("export function poll() {\n  return getStripeBillingStatus();\n}\n")
    inc = LadybugBackend()
    inc.initialize(tmp_path / "inc_db")
    oracle = LadybugBackend()
    oracle.initialize(tmp_path / "oracle_db")
    try:
        graph, _ = run_pipeline(repo, None, skip_embeddings=True)
        inc.bulk_load(graph)
        stamp_full_manifest(inc, graph, tool_version="test", git_head=None)

        caller.write_text(caller.read_text() + "// touched\n")
        outcome = run_incremental(
            repo, inc, tool_version="test", git_head=None, now=None, apply=True
        )
        assert outcome.full_rebuild_required is False
        inc_graph = inc.load_graph()

        full, _ = run_pipeline(repo, None, skip_embeddings=True)
        oracle.bulk_load(full)
        equiv.assert_strict_equivalence(inc_graph, oracle.load_graph(), context="object methods")
        target = "method:apps/server/billing.ts:billingRouter.getStripeBillingStatus"
        assert not any(
            r.target == target and r.source.startswith("function:apps/server/status.ts")
            for r in inc_graph.get_relationships_by_type(RelType.CALLS)
        )
    finally:
        inc.close()
        oracle.close()


class TestWriteMetaAtomic:
    """meta.json is replaced atomically."""

    @staticmethod
    def _result():
        from synaptiq.core.ingestion.pipeline import PipelineResult

        result = PipelineResult()
        result.files = 3
        return result

    def test_write_meta_replaces_atomically(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import os as _os

        replaced: list[tuple[str, str]] = []
        real_replace = _os.replace

        def _replace(src, dst):
            replaced.append((str(src), str(dst)))
            real_replace(src, dst)

        monkeypatch.setattr("os.replace", _replace)
        write_meta(tmp_path, tmp_path, self._result())
        assert len(replaced) == 1
        src, dst = replaced[0]
        assert Path(dst) == tmp_path / "meta.json"
        assert Path(src).parent == tmp_path
        assert json.loads((tmp_path / "meta.json").read_text())["stats"]["files"] == 3
        assert sorted(p.name for p in tmp_path.iterdir()) == ["meta.json"]

    def test_write_meta_failure_keeps_old_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "meta.json").write_text('{"old": true}\n', encoding="utf-8")

        def _fail(_fd):
            raise OSError("disk full")

        monkeypatch.setattr("os.fsync", _fail)
        with pytest.raises(OSError):
            write_meta(tmp_path, tmp_path, self._result())
        assert json.loads((tmp_path / "meta.json").read_text()) == {"old": True}
        assert sorted(p.name for p in tmp_path.iterdir()) == ["meta.json"]
