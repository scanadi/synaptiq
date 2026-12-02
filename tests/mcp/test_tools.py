"""Tests for Synaptiq MCP tool handlers.

All tests mock the storage backend to avoid needing a real database.
Each tool handler is tested for both success and edge-case paths.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest

from synaptiq.core.graph.model import GraphNode, NodeLabel
from synaptiq.core.storage.base import SearchResult, TraversalHit
from synaptiq.mcp.tools import (
    handle_context,
    handle_cypher,
    handle_dead_code,
    handle_detect_changes,
    handle_impact,
    handle_list_repos,
    handle_query,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_storage():
    """Create a mock storage backend with common default return values."""
    storage = MagicMock()
    storage.fts_search.return_value = [
        SearchResult(
            node_id="function:src/auth.py:validate",
            score=1.0,
            node_name="validate",
            file_path="src/auth.py",
            label="function",
            snippet="def validate(user): ...",
        ),
    ]
    storage.get_node.return_value = GraphNode(
        id="function:src/auth.py:validate",
        label=NodeLabel.FUNCTION,
        name="validate",
        file_path="src/auth.py",
        start_line=10,
        end_line=30,
    )
    storage.get_callers.return_value = []
    storage.get_callees.return_value = []
    storage.get_callers_with_confidence.return_value = []
    storage.get_callees_with_confidence.return_value = []
    storage.get_type_refs.return_value = []
    storage.vector_search.return_value = []
    storage.traverse.return_value = []
    storage.traverse_with_depth.return_value = []
    storage.execute_raw.return_value = []
    return storage


@pytest.fixture
def mock_storage_with_relations(mock_storage):
    """Storage mock with callers, callees, and type refs populated."""
    _caller = GraphNode(
        id="function:src/routes/auth.py:login_handler",
        label=NodeLabel.FUNCTION,
        name="login_handler",
        file_path="src/routes/auth.py",
        start_line=12,
        end_line=40,
    )
    _callee = GraphNode(
        id="function:src/auth/crypto.py:hash_password",
        label=NodeLabel.FUNCTION,
        name="hash_password",
        file_path="src/auth/crypto.py",
        start_line=5,
        end_line=20,
    )
    mock_storage.get_callers.return_value = [_caller]
    mock_storage.get_callees.return_value = [_callee]
    mock_storage.get_callers_with_confidence.return_value = [(_caller, 1.0)]
    mock_storage.get_callees_with_confidence.return_value = [(_callee, 1.0)]
    mock_storage.get_type_refs.return_value = [
        GraphNode(
            id="class:src/models.py:User",
            label=NodeLabel.CLASS,
            name="User",
            file_path="src/models.py",
            start_line=1,
            end_line=50,
        ),
    ]
    return mock_storage


# ---------------------------------------------------------------------------
# 1. synaptiq_list_repos
# ---------------------------------------------------------------------------


class TestHandleListRepos:
    def test_no_registry_dir(self, tmp_path):
        """Returns 'no repos' message when registry directory does not exist."""
        result = handle_list_repos(registry_dir=tmp_path / "nonexistent")
        assert "No indexed repositories found" in result

    def test_empty_registry_dir(self, tmp_path):
        """Returns 'no repos' message when registry directory is empty."""
        registry = tmp_path / "repos"
        registry.mkdir()
        result = handle_list_repos(registry_dir=registry)
        assert "No indexed repositories found" in result

    def test_with_repos(self, tmp_path):
        """Returns formatted repo list when meta.json files are present."""
        registry = tmp_path / "repos"
        repo_dir = registry / "my-project"
        repo_dir.mkdir(parents=True)
        meta = {
            "name": "my-project",
            "path": "/home/user/my-project",
            "stats": {
                "files": 25,
                "symbols": 150,
                "relationships": 200,
            },
        }
        (repo_dir / "meta.json").write_text(json.dumps(meta))

        result = handle_list_repos(registry_dir=registry)
        assert "my-project" in result
        assert "150" in result
        assert "200" in result
        assert "Indexed repositories (1)" in result


# ---------------------------------------------------------------------------
# 2. synaptiq_query
# ---------------------------------------------------------------------------


class TestHandleQuery:
    def test_returns_results(self, mock_storage):
        """Successful query returns formatted results."""
        result = handle_query(mock_storage, "validate")
        assert "validate" in result
        assert "Function" in result
        assert "src/auth.py" in result
        assert "Next:" in result

    def test_no_results(self, mock_storage):
        """Empty search returns no-results message."""
        mock_storage.fts_search.return_value = []
        mock_storage.vector_search.return_value = []
        result = handle_query(mock_storage, "nonexistent")
        assert "No results found" in result

    def test_snippet_included(self, mock_storage):
        """Search results include snippet text."""
        result = handle_query(mock_storage, "validate")
        assert "def validate" in result

    def test_custom_limit(self, mock_storage):
        """Limit parameter is passed through to hybrid_search."""
        handle_query(mock_storage, "validate", limit=5)
        # hybrid_search calls fts_search with candidate_limit = limit * 3
        mock_storage.fts_search.assert_called_once_with("validate", limit=15)


# ---------------------------------------------------------------------------
# 2b. _get_query_embedding tier resolution (W4.4)
# ---------------------------------------------------------------------------


class TestGetQueryEmbedding:
    """_get_query_embedding resolves the tier from storage.data_dir and
    encodes the query with the matching model — an index built with "fast"
    must never be queried with "quality" vectors, and vice versa."""

    def test_uses_default_tier_when_data_dir_none(self, monkeypatch):
        from synaptiq.mcp.tools import _get_query_embedding

        calls = []
        monkeypatch.setattr(
            "synaptiq.core.embeddings.embedder.encode_query",
            lambda tier, text: calls.append((tier, text)) or [0.1] * 384,
        )
        storage = MagicMock()
        storage.data_dir = None

        result = _get_query_embedding("hello", storage)

        assert result == [0.1] * 384
        assert calls == [("quality", "hello")]

    def test_uses_tier_persisted_in_meta_json(self, tmp_path, monkeypatch):
        from synaptiq.mcp.tools import _get_query_embedding

        (tmp_path / "meta.json").write_text(json.dumps({"stats": {"embedding_model": "fast"}}))
        calls = []
        monkeypatch.setattr(
            "synaptiq.core.embeddings.embedder.encode_query",
            lambda tier, text: calls.append((tier, text)) or [0.2] * 256,
        )
        storage = MagicMock()
        storage.data_dir = tmp_path

        result = _get_query_embedding("hello", storage)

        assert result == [0.2] * 256
        assert calls == [("fast", "hello")]

    def test_storage_without_data_dir_falls_back_to_default_tier(self, monkeypatch):
        """A backend that doesn't expose `data_dir` at all — duck-typed,
        not every StorageBackend implementation has a filesystem concept —
        must not crash; getattr(..., None) degrades to the default tier."""
        from synaptiq.mcp.tools import _get_query_embedding

        class _NoDataDirStorage:
            pass

        calls = []
        monkeypatch.setattr(
            "synaptiq.core.embeddings.embedder.encode_query",
            lambda tier, text: calls.append(tier) or [0.3],
        )

        result = _get_query_embedding("hello", _NoDataDirStorage())

        assert result == [0.3]
        assert calls == ["quality"]

    def test_returns_none_on_encode_failure(self, monkeypatch):
        from synaptiq.mcp.tools import _get_query_embedding

        def _boom(tier, text):
            raise RuntimeError("model unavailable")

        monkeypatch.setattr("synaptiq.core.embeddings.embedder.encode_query", _boom)
        storage = MagicMock()
        storage.data_dir = None

        assert _get_query_embedding("hello", storage) is None


# ---------------------------------------------------------------------------
# 2c. handle_query surfaces the vector-search dimension guard (W4.4)
# ---------------------------------------------------------------------------


class TestHandleQueryDimensionMismatch:
    """storage.vector_search raises RuntimeError on a tier/dimension
    mismatch (see LadybugBackend) — handle_query must surface it as the
    tool's text result rather than letting it propagate, matching
    handle_cypher's existing error-to-text pattern."""

    def test_dimension_mismatch_becomes_friendly_text(self, mock_storage, monkeypatch):
        monkeypatch.setattr("synaptiq.mcp.tools._get_query_embedding", lambda q, s: [0.1] * 384)
        mock_storage.vector_search.side_effect = RuntimeError(
            "Query embedding is 384-dim but the stored index holds 256-dim vectors "
            "(it was likely built with a different --embedding-model tier). "
            "Re-run `synaptiq analyze` to rebuild the index, or query with the "
            "matching tier."
        )

        result = handle_query(mock_storage, "validate")

        assert "384-dim" in result
        assert "256-dim" in result
        assert "synaptiq analyze" in result

    def test_no_embedding_never_reaches_vector_search(self, mock_storage, monkeypatch):
        """When the query embedding itself is unavailable (None), hybrid
        search must not even attempt vector_search — keyword-only results,
        no mismatch possible."""
        monkeypatch.setattr("synaptiq.mcp.tools._get_query_embedding", lambda q, s: None)

        handle_query(mock_storage, "validate")

        mock_storage.vector_search.assert_not_called()


# ---------------------------------------------------------------------------
# 3. synaptiq_context
# ---------------------------------------------------------------------------


class TestHandleContext:
    def test_basic_context(self, mock_storage):
        """Returns symbol name, file, and line range."""
        result = handle_context(mock_storage, "validate")
        assert "Symbol: validate (Function)" in result
        assert "src/auth.py:10-30" in result
        assert "Next:" in result

    def test_not_found_fts_empty(self, mock_storage):
        """Returns not-found message when FTS returns nothing."""
        mock_storage.exact_name_search.return_value = []
        mock_storage.fts_search.return_value = []
        result = handle_context(mock_storage, "nonexistent")
        assert "not found" in result.lower()

    def test_not_found_node_none(self, mock_storage):
        """Returns not-found message when get_node returns None."""
        mock_storage.get_node.return_value = None
        result = handle_context(mock_storage, "validate")
        assert "not found" in result.lower()

    def test_with_callers_callees_type_refs(self, mock_storage_with_relations):
        """Full context includes callers, callees, and type refs."""
        result = handle_context(mock_storage_with_relations, "validate")
        assert "Callers (1):" in result
        assert "login_handler" in result
        assert "Callees (1):" in result
        assert "hash_password" in result
        assert "Type references (1):" in result
        assert "User" in result

    def test_dead_code_flag(self, mock_storage):
        """Dead code status is shown when is_dead is True."""
        mock_storage.get_node.return_value = GraphNode(
            id="function:src/old.py:deprecated",
            label=NodeLabel.FUNCTION,
            name="deprecated",
            file_path="src/old.py",
            start_line=1,
            end_line=5,
            is_dead=True,
        )
        result = handle_context(mock_storage, "deprecated")
        assert "DEAD CODE" in result


# ---------------------------------------------------------------------------
# 4. synaptiq_impact
# ---------------------------------------------------------------------------


class TestHandleImpact:
    def test_no_downstream(self, mock_storage):
        """Returns no-dependencies message when traverse is empty."""
        result = handle_impact(mock_storage, "validate")
        assert "No upstream callers found" in result or "No downstream dependencies" in result

    def test_with_affected_symbols(self, mock_storage):
        """Returns formatted impact list when traverse_with_depth finds nodes."""
        _login = GraphNode(
            id="function:src/api.py:login",
            label=NodeLabel.FUNCTION,
            name="login",
            file_path="src/api.py",
            start_line=5,
            end_line=20,
        )
        _register = GraphNode(
            id="function:src/api.py:register",
            label=NodeLabel.FUNCTION,
            name="register",
            file_path="src/api.py",
            start_line=25,
            end_line=50,
        )
        mock_storage.traverse_with_depth.return_value = [
            TraversalHit(_login, 1),
            TraversalHit(_register, 2, 0.5, "", 0.5),
        ]
        result = handle_impact(mock_storage, "validate", depth=2)
        assert "Impact analysis for: validate" in result
        assert "Total: 2 symbols" in result
        assert "login" in result
        assert "register" in result
        assert "Depth: 2" in result
        assert "(confidence: 1.00, via call)" in result
        assert "(confidence: 0.50, via call) [heuristic]" in result

    def test_symbol_not_found(self, mock_storage):
        """Returns not-found when symbol does not exist."""
        mock_storage.exact_name_search.return_value = []
        mock_storage.fts_search.return_value = []
        result = handle_impact(mock_storage, "nonexistent")
        assert "not found" in result.lower()


# ---------------------------------------------------------------------------
# 5. synaptiq_dead_code
# ---------------------------------------------------------------------------


class TestHandleDeadCode:
    def test_no_dead_code(self, mock_storage):
        """Returns clean message when no dead code found."""
        result = handle_dead_code(mock_storage)
        assert "No dead code detected" in result

    def test_with_dead_code(self, mock_storage):
        """Returns formatted dead code list (delegates to get_dead_code_list)."""
        mock_storage.execute_raw.return_value = [
            ["unused_func", "src/old.py", 10],
            ["DeprecatedModel", "src/models.py", 5],
        ]
        result = handle_dead_code(mock_storage)
        assert "Dead Code Report (2 symbols)" in result
        assert "unused_func" in result
        assert "DeprecatedModel" in result

    def test_execute_raw_exception(self, mock_storage):
        """Gracefully handles storage errors."""
        mock_storage.execute_raw.side_effect = RuntimeError("DB error")
        result = handle_dead_code(mock_storage)
        assert "Could not retrieve dead code list" in result


# ---------------------------------------------------------------------------
# 6. synaptiq_detect_changes
# ---------------------------------------------------------------------------


SAMPLE_DIFF = """\
diff --git a/src/auth.py b/src/auth.py
index abc1234..def5678 100644
--- a/src/auth.py
+++ b/src/auth.py
@@ -10,5 +10,7 @@ def validate(user):
     if not user:
         return False
+    # Added new validation
+    check_permissions(user)
     return True
"""


class TestHandleDetectChanges:
    def test_parses_diff(self, mock_storage):
        """Successfully parses diff and identifies changed files."""
        # handle_detect_changes now uses execute_raw() with a Cypher query
        # to find symbols in the changed file.
        mock_storage.execute_raw.return_value = [
            ["function:src/auth.py:validate", "validate", "src/auth.py", 10, 30],
        ]

        result = handle_detect_changes(mock_storage, SAMPLE_DIFF)
        assert "src/auth.py" in result
        assert "validate" in result
        assert "Total affected symbols:" in result

    def test_empty_diff(self, mock_storage):
        """Returns message for empty diff input."""
        result = handle_detect_changes(mock_storage, "")
        assert "Empty diff provided" in result

    def test_unparseable_diff(self, mock_storage):
        """Returns message when diff contains no recognisable hunks."""
        result = handle_detect_changes(mock_storage, "just some random text")
        assert "Could not parse" in result

    def test_no_symbols_in_changed_lines(self, mock_storage):
        """Reports file but no symbols when nothing overlaps."""
        mock_storage.execute_raw.return_value = []
        result = handle_detect_changes(mock_storage, SAMPLE_DIFF)
        assert "src/auth.py" in result
        assert "no indexed symbols" in result


# ---------------------------------------------------------------------------
# 7. synaptiq_cypher
# ---------------------------------------------------------------------------


class TestHandleCypher:
    def test_returns_results(self, mock_storage):
        """Formats raw query results."""
        mock_storage.execute_raw.return_value = [
            ["validate", "src/auth.py", 10],
            ["login", "src/api.py", 5],
        ]
        result = handle_cypher(mock_storage, "MATCH (n) RETURN n.name, n.file_path, n.start_line")
        assert "Results (2 rows)" in result
        assert "validate" in result
        assert "src/api.py" in result

    def test_no_results(self, mock_storage):
        """Returns no-results message for empty query output."""
        result = handle_cypher(mock_storage, "MATCH (n:Nonexistent) RETURN n")
        assert "no results" in result.lower()

    def test_query_error(self, mock_storage):
        """Returns error message when query execution fails."""
        mock_storage.execute_raw.side_effect = RuntimeError("Syntax error")
        result = handle_cypher(mock_storage, "MATCH (n) RETURN nonexistent_fn(n)")
        assert "failed" in result.lower()
        assert "Syntax error" in result

    def test_rejects_non_read_clause(self, mock_storage):
        """Queries not starting with a read clause are rejected before execution."""
        result = handle_cypher(mock_storage, "INVALID QUERY")
        assert "rejected" in result.lower()
        mock_storage.execute_raw.assert_not_called()

    def test_rejects_ddl_and_export(self, mock_storage):
        """ALTER / EXPORT DATABASE / ATTACH are rejected by the deny-list."""
        for query in (
            "ALTER TABLE Function ADD COLUMN x STRING",
            "EXPORT DATABASE '/tmp/exfil'",
            "ATTACH 'other.db' AS other",
            "MATCH (n) WITH n CALL something() RETURN n",
        ):
            result = handle_cypher(mock_storage, query)
            assert "rejected" in result.lower(), query
        mock_storage.execute_raw.assert_not_called()

    def test_allows_fts_call(self, mock_storage):
        """Read-only CALL QUERY_FTS_INDEX passes the allow-list."""
        mock_storage.execute_raw.return_value = []
        result = handle_cypher(
            mock_storage,
            "CALL QUERY_FTS_INDEX('Function', 'function_fts', 'auth') RETURN node.id",
        )
        assert "rejected" not in result.lower()


# ---------------------------------------------------------------------------
# Resource handlers
# ---------------------------------------------------------------------------


class TestResources:
    def test_get_schema(self):
        """Schema resource returns static schema text."""
        from synaptiq.mcp.resources import get_schema

        result = get_schema()
        assert "Node Tables" in result
        assert "CodeRelation" in result
        assert "rel_type" in result
        assert "Function" in result
        assert "Module" in result
        assert "mixes_in" in result

    def test_get_overview(self, mock_storage):
        """Overview resource queries storage for stats."""
        from synaptiq.mcp.resources import get_overview

        mock_storage.execute_raw.return_value = [["Function", 42]]
        result = get_overview(mock_storage)
        assert "Synaptiq Codebase Overview" in result

    def test_get_dead_code_list(self, mock_storage):
        """Dead code resource returns formatted report."""
        from synaptiq.mcp.resources import get_dead_code_list

        mock_storage.execute_raw.return_value = [
            ["old_func", "src/old.py", 10],
        ]
        result = get_dead_code_list(mock_storage)
        assert "Dead Code Report" in result
        assert "old_func" in result

    def test_get_dead_code_list_empty(self, mock_storage):
        """Dead code resource returns clean message when empty."""
        from synaptiq.mcp.resources import get_dead_code_list

        result = get_dead_code_list(mock_storage)
        assert "No dead code detected" in result
