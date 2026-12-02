"""Tests for linked records (business rules): parsing, resolution, storage, refresh."""

from __future__ import annotations

from pathlib import Path

from synaptiq.core.graph.graph import KnowledgeGraph
from synaptiq.core.graph.model import GraphNode, NodeLabel, generate_id
from synaptiq.core.ingestion.pipeline import (
    build_full_index,
    commit_full_index,
    run_incremental,
    run_pipeline,
    stamp_full_manifest,
)
from synaptiq.core.ingestion.record_linking import (
    GraphLookup,
    link_records,
    read_stored_index,
    refresh_linked_records,
)
from synaptiq.core.records.model import (
    RESOLVED_DECLARED,
    RESOLVED_EXTERNAL,
    RESOLVED_PATH,
    RESOLVED_SYMBOL,
    UNRESOLVED,
    RecordsConfig,
    parse_record,
)
from synaptiq.core.storage.ladybug_backend import LadybugBackend
from synaptiq.mcp.tools import handle_context, handle_impact

CONFIG = """
[records]
paths = ["rules"]
label = "Rule"
id_prefix = "br:"
link_types = ["depends_on", "overrides", "supersedes", "independent_of"]
independent_link_types = ["independent_of"]
"""

BILLING = (
    "LIMIT = 5\n"
    "\n\n"
    "def is_gratis(org):\n"
    "    return org == 'gratis'\n"
    "\n\n"
    "def entitled(org):\n"
    "    return is_gratis(org)\n"
)
OTHER = "def is_gratis(org):\n    return False\n"


def _rule(rule_id: str, governs: list[str], links: str = "", statement: str = "x") -> str:
    anchors = "".join(f"  - {g}\n" for g in governs)
    return (
        "---\n"
        f"id: {rule_id}\n"
        "status: proposed\n"
        "disputed: false\n"
        f"governs:\n{anchors}"
        f"{links}"
        "---\n\n"
        f"**Rule:** {statement}\n\n**Why:** because.\n"
    )


def _fillers(n: int) -> dict[str, str]:
    return {f"pkg/f{i}.py": f"def fn{i}():\n    return {i}\n" for i in range(n)}


def _repo(tmp_path: Path, files: dict[str, str]) -> Path:
    root = tmp_path / "repo"
    for rel, content in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    return root


def _base_files() -> dict[str, str]:
    return {
        "synaptiq.toml": CONFIG,
        "pkg/billing.py": BILLING,
        "pkg/other.py": OTHER,
        "rules/billing/gratis.md": _rule(
            "br:billing/gratis",
            [
                "symbol: pkg/billing.py#is_gratis",
                "symbol: pkg/billing.py#LIMIT",
                "symbol: pkg/billing.py#missing_fn",
                "column: organization.billing_status",
                "external: stripe-price\n    expects: active",
            ],
            "links:\n  depends_on:\n    - id: br:billing/entitled\n"
            "      effect: Gratis access is part of entitlement.\n",
            statement="Gratis workspaces have access.",
        ),
        "rules/billing/entitled.md": _rule(
            "br:billing/entitled", ["symbol: pkg/billing.py#entitled", "path: pkg"]
        ),
        **_fillers(12),
    }


def _index(root: Path, tmp_path: Path, name: str = "db") -> LadybugBackend:
    backend = LadybugBackend()
    backend.initialize(tmp_path / name)
    run_pipeline(root, backend, skip_embeddings=True)
    return backend


def _node(storage: LadybugBackend, node_id: str) -> GraphNode:
    node = storage.get_node(node_id)
    assert node is not None
    return node


def test_parse_record_rejects_aliases_and_non_scalar_fields():
    config = RecordsConfig(
        paths=("rules",), label="Rule", id_prefix="br:", link_types=("depends_on",)
    )
    warnings: list[str] = []
    bomb = "---\nid: br:billing/a\na: &a [x, x, x]\nb: [*a, *a, *a]\n---\n\n**Rule:** A.\n"
    assert parse_record("rules/billing/a.md", bomb, config, warnings) is None
    assert any("invalid YAML frontmatter" in w for w in warnings)
    warnings.clear()
    text = "---\nid: br:billing/a\nstatus: [accepted, proposed]\n---\n\n**Rule:** A.\n"
    record = parse_record("rules/billing/a.md", text, config, warnings)
    assert record is not None
    assert record.status == ""


def test_parse_record_reads_links_anchors_and_statement():
    config = RecordsConfig(
        paths=("rules",), label="Rule", id_prefix="br:", link_types=("depends_on", "independent_of")
    )
    warnings: list[str] = []
    text = _rule(
        "br:billing/a",
        ["symbol: x.ts#f", "external: stripe\n    expects: exists"],
        "links:\n  depends_on:\n    - id: br:billing/b\n      effect: B changes A.\n"
        "  independent_of: [br:billing/c]\n  surprise: [br:billing/d]\n",
        statement="A holds.",
    )
    record = parse_record("rules/billing/a.md", text, config, warnings)
    assert record is not None
    assert record.summary == "A holds."
    assert [(a.kind, a.value, a.expects) for a in record.anchors] == [
        ("symbol", "x.ts#f", ""),
        ("external", "stripe", "exists"),
    ]
    assert [(link.link_type, link.target, link.effect) for link in record.links] == [
        ("depends_on", "br:billing/b", "B changes A."),
        ("independent_of", "br:billing/c", ""),
    ]
    assert warnings == ["br:billing/a: unknown link type 'surprise' (not in synaptiq.toml)"]


def test_without_config_records_are_off(tmp_path):
    files = _base_files()
    del files["synaptiq.toml"]
    root = _repo(tmp_path, files)
    storage = _index(root, tmp_path)
    try:
        assert read_stored_index(storage) is None
        node = _node(storage, "function:pkg/billing.py:is_gratis")
        assert "Governing" not in handle_context(storage, "entitled")
        assert handle_impact(storage, node.name).startswith("Impact analysis")
    finally:
        storage.close()


def test_anchor_resolution_on_path_plus_name(tmp_path):
    root = _repo(tmp_path, _base_files())
    graph, result = run_pipeline(root, None, skip_embeddings=True)
    index = result.linked_records
    assert index is not None
    gratis = next(r for r in index.records if r.record_id == "br:billing/gratis")
    by_value = {a.value: a.targets for a in gratis.anchors}

    assert [(t.resolution, t.node_id) for t in by_value["pkg/billing.py#is_gratis"]] == [
        (RESOLVED_SYMBOL, "function:pkg/billing.py:is_gratis")
    ]
    assert [(t.resolution, t.node_id) for t in by_value["pkg/billing.py#LIMIT"]] == [
        (RESOLVED_DECLARED, generate_id(NodeLabel.FILE, "pkg/billing.py"))
    ]
    assert by_value["pkg/billing.py#missing_fn"][0].resolution == UNRESOLVED
    assert by_value["organization.billing_status"][0].resolution == RESOLVED_EXTERNAL
    assert by_value["stripe-price"][0].resolution == RESOLVED_EXTERNAL

    entitled = next(r for r in index.records if r.record_id == "br:billing/entitled")
    path_targets = next(a for a in entitled.anchors if a.kind == "path").targets
    assert {t.resolution for t in path_targets} == {RESOLVED_PATH}
    assert generate_id(NodeLabel.FILE, "pkg/other.py") in {t.node_id for t in path_targets}

    assert index.warnings == [
        "br:billing/gratis: symbol anchor pkg/billing.py#missing_fn "
        "matches no indexed symbol or file"
    ]
    assert index.unresolved_count == 1
    assert graph.linked_records is index


def test_context_and_impact_print_governing_rules(tmp_path):
    root = _repo(tmp_path, _base_files())
    storage = _index(root, tmp_path)
    try:
        context = handle_context(storage, "entitled")
        assert "Governing rules (1):" in context
        assert "br:billing/entitled (proposed)  via symbol: pkg/billing.py#entitled" in context

        other = _node(storage, "function:pkg/other.py:is_gratis")
        from synaptiq.core.records.query import governing_lines

        other_lines = "\n".join(governing_lines(storage, other))
        assert "br:billing/gratis" not in other_lines
        assert "br:billing/entitled" in other_lines

        impact = handle_impact(storage, "entitled")
        assert impact.startswith("No upstream callers found for 'entitled'.")
        assert "br:billing/entitled" in impact
    finally:
        storage.close()


def test_records_survive_commit_full_index(tmp_path):
    root = _repo(tmp_path, _base_files())
    storage = LadybugBackend()
    storage.initialize(tmp_path / "db")
    try:
        graph, embeddings, result = build_full_index(root, skip_embeddings=True, tier="quality")
        commit_full_index(storage, graph, embeddings)
        stored = read_stored_index(storage)
        assert stored is not None
        assert sorted(r.record_id for r in stored.records) == [
            "br:billing/entitled",
            "br:billing/gratis",
        ]
        assert result.linked_records is not None
    finally:
        storage.close()


def test_rule_only_edit_refreshes_on_incremental(tmp_path):
    root = _repo(tmp_path, _base_files())
    storage = LadybugBackend()
    storage.initialize(tmp_path / "db")
    try:
        graph, _ = run_pipeline(root, None, skip_embeddings=True)
        storage.bulk_load(graph)
        stamp_full_manifest(storage, graph, tool_version="test", git_head="head0")

        (root / "rules/billing/entitled.md").write_text(
            _rule("br:billing/entitled", ["symbol: pkg/other.py#is_gratis"]), encoding="utf-8"
        )
        outcome = run_incremental(
            root, storage, tool_version="test", git_head="head0", check_consolidation=False
        )

        assert outcome.full_rebuild_required is False
        assert outcome.changed_files == 0
        assert outcome.linked_records is not None
        assert outcome.linked_records.changed_files == 1
        stored = read_stored_index(storage)
        assert stored is not None
        entitled = next(r for r in stored.records if r.record_id == "br:billing/entitled")
        assert [t.node_id for a in entitled.anchors for t in a.targets] == [
            "function:pkg/other.py:is_gratis"
        ]

        from synaptiq.core.records.query import governing_lines

        other = _node(storage, "function:pkg/other.py:is_gratis")
        assert "Governing" not in handle_context(storage, "entitled")
        before = governing_lines(storage, other)
        refresh_linked_records(root, storage)
        refresh_linked_records(root, storage)
        assert "Governing" not in handle_context(storage, "entitled")
        after = governing_lines(storage, other)
        assert before == after
        assert "  -> br:billing/entitled (proposed)  via symbol: pkg/other.py#is_gratis" in after
    finally:
        storage.close()


def test_code_edit_reresolves_anchor_on_incremental(tmp_path):
    root = _repo(tmp_path, _base_files())
    storage = LadybugBackend()
    storage.initialize(tmp_path / "db")
    try:
        graph, _ = run_pipeline(root, None, skip_embeddings=True)
        storage.bulk_load(graph)
        stamp_full_manifest(storage, graph, tool_version="test", git_head="head0")

        (root / "pkg/billing.py").write_text(
            BILLING.replace("def entitled(", "def is_entitled("), encoding="utf-8"
        )
        outcome = run_incremental(
            root, storage, tool_version="test", git_head="head0", check_consolidation=False
        )

        assert outcome.full_rebuild_required is False
        assert outcome.linked_records is not None
        assert any("pkg/billing.py#entitled" in w for w in outcome.linked_records.warnings)
    finally:
        storage.close()


def test_link_records_graph_lookup_ignores_same_name_elsewhere(tmp_path):
    root = _repo(
        tmp_path,
        {
            "synaptiq.toml": CONFIG,
            "rules/a/one.md": _rule("br:a/one", ["symbol: pkg/other.py#is_gratis"]),
        },
    )
    graph = KnowledgeGraph()
    for path in ("pkg/billing.py", "pkg/other.py"):
        graph.add_node(
            GraphNode(
                id=generate_id(NodeLabel.FUNCTION, path, "is_gratis"),
                label=NodeLabel.FUNCTION,
                name="is_gratis",
                file_path=path,
            )
        )
    index = link_records(root, GraphLookup(graph))
    assert index is not None
    assert [t.node_id for t in index.records[0].anchors[0].targets] == [
        "function:pkg/other.py:is_gratis"
    ]


def test_failing_refresh_does_not_break_incremental_apply(tmp_path, monkeypatch):
    root = _repo(tmp_path, _base_files())
    storage = LadybugBackend()
    storage.initialize(tmp_path / "db")
    try:
        graph, _ = run_pipeline(root, None, skip_embeddings=True)
        storage.bulk_load(graph)
        stamp_full_manifest(storage, graph, tool_version="test", git_head="head0")

        def boom(*_args, **_kwargs):
            raise FileNotFoundError("rule file vanished")

        monkeypatch.setattr("synaptiq.core.ingestion.record_linking.link_records", boom)
        outcome = run_incremental(
            root, storage, tool_version="test", git_head="head0", check_consolidation=False
        )

        assert outcome.full_rebuild_required is False
        assert outcome.linked_records is None
        assert storage.read_manifest() is not None
    finally:
        storage.close()


def test_record_folders_cannot_leave_the_repository(tmp_path):
    import pytest

    from synaptiq.core.records.model import (
        RecordsConfigError,
        discover_record_files,
        load_config,
    )

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.md").write_text("---\nid: br:x/secret\n---\n", encoding="utf-8")
    repo = tmp_path / "repo"
    (repo / "rules").mkdir(parents=True)
    (repo / "rules" / "own.md").write_text("---\nid: br:x/own\n---\n", encoding="utf-8")
    (repo / "rules" / "link.md").symlink_to(outside / "secret.md")
    (repo / "rules" / "dir").symlink_to(outside, target_is_directory=True)

    (repo / "synaptiq.toml").write_text('[records]\npaths = ["../outside"]\n', encoding="utf-8")
    with pytest.raises(RecordsConfigError):
        load_config(repo)

    (repo / "synaptiq.toml").write_text('[records]\npaths = ["rules"]\n', encoding="utf-8")
    config = load_config(repo)
    assert config is not None
    assert discover_record_files(repo, config) == ["rules/own.md"]
