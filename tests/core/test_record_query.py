"""Tests for computed record links, `rules impact`, `rules unclassified` and diff output."""

from __future__ import annotations

from pathlib import Path

import pytest

from synaptiq.core.diff import StructuralDiff
from synaptiq.core.graph.graph import KnowledgeGraph
from synaptiq.core.graph.model import (
    GraphNode,
    GraphRelationship,
    NodeLabel,
    RelType,
    generate_id,
)
from synaptiq.core.ingestion.record_linking import process_record_linking, read_stored_index
from synaptiq.core.records.query import (
    TIER_CO_CHANGE,
    TIER_DEPTH2,
    TIER_SAME_FILE,
    TIER_SHARED_CALLER,
    compute_links,
    diff_record_lines,
    format_record_impact,
    format_unclassified,
)
from synaptiq.core.storage.ladybug_backend import LadybugBackend

CONFIG = """
[records]
paths = ["rules"]
label = "Rule"
id_prefix = "br:"
link_types = ["depends_on", "independent_of"]
independent_link_types = ["independent_of"]
"""


def _rule(rule_id: str, anchors: list[str], links: str = "") -> str:
    governs = "".join(f"  - {a}\n" if ": " in a else f"  - symbol: {a}\n" for a in anchors)
    return (
        f"---\nid: {rule_id}\nstatus: accepted\ndisputed: false\n"
        f"governs:\n{governs}{links}---\n\n**Rule:** {rule_id} holds.\n"
    )


class _Builder:
    def __init__(self) -> None:
        self.graph = KnowledgeGraph()
        self._edges = 0

    def file(self, path: str) -> str:
        node_id = generate_id(NodeLabel.FILE, path)
        if self.graph.get_node(node_id) is None:
            self.graph.add_node(
                GraphNode(id=node_id, label=NodeLabel.FILE, name=path, file_path=path)
            )
        return node_id

    def fn(self, path: str, name: str, lines: int = 5) -> str:
        self.file(path)
        node_id = generate_id(NodeLabel.FUNCTION, path, name)
        self.graph.add_node(
            GraphNode(
                id=node_id,
                label=NodeLabel.FUNCTION,
                name=name,
                file_path=path,
                start_line=1,
                end_line=lines,
            )
        )
        return node_id

    def edge(self, source: str, target: str, rel: RelType = RelType.CALLS) -> None:
        self._edges += 1
        self.graph.add_relationship(
            GraphRelationship(
                id=f"{rel.value}:{self._edges}", type=rel, source=source, target=target
            )
        )


@pytest.fixture
def overlap_storage(tmp_path: Path):
    """Rules wired so each computed-link tier and each exclusion has one case.

    r1 anchors a.py#f1 · r2 anchors b.py#f2 (shared caller c) · r3 anchors a.py#f3
    (same file as f1) · r4 anchors d.py#f4 (d.py co-changes with a.py) · r5 anchors
    e.py#f5 (its caller c5 is called by c: depth-2) · r6 anchors the 10-caller hub
    (also called by c) · r7/r8/r9 share f1 only through a File-node caller, an
    801-line caller and a test caller.
    """
    b = _Builder()
    f1, f2 = b.fn("a.py", "f1"), b.fn("b.py", "f2")
    b.fn("a.py", "f3")
    b.fn("d.py", "f4")
    f5, hub = b.fn("e.py", "f5"), b.fn("h.py", "hub")
    f7, f8, f9 = b.fn("g7.py", "f7"), b.fn("g8.py", "f8"), b.fn("g9.py", "f9")
    c = b.fn("c.py", "c")
    c5 = b.fn("c5.py", "c5")
    for target in (f1, f2, c5, hub):
        b.edge(c, target)
    b.edge(c5, f5)
    for i in range(9):
        b.edge(b.fn(f"hubcallers/h{i}.py", f"h{i}"), hub)
    file_caller = b.file("z.py")
    long_caller = b.fn("long.py", "long", lines=801)
    test_caller = b.fn("tests/test_x.py", "test_x")
    for caller, other in ((file_caller, f7), (long_caller, f8), (test_caller, f9)):
        b.edge(caller, f1)
        b.edge(caller, other)
    b.edge(b.file("a.py"), b.file("d.py"), RelType.COUPLED_WITH)

    root = tmp_path / "repo"
    rules = {
        "r1": (["a.py#f1"], "links:\n  independent_of: [br:t/r2]\n"),
        "r2": (
            ["b.py#f2", "column: org.status", "external: stripe-price\n    expects: active"],
            "",
        ),
        "r3": (
            ["a.py#f3"],
            "links:\n  depends_on:\n    - id: br:t/r1\n      effect: r1 feeds r3.\n",
        ),
        "r4": (["d.py#f4"], ""),
        "r5": (["e.py#f5"], ""),
        "r6": (["h.py#hub"], ""),
        "r7": (["g7.py#f7"], ""),
        "r8": (["g8.py#f8"], ""),
        "r9": (["g9.py#f9"], ""),
    }
    (root / "rules/t").mkdir(parents=True)
    (root / "synaptiq.toml").write_text(CONFIG, encoding="utf-8")
    for slug, (anchors, links) in rules.items():
        (root / f"rules/t/{slug}.md").write_text(_rule(f"br:t/{slug}", anchors, links))
    index = process_record_linking(root, b.graph)
    assert index is not None and not index.warnings

    storage = LadybugBackend()
    storage.initialize(tmp_path / "db")
    storage.bulk_load(b.graph)
    yield storage, root
    storage.close()


def _pairs(links) -> dict[frozenset[str], str]:
    return {frozenset((link.a, link.b)): link.tier for link in links}


def test_computed_links_tiers_and_exclusions(overlap_storage):
    storage, _root = overlap_storage
    index = read_stored_index(storage)
    computed = compute_links(storage, index)
    pairs = _pairs(computed.links)

    def tier(x: str, y: str) -> str | None:
        return pairs.get(frozenset((f"br:t/{x}", f"br:t/{y}")))

    assert tier("r1", "r2") == TIER_SHARED_CALLER
    assert tier("r1", "r3") == TIER_SAME_FILE
    assert tier("r1", "r4") == TIER_CO_CHANGE
    assert tier("r1", "r5") == TIER_DEPTH2
    assert tier("r1", "r6") is None
    assert tier("r1", "r7") is None
    assert tier("r1", "r8") is None
    assert tier("r1", "r9") is None
    assert computed.excluded_anchors == [("hub", 10)]
    ranks = [link.rank for link in computed.links]
    assert ranks == sorted(ranks)
    shared = next(link for link in computed.links if link.tier == TIER_SHARED_CALLER)
    assert shared.via == ["c"]


def test_unclassified_skips_written_and_independent_pairs(overlap_storage):
    storage, _root = overlap_storage
    default = format_unclassified(storage)
    assert "Tiers: shared caller 0, same file 0, co-change 2, depth-2 overlap 2" in default
    assert "Showing shared caller only; pass --all for every tier." in default
    assert "<->" not in default
    assert "Every shared caller link between rules has a written link." in default

    report = format_unclassified(storage, all_tiers=True)
    assert "br:t/r1 <-> br:t/r2" not in report
    assert "br:t/r1 <-> br:t/r3" not in report
    assert "br:t/r1 <-> br:t/r4  via a.py ~ d.py" in report
    assert "br:t/r1 <-> br:t/r5  via c" in report
    assert "Excluded anchors: hub (10)" in report


def test_rule_impact_lists_links_code_callers_tests_and_neighbors(overlap_storage):
    storage, _root = overlap_storage
    report = format_record_impact(storage, "t/r1")
    assert report.startswith("Rule: br:t/r1 (accepted)")
    assert "<- br:t/r3 depends_on this rule" in report
    assert "effect: r1 feeds r3." in report
    assert "-> independent_of br:t/r2" in report
    assert "f1 (Function) -- a.py:1" in report
    assert "- c  c.py:1" in report
    assert "tests/test_x.py:" in report
    assert "br:t/r2 -- shared caller via c  [written: independent_of]" in report
    assert "br:t/r4 -- co-change via a.py ~ d.py  [no written link]" in report
    assert format_record_impact(storage, "nope").startswith("Rule 'nope' not found")
    external = format_record_impact(storage, "br:t/r2")
    assert "External anchors (2):" in external
    assert "-> column: org.status" in external
    assert "-> external: stripe-price  (expects: active)" in external


def test_rule_impact_lists_test_caller_only_under_tests(overlap_storage):
    storage, _root = overlap_storage
    report = format_record_impact(storage, "t/r1")
    callers, _, tests = report.partition("Tests (")
    assert "test_x" not in callers
    assert "tests/test_x.py" not in callers
    assert "tests/test_x.py:" in tests
    assert "- test_x (reaches f1)" in tests


def test_diff_lists_rules_governing_changed_symbols(overlap_storage):
    _storage, root = overlap_storage
    changed = GraphNode(
        id=generate_id(NodeLabel.FUNCTION, "a.py", "f1"),
        label=NodeLabel.FUNCTION,
        name="f1",
        file_path="a.py",
    )
    same_name_elsewhere = GraphNode(
        id=generate_id(NodeLabel.FUNCTION, "zz.py", "f2"),
        label=NodeLabel.FUNCTION,
        name="f2",
        file_path="zz.py",
    )
    migration = GraphNode(
        id=generate_id(NodeLabel.FUNCTION, "mig/001.py", "up"),
        label=NodeLabel.FUNCTION,
        name="up",
        file_path="mig/001.py",
    )
    (root / "rules/t/m.md").write_text(_rule("br:t/m", ["path: mig"]), encoding="utf-8")
    diff = StructuralDiff(removed_nodes=[changed], added_nodes=[same_name_elsewhere, migration])
    lines = diff_record_lines(root, diff)
    assert lines == [
        "\nGoverning rules of changed code (2):",
        "  br:t/m (accepted): mig/001.py (added)",
        "  br:t/r1 (accepted): f1 (removed)",
    ]
    (root / "synaptiq.toml").unlink()
    assert diff_record_lines(root, diff) == []
