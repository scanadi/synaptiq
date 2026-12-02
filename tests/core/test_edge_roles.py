"""Tests for switch-case tokens in CALLS provenance roles."""

from __future__ import annotations

from pathlib import Path

import pytest

from synaptiq.core.graph.edge_roles import (
    CASE_LABEL_MAX_KEYS,
    case_role,
    merge_roles,
    parse_roles,
    role_label,
)
from synaptiq.core.graph.graph import KnowledgeGraph
from synaptiq.core.graph.model import GraphNode, GraphRelationship, NodeLabel, RelType


def test_case_role_sorts_and_dedups_keys() -> None:
    assert case_role("e.type", ["b", "a", "b"]) == "case[e.type]:a|b"
    assert case_role("e?.type", ["x"]) == "case[e?.type]:x"


@pytest.mark.parametrize(
    ("discriminant", "keys"),
    [
        ("kindOf(e)", ["a"]),
        ("e[0].type", ["a"]),
        ("e.type", []),
        ("e.type", [""]),
        ("e.type", ["a;b", "c|d", "line\nbreak"]),
    ],
)
def test_case_role_without_label(discriminant: str, keys: list[str]) -> None:
    assert case_role(discriminant, keys) == ""


def test_case_role_drops_only_reserved_keys() -> None:
    assert case_role("t", ["ok", "bad;key"]) == "case[t]:ok"


def test_merge_folds_case_tokens_per_discriminant() -> None:
    merged = merge_roles("case[e.type]:b", "case[e.type]:a", "", "case[x]:z", "rest")
    assert merged == "case[e.type]:a|b;case[x]:z;direct;rest"
    # Canonical and idempotent: re-merging or re-parsing changes nothing.
    assert merge_roles(merged) == merged
    assert merge_roles(merged, "case[e.type]:a") == merged
    assert ";".join(parse_roles(merged)) == merged
    # A case label never hides an unconditional call, and a lone case has none.
    assert merge_roles("case[t]:k") == "case[t]:k"
    assert merge_roles("case[t]:k", "").endswith(";direct")


def test_role_label_truncates_long_key_lists() -> None:
    keys = [f"k{i}" for i in range(CASE_LABEL_MAX_KEYS + 3)]
    label = role_label(case_role("e.type", keys))
    shown = "|".join(sorted(keys)[:CASE_LABEL_MAX_KEYS])
    assert label == f"case e.type = {shown} (and 3 more)"
    assert role_label(case_role("e.type", ["a", "b", "c"])) == "case e.type = a|b|c"
    assert role_label("case[t]:a;direct;rest") == "case t = a+call+REST"


def test_case_label_survives_generic_kind_detail_labels() -> None:
    """Case tokens keep their own label next to ``kind:detail`` tokens (tRPC)."""
    assert role_label("case[e.type]:a|b") == "case e.type = a|b"
    assert role_label("case[e.type]:a|b;trpc:billing.getX") == (
        "case e.type = a|b+tRPC billing.getX"
    )
    assert role_label("register;trpc:billing.getX") == "registered+tRPC billing.getX"


def test_case_role_round_trips_through_storage(tmp_path: Path) -> None:
    from synaptiq.core.storage.ladybug_backend import LadybugBackend

    role = case_role(
        "evt.type", [*(f"k{i:03d}" for i in range(70)), 'quo"te', "co,mma", "co:lon", "br]:ack"]
    )
    graph = KnowledgeGraph()
    for name in ("a", "b"):
        graph.add_node(
            GraphNode(
                id=f"function:m.ts:{name}",
                label=NodeLabel.FUNCTION,
                name=name,
                file_path="m.ts",
                start_line=1,
                end_line=2,
            )
        )
    graph.add_relationship(
        GraphRelationship(
            id="calls:a->b",
            type=RelType.CALLS,
            source="function:m.ts:a",
            target="function:m.ts:b",
            properties={"confidence": 1.0, "role": role},
        )
    )
    backend = LadybugBackend()
    backend.initialize(tmp_path / "db")
    try:
        backend.bulk_load(graph)
        rows = backend.execute_raw(
            "MATCH (a)-[r:CodeRelation]->(b) WHERE r.rel_type = 'calls' RETURN r.role"
        )
        assert rows == [[role]]
        assert parse_roles(rows[0][0]) == (role,)
    finally:
        backend.close()


def test_role_label_renders_every_provenance_kind() -> None:
    """Generic ``kind:detail`` tokens (tRPC) and keyed tokens share one labeller."""
    from synaptiq.core.graph.edge_roles import role_label

    assert role_label("") == "call"
    assert role_label("rest") == "REST"
    assert role_label("register") == "registered"
    assert role_label("trpc:billing.getX") == "tRPC billing.getX"
    assert role_label("case[e.type]:a|b") == "case e.type = a|b"
    assert role_label("msg[type]:k") == "message type=k"
    assert role_label("lookup[toolHandlers]:k") == 'registry toolHandlers["k"]'
    assert role_label("registry[jobs]:k") == "registered jobs = k"
    assert role_label("direct;trpc:a.b") == "call+tRPC a.b"


def test_stored_case_keys_are_capped_with_marker() -> None:
    """A discriminant stores at most MAX_STORED_KEYS keys plus a marker."""
    from synaptiq.core.graph import edge_roles as er

    cap = er.MAX_STORED_KEYS
    keys = [f"k{i:03d}" for i in range(cap + 30)]
    built = case_role("e.type", keys)
    stored = built.split(":", 1)[1].split("|")
    assert stored == sorted(keys)[:cap] + [er.TRUNCATED_KEY]
    # Merging in any order (and re-merging) gives the cap of the full sorted union.
    half_a = case_role("e.type", keys[: cap // 2] + keys[cap:])
    half_b = case_role("e.type", keys[cap // 2 : cap])
    assert merge_roles(half_a, half_b) == merge_roles(half_b, half_a) == built
    assert merge_roles(built, case_role("e.type", ["k000"])) == built
    assert merge_roles(built) == built
    # A small set gains no marker; a truncated one says so in its label.
    assert er.TRUNCATED_KEY not in case_role("e.type", ["a", "b"])
    assert role_label(built).endswith("(and more)")
