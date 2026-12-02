"""Cross-file links: CALLS edges joined across files from per-file facts.

REST links (HTTP client call -> endpoint handler) and dispatch links
(:mod:`~synaptiq.core.ingestion.dispatch_linking`: message producer -> case
handler, map read -> map entry) and tRPC links
(:mod:`~synaptiq.core.ingestion.trpc_linking`: client or helper call -> router
procedure) join sites in two files, so re-parsing one file
cannot recompute them alone. Dispatch joins also read the static labelled CALLS
edges (``case[...]``, ``entry[...]``) one file's parse produced. This module keeps them exact
on every build:

* :func:`collect_link_facts` stores each file's file-local facts on its File
  node (``properties["link_facts"]``). The facts ride the node, so every writer
  that upserts the File node (bulk load, incremental delta, per-file reindex)
  refreshes them.
* :func:`compute_links` joins the facts of every file into
  ``{(source, target): (role, confidence)}``. It is pure, and the full build and
  the incremental refresh both call it.
* :func:`process_cross_file_links` (full build) adds the joined edges to the
  in-memory graph, marked ``link=True``. Bulk load coalesces them with the
  static CALLS row of the same pair, merging roles and keeping the max
  confidence.
* :func:`refresh_cross_file_links` (every incremental apply, under the write
  lock) recomputes the join from the stored facts and rewrites only the CALLS
  rows whose link part changed, as one small :class:`GraphDelta`. A row's static
  part is its stored role minus link tokens, plus its confidence from the
  manifest, which never records link edges.

Precedent: ``refresh_linked_records`` also re-resolves against storage after
every apply, in ``run_incremental`` and in the watcher.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from synaptiq.core.graph.edge_roles import ROLE_REST, merge_roles, split_link_roles
from synaptiq.core.graph.graph import KnowledgeGraph
from synaptiq.core.graph.model import GraphRelationship, NodeLabel, RelType, generate_id
from synaptiq.core.ingestion.dispatch_linking import (
    LabelledEdge,
    dispatch_link_facts,
    graph_labelled_edges,
    join_dispatch_links,
)
from synaptiq.core.ingestion.rest_linking import (
    build_symbol_line_index,
    join_rest_links,
    rest_link_facts,
)
from synaptiq.core.ingestion.symbol_lookup import build_file_symbol_index
from synaptiq.core.ingestion.trpc_linking import (
    TRPC_CONFIDENCE,
    TrpcConfig,
    compute_trpc_edges,
    load_trpc_config,
    trpc_link_facts,
    trpc_role,
)
from synaptiq.core.storage.base import EdgeRef, GraphDelta

logger = logging.getLogger(__name__)

#: File-node property holding the file's link facts.
LINK_FACTS_PROPERTY = "link_facts"
#: Marker property on in-memory link edges (never recorded in the manifest).
LINK_EDGE_PROPERTY = "link"

Links = dict[tuple[str, str], tuple[str, float]]


def is_link_edge(rel: GraphRelationship) -> bool:
    """Whether *rel* is a cross-file link edge owned by this module."""
    props = rel.properties or {}
    return bool(props.get(LINK_EDGE_PROPERTY) or props.get("rest_link"))


def collect_link_facts(parse_data: list, graph: KnowledgeGraph) -> None:
    """Attach each parsed file's link facts to its File node."""
    file_node_index, handler_by_file_name = build_symbol_line_index(graph)
    file_sym_index = build_file_symbol_index(
        graph, (NodeLabel.FUNCTION, NodeLabel.METHOD, NodeLabel.CLASS)
    )
    for fpd in parse_data:
        node = graph.get_node(generate_id(NodeLabel.FILE, fpd.file_path))
        if node is None:
            continue
        facts = rest_link_facts(fpd, file_node_index, handler_by_file_name)
        facts.update(dispatch_link_facts(fpd, graph, file_sym_index))
        facts.update(trpc_link_facts(fpd, graph, file_sym_index))
        if facts:
            node.properties[LINK_FACTS_PROPERTY] = facts
        else:
            node.properties.pop(LINK_FACTS_PROPERTY, None)


def _add(links: Links, pair: tuple[str, str], role: str, confidence: float) -> None:
    prev = links.get(pair)
    if prev is None:
        links[pair] = (merge_roles(role), confidence)
    else:
        links[pair] = (merge_roles(prev[0], role), max(prev[1], confidence))


def compute_links(
    facts_by_file: dict[str, dict],
    labelled: list[LabelledEdge],
    trpc_config: TrpcConfig | None = None,
) -> Links:
    """Join the facts of every file, and the static labelled edges, into links."""
    links: Links = {}
    for pair, confidence in join_rest_links(facts_by_file).items():
        _add(links, pair, ROLE_REST, confidence)
    for source, target, role, confidence in join_dispatch_links(facts_by_file, labelled):
        _add(links, (source, target), role, confidence)
    for pair, path in compute_trpc_edges(facts_by_file, trpc_config or TrpcConfig()).items():
        _add(links, pair, trpc_role(path), TRPC_CONFIDENCE)
    return links


def graph_link_facts(graph: KnowledgeGraph) -> dict[str, dict]:
    """``{file_path: facts}`` from the File nodes of an in-memory graph."""
    out: dict[str, dict] = {}
    for node in graph.get_nodes_by_label(NodeLabel.FILE):
        facts = node.properties.get(LINK_FACTS_PROPERTY)
        if isinstance(facts, dict) and facts:
            out[node.file_path] = facts
    return out


def process_cross_file_links(
    parse_data: list, graph: KnowledgeGraph, repo_path: Path | None = None
) -> int:
    """Full build: store facts, join them, and add the link edges. Returns REST links."""
    collect_link_facts(parse_data, graph)
    static_calls = [
        rel for rel in graph.get_relationships_by_type(RelType.CALLS) if not is_link_edge(rel)
    ]
    links = compute_links(
        graph_link_facts(graph),
        graph_labelled_edges(graph, static_calls),
        load_trpc_config(repo_path),
    )
    for (source, target), (role, confidence) in links.items():
        if graph.get_node(source) is None or graph.get_node(target) is None:
            continue
        props: dict[str, Any] = {"confidence": confidence, "role": role, LINK_EDGE_PROPERTY: True}
        if ROLE_REST in role.split(";"):
            props["rest_link"] = True
        graph.add_relationship(
            GraphRelationship(
                id=f"link_calls:{source}->{target}",
                type=RelType.CALLS,
                source=source,
                target=target,
                properties=props,
            )
        )
    return sum(1 for role, _ in links.values() if ROLE_REST in role.split(";"))


# ---------------------------------------------------------------------------
# Incremental refresh
# ---------------------------------------------------------------------------


#: Substrings that mark a stored role as carrying a cross-file link token.
_LINK_ROLE_NEEDLES: tuple[str, ...] = ("rest", "msg[", "lookup[", "trpc:")


def _stored_link_facts(storage: Any) -> dict[str, dict]:
    """``{file_path: facts}`` for the File nodes that carry link facts (filtered in Cypher)."""
    rows = storage.execute_raw(
        "MATCH (f:File) WHERE f.properties_json CONTAINS $needle "
        "RETURN f.file_path, f.properties_json",
        parameters={"needle": f'"{LINK_FACTS_PROPERTY}"'},
    )
    out: dict[str, dict] = {}
    for path, raw in rows:
        if not raw:
            continue
        try:
            facts = json.loads(raw).get(LINK_FACTS_PROPERTY)
        except (ValueError, AttributeError):
            continue
        if isinstance(facts, dict) and facts:
            out[path] = facts
    return out


StoredRows = dict[tuple[str, str], tuple[str, float]]
#: ``(source, source_file, target, role, confidence)`` as stored.
_RawRow = tuple[str, str, str, str, float]


def _rows(storage: Any, where: str, parameters: dict[str, Any] | None = None) -> list[_RawRow]:
    found = storage.execute_raw(
        "MATCH (a)-[r:CodeRelation]->(b) WHERE r.rel_type = 'calls' AND "
        f"{where} RETURN a.id, a.file_path, b.id, r.role, r.confidence",
        parameters=parameters,
    )
    return [
        (src, src_file or "", tgt, role or "", float(conf if conf is not None else 1.0))
        for src, src_file, tgt, role, conf in found
    ]


def _join_inputs(facts: dict[str, dict]) -> tuple[list[str], list[str]]:
    """Case-key needles the producers need, and the files of the maps that are read."""
    keys = sorted({key for f in facts.values() for _p, key, _s in f.get("msg_producers", [])})
    needles = sorted({f":{key}" for key in keys} | {f"|{key}" for key in keys})
    map_files = sorted({row[1] for f in facts.values() for row in f.get("map_reads", [])})
    return needles, map_files


def _stored_inputs(storage: Any, facts: dict[str, dict]) -> tuple[list[_RawRow], list[_RawRow]]:
    """Rows carrying a link token, and only the case/entry rows a join can use."""
    link_rows = _rows(
        storage,
        "r.role IS NOT NULL AND any(n IN $needles WHERE r.role CONTAINS n)",
        {"needles": list(_LINK_ROLE_NEEDLES)},
    )
    needles, map_files = _join_inputs(facts)
    labelled: list[_RawRow] = []
    if needles:
        labelled += _rows(
            storage,
            "r.role CONTAINS 'case[' AND any(n IN $needles WHERE r.role CONTAINS n)",
            {"needles": needles},
        )
    if map_files:
        labelled += _rows(
            storage, "r.role CONTAINS 'entry[' AND a.file_path IN $files", {"files": map_files}
        )
    return link_rows, labelled


def _stored_call_rows(storage: Any, sources: set[str], rows: StoredRows) -> StoredRows:
    """Add every stored CALLS row from *sources* to *rows*."""
    if sources:
        for src, _file, tgt, role, conf in _rows(storage, "a.id IN $ids", {"ids": sorted(sources)}):
            rows[(src, tgt)] = (role, conf)
    return rows


def _static_confidences(manifest: Any, files: set[str]) -> dict[tuple[str, str], float]:
    """Static CALLS confidences of the out-edges of *files* only."""
    out: dict[tuple[str, str], float] = {}
    for path in files:
        fm = manifest.files.get(path)
        if fm is None:
            continue
        for edge in fm.out_edges:
            if edge.rel_type == RelType.CALLS.value:
                out[(edge.src, edge.tgt)] = edge.confidence
    return out


def plan_link_refresh(
    wanted: Links,
    stored: dict[tuple[str, str], tuple[str, float]],
    static_conf: dict[tuple[str, str], float],
) -> GraphDelta:
    """The delta that turns the *stored* CALLS rows into static part + *wanted* links."""
    delta = GraphDelta()
    pairs = set(wanted)
    pairs.update(p for p, (role, _) in stored.items() if split_link_roles(role)[1])
    for pair in sorted(pairs):
        current = stored.get(pair)
        static_role = split_link_roles(current[0])[0] if current is not None else ""
        has_static = pair in static_conf
        link = wanted.get(pair)
        if link is None:
            target = (static_role, static_conf[pair]) if has_static else None
        elif has_static:
            target = (merge_roles(static_role, link[0]), max(static_conf[pair], link[1]))
        else:
            target = link
        if current is not None and target is not None:
            same_role = merge_roles(current[0]) == merge_roles(target[0])
            if same_role and abs(current[1] - target[1]) < 1e-9:
                continue
        if current is None and target is None:
            continue
        source, dest = pair
        if current is not None:
            delta.edges_remove.append(EdgeRef(RelType.CALLS.value, source, dest))
        if target is not None:
            delta.edges_add.append(
                GraphRelationship(
                    id=f"link_calls:{source}->{dest}",
                    type=RelType.CALLS,
                    source=source,
                    target=dest,
                    properties={"confidence": target[1], "role": target[0]},
                )
            )
        delta.dead_recount.add(dest)
    return delta


def refresh_cross_file_links(storage: Any, manifest: Any, repo_path: Path | None = None) -> int:
    """Recompute every cross-file link against *storage*; returns rows rewritten.

    Caller holds the write lock and has just applied the incremental delta and
    written *manifest*. Runs on every apply, not only when a fact changed, because
    a removed or re-parsed file can drop the link part of a row it never owned.
    A failure is logged and leaves links for the next apply or full build.
    """
    try:
        facts = _stored_link_facts(storage)
        raw_links, raw_labelled = _stored_inputs(storage, facts)
        # Every link source lives in a facts file; stored rows name their own.
        files = set(facts) | {row[1] for row in raw_links} | {row[1] for row in raw_labelled}
        static_conf = _static_confidences(manifest, files)
        link_rows: StoredRows = {}
        for src, _file, tgt, role, conf in raw_links:
            if split_link_roles(role)[1]:
                link_rows[(src, tgt)] = (role, conf)
        labelled: list[LabelledEdge] = []
        for src, src_file, tgt, role, _conf in raw_labelled:
            static_role = split_link_roles(role)[0]
            if static_role and (src, tgt) in static_conf:
                labelled.append((src, src_file, tgt, static_role, static_conf[(src, tgt)]))
        wanted = compute_links(facts, labelled, load_trpc_config(repo_path))
        stored = _stored_call_rows(storage, {source for source, _ in wanted}, link_rows)
        delta = plan_link_refresh(wanted, stored, static_conf)
        if delta.edges_add or delta.edges_remove:
            storage.apply_graph_delta(delta)
        return len(delta.edges_add) + len(delta.edges_remove)
    except Exception:
        logger.warning(
            "cross-file link refresh failed after the incremental apply; the next apply "
            "or full build rewrites them",
            exc_info=True,
        )
        return 0
