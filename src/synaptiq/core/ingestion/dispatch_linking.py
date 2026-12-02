"""String-keyed dispatch links: producers and map reads joined across files.

Two joins, both heuristic and labelled. Each takes per-file facts (from
:func:`dispatch_link_facts`) plus the *static* labelled CALLS edges that one
file's parse already produced:

* **Message producer -> case handler.** A literal ``{ type: "k" }`` in function
  ``P`` joins every callee of a ``case "k":`` in a ``switch (x.type)`` anywhere
  (``case[x.type]:k`` edges). It adds ``P -> callee`` with role ``msg[type]:k``
  at :data:`MSG_CONFIDENCE` (one consumer switch) or
  :data:`MSG_SHARED_CONFIDENCE` (several). A key with more than
  :data:`MAX_PRODUCERS` producers, :data:`MAX_SWITCHES` switches, or a case
  with more than :data:`MAX_CALLEES_PER_SWITCH` callees is ambiguous and joins
  nothing. The join is on ``(prop, key)``, so
  ``{ verdict: "failed" }`` never reaches a ``type`` switch.
* **Map read -> map entry.** ``M[expr]`` in function ``F``, with ``M`` defined in
  the same file or imported, joins every ``entry[M]:k`` edge of the map's file
  (only entry ``k`` when the subscript is the literal ``"k"``). It adds
  ``F -> value`` with role ``lookup[M]:k`` at :data:`LOOKUP_CONFIDENCE`; a read
  matching more than :data:`MAX_LOOKUP_TARGETS` entries joins nothing.

Consumer and entry edges below :data:`MIN_STATIC_CONFIDENCE` are skipped: only
the strict incremental core (same-file, import-resolved) feeds a join, so a full
build and an incremental refresh see the same inputs.
"""

from __future__ import annotations

from collections.abc import Iterable

from synaptiq.core.graph.edge_roles import TRUNCATED_KEY, keyed_role, parse_roles, split_keyed
from synaptiq.core.graph.graph import KnowledgeGraph
from synaptiq.core.graph.model import NodeLabel, generate_id
from synaptiq.core.ingestion.calls import _build_import_cache
from synaptiq.core.ingestion.symbol_lookup import find_containing_symbol

MSG_CONFIDENCE = 0.6
MSG_SHARED_CONFIDENCE = 0.4
LOOKUP_CONFIDENCE = 0.5
MAX_PRODUCERS = 20
MAX_SWITCHES = 3
#: A case body calling more distinct callees than this for one key is not a
#: dispatch target; the key joins nothing.
MAX_CALLEES_PER_SWITCH = 10
#: A non-literal map read joining more entries than this is too broad; the
#: read joins nothing (a literal-key read still links its one entry).
MAX_LOOKUP_TARGETS = 50
MIN_STATIC_CONFIDENCE = 0.8

#: ``(source, source_file, target, static_role, static_confidence)``
LabelledEdge = tuple[str, str, str, str, float]


def dispatch_link_facts(fpd, graph: KnowledgeGraph, file_sym_index) -> dict[str, list[list[str]]]:
    """The file-local dispatch facts of one parsed file."""
    pr = fpd.parse_result
    if not (pr.message_literals or pr.map_reads):
        return {}
    file_path = fpd.file_path
    file_id = generate_id(NodeLabel.FILE, file_path)

    def _source(line: int, column: int) -> str:
        found = find_containing_symbol(line, file_path, file_sym_index, column=column)
        return found or file_id

    facts: dict[str, list[list[str]]] = {}
    producers = sorted(
        {(prop, key, _source(line, col)) for prop, key, line, col in pr.message_literals}
    )
    if producers:
        facts["msg_producers"] = [list(row) for row in producers]

    local_maps = set(pr.map_defs)
    import_cache = _build_import_cache(file_path, graph) if pr.map_reads else {}
    reads: set[tuple[str, str, str, str]] = set()
    for name, key, line, col in pr.map_reads:
        if name in local_maps:
            files = {file_path}
        else:
            files = import_cache.get(name, set())
        for map_file in files:
            reads.add((_source(line, col), map_file, name, key))
    if reads:
        facts["map_reads"] = [list(row) for row in sorted(reads)]
    return facts


def graph_labelled_edges(graph: KnowledgeGraph, rels: Iterable) -> list[LabelledEdge]:
    """Static case/entry-labelled CALLS edges of an in-memory graph."""
    out: list[LabelledEdge] = []
    for rel in rels:
        role = (rel.properties or {}).get("role") or ""
        if "case[" not in role and "entry[" not in role:
            continue
        src = graph.get_node(rel.source)
        conf = float((rel.properties or {}).get("confidence", 1.0))
        out.append((rel.source, src.file_path if src else "", rel.target, role, conf))
    return out


def join_dispatch_links(
    facts_by_file: dict[str, dict], labelled: list[LabelledEdge]
) -> list[tuple[str, str, str, float]]:
    """``[(source, target, role, confidence)]`` for every dispatch link (deterministic)."""
    consumers: dict[tuple[str, str], dict[tuple[str, str], set[str]]] = {}
    entries: dict[tuple[str, str], list[tuple[str, str]]] = {}
    for src, src_file, tgt, role, conf in labelled:
        if conf < MIN_STATIC_CONFIDENCE:
            continue
        for token in parse_roles(role):
            parts = split_keyed(token)
            if parts is None:
                continue
            kind, qualifier, keys = parts
            keys = [k for k in keys if k != TRUNCATED_KEY]
            if kind == "case":
                prop = qualifier.rsplit(".", 1)[-1]
                for key in keys:
                    consumers.setdefault((prop, key), {}).setdefault((src, qualifier), set()).add(
                        tgt
                    )
            elif kind == "entry":
                for key in keys:
                    entries.setdefault((src_file, qualifier), []).append((key, tgt))

    producers: dict[tuple[str, str], set[str]] = {}
    reads: set[tuple[str, str, str, str]] = set()
    for facts in facts_by_file.values():
        for prop, key, src in (facts or {}).get("msg_producers", []):
            producers.setdefault((prop, key), set()).add(src)
        for row in (facts or {}).get("map_reads", []):
            reads.add(tuple(row))

    links: list[tuple[str, str, str, float]] = []
    for (prop, key), sources in sorted(producers.items()):
        switches = consumers.get((prop, key))
        if not switches or len(sources) > MAX_PRODUCERS or len(switches) > MAX_SWITCHES:
            continue
        if any(len(callees) > MAX_CALLEES_PER_SWITCH for callees in switches.values()):
            continue
        role = keyed_role("msg", prop, [key])
        if not role:
            continue
        conf = MSG_CONFIDENCE if len(switches) == 1 else MSG_SHARED_CONFIDENCE
        targets = sorted(set().union(*switches.values()))
        for source in sorted(sources):
            for target in targets:
                if source != target:
                    links.append((source, target, role, conf))

    for source, map_file, map_name, key in sorted(reads):
        matched = [
            (entry_key, target)
            for entry_key, target in sorted(entries.get((map_file, map_name), []))
            if not key or entry_key == key
        ]
        if len(matched) > MAX_LOOKUP_TARGETS:
            continue
        for entry_key, target in matched:
            role = keyed_role("lookup", map_name, [entry_key])
            if role and source != target:
                links.append((source, target, role, LOOKUP_CONFIDENCE))
    return links
