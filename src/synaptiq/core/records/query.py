"""Read side of linked records: governing records, computed links, reports.

Everything here reads the stored :class:`RecordIndex` plus the code graph at
query time, so computed links never go stale between analyzes. Every entry
point returns an empty result when the repo has no records, keeping output for
repos without a ``synaptiq.toml`` unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import TYPE_CHECKING, Any

from synaptiq.core.graph.model import GraphNode, NodeLabel, generate_id
from synaptiq.core.ingestion.dead_code import _is_test_file
from synaptiq.core.ingestion.record_linking import read_stored_index
from synaptiq.core.records.model import (
    RESOLVED_DECLARED,
    RESOLVED_EXTERNAL,
    RESOLVED_PATH,
    RESOLVED_SYMBOL,
    UNRESOLVED,
    LinkedRecord,
    RecordIndex,
    RecordsConfigError,
    load_config,
    parse_records,
)

if TYPE_CHECKING:
    from synaptiq.core.diff import StructuralDiff

#: Computed-link tiers, strongest first.
TIER_SHARED_CALLER = "shared caller"
TIER_SAME_FILE = "same file"
TIER_CO_CHANGE = "co-change"
TIER_DEPTH2 = "depth-2 overlap"
TIERS = (TIER_SHARED_CALLER, TIER_SAME_FILE, TIER_CO_CHANGE, TIER_DEPTH2)

_TEST_TRAVERSE_DEPTH = 4


def _plural(index: RecordIndex) -> str:
    return f"{index.config.label.lower()}s"


def _status_tag(record: LinkedRecord) -> str:
    tags = [record.status] if record.status else []
    if record.disputed:
        tags.append("disputed")
    return f" ({', '.join(tags)})" if tags else ""


def load_index(storage: Any) -> RecordIndex | None:
    index = read_stored_index(storage)
    if index is None or not index.records:
        return None
    return index


# ---------------------------------------------------------------------------
# Governing records for a code node
# ---------------------------------------------------------------------------


def governing_records(index: RecordIndex, node: GraphNode) -> list[tuple[LinkedRecord, str]]:
    """Records whose anchors bind *node* (symbol) or its file (path), with the anchor."""
    file_id = generate_id(NodeLabel.FILE, node.file_path) if node.file_path else ""
    found: list[tuple[LinkedRecord, str]] = []
    for record in index.records:
        for anchor in record.anchors:
            hit = any(
                (t.resolution == RESOLVED_SYMBOL and t.node_id == node.id)
                or (t.resolution == RESOLVED_PATH and t.node_id and t.node_id in (file_id, node.id))
                for t in anchor.targets
            )
            if hit:
                found.append((record, anchor.text))
                break
    return found


def governing_lines(storage: Any, node: GraphNode) -> list[str]:
    """``Governing rules (N):`` section for ``context``/``impact``, or ``[]``."""
    index = load_index(storage)
    if index is None:
        return []
    found = governing_records(index, node)
    if not found:
        return []
    lines = [f"\nGoverning {_plural(index)} ({len(found)}):"]
    for record, anchor in found:
        lines.append(f"  -> {record.record_id}{_status_tag(record)}  via {anchor}")
        if record.summary:
            lines.append(f"     {record.summary}")
    return lines


def affected_governing_lines(
    storage: Any, start: GraphNode, affected: list[GraphNode]
) -> list[str]:
    """Records governing symbols inside an impact blast radius (not the start node)."""
    index = load_index(storage)
    if index is None:
        return []
    own = {record.record_id for record, _ in governing_records(index, start)}
    hits: dict[str, list[str]] = {}
    by_id = {record.record_id: record for record in index.records}
    for node in affected:
        for record, _ in governing_records(index, node):
            if record.record_id in own:
                continue
            names = hits.setdefault(record.record_id, [])
            if node.name not in names:
                names.append(node.name)
    if not hits:
        return []
    lines = [f"\n{index.config.label}s governing affected symbols ({len(hits)}):"]
    for record_id in sorted(hits):
        record = by_id[record_id]
        lines.append(f"  -> {record_id}{_status_tag(record)}  via {', '.join(hits[record_id])}")
    return lines


# ---------------------------------------------------------------------------
# Computed links
# ---------------------------------------------------------------------------


@dataclass
class ComputedLink:
    a: str
    b: str
    tier: str
    via: list[str] = field(default_factory=list)

    @property
    def rank(self) -> int:
        return TIERS.index(self.tier)


@dataclass
class ComputedLinks:
    links: list[ComputedLink]
    excluded_anchors: list[tuple[str, int]]


class _CallerGraph:
    """Memoised direct-caller lookups over storage."""

    def __init__(self, storage: Any) -> None:
        self._storage = storage
        self._callers: dict[str, list[GraphNode]] = {}
        self._nodes: dict[str, GraphNode | None] = {}

    def callers(self, node_id: str) -> list[GraphNode]:
        if node_id not in self._callers:
            unique: dict[str, GraphNode] = {}
            for caller in self._storage.get_callers(node_id) or []:
                unique.setdefault(caller.id, caller)
            self._callers[node_id] = list(unique.values())
        return self._callers[node_id]

    def node(self, node_id: str) -> GraphNode | None:
        if node_id not in self._nodes:
            self._nodes[node_id] = self._storage.get_node(node_id)
        return self._nodes[node_id]


def _symbol_anchor_ids(record: LinkedRecord) -> list[str]:
    return sorted(
        {
            t.node_id
            for anchor in record.anchors
            for t in anchor.targets
            if t.resolution == RESOLVED_SYMBOL and t.node_id
        }
    )


def _coupled_files(storage: Any, paths: set[str]) -> set[frozenset[str]]:
    if not paths:
        return set()
    try:
        rows = (
            storage.execute_raw(
                "MATCH (a:File)-[r:CodeRelation]->(b:File) "
                "WHERE r.rel_type = 'coupled_with' "
                "AND a.file_path IN $paths AND b.file_path IN $paths "
                "RETURN a.file_path, b.file_path",
                parameters={"paths": sorted(paths)},
            )
            or []
        )
    except Exception:
        return set()
    return {frozenset((row[0], row[1])) for row in rows if row[0] and row[1] and row[0] != row[1]}


def compute_links(storage: Any, index: RecordIndex) -> ComputedLinks:
    """Suggested record-to-record links from code overlap, best tier per pair.

    Overlap only runs through symbol anchors with fewer than
    ``max_anchor_callers`` direct callers (tests included in that count), and
    through callers that are not File nodes, not test code, and at most
    ``max_caller_lines`` long. Tiers: shared direct caller (or a shared anchor,
    or one anchor calling the other) > same file > co-change > depth-2 overlap.
    """
    cfg = index.config.computed
    graph = _CallerGraph(storage)

    def keep_caller(node: GraphNode) -> bool:
        if node.label == NodeLabel.FILE or _is_test_file(node.file_path):
            return False
        return (node.end_line - node.start_line + 1) <= cfg.max_caller_lines

    anchors: dict[str, set[str]] = {}
    files: dict[str, set[str]] = {}
    direct: dict[str, dict[str, str]] = {}
    reach2: dict[str, set[str]] = {}
    names: dict[str, str] = {}
    excluded: dict[str, int] = {}

    for record in index.records:
        eligible: set[str] = set()
        for node_id in _symbol_anchor_ids(record):
            fan_in = len(graph.callers(node_id))
            node = graph.node(node_id)
            if node is not None:
                names[node_id] = node.name
            if fan_in >= cfg.max_anchor_callers:
                excluded[names.get(node_id, node_id)] = fan_in
                continue
            eligible.add(node_id)
        anchors[record.record_id] = eligible
        files[record.record_id] = {
            n.file_path for nid in eligible if (n := graph.node(nid)) is not None
        }
        callers: dict[str, str] = {}
        for node_id in eligible:
            for caller in graph.callers(node_id):
                if keep_caller(caller):
                    callers[caller.id] = caller.name
        direct[record.record_id] = callers
        second: set[str] = set(callers)
        for caller_id in callers:
            for upper in graph.callers(caller_id):
                if keep_caller(upper):
                    second.add(upper.id)
                    names.setdefault(upper.id, upper.name)
        reach2[record.record_id] = second
        names.update(callers)

    coupled = _coupled_files(storage, set().union(*files.values()) if files else set())

    links: list[ComputedLink] = []
    for left, right in combinations(sorted(anchors), 2):
        a_anchor, b_anchor = anchors[left], anchors[right]
        a_direct, b_direct = direct[left], direct[right]
        via = sorted(
            {names.get(nid, nid) for nid in a_anchor & b_anchor}
            | {a_direct[nid] for nid in set(a_direct) & b_anchor}
            | {b_direct[nid] for nid in set(b_direct) & a_anchor}
            | {a_direct[nid] for nid in set(a_direct) & set(b_direct)}
        )
        if via:
            links.append(ComputedLink(left, right, TIER_SHARED_CALLER, via))
            continue
        same = sorted(files[left] & files[right])
        if same:
            links.append(ComputedLink(left, right, TIER_SAME_FILE, same))
            continue
        pairs = sorted(
            f"{fa} ~ {fb}"
            for fa in files[left]
            for fb in files[right]
            if frozenset((fa, fb)) in coupled
        )
        if pairs:
            links.append(ComputedLink(left, right, TIER_CO_CHANGE, pairs))
            continue
        overlap = sorted({names.get(nid, nid) for nid in reach2[left] & reach2[right]})
        if overlap:
            links.append(ComputedLink(left, right, TIER_DEPTH2, overlap))
    links.sort(key=lambda link: (link.rank, link.a, link.b))
    return ComputedLinks(
        links=links,
        excluded_anchors=sorted(excluded.items(), key=lambda item: (-item[1], item[0])),
    )


def written_pairs(index: RecordIndex) -> dict[frozenset[str], list[str]]:
    """Unordered record pairs joined by any written link, with the link types."""
    pairs: dict[frozenset[str], list[str]] = {}
    for record in index.records:
        for link in record.links:
            if link.target == record.record_id:
                continue
            pairs.setdefault(frozenset((record.record_id, link.target)), []).append(link.link_type)
    return pairs


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------


def _no_records_message() -> str:
    return (
        "No linked records indexed. Add a [records] table to synaptiq.toml at the "
        "repo root and run `synaptiq analyze`."
    )


def find_record(index: RecordIndex, ref: str) -> LinkedRecord | None:
    ref = ref.strip()
    by_id = {record.record_id: record for record in index.records}
    for candidate in (ref, f"{index.config.id_prefix}{ref}"):
        if candidate in by_id:
            return by_id[candidate]
    suffix = [r for r in index.records if r.record_id.rsplit("/", 1)[-1] == ref]
    return suffix[0] if len(suffix) == 1 else None


def _node_line(node: GraphNode) -> str:
    label = node.label.value.title() if node.label else "Unknown"
    return f"{node.name} ({label}) -- {node.file_path}:{node.start_line}"


def format_record_impact(storage: Any, ref: str, depth: int = 1) -> str:
    index = load_index(storage)
    if index is None:
        return _no_records_message()
    record = find_record(index, ref)
    label = index.config.label
    if record is None:
        return f"{label} '{ref}' not found ({len(index.records)} {_plural(index)} indexed)."

    lines = [f"{label}: {record.record_id}{_status_tag(record)}"]
    lines.append(f"File: {record.source_path}")
    if record.summary:
        lines.append(f"Statement: {record.summary}")

    incoming = [
        (other, link)
        for other in index.records
        for link in other.links
        if link.target == record.record_id and other.record_id != record.record_id
    ]
    if record.links or incoming:
        lines.append(f"\nWritten links ({len(record.links) + len(incoming)}):")
        for link in record.links:
            lines.append(f"  -> {link.link_type} {link.target}")
            if link.effect:
                lines.append(f"     effect: {link.effect}")
        for other, link in incoming:
            lines.append(f"  <- {other.record_id} {link.link_type} this {label.lower()}")
            if link.effect:
                lines.append(f"     effect: {link.effect}")

    graph = _CallerGraph(storage)
    code = [a for a in record.anchors if a.is_code]
    governed: list[str] = []
    unresolved: list[str] = []
    symbol_nodes: list[GraphNode] = []
    for anchor in code:
        for target in anchor.targets:
            if target.resolution == UNRESOLVED:
                unresolved.append(anchor.text)
            elif target.resolution == RESOLVED_SYMBOL:
                node = graph.node(target.node_id)
                if node is None:
                    unresolved.append(f"{anchor.text} (stored target {target.node_id} missing)")
                    continue
                symbol_nodes.append(node)
                governed.append(f"  -> {_node_line(node)}")
                by_depth: dict[int, list[GraphNode]] = {}
                for hit in storage.traverse_with_depth(node.id, depth, direction="callers"):
                    if not _is_test_file(hit.node.file_path):
                        by_depth.setdefault(hit.depth, []).append(hit.node)
                total = sum(len(v) for v in by_depth.values())
                if total:
                    governed.append(f"     Callers ({total}):")
                    for d in sorted(by_depth):
                        for caller in by_depth[d]:
                            prefix = f"d{d} " if depth > 1 else ""
                            governed.append(
                                f"       - {prefix}{caller.name}  "
                                f"{caller.file_path}:{caller.start_line}"
                            )
                else:
                    governed.append("     Callers: none")
            elif target.resolution == RESOLVED_DECLARED:
                path, name = anchor.symbol_parts()
                governed.append(
                    f"  -> {name} -- {path} (declared, not an indexed symbol; no call graph)"
                )
            elif target.resolution == RESOLVED_PATH:
                file_path = target.node_id.split(":", 1)[-1].rstrip(":") or anchor.value
                governed.append(f"  -> path {file_path}")
    if governed:
        count = sum(1 for line in governed if line.startswith("  -> "))
        lines.append(f"\nGoverned code ({count}):")
        lines.extend(governed)
    if unresolved:
        lines.append(f"\nUnresolved anchors ({len(unresolved)}):")
        lines.extend(f"  -> {text}" for text in unresolved)

    tests: dict[str, set[str]] = {}
    for node in symbol_nodes:
        for hit in storage.traverse_with_depth(node.id, _TEST_TRAVERSE_DEPTH, direction="callers"):
            caller = hit.node
            if _is_test_file(caller.file_path):
                tests.setdefault(caller.file_path, set()).add(
                    f"{caller.name} (reaches {node.name})"
                )
    if tests:
        lines.append(f"\nTests ({len(tests)} file(s)):")
        for test_file in sorted(tests):
            lines.append(f"  {test_file}:")
            lines.extend(f"    - {entry}" for entry in sorted(tests[test_file]))

    external = [
        a for a in record.anchors if any(t.resolution == RESOLVED_EXTERNAL for t in a.targets)
    ]
    if external:
        lines.append(f"\nExternal anchors ({len(external)}):")
        for anchor in external:
            expects = f"  (expects: {anchor.expects})" if anchor.expects else ""
            lines.append(f"  -> {anchor.text}{expects}")

    written = written_pairs(index)
    neighbors = [
        link for link in compute_links(storage, index).links if record.record_id in (link.a, link.b)
    ]
    if neighbors:
        lines.append(f"\nComputed neighbors ({len(neighbors)}, suggestions):")
        for i, link in enumerate(neighbors, 1):
            other = link.b if link.a == record.record_id else link.a
            types = written.get(frozenset((link.a, link.b)))
            tag = f"  [written: {', '.join(types)}]" if types else "  [no written link]"
            lines.append(f"  {i}. {other} -- {link.tier} via {', '.join(link.via)}{tag}")

    return "\n".join(lines)


def format_unclassified(storage: Any, all_tiers: bool = False) -> str:
    """Unclassified computed links: the shared-caller tier, or every tier when *all_tiers*."""
    index = load_index(storage)
    if index is None:
        return _no_records_message()
    computed = compute_links(storage, index)
    written = written_pairs(index)
    open_links = [link for link in computed.links if frozenset((link.a, link.b)) not in written]
    counts = {tier: sum(1 for link in open_links if link.tier == tier) for tier in TIERS}
    shown_tiers = TIERS if all_tiers else (TIER_SHARED_CALLER,)
    open_links = [link for link in open_links if link.tier in shown_tiers]
    total_pairs = len(index.records) * (len(index.records) - 1) // 2
    plural = _plural(index)
    singular = index.config.label.lower()
    lines = [
        f"Unclassified computed links: {len(open_links)} of {total_pairs} {singular} pairs "
        "(overlap in code, no written link)"
    ]
    lines.append("Tiers: " + ", ".join(f"{tier} {counts[tier]}" for tier in TIERS))
    if not all_tiers:
        lines.append(f"Showing {TIER_SHARED_CALLER} only; pass --all for every tier.")
    cfg = index.config.computed
    lines.append(
        f"Excluded: anchors with >= {cfg.max_anchor_callers} direct callers, File-node callers, "
        f"test callers, callers over {cfg.max_caller_lines} lines"
    )
    if computed.excluded_anchors:
        lines.append(
            "Excluded anchors: "
            + ", ".join(f"{name} ({n})" for name, n in computed.excluded_anchors)
        )
    for tier in shown_tiers:
        tier_links = [link for link in open_links if link.tier == tier]
        if not tier_links:
            continue
        lines.append(f"\n{tier} ({len(tier_links)}):")
        for link in tier_links:
            lines.append(f"  {link.a} <-> {link.b}  via {', '.join(link.via)}")
    if not open_links:
        scope = "computed link" if all_tiers else f"{TIER_SHARED_CALLER} link"
        lines.append(f"\nEvery {scope} between {plural} has a written link.")
    return "\n".join(lines)


def diff_record_lines(repo_path: Path, diff: StructuralDiff) -> list[str]:
    """Records (parsed from disk) whose anchors match the diff's changed symbols."""
    try:
        config = load_config(repo_path)
    except RecordsConfigError:
        return []
    if config is None:
        return []
    records, _warnings, _fp = parse_records(repo_path, config)
    if not records:
        return []
    changed: list[tuple[GraphNode, str]] = (
        [(n, "added") for n in diff.added_nodes]
        + [(n, "removed") for n in diff.removed_nodes]
        + [(current, "modified") for _base, current in diff.modified_nodes]
    )
    hits: dict[str, list[str]] = {}
    for record in records:
        for anchor in record.anchors:
            for node, kind in changed:
                if anchor.kind == "symbol":
                    path, name = anchor.symbol_parts()
                    matched = (
                        node.label != NodeLabel.FILE
                        and node.file_path == path
                        and node.name == name
                    )
                    what = f"{node.name} ({kind})"
                elif anchor.kind == "path":
                    prefix = anchor.value.rstrip("/")
                    matched = node.file_path == prefix or node.file_path.startswith(f"{prefix}/")
                    what = f"{node.file_path} ({kind})"
                else:
                    matched = False
                if matched:
                    entries = hits.setdefault(record.record_id, [])
                    if what not in entries:
                        entries.append(what)
    if not hits:
        return []
    by_id = {record.record_id: record for record in records}
    lines = [f"\nGoverning {config.label.lower()}s of changed code ({len(hits)}):"]
    for record_id in sorted(hits):
        record = by_id[record_id]
        lines.append(f"  {record_id}{_status_tag(record)}: {', '.join(hits[record_id])}")
    return lines
