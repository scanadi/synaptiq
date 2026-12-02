"""Phase 9: Process / execution flow detection for Synaptiq.

Detects execution flows by finding entry points and tracing call chains
via BFS.  Creates Process nodes and STEP_IN_PROCESS relationships that
represent end-to-end execution paths through the codebase.
"""

from __future__ import annotations

import heapq
import logging
import re
from collections import deque

from synaptiq.core.graph.graph import KnowledgeGraph
from synaptiq.core.graph.model import (
    GraphNode,
    GraphRelationship,
    NodeLabel,
    RelType,
    generate_id,
)

logger = logging.getLogger(__name__)

_CALLABLE_LABELS: tuple[NodeLabel, ...] = (
    NodeLabel.FUNCTION,
    NodeLabel.METHOD,
)

_MAX_FLOW_SIZE = 25

_PYTHON_DECORATOR_PATTERNS: tuple[str, ...] = (
    "@app.route",
    "@router",
    "@click.command",
)

# TypeScript files where exports are true entry points (index/entry/app files).
_TS_ENTRY_SUFFIXES: tuple[str, ...] = (
    "index.ts", "index.tsx", "index.js", "index.jsx",
    "main.ts", "main.tsx", "main.js",
    "app.ts", "app.tsx", "app.js",
    "server.ts", "server.js",
    "handler.ts", "handler.js",
    "route.ts", "route.tsx",
    "page.tsx", "page.ts",
    "layout.tsx", "layout.ts",
)


# Ruby/Rails class-name suffixes whose public methods are invoked by the
# framework (controller actions, ActiveJob#perform, ActionMailer methods).
_RUBY_ENTRY_CLASS_SUFFIXES: tuple[str, ...] = (
    "Controller",
    "Job",
    "Mailer",
)

# Ruby file-path suffixes whose methods are framework-dispatched entry points
# (covers the same conventions when the class name is unavailable).
_RUBY_ENTRY_FILE_SUFFIXES: tuple[str, ...] = (
    "_controller.rb",
    "_job.rb",
    "_mailer.rb",
)

# Ruby files where top-level definitions are entry points even with no callers:
# rake tasks, RSpec/Minitest specs, and the Rack/Rake bootstrap files. These
# now route to the Ruby parser (Task 1's special-file mapping).
_RUBY_ENTRY_FILE_HEURISTICS: tuple[str, ...] = (
    "_spec.rb",
    "_test.rb",
    ".rake",
    "config.ru",
    "Rakefile",
)

# Sinatra / Rails inline route DSL at the start of a (possibly indented) line,
# e.g. ``get "/users/:id" do``. Anchored to avoid matching identifiers that
# merely end in a verb (``widget "..."`` must not match ``get "``).
_RUBY_ROUTE_RE = re.compile(
    r"^\s*(get|post|put|patch|delete|head|options)\s+['\"]",
    re.MULTILINE,
)


def _is_ts_entry_file(file_path: str) -> bool:
    """Return ``True`` if *file_path* is a recognised TypeScript entry file."""
    return any(file_path.endswith(suffix) for suffix in _TS_ENTRY_SUFFIXES)

def _is_ruby_entry_file(file_path: str) -> bool:
    """Return ``True`` if *file_path* is a recognised Ruby entry file.

    Covers rake task files, RSpec/Minitest spec/test files, and the
    Rack/Rake bootstrap files (``config.ru``, ``Rakefile``).
    """
    return any(file_path.endswith(suffix) for suffix in _RUBY_ENTRY_FILE_HEURISTICS)

def find_entry_points(graph: KnowledgeGraph) -> list[GraphNode]:
    """Find functions/methods that serve as execution entry points.

    A node is an entry point if it has NO incoming CALLS relationships,
    or if it matches a recognised framework pattern:

    - **Python**: functions starting with ``test_``, functions named
      ``main``, functions whose content contains decorator patterns like
      ``@app.route``, ``@router``, ``@click.command``.
    - **TypeScript**: functions named ``handler`` or ``middleware``,
      exported functions.
    - **Ruby**: methods on ``*Controller``/``*Job``/``*Mailer`` classes,
      Sinatra/Rails inline route handler blocks, and definitions in rake
      task files, RSpec/Minitest specs, and ``config.ru``/``Rakefile``.

    Each identified entry point has its ``is_entry_point`` attribute set
    to ``True``.

    Args:
        graph: The knowledge graph to scan.

    Returns:
        A list of entry point :class:`GraphNode` instances.
    """
    entry_points: list[GraphNode] = []

    for label in _CALLABLE_LABELS:
        for node in graph.get_nodes_by_label(label):
            if _is_entry_point(node, graph):
                node.is_entry_point = True
                entry_points.append(node)

    return entry_points

def _is_entry_point(node: GraphNode, graph: KnowledgeGraph) -> bool:
    """Determine whether *node* qualifies as an entry point.

    Framework patterns always qualify.  For functions with no incoming calls,
    we require additional evidence (name heuristics, exported status) to avoid
    marking every utility function as an entry point in large codebases.
    """
    if _matches_framework_pattern(node):
        return True

    incoming_calls = graph.get_incoming(node.id, RelType.CALLS)
    # A handler registered by key (``{ name: "job", handler: fn }``) is invoked
    # by the framework that reads the registry.
    if any("registry[" in (rel.properties.get("role") or "") for rel in incoming_calls):
        return True
    if incoming_calls:
        return False

    if node.is_exported:
        return True

    if node.name in ("main", "cli", "run", "app", "handler", "entrypoint"):
        return True

    if node.label == NodeLabel.FUNCTION and node.file_path.endswith(
        ("__main__.py", "cli.py", "main.py", "app.py")
    ):
        return True

    if _is_ruby_entry_file(node.file_path):
        return True

    return False

def _matches_framework_pattern(node: GraphNode) -> bool:
    """Check whether *node* matches a known framework entry point pattern."""
    name = node.name
    language = node.language.lower() if node.language else ""
    content = node.content or ""

    if language in ("python", "py", "") or node.file_path.endswith(".py"):
        if name.startswith("test_"):
            return True
        if name == "main":
            return True
        for pattern in _PYTHON_DECORATOR_PATTERNS:
            if pattern in content:
                return True

    if language in ("typescript", "tsx", "ts", "") or node.file_path.endswith(
        (".ts", ".tsx")
    ):
        if name in ("handler", "middleware"):
            return True
        if node.is_exported and _is_ts_entry_file(node.file_path):
            return True

    # Ruby branch. Deliberately omits the ``""`` empty-language fallback the
    # Python/TS branches use, so it never double-matches those files.
    if language == "ruby" or node.file_path.endswith(".rb"):
        # Rails controller actions, ActiveJob#perform, ActionMailer methods:
        # public methods on these classes are dispatched by the framework.
        if node.class_name.endswith(_RUBY_ENTRY_CLASS_SUFFIXES):
            return True
        if node.file_path.endswith(_RUBY_ENTRY_FILE_SUFFIXES):
            return True
        # Sinatra / Rails inline route handler blocks.
        if _RUBY_ROUTE_RE.search(content):
            return True

    return False

def trace_flow(
    entry_point: GraphNode,
    graph: KnowledgeGraph,
    max_depth: int = 6,
    max_branching: int = 3,
) -> list[GraphNode]:
    """BFS from *entry_point* through CALLS edges.

    At each level, at most *max_branching* callees are followed (those
    with higher confidence on the CALLS edge are preferred).  Traversal
    stops after *max_depth* levels, when the flow reaches
    :data:`_MAX_FLOW_SIZE` nodes, or when no unvisited callees remain.

    Args:
        entry_point: The starting node for the flow.
        graph: The knowledge graph.
        max_depth: Maximum BFS depth.
        max_branching: Maximum callees to follow per node at each level.

    Returns:
        An ordered list of nodes in the flow, starting with *entry_point*.
    """
    visited: set[str] = {entry_point.id}
    result: list[GraphNode] = [entry_point]

    queue: deque[tuple[str, int]] = deque([(entry_point.id, 0)])

    while queue:
        if len(result) >= _MAX_FLOW_SIZE:
            break

        current_id, depth = queue.popleft()

        if depth >= max_depth:
            continue

        outgoing = graph.get_outgoing(current_id, RelType.CALLS)

        # Highest-confidence edges are preferred; ties keep the original
        # (insertion) order, matching the stable-sort-with-reverse=True
        # semantics of the old ``outgoing.sort(key=..., reverse=True)``.
        # A heap lets the loop below stop as soon as it has collected
        # *max_branching* NEW nodes instead of always sorting every
        # outgoing edge up front. Edges whose target is already visited
        # (or dangling) don't count against the branch budget, so the
        # loop may still pop past position ``max_branching`` in the
        # worst case -- same bound as the old full sort, but typically far
        # fewer comparisons for high-fan-out nodes since a plain top-k
        # slice would silently under-fill the budget whenever an early,
        # high-confidence edge is skipped.
        heap = [
            (-rel.properties.get("confidence", 0.0), idx, rel)
            for idx, rel in enumerate(outgoing)
        ]
        heapq.heapify(heap)

        count = 0
        while heap:
            if count >= max_branching or len(result) >= _MAX_FLOW_SIZE:
                break
            _, _, rel = heapq.heappop(heap)
            target_id = rel.target
            if target_id in visited:
                continue
            target_node = graph.get_node(target_id)
            if target_node is None:
                continue

            visited.add(target_id)
            result.append(target_node)
            queue.append((target_id, depth + 1))
            count += 1

    return result

def generate_process_label(steps: list[GraphNode]) -> str:
    """Create a human-readable label from the flow steps.

    Format: ``"EntryName -> Step2 -> Step3"`` (max 4 steps in label).
    If only one step, returns just the function name.

    Args:
        steps: Ordered list of nodes in the flow.

    Returns:
        A string label for the process.
    """
    if not steps:
        return ""

    if len(steps) == 1:
        return steps[0].name

    names = [s.name for s in steps[:4]]
    return " \u2192 ".join(names)

def deduplicate_flows(flows: list[list[GraphNode]]) -> list[list[GraphNode]]:
    """Remove flows that are too similar to longer ones.

    Two flows are "similar" if they share > 50% of the smaller flow's
    nodes (by ID).  When a pair is similar, the shorter flow is discarded.

    Flows are considered longest-first (a stable sort, so flows of equal
    length keep their original relative order -- this matters because the
    kept/discarded outcome is order-dependent).  A flow is compared only
    against flows that have *already* been kept, in that same order, and
    is discarded on the first kept flow it overlaps with by more than 50%.

    Rather than comparing every flow against every kept flow (the O(n^2)
    cost this rewrite removes), an inverted index (node id -> indices of
    kept flows containing it) narrows each comparison down to only the
    kept flows that share at least one node with the candidate.  This is
    safe because overlap > 0.5 always implies a non-empty intersection,
    so a kept flow that shares zero nodes with the candidate could never
    have triggered a match anyway -- skipping it changes nothing about
    the result, only how many comparisons it takes to get there.

    Args:
        flows: List of flows (each flow is a list of nodes).

    Returns:
        Deduplicated list of flows.
    """
    flows_sorted = sorted(flows, key=len, reverse=True)

    kept: list[list[GraphNode]] = []
    kept_sets: list[set[str]] = []
    # node id -> indices into kept/kept_sets of kept flows containing it.
    node_to_kept: dict[str, list[int]] = {}

    for flow in flows_sorted:
        flow_ids = {n.id for n in flow}
        is_duplicate = False

        if flow_ids:
            candidate_indices: set[int] = set()
            for node_id in flow_ids:
                indices = node_to_kept.get(node_id)
                if indices:
                    candidate_indices.update(indices)

            for idx in candidate_indices:
                kept_set = kept_sets[idx]
                if not kept_set:
                    # Unreachable in practice: only non-empty flow_ids ever
                    # populate node_to_kept (see below), so a candidate
                    # index can never point at an empty kept set. Kept for
                    # a literal match with the original guard clause.
                    continue
                intersection = flow_ids & kept_set
                smaller_size = min(len(flow_ids), len(kept_set))
                overlap = len(intersection) / smaller_size
                if overlap > 0.5:
                    is_duplicate = True
                    break

        if not is_duplicate:
            kept_index = len(kept)
            kept.append(flow)
            kept_sets.append(flow_ids)
            for node_id in flow_ids:
                node_to_kept.setdefault(node_id, []).append(kept_index)

    return kept

def _determine_kind(steps: list[GraphNode], graph: KnowledgeGraph) -> str:
    """Determine whether a flow is intra- or cross-community.

    Checks MEMBER_OF relationships for each step node. If all belong to
    the same community: ``"intra_community"``. If they span multiple:
    ``"cross_community"``. If no communities are assigned: ``"unknown"``.
    """
    communities: set[str] = set()
    has_any = False

    for step in steps:
        member_rels = graph.get_outgoing(step.id, RelType.MEMBER_OF)
        for rel in member_rels:
            has_any = True
            communities.add(rel.target)

    if not has_any:
        return "unknown"
    if len(communities) <= 1:
        return "intra_community"
    return "cross_community"

def process_processes(graph: KnowledgeGraph) -> int:
    """Detect execution flows and create Process nodes in the graph.

    Steps:
    1. Find all entry points.
    2. Trace a flow from each entry point.
    3. Deduplicate similar flows.
    4. Filter out trivial flows (single step only).
    5. Create a Process node and STEP_IN_PROCESS relationships for each flow.

    Args:
        graph: The knowledge graph to enrich.

    Returns:
        The number of Process nodes created.
    """
    entry_points = find_entry_points(graph)
    logger.debug("Found %d entry points", len(entry_points))

    flows: list[list[GraphNode]] = []
    for ep in entry_points:
        flow = trace_flow(ep, graph)
        flows.append(flow)

    flows = deduplicate_flows(flows)
    flows = [f for f in flows if len(f) > 1]

    count = 0
    for i, steps in enumerate(flows):
        process_id = generate_id(NodeLabel.PROCESS, f"process_{i}")
        label = generate_process_label(steps)
        kind = _determine_kind(steps, graph)

        process_node = GraphNode(
            id=process_id,
            label=NodeLabel.PROCESS,
            name=label,
            properties={"step_count": len(steps), "kind": kind},
        )
        graph.add_node(process_node)

        for step_number, step in enumerate(steps):
            rel_id = f"step:{step.id}->{process_id}:{step_number}"
            graph.add_relationship(
                GraphRelationship(
                    id=rel_id,
                    type=RelType.STEP_IN_PROCESS,
                    source=step.id,
                    target=process_id,
                    properties={"step_number": step_number},
                )
            )

        count += 1

    logger.info("Created %d process nodes", count)
    return count
