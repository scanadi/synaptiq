"""Shared symbol lookup utilities for ingestion phases.

Provides efficient line-based containment lookups using a pre-built
per-file interval index, replacing the O(N) scan approach with
O(log N) binary search.
"""

from __future__ import annotations

import bisect
from collections import defaultdict

from synaptiq.core.graph.graph import KnowledgeGraph
from synaptiq.core.graph.model import NodeLabel


def build_name_index(
    graph: KnowledgeGraph,
    labels: tuple[NodeLabel, ...],
) -> dict[str, list[str]]:
    """Build a mapping from symbol names to their node IDs.

    Iterates over all nodes matching the given *labels* and groups
    them by name.  Multiple symbols can share the same name across
    different files, so each entry maps to a list of node IDs.

    This is the shared implementation used by calls, heritage, and
    type analysis phases.
    """
    index: dict[str, list[str]] = {}
    for label in labels:
        for node in graph.get_nodes_by_label(label):
            index.setdefault(node.name, []).append(node.id)
    return index


class FileSymbolIndex:
    """Pre-built per-file interval index for fast containment lookups.

    Stores ``(start_line, end_line, span, node_id)`` tuples sorted by
    ``start_line`` alongside a pre-computed ``start_lines`` list for
    O(log N) binary search without per-lookup list creation.  The per-file
    maximum span bounds the leftward scan during containment lookups.
    """

    __slots__ = ("_entries", "_start_lines", "_max_spans", "_cols")

    def __init__(
        self,
        entries: dict[str, list[tuple[int, int, int, str]]],
        start_lines: dict[str, list[int]],
        max_spans: dict[str, int],
        cols: dict[str, tuple[int, int]] | None = None,
    ) -> None:
        self._entries = entries
        self._start_lines = start_lines
        self._max_spans = max_spans
        # node_id -> (start_col, end_col) for symbols that begin or end
        # mid-line (``properties["cols"]``, e.g. object-literal members).
        self._cols = cols or {}

    def get_cols(self, node_id: str) -> tuple[int, int] | None:
        return self._cols.get(node_id)

    def get_entries(self, file_path: str) -> list[tuple[int, int, int, str]] | None:
        return self._entries.get(file_path)

    def get_start_lines(self, file_path: str) -> list[int] | None:
        return self._start_lines.get(file_path)

    def get_max_span(self, file_path: str) -> int:
        return self._max_spans.get(file_path, 0)

def build_file_symbol_index(
    graph: KnowledgeGraph,
    labels: tuple[NodeLabel, ...],
) -> FileSymbolIndex:
    """Build a per-file sorted interval index for fast containment lookups.

    For each file, symbols are stored as ``(start_line, end_line, span, node_id)``
    tuples sorted by ``start_line``.  A pre-computed ``start_lines`` list per file
    avoids redundant list creation during lookups.

    Args:
        graph: The knowledge graph containing parsed symbol nodes.
        labels: Which node labels to include in the index.

    Returns:
        A :class:`FileSymbolIndex` with entries and pre-computed start lines.
    """
    entries: dict[str, list[tuple[int, int, int, str]]] = defaultdict(list)
    cols: dict[str, tuple[int, int]] = {}

    for label in labels:
        for node in graph.get_nodes_by_label(label):
            if node.file_path and node.start_line > 0:
                span = node.end_line - node.start_line
                entries[node.file_path].append(
                    (node.start_line, node.end_line, span, node.id)
                )
                node_cols = node.properties.get("cols")
                if isinstance(node_cols, (list, tuple)) and len(node_cols) == 2:
                    cols[node.id] = (int(node_cols[0]), int(node_cols[1]))

    for file_entries in entries.values():
        file_entries.sort(key=lambda t: t[0])

    start_lines: dict[str, list[int]] = {
        fp: [e[0] for e in file_entries] for fp, file_entries in entries.items()
    }

    max_spans: dict[str, int] = {
        fp: max(e[2] for e in file_entries) for fp, file_entries in entries.items()
    }

    return FileSymbolIndex(entries, start_lines, max_spans, cols)

def find_containing_symbol(
    line: int,
    file_path: str,
    file_symbol_index: FileSymbolIndex,
    column: int = -1,
) -> str | None:
    """Find the most specific symbol whose line range contains *line*.

    Uses binary search on the pre-built index for O(log N) lookup instead
    of scanning all nodes.

    Args:
        line: The source line number to look up.
        file_path: Path to the file containing the line.
        file_symbol_index: Pre-built index from :func:`build_file_symbol_index`.
        column: 0-based column of the lookup point, or -1 for line-only. With a
            column, a symbol that starts or ends mid-line (``properties["cols"]``)
            does not contain points before its start or after its end.

    Returns:
        The node ID of the most specific (smallest span) containing symbol,
        or ``None`` if no symbol contains the given line.
    """
    entries = file_symbol_index.get_entries(file_path)
    if not entries:
        return None

    # Binary search: find the rightmost entry whose start_line <= line.
    start_lines = file_symbol_index.get_start_lines(file_path)
    if not start_lines:
        return None
    idx = bisect.bisect_right(start_lines, line) - 1
    if idx < 0:
        return None

    # Entries after idx start past *line* and cannot contain it.  Scanning
    # left, no entry whose start is more than max_span lines before *line*
    # can contain it either — that bound makes the scan exact (unlike a
    # fixed window, which silently missed wide enclosing symbols).
    #
    # Symbol ranges come from tree-sitter AST nodes, which nest properly:
    # two ranges that both contain *line* must be ancestor/descendant, and
    # the one with the later start is the inner one.  The FIRST containing
    # entry found scanning leftward is therefore the most specific — return
    # immediately instead of scanning on for a smaller span (which kept the
    # scan O(file) when one symbol spanned the whole file).
    min_start = line - file_symbol_index.get_max_span(file_path)

    for i in range(idx, -1, -1):
        start, end, _span, nid = entries[i]
        if start < min_start:
            break
        if start <= line <= end:
            cols = file_symbol_index.get_cols(nid) if column >= 0 else None
            if cols is not None and (
                (line == start and column < cols[0]) or (line == end and column >= cols[1])
            ):
                continue  # same line, but outside the symbol: try the enclosing one
            return nid

    return None
