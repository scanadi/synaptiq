"""Linked-records phase — binds repo records (e.g. business rules) to code.

Runs after call tracing, like :mod:`rest_linking`. Reads the ``[records]``
table of ``synaptiq.toml``, parses every record file under the configured
folders, and resolves each ``symbol`` anchor on ``(file_path, name)`` and each
``path`` anchor on indexed File nodes. The result is a
:class:`~synaptiq.core.records.model.RecordIndex` stored in standalone tables
outside ``NodeLabel`` (see ``LadybugBackend.write_linked_records``).

Two entry points share one resolver:

* :func:`process_record_linking` — the full pipeline, resolving against the
  in-memory graph (the result rides ``bulk_load``'s ``.rebuild`` swap).
* :func:`refresh_linked_records` — the incremental paths, resolving against
  storage after the delta is applied, so a record-only edit is picked up
  without a full rebuild.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Protocol

from synaptiq.core.graph.graph import KnowledgeGraph
from synaptiq.core.graph.model import NodeLabel, generate_id
from synaptiq.core.records.model import (
    RESOLVED_DECLARED,
    RESOLVED_EXTERNAL,
    RESOLVED_PATH,
    RESOLVED_SYMBOL,
    UNRESOLVED,
    AnchorTarget,
    LinkedRecord,
    RecordIndex,
    RecordsConfig,
    RecordsConfigError,
    load_config,
    parse_records,
    rows_to_index,
)

logger = logging.getLogger(__name__)

_NON_SYMBOL_LABELS = frozenset(
    {NodeLabel.FILE, NodeLabel.FOLDER, NodeLabel.COMMUNITY, NodeLabel.PROCESS}
)
_NON_SYMBOL_PREFIXES = tuple(f"{label.value}:" for label in _NON_SYMBOL_LABELS)


class _Lookup(Protocol):
    def symbols_in(self, paths: set[str]) -> Iterable[tuple[str, str, str]]: ...

    def indexed_files(self) -> set[str]: ...


class GraphLookup:
    """Anchor lookup over an in-memory :class:`KnowledgeGraph`."""

    def __init__(self, graph: KnowledgeGraph) -> None:
        self._graph = graph

    def symbols_in(self, paths: set[str]) -> list[tuple[str, str, str]]:
        return [
            (node.id, node.name, node.file_path)
            for node in self._graph.iter_nodes()
            if node.label not in _NON_SYMBOL_LABELS and node.file_path in paths
        ]

    def indexed_files(self) -> set[str]:
        return {node.file_path for node in self._graph.get_nodes_by_label(NodeLabel.FILE)}


class StorageLookup:
    """Anchor lookup over a committed storage backend."""

    def __init__(self, storage: Any) -> None:
        self._storage = storage

    def symbols_in(self, paths: set[str]) -> list[tuple[str, str, str]]:
        if not paths:
            return []
        rows = (
            self._storage.execute_raw(
                "MATCH (n) WHERE n.file_path IN $paths RETURN n.id, n.name, n.file_path",
                parameters={"paths": sorted(paths)},
            )
            or []
        )
        return [
            (row[0], row[1] or "", row[2] or "")
            for row in rows
            if row[0] and not str(row[0]).startswith(_NON_SYMBOL_PREFIXES)
        ]

    def indexed_files(self) -> set[str]:
        rows = self._storage.execute_raw("MATCH (f:File) RETURN f.file_path") or []
        return {row[0] for row in rows if row and row[0]}


def _declares(repo_path: Path, rel_path: str, name: str) -> bool:
    """Whether *rel_path* declares *name* (constants are parsed, not indexed)."""
    try:
        text = (repo_path / rel_path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return False
    escaped = re.escape(name)
    declaration = re.compile(
        r"(?:^|[^\w$.])(?:function\*?|const|let|var|class|interface|type|enum|namespace|def)"
        rf"\s+{escaped}(?![\w$])"
        rf"|^{escaped}\s*(?::[^=\n]+)?=(?!=)",
        re.MULTILINE,
    )
    return bool(declaration.search(text))


def _resolve(records: list[LinkedRecord], lookup: _Lookup, repo_path: Path) -> list[str]:
    """Fill every anchor's targets in place; return one warning per unresolved anchor."""
    symbol_paths = {
        anchor.symbol_parts()[0]
        for record in records
        for anchor in record.anchors
        if anchor.kind == "symbol"
    }
    by_key: dict[tuple[str, str], list[str]] = {}
    for node_id, name, file_path in lookup.symbols_in(symbol_paths):
        by_key.setdefault((file_path, name), []).append(node_id)
    files = lookup.indexed_files()

    warnings: list[str] = []
    for record in records:
        for anchor in record.anchors:
            anchor.targets = []
            if anchor.kind == "symbol":
                path, name = anchor.symbol_parts()
                ids = sorted(by_key.get((path, name), []))
                if ids:
                    anchor.targets = [AnchorTarget(RESOLVED_SYMBOL, nid) for nid in ids]
                elif name and _declares(repo_path, path, name):
                    file_id = generate_id(NodeLabel.FILE, path) if path in files else ""
                    anchor.targets = [AnchorTarget(RESOLVED_DECLARED, file_id)]
            elif anchor.kind == "path":
                prefix = anchor.value.rstrip("/")
                matched = sorted(f for f in files if f == prefix or f.startswith(f"{prefix}/"))
                if matched:
                    anchor.targets = [
                        AnchorTarget(RESOLVED_PATH, generate_id(NodeLabel.FILE, f)) for f in matched
                    ]
                elif prefix and (repo_path / prefix).exists():
                    anchor.targets = [AnchorTarget(RESOLVED_PATH, "")]
            else:
                anchor.targets = [AnchorTarget(RESOLVED_EXTERNAL)]
            if not anchor.targets:
                anchor.targets = [AnchorTarget(UNRESOLVED)]
                warnings.append(
                    f"{record.record_id}: {anchor.kind} anchor {anchor.value} "
                    "matches no indexed symbol or file"
                )
    return warnings


def link_records(
    repo_path: Path,
    lookup: _Lookup,
    previous_fingerprint: dict[str, str] | None = None,
) -> RecordIndex | None:
    """Parse and resolve the repo's records, or ``None`` when no config enables them."""
    try:
        config = load_config(repo_path)
    except RecordsConfigError as exc:
        logger.warning("%s", exc)
        return RecordIndex(config=RecordsConfig(paths=()), warnings=[str(exc)])
    if config is None:
        return None
    records, warnings, fingerprint = parse_records(repo_path, config)
    warnings.extend(_resolve(records, lookup, repo_path))
    for warning in warnings:
        logger.warning("linked records: %s", warning)
    index = RecordIndex(config=config, records=records, warnings=warnings, fingerprint=fingerprint)
    if previous_fingerprint is not None:
        paths = set(fingerprint) | set(previous_fingerprint)
        index.changed_files = sum(
            1 for p in paths if fingerprint.get(p) != previous_fingerprint.get(p)
        )
    return index


def process_record_linking(repo_path: Path, graph: KnowledgeGraph) -> RecordIndex | None:
    """Pipeline phase: resolve records against *graph* and attach them to it."""
    index = link_records(repo_path, GraphLookup(graph))
    graph.linked_records = index
    return index


def record_paths_among(repo_path: Path, rel_paths: Iterable[str]) -> list[str]:
    """The *rel_paths* that are ``*.md`` files under the configured ``[records]`` folders."""
    try:
        config = load_config(repo_path)
    except RecordsConfigError:
        return []
    if config is None:
        return []
    return [
        rel
        for rel in rel_paths
        if rel.endswith(".md") and any(rel.startswith(f"{folder}/") for folder in config.paths)
    ]


def read_stored_index(storage: Any) -> RecordIndex | None:
    """The stored :class:`RecordIndex`, or ``None`` for no/old/unreadable tables."""
    reader = getattr(storage, "read_linked_records", None)
    if reader is None:
        return None
    try:
        raw = reader()
        return rows_to_index(raw) if isinstance(raw, dict) else None
    except Exception:
        logger.debug("reading linked records failed", exc_info=True)
        return None


def refresh_linked_records(repo_path: Path, storage: Any) -> RecordIndex | None:
    """Re-resolve records against committed *storage* and rewrite their tables.

    Caller holds the write lock. Records are re-resolved on every call, not only
    when a record file changed, because a code edit can remove an anchored symbol.
    """
    writer = getattr(storage, "write_linked_records", None)
    if writer is None:
        return None
    try:
        previous = read_stored_index(storage)
        index = link_records(
            repo_path,
            StorageLookup(storage),
            previous_fingerprint=previous.fingerprint if previous is not None else {},
        )
        if index is None and previous is None:
            return None
        writer(index)
    except Exception:
        logger.warning(
            "linked-record refresh failed after the incremental apply; the next analyze "
            "rewrites them",
            exc_info=True,
        )
        return None
    return index
