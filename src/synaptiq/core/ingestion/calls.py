"""Phase 5: Call tracing for Synaptiq.

Takes FileParseData from the parser phase and resolves call expressions to
target symbol nodes, creating CALLS relationships with confidence scores.

Resolution priority:
1. Same-file exact match (confidence 1.0)
2. Import-resolved match (confidence 1.0)
3. Global fuzzy match (confidence 0.5)
4. Receiver method resolution (confidence 0.8)
"""

from __future__ import annotations

import bisect
import logging
from collections.abc import Callable
from pathlib import PurePosixPath

from synaptiq.core.graph.edge_roles import ROLE_REGISTER, case_role, merge_roles
from synaptiq.core.graph.graph import KnowledgeGraph
from synaptiq.core.graph.model import (
    GraphNode,
    GraphRelationship,
    NodeLabel,
    RelType,
    generate_id,
)
from synaptiq.core.ingestion.parser_phase import FileParseData, assign_symbol_ids
from synaptiq.core.ingestion.symbol_lookup import (
    FileSymbolIndex,
    build_file_symbol_index,
    build_name_index,
    find_containing_symbol,
)
from synaptiq.core.parsers.base import CallInfo, DispatchCase

logger = logging.getLogger(__name__)

_CALLABLE_LABELS: tuple[NodeLabel, ...] = (
    NodeLabel.FUNCTION,
    NodeLabel.METHOD,
    NodeLabel.CLASS,
)

# Confidence assigned to weak references (object-literal shorthand) that
# only resolve via global fuzzy matching.  Low enough to read as "uncertain"
# in every consumer, but the edge still exists — dropping it entirely made
# dead-code detection flag symbols whose only reference was the shorthand.
_WEAK_REF_CONFIDENCE = 0.3

_JS_FAMILY_SUFFIXES: tuple[str, ...] = (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs")

# Names that should never produce CALLS edges.  These are language builtins,
# stdlib utilities, framework hooks, and common JS/TS globals whose definitions
# do not exist in the user's codebase.  Filtering them before resolution
# prevents low-confidence global-fuzzy matches against short, common names.
_CALL_BLOCKLIST: frozenset[str] = frozenset({
    # Python builtins
    "print", "len", "range", "map", "filter", "sorted", "list", "dict",
    "set", "str", "int", "float", "bool", "type", "super", "isinstance",
    "issubclass", "hasattr", "getattr", "setattr", "open", "iter", "next",
    "zip", "enumerate", "any", "all", "min", "max", "sum", "abs", "round",
    "repr", "id", "hash", "dir", "vars", "input", "format", "tuple",
    "frozenset", "bytes", "bytearray", "memoryview", "object", "property",
    "classmethod", "staticmethod", "delattr", "callable", "compile", "eval",
    "exec", "globals", "locals", "breakpoint", "exit", "quit",
    # Python stdlib — common method names that collide with user-defined symbols
    "append", "extend", "update", "pop", "get", "items", "keys", "values",
    "split", "join", "strip", "replace", "startswith", "endswith", "lower",
    "upper", "encode", "decode", "read", "write", "close",
    # JS/TS built-in globals
    "console", "setTimeout", "setInterval", "clearTimeout", "clearInterval",
    "JSON", "Array", "Object", "Promise", "Math", "Date", "Error", "Symbol",
    "parseInt", "parseFloat", "isNaN", "isFinite", "encodeURIComponent",
    "decodeURIComponent", "fetch", "require", "exports", "module",
    "document", "window", "process", "Buffer", "URL",
    # JS/TS dotted method names extracted as bare call names
    "log", "error", "warn", "info", "debug",
    "parse", "stringify",
    "assign", "freeze",
    "isArray", "from", "of",
    "resolve", "reject", "race",
    "floor", "ceil", "random",
    # React hooks
    "useState", "useEffect", "useRef", "useCallback", "useMemo",
    "useContext", "useReducer", "useLayoutEffect", "useImperativeHandle",
    "useDebugValue", "useId", "useTransition", "useDeferredValue",
})

# Ruby Kernel / Enumerable builtins and common framework macros whose
# definitions do not live in the user's codebase.  These are kept separate
# from ``_CALL_BLOCKLIST`` and applied ONLY to Ruby files: many of these names
# (``find``, ``select``, ``count``, ``merge``, ``send``, ``first``, ``sort`` …)
# are perfectly ordinary user-defined function/method names in Python and
# TS/JS, so blocklisting them globally would silently drop legitimate CALLS
# edges in non-Ruby codebases.
_RUBY_CALL_BLOCKLIST: frozenset[str] = frozenset({
    "puts", "p", "pp", "require_relative", "autoload", "load",
    "attr_accessor", "attr_reader", "attr_writer", "include", "prepend",
    "raise", "fail", "throw", "catch", "loop", "lambda", "proc", "send",
    "public_send", "respond_to?", "instance_variable_get",
    "instance_variable_set", "define_method", "method_missing",
    "new", "dup", "clone", "to_s", "to_sym", "to_a", "to_h", "to_i", "to_f",
    "each", "each_with_index", "each_with_object", "select", "reject",
    "reduce", "inject", "find", "detect", "collect", "flat_map", "sort",
    "sort_by", "group_by", "count", "first", "last", "push", "concat",
    "fetch", "merge", "key?", "nil?", "empty?", "blank?", "present?",
    "freeze!", "tap", "then", "yield_self",
})

# Go builtin functions whose definitions do not live in the user's codebase.
# Kept separate from ``_CALL_BLOCKLIST`` and applied ONLY to Go files: several
# of these names (``make``, ``new``, ``copy``, ``delete``, ``close``, ``min``,
# ``max``, ``clear``, ``append`` ...) are perfectly ordinary user-defined
# function names in Python/TS/Ruby, so blocklisting them globally would drop
# legitimate CALLS edges in non-Go codebases.
_GO_CALL_BLOCKLIST: frozenset[str] = frozenset({
    "append", "cap", "clear", "close", "complex", "copy", "delete", "imag",
    "len", "make", "max", "min", "new", "panic", "print", "println", "real",
    "recover",
})


_JS_TS_SUFFIXES = (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".mts", ".cts")


def _build_import_cache(
    file_path: str,
    graph: KnowledgeGraph,
) -> dict[str, set[str]]:
    """Build {symbol_name -> set of imported file_paths} for a file.

    The special key ``"*"`` contains file paths from wildcard/full-module imports.
    """
    source_file_id = generate_id(NodeLabel.FILE, file_path)
    import_rels = graph.get_outgoing(source_file_id, RelType.IMPORTS)

    cache: dict[str, set[str]] = {}
    for rel in import_rels:
        target_node = graph.get_node(rel.target)
        if target_node is None:
            continue
        symbols_str = rel.properties.get("symbols", "")
        imported_names = {s.strip() for s in symbols_str.split(",") if s.strip()}
        if not imported_names:
            cache.setdefault("*", set()).add(target_node.file_path)
        else:
            for sym_name in imported_names:
                # ``b=a`` (``import { a as b }``): calls use ``b``; ``"=b"``
                # records the original name(s) to look up in the target.
                local, _, original = sym_name.partition("=")
                cache.setdefault(local, set()).add(target_node.file_path)
                if original:
                    cache.setdefault("=" + local, set()).add(original)
    return cache


def _build_call_index_by_file(
    call_index: dict[str, list[str]],
    graph: KnowledgeGraph,
) -> dict[str, dict[str, list[str]]]:
    """Group *call_index* candidates into ``{name: {file_path: [node_ids]}}``.

    ``resolve_call`` and ``_resolve_self_method`` both need to answer "is
    there a symbol named X defined in THIS file" -- previously a linear scan
    over every same-name candidate in the whole repo.  For a common name
    that recurs across many files (``run``, ``get``, ``process``, ...) that
    scan cost is O(repo-wide candidates) *per call site*.  Building this
    index once up front turns each same-file lookup into an O(1) dict hit.

    Iterates each name's candidates in *call_index*'s existing order, so
    every per-file bucket preserves the original candidate order -- required
    for callers whose resolution picks the first matching candidate.
    """
    by_file: dict[str, dict[str, list[str]]] = {}
    for name, candidate_ids in call_index.items():
        buckets: dict[str, list[str]] = {}
        for nid in candidate_ids:
            node = graph.get_node(nid)
            if node is None:
                continue
            buckets.setdefault(node.file_path, []).append(nid)
        by_file[name] = buckets
    return by_file


def resolve_call(
    call: CallInfo,
    file_path: str,
    call_index: dict[str, list[str]],
    graph: KnowledgeGraph,
    caller_class_name: str | None = None,
    import_cache: dict[str, set[str]] | None = None,
    call_index_by_file: dict[str, dict[str, list[str]]] | None = None,
) -> tuple[str | None, float]:
    """Resolve a call expression to a target node ID and confidence score.

    Resolution strategy (tried in order):

    1. **Same-file exact match** (confidence 1.0) -- the called symbol is
       defined in the same file as the caller.
    2. **Import-resolved match** (confidence 1.0) -- the called name was
       imported into this file; find the symbol in the imported file.
    3. **Global fuzzy match** (confidence 0.5) -- any symbol with this name
       anywhere in the codebase.  If multiple matches exist, the one sharing
       the longest directory prefix with the caller is preferred.
       Skipped when there are more than 5 candidates (too ambiguous).

    For method calls (``call.receiver`` is non-empty):
    - If the receiver is ``"self"`` or ``"this"``, look for a method with
      that name in the same class (same file, matching class_name).
    - Otherwise, try to resolve the method name globally.

    Args:
        call: The parsed call information.
        file_path: Path to the file containing the call.
        call_index: Mapping from symbol names to node IDs built by
            :func:`build_name_index`.
        graph: The knowledge graph.
        caller_class_name: Optional class name of the calling symbol,
            used to scope ``self``/``this`` method resolution.
        import_cache: Optional pre-built import cache for the file.
        call_index_by_file: Optional ``{name: {file_path: [node_ids]}}``
            index built by :func:`_build_call_index_by_file`.  When given,
            same-file resolution (step 1 below, and ``self``/``this``
            resolution) is an O(1) dict hit instead of scanning every
            same-name candidate across the repo.  Falls back to the linear
            scan over *candidate_ids* when omitted, so direct callers (e.g.
            tests) keep working unchanged.

    Returns:
        A tuple of ``(node_id, confidence)`` or ``(None, 0.0)`` if the
        call cannot be resolved.
    """
    name = call.name
    receiver = call.receiver

    if receiver in ("self", "this"):
        result = _resolve_self_method(
            name,
            file_path,
            call_index,
            graph,
            caller_class_name,
            call_index_by_file=call_index_by_file,
        )
        if result is not None:
            return result, 1.0

    # Without type info the receiver doesn't help — fall through to name-based resolution.
    candidate_ids = call_index.get(name, [])
    if not candidate_ids:
        # Only an aliased barrel re-export (``export { a as b }``, JS/TS only)
        # can resolve a name no symbol carries.
        if not file_path.endswith(_JS_TS_SUFFIXES):
            return None, 0.0
        effective_cache = import_cache if import_cache is not None else _build_import_cache(
            file_path, graph
        )
        target = _resolve_via_imports(name, [], graph, effective_cache, call_index)
        return (target, 1.0) if target is not None else (None, 0.0)

    # 1. Same-file exact match.  With the auxiliary by-file index this is a
    # single dict hit; without it, fall back to the original linear scan
    # over every same-name candidate across the repo.
    if call_index_by_file is not None:
        same_file_ids = call_index_by_file.get(name, {}).get(file_path)
        if same_file_ids:
            return same_file_ids[0], 1.0
    else:
        for nid in candidate_ids:
            node = graph.get_node(nid)
            if node is not None and node.file_path == file_path:
                return nid, 1.0

    # 2. Import-resolved match.
    effective_cache = import_cache if import_cache is not None else _build_import_cache(
        file_path, graph
    )
    imported_target = _resolve_via_imports(
        name, candidate_ids, graph, effective_cache, call_index
    )
    if imported_target is not None:
        return imported_target, 1.0

    # 3. Global fuzzy match, limited to candidates the caller could plausibly
    # reach (same language family; for JS/TS the same or an imported
    # workspace package) — skip when still too many candidates (ambiguous).
    in_scope = _fuzzy_scope(
        file_path, graph, effective_cache, member_call=receiver not in ("", "self", "this")
    )
    fuzzy_ids = [nid for nid in candidate_ids if in_scope(graph.get_node(nid))]
    if not fuzzy_ids or len(fuzzy_ids) > 5:
        return None, 0.0
    return _pick_closest(fuzzy_ids, graph, caller_file_path=file_path), 0.5


#: Extension -> language family for cross-file guesses. TS and JS share one
#: family (they import each other); an unknown extension has no family and is
#: never filtered.
_FAMILY_BY_SUFFIX: dict[str, str] = {
    ".py": "python",
    ".go": "go",
    **dict.fromkeys((".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs"), "js"),
    **dict.fromkeys((".rb", ".rake", ".ru", ".gemspec", ".rbi"), "ruby"),
}


def _language_family(path: str) -> str:
    return _FAMILY_BY_SUFFIX.get(PurePosixPath(path).suffix.lower(), "")


def _fuzzy_scope(
    file_path: str,
    graph: KnowledgeGraph,
    import_cache: dict[str, set[str]] | None,
    *,
    member_call: bool = False,
) -> Callable[[GraphNode | None], bool]:
    """Predicate: may a caller in *file_path* guess this candidate by name?

    Used for the name-only tiers (0.5 global fuzzy and the 0.8 global
    receiver-method match), never for same-file or import-resolved matches.

    * The candidate must be in the caller's language family (no TS -> Go).
    * JS/TS caller in a repo with workspace packages: the candidate must sit in
      the caller's own package or in a package the caller's file imports from.
      A file under no named package (a mockup or vendored tree) counts as its
      own scope, so it is reachable only by import.
    * JS/TS member call (``a.b.query()``, *member_call*): a free function or
      class is reachable only from a file the caller imports — a method call
      on an object cannot invoke an unrelated top-level ``query``.
    """
    family = _language_family(file_path)
    if not family:
        return lambda node: node is not None

    imported_paths: set[str] = set()
    if import_cache:
        for paths in import_cache.values():
            imported_paths |= paths

    workspace = graph.workspace if family == "js" and graph.workspace else None
    caller_pkg: str | None = None
    allowed_pkgs: set[str | None] = set()
    if workspace is not None:
        caller_pkg = workspace.package_of(file_path)
        allowed_pkgs = {caller_pkg} | {workspace.package_of(p) for p in imported_paths}
    js_member_call = member_call and family == "js"

    def in_scope(node: GraphNode | None) -> bool:
        if node is None:
            return False
        cand_family = _language_family(node.file_path)
        if cand_family and cand_family != family:
            return False
        if workspace is not None and workspace.package_of(node.file_path) not in allowed_pkgs:
            return False
        if (
            js_member_call
            and node.label is not NodeLabel.METHOD
            and node.file_path not in imported_paths
        ):
            return False
        return True

    return in_scope

def _resolve_self_method(
    method_name: str,
    file_path: str,
    call_index: dict[str, list[str]],
    graph: KnowledgeGraph,
    caller_class_name: str | None = None,
    call_index_by_file: dict[str, dict[str, list[str]]] | None = None,
) -> str | None:
    """Find a method with *method_name* in the same file and class.

    When the receiver is ``self`` or ``this`` the target must be a Method
    node defined in the same file.  If *caller_class_name* is provided,
    candidates are further filtered to the same class.

    When *call_index_by_file* is given, the candidate list is pre-scoped to
    *file_path* (O(1) dict hit) instead of scanning every *method_name*
    candidate across the repo; the filtering loop below is otherwise
    unchanged (and still re-checks ``file_path`` so behavior is identical
    either way).
    """
    if call_index_by_file is not None:
        candidate_ids = call_index_by_file.get(method_name, {}).get(file_path, [])
    else:
        candidate_ids = call_index.get(method_name, [])

    fallback: str | None = None
    for nid in candidate_ids:
        node = graph.get_node(nid)
        if (
            node is not None
            and node.label == NodeLabel.METHOD
            and node.file_path == file_path
        ):
            if caller_class_name and node.class_name == caller_class_name:
                return nid
            if fallback is None:
                fallback = nid
    return fallback

def _resolve_via_imports(
    name: str,
    candidate_ids: list[str],
    graph: KnowledgeGraph,
    import_cache: dict[str, set[str]],
    call_index: dict[str, list[str]] | None = None,
) -> str | None:
    """Check if *name* was imported and resolve to the target using cached data.

    Uses the pre-built *import_cache* (from :func:`_build_import_cache`)
    to avoid re-scanning IMPORTS relationships for every call in the same file.
    *call_index* lets barrel following look up a symbol renamed by an aliased
    re-export.
    """
    if not import_cache:
        return None

    imported_file_paths = import_cache.get(name, set()) | import_cache.get("*", set())
    if not imported_file_paths:
        return None

    # An aliased import (``import { a as b }``) names ``a`` in the target.
    for original in sorted(import_cache.get("=" + name, ())):
        original_ids = (call_index or {}).get(original, [])
        for nid in original_ids:
            node = graph.get_node(nid)
            if node is not None and node.file_path in import_cache[name]:
                return nid
        hit = _resolve_via_reexports(
            original, original_ids, graph, import_cache[name], call_index
        )
        if hit is not None:
            return hit

    for nid in candidate_ids:
        node = graph.get_node(nid)
        if node is not None and node.file_path in imported_file_paths:
            return nid

    return _resolve_via_reexports(name, candidate_ids, graph, imported_file_paths, call_index)


#: Bound on barrel-of-barrel chains followed from one import.
_MAX_REEXPORT_DEPTH = 8


def _reexported_as(reexports: str, name: str) -> str | None:
    """Name to look up behind a re-export edge for an import of *name*.

    Entries are ``x`` (same name), ``b=a`` (``export { a as b }``) or ``*``;
    ``None`` when the edge does not re-export *name*.
    """
    wildcard = False
    for entry in reexports.split(","):
        exported, _, local = entry.partition("=")
        if exported == name:
            return local or name
        if entry == "*":
            wildcard = True
    return name if wildcard else None


def _resolve_via_reexports(
    name: str,
    candidate_ids: list[str],
    graph: KnowledgeGraph,
    imported_file_paths: set[str],
    call_index: dict[str, list[str]] | None = None,
) -> str | None:
    """Follow barrel re-exports from the imported files to *name*'s definition.

    ``import { x } from "./barrel"`` where ``barrel/index.ts`` only does
    ``export * from "./x"`` (or ``export { x } from "./x"``): the imported file
    defines nothing, so walk its re-export IMPORTS edges (marked ``reexports``
    by :func:`~synaptiq.core.ingestion.imports.process_imports`; only the TS/JS
    parser emits them) breadth-first. An aliased entry (``b=a``) renames the
    name looked up past that edge; its candidates come from *call_index*. The
    first level that reaches a file defining a candidate decides; more than one
    distinct candidate there is ambiguous and resolves to ``None`` so the
    caller falls back to fuzzy.
    """
    by_name: dict[str, dict[str, list[str]]] = {}

    def candidates_in(lookup: str, path: str) -> list[str]:
        by_path = by_name.get(lookup)
        if by_path is None:
            ids = candidate_ids if lookup == name else (call_index or {}).get(lookup, [])
            by_path = {}
            for nid in ids:
                node = graph.get_node(nid)
                if node is not None:
                    by_path.setdefault(node.file_path, []).append(nid)
            by_name[lookup] = by_path
        return by_path.get(path, [])

    visited = {(path, name) for path in imported_file_paths}
    frontier = sorted(visited)
    for _ in range(_MAX_REEXPORT_DEPTH):
        next_frontier: list[tuple[str, str]] = []
        for path, lookup in frontier:
            file_id = generate_id(NodeLabel.FILE, path)
            for rel in graph.get_outgoing(file_id, RelType.IMPORTS):
                reexports = rel.properties.get("reexports", "")
                if not reexports:
                    continue
                next_name = _reexported_as(reexports, lookup)
                if next_name is None:
                    continue
                target = graph.get_node(rel.target)
                if target is None or (target.file_path, next_name) in visited:
                    continue
                visited.add((target.file_path, next_name))
                next_frontier.append((target.file_path, next_name))
        if not next_frontier:
            return None
        hits = {nid for path, lookup in next_frontier for nid in candidates_in(lookup, path)}
        if len(hits) == 1:
            return hits.pop()
        if hits:
            return None
        frontier = next_frontier
    return None


def _common_prefix_len(a: str, b: str) -> int:
    """Return the length of the common directory prefix between two paths."""
    parts_a = a.split("/")
    parts_b = b.split("/")
    common = 0
    for pa, pb in zip(parts_a, parts_b):
        if pa == pb:
            common += 1
        else:
            break
    return common


def _pick_closest(
    candidate_ids: list[str],
    graph: KnowledgeGraph,
    caller_file_path: str = "",
) -> str | None:
    """Pick the candidate sharing the longest directory prefix with the caller.

    Falls back to shortest file path when no caller path is provided.
    Returns ``None`` if no candidates can be resolved to actual nodes.
    """
    best_id: str | None = None
    best_score: tuple[int, int] = (-1, 0)

    for nid in candidate_ids:
        node = graph.get_node(nid)
        if node is None:
            continue
        if caller_file_path:
            prefix = _common_prefix_len(caller_file_path, node.file_path)
            score = (prefix, -len(node.file_path))
        else:
            score = (0, -len(node.file_path))
        if score > best_score:
            best_score = score
            best_id = nid

    return best_id


def _add_calls_edge(
    source_id: str,
    target_id: str,
    confidence: float,
    graph: KnowledgeGraph,
    seen: set[str],
    role: str = "",
) -> None:
    """Create a deduplicated CALLS relationship.

    A repeat pair keeps the highest confidence, so a later 0.8 receiver-method
    match upgrades an earlier 0.5 name guess (the storage writers coalesce
    CALLS per pair to the max confidence the same way), and merges *role* into
    the stored role set (``""`` = direct), so a callee reached from several
    switch cases, or from a case and a plain call, carries every provenance.
    """
    rel_id = f"calls:{source_id}->{target_id}"
    if rel_id not in seen:
        seen.add(rel_id)
        properties: dict[str, object] = {"confidence": confidence}
        if role:
            properties["role"] = role
        graph.add_relationship(
            GraphRelationship(
                id=rel_id,
                type=RelType.CALLS,
                source=source_id,
                target=target_id,
                properties=properties,
            )
        )
        return
    existing = graph.get_relationship(rel_id)
    if existing is None:
        return
    if confidence > existing.properties.get("confidence", 0.0):
        existing.properties["confidence"] = confidence
    current = existing.properties.get("role", "")
    merged = merge_roles(current, role)
    if merged != current:
        existing.properties["role"] = merged


def _dispatch_role(
    line: int, caller_start_line: int, cases: list[DispatchCase], column: int = -1
) -> str:
    """Role for a call on *line*: the innermost string switch case holding it.

    Only cases inside the calling symbol count, so a function defined within a
    case body does not inherit the case. ``""`` when no case applies. When the
    call and the case both carry a column (``-1`` = unknown), positions compare
    as ``(line, column)`` so several cases on one line stay apart.
    """

    def _pos(ln: int, col: int) -> tuple[int, int]:
        return (ln, col if col >= 0 and column >= 0 else 0)

    call_pos = (line, column if column >= 0 else 0)
    best: DispatchCase | None = None
    best_key: tuple = ()
    for case in cases:
        start = _pos(case.start_line, case.start_col)
        end = (case.end_line, case.end_col if case.end_col >= 0 and column >= 0 else 1 << 30)
        if not (start <= call_pos <= end):
            continue
        if case.start_line < caller_start_line:
            continue
        key = (start, (-end[0], -end[1]))
        if best is None or key > best_key:
            best, best_key = case, key
    if best is None:
        return ""
    role = case_role(best.discriminant, best.keys)
    if role and best.also_unkeyed:
        role = merge_roles(role, "")
    return role

def _resolve_receiver_method(
    receiver: str,
    method_name: str,
    source_id: str,
    file_path: str,
    call_index: dict[str, list[str]],
    graph: KnowledgeGraph,
    seen: set[str],
    role: str = "",
    import_cache: dict[str, set[str]] | None = None,
) -> None:
    """Resolve ``Receiver.method()`` to the METHOD node and create a CALLS edge.

    Looks for a METHOD node whose ``name`` matches *method_name* and whose
    ``class_name`` matches *receiver*.  Searches same-file first, then
    globally; a global match must pass :func:`_fuzzy_scope` (same language
    family and, for JS/TS, the same or an imported workspace package).
    """
    same_file_match: str | None = None
    global_match: str | None = None
    in_scope = _fuzzy_scope(file_path, graph, import_cache)

    for nid in call_index.get(method_name, []):
        node = graph.get_node(nid)
        if (
            node is not None
            and node.label == NodeLabel.METHOD
            and node.class_name == receiver
        ):
            if node.file_path == file_path:
                same_file_match = nid
                break
            elif global_match is None and in_scope(node):
                global_match = nid

    target = same_file_match or global_match
    if target is not None:
        _add_calls_edge(source_id, target, 0.8, graph, seen, role)


def _build_var_type_map(parse_data: list[FileParseData]) -> dict[str, dict[str, str]]:
    """Build a per-file {var_name → type_name} map from variable type info.

    Used to resolve receiver method calls like ``pool.acquire()`` where
    ``pool`` was declared as ``const pool = new Pool()``.
    """
    result: dict[str, dict[str, str]] = {}
    for fpd in parse_data:
        if fpd.parse_result.variable_types:
            file_map: dict[str, str] = {}
            for vt in fpd.parse_result.variable_types:
                file_map.setdefault(vt.var_name, vt.type_name)
            result[fpd.file_path] = file_map
    return result


def process_calls(
    parse_data: list[FileParseData],
    graph: KnowledgeGraph,
) -> None:
    """Resolve call expressions and create CALLS relationships in the graph.

    For each call expression in the parse data:

    1. Determine which symbol in the file *contains* the call (by line
       number range).
    2. Resolve the call to a target symbol node.
    3. Create a CALLS relationship from the containing symbol to the
       target, with a ``confidence`` property.

    Skips calls where:
    - The call name is in the blocklist (builtins/stdlib/globals).
    - The containing symbol cannot be determined.
    - The target cannot be resolved.
    - A relationship with the same ID already exists (deduplication).

    Args:
        parse_data: File parse results from the parser phase.
        graph: The knowledge graph to populate with CALLS relationships.
    """
    call_index = build_name_index(graph, _CALLABLE_LABELS)
    call_index_by_file = _build_call_index_by_file(call_index, graph)
    file_sym_index = build_file_symbol_index(graph, _CALLABLE_LABELS)
    var_type_map = _build_var_type_map(parse_data)
    bare_index, bare_index_by_file = _bare_name_indexes(call_index, call_index_by_file, graph)
    seen: set[str] = set()

    for fpd in parse_data:
        import_cache = _build_import_cache(fpd.file_path, graph)

        # Ruby's Enumerable/Kernel and Go's builtin names collide with ordinary
        # user function names in other languages, so only fold each in for its
        # own language's files.
        if fpd.language == "ruby":
            blocklist = _CALL_BLOCKLIST | _RUBY_CALL_BLOCKLIST
        elif fpd.language == "go":
            blocklist = _CALL_BLOCKLIST | _GO_CALL_BLOCKLIST
        else:
            blocklist = _CALL_BLOCKLIST

        dispatch_cases = fpd.parse_result.dispatch_cases
        member_roles: dict[tuple[int, str], str] = {}
        for line, name, member_role in fpd.parse_result.member_roles:
            key = (line, name)
            prev = member_roles.get(key)
            member_roles[key] = merge_roles(prev, member_role) if prev else member_role
        for call in fpd.parse_result.calls:
            # Builtin/stdlib names never resolve as call targets, but their
            # callback arguments are real references — `rows.map(formatRow)`
            # must still link formatRow or dead-code false-flags it.
            blocklisted = (
                call.name in blocklist and call.receiver not in ("self", "this")
            )

            source_id = find_containing_symbol(
                call.line, fpd.file_path, file_sym_index, call.column
            )
            if source_id is None:
                # Module-level call outside any function/class body.
                # Attribute to the File node so the target still gets a
                # CALLS edge (prevents false-positive dead-code flags).
                source_id = generate_id(NodeLabel.FILE, fpd.file_path)

            role = ""
            if dispatch_cases:
                caller = graph.get_node(source_id)
                caller_start = caller.start_line if caller is not None else 0
                role = _dispatch_role(call.line, caller_start, dispatch_cases, call.column)
            if member_roles and (call.line, call.name) in member_roles:
                member_role = member_roles[(call.line, call.name)]
                role = merge_roles(role, member_role) if role else member_role

            if not blocklisted:
                # Determine caller class for self/this resolution.
                caller_class_name: str | None = None
                if call.receiver in ("self", "this"):
                    source_node = graph.get_node(source_id)
                    if source_node is not None:
                        caller_class_name = source_node.class_name

                # A bare name never reaches an object-literal property.
                target_id, confidence = resolve_call(
                    call, fpd.file_path,
                    call_index if call.receiver else bare_index, graph,
                    caller_class_name=caller_class_name,
                    import_cache=import_cache,
                    call_index_by_file=(
                        call_index_by_file if call.receiver else bare_index_by_file
                    ),
                )
                if target_id is not None:
                    # Weak references (object-literal shorthand) resolved only
                    # by global fuzzy matching keep their edge — removing it
                    # would let dead-code flag genuinely-referenced symbols —
                    # but at a confidence that marks them clearly uncertain.
                    if call.is_weak_ref and confidence < 0.8:
                        confidence = _WEAK_REF_CONFIDENCE
                    _add_calls_edge(source_id, target_id, confidence, graph, seen, role)

            # Callback arguments: bare identifiers passed as arguments
            # (e.g. map(transform, items), Depends(get_db)).
            for arg_name in call.arguments:
                if arg_name in blocklist:
                    continue
                arg_call = CallInfo(name=arg_name, line=call.line)
                arg_id, arg_conf = resolve_call(
                    arg_call, fpd.file_path, bare_index, graph,
                    import_cache=import_cache,
                    call_index_by_file=bare_index_by_file,
                )
                if arg_id is not None:
                    _add_calls_edge(source_id, arg_id, arg_conf * 0.8, graph, seen, role)

            # Receiver: link to the class and resolve the method on it.
            receiver = call.receiver
            if blocklisted:
                continue
            if receiver and receiver not in ("self", "this"):
                receiver_call = CallInfo(name=receiver, line=call.line)
                recv_id, recv_conf = resolve_call(
                    receiver_call, fpd.file_path, bare_index, graph,
                    import_cache=import_cache,
                    call_index_by_file=bare_index_by_file,
                )
                if recv_id is not None:
                    _add_calls_edge(source_id, recv_id, recv_conf, graph, seen, role)

                # Use type-inferred name when available (e.g., pool → Pool).
                resolved_receiver = (
                    var_type_map.get(fpd.file_path, {}).get(receiver, receiver)
                )

                _resolve_receiver_method(
                    resolved_receiver, call.name, source_id, fpd.file_path,
                    call_index, graph, seen, role, import_cache=import_cache,
                )

        # Decorators are implicit calls — @cost_decorator on a function is
        # equivalent to calling cost_decorator(func).  Create CALLS edges
        # from the decorated symbol to the decorator definition.  IDs come
        # from the same assignment logic as the parser phase so collision
        # suffixes (#L) attach the edge to the right duplicate.  The parser
        # phase already computed these while creating the symbol nodes
        # (process_parsing's Phase 2) and carries them on the FileParseData
        # it returns — reuse them instead of recomputing over every symbol
        # in the repo a second time.  Falls back to recomputing for
        # FileParseData built outside process_parsing (direct construction
        # in tests, diff.py's scoped-diff path).
        symbol_ids = (
            fpd.symbol_ids
            if fpd.symbol_ids is not None
            else assign_symbol_ids(fpd.parse_result.symbols, fpd.file_path)
        )
        for symbol, source_id in zip(fpd.parse_result.symbols, symbol_ids):
            if not symbol.decorators or source_id is None:
                continue

            for dec_name in symbol.decorators:
                # Strip the base name for dotted decorators (e.g. "app.route" → "route")
                # but also try the full dotted name.
                base_name = dec_name.rsplit(".", 1)[-1] if "." in dec_name else dec_name
                call_obj = CallInfo(name=base_name, line=symbol.start_line)
                target_id, confidence = resolve_call(
                    call_obj, fpd.file_path, call_index, graph,
                    import_cache=import_cache,
                    call_index_by_file=call_index_by_file,
                )
                if target_id is None and "." in dec_name:
                    # Try full dotted name as well.
                    call_obj = CallInfo(name=dec_name, line=symbol.start_line)
                    target_id, confidence = resolve_call(
                        call_obj, fpd.file_path, call_index, graph,
                        import_cache=import_cache,
                        call_index_by_file=call_index_by_file,
                    )
                if target_id is None:
                    continue

                _add_calls_edge(source_id, target_id, confidence, graph, seen)

        _add_registration_edges(fpd, symbol_ids, file_sym_index, graph, seen)


def is_object_literal_member(node: GraphNode, class_names_in_file: set[str]) -> bool:
    """Whether *node* is a TS/JS object-literal member, which bare names never reach.

    A TS/JS Method whose ``class_name`` names no Class in its own file. Uses
    only id-derived fields, so incremental manifest stubs qualify too.
    """
    return (
        node.label == NodeLabel.METHOD
        and node.file_path.endswith(_JS_FAMILY_SUFFIXES)
        and node.class_name not in class_names_in_file
    )


def _bare_name_indexes(
    call_index: dict[str, list[str]],
    call_index_by_file: dict[str, dict[str, list[str]]],
    graph: KnowledgeGraph,
) -> tuple[dict[str, list[str]], dict[str, dict[str, list[str]]]]:
    """Call indexes without TS/JS object-literal members.

    ``{ getX: () => getX() }`` calls the imported ``getX``, not itself: an
    object-literal member is reachable only through its object, so
    receiver-less names (bare calls, callback arguments, receivers) must not
    resolve to it. A member is a TS/JS Method whose ``class_name`` names no
    Class in its file — decided from id-derived fields only, so the
    incremental path's manifest stubs filter exactly like a full build.
    """
    classes_by_file: dict[str, set[str]] = {}
    for cls in graph.get_nodes_by_label(NodeLabel.CLASS):
        classes_by_file.setdefault(cls.file_path, set()).add(cls.name)
    prop_ids = {
        nid
        for ids in call_index.values()
        for nid in ids
        if (node := graph.get_node(nid)) is not None
        and is_object_literal_member(node, classes_by_file.get(node.file_path, set()))
    }
    if not prop_ids:
        return call_index, call_index_by_file
    bare_index = {
        name: kept
        for name, ids in call_index.items()
        if (kept := [i for i in ids if i not in prop_ids])
    }
    bare_by_file = {
        name: {
            fp: kept
            for fp, ids in buckets.items()
            if (kept := [i for i in ids if i not in prop_ids])
        }
        for name, buckets in call_index_by_file.items()
    }
    return bare_index, bare_by_file


def _add_registration_edges(
    fpd: FileParseData,
    symbol_ids: list[str | None],
    file_sym_index: FileSymbolIndex,
    graph: KnowledgeGraph,
    seen: set[str],
) -> None:
    """Link each escaping object-literal method to the code that hands it out.

    In ``createPlugin() { return lib({ onEvent: async () => {...} }) }`` the
    framework behind ``lib`` calls ``onEvent``, so ``createPlugin`` (the File
    for module-level objects) gets a CALLS edge with role ``register`` to
    ``onEvent``: impact paths run through the property into its registrar,
    and dispatched properties are not dead code.
    """
    for symbol, symbol_id in zip(fpd.parse_result.symbols, symbol_ids):
        if symbol_id is None or not symbol.properties.get("escapes"):
            continue
        source_id = _enclosing_symbol(
            symbol.start_line, symbol.end_line, symbol_id, fpd.file_path, file_sym_index
        ) or generate_id(NodeLabel.FILE, fpd.file_path)
        # Merges into a direct call from the registrar (``direct;register``).
        _add_calls_edge(source_id, symbol_id, 1.0, graph, seen, ROLE_REGISTER)


def _enclosing_symbol(
    start_line: int,
    end_line: int,
    exclude_id: str,
    file_path: str,
    file_sym_index: FileSymbolIndex,
) -> str | None:
    """Innermost indexed symbol strictly enclosing ``[start_line, end_line]``."""
    entries = file_sym_index.get_entries(file_path)
    start_lines = file_sym_index.get_start_lines(file_path)
    if not entries or not start_lines:
        return None
    idx = bisect.bisect_right(start_lines, start_line) - 1
    min_start = start_line - file_sym_index.get_max_span(file_path)
    best: tuple[int, str] | None = None
    while idx >= 0 and entries[idx][0] >= min_start:
        s, e, span, nid = entries[idx]
        encloses = s <= start_line and end_line <= e and (s < start_line or e > end_line)
        if nid != exclude_id and encloses and (best is None or span < best[0]):
            best = (span, nid)
        idx -= 1
    return best[1] if best else None
