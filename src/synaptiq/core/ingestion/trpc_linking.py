"""tRPC links — client and helper calls to router procedures.

A participant of :mod:`~synaptiq.core.ingestion.cross_file_links`:

* :func:`trpc_link_facts` — per file, from its own parse: the routers it
  declares (``const billingRouter = router({...})``: procedure keys -> method
  ids, mounted sub-routers -> imported names), its proxy-client calls
  (``client.billing.getX.query()``) and its string-keyed helper calls
  (``callRouterMethod(caller.balanceSheets, "getView", ...)``), each with the
  calling symbol's id. Stored under ``link_facts["trpc"]`` on the File node.
* :func:`compute_trpc_edges` — the join: one path map per root router (a
  router no other router mounts, or ``[trpc] root``), matched against each
  call's trailing receiver segments. ``cross_file_links.compute_links`` turns
  each hit into a CALLS link, confidence 0.9, role ``trpc:<path>``.
"""

from __future__ import annotations

import bisect
import logging
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tree_sitter import Node, Parser

from synaptiq.core.graph.edge_roles import ROLE_TRPC
from synaptiq.core.graph.graph import KnowledgeGraph
from synaptiq.core.graph.model import NodeLabel, generate_id
from synaptiq.core.ingestion.symbol_lookup import FileSymbolIndex, find_containing_symbol

logger = logging.getLogger(__name__)

#: CALLS confidence of a tRPC link: inferred from names, not types.
TRPC_CONFIDENCE = 0.9

#: Key of a file's tRPC facts inside its ``link_facts``.
FACTS_KEY = "trpc"

#: Terminal methods of the tRPC proxy client / React-Query utils.
PROXY_TERMINALS: frozenset[str] = frozenset(
    {
        "query",
        "mutate",
        "useQuery",
        "useSuspenseQuery",
        "useInfiniteQuery",
        "useMutation",
        "queryOptions",
        "mutationOptions",
        "queryKey",
        "fetch",
        "prefetch",
        "ensureData",
        "invalidate",
        "getData",
        "setData",
    }
)

#: Callees that build a router from an object literal of procedures.
ROUTER_CALLEES: frozenset[str] = frozenset({"router", "createTRPCRouter", "createRouter"})

DEFAULT_STRING_CALL_HELPERS: tuple[str, ...] = ("callRouterMethod",)

_JS_FAMILY = (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs")
_ROUTER_HINT = re.compile(r"\b(?:router|createTRPCRouter|createRouter)\s*\(")
_IDENT = re.compile(r"[A-Za-z_$][\w$]*")
# helper(a.b.c [as T], "name"  — the helper name is filtered at join time.
# Possessive quantifiers keep the scan linear: an ``as`` cast consumes up to the
# next ``,`` / ``(`` / ``)`` and never gives characters back to ``\s*``.
_STRING_CALL = re.compile(
    r"\b([A-Za-z_$][\w$]*+)\s*+\(\s*+"
    r"([A-Za-z_$][\w$]*+(?:\??\.[A-Za-z_$][\w$]*+)++)"
    r"(?:\s++as\b[^,()]*+)?+\s*+,\s*+([\"'`])([A-Za-z_$][\w$]*+)\3"
)
_NEWLINE = re.compile("\n")


@dataclass(frozen=True)
class TrpcConfig:
    """``synaptiq.toml`` ``[trpc]``: helper names and an optional root router."""

    string_call_helpers: tuple[str, ...] = DEFAULT_STRING_CALL_HELPERS
    root: str = ""


def load_trpc_config(repo_path: Path | None) -> TrpcConfig:
    """Read ``[trpc]`` from ``synaptiq.toml``; defaults when absent or invalid."""
    if repo_path is None:
        return TrpcConfig()
    path = repo_path / "synaptiq.toml"
    if not path.is_file():
        return TrpcConfig()
    try:
        table = tomllib.loads(path.read_text(encoding="utf-8")).get("trpc", {})
    except (OSError, tomllib.TOMLDecodeError):
        logger.warning("synaptiq.toml is not valid TOML; using default [trpc] settings")
        return TrpcConfig()
    if not isinstance(table, dict):
        return TrpcConfig()
    helpers = table.get("string_call_helpers", list(DEFAULT_STRING_CALL_HELPERS))
    if not isinstance(helpers, list) or not all(isinstance(h, str) for h in helpers):
        helpers = list(DEFAULT_STRING_CALL_HELPERS)
    root = table.get("root", "")
    return TrpcConfig(tuple(helpers), root if isinstance(root, str) else "")


# ---------------------------------------------------------------------------
# Per-file facts
# ---------------------------------------------------------------------------


def trpc_link_facts(
    fpd: Any, graph: KnowledgeGraph, file_index: FileSymbolIndex
) -> dict[str, Any]:
    """``{"trpc": facts}`` for one parsed JS/TS file, or ``{}`` when it has none.

    Needs the file's symbol nodes and IMPORTS edges (after ``process_imports``
    and ``process_calls``).
    """
    from synaptiq.core.ingestion.calls import _build_import_cache

    path = fpd.file_path
    if not path.endswith(_JS_FAMILY):
        return {}
    file_id = generate_id(NodeLabel.FILE, path)

    def caller_of(line: int, column: int = -1) -> str:
        return find_containing_symbol(line, path, file_index, column) or file_id

    facts: dict[str, Any] = {}
    content = fpd.content or ""
    if content and _ROUTER_HINT.search(content):
        routers = _extract_routers(content, path, graph, _build_import_cache(path, graph))
        if routers:
            facts["routers"] = routers

    calls = []
    for call in fpd.parse_result.calls:
        if call.name not in PROXY_TERMINALS or "." not in call.receiver:
            continue
        segments = _segments(call.receiver)
        if len(segments) >= 2:
            calls.append([caller_of(call.line, call.column), ".".join(segments)])
    if calls:
        facts["calls"] = sorted({tuple(c) for c in calls})

    string_calls = set()
    newlines: list[int] | None = None
    for match in _STRING_CALL.finditer(content):
        if newlines is None:
            newlines = [m.start() for m in _NEWLINE.finditer(content)]
        before = bisect.bisect_left(newlines, match.start())
        line = before + 1
        line_start = newlines[before - 1] + 1 if before else 0
        column = len(content[line_start : match.start()].encode("utf-8"))
        segments = _segments(match.group(2))
        string_calls.add(
            (caller_of(line, column), match.group(1), ".".join([*segments, match.group(4)]))
        )
    if string_calls:
        facts["string_calls"] = sorted(string_calls)

    return {FACTS_KEY: _jsonable(facts)} if facts else {}


def _jsonable(facts: dict[str, Any]) -> dict[str, Any]:
    """Tuples -> lists, so in-memory facts equal their JSON round-trip."""
    out = dict(facts)
    for key in ("calls", "string_calls"):
        if key in out:
            out[key] = [list(item) for item in out[key]]
    return out


def _segments(receiver: str) -> list[str]:
    """Identifier segments after the last non-identifier one (``a().b.c`` -> ``b, c``)."""
    parts = [p.strip().rstrip("?!") for p in receiver.split(".")]
    tail: list[str] = []
    for part in reversed(parts):
        if not _IDENT.fullmatch(part):
            break
        tail.append(part)
    return list(reversed(tail))


def _extract_routers(
    content: str, path: str, graph: KnowledgeGraph, import_cache: dict[str, set[str]]
) -> dict[str, Any]:
    """``{router_var: {"procs": {path: method_id}, "mounts": {path: [name, files]}}}``."""
    from synaptiq.core.parsers.typescript import (
        JS_LANGUAGE,
        TS_LANGUAGE,
        TSX_LANGUAGE,
        TypeScriptParser,
        _callee_name,
        _unwrap_expression,
    )

    if path.endswith(".ts"):
        language = TS_LANGUAGE
    elif path.endswith(".tsx"):
        language = TSX_LANGUAGE
    else:
        language = JS_LANGUAGE
    tree = Parser(language).parse(content.encode("utf-8"))

    methods = {
        (n.name, n.start_line): n.id
        for n in graph.get_nodes_by_label(NodeLabel.METHOD)
        if n.file_path == path
    }

    def router_object(value: Node | None) -> Node | None:
        if value is None:
            return None
        value = _unwrap_expression(value)
        if value.type != "call_expression" or _callee_name(value) not in ROUTER_CALLEES:
            return None
        args = value.child_by_field_name("arguments")
        if args is None or args.named_child_count == 0:
            return None
        first = _unwrap_expression(args.named_children[0])
        return first if first.type == "object" else None

    def walk_router(obj: Node, prefix: str, procs: dict, mounts: dict) -> None:
        for pair in obj.named_children:
            if pair.type != "pair":
                continue
            key_node = pair.child_by_field_name("key")
            value = pair.child_by_field_name("value")
            if key_node is None or value is None:
                continue
            key = TypeScriptParser._property_key_name(key_node)
            if not key:
                continue
            full = f"{prefix}{key}"
            inner = router_object(value)
            unwrapped = _unwrap_expression(value)
            if inner is not None:
                walk_router(inner, f"{full}.", procs, mounts)
            elif unwrapped.type == "identifier":
                name = unwrapped.text.decode()
                files = sorted(import_cache.get(name, set()) | {path})
                mounts[full] = [name, files]
            elif TypeScriptParser._property_function_value(value) is not None:
                method_id = methods.get((key, pair.start_point[0] + 1))
                if method_id is not None:
                    procs[full] = method_id

    routers: dict[str, Any] = {}
    stack = [tree.root_node]
    while stack:
        node = stack.pop()
        if node.type == "variable_declarator":
            name_node = node.child_by_field_name("name")
            obj = router_object(node.child_by_field_name("value"))
            if obj is not None and name_node is not None and name_node.type == "identifier":
                procs: dict[str, str] = {}
                mounts: dict[str, list] = {}
                walk_router(obj, "", procs, mounts)
                routers[name_node.text.decode()] = {"procs": procs, "mounts": mounts}
        stack.extend(node.children)
    return routers


# ---------------------------------------------------------------------------
# Join
# ---------------------------------------------------------------------------


def compute_trpc_edges(
    facts_by_file: dict[str, dict[str, Any]], config: TrpcConfig
) -> dict[tuple[str, str], str]:
    """``{(caller_id, procedure_id): path}`` for every resolvable tRPC call.

    *facts_by_file* is the cross-file ``link_facts`` map; only its ``trpc`` part is read.
    """
    routers: dict[tuple[str, str], dict[str, Any]] = {}
    by_name: dict[str, list[tuple[str, str]]] = {}
    trpc = {
        path: facts[FACTS_KEY]
        for path, facts in facts_by_file.items()
        if isinstance(facts.get(FACTS_KEY), dict)
    }
    for path in sorted(trpc):
        for name, router in (trpc[path].get("routers") or {}).items():
            routers[(path, name)] = router
            by_name.setdefault(name, []).append((path, name))

    def resolve(ref: list) -> tuple[str, str] | None:
        name, files = ref[0], set(ref[1])
        local = [key for key in by_name.get(name, []) if key[0] in files]
        if len(local) == 1:
            return local[0]
        anywhere = by_name.get(name, [])
        return anywhere[0] if not local and len(anywhere) == 1 else None

    mounted: set[tuple[str, str]] = set()
    edges_of: dict[tuple[str, str], dict[str, tuple[str, str]]] = {}
    for key, router in routers.items():
        resolved = {}
        for mount_path, ref in router.get("mounts", {}).items():
            target = resolve(ref)
            if target is not None and target != key:
                resolved[mount_path] = target
                mounted.add(target)
        edges_of[key] = resolved

    if config.root:
        roots = [key for key in routers if key[1] == config.root]
    else:
        roots = [key for key in routers if key not in mounted]

    # path -> set of procedure ids, per root (scoped: no cross-root merging).
    path_maps: list[dict[str, str]] = []
    for root in roots:
        table: dict[str, str] = {}
        stack = [(root, "", frozenset({root}))]
        while stack:
            key, prefix, seen = stack.pop()
            for proc_path, method_id in routers[key].get("procs", {}).items():
                table.setdefault(f"{prefix}{proc_path}", method_id)
            for mount_path, target in edges_of[key].items():
                if target not in seen:
                    stack.append((target, f"{prefix}{mount_path}.", seen | {target}))
        path_maps.append(table)

    def match(segments: list[str]) -> tuple[str, str] | None:
        # Longest trailing path wins; the first segment is the client, unchecked.
        for k in range(len(segments) - 1, 0, -1):
            candidate = ".".join(segments[-k:])
            hits = {table[candidate] for table in path_maps if candidate in table}
            if len(hits) == 1:
                return hits.pop(), candidate
            if hits:
                return None  # same path under several roots: ambiguous
        return None

    helpers = set(config.string_call_helpers)
    edges: dict[tuple[str, str], str] = {}
    for path in sorted(trpc):
        facts = trpc[path]
        sites = [(caller, receiver) for caller, receiver in facts.get("calls", [])]
        sites += [
            (caller, target)
            for caller, helper, target in facts.get("string_calls", [])
            if helper in helpers
        ]
        for caller, dotted in sites:
            hit = match(dotted.split("."))
            if hit is not None:
                edges.setdefault((caller, hit[0]), hit[1])
    return edges


def trpc_role(path: str) -> str:
    """The CALLS role token of a tRPC link to the procedure at *path*."""
    return f"{ROLE_TRPC}:{path}"
