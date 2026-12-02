"""MCP server for Synaptiq — exposes code intelligence tools over stdio transport.

Registers twenty tools and three resources that give AI agents and MCP clients
access to the Synaptiq knowledge graph.  The server lazily initialises a
:class:`LadybugBackend` from the ``.synaptiq/kuzu`` index in the current
working directory.

Concurrency
-----------
Uses an :class:`AsyncRWLock` so multiple read queries can run in parallel.
Write operations (file watcher) acquire an exclusive write lock.

Usage::

    # MCP server only
    synaptiq mcp

    # MCP server with live file watching (recommended)
    synaptiq serve --watch
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from concurrent.futures import Future
from pathlib import Path
from typing import TYPE_CHECKING

from mcp import types
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Resource, TextContent, Tool

from synaptiq.core.daemon.rwlock import AsyncRWLock
from synaptiq.core.daemon.socket_client import PrimaryPromotedError
from synaptiq.core.daemon.socket_server import DISPATCH_TIMEOUT
from synaptiq.core.storage.ladybug_backend import LadybugBackend
from synaptiq.mcp.resources import get_dead_code_list, get_overview, get_schema

if TYPE_CHECKING:
    from synaptiq.core.daemon.socket_client import SocketClient

from synaptiq.mcp.freshness import freshness_trailer
from synaptiq.mcp.secret_scanner import redact as _redact_secrets
from synaptiq.mcp.token_budget import truncate_response, wrap_with_metadata
from synaptiq.mcp.tools import (
    handle_call_path,
    handle_communities,
    handle_context,
    handle_coupling,
    handle_cycles,
    handle_cypher,
    handle_dead_code,
    handle_detect_changes,
    handle_explain,
    handle_export,
    handle_file_context,
    handle_forget,
    handle_impact,
    handle_list_repos,
    handle_query,
    handle_recall,
    handle_record_impact,
    handle_records_unclassified,
    handle_remember,
    handle_review_risk,
    handle_suggest,
    handle_test_impact,
)

logger = logging.getLogger(__name__)

_storage: LadybugBackend | None = None
_storage_init_lock = threading.Lock()
# First-use open shared by every concurrent caller, and a short negative cache
# so a failing open (a writer holding the index) is not retried per call.
_open_inflight: "Future[LadybugBackend] | None" = None
_open_failure: tuple[float, BaseException] | None = None
_OPEN_FAILURE_TTL_SECONDS = 2.0
_rwlock: AsyncRWLock | None = None
_proxy_client: "SocketClient | None" = None


def set_proxy_client(client: "SocketClient | None") -> None:
    """Inject a socket client for proxy mode."""
    global _proxy_client  # noqa: PLW0603
    _proxy_client = client


def set_storage(storage: LadybugBackend) -> None:
    """Inject a pre-initialised storage backend (e.g. from ``synaptiq serve --watch``)."""
    global _storage  # noqa: PLW0603
    _storage = storage


def set_rwlock(rwlock: AsyncRWLock) -> None:
    """Inject a shared RWLock for coordinating storage access with the file watcher."""
    global _rwlock  # noqa: PLW0603
    _rwlock = rwlock


async def _dispatch_under_read_lock(fn: object, *args: object) -> str:
    """Run *fn* in a thread with timeout, optionally under a shared read lock."""
    coro = asyncio.to_thread(fn, *args)
    if _rwlock is not None:
        async with _rwlock.reader():
            return await asyncio.wait_for(coro, timeout=DISPATCH_TIMEOUT)
    return await asyncio.wait_for(coro, timeout=DISPATCH_TIMEOUT)


def _get_storage() -> LadybugBackend:
    """Lazily initialise and return the LadybugDB storage backend.

    Looks for a ``.synaptiq/kuzu`` index in the current working directory.
    If it exists, the backend is initialised from that path.  Otherwise a
    bare (uninitialised) backend is returned so that tools can still be
    called without crashing.

    If the database is genuinely corrupt (a verified mid-write-kill signature,
    or an index left behind by the former KuzuDB backend), ``open_with_recovery``
    deletes it along with meta.json and — because this is a read-only open with
    nothing left to serve — raises rather than returning an empty backend, so
    the failure is loud instead of silently answering as if the repo had no
    code. Any other open failure (schema mismatch, lock, ...) propagates
    unchanged, leaving the index untouched. The next ``serve --watch`` or
    ``analyze`` invocation rebuilds cleanly.
    """
    global _storage, _open_inflight, _open_failure  # noqa: PLW0603
    # The lock only guards this state; the (up to 10 s) open runs outside it.
    # Concurrent first calls wait on one shared future, so the index is opened
    # once and a failure reaches every waiter at once.
    with _storage_init_lock:
        if _storage is not None:
            return _storage
        if _open_failure is not None:
            failed_at, error = _open_failure
            if time.monotonic() - failed_at < _OPEN_FAILURE_TTL_SECONDS:
                raise error
            _open_failure = None
        future = _open_inflight
        owner = future is None
        if owner:
            future = _open_inflight = Future()
    if not owner:
        return future.result()
    try:
        storage = _open_storage()
    except BaseException as exc:
        with _storage_init_lock:
            _open_failure = (time.monotonic(), exc)
            _open_inflight = None
        future.set_exception(exc)
        raise
    with _storage_init_lock:
        _storage = storage
        _open_inflight = None
    future.set_result(storage)
    return storage


def _open_storage() -> LadybugBackend:
    """Open the cwd's index read-only (bounded lock wait), or a bare backend."""
    from synaptiq.core.storage import read_wait
    from synaptiq.core.storage.ladybug_backend import is_lock_error

    db_path = Path.cwd() / ".synaptiq" / "kuzu"
    if not db_path.exists():
        logger.warning("No .synaptiq/kuzu index found in %s", Path.cwd())
        return LadybugBackend()
    try:
        # A lock conflict (a writer, or another process's WAL probe) is
        # retried with the CLI's bounded backoff first.
        storage = read_wait.open_read_only_with_wait(
            db_path, Path.cwd() / ".synaptiq" / "meta.json"
        )
    except RuntimeError as exc:
        if is_lock_error(exc):
            # Another process holds the database read-write
            # (e.g. ``synaptiq serve --watch``). LadybugDB allows
            # read-only opens only when no writer exists.
            raise RuntimeError(
                "The Synaptiq database is locked by another process "
                "(likely `synaptiq serve --watch`). Connect through "
                "that server instead of starting a standalone "
                "`synaptiq mcp` instance."
            ) from exc
        raise
    logger.info("Initialised storage (read-only) from %s", db_path)
    return storage


TOOLS: list[Tool] = [
    Tool(
        name="synaptiq_list_repos",
        description="List all indexed repositories with their stats.",
        inputSchema={
            "type": "object",
            "properties": {},
        },
    ),
    Tool(
        name="synaptiq_query",
        description=(
            "Search the knowledge graph using hybrid (keyword + vector) search. "
            "Returns ranked symbols matching the query."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query text.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of results (default 20).",
                    "default": 20,
                },
                "focus_files": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Bias results toward symbols in these files using Personalized PageRank."
                    ),
                },
                "max_tokens": {
                    "type": "integer",
                    "description": "Maximum response size in tokens.",
                },
            },
            "required": ["query"],
        },
    ),
    Tool(
        name="synaptiq_context",
        description=(
            "Get a 360-degree view of a symbol: callers, callees, type references, "
            "heritage, and community membership."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "symbol": {
                    "type": "string",
                    "description": "Name of the symbol to look up.",
                },
                "focus_files": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Bias results toward symbols near these files using Personalized PageRank."
                    ),
                },
                "max_tokens": {
                    "type": "integer",
                    "description": "Maximum response size in tokens.",
                },
            },
            "required": ["symbol"],
        },
    ),
    Tool(
        name="synaptiq_impact",
        description=(
            "Blast radius analysis: find all symbols affected by changing a given symbol, "
            "grouped by depth. Every row shows its path confidence (product of call-edge "
            "confidences), a 'via' label for how the call was found (call, REST), and "
            "[heuristic] when reached through a low-confidence edge."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "symbol": {
                    "type": "string",
                    "description": "Name of the symbol to analyse.",
                },
                "depth": {
                    "type": "integer",
                    "description": "Maximum traversal depth (default 3, max 10).",
                    "default": 3,
                },
                "min_confidence": {
                    "type": "number",
                    "description": (
                        "Omit rows whose path confidence is below this (0-1, default 0)."
                    ),
                    "default": 0,
                },
                "max_tokens": {
                    "type": "integer",
                    "description": "Maximum response size in tokens.",
                },
            },
            "required": ["symbol"],
        },
    ),
    Tool(
        name="synaptiq_dead_code",
        description="List all symbols detected as dead (unreachable) code.",
        inputSchema={
            "type": "object",
            "properties": {
                "max_tokens": {
                    "type": "integer",
                    "description": "Maximum response size in tokens.",
                },
            },
        },
    ),
    Tool(
        name="synaptiq_detect_changes",
        description=(
            "Parse a git diff and map changed files/lines to affected symbols "
            "in the knowledge graph."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "diff": {
                    "type": "string",
                    "description": "Raw git diff output.",
                },
            },
            "required": ["diff"],
        },
    ),
    Tool(
        name="synaptiq_cypher",
        description="Execute a raw Cypher query against the knowledge graph.",
        inputSchema={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Cypher query string.",
                },
            },
            "required": ["query"],
        },
    ),
    Tool(
        name="synaptiq_coupling",
        description=(
            "Show temporal coupling for a file: which files change together in git history, "
            "and flag hidden dependencies (co-change without static import)."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Relative file path to analyse.",
                },
                "min_strength": {
                    "type": "number",
                    "description": "Minimum coupling strength threshold (default 0.3).",
                    "default": 0.3,
                },
            },
            "required": ["file_path"],
        },
    ),
    Tool(
        name="synaptiq_call_path",
        description=("Find the shortest call chain between two symbols via BFS traversal."),
        inputSchema={
            "type": "object",
            "properties": {
                "from_symbol": {
                    "type": "string",
                    "description": "Name of the source symbol.",
                },
                "to_symbol": {
                    "type": "string",
                    "description": "Name of the target symbol.",
                },
                "max_depth": {
                    "type": "integer",
                    "description": "Maximum BFS depth (default 10).",
                    "default": 10,
                },
            },
            "required": ["from_symbol", "to_symbol"],
        },
    ),
    Tool(
        name="synaptiq_communities",
        description=(
            "List detected communities (Leiden clusters), or drill into a specific "
            "community to see its members and cross-community processes."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "community": {
                    "type": "string",
                    "description": "Optional community name to drill into.",
                },
                "max_tokens": {
                    "type": "integer",
                    "description": "Maximum response size in tokens.",
                },
            },
        },
    ),
    Tool(
        name="synaptiq_explain",
        description=(
            "Get a narrative explanation of a symbol: its role, callers, callees, "
            "community, and process memberships."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "symbol": {
                    "type": "string",
                    "description": "Name of the symbol to explain.",
                },
            },
            "required": ["symbol"],
        },
    ),
    Tool(
        name="synaptiq_review_risk",
        description=(
            "Assess PR risk from a git diff: scores risk based on entry point hits, "
            "missing co-change files, downstream dependents, and community crossings."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "diff": {
                    "type": "string",
                    "description": "Raw git diff output.",
                },
            },
            "required": ["diff"],
        },
    ),
    Tool(
        name="synaptiq_file_context",
        description=(
            "Get comprehensive context for a file: symbols, imports, importers, "
            "coupling, dead code, and communities."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Relative file path to analyse.",
                },
            },
            "required": ["file_path"],
        },
    ),
    Tool(
        name="synaptiq_cycles",
        description=("Detect circular dependencies using strongly connected components (igraph)."),
        inputSchema={
            "type": "object",
            "properties": {
                "min_size": {
                    "type": "integer",
                    "description": "Minimum cycle size to report (default 2).",
                    "default": 2,
                },
                "max_tokens": {
                    "type": "integer",
                    "description": "Maximum response size in tokens.",
                },
            },
        },
    ),
    Tool(
        name="synaptiq_test_impact",
        description=(
            "Find tests likely affected by code changes. Accepts either a git diff "
            "or a list of symbol names."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "diff": {
                    "type": "string",
                    "description": "Raw git diff output.",
                },
                "symbols": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of symbol names to check test impact for.",
                },
            },
        },
    ),
    Tool(
        name="synaptiq_remember",
        description=(
            "Persist a fact about the codebase for recall in future sessions. "
            "Useful for storing architectural insights discovered during analysis."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "key": {
                    "type": "string",
                    "description": "Unique key identifying the fact.",
                },
                "value": {
                    "type": "string",
                    "description": "The fact or insight to remember.",
                },
                "category": {
                    "type": "string",
                    "description": ("Optional category (e.g. 'architecture', 'pattern')."),
                },
            },
            "required": ["key", "value"],
        },
    ),
    Tool(
        name="synaptiq_recall",
        description=(
            "Retrieve previously stored facts about the codebase. "
            "Searches by key (exact) or fuzzy word overlap across all facts."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Key or search query to look up.",
                },
            },
            "required": ["query"],
        },
    ),
    Tool(
        name="synaptiq_forget",
        description="Remove a previously stored fact by key.",
        inputSchema={
            "type": "object",
            "properties": {
                "key": {
                    "type": "string",
                    "description": "Key of the fact to remove.",
                },
            },
            "required": ["key"],
        },
    ),
    Tool(
        name="synaptiq_suggest",
        description=(
            "Get suggested tool calls for a natural language question. "
            "Returns an ordered sequence of recommended Synaptiq tools and arguments."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "Natural language question about the codebase.",
                },
            },
            "required": ["question"],
        },
    ),
    Tool(
        name="synaptiq_export",
        description=(
            "Graph-aware context packing: traverse from a symbol and return all "
            "structurally relevant code in a single response. Replaces multiple "
            "round-trip tool calls with one comprehensive result."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "symbol": {
                    "type": "string",
                    "description": "Name of the starting symbol.",
                },
                "depth": {
                    "type": "integer",
                    "description": "Traversal depth (default 2, max 4).",
                    "default": 2,
                },
                "include_source": {
                    "type": "boolean",
                    "description": "Include full source code of each symbol (default true).",
                    "default": True,
                },
                "max_tokens": {
                    "type": "integer",
                    "description": "Maximum response size in tokens.",
                },
            },
            "required": ["symbol"],
        },
    ),
]


async def list_tools() -> list[Tool]:
    """Return the list of available Synaptiq tools."""
    return TOOLS


def _apply_response_pipeline(result: str, max_tokens: int | None = None) -> str:
    """Apply secret scanning, token budgeting, freshness, and metadata to a tool response.

    This is the single place every tool response passes through — called
    directly by ``dispatch_tool``, which is in turn reached from the local
    stdio session, the CLI's direct-storage fallback, *and* the primary
    daemon's socket dispatch (serving proxy instances). The freshness
    trailer is therefore added exactly once here rather than at each of
    those call sites; see ``dispatch_tool`` for the proxy-mode note.

    Appended after truncation (so a token-budget cut can never eat it) and
    before ``wrap_with_metadata`` (so the ``--- tokens: N ---`` footer
    :func:`~synaptiq.mcp.token_budget.strip_metadata` strips stays the very
    last thing in the string, exactly as that regex requires).
    """
    result, redacted_count = _redact_secrets(result)
    if redacted_count > 0:
        result += f"\n\nWARNING: {redacted_count} potential secret(s) redacted from response."
    if max_tokens and max_tokens > 0:
        result = truncate_response(result, max_tokens)
    trailer = freshness_trailer()
    if trailer:
        result = f"{result}\n\n{trailer}"
    return wrap_with_metadata(result)


def _as_int(value: object, default: int) -> int:
    """Coerce an MCP argument to int; inputSchema types are advisory only."""
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def _as_float(value: object, default: float) -> float:
    """Coerce an MCP argument to float."""
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def _as_bool(value: object, default: bool) -> bool:
    """Coerce an MCP argument to bool, accepting common string forms."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        if value.lower() in ("true", "1", "yes"):
            return True
        if value.lower() in ("false", "0", "no"):
            return False
    return default


def _as_str_list(value: object) -> list[str] | None:
    """Coerce an MCP argument to a list of strings, or None."""
    if value is None:
        return None
    if isinstance(value, list):
        return [str(v) for v in value]
    if isinstance(value, str):
        return [value]
    return None


def dispatch_tool(name: str, arguments: dict, storage: LadybugBackend) -> str:
    """Synchronous tool dispatch — called directly or via ``asyncio.to_thread``.

    Proxy mode: a proxy instance's ``call_tool`` never reaches this function
    for a forwarded request — it awaits ``_proxy_client.call_tool(...)`` and
    returns that string as-is. But the *primary* daemon answers socket
    requests from proxies by calling this same ``dispatch_tool`` (see the
    ``dispatch()`` closure in ``cli.main._PrimaryRuntime.start``), so the
    freshness trailer from ``_apply_response_pipeline`` is already baked
    into the text the primary sends back — the proxy just relays it
    unchanged. No proxy-side changes are needed for the trailer to appear.
    """
    max_tokens = _as_int(arguments.get("max_tokens"), 0) or None

    if name == "synaptiq_list_repos":
        result = handle_list_repos()
    elif name == "synaptiq_query":
        result = handle_query(
            storage,
            str(arguments.get("query", "")),
            limit=_as_int(arguments.get("limit"), 20),
            focus_files=_as_str_list(arguments.get("focus_files")),
        )
    elif name == "synaptiq_context":
        result = handle_context(
            storage,
            str(arguments.get("symbol", "")),
            focus_files=_as_str_list(arguments.get("focus_files")),
        )
    elif name == "synaptiq_impact":
        result = handle_impact(
            storage,
            str(arguments.get("symbol", "")),
            depth=_as_int(arguments.get("depth"), 3),
            min_confidence=_as_float(arguments.get("min_confidence"), 0.0),
        )
    elif name == "synaptiq_record_impact":
        result = handle_record_impact(
            storage,
            str(arguments.get("record_id", "")),
            depth=_as_int(arguments.get("depth"), 1),
        )
    elif name == "synaptiq_records_unclassified":
        result = handle_records_unclassified(
            storage, all_tiers=_as_bool(arguments.get("all"), False)
        )
    elif name == "synaptiq_dead_code":
        result = handle_dead_code(storage)
    elif name == "synaptiq_detect_changes":
        result = handle_detect_changes(storage, str(arguments.get("diff", "")))
    elif name == "synaptiq_cypher":
        result = handle_cypher(storage, str(arguments.get("query", "")))
    elif name == "synaptiq_coupling":
        result = handle_coupling(
            storage,
            str(arguments.get("file_path", "")),
            min_strength=_as_float(arguments.get("min_strength"), 0.3),
        )
    elif name == "synaptiq_call_path":
        result = handle_call_path(
            storage,
            str(arguments.get("from_symbol", "")),
            str(arguments.get("to_symbol", "")),
            max_depth=_as_int(arguments.get("max_depth"), 10),
        )
    elif name == "synaptiq_communities":
        community = arguments.get("community")
        result = handle_communities(
            storage, community=str(community) if community is not None else None
        )
    elif name == "synaptiq_explain":
        result = handle_explain(storage, str(arguments.get("symbol", "")))
    elif name == "synaptiq_review_risk":
        result = handle_review_risk(storage, str(arguments.get("diff", "")))
    elif name == "synaptiq_file_context":
        result = handle_file_context(storage, str(arguments.get("file_path", "")))
    elif name == "synaptiq_cycles":
        result = handle_cycles(storage, min_size=_as_int(arguments.get("min_size"), 2))
    elif name == "synaptiq_test_impact":
        result = handle_test_impact(
            storage,
            diff=str(arguments.get("diff", "") or ""),
            symbols=_as_str_list(arguments.get("symbols")),
        )
    elif name == "synaptiq_remember":
        result = handle_remember(
            str(arguments.get("key", "")),
            str(arguments.get("value", "")),
            category=str(arguments.get("category", "") or ""),
        )
    elif name == "synaptiq_recall":
        result = handle_recall(str(arguments.get("query", "")))
    elif name == "synaptiq_forget":
        result = handle_forget(str(arguments.get("key", "")))
    elif name == "synaptiq_suggest":
        result = handle_suggest(storage, str(arguments.get("question", "")))
    elif name == "synaptiq_export":
        result = handle_export(
            storage,
            str(arguments.get("symbol", "")),
            depth=_as_int(arguments.get("depth"), 2),
            include_source=_as_bool(arguments.get("include_source"), True),
        )
    else:
        result = f"Unknown tool: {name}"

    return _apply_response_pipeline(result, max_tokens)


async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    """Dispatch a tool call to the appropriate handler."""
    if _proxy_client is not None:
        try:
            result = await _proxy_client.call_tool(name, arguments)
            return [TextContent(type="text", text=result)]
        except PrimaryPromotedError:
            # The primary died and this process took over — storage and
            # rwlock are now local; fall through to local dispatch.
            pass

    storage = await asyncio.to_thread(_get_storage)
    result = await _dispatch_under_read_lock(dispatch_tool, name, arguments, storage)
    return [TextContent(type="text", text=result)]


async def list_resources() -> list[Resource]:
    """Return the list of available Synaptiq resources."""
    return [
        Resource(
            uri="synaptiq://overview",
            name="Codebase Overview",
            description="High-level statistics about the indexed codebase.",
            mimeType="text/plain",
        ),
        Resource(
            uri="synaptiq://dead-code",
            name="Dead Code Report",
            description="List of all symbols flagged as unreachable.",
            mimeType="text/plain",
        ),
        Resource(
            uri="synaptiq://schema",
            name="Graph Schema",
            description="Description of the Synaptiq knowledge graph schema.",
            mimeType="text/plain",
        ),
    ]


def dispatch_resource(uri_str: str, storage: LadybugBackend) -> str:
    """Synchronous resource dispatch.

    Like ``dispatch_tool``, this is the single place resource text flows
    through for both the local session and the primary daemon's socket
    dispatch, so proxy instances pick up the trailer for free (see
    ``dispatch_tool``'s docstring). Per W4.5 scope, the freshness trailer is
    only added to ``synaptiq://overview`` — ``dead-code`` and ``schema`` are
    left untouched.
    """
    if uri_str == "synaptiq://overview":
        result = get_overview(storage)
    elif uri_str == "synaptiq://dead-code":
        result = get_dead_code_list(storage)
    elif uri_str == "synaptiq://schema":
        result = get_schema()
    else:
        result = f"Unknown resource: {uri_str}"
    result, count = _redact_secrets(result)
    if count > 0:
        result += f"\n\nWARNING: {count} potential secret(s) redacted from response."
    if uri_str == "synaptiq://overview":
        trailer = freshness_trailer()
        if trailer:
            result = f"{result}\n\n{trailer}"
    return wrap_with_metadata(result)


async def read_resource(uri) -> str:
    """Read the contents of an Synaptiq resource."""
    if _proxy_client is not None:
        try:
            return await _proxy_client.read_resource(str(uri))
        except PrimaryPromotedError:
            pass

    storage = await asyncio.to_thread(_get_storage)
    return await _dispatch_under_read_lock(dispatch_resource, str(uri), storage)


async def _on_list_tools(
    ctx: object, params: types.PaginatedRequestParams | None
) -> types.ListToolsResult:
    return types.ListToolsResult(tools=await list_tools())


async def _on_call_tool(ctx: object, params: types.CallToolRequestParams) -> types.CallToolResult:
    return types.CallToolResult(content=await call_tool(params.name, params.arguments or {}))


async def _on_list_resources(
    ctx: object, params: types.PaginatedRequestParams | None
) -> types.ListResourcesResult:
    return types.ListResourcesResult(resources=await list_resources())


async def _on_read_resource(
    ctx: object, params: types.ReadResourceRequestParams
) -> types.ReadResourceResult:
    uri = str(params.uri)
    text = await read_resource(uri)
    return types.ReadResourceResult(
        contents=[types.TextResourceContents(uri=uri, mime_type="text/plain", text=text)]
    )


server = Server(
    "synaptiq",
    on_list_tools=_on_list_tools,
    on_call_tool=_on_call_tool,
    on_list_resources=_on_list_resources,
    on_read_resource=_on_read_resource,
)


async def main() -> None:
    """Run the Synaptiq MCP server over stdio transport."""
    from synaptiq.core.resources import set_profile

    # Idempotent with the CLI entry points; covers `python -m synaptiq.mcp.server`.
    set_profile("server")
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
