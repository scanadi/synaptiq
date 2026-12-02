"""tRPC client / helper calls resolve to router procedures."""

from __future__ import annotations

import asyncio
import shutil
from pathlib import Path

import pytest

from synaptiq.core.graph.edge_roles import role_label
from synaptiq.core.graph.graph import KnowledgeGraph
from synaptiq.core.graph.model import RelType
from synaptiq.core.ingestion.manifest import build_manifest
from synaptiq.core.ingestion.pipeline import run_incremental, run_pipeline, stamp_full_manifest
from synaptiq.core.storage.ladybug_backend import LadybugBackend

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "ts_trpc_project"

LOADER = "function:apps/web/pages/organization/billing.tsx:loader"
SUBSCRIBE = "function:apps/web/pages/organization/subscribe.tsx:subscribeLoader"
UNKNOWN = "function:apps/web/pages/organization/subscribe.tsx:unknownProcedureLoader"
STATUS = "method:apps/server/routers/app/billing.ts:billingRouter.getStripeBillingStatus"
VIEW = "method:apps/server/routers/app/balance-sheets.ts:balanceSheetsRouter.getBalanceSheetView"
BALANCE_SHEET = "function:apps/mcp-server/handlers/balance-sheet.ts:balanceSheet"
VENDOR_QUERY = "function:apps/web/vendors-customers/table/query.ts:query"


def _copy(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    shutil.copytree(FIXTURE, repo)
    return repo


@pytest.fixture(scope="module")
def trpc_graph(tmp_path_factory) -> KnowledgeGraph:
    graph, _ = run_pipeline(_copy(tmp_path_factory.mktemp("trpc")), None, skip_embeddings=True)
    return graph


def _calls(graph: KnowledgeGraph) -> dict[tuple[str, str], dict]:
    return {
        (r.source, r.target): r.properties for r in graph.get_relationships_by_type(RelType.CALLS)
    }


def _trpc_edges(graph: KnowledgeGraph) -> set[tuple[str, str, str, float]]:
    """``(source, target, trpc token, confidence)`` per CALLS edge with a tRPC link."""
    out = set()
    for r in graph.get_relationships_by_type(RelType.CALLS):
        for token in str((r.properties or {}).get("role") or "").split(";"):
            if token.startswith("trpc:"):
                out.add((r.source, r.target, token, r.properties["confidence"]))
    return out


def _trpc(graph: KnowledgeGraph) -> dict[tuple[str, str], tuple[str, float]]:
    return {(s, t): (role, conf) for s, t, role, conf in _trpc_edges(graph)}


# --- Done when -------------------------------------------------------------


def test_proxy_client_call_links_to_procedure(trpc_graph, tmp_path) -> None:
    links = _trpc(trpc_graph)
    for caller in (LOADER, SUBSCRIBE):
        assert links[(caller, STATUS)] == ("trpc:billing.getStripeBillingStatus", 0.9)
    # A root-level procedure (one path segment) links too.
    health = "method:apps/server/appRouter.ts:appRouter.health"
    assert links[(SUBSCRIBE, health)] == ("trpc:health", 0.9)

    # impact: the loaders are depth-1 callers, labelled as tRPC.
    storage = LadybugBackend()
    storage.initialize(tmp_path / "db")
    try:
        storage.bulk_load(trpc_graph)
        hits = {h.node.id: h for h in storage.traverse_with_depth(STATUS, 1)}
        assert {LOADER, SUBSCRIBE} <= set(hits)
        assert hits[LOADER].role == "trpc:billing.getStripeBillingStatus"
        assert hits[LOADER].confidence == pytest.approx(0.9)
        assert role_label(hits[LOADER].role) == "tRPC billing.getStripeBillingStatus"
    finally:
        storage.close()


def test_string_call_helper_links_to_procedure(trpc_graph) -> None:
    assert _trpc(trpc_graph)[(BALANCE_SHEET, VIEW)] == (
        "trpc:balanceSheets.getBalanceSheetView",
        0.9,
    )


def test_proxy_terminal_call_has_no_fuzzy_query_edge(trpc_graph) -> None:
    """Regression guard: ``.query()`` on a client path never fuzzy-links."""
    calls = _calls(trpc_graph)
    for caller in (LOADER, SUBSCRIBE, UNKNOWN):
        assert (caller, VENDOR_QUERY) not in calls


# --- Failure paths ---------------------------------------------------------


_TWO_ROOTS = {
    "server/trpc.ts": "export const router = (p: unknown) => p;\nexport const proc: any = {};\n",
    "server/billing.ts": (
        'import { proc, router } from "./trpc";\n'
        "export const billingRouter = router({\n"
        "  getX: proc.query(async () => appX()),\n"
        "  onlyApp: proc.query(async () => appX()),\n"
        "});\n"
        "function appX() { return 1; }\n"
    ),
    "admin/billing.ts": (
        'import { proc, router } from "../server/trpc";\n'
        "export const adminBillingRouter = router({\n"
        "  getX: proc.query(async () => adminX()),\n"
        "  onlyAdmin: proc.query(async () => adminX()),\n"
        "});\n"
        "function adminX() { return 2; }\n"
    ),
    "server/app.ts": (
        'import { billingRouter } from "./billing";\nimport { router } from "./trpc";\n'
        "export const appRouter = router({ billing: billingRouter });\n"
    ),
    "admin/root.ts": (
        'import { adminBillingRouter } from "./billing";\n'
        'import { router } from "../server/trpc";\n'
        "export const adminRouter = router({ billing: adminBillingRouter });\n"
    ),
    "web/page.ts": (
        "export async function page(client: any) {\n"
        "  await client.billing.getX.query();\n"
        "  await client.billing.onlyApp.query();\n"
        "  await client.billing.onlyAdmin.query();\n"
        "}\n"
    ),
}


def _write(root: Path, files: dict[str, str]) -> Path:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


def test_same_key_under_two_root_routers_stays_scoped(tmp_path) -> None:
    graph, _ = run_pipeline(_write(tmp_path / "a", _TWO_ROOTS), None, skip_embeddings=True)
    page = "function:web/page.ts:page"
    edges = {(s, t) for s, t, _, _ in _trpc_edges(graph)}
    assert edges == {
        (page, "method:server/billing.ts:billingRouter.onlyApp"),
        (page, "method:admin/billing.ts:adminBillingRouter.onlyAdmin"),
    }  # getX exists under both roots: ambiguous, no edge

    configured = dict(_TWO_ROOTS, **{"synaptiq.toml": '[trpc]\nroot = "appRouter"\n'})
    graph, _ = run_pipeline(_write(tmp_path / "b", configured), None, skip_embeddings=True)
    assert {(s, t) for s, t, _, _ in _trpc_edges(graph)} == {
        (page, "method:server/billing.ts:billingRouter.getX"),
        (page, "method:server/billing.ts:billingRouter.onlyApp"),
    }


def test_runtime_keyed_create_caller_stays_unresolved(trpc_graph) -> None:
    run_kpi = "method:apps/server/routers/app/kpis.ts:kpiRouter.runKpi"
    list_kpis = "method:apps/server/routers/app/kpis.ts:kpiRouter.listKpis"
    assert not any(s == run_kpi for s, _, _, _ in _trpc_edges(trpc_graph))
    assert (run_kpi, list_kpis) not in _calls(trpc_graph)


def test_unknown_procedure_path_gets_no_edge(trpc_graph) -> None:
    # The fuzzy half of FP3 is test_proxy_terminal_call_has_no_fuzzy_query_edge.
    out = {t for s, t in _calls(trpc_graph) if s == UNKNOWN}
    assert not any(t.startswith("method:") for t in out)


# --- Full vs incremental parity -------------------------------------------


def _stored_trpc(storage: LadybugBackend) -> set[tuple[str, str, str, float]]:
    return _trpc_edges(storage.load_graph())


def _full_trpc(repo: Path, tmp_path: Path, name: str) -> set[tuple[str, str, str, float]]:
    oracle = LadybugBackend()
    oracle.initialize(tmp_path / name)
    try:
        graph, _ = run_pipeline(repo, None, skip_embeddings=True)
        oracle.bulk_load(graph)
        return _stored_trpc(oracle)
    finally:
        oracle.close()


def test_incremental_apply_matches_full_build_trpc_edges(tmp_path) -> None:
    from tests.core import incremental_equivalence_utils as equiv

    repo = _copy(tmp_path)
    inc = LadybugBackend()
    inc.initialize(tmp_path / "inc_db")
    try:
        graph, _ = run_pipeline(repo, None, skip_embeddings=True)
        inc.bulk_load(graph)
        stamp_full_manifest(inc, graph, tool_version="test", git_head=None)
        router = repo / "apps/server/routers/app/billing.ts"
        original = router.read_text()

        # 1. Rename a procedure in the router file only: the unchanged callers'
        #    links must go (cross-file), exactly like a full build.
        router.write_text(original.replace("getStripeBillingStatus", "getBillingStatus"))
        outcome = run_incremental(
            repo, inc, tool_version="test", git_head=None, now=None, check_consolidation=False
        )
        assert outcome.full_rebuild_required is False
        assert _stored_trpc(inc) == _full_trpc(repo, tmp_path, "full1")
        assert not any(t == STATUS for _, t, _, _ in _stored_trpc(inc))

        # 2. Rename it back: the links return without touching the callers.
        router.write_text(original)
        outcome = run_incremental(
            repo, inc, tool_version="test", git_head=None, now=None, check_consolidation=False
        )
        assert outcome.full_rebuild_required is False
        stored = _stored_trpc(inc)
        assert stored == _full_trpc(repo, tmp_path, "full2")
        assert (LOADER, STATUS, "trpc:billing.getStripeBillingStatus", 0.9) in stored

        oracle = LadybugBackend()
        oracle.initialize(tmp_path / "oracle")
        try:
            full, _ = run_pipeline(repo, None, skip_embeddings=True)
            oracle.bulk_load(full)
            equiv.assert_strict_equivalence(inc.load_graph(), oracle.load_graph(), context="trpc")
            equiv.assert_manifest_provenance(
                inc.read_manifest(), build_manifest(full, tool_version="test"), context="trpc"
            )
        finally:
            oracle.close()
    finally:
        inc.close()


async def test_watcher_global_apply_refreshes_trpc_edges(tmp_path, monkeypatch) -> None:
    """The watcher's incremental global apply re-joins tRPC links: a procedure
    added to the router links the unchanged caller that already called it."""
    from synaptiq.core.ingestion import cross_file_links, pipeline, watcher

    monkeypatch.setattr(watcher, "GLOBAL_PHASE_INTERVAL", 0.2)
    # Keep the global phase incremental (a consolidation would full-rebuild).
    monkeypatch.setattr(pipeline, "should_consolidate", lambda *a, **k: (False, ""))
    refreshes: list[int] = []
    real_refresh = cross_file_links.refresh_cross_file_links

    def spy(*args, **kwargs):
        refreshes.append(real_refresh(*args, **kwargs))
        return refreshes[-1]

    monkeypatch.setattr(cross_file_links, "refresh_cross_file_links", spy)
    repo = _copy(tmp_path)
    added = "method:apps/server/routers/app/billing.ts:billingRouter.notAProcedure"
    storage = LadybugBackend()
    storage.initialize(tmp_path / "watch_db")
    stop = asyncio.Event()
    try:
        graph, _ = run_pipeline(repo, None, skip_embeddings=True)
        storage.bulk_load(graph)
        stamp_full_manifest(storage, graph, tool_version="test", git_head=None)
        task = asyncio.create_task(watcher.watch_repo(repo, storage, stop_event=stop))
        await asyncio.sleep(1.0)

        router = repo / "apps/server/routers/app/billing.ts"
        router.write_text(
            router.read_text().replace(
                "  refund:", "  notAProcedure: protectedProcedure.query(async () => 1),\n  refund:"
            )
        )
        # Poll the spy, not storage: reading while the watcher writes is unsafe.
        for _ in range(120):
            await asyncio.sleep(0.25)
            if refreshes:
                break
        stop.set()
        await asyncio.wait_for(task, timeout=30)

        assert refreshes and refreshes[-1] > 0  # rows rewritten; 0 also on failure
        stored = _stored_trpc(storage)
        assert (UNKNOWN, added, "trpc:billing.notAProcedure", 0.9) in stored
        assert stored == _full_trpc(repo, tmp_path, "watch_full")
    finally:
        stop.set()
        storage.close()


def test_watcher_immediate_tier_keeps_facts_for_the_next_apply(tmp_path) -> None:
    """A save that leaves content unchanged still goes through the lossy
    per-file tier; the next global apply must restore the router's links."""
    from synaptiq.core.ingestion.pipeline import apply_reindex, parse_files
    from synaptiq.core.ingestion.walker import read_file

    repo = _copy(tmp_path)
    storage = LadybugBackend()
    storage.initialize(tmp_path / "db")
    try:
        graph, _ = run_pipeline(repo, None, skip_embeddings=True)
        storage.bulk_load(graph)
        stamp_full_manifest(storage, graph, tool_version="test", git_head=None)
        expected = _stored_trpc(storage)
        assert any(t == STATUS for _, t, _, _ in expected)

        router = repo / "apps/server/routers/app/billing.ts"
        entries = [read_file(repo, router)]
        apply_reindex(entries, storage, parse_files(entries, repo))
        assert not any(t == STATUS for _, t, _, _ in _stored_trpc(storage))  # tier is lossy

        outcome = run_incremental(
            repo,
            storage,
            tool_version="test",
            repair_inbound=True,
            git_head=None,
            now=None,
            check_consolidation=False,
        )
        assert outcome.full_rebuild_required is False
        assert _stored_trpc(storage) == expected
    finally:
        storage.close()


# --- String-call scan is linear --------------------------------------------


def _string_call_facts(content: str) -> list:
    from synaptiq.core.graph.model import GraphNode, NodeLabel, generate_id
    from synaptiq.core.ingestion.parser_phase import FileParseData
    from synaptiq.core.ingestion.symbol_lookup import build_file_symbol_index
    from synaptiq.core.ingestion.trpc_linking import trpc_link_facts
    from synaptiq.core.parsers.base import ParseResult

    graph = KnowledgeGraph()
    graph.add_node(
        GraphNode(id=generate_id(NodeLabel.FILE, "x.ts"), label=NodeLabel.FILE, name="x.ts",
                  file_path="x.ts")
    )
    fpd = FileParseData(
        file_path="x.ts", language="typescript", parse_result=ParseResult(), content=content
    )
    index = build_file_symbol_index(graph, (NodeLabel.FUNCTION,))
    return trpc_link_facts(fpd, graph, index).get("trpc", {}).get("string_calls", [])


def test_string_call_scan_is_linear_on_pathological_input() -> None:
    import time

    content = "f(a.b as " + " " * 20000 + "\n"
    start = time.perf_counter()
    assert _string_call_facts(content) == []
    assert time.perf_counter() - start < 1.0


def test_string_call_scan_still_finds_helper_calls() -> None:
    content = (
        "const x = 1;\n"
        'callRouterMethod(caller.balanceSheets as RouterRecord, "getView", {});\n'
        "  callRouterMethod(caller.kpi, 'list');\n"
    )
    assert _string_call_facts(content) == [
        ["file:x.ts:", "callRouterMethod", "caller.balanceSheets.getView"],
        ["file:x.ts:", "callRouterMethod", "caller.kpi.list"],
    ]
