"""Cross-file link refresh and dispatch linking."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from synaptiq.core.ingestion import cross_file_links, watcher
from synaptiq.core.ingestion.pipeline import run_incremental, run_pipeline, stamp_full_manifest
from synaptiq.core.storage.ladybug_backend import LadybugBackend

_FLASK_SERVER = (
    "from flask import Flask\n\napp = Flask(__name__)\n\n\n"
    '@app.route("/api/items")\ndef list_items():\n    return 1\n'
)
_FLASK_CLIENT = (
    'import requests\n\n\ndef client():\n    return requests.get("http://svc/api/items")\n'
)


def _write(root: Path, files: dict[str, str]) -> None:
    for rel, content in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")


def _fillers(ext: str = "py") -> dict[str, str]:
    if ext == "py":
        return {f"fill/f{i}.py": f"def fn{i}():\n    return {i}\n" for i in range(12)}
    return {f"fill/f{i}.ts": f"export function fn{i}() {{ return {i}; }}\n" for i in range(12)}


def link_rows(backend) -> list[tuple[str, str, str, float]]:
    """Every CALLS row carrying a role, as comparable tuples."""
    rows = backend.execute_raw(
        "MATCH (a)-[r:CodeRelation]->(b) WHERE r.rel_type = 'calls' AND r.role <> '' "
        "RETURN a.id, b.id, r.role, r.confidence"
    )
    return sorted((a, b, role, round(float(conf), 6)) for a, b, role, conf in rows)


def full_build_rows(root: Path, db: Path) -> list[tuple[str, str, str, float]]:
    backend = LadybugBackend()
    backend.initialize(db)
    try:
        graph, _ = run_pipeline(root, None, skip_embeddings=True)
        backend.bulk_load(graph)
        return link_rows(backend)
    finally:
        backend.close()


def _index(root: Path, db: Path) -> LadybugBackend:
    backend = LadybugBackend()
    backend.initialize(db)
    graph, _ = run_pipeline(root, None, skip_embeddings=True)
    backend.bulk_load(graph)
    stamp_full_manifest(backend, graph, tool_version="test", git_head="head0")
    return backend


async def _watch_until_refreshed(
    root: Path, backend: LadybugBackend, edits: dict[str, str | None], monkeypatch
) -> None:
    """Run the real watcher, apply *edits* on disk, return after its global apply."""
    monkeypatch.setattr(watcher, "GLOBAL_PHASE_INTERVAL", 0.2)
    refreshed: list[int] = []
    real_refresh = cross_file_links.refresh_cross_file_links

    def _spy(*args, **kwargs):
        result = real_refresh(*args, **kwargs)
        refreshed.append(result)
        return result

    monkeypatch.setattr(cross_file_links, "refresh_cross_file_links", _spy)
    stop = asyncio.Event()
    task = asyncio.create_task(watcher.watch_repo(root, backend, stop_event=stop))
    try:
        await asyncio.sleep(1.0)
        for rel, content in edits.items():
            if content is None:
                (root / rel).unlink()
            else:
                (root / rel).write_text(content, encoding="utf-8")
        for _ in range(120):
            if refreshed:
                break
            await asyncio.sleep(0.25)
    finally:
        stop.set()
        await asyncio.wait_for(task, timeout=30)
    assert refreshed, "the watcher never ran an incremental apply"


def test_watcher_apply_refreshes_cross_file_links(tmp_path: Path, monkeypatch) -> None:
    """One-sided edits through the real watcher keep REST and dispatch links."""
    root = tmp_path / "repo"
    files = {
        "svc/server.py": _FLASK_SERVER,
        "svc/client.py": _FLASK_CLIENT,
        **_fillers(),
        **_project_files(),
    }
    _write(root, files)
    backend = _index(root, tmp_path / "db")
    try:
        before = link_rows(backend)
        assert {"rest", "msg[type]:companyTenantRecovery"} <= {row[2] for row in before}
        edits = {
            "svc/client.py": _FLASK_CLIENT + "# edited\n",
            _PUBLISHER: files[_PUBLISHER] + "// edited\n",
        }
        asyncio.run(_watch_until_refreshed(root, backend, edits, monkeypatch))
        assert link_rows(backend) == full_build_rows(root, tmp_path / "full") == before
    finally:
        backend.close()


@pytest.mark.parametrize("edited", ["svc/client.py", "svc/server.py"])
def test_rest_link_dropped_and_restored_incrementally(tmp_path: Path, edited: str) -> None:
    """Removing either side drops the link; restoring it brings it back."""
    root = tmp_path / "repo"
    files = {"svc/server.py": _FLASK_SERVER, "svc/client.py": _FLASK_CLIENT, **_fillers()}
    _write(root, files)
    backend = _index(root, tmp_path / "db")
    try:
        before = link_rows(backend)
        unlinked = {
            "svc/client.py": "def client():\n    return 1\n",
            "svc/server.py": _FLASK_SERVER.replace('@app.route("/api/items")\n', ""),
        }
        (root / edited).write_text(unlinked[edited], encoding="utf-8")
        assert not run_incremental(root, backend, tool_version="test").full_rebuild_required
        assert link_rows(backend) == full_build_rows(root, tmp_path / "full1") == []
        (root / edited).write_text(files[edited], encoding="utf-8")
        assert not run_incremental(root, backend, tool_version="test").full_rebuild_required
        assert link_rows(backend) == full_build_rows(root, tmp_path / "full2") == before
    finally:
        backend.close()


# ---------------------------------------------------------------------------
# Dispatch links
# ---------------------------------------------------------------------------

_PROJECT = Path(__file__).resolve().parents[1] / "fixtures" / "ts_dispatch_project"
_PUBLISHER = "apps/scheduler/src/lib/pubsub-publisher.ts"
_ADAPTER = "apps/mcp-server/mcp-adapter.ts"


def _project_files() -> dict[str, str]:
    return {
        str(p.relative_to(_PROJECT)): p.read_text(encoding="utf-8")
        for p in sorted(_PROJECT.rglob("*.ts"))
    }


@pytest.fixture(scope="module")
def project_backend(tmp_path_factory: pytest.TempPathFactory):
    tmp = tmp_path_factory.mktemp("dispatch")
    root = tmp / "repo"
    _write(root, _project_files())
    backend = LadybugBackend()
    backend.initialize(tmp / "db")
    graph, _ = run_pipeline(root, None, skip_embeddings=True)
    backend.bulk_load(graph)
    yield backend, graph
    backend.close()


def _impact_row(result: str, name: str) -> str:
    rows = [line.strip() for line in result.splitlines() if f". {name} (" in line]
    assert len(rows) == 1, result
    return rows[0]


def test_impact_lists_message_producer(project_backend) -> None:
    from synaptiq.mcp.tools import handle_impact

    backend, _ = project_backend
    result = handle_impact(backend, "handleTenantRecoveryEvent", depth=1)
    row = _impact_row(result, "publishTenantRecoveryEvents")
    assert "(confidence: 0.60, via message type=companyTenantRecovery) [heuristic]" in row
    roles = {r[2] for r in link_rows(backend) if r[1].endswith(":handleTenantRecoveryEvent")}
    assert "msg[type]:companyTenantRecovery" in roles


def test_context_prints_registered_as(project_backend) -> None:
    from synaptiq.mcp.tools import handle_context

    backend, graph = project_backend
    result = handle_context(backend, "runBillingReconciliation")
    assert "Registered as: billing-reconciliation (cron 0 0 * * *)" in result
    (node,) = [n for n in graph.iter_nodes() if n.name == "runBillingReconciliation"]
    assert node.is_entry_point
    dispatched = handle_context(backend, "handleTenantRecoveryEvent")
    assert "Dispatched by (2):" in dispatched
    assert "(case evt.type = companyTenantRecovery)" in dispatched
    assert "(message type=companyTenantRecovery, confidence: 0.60)" in dispatched


def test_impact_lists_map_reader(project_backend) -> None:
    from synaptiq.mcp.tools import handle_impact

    backend, _ = project_backend
    result = handle_impact(backend, "incomeStatement", depth=1)
    row = _impact_row(result, "callTool")
    assert '(confidence: 0.50, via registry toolHandlers["income-statement"])' in row


def test_verdict_literal_never_joins_type_switch(project_backend) -> None:
    backend, _ = project_backend
    rows = link_rows(backend)
    assert not [r for r in rows if ":reportVerdict" in r[0]]
    into_failed = [r for r in rows if r[1].endswith(":handleFailedEvent")]
    assert [(r[0].rsplit(":", 1)[1], r[2]) for r in into_failed] == [
        ("handleEvent", "case[evt.type]:failed")
    ]


def test_terminating_if_else_case_gives_no_false_producer_link(tmp_path: Path) -> None:
    """``case "a"`` ends in an ``if``/``else`` that returns on both branches, so
    ``b1`` (case "b" only) must not link to a ``{type: "a"}`` producer."""
    root = tmp_path / "repo"
    _write(
        root,
        {
            "producer.ts": (
                "type AEvent = { type: \"a\" };\n"
                "async function publish(message: unknown): Promise<void> { return void message; }\n"
                "export async function sendA(): Promise<void> {\n"
                '  const event: AEvent = { type: "a" };\n'
                "  await publish(event);\n"
                "}\n"
            ),
            "consumer.ts": (
                "export function route(e: { type: string }, ok: boolean) {\n"
                "  switch (e.type) {\n"
                '    case "a":\n'
                "      if (ok) { return a1(); } else { return 0; }\n"
                '    case "b":\n'
                "      b1();\n"
                "      break;\n"
                "  }\n"
                "}\n"
                "function a1() { return 1; }\nfunction b1() {}\n"
            ),
        },
    )
    rows = full_build_rows(root, tmp_path / "db")
    msg = [(a, b) for a, b, role, _ in rows if role.startswith("msg[")]
    assert ("function:producer.ts:sendA", "function:consumer.ts:a1") in msg
    assert not [b for _, b in msg if b.endswith(":b1")]


def test_ambiguity_caps_block_join() -> None:
    from synaptiq.core.ingestion.dispatch_linking import (
        MAX_PRODUCERS,
        MAX_SWITCHES,
        join_dispatch_links,
    )

    def consumers(n: int) -> list:
        return [(f"c{i}", "c.ts", f"h{i}", "case[e.type]:k", 1.0) for i in range(n)]

    def producers(n: int) -> dict:
        return {f"p{i}.ts": {"msg_producers": [["type", "k", f"p{i}"]]} for i in range(n)}

    one = join_dispatch_links(producers(1), consumers(1))
    assert one == [("p0", "h0", "msg[type]:k", 0.6)]
    shared = join_dispatch_links(producers(1), consumers(MAX_SWITCHES))
    assert {conf for *_, conf in shared} == {0.4} and len(shared) == MAX_SWITCHES
    assert join_dispatch_links(producers(1), consumers(MAX_SWITCHES + 1)) == []
    assert len(join_dispatch_links(producers(MAX_PRODUCERS), consumers(1))) == MAX_PRODUCERS
    assert join_dispatch_links(producers(MAX_PRODUCERS + 1), consumers(1)) == []
    # Fuzzy consumer edges never feed a join; another prop never matches.
    assert join_dispatch_links(producers(1), [("c", "c.ts", "h", "case[e.type]:k", 0.5)]) == []
    assert join_dispatch_links(producers(1), [("c", "c.ts", "h", "case[e.kind]:k", 1.0)]) == []


_SECOND_SWITCH = (
    "export function consumeA(m: { type: string }) {\n  switch (m.type) {\n"
    '    case "companyTenantRecovery":\n      onRecoveryA(m);\n  }\n}\n'
    "function onRecoveryA(m: unknown) { return m; }\n"
)
_TWO_MORE_SWITCHES = (
    "export function consumeB(m: { type: string }) {\n  switch (m.type) {\n"
    '    case "companyTenantRecovery":\n      onRecoveryB(m);\n  }\n}\n'
    "export function consumeC(m: { type: string }) {\n  switch (m.type) {\n"
    '    case "companyTenantRecovery":\n      onRecoveryC(m);\n  }\n}\n'
    "function onRecoveryB(m: unknown) { return m; }\n"
    "function onRecoveryC(m: unknown) { return m; }\n"
)


def _dispatch_steps(files: dict[str, str]) -> list[tuple[str, dict[str, str | None]]]:
    publisher = files[_PUBLISHER]
    adapter = files[_ADAPTER]
    return [
        ("producer only", {_PUBLISHER: publisher + "// edited\n"}),
        ("second switch elsewhere", {"apps/worker/a.ts": _SECOND_SWITCH}),
        ("crosses the switch cap", {"apps/worker/b.ts": _TWO_MORE_SWITCHES}),
        ("delete a consumer file", {"apps/worker/b.ts": None}),
        (
            "literal map key",
            {_ADAPTER: adapter.replace("toolHandlers[name]", 'toolHandlers["kpi"]')},
        ),
        (
            "producer switches key",
            {_PUBLISHER: publisher.replace('type: "companyTenantRecovery"', 'type: "companySync"')},
        ),
    ]


def test_dispatch_links_full_vs_incremental_equivalent(tmp_path: Path) -> None:
    """After every incremental apply, roles and confidences equal a full build."""
    root = tmp_path / "repo"
    files = {
        **_project_files(),
        **_fillers("ts"),
        **{f"fill/g{i}.ts": f"export function g{i}() {{ return {i}; }}\n" for i in range(40)},
    }
    _write(root, files)
    backend = _index(root, tmp_path / "db")
    try:
        assert link_rows(backend) == full_build_rows(root, tmp_path / "full-base")
        seen_conf: set[float] = set()
        for step, (what, edits) in enumerate(_dispatch_steps(files)):
            for rel, content in edits.items():
                if content is None:
                    (root / rel).unlink()
                else:
                    _write(root, {rel: content})
            outcome = run_incremental(root, backend, tool_version="test")
            assert not outcome.full_rebuild_required, (what, outcome.reason)
            incremental = link_rows(backend)
            assert incremental == full_build_rows(root, tmp_path / f"full{step}"), what
            # Idempotent: a second refresh finds nothing to rewrite.
            manifest = backend.read_manifest()
            assert cross_file_links.refresh_cross_file_links(backend, manifest) == 0, what
            seen_conf.update(r[3] for r in incremental if r[2].startswith("msg["))
        # Every tier was exercised: single switch, shared switches.
        assert {0.6, 0.4} <= seen_conf
    finally:
        backend.close()


def test_registry_role_needs_a_handler_member() -> None:
    from synaptiq.core.parsers.typescript import TypeScriptParser

    source = (
        'const KEY = "nightly";\n'
        'const field = { name: "email", validate: validateEmail };\n'
        'export const job = { name: KEY, cronPattern: "0 1 * * *", handler: run, other: f };\n'
    )
    roles = TypeScriptParser().parse(source, "jobs.ts").member_roles
    assert roles == [(3, "run", "cron[cronPattern]:0 1 * * *;registry[name]:nightly")]


def test_refresh_reads_only_link_relevant_rows(tmp_path: Path) -> None:
    """The refresh must not scan every File node or labelled row."""
    noise = {
        f"noise/n{i}.ts": (
            f"export function route{i}(m: {{ type: string }}) {{\n"
            f'  switch (m.type) {{\n    case "unused{i}":\n      sink{i}();\n  }}\n}}\n'
            f"function sink{i}() {{ return {i}; }}\n"
        )
        for i in range(40)
    }
    root = tmp_path / "repo"
    _write(root, {**_project_files(), **noise})
    backend = _index(root, tmp_path / "db")
    try:
        before = link_rows(backend)
        fetched: list[int] = []
        real = backend.execute_raw

        def spy(query, parameters=None):
            rows = real(query, parameters)
            fetched.append(len(rows))
            return rows

        backend.execute_raw = spy  # type: ignore[method-assign]
        manifest = backend.read_manifest()
        assert cross_file_links.refresh_cross_file_links(backend, manifest) == 0
        backend.execute_raw = real  # type: ignore[method-assign]
        assert link_rows(backend) == before
        # 40 noise files and 40 unmatched case rows must not be read.
        assert sum(fetched) < 40, fetched
    finally:
        backend.close()


def test_fan_out_caps_drop_join() -> None:
    """A switch case or a map read never fans out unbounded."""
    from synaptiq.core.ingestion import dispatch_linking as dl

    producer = {"p.ts": {"msg_producers": [["type", "k", "p"]]}}

    def case_callees(n: int) -> list:
        return [("c", "c.ts", f"h{i}", "case[e.type]:k", 1.0) for i in range(n)]

    cap = dl.MAX_CALLEES_PER_SWITCH
    assert len(dl.join_dispatch_links(producer, case_callees(cap))) == cap
    assert dl.join_dispatch_links(producer, case_callees(cap + 1)) == []

    def entries(n: int) -> list:
        return [("file:m.ts:", "m.ts", f"t{i}", f"entry[M]:k{i}", 1.0) for i in range(n)]

    def reads(key: str) -> dict:
        return {"r.ts": {"map_reads": [["reader", "m.ts", "M", key]]}}

    limit = dl.MAX_LOOKUP_TARGETS
    assert len(dl.join_dispatch_links(reads(""), entries(limit))) == limit
    assert dl.join_dispatch_links(reads(""), entries(limit + 1)) == []
    # A literal-key read still links its one entry in an oversized map.
    assert dl.join_dispatch_links(reads("k3"), entries(limit + 1)) == [
        ("reader", "t3", "lookup[M]:k3", dl.LOOKUP_CONFIDENCE)
    ]


def test_dispatch_facts_place_sources_by_column() -> None:
    """Same-line object members own their own producers and reads."""
    from synaptiq.core.graph.graph import KnowledgeGraph
    from synaptiq.core.ingestion.parser_phase import process_parsing
    from synaptiq.core.ingestion.structure import process_structure
    from synaptiq.core.ingestion.walker import FileEntry

    source = (
        'export const hooks = { first: () => publish({ type: "k" }), second: () => 1, '
        "third: () => toolHandlers[n] };\n"
        "function publish(m: unknown) { return m; }\n"
        "const toolHandlers = { a: publish };\n"
        'const n = "a";\n'
    )
    entries = [FileEntry(path="h.ts", content=source, language="typescript")]
    graph = KnowledgeGraph()
    process_structure(entries, graph)
    cross_file_links.collect_link_facts(process_parsing(entries, graph), graph)
    facts = graph.get_node("file:h.ts:").properties["link_facts"]
    assert facts["msg_producers"] == [["type", "k", "method:h.ts:hooks.first"]]
    assert facts["map_reads"] == [["method:h.ts:hooks.third", "h.ts", "toolHandlers", ""]]


def test_watcher_per_file_tier_keeps_links_when_global_skips(tmp_path: Path, monkeypatch) -> None:
    """Re-saving already-committed content: the per-file tier must restore links itself.

    The second save re-runs apply_reindex (which detach-deletes the client's
    REST row) but its fingerprint equals the last commit, so the global phase
    skips; nothing else would bring the row back.
    """
    from synaptiq.core.ingestion import pipeline

    monkeypatch.setattr(watcher, "GLOBAL_PHASE_INTERVAL", 0.2)
    root = tmp_path / "repo"
    files = {"svc/server.py": _FLASK_SERVER, "svc/client.py": _FLASK_CLIENT, **_fillers()}
    _write(root, files)
    (root / ".synaptiq").mkdir()  # the global phase writes meta.json there
    backend = _index(root, tmp_path / "db")
    per_file: list[int] = []
    globals_done: list[int] = []
    real_reindex = pipeline.apply_reindex
    real_incremental = pipeline.run_incremental

    def spy_reindex(*args, **kwargs):
        real_reindex(*args, **kwargs)
        per_file.append(1)

    def spy_incremental(*args, **kwargs):
        outcome = real_incremental(*args, **kwargs)
        globals_done.append(1)
        return outcome

    monkeypatch.setattr(pipeline, "apply_reindex", spy_reindex)
    monkeypatch.setattr(pipeline, "run_incremental", spy_incremental)
    edited = _FLASK_CLIENT + "# edited\n"

    async def scenario() -> None:
        stop = asyncio.Event()
        task = asyncio.create_task(watcher.watch_repo(root, backend, stop_event=stop))
        try:
            await asyncio.sleep(1.0)
            (root / "svc/client.py").write_text(edited, encoding="utf-8")
            for _ in range(120):
                if globals_done:
                    break
                await asyncio.sleep(0.25)
            assert globals_done, "global phase never ran"
            await asyncio.sleep(1.0)  # let the commit land
            seen = len(per_file)
            (root / "svc/client.py").write_text(edited, encoding="utf-8")
            for _ in range(120):
                if len(per_file) > seen:
                    break
                await asyncio.sleep(0.25)
            assert len(per_file) > seen, "per-file tier never re-ran"
            await asyncio.sleep(2.0)  # global phase runs and skips
        finally:
            stop.set()
            await asyncio.wait_for(task, timeout=30)

    try:
        before = link_rows(backend)
        assert [row[2] for row in before] == ["rest"]
        asyncio.run(scenario())
        assert len(globals_done) == 1, "the second save must hit the skip-if-clean path"
        assert link_rows(backend) == before
    finally:
        backend.close()


_INGEST = "apps/daemon/src/events/event-ingest.ts"


@pytest.mark.parametrize(
    "deleted",
    ["svc/client.py", "svc/server.py", _PUBLISHER, _INGEST, "apps/worker/a.ts"],
    ids=["rest-caller", "rest-target", "msg-producer", "msg-consumer", "second-switch"],
)
def test_watcher_per_file_deletion_drops_links(tmp_path: Path, monkeypatch, deleted: str) -> None:
    """Deleting a link source or target in the per-file tier leaves
    exactly a full build's link rows (no row into or out of the deleted file)."""
    monkeypatch.setattr(watcher, "GLOBAL_PHASE_INTERVAL", 60.0)  # per-file tier only
    root = tmp_path / "repo"
    files = {
        "svc/server.py": _FLASK_SERVER,
        "svc/client.py": _FLASK_CLIENT,
        **_fillers(),
        **_project_files(),
        # A second consumer switch: deleting it lifts the untouched
        # publisher -> handleTenantRecoveryEvent row from 0.4 back to 0.6.
        "apps/worker/a.ts": _SECOND_SWITCH,
    }
    _write(root, files)
    backend = _index(root, tmp_path / "db")
    refreshed: list[int] = []
    real_refresh = cross_file_links.refresh_cross_file_links

    def spy(*args, **kwargs):
        result = real_refresh(*args, **kwargs)
        refreshed.append(result)
        return result

    monkeypatch.setattr(cross_file_links, "refresh_cross_file_links", spy)

    async def scenario() -> None:
        stop = asyncio.Event()
        task = asyncio.create_task(watcher.watch_repo(root, backend, stop_event=stop))
        try:
            await asyncio.sleep(1.0)
            (root / deleted).unlink()
            for _ in range(120):
                if refreshed:
                    break
                await asyncio.sleep(0.25)
        finally:
            stop.set()
            await asyncio.wait_for(task, timeout=30)

    try:
        before = link_rows(backend)
        touching = [r for r in before if f":{deleted}:" in r[0] or f":{deleted}:" in r[1]]
        assert touching, "the deleted file must take part in a link"
        asyncio.run(scenario())
        assert refreshed, "the per-file tier never refreshed links"
        after = link_rows(backend)
        assert not [r for r in after if f":{deleted}:" in r[0] or f":{deleted}:" in r[1]]
        assert after == full_build_rows(root, tmp_path / "full")
    finally:
        backend.close()
