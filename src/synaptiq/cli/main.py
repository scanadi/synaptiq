"""Synaptiq CLI — Graph-powered code intelligence engine."""

from __future__ import annotations

import json
import os
import shutil
import sys
from enum import Enum
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.markup import escape
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from synaptiq import __version__

console = Console()
_stderr_console = Console(stderr=True)


class EmbeddingsMode(str, Enum):
    """How ``analyze`` handles vector embeddings.

    * ``lazy`` (default) — commit the graph first (index queryable in
      seconds), then encode vectors in a detached background worker.
    * ``sync`` — encode vectors inline before returning (the pre-W4.1
      behaviour); the command blocks until embeddings are stored.
    * ``off`` — skip embeddings entirely (keyword + fuzzy search only).
    """

    lazy = "lazy"
    sync = "sync"
    off = "off"


class EmbeddingModelTier(str, Enum):
    """Which embedding model `analyze` encodes vectors with (W4.4).

    * ``quality`` (default) — BAAI/bge-small-en-v1.5 (fastembed/ONNX,
      384-dim). The highest-quality vectors; measured ~235 texts/sec.
    * ``fast`` — minishlab/potion-base-8M (model2vec static embeddings,
      256-dim; optional ``synaptiq[fast-embeddings]`` dependency). Measured
      ~180x faster to encode (~43k texts/sec, no ONNX) at some quality
      trade-off — suited to CI and low-power machines.

    The two tiers are NOT interchangeable: an index built with one can only
    be queried with vectors from the same one (see
    ``LadybugBackend.vector_search``'s dimension guard), so switching tiers
    on a rebuild always forces a full re-encode rather than mixing vector
    widths in the same index.
    """

    quality = "quality"
    fast = "fast"


def _write_meta(data_dir: Path, repo_path: Path, result: object, **kwargs) -> None:
    """Write meta.json with index stats (shared implementation in pipeline).

    ``**kwargs`` forwards the W3.2e last-index fields (``mode``/``reason``/
    ``changed_files``/...) so callers can record whether the last update was
    incremental or full.
    """
    from synaptiq.core.ingestion.pipeline import write_meta

    write_meta(data_dir, repo_path, result, **kwargs)


#: A change to the embedding tier re-encodes every vector (different width) but
#: is not a file change, so the scoped delta would miss it — force the full path.
REASON_TIER_CHANGED = "embedding_tier_changed"


def _reason_phrase(reason: str) -> str:
    """Human phrase for a REASON_* code, for the analyze output line (W3.2e)."""
    from synaptiq.core.ingestion.incremental import (
        REASON_CONSOLIDATE_APPLY_LIMIT,
        REASON_CONSOLIDATE_GIT_HEAD,
        REASON_CONSOLIDATE_STALENESS,
        REASON_CONSOLIDATE_SYMBOL_RATIO,
        REASON_CORRUPT_MANIFEST,
        REASON_FILE_RATIO,
        REASON_SYMBOL_RATIO,
        REASON_VERSION_MISMATCH,
        REASON_WORKSPACE_CHANGED,
    )
    from synaptiq.core.ingestion.pipeline import REASON_FORCED_FULL, REASON_NO_MANIFEST

    return {
        REASON_FORCED_FULL: "forced with --full",
        REASON_NO_MANIFEST: "no prior index",
        REASON_VERSION_MISMATCH: "manifest version mismatch",
        REASON_CORRUPT_MANIFEST: "manifest inconsistent",
        REASON_WORKSPACE_CHANGED: "workspace package.json changed",
        REASON_FILE_RATIO: "too many files changed",
        REASON_SYMBOL_RATIO: "too many symbols changed",
        REASON_TIER_CHANGED: "embedding model changed",
        REASON_CONSOLIDATE_SYMBOL_RATIO: "consolidation due (accumulated changes)",
        REASON_CONSOLIDATE_APPLY_LIMIT: "consolidation due (apply count)",
        REASON_CONSOLIDATE_STALENESS: "consolidation due (staleness)",
        REASON_CONSOLIDATE_GIT_HEAD: "consolidation due (git HEAD moved)",
    }.get(reason, reason)


def _stored_embedding_model(data_dir: Path) -> str:
    """The embedding tier the current index was built with (from meta.json)."""
    meta_path = data_dir / "meta.json"
    if not meta_path.exists():
        return ""
    try:
        return str(
            json.loads(meta_path.read_text(encoding="utf-8"))
            .get("stats", {})
            .get("embedding_model", "")
            or ""
        )
    except (ValueError, OSError):
        return ""


def _print_record_summary(index, *, changed: bool = False) -> None:
    """Analyze output for linked records: one warning per problem, then the count."""
    if index is None:
        return
    for warning in index.warnings:
        _stderr_console.print(f"[yellow]Warning:[/yellow] {escape(warning)}")
    detail = f"{index.unresolved_count} unresolved anchor(s)"
    if changed:
        detail += f", {index.changed_files} file(s) changed"
    console.print(f"  {index.config.label + 's:':<16}{len(index.records)} ({detail})")


def _run_analyze_incremental(
    repo_path: Path,
    data_dir: Path,
    storage,
    *,
    full: bool,
    mode: "EmbeddingsMode",
    tier_name: str,
    profile: bool,
):
    """Attempt the incremental analyze path (D2), returning the IncrementalOutcome.

    On a full-rebuild verdict (``--full``, no/invalid manifest, ratio blowout, or
    a due consolidation) this does no storage work and returns the outcome for the
    caller to run its own full path. Otherwise the scoped delta has already been
    applied + the manifest persisted (by ``run_incremental``); here we finish the
    job — embeddings per mode, meta, the output line, and (lazy) the worker spawn —
    close storage, and return, so the caller returns without touching the full path.
    """
    from synaptiq import __version__
    from synaptiq.core.embeddings.embedder import embeddable_node_count
    from synaptiq.core.embeddings.lazy_worker import spawn_lazy_worker, stamp_inline_complete
    from synaptiq.core.ingestion.coupling import current_git_head
    from synaptiq.core.ingestion.pipeline import (
        IncrementalOutcome,
        build_incremental_result,
        index_started_at,
        load_previous_embeddings,
        run_incremental,
    )

    # A tier switch re-encodes every vector but is not a file change, so the
    # scoped delta would miss it — route to the full path (matches the full
    # rebuild's tier-salted partition, which reuses nothing across a switch).
    if mode is not EmbeddingsMode.off:
        stored_model = _stored_embedding_model(data_dir)
        if stored_model and stored_model != tier_name:
            return IncrementalOutcome(full_rebuild_required=True, reason=REASON_TIER_CHANGED)

    # Both stamps are taken before the walk.
    head = current_git_head(repo_path)
    started_at = index_started_at()
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
        transient=True,
    ) as progress:
        task = progress.add_task("Starting...", total=None)

        def on_progress(phase: str, pct: float) -> None:
            progress.update(task, description=f"{phase} ({pct:.0%})")

        outcome = run_incremental(
            repo_path,
            storage,
            tool_version=__version__,
            repair_inbound=False,
            force_full=full,
            git_head=head,
            # No wall-clock consolidation gate on the CLI: a full
            # rebuild comes only from the change-volume gates or --full.
            now=None,
            apply=True,
            progress_callback=on_progress,
        )

    if outcome.full_rebuild_required:
        return outcome  # caller runs the full path

    # --- incremental branch: embeddings per mode -----------------------------
    result = build_incremental_result(data_dir, outcome)
    pending_embeddings = 0
    if mode is EmbeddingsMode.sync:
        # Inline re-encode of only the changed texts, matching a full rebuild's
        # vectors: load the full post-delta graph, reuse every unchanged vector
        # by text_sha, encode the rest. apply_graph_delta never wiped the table,
        # so `previous` carries every still-valid vector.
        from synaptiq.core.embeddings.embedder import embed_graph

        previous_vecs = load_previous_embeddings(storage)
        full_graph = storage.load_graph()
        try:
            embeddings = embed_graph(full_graph, tier=tier_name, previous=previous_vecs)
            if embeddings:
                storage.store_embeddings(embeddings)
            result.embeddings = len(embeddings)
            result.embedding_model = tier_name
            # 2.0.4 (BUG 2): an inline sync embed-store must not leave a stale
            # deferred/failed/encoding sentinel from an earlier lazy worker run
            # in place — it now lies about vectors that are, in fact, current.
            stamp_inline_complete(data_dir, result.embeddings)
        except Exception:
            _stderr_console.print(
                "[yellow]Warning:[/yellow] embedding generation failed; "
                "vector search may be stale until the next successful analyze."
            )
    elif mode is EmbeddingsMode.lazy:
        # Unchanged vectors are still in the DB — only the changed/added symbols
        # need (re)encoding, so the background worker's job is exactly the delta.
        pending_embeddings = embeddable_node_count(outcome.upsert_graph())

    _write_meta(
        data_dir,
        repo_path,
        result,
        mode="incremental",
        reason=outcome.reason,
        changed_files=outcome.changed_files,
        dependents=outcome.dependents,
        symbols_updated=outcome.symbols_updated,
        index=outcome.new_manifest.index if outcome.new_manifest else None,
        indexed_at=started_at,
    )

    console.print()
    console.print(
        "[bold green]Index ready.[/bold green]"
        if mode is EmbeddingsMode.lazy
        else "[bold green]Indexing complete.[/bold green]"
    )
    reparse = len(outcome.plan.files_to_reparse) if outcome.plan else outcome.changed_files
    dependents = outcome.dependents
    changed = reparse - dependents
    console.print(
        f"[cyan]Incremental:[/cyan] {reparse} file(s) re-analyzed "
        f"({changed} changed + {dependents} dependent), "
        f"{outcome.symbols_updated} symbol(s) updated"
    )
    _print_record_summary(outcome.linked_records, changed=True)
    if profile and outcome.phase_timings:
        console.print()
        _print_phase_timing_table(outcome.phase_timings, sum(outcome.phase_timings.values()))

    # Release the DB handle BEFORE spawning the worker (its read-only open must
    # not collide with this process's write handle) — mirrors the full path.
    storage.close()

    if mode is EmbeddingsMode.lazy:
        if pending_embeddings > 0:
            pid = spawn_lazy_worker(repo_path)
            console.print()
            if pid is not None:
                console.print(
                    f"[cyan]Encoding {pending_embeddings:,} changed embedding(s) in the "
                    f"background[/cyan] (PID {pid}) — run [bold]synaptiq status[/bold] "
                    "to check progress."
                )
            else:
                _stderr_console.print(
                    "[yellow]Warning:[/yellow] could not start the background embedding "
                    "worker; run `synaptiq analyze --embeddings sync` to encode vectors."
                )
        elif result.embeddings > 0:
            # Nothing changed that needs re-encoding — every stored vector is
            # still valid (apply_graph_delta never wiped the table). No worker
            # will ever run for this analyze, so this IS the terminal state —
            # stamp it now (2.0.4, BUG 2) rather than leaving a stale sentinel.
            stamp_inline_complete(data_dir, result.embeddings)
            console.print()
            console.print(
                f"[cyan]All {result.embeddings:,} vectors reused[/cyan] — nothing to encode."
            )
    return outcome


def _print_phase_timing_table(phase_timings: dict, total_seconds: float) -> None:
    """Print a rich table of per-phase wall time (``analyze --profile``)."""
    table = Table(title="Phase timings")
    table.add_column("Phase")
    table.add_column("Seconds", justify="right")
    table.add_column("% of total", justify="right")
    for phase, seconds in phase_timings.items():
        pct = (seconds / total_seconds * 100) if total_seconds else 0.0
        table.add_row(phase, f"{seconds:.2f}", f"{pct:.1f}%")
    table.add_row("Total", f"{total_seconds:.2f}", "100.0%", style="bold")
    console.print(table)


def _load_storage(repo_path: Path | None = None) -> "LadybugBackend":  # noqa: F821
    """Load the LadybugDB backend for the given or current repo."""
    from synaptiq.core.storage.ladybug_backend import is_checkpoint_pending_error, is_lock_error
    from synaptiq.core.storage.read_wait import (
        READ_LOCK_WAIT_SECONDS,
        lock_holder,
        open_read_only_with_wait,
    )

    target = (repo_path or Path.cwd()).resolve()
    # The on-disk index path is kept as ``.synaptiq/kuzu`` deliberately: an
    # index written by the former KuzuDB backend lives there, and reusing the
    # path lets `synaptiq analyze` (via open_with_recovery) detect the old
    # format on open and rebuild it in place.
    db_path = target / ".synaptiq" / "kuzu"
    if not db_path.exists():
        console.print(
            f"[red]Error:[/red] No index found at {target}. Run 'synaptiq analyze' first."
        )
        raise typer.Exit(code=1)

    def _announce(exc: BaseException) -> None:
        _stderr_console.print(
            f"[dim]Index is locked by {lock_holder(exc)}; waiting up to "
            f"{READ_LOCK_WAIT_SECONDS:g}s...[/dim]"
        )

    try:
        storage = open_read_only_with_wait(
            db_path, target / ".synaptiq" / "meta.json", on_wait=_announce
        )
    except RuntimeError as exc:
        if is_checkpoint_pending_error(exc):
            console.print(
                "[red]Error:[/red] Another process is finishing a write to the index "
                f"(checkpoint pending); waited {READ_LOCK_WAIT_SECONDS:g}s. Retry shortly; "
                "if no synaptiq process is running, run 'synaptiq analyze' to complete it."
            )
            raise typer.Exit(code=1) from exc
        if is_lock_error(exc):
            console.print(
                f"[red]Error:[/red] The index is locked by {lock_holder(exc)}, which is "
                f"writing to it; waited {READ_LOCK_WAIT_SECONDS:g}s. Retry once "
                "the write finishes."
            )
            raise typer.Exit(code=1) from exc
        # A stale index from the former KuzuDB backend (single-file LadybugDB
        # rejects the old directory format) or a corrupt file can't be read
        # read-only — point the user at a rebuild instead of dumping a traceback.
        console.print(
            "[red]Error:[/red] The index at "
            f"{target} could not be opened (it may be from an older synaptiq "
            "version or corrupt). Run 'synaptiq analyze' to rebuild it."
        )
        raise typer.Exit(code=1) from exc
    return storage


def _healthy_server_socket(data_dir: Path) -> str | None:
    """Return the socket path of a healthy running server, or ``None``."""
    from synaptiq.core.daemon.lock import LockManager

    existing = LockManager(data_dir).read_existing()
    if existing is not None and not existing.is_stale():
        return existing.socket
    return None


def _call_tool_via_server(socket_path: str, tool: str, arguments: dict) -> str:
    """Forward a tool call to a running server over its Unix socket."""
    import asyncio

    from synaptiq.core.daemon.socket_client import SocketClient

    async def _do() -> str:
        client = SocketClient(Path(socket_path))
        await client.connect()
        try:
            return await client.call_tool(tool, arguments)
        finally:
            await client.close()

    return asyncio.run(_do())


#: Opt-in switch for :func:`_refresh_before_read` on every read command.
AUTO_REFRESH_ENV = "SYNAPTIQ_AUTO_REFRESH"

_REFRESH_OPTION_HELP = (
    "Apply an incremental index refresh first (also SYNAPTIQ_AUTO_REFRESH=1). "
    "Skipped, never waited for, when the index is locked, a server runs, or a "
    "full rebuild would be needed."
)


def _refresh_skipped(why: str) -> None:
    _stderr_console.print(f"refresh skipped: {why}", markup=False, highlight=False)


def _refresh_before_read(repo_path: Path) -> None:
    """Opt-in incremental refresh before a read command.

    Never waits on another writer and never runs a full rebuild: a running
    server (its socket reindex always rebuilds), a held lock, or a full-rebuild
    verdict each skip with one ``refresh skipped: ...`` line on stderr. No drift
    means no work and no lock. The walk, reparse and plan run with no lock and no
    write handle (``run_incremental(apply=False)``, as the watcher does), so a
    concurrent ``analyze`` is never refused because of a refresh. Only then is
    the lock file tried once, non-blocking; the index is re-checked against the
    manifest the plan was built from (another writer may have committed in the
    meantime), and the read-write window is only the open, the delta apply, the
    manifest write and the record refresh. Embeddings follow the index's stored
    mode: an index without vectors never starts the encoder; one with vectors
    keeps its tier (``build_incremental_result`` carries it) and gets the
    background worker for the changed symbols only.
    """
    from synaptiq import __version__
    from synaptiq.core import drift as drift_mod
    from synaptiq.core.daemon.lock import LockManager
    from synaptiq.core.ingestion.coupling import current_git_head
    from synaptiq.core.ingestion.pipeline import index_started_at, run_incremental

    data_dir = repo_path / ".synaptiq"
    db_path = data_dir / "kuzu"
    meta_path = data_dir / "meta.json"
    if not db_path.exists() or not meta_path.exists():
        return  # the read itself reports the missing index

    lock_mgr = LockManager(data_dir)
    existing = lock_mgr.read_existing()
    if existing is not None and not existing.is_stale() and Path(existing.socket).exists():
        _refresh_skipped(f"server running (PID {existing.pid})")
        return
    # Cheap probe before the drift scan, walk and plan: with many agents a
    # held lock is common, and the refresh would be refused at apply anyway.
    if lock_mgr.is_held():
        holder = lock_mgr.read_existing()
        who = f"PID {holder.pid}" if holder is not None else "another process"
        _refresh_skipped(f"index locked by {who}")
        return

    drift = drift_mod.safe_compute_drift(repo_path, data_dir)
    code_clean = (
        drift is not None
        and drift.confirmed
        and not drift.unknown
        and not (drift.changed or drift.new or drift.deleted)
    )
    # Drift covers source files only; record files (``.md``) are compared by
    # their RecordState fingerprint, as `analyze` re-links them on every run.
    has_records = _records_configured(repo_path)
    if code_clean and not has_records:
        return  # nothing changed since the index

    # Plan with no lock: read the stored manifest, drop the handle, compute.
    stamp = _last_indexed_stamp(meta_path)
    reader = _refresh_open(db_path, meta_path, read_only=True)
    if reader is None:
        return
    try:
        previous = reader.read_manifest()
        records_stale = has_records and _records_changed(repo_path, reader)
    finally:
        reader.close()
    if code_clean and not records_stale:
        return

    # Both stamps are taken before the walk.
    head = current_git_head(repo_path)
    started_at = index_started_at()
    outcome = run_incremental(
        repo_path,
        reader,  # closed; unused because *previous* is supplied
        tool_version=__version__,
        repair_inbound=False,
        previous=previous,
        git_head=head,
        now=None,
        apply=False,
    )
    if outcome.full_rebuild_required:
        _refresh_skipped(
            f"full rebuild needed ({_reason_phrase(outcome.reason)}), run synaptiq analyze"
        )
        return
    if outcome.changed_files == 0 and not records_stale:
        return

    if lock_mgr.try_acquire() is None:
        holder = lock_mgr.read_existing()
        if holder is not None and not holder.is_stale():
            _refresh_skipped(f"index locked by PID {holder.pid}")
        else:
            _refresh_skipped("index locked by another process")
        return
    try:
        _apply_refresh(repo_path, data_dir, db_path, outcome, previous, stamp, started_at)
    finally:
        lock_mgr.release()
        # The answer's freshness line must describe the refreshed index, not
        # the drift cached a moment ago.
        drift_mod._cache.pop(str(data_dir), None)


def _records_configured(repo_path: Path) -> bool:
    """Whether ``synaptiq.toml`` enables linked records (a broken config counts)."""
    from synaptiq.core.records.model import RecordsConfigError, load_config

    try:
        return load_config(repo_path) is not None
    except RecordsConfigError:
        return True


def _records_changed(repo_path: Path, storage) -> bool:
    """Whether the record files differ from the stored RecordState fingerprint."""
    from synaptiq.core.ingestion.record_linking import read_stored_index
    from synaptiq.core.records.model import (
        RecordsConfigError,
        discover_record_files,
        fingerprint_files,
        load_config,
    )

    stored = read_stored_index(storage)
    try:
        config = load_config(repo_path)
        current = fingerprint_files(repo_path, discover_record_files(repo_path, config))
    except (RecordsConfigError, OSError):
        return True
    return stored is None or current != stored.fingerprint


def _last_indexed_stamp(meta_path: Path) -> str | None:
    try:
        return json.loads(meta_path.read_text(encoding="utf-8")).get("last_indexed_at")
    except (OSError, ValueError):
        return None


def _refresh_open(db_path: Path, meta_path: Path, **kwargs):
    """Open the index once for a refresh; ``None`` (with a skip line) on a lock."""
    from synaptiq.core.storage.ladybug_backend import is_lock_error, open_with_recovery
    from synaptiq.core.storage.read_wait import lock_holder

    try:
        return open_with_recovery(db_path, meta_path, **kwargs)
    except RuntimeError as exc:
        if is_lock_error(exc):
            _refresh_skipped(f"index locked by {lock_holder(exc)}")
            return None
        raise


def _apply_refresh(repo_path, data_dir, db_path, outcome, previous, stamp, started_at) -> None:
    """Apply a planned refresh while holding the lock file, if the index is unchanged."""
    from synaptiq.core.embeddings.embedder import embeddable_node_count
    from synaptiq.core.embeddings.lazy_worker import spawn_lazy_worker
    from synaptiq.core.ingestion.pipeline import build_incremental_result
    from synaptiq.core.ingestion.record_linking import refresh_linked_records

    meta_path = data_dir / "meta.json"
    if _last_indexed_stamp(meta_path) != stamp:
        _refresh_skipped("index changed during refresh")
        return
    writer = _refresh_open(db_path, meta_path, build_fts_indexes=False)
    if writer is None:
        return
    try:
        # Authoritative re-check: the delta is only valid against the
        # manifest it was planned from.
        if writer.read_manifest() != previous:
            _refresh_skipped("index changed during refresh")
            return
        writer.apply_graph_delta(outcome.delta)
        writer.write_manifest(outcome.new_manifest)
        outcome.linked_records = refresh_linked_records(repo_path, writer)
    finally:
        writer.close()

    result = build_incremental_result(data_dir, outcome)
    _write_meta(
        data_dir,
        repo_path,
        result,
        mode="incremental",
        reason=outcome.reason,
        changed_files=outcome.changed_files,
        dependents=outcome.dependents,
        symbols_updated=outcome.symbols_updated,
        index=outcome.new_manifest.index,
        indexed_at=started_at,
    )
    relinked = ", records re-linked" if outcome.linked_records is not None else ""
    _stderr_console.print(
        f"refreshed: {outcome.changed_files} file(s) changed, "
        f"{outcome.symbols_updated} symbol(s) updated{relinked}",
        markup=False,
        highlight=False,
    )
    if result.embeddings > 0 and result.embedding_model:
        if embeddable_node_count(outcome.upsert_graph()) > 0:
            spawn_lazy_worker(repo_path)


def _run_read_tool(tool: str, arguments: dict, *, refresh: bool = False) -> str:
    """Run a read-only tool locally, or via a running server's socket.

    While ``synaptiq serve --watch`` holds the database read-write, LadybugDB
    refuses read-only opens from other processes — so CLI reads must go
    through the server instead of opening the database directly.

    Error routing matters here: only ConnectionError means the server is
    actually unreachable (fall back to direct access).  A RuntimeError is
    the server *responding* with an error, and a TimeoutError means it is
    up but slow — in both cases falling back would just hit LadybugDB's file
    lock and mask the real cause.
    """
    from synaptiq.mcp.token_budget import strip_metadata

    if refresh or os.environ.get(AUTO_REFRESH_ENV) == "1":
        try:
            _refresh_before_read(Path.cwd().resolve())
        except Exception as exc:
            # A refresh is best-effort: the read still answers from the index.
            import logging

            logging.getLogger(__name__).debug("index refresh failed", exc_info=True)
            _refresh_skipped(f"error ({type(exc).__name__})")

    data_dir = Path.cwd().resolve() / ".synaptiq"
    socket_path = _healthy_server_socket(data_dir)
    # `analyze` and bare `watch` hold the lock file too but never listen on its
    # socket path; only a server that created its socket is worth dialing.
    if socket_path is not None and Path(socket_path).exists():
        try:
            result = _call_tool_via_server(socket_path, tool, arguments)
            return strip_metadata(result)
        except ConnectionError as exc:
            _stderr_console.print(
                f"[yellow]Warning:[/yellow] could not reach running server "
                f"({exc}); falling back to direct database access."
            )
        except TimeoutError as exc:
            console.print(
                f"[red]Error:[/red] the running synaptiq server did not "
                f"respond in time ({exc or 'timeout'})."
            )
            raise typer.Exit(code=1) from exc
        except RuntimeError as exc:
            console.print(f"[red]Error from server:[/red] {exc}")
            raise typer.Exit(code=1) from exc

    from synaptiq.mcp.server import dispatch_tool

    storage = _load_storage()
    try:
        result = dispatch_tool(tool, arguments, storage)
        return strip_metadata(result)
    finally:
        storage.close()


app = typer.Typer(
    name="synaptiq",
    help="Synaptiq — Graph-powered code intelligence engine.",
    no_args_is_help=True,
)


def _version_callback(value: bool) -> None:
    """Print the version and exit."""
    if value:
        console.print(f"Synaptiq v{__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Optional[bool] = typer.Option(  # noqa: N803
        None,
        "--version",
        "-v",
        help="Show version and exit.",
        callback=_version_callback,
        is_eager=True,
    ),
) -> None:
    """Synaptiq — Graph-powered code intelligence engine."""
    # Update check — skip for MCP transport commands (stdout is the protocol)
    # and the detached embedding worker (a silent background process).
    if len(sys.argv) < 2 or sys.argv[1] not in ("serve", "mcp", "_embed-worker"):
        from synaptiq.cli.update_check import check_for_update_message, trigger_background_check

        msg = check_for_update_message()
        if msg:
            _stderr_console.print(f"[dim]{msg}[/dim]")
        trigger_background_check()


@app.command()
def analyze(
    path: Path = typer.Argument(Path("."), help="Path to the repository to index."),
    full: bool = typer.Option(False, "--full", help="Perform a full re-index."),
    embeddings: EmbeddingsMode = typer.Option(
        EmbeddingsMode.lazy,
        "--embeddings",
        help=(
            "Vector embedding strategy. lazy (default): return a queryable index "
            "in seconds, then encode vectors in a background worker (check "
            "progress with `synaptiq status`). sync: encode inline before "
            "returning. off: skip embeddings (keyword + fuzzy search only)."
        ),
    ),
    no_embeddings: bool = typer.Option(
        False,
        "--no-embeddings",
        hidden=True,
        help="Deprecated alias for `--embeddings off`.",
    ),
    embedding_model: EmbeddingModelTier = typer.Option(
        EmbeddingModelTier.quality,
        "--embedding-model",
        help=(
            "Embedding model tier. quality (default): BAAI/bge-small-en-v1.5, "
            "384-dim, fastembed/ONNX. fast: minishlab/potion-base-8M, 256-dim, "
            "model2vec static embeddings — ~180x faster to encode, some quality "
            "trade-off; requires `synaptiq\\[fast-embeddings]`. Not interchangeable "
            "with quality — switching tiers forces a full re-encode on this run."
        ),
    ),
    profile: bool = typer.Option(
        False, "--profile", help="Print a per-phase timing breakdown after indexing."
    ),
    jobs: Optional[int] = typer.Option(
        None,
        "--jobs",
        "-j",
        help=(
            "Cap LadybugDB threads, ONNX embedding threads, and the walk/parse "
            "worker pools to N. N=0 means explicit all-cores (restores uncapped "
            "engine/embedding threads, overriding SYNAPTIQ_* env vars too). Omitted "
            "(default): SYNAPTIQ_DB_THREADS / SYNAPTIQ_DB_MEMORY_MB / "
            "SYNAPTIQ_EMBED_THREADS apply if set, else embedding threads default "
            "to a polite max(2, cores - 2) so a foreground index leaves the "
            "machine usable (engine threads and worker pools keep their library "
            "defaults). Precedence: --jobs > env vars > profile defaults."
        ),
    ),
) -> None:
    """Index a repository into a knowledge graph."""
    from synaptiq.core.daemon.lock import LockManager
    from synaptiq.core.embeddings.embedder import (
        DEFAULT_TIER_NAME,
        embeddable_node_count,
        ensure_tier_available,
        partition_embeddings,
    )
    from synaptiq.core.embeddings.lazy_worker import spawn_lazy_worker, stamp_inline_complete
    from synaptiq.core.ingestion.pipeline import (
        PipelineResult,
        load_previous_embeddings,
        run_pipeline,
    )
    from synaptiq.core.resources import set_jobs
    from synaptiq.core.storage.ladybug_backend import open_with_recovery

    repo_path = path.resolve()
    if not repo_path.is_dir():
        _stderr_console.print(f"[red]Error:[/red] {repo_path} is not a directory.")
        raise typer.Exit(code=1)

    if jobs is not None and jobs < 0:
        _stderr_console.print("[red]Error:[/red] --jobs must be >= 0.")
        raise typer.Exit(code=1)
    # Must run before any storage backend or embedding model is created —
    # both read current_limits() at creation time (see core/resources.py).
    set_jobs(jobs)

    # Resolve the embeddings strategy. --no-embeddings is a deprecated alias for
    # --embeddings off: it still works (don't break scripts) but warns once.
    mode = embeddings
    if no_embeddings:
        _stderr_console.print(
            "[yellow]Warning:[/yellow] --no-embeddings is deprecated; use --embeddings off."
        )
        mode = EmbeddingsMode.off
    # run_pipeline encodes inline only for sync; lazy defers to the background
    # worker, off skips entirely.
    skip_inline_embeddings = mode is not EmbeddingsMode.sync

    tier_name = embedding_model.value
    if mode is not EmbeddingsMode.off:
        # Fail fast, before the (potentially long) pipeline runs, when the
        # requested tier's optional dependency isn't installed — e.g. `fast`
        # without `synaptiq[fast-embeddings]`. Skipped for `--embeddings off`
        # since no encoding happens at all in that mode, so a missing
        # dependency for a tier the user isn't even using shouldn't block them.
        try:
            ensure_tier_available(tier_name)
        except ImportError as exc:
            # rich.markup.escape: the message contains a literal
            # `synaptiq[fast-embeddings]` — unescaped, Rich would parse
            # "[fast-embeddings]" as a (nonexistent) style tag and silently
            # drop it from the rendered output instead of printing it.
            from rich.markup import escape

            _stderr_console.print(f"[red]Error:[/red] {escape(str(exc))}")
            raise typer.Exit(code=1) from exc

    data_dir = repo_path / ".synaptiq"
    data_dir.mkdir(parents=True, exist_ok=True)

    # Acquire lock to prevent concurrent access to the database.
    lock_mgr = LockManager(data_dir)
    lock_info = lock_mgr.try_acquire()
    if lock_info is None:
        existing = lock_mgr.read_existing()
        if existing is not None and not existing.is_stale() and not Path(existing.socket).exists():
            # Another `analyze` or a bare `watch` holds the lock without a
            # socket: there is no server to delegate to, and the live holder's
            # lock must never be cleaned up or stolen.
            console.print(
                f"[red]Error:[/red] Another synaptiq process (PID {existing.pid}) is "
                "indexing or watching this repository and holds its lock. Retry once "
                "it finishes."
            )
            raise typer.Exit(code=1)
        if existing is not None and not existing.is_stale():
            # Server is running — delegate reindex via its Unix socket. Daemons
            # embed synchronously (lazy is a CLI-analyze concept), so lazy/sync
            # both let the server encode; only off skips.
            console.print(
                f"[bold]Server running (PID {existing.pid}), requesting reindex...[/bold]"
            )
            _reindex_via_server(
                existing.socket,
                full=full,
                skip_embeddings=(mode is EmbeddingsMode.off),
                profile=profile,
                embedding_model=tier_name,
            )
            return
        # Stale lock — clean up and retry.
        lock_mgr.force_cleanup()
        lock_info = lock_mgr.try_acquire()
        if lock_info is None:
            console.print(
                "[red]Error:[/red] Could not acquire lock. Another process may be starting."
            )
            raise typer.Exit(code=1)

    storage = None
    try:
        console.print(f"[bold]Indexing[/bold] {repo_path}")

        # Path kept as ``kuzu`` so an index from the former KuzuDB backend is
        # detected on open and rebuilt in place (see open_with_recovery).
        db_path = data_dir / "kuzu"
        # build_fts_indexes=False: bulk_load builds FTS over the populated
        # tables and swaps the fresh database in, so building empty FTS indexes
        # on this initial open would be pure waste (~2s on LadybugDB).
        storage = open_with_recovery(db_path, data_dir / "meta.json", build_fts_indexes=False)

        # W3.2e (D2): incremental by default. When a valid manifest exists and the
        # change is small, apply a scoped delta and return; a full-rebuild verdict
        # (--full, no/invalid manifest, ratio blowout, or a due consolidation)
        # falls through to the full path below with its reason surfaced.
        incremental_outcome = _run_analyze_incremental(
            repo_path,
            data_dir,
            storage,
            full=full,
            mode=mode,
            tier_name=tier_name,
            profile=profile,
        )
        if not incremental_outcome.full_rebuild_required:
            return
        full_reason = incremental_outcome.reason
        console.print(f"[dim]Full rebuild: {_reason_phrase(full_reason)}[/dim]")

        # Lazy mode: snapshot whatever embeddings the PREVIOUS index holds
        # before run_pipeline's bulk_load wipes the Embedding table — mirrors
        # the ordering run_pipeline itself uses for sync mode (see
        # pipeline.run_pipeline's "Snapshot before bulk_load" comment). Stays
        # {} on the very first analyze (nothing stored yet) and for non-lazy
        # modes, which handle their own snapshot inside run_pipeline.
        previous_embeddings: dict = {}
        if mode is EmbeddingsMode.lazy:
            previous_embeddings = load_previous_embeddings(storage)

        # Both stamps are taken before the walk.
        from synaptiq.core.ingestion.coupling import current_git_head
        from synaptiq.core.ingestion.pipeline import index_started_at

        full_head = current_git_head(repo_path)
        full_started_at = index_started_at()
        result: PipelineResult | None = None
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
            transient=True,
        ) as progress:
            task = progress.add_task("Starting...", total=None)

            def on_progress(phase: str, pct: float) -> None:
                progress.update(task, description=f"{phase} ({pct:.0%})")

            graph, result = run_pipeline(
                repo_path=repo_path,
                storage=storage,
                full=full,
                progress_callback=on_progress,
                skip_embeddings=skip_inline_embeddings,
                embedding_tier=tier_name,
            )

        # Lazy mode: split into vectors we can reuse immediately (unchanged
        # text_sha) vs. a pending delta a background worker must still
        # encode, then store the reused ones right now — a fast COPY, no
        # model load — so cross-rebuild reuse works in lazy mode too instead
        # of the background worker re-encoding the full set every time (the
        # bulk_load above just wiped the Embedding table). When
        # previous_embeddings is still empty (first-ever analyze) the
        # partition would find nothing to reuse anyway, so skip straight to
        # the cheap node count — zero added overhead on the cold path.
        # Passing `tier_name` here matters as much as it does to run_pipeline
        # above: previous_embeddings may have been built with a different
        # tier (--embedding-model switched since the last analyze), and
        # partition_embeddings' tier-salted text_sha comparison is what
        # makes that switch invalidate reuse instead of mixing vector widths
        # (see embedder._partition_texts).
        reused_embeddings: list = []
        pending_embeddings = 0
        if mode is EmbeddingsMode.lazy:
            if previous_embeddings:
                reused_embeddings, pending_embeddings = partition_embeddings(
                    graph, previous_embeddings, tier=tier_name
                )
                if reused_embeddings:
                    storage.store_embeddings(reused_embeddings)
                    result.embeddings = len(reused_embeddings)
            else:
                pending_embeddings = embeddable_node_count(graph)

        # W3.2e: stamp the manifest's git_head (bulk_load left it None) so the
        # coupling-staleness check has a baseline, and record that this run took the full path.
        from synaptiq import __version__ as _tool_version
        from synaptiq.core.ingestion.pipeline import stamp_full_manifest

        stamp_full_manifest(storage, graph, tool_version=_tool_version, git_head=full_head)
        _write_meta(
            data_dir,
            repo_path,
            result,
            mode="full",
            reason=full_reason,
            indexed_at=full_started_at,
        )

        console.print()
        if mode is EmbeddingsMode.lazy:
            console.print("[bold green]Index ready.[/bold green]")
        else:
            console.print("[bold green]Indexing complete.[/bold green]")
        console.print(f"  Files:          {result.files}")
        console.print(f"  Symbols:        {result.symbols}")
        console.print(f"  Relationships:  {result.relationships}")
        if result.clusters > 0:
            console.print(f"  Clusters:       {result.clusters}")
        if result.processes > 0:
            console.print(f"  Flows:          {result.processes}")
        if result.dead_code > 0:
            console.print(f"  Dead code:      {result.dead_code}")
        if result.coupled_pairs > 0:
            console.print(f"  Coupled pairs:  {result.coupled_pairs}")
        if result.embeddings > 0:
            tier_suffix = f" ({tier_name})" if tier_name != DEFAULT_TIER_NAME else ""
            console.print(f"  Embeddings:     {result.embeddings}{tier_suffix}")
        _print_record_summary(result.linked_records)
        console.print(f"  Duration:       {result.duration_seconds:.2f}s")

        if profile and result.phase_timings:
            console.print()
            _print_phase_timing_table(result.phase_timings, result.duration_seconds)

        # Release the DB handle BEFORE spawning the worker so its read-only open
        # (to load the graph) never collides with this process's write handle.
        storage.close()
        storage = None

        if mode is EmbeddingsMode.lazy:
            if pending_embeddings > 0:
                pid = spawn_lazy_worker(repo_path)
                console.print()
                if pid is not None:
                    if reused_embeddings:
                        console.print(
                            f"[cyan]{len(reused_embeddings):,} vectors reused; encoding "
                            f"{pending_embeddings:,} in the background[/cyan] (PID {pid}) "
                            "— run [bold]synaptiq status[/bold] to check progress."
                        )
                    else:
                        console.print(
                            f"[cyan]Encoding {pending_embeddings:,} embeddings in the "
                            f"background[/cyan] (PID {pid}) — run "
                            "[bold]synaptiq status[/bold] to check progress."
                        )
                else:
                    _stderr_console.print(
                        "[yellow]Warning:[/yellow] could not start the background "
                        "embedding worker; run `synaptiq analyze --embeddings sync` "
                        "to encode vectors."
                    )
            elif reused_embeddings:
                # Every embeddable node's text_sha matched the previous index —
                # nothing to encode, so there is no delta to spawn a worker for.
                # No worker will ever run for this analyze, so this IS the
                # terminal state — stamp it now (2.0.4, BUG 2) rather than
                # leaving a stale deferred/failed sentinel from an earlier run.
                stamp_inline_complete(data_dir, len(reused_embeddings))
                console.print()
                console.print(
                    f"[cyan]All {len(reused_embeddings):,} vectors reused[/cyan] — "
                    "nothing to encode."
                )
    finally:
        try:
            if storage is not None:
                storage.close()
        finally:
            lock_mgr.release()


@app.command(name="_embed-worker", hidden=True)
def _embed_worker(
    repo_path: Path = typer.Argument(..., help="Repository path to encode embeddings for."),
) -> None:
    """(internal) Detached background embedding worker.

    Spawned by `analyze --embeddings lazy`. Not meant to be run by hand — it
    encodes vectors for an already-committed index and publishes progress to
    `.synaptiq/embeddings_state.json`.
    """
    import logging

    from synaptiq.core.embeddings.lazy_worker import run_lazy_embedding_worker

    # Diagnostics land in .synaptiq/embed_worker.log (the spawner redirects this
    # process's stdout/stderr there). Safe to configure globally: dedicated proc.
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    raise typer.Exit(code=run_lazy_embedding_worker(repo_path.resolve()))


def _format_embeddings_status(data_dir: Path, stats: dict) -> str | None:
    """One-line embeddings status for `synaptiq status`.

    Prefers the live worker state file (``embeddings_state.json``); falls back
    to the stored count in ``meta.json``.  Returns ``None`` when there is
    nothing meaningful to show.

    2.0.4 (BUG 1): reconciles the state file against ``meta.json`` before
    honoring a ``deferred``/``failed``/``encoding`` sentinel. A lazy worker
    that died mid-store (or lost a lock race and was never retried far
    enough — see ``_STORE_RETRY_BACKOFF``) can leave a state file that
    permanently under-reports a graph whose vectors are, in fact, fully
    present: every inline embed-store since (a sync analyze, a daemon's
    synchronous rebuild, ...) keeps ``meta.json`` current regardless of what
    that worker last wrote. So: once meta's stored count has caught up to
    what the state file was waiting for, meta wins — the stale sentinel is
    rewritten to ``complete`` here (self-healing the file for next time; safe
    in this reader only — the MCP freshness reader stays strictly read-only).
    A live ``encoding`` worker is left alone; a dead one reports ``stalled``
    instead of a progress line frozen mid-run forever.
    """
    from synaptiq.core.embeddings.lazy_worker import pid_alive, read_state, stamp_inline_complete

    meta_count = stats.get("embeddings", 0)
    state = read_state(data_dir)
    if state is not None:
        kind = state.get("state")
        total = state.get("total", 0)
        if (
            kind in ("deferred", "failed", "encoding")
            and isinstance(total, int)
            and total > 0
            and meta_count >= total
        ):
            # The vectors this run was waiting for are already in meta — a
            # dead/losing worker's sentinel no longer describes reality.
            stamp_inline_complete(data_dir, meta_count)
            kind = "complete"
        if kind == "encoding":
            done = state.get("done", 0)
            if not pid_alive(state.get("pid")) and meta_count < total:
                return "[red]stalled[/red] (worker died; re-run `synaptiq analyze` to encode)"
            return f"encoding {done:,}/{total:,}"
        if kind == "complete":
            count = stats.get("embeddings", state.get("total", 0))
            return f"{count:,} (complete)"
        if kind == "failed":
            # rich.markup.escape: `error` is str(exc) from an arbitrary
            # worker-side failure — e.g. the fast-tier's missing-dependency
            # message contains a literal `synaptiq[fast-embeddings]`, which
            # unescaped Rich would parse as a (nonexistent) style tag and
            # silently drop instead of printing (see the `analyze` command's
            # own ensure_tier_available error handling for the same fix).
            from rich.markup import escape

            error_text = escape(str(state.get("error", "unknown error")))
            return f"[red]failed[/red]: {error_text}"
        if kind == "deferred":
            detail = state.get("detail", "re-run `synaptiq analyze` to encode")
            return f"[yellow]deferred[/yellow] ({detail})"
    count = stats.get("embeddings", 0)
    if count:
        return f"{count:,}"
    return None


def _format_deferred(state: object) -> str:
    """``status`` line for what incremental applies left stale.

    ``""`` when nothing is deferred or the meta predates ``index_state``.
    """
    if not isinstance(state, dict):
        return ""
    parts: list[str] = []
    if state.get("coupling_stale"):
        head = state.get("coupling_head")
        parts.append(f"coupling: stale since {head[:7] if isinstance(head, str) else '?'}")
    for key, label in (
        ("hnsw_dirty", "vector index"),
        ("community_dirty", "communities"),
        ("process_dirty", "processes"),
    ):
        if state.get(key):
            parts.append(f"{label}: dirty")
    if not parts:
        return ""
    return "; ".join(parts) + " (refreshed by 'synaptiq analyze --full')"


@app.command()
def status() -> None:
    """Show index status for current repository."""
    repo_path = Path.cwd().resolve()
    data_dir = repo_path / ".synaptiq"
    meta_path = data_dir / "meta.json"

    if not meta_path.exists():
        console.print(
            f"[red]Error:[/red] No index found at {repo_path}. Run 'synaptiq analyze' first."
        )
        raise typer.Exit(code=1)

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    stats = meta.get("stats", {})

    console.print(f"[bold]Index status for[/bold] {repo_path}")
    console.print(f"  Version:        {meta.get('version', '?')}")
    console.print(f"  Last indexed:   {meta.get('last_indexed_at', '?')}")

    # W3.2e: which path the last update took (incremental vs full).
    last_index = meta.get("last_index")
    if isinstance(last_index, dict):
        last_mode = last_index.get("mode", "full")
        if last_mode == "incremental":
            detail = f"incremental ({last_index.get('changed_files', 0)} files"
            dependents = last_index.get("dependents", 0)
            if dependents:
                detail += f" + {dependents} dependent"
            detail += ")"
        else:
            detail = "full"
            reason = last_index.get("reason")
            if reason:
                detail += f" ({_reason_phrase(reason)})"
        console.print(f"  Last analyze:   {detail}")

    deferred = _format_deferred(meta.get("index_state"))
    if deferred:
        console.print(f"  Deferred:       {deferred}", markup=False)

    from synaptiq.core.drift import format_drift, safe_compute_drift

    drift = safe_compute_drift(repo_path, data_dir)
    if drift is None:
        drift_line = "unknown (drift check failed)"
    else:
        drift_line = format_drift(drift) or (
            "unknown (index predates per-file hashes; run 'synaptiq analyze .')"
        )
    console.print(f"  Drift:          {drift_line}", markup=False)

    console.print(f"  Files:          {stats.get('files', '?')}")
    console.print(f"  Symbols:        {stats.get('symbols', '?')}")
    console.print(f"  Relationships:  {stats.get('relationships', '?')}")

    if stats.get("clusters", 0) > 0:
        console.print(f"  Clusters:       {stats['clusters']}")
    if stats.get("flows", 0) > 0:
        console.print(f"  Flows:          {stats['flows']}")
    if stats.get("dead_code", 0) > 0:
        console.print(f"  Dead code:      {stats['dead_code']}")
    if stats.get("coupled_pairs", 0) > 0:
        console.print(f"  Coupled pairs:  {stats['coupled_pairs']}")

    embeddings_line = _format_embeddings_status(data_dir, stats)
    if embeddings_line is not None:
        console.print(f"  Embeddings:     {embeddings_line}")

    records = stats.get("records")
    if isinstance(records, dict):
        label = f"{records.get('label', 'Record')}s:"
        console.print(
            f"  {label:<16}{records.get('count', 0)} "
            f"({records.get('unresolved_anchors', 0)} unresolved anchor(s))"
        )


@app.command(name="list")
def list_repos() -> None:
    """List all indexed repositories."""
    from synaptiq.mcp.tools import handle_list_repos

    result = handle_list_repos()
    console.print(result, markup=False, soft_wrap=True)


@app.command()
def clean(
    force: bool = typer.Option(False, "--force", "-f", help="Skip confirmation prompt."),
) -> None:
    """Delete index for current repository."""
    repo_path = Path.cwd().resolve()
    data_dir = repo_path / ".synaptiq"

    if not data_dir.exists():
        console.print(f"[red]Error:[/red] No index found at {repo_path}. Nothing to clean.")
        raise typer.Exit(code=1)

    socket_path = _healthy_server_socket(data_dir)
    if socket_path is not None:
        console.print(
            "[red]Error:[/red] A synaptiq server is running against this index. "
            "Stop it before cleaning — deleting a live database can corrupt it."
        )
        raise typer.Exit(code=1)

    if not force:
        confirm = typer.confirm(f"Delete index at {data_dir}?")
        if not confirm:
            console.print("Aborted.")
            raise typer.Exit()

    shutil.rmtree(data_dir)
    console.print(f"[green]Deleted[/green] {data_dir}")


@app.command()
def query(
    q: str = typer.Argument(..., help="Search query for the knowledge graph."),
    limit: int = typer.Option(20, "--limit", "-n", help="Maximum number of results."),
    refresh: bool = typer.Option(False, "--refresh", help=_REFRESH_OPTION_HELP),
) -> None:
    """Search the knowledge graph."""
    result = _run_read_tool("synaptiq_query", {"query": q, "limit": limit}, refresh=refresh)
    console.print(result, markup=False, soft_wrap=True)


@app.command()
def context(
    name: str = typer.Argument(..., help="Symbol name to inspect."),
    refresh: bool = typer.Option(False, "--refresh", help=_REFRESH_OPTION_HELP),
) -> None:
    """Show 360-degree view of a symbol."""
    result = _run_read_tool("synaptiq_context", {"symbol": name}, refresh=refresh)
    console.print(result, markup=False, soft_wrap=True)


@app.command()
def impact(
    target: str = typer.Argument(..., help="Symbol to analyze blast radius for."),
    depth: int = typer.Option(3, "--depth", "-d", help="Traversal depth."),
    min_confidence: float = typer.Option(
        0.0,
        "--min-confidence",
        help="Omit rows whose path confidence (product along the best path) is below this.",
    ),
    refresh: bool = typer.Option(False, "--refresh", help=_REFRESH_OPTION_HELP),
) -> None:
    """Show blast radius of changing a symbol."""
    result = _run_read_tool(
        "synaptiq_impact",
        {"symbol": target, "depth": depth, "min_confidence": min_confidence},
        refresh=refresh,
    )
    # markup=False: rows carry literal "[heuristic]" tags Rich would swallow.
    console.print(result, markup=False, soft_wrap=True)


rules_app = typer.Typer(
    help="Linked records (e.g. business rules) configured in synaptiq.toml.",
    no_args_is_help=True,
)
app.add_typer(rules_app, name="rules")


@rules_app.command(name="impact")
def rules_impact(
    record_id: str = typer.Argument(..., help="Record id, e.g. br:billing/free-plan-access."),
    depth: int = typer.Option(1, "--depth", "-d", help="Caller depth for governed code."),
    refresh: bool = typer.Option(False, "--refresh", help=_REFRESH_OPTION_HELP),
) -> None:
    """Show a record's links, governed code and callers, tests, and computed neighbors."""
    result = _run_read_tool(
        "synaptiq_record_impact", {"record_id": record_id, "depth": depth}, refresh=refresh
    )
    console.print(escape(result), soft_wrap=True)


@rules_app.command(name="unclassified")
def rules_unclassified(
    all_tiers: bool = typer.Option(
        False,
        "--all",
        help="Show every tier ranked (shared caller > same file > co-change > depth-2).",
    ),
    refresh: bool = typer.Option(False, "--refresh", help=_REFRESH_OPTION_HELP),
) -> None:
    """List computed record links with no written link (independent_of counts as written)."""
    result = _run_read_tool("synaptiq_records_unclassified", {"all": all_tiers}, refresh=refresh)
    console.print(escape(result), soft_wrap=True)


@app.command(name="dead-code")
def dead_code(
    refresh: bool = typer.Option(False, "--refresh", help=_REFRESH_OPTION_HELP),
) -> None:
    """List all detected dead code."""
    result = _run_read_tool("synaptiq_dead_code", {}, refresh=refresh)
    console.print(result, markup=False, soft_wrap=True)


@app.command()
def cypher(
    query: str = typer.Argument(..., help="Raw Cypher query to execute."),
    refresh: bool = typer.Option(False, "--refresh", help=_REFRESH_OPTION_HELP),
) -> None:
    """Execute raw Cypher against the knowledge graph."""
    result = _run_read_tool("synaptiq_cypher", {"query": query}, refresh=refresh)
    console.print(result, markup=False, soft_wrap=True)


@app.command()
def setup(
    claude: bool = typer.Option(False, "--claude", help="Configure MCP for Claude Code."),
    cursor: bool = typer.Option(False, "--cursor", help="Configure MCP for Cursor."),
    http: bool = typer.Option(False, "--http", help="Show HTTP transport config instead of stdio."),
    port: int = typer.Option(8080, "--port", help="Port for HTTP transport config."),
) -> None:
    """Configure MCP for Claude Code / Cursor."""
    if http:
        mcp_config = {
            "url": f"http://127.0.0.1:{port}/mcp",
        }
    else:
        mcp_config = {
            "command": "synaptiq",
            "args": ["serve", "--watch"],
        }

    if claude or (not claude and not cursor):
        console.print("[bold]Add to your Claude Code MCP config:[/bold]")
        console.print(json.dumps({"synaptiq": mcp_config}, indent=2))
        if http:
            console.print(
                "\n[dim]Start the server with: synaptiq serve --watch "
                f"--transport http --port {port}[/dim]"
            )

    if cursor or (not claude and not cursor):
        console.print("[bold]Add to your Cursor MCP config:[/bold]")
        console.print(json.dumps({"synaptiq": mcp_config}, indent=2))
        if http:
            console.print(
                "\n[dim]Start the server with: synaptiq serve --watch "
                f"--transport http --port {port}[/dim]"
            )


@app.command()
def watch() -> None:
    """Watch mode — re-index on file changes."""
    import asyncio

    from synaptiq.core.daemon.lock import LockManager
    from synaptiq.core.ingestion.watcher import watch_repo
    from synaptiq.core.resources import set_profile

    # Background daemon — rebuilds and re-embeds must stay polite.
    set_profile("server")

    repo_path = Path.cwd().resolve()
    data_dir = repo_path / ".synaptiq"
    data_dir.mkdir(parents=True, exist_ok=True)

    # Acquire lock to prevent concurrent access to the database.
    lock_mgr = LockManager(data_dir)
    lock_info = lock_mgr.try_acquire()
    if lock_info is None:
        existing = lock_mgr.read_existing()
        if existing is not None and not existing.is_stale():
            console.print(
                f"[red]Error:[/red] synaptiq is running (PID {existing.pid}). Stop it first."
            )
        else:
            console.print(
                "[red]Error:[/red] Another synaptiq process is running. Wait for it to finish."
            )
        raise typer.Exit(code=1)

    try:
        storage = _init_storage_with_index(repo_path, data_dir)
        # 2.0.4 (BUG 3b): self-heal a pending embed a dead lazy worker left
        # behind before watching for changes — no rwlock needed here, nothing
        # else can be touching storage yet at this point in startup.
        asyncio.run(_self_heal_embeddings_on_startup(data_dir, storage))
        console.print(f"[bold]Watching[/bold] {repo_path} for changes (Ctrl+C to stop)")

        try:
            asyncio.run(watch_repo(repo_path, storage))
        except KeyboardInterrupt:
            console.print("\n[bold]Watch stopped.[/bold]")
        finally:
            storage.close()
    finally:
        lock_mgr.release()


@app.command()
def diff(
    branch_range: str = typer.Argument(
        ..., help="Branch range for comparison (e.g. main..feature)."
    ),
    full: bool = typer.Option(
        False,
        "--full",
        help=(
            "Build the complete graph for both sides (exhaustive cross-file "
            "relationships, cost scales with repo size). Default mode parses "
            "only changed files."
        ),
    ),
) -> None:
    """Structural branch comparison (parses only changed files by default)."""
    from synaptiq.core.diff import diff_branches, format_diff

    repo_path = Path.cwd().resolve()
    try:
        result = diff_branches(repo_path, branch_range, full=full)
    except (ValueError, RuntimeError) as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    from synaptiq.core.records.query import diff_record_lines

    console.print(format_diff(result))
    for line in diff_record_lines(repo_path, result):
        console.print(escape(line))
    if not full:
        console.print(
            "[dim]Scoped diff: relationships limited to changed files. "
            "Use --full for exhaustive cross-file comparison.[/dim]"
        )


@app.command()
def mcp() -> None:
    """Start MCP server (stdio transport)."""
    import asyncio

    from synaptiq.core.resources import set_profile
    from synaptiq.mcp.server import main as mcp_main

    set_profile("server")
    asyncio.run(mcp_main())


@app.command()
def serve(
    watch: bool = typer.Option(
        False, "--watch", "-w", help="Enable file watching with auto-reindex."
    ),
    path: Optional[Path] = typer.Option(
        None, "--path", "-p", help="Project directory to index (defaults to cwd)."
    ),
    transport: str = typer.Option(
        "stdio", "--transport", "-t", help="Transport protocol: stdio or http."
    ),
    host: str = typer.Option("127.0.0.1", "--host", help="Host for HTTP transport."),
    port: int = typer.Option(8080, "--port", help="Port for HTTP transport."),
) -> None:
    """Start MCP server, optionally with live file watching."""
    import asyncio
    import os

    from synaptiq.core.resources import set_profile
    from synaptiq.mcp.server import main as mcp_main

    # Long-running daemon beside the user's real work — cap engine
    # threads, buffer pool, and embedding threads (covers primary,
    # proxy, and proxy-promoted-to-primary paths).
    set_profile("server")

    if transport not in ("stdio", "http"):
        _stderr_console.print(
            f"[red]Error:[/red] Unknown transport '{transport}'. Use 'stdio' or 'http'."
        )
        raise typer.Exit(code=1)

    # When --path is given, change cwd so all downstream code resolves correctly.
    if path is not None:
        resolved = path.resolve()
        if not resolved.is_dir():
            _stderr_console.print(f"[red]Error:[/red] {resolved} is not a directory.")
            raise typer.Exit(code=1)
        os.chdir(resolved)

    if not watch:
        if transport == "http":
            _serve_http_standalone(host, port)
        else:
            asyncio.run(mcp_main())
        return

    from synaptiq.core.daemon.lock import LockManager

    repo_path = Path.cwd().resolve()
    data_dir = repo_path / ".synaptiq"
    data_dir.mkdir(parents=True, exist_ok=True)

    lock_mgr = LockManager(data_dir)
    role, info = _resolve_serve_role(lock_mgr)
    if role == "primary":
        _serve_primary(repo_path, data_dir, lock_mgr, transport=transport, host=host, port=port)
    elif role == "proxy":
        _serve_proxy(info.socket, repo_path, data_dir)
    elif info is None:
        print("Error: cannot read lock info from primary", file=sys.stderr)
        raise typer.Exit(code=1)
    else:
        print(
            f"Error: the index lock is held by PID {info.pid}, which is not a server "
            "(an analyze or a refresh); retry once it finishes.",
            file=sys.stderr,
        )
        raise typer.Exit(code=1)


def _resolve_serve_role(lock_mgr) -> tuple[str | None, object]:
    """Become ``"primary"`` (lock taken) or ``"proxy"`` (a server's socket exists).

    A live holder without a socket (``analyze``, a read refresh) or a lock file
    caught mid-write is waited for with the shared bounded backoff
    (``read_wait``), never stolen. Returns ``(None, last_lock_info)`` on timeout.
    """
    from synaptiq.core.storage.read_wait import READ_LOCK_WAIT_SECONDS, poll_with_backoff

    last: list = [None]

    def _attempt():
        info = lock_mgr.try_acquire()
        if info is not None:
            return "primary", info
        existing = lock_mgr.read_existing()
        last[0] = existing
        if existing is None:
            return None  # lock file mid-write
        if existing.is_stale():
            lock_mgr.force_cleanup()
            info = lock_mgr.try_acquire()
            return ("primary", info) if info is not None else None
        if Path(existing.socket).exists():
            return "proxy", existing
        return None

    def _announce() -> None:
        holder = f"PID {last[0].pid}" if last[0] is not None else "another process"
        print(
            f"Index lock held by {holder}; waiting up to {READ_LOCK_WAIT_SECONDS:g}s...",
            file=sys.stderr,
        )

    found = poll_with_backoff(_attempt, on_wait=_announce)
    if found is None:
        return None, last[0]
    return found


def _init_storage_with_index(repo_path: Path, data_dir: Path, *, output=console):
    """Initialise LadybugDB and run the first index if no meta.json exists."""
    from synaptiq.core.ingestion.pipeline import run_pipeline
    from synaptiq.core.storage.ladybug_backend import open_with_recovery

    # Path kept as ``kuzu`` for back-compat (see open_with_recovery). Unlike the
    # analyze path this keeps the default FTS build: the server may open an
    # already-indexed database here and must serve full-text queries immediately.
    db_path = data_dir / "kuzu"
    storage = open_with_recovery(db_path, data_dir / "meta.json")

    if not (data_dir / "meta.json").exists():
        import time as _time

        output.print(f"[bold]Indexing[/bold] {repo_path}")

        _last_phase = [None]
        _phase_start = [_time.monotonic()]

        def _on_progress(phase: str, pct: float) -> None:
            now = _time.monotonic()
            if phase != _last_phase[0]:
                if _last_phase[0] is not None:
                    elapsed = now - _phase_start[0]
                    output.print(f"  {_last_phase[0]} [dim]({elapsed:.1f}s)[/dim]")
                _last_phase[0] = phase
                _phase_start[0] = now

        from synaptiq import __version__ as _tool_version
        from synaptiq.core.ingestion.coupling import current_git_head
        from synaptiq.core.ingestion.pipeline import index_started_at, stamp_full_manifest

        # Both stamps are taken before the walk.
        head = current_git_head(repo_path)
        started_at = index_started_at()
        graph, result = run_pipeline(repo_path, storage, full=True, progress_callback=_on_progress)
        # Stamp git_head (bulk_load left it None), as analyze does, so drift and
        # the coupling baseline have a head.
        stamp_full_manifest(storage, graph, tool_version=_tool_version, git_head=head)

        if _last_phase[0] is not None:
            elapsed = _time.monotonic() - _phase_start[0]
            output.print(f"  {_last_phase[0]} [dim]({elapsed:.1f}s)[/dim]")

        output.print(
            f"[bold green]Done[/bold green] — {result.files} files, "
            f"{result.symbols} symbols in {result.duration_seconds:.1f}s"
        )
        _write_meta(data_dir, repo_path, result, indexed_at=started_at)

    return storage


async def _self_heal_embeddings_on_startup(data_dir: Path, storage, rwlock=None) -> None:
    """Daemon-startup embedding self-heal (2.0.4, BUG 3b) — see
    ``lazy_worker.self_heal_pending_embeddings`` for the actual reconcile
    logic; this just wires it into the async daemon lifecycle and reports
    the outcome. Shared by ``_PrimaryRuntime.start()`` (``serve --watch``,
    and the proxy-promotion path that reuses it) and the standalone
    ``watch`` command.

    *rwlock*, when given, is held for the (usually no-op) encode+store the
    same way any other synchronous embed-store in this codebase is — the
    standalone ``watch`` command has no rwlock at this point in its startup
    (nothing else can be touching storage yet), so ``None`` skips it.

    Failures are caught and logged here too, on top of the helper's own
    internal guard — belt and suspenders: this must never prevent
    ``serve``/``watch`` from starting.
    """
    import asyncio
    import logging

    from synaptiq.core.embeddings.lazy_worker import self_heal_pending_embeddings

    try:
        if rwlock is not None:
            async with rwlock.writer():
                healed = await asyncio.to_thread(self_heal_pending_embeddings, data_dir, storage)
        else:
            healed = await asyncio.to_thread(self_heal_pending_embeddings, data_dir, storage)
    except Exception:
        logging.getLogger(__name__).warning("Embedding self-heal failed at startup", exc_info=True)
        return
    if healed:
        _stderr_console.print(
            f"[green]Self-healed[/green] {healed:,} pending embedding(s) from a previous run."
        )


def _reindex_via_server(
    socket_path: str,
    *,
    full: bool = True,
    skip_embeddings: bool = False,
    profile: bool = False,
    embedding_model: str | None = None,
) -> None:
    """Send a reindex request to a running synaptiq server via its Unix socket."""
    import asyncio

    from synaptiq.core.daemon.socket_client import SocketClient

    async def _do() -> str:
        client = SocketClient(Path(socket_path))
        await client.connect()
        try:
            return await client.reindex(
                full=full, skip_embeddings=skip_embeddings, embedding_model=embedding_model
            )
        finally:
            await client.close()

    console.print("[dim]Waiting for reindex to complete...[/dim]")
    try:
        result_str = asyncio.run(_do())
    except (ConnectionError, RuntimeError, TimeoutError) as exc:
        console.print(f"[red]Error:[/red] {exc or 'reindex request timed out'}")
        raise typer.Exit(code=1) from exc

    result = json.loads(result_str)
    stats = result.get("stats", {})

    console.print()
    console.print("[bold green]Reindex complete (via server).[/bold green]")
    for key in (
        "files",
        "symbols",
        "relationships",
        "clusters",
        "flows",
        "dead_code",
        "coupled_pairs",
    ):
        val = stats.get(key, 0)
        if val > 0:
            label = key.replace("_", " ").title()
            console.print(f"  {label + ':':<16}{val}")
    records = result.get("records")
    if isinstance(records, dict):
        for warning in records.get("warnings") or []:
            _stderr_console.print(f"[yellow]Warning:[/yellow] {escape(str(warning))}")
        console.print(
            f"  {records.get('label', 'Record') + 's:':<16}{records.get('count', 0)} "
            f"({records.get('unresolved_anchors', 0)} unresolved anchor(s))"
        )
    if "duration" in result:
        console.print(f"  {'Duration:':<16}{result['duration']:.2f}s")

    if profile:
        phase_timings = result.get("phase_timings")
        if phase_timings:
            console.print()
            _print_phase_timing_table(phase_timings, result.get("duration", 0.0))


def _reindex_stats_json(result, duration: float) -> str:
    return json.dumps(
        {
            "stats": {
                "files": result.files,
                "symbols": result.symbols,
                "relationships": result.relationships,
                "clusters": result.clusters,
                "flows": result.processes,
                "dead_code": result.dead_code,
                "coupled_pairs": result.coupled_pairs,
            },
            "records": (
                None
                if result.linked_records is None
                else {
                    "label": result.linked_records.config.label,
                    "count": len(result.linked_records.records),
                    "unresolved_anchors": result.linked_records.unresolved_count,
                    "warnings": result.linked_records.warnings,
                }
            ),
            "duration": round(duration, 2),
            "phase_timings": result.phase_timings,
        }
    )


def _serve_http_standalone(host: str, port: int) -> None:
    """Run the MCP server over HTTP transport without file watching."""
    import uvicorn

    from synaptiq.mcp.http_transport import create_starlette_app
    from synaptiq.mcp.server import server as mcp_server

    _stderr_console.print(f"[bold]Synaptiq MCP server (HTTP)[/bold] http://{host}:{port}/mcp")

    app, _session_mgr = create_starlette_app(mcp_server)
    uvicorn.run(app, host=host, port=port, log_level="warning")


def _report_watch_death(task) -> None:
    """A dead watcher silently serves an ever-staler index — say so."""
    if task.cancelled():
        return
    exc = task.exception()
    if exc is not None:
        import logging

        logging.getLogger(__name__).error("File watcher crashed", exc_info=exc)
        _stderr_console.print(
            f"[red]File watcher crashed:[/red] {exc} — "
            "the index will no longer update. Restart the server."
        )


# The MCP SDK's server.run() can outlive its session: it neither returns on
# stdin EOF nor honours task cancellation, so a serve process would otherwise
# wedge forever while holding the database lock.  Two defenses:
#   - a stdin sentinel that turns pipe hangup into the stop event, and
#   - a watchdog that force-exits after a bounded grace once stop fires,
#     running the cleanup callback (lock release) first.

_SHUTDOWN_GRACE_SECONDS = 20.0


def _watch_stdin_hup(loop, stop_event) -> None:
    """Set *stop_event* when stdin's write end closes (pipe hangup)."""
    import select
    import threading

    try:
        fd = sys.stdin.fileno()
    except (ValueError, OSError):
        return

    def _poll_for_hup() -> None:
        poller = select.poll()
        # events=0: POLLHUP/POLLERR/POLLNVAL are always reported, and we
        # never consume data the MCP stdio reader owns.
        poller.register(fd, 0)
        while True:
            # poll() returns as soon as a registered event fires, so a HUP
            # is still caught immediately — this timeout only bounds how
            # often the loop wakes for nothing while stdin stays open.
            # 10s keeps that idle wakeup rare without delaying shutdown.
            for _fd, event in poller.poll(10000):
                if event & (select.POLLHUP | select.POLLERR | select.POLLNVAL):
                    loop.call_soon_threadsafe(stop_event.set)
                    return

    threading.Thread(target=_poll_for_hup, name="stdin-hup-watch", daemon=True).start()


def _arm_shutdown_watchdog(stop_event, cleanup=None, *, grace: float = _SHUTDOWN_GRACE_SECONDS):
    """Return a task that force-exits *grace* seconds after stop fires."""
    import asyncio
    import os
    import threading

    def _force_exit() -> None:
        if cleanup is not None:
            try:
                cleanup()
            except Exception:
                pass
        os._exit(0)

    async def _watchdog() -> None:
        await stop_event.wait()
        timer = threading.Timer(grace, _force_exit)
        timer.daemon = True
        timer.start()

    return asyncio.create_task(_watchdog())


class _PrimaryRuntime:
    """Storage + socket server + watcher bundle for a primary instance.

    Shared by ``_serve_primary`` (primary from startup) and the proxy
    promotion path (proxy takes over after the primary dies), so both
    wire up the exact same machinery.
    """

    def __init__(self, repo_path: Path, data_dir: Path, lock_mgr) -> None:
        self._repo_path = repo_path
        self._data_dir = data_dir
        self._lock_mgr = lock_mgr
        self.storage = None
        self.socket_server = None
        self.watch_task = None

    async def start(self, stop_event) -> None:
        """Initialise storage, start the socket server and file watcher."""
        import asyncio

        from synaptiq.core.daemon.rwlock import AsyncRWLock
        from synaptiq.core.daemon.socket_server import SocketServer
        from synaptiq.core.ingestion.watcher import RebuildCoordinator, watch_repo
        from synaptiq.mcp.server import (
            dispatch_resource,
            dispatch_tool,
            set_rwlock,
            set_storage,
        )

        repo_path = self._repo_path
        data_dir = self._data_dir

        storage = _init_storage_with_index(repo_path, data_dir, output=_stderr_console)

        rwlock = AsyncRWLock()
        set_storage(storage)
        set_rwlock(rwlock)

        # 2.0.4 (BUG 3b): self-heal a background embed a dead/stuck lazy
        # worker left pending, before serving any traffic — so a stale
        # deferred/failed/dead-pid-encoding sentinel never survives an entire
        # daemon lifetime unnoticed. Runs under the writer lock like any
        # other synchronous embed-store; guarded so a failure here can never
        # prevent serve/watch from starting (self_heal_pending_embeddings
        # itself never raises, but this is cheap insurance).
        await _self_heal_embeddings_on_startup(data_dir, storage, rwlock)

        # Single-flight guard shared with the watcher's global phase so a
        # socket reindex and the watcher can never run two full CPU builds
        # concurrently in this process (G10).
        rebuild_coordinator = RebuildCoordinator()

        # Resident manifest cell (D10) shared with the watcher: a socket reindex
        # consolidates (full rebuild) and invalidates it, so the watcher re-reads
        # the freshly-stamped manifest instead of diffing a stale baseline.
        resident_manifest: list = [None]

        def dispatch(method: str, params: dict) -> str:
            if method == "ping":
                return "pong"
            if method == "tool":
                return dispatch_tool(params.get("name", ""), params.get("arguments", {}), storage)
            if method == "resource":
                return dispatch_resource(params.get("uri", ""), storage)
            return f"Unknown method: {method}"

        async def _reindex_async(params: dict) -> str:
            """Reindex with minimal lock hold: build lock-free, commit locked.

            Holding the write lock across the whole pipeline (plus embedding
            generation) would block every agent query for its full duration.

            The commit is shielded from cancellation: if the dispatch timeout
            fires mid-commit, the commit must run to completion while still
            holding the writer lock — a cancelled `async with rwlock.writer()`
            would release the lock while the commit thread keeps resetting the
            database under live readers.

            The whole build+commit runs through the shared
            ``rebuild_coordinator`` so it can never overlap the watcher's
            global phase (or another reindex) — single-flight, per G10.
            """
            import time as _time

            from synaptiq import __version__ as _tool_version
            from synaptiq.core.ingestion.coupling import current_git_head
            from synaptiq.core.ingestion.pipeline import (
                build_full_index,
                commit_full_index,
                index_started_at,
                load_previous_embeddings,
                stamp_full_manifest,
            )

            async def _build_and_commit() -> str:
                # A socket reindex always CONSOLIDATES (full rebuild): it is an
                # explicit "refresh everything" request, and it also invalidates
                # the watcher's resident manifest so the two never disagree. The
                # `full` flag is carried to build_full_index either way; the fast
                # incremental path is the watcher's continuous job (design §10).
                start = _time.monotonic()
                reason = "forced_full" if params.get("full", True) else "consolidate_socket"
                skip_embeddings = params.get("skip_embeddings", False)
                previous = (
                    {}
                    if skip_embeddings
                    else await asyncio.to_thread(load_previous_embeddings, storage)
                )
                # Both stamps are taken before the walk.
                head = await asyncio.to_thread(current_git_head, repo_path)
                started_at = index_started_at()
                graph, embeddings, result = await asyncio.to_thread(
                    build_full_index,
                    repo_path,
                    full=params.get("full", True),
                    skip_embeddings=skip_embeddings,
                    previous_embeddings=previous,
                    # An explicit override from a socket-delegated `analyze
                    # --embedding-model` (W4.4); None re-derives from
                    # meta.json, same as the watcher's own routine rebuilds.
                    tier=params.get("embedding_model"),
                )

                async def _locked_commit() -> None:
                    # Generous acquisition timeout: a single read dispatch may
                    # legitimately hold the reader lock for up to the server's
                    # 120s budget — the default 60s would discard the whole build.
                    async with rwlock.writer(timeout=300.0):
                        await asyncio.to_thread(commit_full_index, storage, graph, embeddings)
                        # Stamp git_head (bulk_load left it None) + invalidate the
                        # shared resident manifest, both under the write lock so the
                        # watcher never observes a half-updated state.
                        await asyncio.to_thread(
                            stamp_full_manifest,
                            storage,
                            graph,
                            tool_version=_tool_version,
                            git_head=head,
                        )
                        resident_manifest[0] = None

                await asyncio.shield(_locked_commit())
                _write_meta(
                    data_dir,
                    repo_path,
                    result,
                    mode="full",
                    reason=reason,
                    indexed_at=started_at,
                )
                if not skip_embeddings:
                    # 2.0.4 (BUG 2): this daemon reindex just did a synchronous
                    # embed-store (commit_full_index above) — a stale sentinel
                    # from an earlier lazy worker run must not survive it.
                    from synaptiq.core.embeddings.lazy_worker import stamp_inline_complete

                    stamp_inline_complete(data_dir, result.embeddings)
                return _reindex_stats_json(result, _time.monotonic() - start)

            return await rebuild_coordinator.run(_build_and_commit)

        socket_server = SocketServer(
            self._lock_mgr.socket_path,
            dispatch,
            rwlock=rwlock,
            async_handlers={"reindex": _reindex_async},
        )
        await socket_server.start()

        watch_task = asyncio.create_task(
            watch_repo(
                repo_path,
                storage,
                stop_event=stop_event,
                rwlock=rwlock,
                rebuild_coordinator=rebuild_coordinator,
                resident_manifest=resident_manifest,
            )
        )
        watch_task.add_done_callback(_report_watch_death)

        self.storage = storage
        self.socket_server = socket_server
        self.watch_task = watch_task

    async def stop(self) -> None:
        """Stop the watcher and socket server, close storage."""
        import asyncio
        import contextlib

        if self.watch_task is not None:
            self.watch_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self.watch_task
            self.watch_task = None
        if self.socket_server is not None:
            await self.socket_server.stop()
            self.socket_server = None
        if self.storage is not None:
            self.storage.close()
            self.storage = None


def _serve_primary(
    repo_path: Path,
    data_dir: Path,
    lock_mgr,
    *,
    transport: str = "stdio",
    host: str = "127.0.0.1",
    port: int = 8080,
) -> None:
    """Run as primary: DB + watcher + MCP + socket server."""
    import asyncio

    from synaptiq.mcp.server import server as mcp_server

    runtime = _PrimaryRuntime(repo_path, data_dir, lock_mgr)

    async def _run() -> None:
        import signal

        stop = asyncio.Event()

        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, stop.set)

        watchdog = _arm_shutdown_watchdog(stop, lock_mgr.release)
        if transport == "stdio":
            _watch_stdin_hup(loop, stop)

        await runtime.start(stop)
        watch_task = runtime.watch_task
        try:
            if transport == "http":
                import uvicorn

                from synaptiq.mcp.http_transport import create_starlette_app

                _stderr_console.print(
                    f"[bold]Synaptiq MCP server (HTTP)[/bold] http://{host}:{port}/mcp"
                )
                app, _session_mgr = create_starlette_app(mcp_server)
                config = uvicorn.Config(app, host=host, port=port, log_level="warning")
                uv_server = uvicorn.Server(config)

                mcp_task = asyncio.create_task(uv_server.serve())

                async def _wait_stop():
                    await stop.wait()
                    uv_server.should_exit = True
                    mcp_task.cancel()
                    watch_task.cancel()

                mcp_task.add_done_callback(lambda _: stop.set())
                await asyncio.gather(
                    mcp_task,
                    watch_task,
                    _wait_stop(),
                    return_exceptions=True,
                )
            else:
                from mcp.server.stdio import stdio_server

                async with stdio_server() as (read, write):
                    mcp_task = asyncio.create_task(
                        mcp_server.run(read, write, mcp_server.create_initialization_options())
                    )

                    async def _wait_stop():
                        await stop.wait()
                        mcp_task.cancel()
                        watch_task.cancel()

                    # MCP exit → stop everything; signal → stop event → cancel both.
                    mcp_task.add_done_callback(lambda _: stop.set())
                    await asyncio.gather(
                        mcp_task,
                        watch_task,
                        _wait_stop(),
                        return_exceptions=True,
                    )
        finally:
            stop.set()
            await runtime.stop()
            watchdog.cancel()

    try:
        asyncio.run(_run())
    except KeyboardInterrupt:
        pass
    finally:
        lock_mgr.release()


def _serve_proxy(socket_path: str, repo_path: Path, data_dir: Path) -> None:
    """Run as proxy: MCP over stdio, forwarding to primary via socket.

    When the primary dies for good (stale or missing lock after reconnect
    failures), the proxy takes over: it acquires the lock, starts the full
    primary runtime in-process, and dispatches locally from then on.
    """
    import asyncio

    from synaptiq.core.daemon.lock import LockManager
    from synaptiq.core.daemon.socket_client import SocketClient
    from synaptiq.mcp.server import set_proxy_client

    lock_mgr = LockManager(data_dir)
    runtime = _PrimaryRuntime(repo_path, data_dir, lock_mgr)
    stop = asyncio.Event()
    promoted = False

    async def _on_primary_lost() -> bool:
        nonlocal promoted
        if promoted:
            return True
        if lock_mgr.try_acquire() is None:
            # Another proxy won the takeover race — its lock file points
            # at the new socket; the next reconnect follows it.
            return False
        try:
            await runtime.start(stop)
        except Exception:
            lock_mgr.release()
            raise
        set_proxy_client(None)
        promoted = True
        _stderr_console.print(
            "[yellow]Primary daemon lost — this instance promoted itself to primary.[/yellow]"
        )
        return True

    client = SocketClient(
        Path(socket_path),
        lock_reader=lock_mgr.read_existing,
        on_primary_lost=_on_primary_lost,
    )

    async def _run() -> None:
        from mcp.server.stdio import stdio_server

        from synaptiq.mcp.server import server as mcp_server

        def _watchdog_cleanup() -> None:
            # A plain proxy owns nothing; releasing would unlink the live
            # primary's lock and socket files.
            if promoted:
                lock_mgr.release()

        watchdog = _arm_shutdown_watchdog(stop, _watchdog_cleanup)
        _watch_stdin_hup(asyncio.get_running_loop(), stop)

        # Retry connection — the primary may still be starting its socket server.
        for attempt in range(5):
            try:
                await client.connect()
                break
            except ConnectionError:
                if attempt == 4:
                    print("Error: could not connect to primary socket", file=sys.stderr)
                    raise
                await asyncio.sleep(0.2 * (attempt + 1))

        set_proxy_client(client)
        try:
            async with stdio_server() as (read, write):
                await mcp_server.run(read, write, mcp_server.create_initialization_options())
        finally:
            stop.set()
            await client.close()
            if promoted:
                await runtime.stop()
                lock_mgr.release()
            watchdog.cancel()

    try:
        asyncio.run(_run())
    except KeyboardInterrupt:
        pass
