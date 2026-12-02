"""The standalone MCP server waits briefly for a lock instead of failing the tool call."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

import synaptiq.mcp.server as mcp_server_module
from synaptiq.core.storage.ladybug_backend import WALProbeBusyError
from synaptiq.mcp.server import call_tool, set_proxy_client


class _FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.fixture
def index_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".synaptiq").mkdir()
    (tmp_path / ".synaptiq" / "kuzu").write_bytes(b"")
    monkeypatch.setattr(mcp_server_module, "_storage", None)
    monkeypatch.setattr(mcp_server_module, "_open_failure", None, raising=False)
    monkeypatch.setattr(mcp_server_module, "_open_inflight", None, raising=False)
    set_proxy_client(None)
    return tmp_path


@pytest.mark.asyncio
async def test_tool_call_retries_during_wal_probe(
    index_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = _FakeClock()
    monkeypatch.setattr("synaptiq.core.storage.read_wait.time", clock)
    storage = MagicMock()
    opener = MagicMock(side_effect=[WALProbeBusyError("probe lock is held"), storage])
    monkeypatch.setattr("synaptiq.core.storage.ladybug_backend.open_with_recovery", opener)
    dispatch = MagicMock(return_value="1. a (Function)")
    monkeypatch.setattr(mcp_server_module, "dispatch_tool", dispatch)

    result = await call_tool("synaptiq_query", {"query": "a"})

    assert result[0].text == "1. a (Function)"
    assert opener.call_count == 2
    assert opener.call_args.kwargs["read_only"] is True
    assert len(clock.sleeps) == 1
    assert dispatch.call_args.args[2] is storage


@pytest.mark.asyncio
async def test_tool_call_lock_error_after_deadline(
    index_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from synaptiq.core.storage.read_wait import READ_LOCK_WAIT_SECONDS

    clock = _FakeClock()
    monkeypatch.setattr("synaptiq.core.storage.read_wait.time", clock)
    opener = MagicMock(side_effect=RuntimeError("Lock is held by PID 4242"))
    monkeypatch.setattr("synaptiq.core.storage.ladybug_backend.open_with_recovery", opener)

    with pytest.raises(RuntimeError, match="locked by another process"):
        await call_tool("synaptiq_query", {"query": "a"})

    assert clock.now <= READ_LOCK_WAIT_SECONDS
    assert 2 <= opener.call_count <= 8
    assert mcp_server_module._storage is None


def test_concurrent_first_calls_share_one_open(
    index_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    release = threading.Event()
    storage = MagicMock()

    def _slow_open(*args, **kwargs):
        assert release.wait(5)
        return storage

    opener = MagicMock(side_effect=_slow_open)
    monkeypatch.setattr("synaptiq.core.storage.read_wait.open_read_only_with_wait", opener)
    results: list = []
    threads = [
        threading.Thread(target=lambda: results.append(mcp_server_module._get_storage()))
        for _ in range(4)
    ]
    for t in threads:
        t.start()
    release.set()
    for t in threads:
        t.join(5)
    assert results == [storage] * 4
    assert opener.call_count == 1


def test_failed_open_fails_all_waiters_then_is_cached_briefly(
    index_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    release = threading.Event()
    clock = _FakeClock()
    monkeypatch.setattr(mcp_server_module, "time", clock, raising=False)

    def _failing_open(*args, **kwargs):
        assert release.wait(5)
        raise RuntimeError("Lock is held by PID 4242")

    opener = MagicMock(side_effect=_failing_open)
    monkeypatch.setattr("synaptiq.core.storage.read_wait.open_read_only_with_wait", opener)
    errors: list = []

    def _call() -> None:
        try:
            mcp_server_module._get_storage()
        except RuntimeError as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_call) for _ in range(3)]
    for t in threads:
        t.start()
    release.set()
    for t in threads:
        t.join(5)
    assert len(errors) == 3 and opener.call_count == 1
    assert all("locked by another process" in str(e) for e in errors)

    # Within the negative-cache window: immediate error, no new open.
    with pytest.raises(RuntimeError, match="locked by another process"):
        mcp_server_module._get_storage()
    assert opener.call_count == 1

    clock.now += 5
    opener.side_effect = None
    opener.return_value = MagicMock()
    assert mcp_server_module._get_storage() is opener.return_value
    assert opener.call_count == 2
