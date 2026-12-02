"""Tests for serve command primary/proxy mode detection logic."""

from __future__ import annotations

import json
import os
from pathlib import Path

from synaptiq.core.daemon.lock import LockManager


class TestServeModeDetection:
    """Verify that LockManager coordination drives primary vs proxy selection."""

    def test_first_instance_becomes_primary(self, tmp_path: Path) -> None:
        """When no lock exists, try_acquire succeeds."""
        lock_mgr = LockManager(tmp_path)
        lock_info = lock_mgr.try_acquire()

        assert lock_info is not None
        assert lock_info.pid == os.getpid()
        assert lock_info.socket == str(lock_mgr.socket_path)

        lock_mgr.release()

    def test_second_instance_detects_existing_primary(self, tmp_path: Path) -> None:
        """When lock is held, try_acquire fails and read_existing returns info."""
        # First instance acquires the lock.
        primary = LockManager(tmp_path)
        primary_info = primary.try_acquire()
        assert primary_info is not None

        # Second instance tries to acquire — should fail.
        proxy = LockManager(tmp_path)
        proxy_info = proxy.try_acquire()
        assert proxy_info is None

        # But it can read the existing lock info.
        existing = proxy.read_existing()
        assert existing is not None
        assert existing.pid == os.getpid()
        assert existing.socket == str(primary.socket_path)

        primary.release()

    def test_stale_lock_gets_cleaned_up(self, tmp_path: Path) -> None:
        """Stale lock (dead PID) is cleaned up, new instance takes over."""
        # Simulate a stale lock by writing a lock file with a non-existent PID.
        lock_path = tmp_path / "synaptiq.lock"
        stale_info = {
            "pid": 99999999,  # Very unlikely to be a real PID
            "socket": str(tmp_path / "synaptiq.sock"),
            "started_at": "2024-01-01T00:00:00+00:00",
        }
        lock_path.write_text(json.dumps(stale_info))

        lock_mgr = LockManager(tmp_path)

        # read_existing should return info with the dead PID.
        existing = lock_mgr.read_existing()
        assert existing is not None
        assert existing.pid == 99999999
        assert existing.is_stale() is True

        # After cleanup, we can acquire.
        lock_mgr.force_cleanup()
        lock_info = lock_mgr.try_acquire()
        assert lock_info is not None
        assert lock_info.pid == os.getpid()

        lock_mgr.release()

    def test_read_existing_returns_none_when_no_lock(self, tmp_path: Path) -> None:
        """read_existing returns None when no lock file exists."""
        lock_mgr = LockManager(tmp_path)
        assert lock_mgr.read_existing() is None

    def test_lock_release_empties_lock_and_removes_socket(self, tmp_path: Path) -> None:
        """After release the lock file is empty (never unlinked) and the
        socket is gone."""
        lock_mgr = LockManager(tmp_path)
        lock_mgr.try_acquire()
        lock_mgr.release()

        assert (tmp_path / "synaptiq.lock").read_text() == ""
        assert lock_mgr.read_existing() is None
        assert not lock_mgr.socket_path.exists()


class _FakeClock:
    """Stands in for ``time`` in ``read_wait``; *on_sleep* runs at each sleep."""

    def __init__(self, on_sleep=None) -> None:
        self.now = 0.0
        self.sleeps = 0
        self.on_sleep = on_sleep

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps += 1
        self.now += seconds
        if self.on_sleep is not None:
            self.on_sleep(self.sleeps)


class TestServeRoleWait:
    """`serve` waits (bounded) for a lock holder without a socket."""

    def _resolve(self, data_dir: Path, monkeypatch, clock: _FakeClock):
        from synaptiq.cli.main import _resolve_serve_role

        monkeypatch.setattr("synaptiq.core.storage.read_wait.time", clock)
        return _resolve_serve_role(LockManager(data_dir))

    def test_serve_becomes_primary_after_holder_releases(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        holder = LockManager(tmp_path)
        assert holder.try_acquire() is not None
        clock = _FakeClock(on_sleep=lambda n: holder.release() if n == 2 else None)
        role, info = self._resolve(tmp_path, monkeypatch, clock)
        assert role == "primary"
        assert info.pid == os.getpid()
        assert clock.sleeps == 2

    def test_serve_proxies_once_holder_publishes_socket(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        holder = LockManager(tmp_path)
        assert holder.try_acquire() is not None
        clock = _FakeClock(on_sleep=lambda n: holder.socket_path.touch())
        try:
            role, info = self._resolve(tmp_path, monkeypatch, clock)
        finally:
            holder.release()
        assert role == "proxy"
        assert info.socket == str(holder.socket_path)

    def test_serve_retries_unreadable_lock_file(self, tmp_path: Path, monkeypatch) -> None:
        holder = LockManager(tmp_path)
        assert holder.try_acquire() is not None
        holder.socket_path.touch()
        real_read = LockManager.read_existing
        reads = {"n": 0}

        def _flaky_read(self):
            reads["n"] += 1
            return None if reads["n"] == 1 else real_read(self)

        monkeypatch.setattr(LockManager, "read_existing", _flaky_read)
        try:
            role, _ = self._resolve(tmp_path, monkeypatch, _FakeClock())
        finally:
            holder.release()
        assert role == "proxy"

    def test_serve_names_busy_holder_after_wait(self, tmp_path: Path, monkeypatch) -> None:
        from typer.testing import CliRunner

        from synaptiq.cli.main import app
        from synaptiq.core.storage.read_wait import READ_LOCK_WAIT_SECONDS

        holder = LockManager(tmp_path / ".synaptiq")
        assert holder.try_acquire() is not None
        clock = _FakeClock()
        monkeypatch.setattr("synaptiq.core.storage.read_wait.time", clock)
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr("synaptiq.core.resources.set_profile", lambda _name: None)
        primary = []
        monkeypatch.setattr("synaptiq.cli.main._serve_primary", lambda *a, **k: primary.append(1))
        monkeypatch.setattr("synaptiq.cli.main._serve_proxy", lambda *a, **k: primary.append(2))
        try:
            result = CliRunner().invoke(app, ["serve", "--watch"])
            lock_kept = (tmp_path / ".synaptiq" / "synaptiq.lock").exists()
        finally:
            holder.release()
        assert result.exit_code == 1, result.output
        assert f"PID {os.getpid()}" in result.output
        assert primary == []
        assert lock_kept
        assert 0 < clock.now <= READ_LOCK_WAIT_SECONDS
