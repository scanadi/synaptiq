"""Source drift since the index: which files changed, were added or deleted.

Read answers (the freshness trailer, ``synaptiq status``, the ``context`` /
``impact`` not-found hint and row marks) use :func:`compute_drift` to say how
far the index is behind the working tree, without opening the database.

The per-file content hashes come from ``.synaptiq/file_shas.json``, a copy of
the DB manifest's ``path -> content_sha`` map plus its ``git_head``, written by
``LadybugBackend.write_manifest`` (and by ``bulk_load`` after its swap) at the
same moment the DB manifest is written, so the two cannot disagree.

Git only narrows the candidate set; the verdict is keyed on file content:

* candidates = ``git diff --name-only <indexed head>`` + untracked files +
  indexed paths that are missing or have an mtime later than
  ``last_indexed_at`` (the last catches edits a diff against the stamped head
  cannot see, e.g. a file reverted to that head's content after indexing a
  dirty tree);
* each candidate is read the way the walker reads it (``walker.read_file``:
  UTF-8 text, empty or undecodable files skipped) and hashed with
  ``manifest.content_sha``; a hash equal to the indexed one is not drift. This
  makes the count independent of which head an incremental apply stamps.

Fallbacks: no git, or the indexed head object is gone -> candidates are files
with an mtime later than ``last_indexed_at``. No ``file_shas.json`` (an index
built before this file existed) -> the mtime count is reported unconfirmed.
More than :data:`CONFIRM_CAP` candidates -> git-only candidates whose file
was not written since the index are hashed newest-first up to the cap and the
rest trusted unchanged; if the must-hash set alone exceeds the cap, the count
is reported as an upper bound without hashing.

Never writes a file and never raises out of :func:`compute_drift`'s callers'
paths: :func:`safe_compute_drift` returns ``None`` on any error.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from synaptiq.config.ignore import load_gitignore, should_ignore
from synaptiq.config.languages import is_supported
from synaptiq.core.ingestion.manifest import Manifest, content_sha
from synaptiq.core.ingestion.walker import discover_files, read_file

SHAS_FILENAME = "file_shas.json"
_SHAS_VERSION = 1

#: Above this many candidates, drift is reported as an upper bound, unhashed.
CONFIRM_CAP = 2000

_GIT_TIMEOUT_SECONDS = 5.0
_CACHE_TTL_SECONDS = 5.0
_cache: dict[str, tuple[float, Drift | None]] = {}
_monotonic = time.monotonic


@dataclass
class Drift:
    """Source files that differ from the index."""

    changed: list[str] = field(default_factory=list)
    new: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    #: Head stamped in the index manifest, and the current HEAD (either may be None).
    indexed_head: str | None = None
    head: str | None = None
    #: False when candidates were not content-hashed (no sha file, or capped).
    confirmed: bool = True
    #: Set when the candidate count exceeded CONFIRM_CAP (an upper bound).
    capped: int | None = None
    #: Unconfirmed candidates (existing files), for the not-found hint.
    candidates: list[str] = field(default_factory=list)
    #: The index's stamped head is not a valid object id; nothing was compared.
    unknown: bool = False

    @property
    def stale_paths(self) -> set[str]:
        """Indexed paths whose content no longer matches the index."""
        return set(self.changed) | set(self.deleted)

    @property
    def touched_paths(self) -> list[str]:
        """Existing files that may hold symbols the index lacks."""
        if self.confirmed:
            return sorted(set(self.changed) | set(self.new))
        return list(self.candidates)


# ---------------------------------------------------------------------------
# Sha file (written next to the DB manifest)
# ---------------------------------------------------------------------------


def write_file_shas(data_dir: Path, manifest: Manifest) -> None:
    """Atomically write *manifest*'s path -> content_sha map. Best-effort."""
    doc = {
        "version": _SHAS_VERSION,
        # The head the hashes were verified at, not the coupling baseline.
        "git_head": manifest.index.shas_head or manifest.index.git_head,
        "files": {path: fm.content_sha for path, fm in manifest.files.items()},
    }
    tmp_name: str | None = None
    try:
        data_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{SHAS_FILENAME}.", dir=data_dir)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, separators=(",", ":"))
        os.replace(tmp_name, data_dir / SHAS_FILENAME)
        tmp_name = None
    except OSError:
        pass
    finally:
        if tmp_name is not None:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name)


def remove_file_shas(data_dir: Path) -> None:
    """Drop the sha file before a manifest rewrite, so a crash leaves none."""
    with contextlib.suppress(OSError):
        (data_dir / SHAS_FILENAME).unlink()


def _read_json(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _read_shas(data_dir: Path) -> tuple[dict[str, str] | None, str | None]:
    doc = _read_json(data_dir / SHAS_FILENAME)
    if doc is None or doc.get("version") != _SHAS_VERSION:
        return None, None
    files = doc.get("files")
    if not isinstance(files, dict):
        return None, None
    head = doc.get("git_head")
    return {str(k): str(v) for k, v in files.items()}, (str(head) if head else None)


# ---------------------------------------------------------------------------
# Git helpers (read-only: GIT_OPTIONAL_LOCKS=0, bounded by a timeout)
# ---------------------------------------------------------------------------


#: Repo config that would run a command or a helper on a read: never honoured.
_GIT_PINNED_CONFIG = ("-c", "core.fsmonitor=false", "-c", "core.untrackedCache=false")


def _git(repo_path: Path, *args: str) -> str | None:
    """Run a read-only git command in *repo_path* (the user's repo, so its config
    applies): fsmonitor and the untracked cache are pinned off, ``diff`` never
    runs an external diff or textconv driver, and inherited ``GIT_*`` variables
    (``GIT_DIR``, ``GIT_EXTERNAL_DIFF``, ...) are dropped."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env["GIT_OPTIONAL_LOCKS"] = "0"
    if args and args[0] == "diff":
        args = ("diff", "--no-ext-diff", "--no-textconv", *args[1:])
    try:
        proc = subprocess.run(
            ["git", *_GIT_PINNED_CONFIG, *args],
            cwd=repo_path,
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT_SECONDS,
            env=env,
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout


_SHA_RE = re.compile(r"[0-9a-f]{7,64}")


def _is_commit(repo_path: Path, sha: str) -> bool:
    """True when *sha* (already hex-validated) names a commit in the repo."""
    out = _git(
        repo_path, "rev-parse", "--verify", "--quiet", "--end-of-options", f"{sha}^{{commit}}"
    )
    return bool(out and out.strip())


def _mtime_candidates(repo_path: Path, gitignore: list[str], indexed_at: float) -> set[str]:
    """Source files written after *indexed_at* (the no-git / missing-head fallback).

    Lists paths with ``git ls-files`` when it works (else the walker's
    ``os.walk``) and runs the costly ignore check only on files that pass the
    extension and mtime filters.
    """
    listed = _git(repo_path, "ls-files", "-z", "--cached", "--others", "--exclude-standard")
    if listed is None:
        paths = [f.relative_to(repo_path).as_posix() for f in discover_files(repo_path, gitignore)]
    else:
        paths = list(_z_paths(listed))
    return {
        p
        for p in paths
        if is_supported(p)
        and _mtime_after(repo_path / p, indexed_at)
        and not should_ignore(p, gitignore)
    }


def _z_paths(output: str) -> set[str]:
    return {p for p in output.split("\0") if p}


def _indexed_epoch(meta: dict) -> float | None:
    raw = meta.get("last_indexed_at")
    if not isinstance(raw, str):
        return None
    try:
        return datetime.fromisoformat(raw).timestamp()
    except (ValueError, TypeError):
        return None


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def _mtime_after(path: Path, epoch: float) -> bool:
    try:
        return path.stat().st_mtime > epoch
    except OSError:
        return False


# ---------------------------------------------------------------------------
# Drift
# ---------------------------------------------------------------------------


def compute_drift(repo_path: Path, data_dir: Path) -> Drift | None:
    """Compare the working tree at *repo_path* with the index in *data_dir*.

    Returns ``None`` when there is no index (no ``meta.json``) or nothing can
    be compared (no sha file and no usable ``last_indexed_at``).
    """
    meta = _read_json(data_dir / "meta.json")
    if meta is None:
        return None
    indexed_at = _indexed_epoch(meta)
    shas, indexed_head = _read_shas(data_dir)
    if shas is None and indexed_at is None:
        return None

    repo_path = repo_path.resolve()
    gitignore = load_gitignore(repo_path)
    head_out = _git(repo_path, "rev-parse", "HEAD")
    head = (head_out or "").strip() or None

    # The stamped head is on-disk data passed to git: accept only a hex object
    # id, so a corrupt or tampered index can never inject a git option.
    if indexed_head is not None and not _SHA_RE.fullmatch(indexed_head):
        return Drift(indexed_head=None, head=head, confirmed=False, unknown=True)

    candidates: set[str] = set()
    via_git = False
    if head is not None:
        untracked = _git(repo_path, "ls-files", "-z", "--others", "--exclude-standard")
        diffed = None
        if indexed_head and shas is not None and _is_commit(repo_path, indexed_head):
            diffed = _git(
                repo_path,
                "diff",
                "--name-only",
                "-z",
                "--relative",
                "--no-renames",
                "--end-of-options",
                indexed_head,
                "--",
            )
        if untracked is not None and diffed is not None:
            candidates |= _z_paths(untracked) | _z_paths(diffed)
            via_git = True

    if not via_git:
        if indexed_at is None:
            return None
        candidates |= _mtime_candidates(repo_path, gitignore, indexed_at)

    # Indexed paths written (or removed) after the index: must be hashed.
    touched: set[str] = set()
    if shas is not None:
        for path in shas:
            try:
                mtime = (repo_path / path).stat().st_mtime
            except OSError:
                touched.add(path)
                continue
            if indexed_at is not None and mtime > indexed_at:
                touched.add(path)
    candidates |= touched

    # Indexed paths already passed the walker's filters; only screen the rest.
    indexed_paths = shas if shas is not None else {}
    candidates = {
        p
        for p in candidates
        if p in indexed_paths or (is_supported(p) and not should_ignore(p, gitignore))
    }
    # Git-only candidates of an indexed file not written since the index (e.g.
    # files a carried-forward head's diff still lists after an incremental
    # apply) are hashed only while the total stays under the cap.
    must = {p for p in candidates if shas is None or p not in shas or p in touched}
    optional = candidates - must

    drift = Drift(indexed_head=indexed_head, head=head, confirmed=shas is not None)
    if len(must) > CONFIRM_CAP:
        drift.confirmed = False
        drift.capped = len(must)
        drift.candidates = sorted(p for p in must if (repo_path / p).exists())
        return drift
    room = CONFIRM_CAP - len(must)
    if len(optional) > room:
        # Newest first: an edit made while an analyze ran can predate its stamp.
        optional = set(sorted(optional, key=lambda p: _mtime(repo_path / p), reverse=True)[:room])
    to_hash = must | optional

    for path in sorted(to_hash):
        full = repo_path / path
        indexed = shas is not None and path in shas
        entry = read_file(repo_path, full) if full.is_file() else None
        if shas is None:
            if entry is not None:
                drift.candidates.append(path)
            continue
        if entry is None:
            if indexed:
                drift.deleted.append(path)
            continue
        if not indexed:
            drift.new.append(path)
        elif content_sha(entry.content) != shas[path]:
            drift.changed.append(path)
    return drift


def safe_compute_drift(repo_path: Path, data_dir: Path) -> Drift | None:
    """:func:`compute_drift`, cached a few seconds per data_dir; ``None`` on any error."""
    try:
        key = str(data_dir)
        now = _monotonic()
        cached = _cache.get(key)
        if cached is not None and (now - cached[0]) < _CACHE_TTL_SECONDS:
            return cached[1]
        drift = compute_drift(repo_path, data_dir)
        _cache[key] = (now, drift)
        return drift
    except Exception:
        return None


def _short(sha: str | None) -> str:
    return sha[:7] if sha else "?"


def format_drift(drift: Drift) -> str:
    """One-line summary, e.g. ``1 changed, 1 new source files since index @abc1234 (HEAD def5678)``.

    ``""`` for an index without per-file hashes whose mtime scan found nothing.
    """
    where = "since index"
    if drift.indexed_head:
        where += f" @{_short(drift.indexed_head)}"
    if drift.head:
        where += f" (HEAD {_short(drift.head)})"
    if drift.unknown:
        return "drift unknown (index head is not a commit id; run 'synaptiq analyze .')"
    if drift.capped is not None:
        return f"up to {drift.capped} source files changed {where}, too many to confirm"
    if not drift.confirmed:
        # An unhashed mtime scan can miss edits, so "0" is not a freshness claim
        # worth printing; callers omit the empty string.
        if not drift.candidates:
            return ""
        return f"{len(drift.candidates)} source files modified {where} (by mtime, unconfirmed)"
    text = f"{len(drift.changed)} changed, {len(drift.new)} new"
    if drift.deleted:
        text += f", {len(drift.deleted)} deleted"
    return f"{text} source files {where}"


def files_containing(repo_path: Path, paths: list[str], name: str) -> list[str]:
    """The *paths* whose text contains *name* as a whole identifier."""
    pattern = re.compile(rf"(?<![\w$]){re.escape(name)}(?![\w$])")
    hits: list[str] = []
    for path in paths:
        try:
            text = (repo_path / path).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError, ValueError):
            continue
        if pattern.search(text):
            hits.append(path)
    return hits
