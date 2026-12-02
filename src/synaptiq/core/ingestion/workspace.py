"""Workspace-package map for JS/TS bare-specifier resolution.

A monorepo (pnpm/yarn/npm workspaces) imports its own packages by name —
``import { x } from "@scope/auth"`` or ``"@scope/auth/stripe"``. Those are bare
specifiers, so :func:`~synaptiq.core.ingestion.imports._resolve_js_ts` used to
treat them as external. This module maps every in-repo ``package.json``
``name`` to its directory and resolves a specifier through the package's
``exports`` map (``types`` condition first — it is the one that points at
source in a TS monorepo), then ``types``/``typings``/``module``/``main``, then
the conventional ``index``/``src/index`` entry. A target under a build output
directory (``dist/``, ``build/``, ``out/``) that is not in the index is mapped
back to the source file (``dist/x.js`` -> ``src/x.ts`` or ``x.ts``). Every
candidate must name a file in the index, so a specifier with no workspace
package (``express``, ``@types/node``) stays unresolved and a resolution never
points at a file that does not exist.

Discovery probes ``package.json`` only in the ancestor directories of walked
source files (and the repo root), so ``node_modules`` and other ignored trees
are never read and full and incremental builds — which share the same walk —
see the same map. :attr:`WorkspaceIndex.fingerprint` covers only the
resolution-relevant fields; the incremental planner compares it to force a
full rebuild when a ``package.json`` change could move a resolution.

tsconfig ``compilerOptions.paths`` aliases (``@app/*``) are read from
``tsconfig.json``/``jsconfig.json`` in the same probed directories (JSONC:
comments and trailing commas allowed). An importing file uses its nearest
config, and its ``paths`` are tried before the package map, as ``tsc`` does.
``extends`` chains are followed (depth-capped, cycle-guarded, in-repo only),
and a ``baseUrl`` alone roots bare specifiers after ``paths``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import posixpath
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

logger = logging.getLogger(__name__)

#: ``package.json`` fields that can change how a specifier resolves.
_RESOLUTION_FIELDS = ("name", "exports", "types", "typings", "module", "main")

#: Condition keys tried, in order, inside an ``exports`` condition object.
#: ``types`` first: in a TS workspace it names the source entry.
_CONDITION_ORDER = ("types", "import", "module", "default", "require", "node")

#: Build output directories whose missing targets are mapped back to source.
_BUILD_DIRS = frozenset({"dist", "build", "out"})

_JS_TS_EXTENSIONS = (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs")
#: Suffixes stripped from an ``exports`` target before re-trying source forms.
_STRIP_SUFFIXES = (".d.ts", ".d.mts", ".d.cts", ".js", ".mjs", ".cjs", ".jsx", ".ts", ".tsx")

_JS_TS_SOURCE_SUFFIXES = frozenset({".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs"})


@dataclass(frozen=True)
class WorkspacePackage:
    """One in-repo ``package.json`` with a ``name``."""

    name: str
    #: Repo-relative posix directory; ``""`` for the repo root.
    dir: str
    #: Only the resolution-relevant ``package.json`` fields.
    fields: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TsConfigPaths:
    """One ``tsconfig.json``/``jsconfig.json`` and its ``paths`` (possibly empty)."""

    #: Repo-relative posix directory of the config; ``""`` for the repo root.
    dir: str
    #: Directory ``paths`` targets are relative to (``baseUrl``, else ``dir``).
    base: str
    #: ``{pattern: [target, ...]}``.
    paths: dict[str, list[str]] = field(default_factory=dict)
    #: Repo-relative ``baseUrl`` dir (bare specifiers resolve under it), or ``None``.
    base_url: str | None = None

    @property
    def active(self) -> bool:
        return bool(self.paths) or self.base_url is not None


class WorkspaceIndex:
    """``name -> package`` map plus the specifier resolver."""

    def __init__(
        self,
        packages: Iterable[WorkspacePackage] = (),
        tsconfigs: Iterable[TsConfigPaths] = (),
    ) -> None:
        by_name: dict[str, WorkspacePackage] = {}
        # Sorted by dir so a duplicated name deterministically keeps the
        # shallowest/lexicographically-first package.
        for pkg in sorted(packages, key=lambda p: p.dir):
            by_name.setdefault(pkg.name, pkg)
        self._by_name = by_name
        # Longest name first so ``@s/a-b`` is tried before ``@s/a``.
        self._names = sorted(by_name, key=len, reverse=True)
        self._dirs = {pkg.dir: pkg.name for pkg in by_name.values()}
        self._package_of: dict[str, str | None] = {}
        self._by_dir = {pkg.dir: pkg for pkg in by_name.values()}
        self._tsconfigs = {cfg.dir: cfg for cfg in tsconfigs}

    def __bool__(self) -> bool:
        return bool(self._by_name) or any(cfg.active for cfg in self._tsconfigs.values())

    @property
    def alias_target_groups(self) -> list[list[str]]:
        """Target dir prefixes of every multi-target ``*`` alias, in priority order.

        ``"@ui/*": ["./overrides/*", "./base/*"]`` -> ``["overrides", "base"]``;
        the added-file closure maps a new ``overrides/x.ts`` to its ``base/x``
        twin, whose importers may now prefer the new file.
        """
        groups: set[tuple[str, ...]] = set()
        for cfg in self._tsconfigs.values():
            for key, targets in cfg.paths.items():
                if key.count("*") != 1:
                    continue
                prefixes = tuple(
                    _join(cfg.base, t.partition("*")[0]) for t in targets if t.count("*") == 1
                )
                if len(prefixes) > 1:
                    groups.add(prefixes)
        return [list(g) for g in sorted(groups)]

    @property
    def base_urls(self) -> list[str]:
        """Every ``baseUrl`` dir (persisted for the added-file closure)."""
        return sorted(
            {cfg.base_url for cfg in self._tsconfigs.values() if cfg.base_url is not None}
        )

    @property
    def entry_stems(self) -> list[str]:
        """Extension-less repo paths a package specifier may resolve to.

        Every ``exports``/``types``/``main`` target (with its ``dist`` ->
        source fallbacks) and the ``index``/``src/index`` convention; a ``*``
        pattern keeps its ``*``. The added-file closure uses it to re-resolve
        a package's importers when a better-ranked entry file appears.
        """
        stems: set[str] = set()
        for pkg in self._by_name.values():
            # Flattens a condition object and a sub-path map alike.
            targets = _condition_targets(pkg.fields.get("exports"))
            targets += [
                v
                for k in ("types", "typings", "module", "main")
                if isinstance(v := pkg.fields.get(k), str)
            ]
            targets += ["index", "src/index"]
            for target in targets:
                stem = _strip_suffix(_join(pkg.dir, target))
                if not stem or stem.startswith("../"):
                    continue
                stems.add(stem)
                rel = PurePosixPath(posixpath.relpath(stem, pkg.dir) if pkg.dir else stem)
                if len(rel.parts) > 1 and rel.parts[0] in _BUILD_DIRS:
                    inner = "/".join(rel.parts[1:])
                    stems.add(_join(pkg.dir, f"src/{inner}"))
                    stems.add(_join(pkg.dir, inner))
        return sorted(stems)

    @property
    def alias_patterns(self) -> list[str]:
        """Every tsconfig ``paths`` key (persisted for the added-file closure)."""
        return sorted({key for cfg in self._tsconfigs.values() for key in cfg.paths})

    @property
    def package_dirs(self) -> dict[str, str]:
        """``{dir: name}`` for every package (persisted in the manifest)."""
        return dict(self._dirs)

    def package_of(self, path: str) -> str | None:
        """Memoized :func:`package_for_path` over this workspace's packages."""
        if path not in self._package_of:
            self._package_of[path] = package_for_path(path, self._dirs)
        return self._package_of[path]

    @property
    def fingerprint(self) -> str:
        """sha256 over package resolution fields and tsconfig ``paths``; ``""`` if none."""
        aliased = [cfg for cfg in self._tsconfigs.values() if cfg.active]
        if not self._by_name and not aliased:
            return ""
        payload: list[Any] = sorted(
            (pkg.dir, json.dumps(pkg.fields, sort_keys=True)) for pkg in self._by_name.values()
        )
        if aliased:
            # Only when some config has aliases, so a repo without them keeps its
            # fingerprint. Paths-less configs count too: one nearer an importer
            # shadows an aliased parent config.
            payload.append(
                sorted(
                    (cfg.dir, cfg.base, json.dumps(cfg.paths, sort_keys=True), cfg.base_url)
                    for cfg in self._tsconfigs.values()
                )
            )
        return hashlib.sha256(json.dumps(payload).encode()).hexdigest()

    def resolve(
        self, specifier: str, file_index: dict[str, str], importing_file: str = ""
    ) -> str | None:
        """Resolve a bare *specifier* to a file node id, or ``None``.

        The nearest tsconfig ``paths`` of *importing_file* are tried first, then
        its ``baseUrl``; a specifier that matches no file there falls through to
        the package map.
        """
        cfg = self._nearest_tsconfig(importing_file)
        if cfg is not None and cfg.paths:
            hit = self._resolve_alias(cfg, specifier, file_index)
            if hit:
                return hit
        if cfg is not None and cfg.base_url is not None:
            path = _join(cfg.base_url, specifier)
            if path and path != ".." and not path.startswith("../"):
                hit = file_index.get(path) or _try_source(_strip_suffix(path), file_index)
                if hit:
                    return hit
        for name in self._names:
            if specifier == name:
                subpath = "."
            elif specifier.startswith(name + "/"):
                subpath = "./" + specifier[len(name) + 1 :]
            else:
                continue
            return _resolve_in_package(self._by_name[name], subpath, file_index)
        return None

    def _nearest_tsconfig(self, importing_file: str) -> TsConfigPaths | None:
        if not self._tsconfigs or not importing_file:
            return None
        for parent in PurePosixPath(importing_file).parents:
            cfg = self._tsconfigs.get("" if str(parent) == "." else str(parent))
            if cfg is not None:
                return cfg
        return None

    def _resolve_alias(
        self, cfg: TsConfigPaths, specifier: str, file_index: dict[str, str]
    ) -> str | None:
        for target in _alias_targets(cfg.paths, specifier):
            path = _join(cfg.base, target)
            # Targets may climb out of the config dir (``../../packages/x``),
            # but never out of the repo.
            if not path or path == ".." or path.startswith("../"):
                continue
            if path in file_index:
                return file_index[path]
            pkg = self._by_dir.get(path)
            if pkg is not None:
                hit = _resolve_in_package(pkg, ".", file_index)
                if hit:
                    return hit
            hit = _try_source(_strip_suffix(path), file_index)
            if hit:
                return hit
        return None


def _strip_suffix(path: str) -> str:
    for suffix in _STRIP_SUFFIXES:
        if path.endswith(suffix):
            return path[: -len(suffix)]
    return path


def is_entry_stem(path: str, stems: Iterable[str]) -> bool:
    """Whether the JS/TS file *path* could be one of the package entry *stems*."""
    stem = _strip_suffix(path)
    forms = {stem}
    if stem.endswith("/index"):
        forms.add(stem[: -len("/index")])
    for entry in stems:
        if "*" in entry:
            prefix, _, suffix = entry.partition("*")
            if any(f.startswith(prefix) and f.endswith(suffix) for f in forms):
                return True
        elif entry in forms:
            return True
    return False


def alias_matches(module: str, patterns: Iterable[str]) -> bool:
    """Whether *module* matches any tsconfig ``paths`` key in *patterns*."""
    for key in patterns:
        if "*" in key:
            prefix, _, suffix = key.partition("*")
            if module.startswith(prefix) and module.endswith(suffix):
                return True
        elif module == key:
            return True
    return False


def _alias_targets(paths: dict[str, list[str]], specifier: str) -> list[str]:
    """Substituted targets of the ``paths`` key matching *specifier* (exact first)."""
    exact = paths.get(specifier)
    if exact is not None:
        return list(exact)
    best: tuple[int, str, str] | None = None
    for key in paths:
        if key.count("*") != 1:
            continue
        prefix, _, suffix = key.partition("*")
        if (
            specifier.startswith(prefix)
            and specifier.endswith(suffix)
            and len(specifier) >= len(prefix) + len(suffix)
        ):
            if best is None or len(prefix) > best[0]:
                best = (len(prefix), key, specifier[len(prefix) : len(specifier) - len(suffix)])
    if best is None:
        return []
    _, key, star = best
    return [t.replace("*", star) for t in paths[key]]


def package_for_path(path: str, package_dirs: dict[str, str]) -> str | None:
    """Name of the innermost package whose directory contains *path*."""
    best: tuple[int, str] | None = None
    for pkg_dir, name in package_dirs.items():
        if pkg_dir and not path.startswith(pkg_dir + "/"):
            continue
        if best is None or len(pkg_dir) > best[0]:
            best = (len(pkg_dir), name)
    return best[1] if best else None


def discover_workspace(repo_path: Path, file_paths: Iterable[str]) -> WorkspaceIndex:
    """Read ``package.json`` from *repo_path* and every ancestor dir of a JS/TS file."""
    dirs: set[str] = {""}
    for path in file_paths:
        pure = PurePosixPath(path)
        if pure.suffix.lower() not in _JS_TS_SOURCE_SUFFIXES:
            continue
        for parent in pure.parents:
            parent_str = str(parent)
            dirs.add("" if parent_str == "." else parent_str)

    packages: list[WorkspacePackage] = []
    for pkg_dir in sorted(dirs):
        manifest = repo_path / pkg_dir / "package.json" if pkg_dir else repo_path / "package.json"
        if not manifest.is_file() or _oversized(manifest):
            continue
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            logger.debug("unreadable package.json at %s", manifest, exc_info=True)
            continue
        if not isinstance(data, dict):
            continue
        name = data.get("name")
        if not isinstance(name, str) or not name:
            continue
        fields = {k: data[k] for k in _RESOLUTION_FIELDS if k in data}
        packages.append(WorkspacePackage(name=name, dir=pkg_dir, fields=fields))

    names = {pkg.name: pkg.dir for pkg in packages}
    tsconfigs = [cfg for cfg in (_read_tsconfig(repo_path, d, names) for d in sorted(dirs)) if cfg]
    return WorkspaceIndex(packages, tsconfigs)


_TSCONFIG_NAMES = ("tsconfig.json", "jsconfig.json")

#: package.json / tsconfig files larger than this are skipped (untrusted input).
MAX_CONFIG_BYTES = 1 << 20


def _oversized(path: Path) -> bool:
    try:
        size = path.stat().st_size
    except OSError:
        return True
    if size > MAX_CONFIG_BYTES:
        logger.debug("skipping %s: %d bytes exceeds %d", path, size, MAX_CONFIG_BYTES)
        return True
    return False


#: Longest ``extends`` chain followed from one config.
MAX_EXTENDS_DEPTH = 8


def _read_tsconfig(
    repo_path: Path, cfg_dir: str, package_dirs: dict[str, str] | None = None
) -> TsConfigPaths | None:
    """The first readable ``tsconfig.json``/``jsconfig.json`` in *cfg_dir*.

    ``extends`` (a string or a list) is followed depth-first up to
    :data:`MAX_EXTENDS_DEPTH`, never twice into one file, never outside the
    repo; a bare specifier names an in-repo package (*package_dirs*,
    ``{name: dir}``). The nearest config defining ``paths``/``baseUrl`` wins,
    each relative to the config that defines it, as in ``tsc``.
    """
    for filename in _TSCONFIG_NAMES:
        rel = f"{cfg_dir}/{filename}" if cfg_dir else filename
        options = _load_tsconfig_options(repo_path, rel, package_dirs or {}, set(), 0)
        if options is None:
            continue
        base_url = options.get("baseUrl")
        base_url_dir = base_url[0] if base_url else None
        raw_paths = options.get("paths")
        paths: dict[str, list[str]] = {}
        base = cfg_dir
        if raw_paths:
            raw, defined_in = raw_paths
            base = base_url_dir if base_url_dir is not None else defined_in
            for key, targets in raw.items():
                if isinstance(key, str) and isinstance(targets, list):
                    strings = [t for t in targets if isinstance(t, str)]
                    if strings:
                        paths[key] = strings
        return TsConfigPaths(dir=cfg_dir, base=base, paths=paths, base_url=base_url_dir)
    return None


def _load_tsconfig_options(
    repo_path: Path,
    rel: str,
    package_dirs: dict[str, str],
    seen: set[str],
    depth: int,
) -> dict[str, tuple[Any, str]] | None:
    """``{"paths": (value, defining dir), "baseUrl": (resolved dir, ...)}`` for *rel*.

    ``None`` when *rel* is missing, oversized or unreadable (the caller tries
    the next candidate); an unreadable *base* in a chain just ends the chain.
    """
    config = repo_path / rel
    if rel in seen or not config.is_file() or _oversized(config):
        return None
    try:
        config.resolve().relative_to(repo_path.resolve())
    except (OSError, ValueError):
        logger.debug("tsconfig %s resolves outside the repo", config)
        return None
    seen.add(rel)
    try:
        data = json.loads(strip_jsonc(config.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        logger.debug("unreadable %s", config, exc_info=True)
        return None
    if not isinstance(data, dict):
        return None
    cfg_dir = posixpath.dirname(rel)

    merged: dict[str, tuple[Any, str]] = {}
    extends = data.get("extends")
    bases = [extends] if isinstance(extends, str) else extends if isinstance(extends, list) else []
    for spec in bases:
        if not isinstance(spec, str):
            continue
        if depth + 1 > MAX_EXTENDS_DEPTH:
            logger.debug("tsconfig extends chain too deep at %s", config)
            break
        base_rel = _extends_target(cfg_dir, spec, package_dirs)
        if base_rel is None:
            continue
        inherited = _load_tsconfig_options(repo_path, base_rel, package_dirs, seen, depth + 1)
        if inherited:
            merged.update(inherited)  # later entries of an ``extends`` list win

    options = data.get("compilerOptions")
    if isinstance(options, dict):
        if isinstance(options.get("paths"), dict):
            merged["paths"] = (options["paths"], cfg_dir)
        if isinstance(options.get("baseUrl"), str):
            merged["baseUrl"] = (_join(cfg_dir, options["baseUrl"]), cfg_dir)
    return merged


def _extends_target(cfg_dir: str, spec: str, package_dirs: dict[str, str]) -> str | None:
    """Repo-relative path of an ``extends`` value, or ``None`` (external/unsafe)."""
    if spec.startswith((".", "/")):
        path = _join(cfg_dir, spec)
    else:
        # ``@scope/pkg/tsconfig.base.json`` or ``@scope/pkg`` (its tsconfig.json).
        path = None
        for name, pkg_dir in sorted(package_dirs.items(), key=lambda kv: -len(kv[0])):
            if spec == name:
                path = _join(pkg_dir, "tsconfig.json")
            elif spec.startswith(name + "/"):
                path = _join(pkg_dir, spec[len(name) + 1 :])
            if path is not None:
                break
    if not path or path == ".." or path.startswith(("../", "/")):
        return None
    if "node_modules" in PurePosixPath(path).parts:
        return None
    return path if path.endswith(".json") else f"{path}.json"


def strip_jsonc(text: str) -> str:
    """Drop comments and trailing commas outside strings (tsconfig is JSONC).

    One linear pass (configs come from arbitrary repos, so no backtracking
    regex): strings are copied verbatim, ``//`` runs to end of line, ``/*``
    to ``*/`` (an unterminated one to EOF), and a comma whose next significant
    character is ``}`` or ``]`` is dropped.
    """
    out: list[str] = []
    pending_comma = -1  # index in ``out`` of the last comma not yet followed by a value
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch == '"':
            j = i + 1
            while j < n and text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            out.append(text[i : j + 1])
            pending_comma = -1
            i = j + 1
        elif ch == "/" and text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j < 0 else j
        elif ch == "/" and text.startswith("/*", i):
            j = text.find("*/", i + 2)
            i = n if j < 0 else j + 2
        elif ch in " \t\r\n":
            out.append(ch)
            i += 1
        else:
            if ch in "}]" and pending_comma >= 0:
                out[pending_comma] = ""
            pending_comma = len(out) if ch == "," else -1
            out.append(ch)
            i += 1
    return "".join(out)


# ---------------------------------------------------------------------------
# Resolution internals
# ---------------------------------------------------------------------------


def _resolve_in_package(
    pkg: WorkspacePackage, subpath: str, file_index: dict[str, str]
) -> str | None:
    fields = pkg.fields
    exports = fields.get("exports")
    if exports is not None:
        for target in _exports_targets(exports, subpath):
            hit = _target_to_file(pkg.dir, target, file_index)
            if hit:
                return hit

    if subpath == ".":
        for key in ("types", "typings", "module", "main"):
            value = fields.get(key)
            if isinstance(value, str):
                hit = _target_to_file(pkg.dir, value, file_index)
                if hit:
                    return hit
        for entry in ("index", "src/index"):
            hit = _try_source(_join(pkg.dir, entry), file_index)
            if hit:
                return hit
        return None

    rest = subpath[2:]
    for base in (rest, f"src/{rest}"):
        hit = _try_source(_join(pkg.dir, base), file_index)
        if hit:
            return hit
    return None


def _exports_targets(exports: Any, subpath: str) -> list[str]:
    """Candidate target strings ``exports`` names for *subpath*, in priority order."""
    if isinstance(exports, (str, list)):
        return _condition_targets(exports) if subpath == "." else []
    if not isinstance(exports, dict) or not exports:
        return []

    if not all(isinstance(k, str) and k.startswith(".") for k in exports):
        # A bare condition object is the "." entry.
        return _condition_targets(exports) if subpath == "." else []

    if subpath in exports:
        return _condition_targets(exports[subpath])

    # Subpath patterns: "./utils/*" -> "./utils/*.ts" (longest prefix wins).
    best: tuple[int, str, str] | None = None
    for key in exports:
        if "*" not in key:
            continue
        prefix, _, suffix = key.partition("*")
        if (
            subpath.startswith(prefix)
            and subpath.endswith(suffix)
            and len(subpath) >= len(prefix) + len(suffix)
        ):
            if best is None or len(prefix) > best[0]:
                best = (len(prefix), key, subpath[len(prefix) : len(subpath) - len(suffix)])
    if best is None:
        return []
    _, key, star = best
    return [t.replace("*", star) for t in _condition_targets(exports[key])]


def _condition_targets(value: Any) -> list[str]:
    """Flatten a target / condition object / fallback array into ordered strings."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        out: list[str] = []
        for item in value:
            out.extend(_condition_targets(item))
        return out
    if isinstance(value, dict):
        ordered = [k for k in _CONDITION_ORDER if k in value]
        ordered += [k for k in value if k not in _CONDITION_ORDER]
        out = []
        for key in ordered:
            out.extend(_condition_targets(value[key]))
        return out
    return []


def _join(pkg_dir: str, rel: str) -> str:
    joined = posixpath.normpath(posixpath.join(pkg_dir, rel) if pkg_dir else rel)
    return "" if joined == "." else joined


def _target_to_file(pkg_dir: str, target: str, file_index: dict[str, str]) -> str | None:
    """Map one ``exports``/``main`` target to an indexed source file."""
    path = _join(pkg_dir, target)
    if not path or path.startswith("../") or path == "..":
        return None
    if path in file_index:
        return file_index[path]
    stem = path
    for suffix in _STRIP_SUFFIXES:
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    hit = _try_source(stem, file_index)
    if hit:
        return hit

    # dist/x.js -> src/x.ts or x.ts (build output that is not indexed).
    rel = PurePosixPath(posixpath.relpath(stem, pkg_dir) if pkg_dir else stem)
    if rel.parts and rel.parts[0] in _BUILD_DIRS:
        inner = "/".join(rel.parts[1:])
        if inner:
            for base in (f"src/{inner}", inner):
                hit = _try_source(_join(pkg_dir, base), file_index)
                if hit:
                    return hit
    return None


def _try_source(base: str, file_index: dict[str, str]) -> str | None:
    if not base:
        return None
    for ext in _JS_TS_EXTENSIONS:
        candidate = f"{base}{ext}"
        if candidate in file_index:
            return file_index[candidate]
    for ext in _JS_TS_EXTENSIONS:
        candidate = f"{base}/index{ext}"
        if candidate in file_index:
            return file_index[candidate]
    return None
